# SGLang diffusion norm 的 CUDA dispatch 适配

## 范围与接入

适配社区已有的 `sglang::fused_norm_scale_shift`、
`sglang::fused_scale_residual_norm_scale_shift` 和
`sglang::triton_fused_layernorm_modulate`。SGLang bridge 调用
`hcu_adapter.diffusion_norm.install`，仅 HIP 环境注册 CUDA dispatch 实现，
保留 `torch.library.Library` 生命周期。模型 forward_cuda、custom op 对象、
schema、fake handler 及缓存别名均保留；不修改社区源码。

数学分别在 `sgl_kernel/norm_scale_shift_triton.py` 与
`sgl_kernel/residual_norm_scale_shift_triton.py`。后者基于社区
`scale_residual_norm_scale_shift_triton.py` 的逐行残差/归一化算法，扩展
LayerNorm/RMSNorm、独立广播参数、batch/token/frame 布局和缺省参数。
HIP contiguous 输入走 Triton；CPU、无 Triton、非连续输入走 Torch。
hidden 维度沿接口要求为 256 的倍数且不超过 8192；实际 GPU 验证为 gfx936。

## LayerNorm kernel 的 POST_OP 语义

`sglang::triton_fused_layernorm_modulate` 保留上游的 schema 和 fake impl，
通过 adapter 覆盖 CUDA dispatch。Qwen-Image 2.1 的 BF16 `scale`、
可选 `shift` 和 batch stride 由独立 launcher 传给共享 Triton kernel。
对满足向量化对齐要求的 HIP 输入尝试融合，D 沿用上游范围（4 的倍数，
不超过 8192）。局部 Welford m2 的每组
四次更新按 gfx936 上实测的 BF16 ATen 指令顺序执行，前两次使用 FMA，
后两次分别乘、加。其他输入走同契约的 PyTorch 计算。上游的逐元素一致
门控决定模型是否采用融合输出。

`norm_scale_shift_triton.py::_layernorm_modulate_kernel` 保留社区 kernel 的
编译期 `POST_OP`，默认 `bf16_modulate`：

| POST_OP | 归一化之后的计算 |
|---|---|
| `bf16_modulate` | 归一化结果、`1 + scale`、两者乘积分别舍入到 BF16，再加 shift |
| `fp32_modulate` | FP32 `y * (1 + scale) + shift`，禁隐式 FMA |
| `fp32_affine` | FP32 `tl.fma(y, scale, shift)`，scale 表示 weight |
| `bf16_norm_fp32_modulate` | Wan：归一化结果舍入到 BF16，FP32 计算 `1 + scale`，再显式 `tl.fma(y, 1 + scale, shift)` |

`HAS_SHIFT=False` 与社区一样只作用于 `bf16_modulate`，该分支不读取 shift。
Wan 的现有公开 custom-op 接口不变，调用方显式选择第四种模式。该模式的
modulation 显式使用 FMA，对齐社区 modulation kernel；全局仍禁隐式 FMA，
其他 POST_OP 模式的舍入位置不变。输出按目标张量 dtype 存储；当前 Wan 分配 BF16 输出。
这里保留的是后处理语义，不承诺 HCU 归约与 NVIDIA 或本机 Torch 逐位一致。
FP8 量化及其输出接口尚未迁移，不能将此 kernel 当成完整的 FP8 替代实现。

`test_post_op_rounding_and_graph` 用恒等 FP32 后处理暴露相同的归一化中间值，
再用独立 Torch 运算验证各模式的精确输出；归约精度由原数值测试单独验证。
覆盖 4096/5120 hidden、无 shift、奇数 token 及变输入 Graph replay。

## BF16 LayerNorm 与 modulation 的通用入口

HIP 上的 `fused_layernorm_modulate_raw` 和 `sglang::triton_fused_layernorm_modulate`
共用 HCU launcher。Adapter 更新 SGLang 已缓存的 eager 函数别名。形状
仍接受连续 BF16 `[B, T, D]`，D 为 4 的倍数且不超过 8192。调用方继续
使用各自的逐元素校验和回退。

gfx936 和 gfx938 上输入按 16 B 对齐且 D 为 1024 的倍数时，第一遍每次读取 8 个
BF16，拆成两组 4 元素，分别更新原有 Welford 状态并沿用原归约顺序。
其他宽度沿用每组 4 元素的 Triton 路径。Sana 的 D=2240 等带尾块形状
在成对读取的试验中增加了寄存器溢出，单算子延迟上升约 4%。
Qwen-Image 的 D=3072 已通过真实 `norm_out` 路径及 custom op 对拍。

nmz15 上的 12 组算子输入与本机 PyTorch 逐元素一致。FLUX.2 Klein 9B
BF16 与官方 FP8 权重均通过 CUDA 入口自动发现 `HcuDiffusionPlatform`，
完成 1024×1024、4 步生成。FP8 请求的两步采样 trace 记录了 185 次
`_layernorm_modulate_kernel` GPU 调用。本次移植覆盖 BF16 激活的
LayerNorm 与 modulation。带 FP8 量化输出的融合是独立入口。

D=4096 时，在 BW1100 上预热后交替测量两种实现，512、4096、4608 token 的
单算子延迟降低 0.57%–1.95%，覆盖复用同一组和轮换八组缓冲区。

## Qwen-Image 2.1 的 Q/K RMSNorm 与 complex RoPE

从 `sglang-hygon-plugin` 复用 HIP JIT kernel，源码见
`sgl_kernel/diffusion_rope_csrc/`。Adapter 为社区已有的纯 RoPE、单张量
RMSNorm + RoPE（两个入口）、K/V pack 和完整 Q/K pack 注册 CUDA dispatch。
保持原有 schema、fake impl 和模型的逐元素检查。已有的单张量和 pack
实现共用同一设备数值函数。

HIP 融合的 Q/K 路径使用 BF16、head dim 128、每个 head 连续的布局。
允许 token 方向的 stride，支持投影直接写入 K/V 输出的情况。
完整 pack 原地修改 Q 和 K/V 输出，`k_src=None` 表示就地处理 K，
`v_src=None` 表示保留目标 V 区域，只写前缀。其它受支持的布局和精度
使用独立 Torch 表达式。

## Ming-Image 的 ordered RMSNorm

公共实现使用上游名称 `rmsnorm_cast_before_weight_bitexact` 和
`rmsnorm_cast_before_weight_scale_bitexact`。两个入口在 HCU BF16 上
复用同一归约和权重舍入实现，并保留 128 和 3840 维的编译期特化。
128 维还与 Qwen-Image 2.1 的 Q/K + RoPE 共用设备函数。

单 kernel 路径要求连续输入、至少 16 行、元素数小于 `2**29`。
64–127 维复现 HIP ATen 的标量归约，128–8128 维且能被 4 整除时
复现其 vec4 归约。普通版本对于单 kernel 范围外且元素数小于 `2**29`
的形状，依次执行 HIP FP32 平方、ATen mean 和 HIP 归一化及乘权重。
其余合法尺寸通过 Torch 执行相同的 BF16 舍入顺序。
scale 入口要求输入为 `[B, T, D]`，scale 为 `[B, 1, D]` 且末维连续，
可选的 residual 与输入同形且连续。

实现假定 HCU 各架构采用相同的 FP32 归约顺序，已在 gfx936 上实测。
0.5.22 的 Ming 接线在每个签名首次于 Graph capture 外运行时，和当前 HIP
PyTorch 的原生计算比较。通过后复用验证结果，比较失败则回退到原生实现。可用
`HCU_DISABLE_OPS=rmsnorm_cast_before_weight_bitexact,rmsnorm_cast_before_weight_scale_bitexact`
关闭两条接线。

## 残差算子的契约与精度边界

返回 `(modulated, residual_out)`，两者均为新张量，不修改 residual/x/gate。
残差乘加按 FP32 计算，按 x.dtype 保存并输入 norm；norm 使用 FP32 归约，
归一化/仿射后按 x.dtype 舍入，再执行 modulation。参数为 None、scalar、
vector、batch、token、frame 时按各自布局读取，scale/shift 可不同布局。
RMSNorm 不使用 bias；LayerNorm 保留社区仅在 weight/bias 均提供时启用仿射的行为。

参考为对照社区 CuTeDSL 中间存储点构造的独立 Torch 分阶段实现；无法在
本机运行 NVIDIA CuTeDSL，所以这不是与 NVIDIA CUDA 输出逐位对拍。
与社区 XPU Triton 的差异包括 residual 输入 norm 前的 dtype 舍入及 norm
后舍入。状态为 candidate，不声明 bitexact、全模型精度或性能最优。

## 验证与使用 skill

`tests/kernels/test_residual_norm_scale_shift.py` 覆盖数值、输出顺序、输入
不变性、广播、边界、变更输入的 Graph/eager 一致性。
`tests/adapter/test_diffusion_norm.py` 保留真实 custom op、缓存别名、fake、
未修改的 layer forward，并拦截 CuTeDSL compile 确认替代生效。
本轮算子 44 项通过，含旧 norm 接入回归的另一组 61 项通过；测试容差和
形状见测试，不扩大为原 exact gate 的豁免。

后续同类适配使用 [hcu-adapter-dev](../skills/hcu-adapter-dev/SKILL.md)，
按 [CUDA 语义下的算子兼容](../skills/hcu-adapter-dev/references/cuda-semantics-operators.md)
分类、选择实现及 seam。输入需包含真实调用链、包/源码版本、硬件及错误；
输出为契约实现、注册及消费者验证、模型实测边界。具体模型日志保存在项目记录。

2026-11-14 单卡 BW1000、社区 v0.5.22 + adapter/plugin、CPU offload、
720p/17 帧/1 步实测 job `03aa788a-d40e-4cfc-8d9a-7cff06de0bfe` completed，
通过去噪/解码并保存 MP4，无 native fallback。只证明本配置执行链通过，
不代表正式视频质量、多卡回归或性能验收。该条为当时单卡执行记录。


## 2026-11-15：组合验证与提交范围

本轮在社区 v0.5.22 `baa9befa381511cd4d56f83980951e5a45fffc6d` 上，
组合 adapter 与 plugin 的 release/sglang_v0.5.22 功能分支运行。
BW1000/gfx936 四卡 FSDP + Ulysses4，DiT 常驻、text encoder/VAE offload，
SLA topk=0.25，1280×720、81 帧、16fps、40 步、CFG4/6。
前一批10条与官方提示词队列前37条完整视频均生成成功；37条的七项 VBench
custom_input 诊断评分无漏样本。用户复核视频认为语义基本正确。
部分首帧仍有彩噪/块状伪影，未定位根因；不将语义确认或视频均分描述为
全模型逐位精度通过，也不将这批子集评分描述为官方全量成绩。

同源码四卡 torch.compile 已完成2步、4步预热与40步完整请求。
40步 API 推理927.98秒，原 eager 样本943.72秒；两组物理GPU不同且n=1，
不据此确定性能收益或改变默认编译配置。
移植来源及修改范围见 [第三方清单](../THIRD_PARTY_NOTICES.md)。
推送前仅整理来源声明与验证记录，运行时算法与已测快照保持一致。


推送前复验：本次四个 RoPE/norm/residual/custom-op 测试文件在真实 HCU 上
130 passed；`tests/test_ops_cpu.py` 38 passed；L0 GREEN，Skill 元信息通过。
正式 adapter bootstrap 环境下的全量 kernels/adapter/vendor 回归仍出现失败，
不能将定向通过表述为全仓门禁 GREEN。HOSTnone 的扩展诊断另有接口收集问题，
不作为正式 bootstrap 验收；ops triage 还受缺少其默认 GLM 检查点及其他
旧 ABI/AR 用例影响，未在本次 Wan 改动中处理。原始命令与输出留在项目记录。

## MiniMax-H3 gfx936 diffusion

在 SGLang 0.5.22 的 diffusion OOT 平台入口启用 gfx936 适配。FA 保留 SGLang 的 FA 标识，packed varlen 由 DTK FA2 处理。显式 FA2 使用 DTK 的 dense 和 varlen 接口。DTK FA2 不可用或被 `vendor_fa` 关闭时，FA 走上游回退，显式 FA2 返回诊断。

FP32 numerics 绑定要求所有可见 HIP 设备均为 gfx936。DiT fused QK Norm + RoPE 通过 adapter 私有 JIT staging 做 HIP 编译兼容处理。standalone RoPE 由上游通用入口处理。

Sol-Attn 为显式选择的后端，需要安装 `sol-attn-das` 和 DTK FlashAttention。稀疏步用 DAS，调度中的 dense 步或层用 DTK FA2。现有 FA 选择无需额外安装 Sol-Attn DAS。
