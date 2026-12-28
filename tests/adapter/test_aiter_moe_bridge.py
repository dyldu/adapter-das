import sys
import weakref
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hcu_adapter.features.aiter import aiter_moe


@pytest.fixture
def bridge(monkeypatch):
    calls = []
    shuffled = []
    vendor = ModuleType("aiter.moe")
    vendor.MoeQuantType = SimpleNamespace(FP8_W8A8="fp8", W8A8="int8")
    cfg = SimpleNamespace(need_shuffle=False, solution_type="moe_c")
    vendor.get_aiter_moe_config = lambda **kwargs: (True, cfg)

    def execute(*args, **kwargs):
        calls.append((args, kwargs))
        return args[0]

    def shuffle(w):
        assert not torch.is_grad_enabled()
        assert w.is_contiguous()
        out = w.view(torch.uint8).roll(1, -1).view(w.dtype)
        shuffled.append(weakref.ref(out))
        return out

    vendor.aiter_moe = execute
    package = ModuleType("aiter")
    package.moe = vendor
    ops = ModuleType("aiter.ops.shuffle")
    ops.moe_layout_shuffle_gemm2 = shuffle
    monkeypatch.setitem(sys.modules, "aiter", package)
    monkeypatch.setitem(sys.modules, "aiter.moe", vendor)
    monkeypatch.setitem(sys.modules, "aiter.ops.shuffle", ops)
    monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "aiter")
    config = SimpleNamespace(
        inplace=False, no_combine=False, activation="silu",
        routed_scaling_factor=1.0, gemm1_alpha=None,
    )
    inputs = {
        "hidden_states": torch.ones(2, 4, dtype=torch.bfloat16),
        "w1": torch.arange(64).reshape(2, 8, 4).to(torch.float8_e4m3fn),
        "w2": torch.arange(32).reshape(2, 4, 4).to(torch.float8_e4m3fn),
        "topk_output": (torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int32), None),
        "moe_runner_config": config,
        "use_fp8_w8a8": True,
        "use_int8_w8a8": False,
        "w1_scale": torch.ones(2, 8, 1),
        "w2_scale": torch.ones(2, 4, 1),
        "a1_scale": None,
        "block_shape": None,
    }
    return SimpleNamespace(
        inputs=inputs, calls=calls, shuffled=shuffled, cfg=cfg, vendor=vendor
    )


@pytest.mark.parametrize(
    "swiglu_limit,gemm1_clamp_limit,expected",
    [(10.0, None, 10.0), (10.0, 7.0, 10.0), (None, 7.0, 7.0),
     (None, None, None), (0.0, 7.0, 0.0)],
)
def test_model_swiglu_limit_reaches_vendor(
    bridge, swiglu_limit, gemm1_clamp_limit, expected
):
    config = bridge.inputs["moe_runner_config"]
    config.swiglu_limit = swiglu_limit
    config.gemm1_clamp_limit = gemm1_clamp_limit
    result = aiter_moe.try_aiter_fused_moe(**bridge.inputs)
    assert result is bridge.inputs["hidden_states"]
    assert len(bridge.calls) == 1
    assert bridge.calls[0][1]["gemm1_limit"] == expected
    assert not bridge.shuffled


@pytest.mark.parametrize("kind", ["tensor", "parameter", "inference"])
def test_moe_c_shuffles_each_weight_in_place_once(bridge, kind):
    bridge.cfg.need_shuffle = True
    snapshots = []
    for name in ("w1", "w2"):
        w = bridge.inputs[name]
        if kind == "parameter":
            w = torch.nn.Parameter(w, requires_grad=False)
        elif kind == "inference":
            with torch.inference_mode():
                w = w.clone()
        bridge.inputs[name] = w
        expected = w.view(torch.uint8).roll(1, -1)
        snapshots.append((w, w.data_ptr(), w.untyped_storage(), expected))

    for call in (1, 2):
        result = aiter_moe.try_aiter_fused_moe(**bridge.inputs)
        assert result is bridge.inputs["hidden_states"]
        assert len(bridge.calls) == call
        assert len(bridge.shuffled) == 2
        assert all(ref() is None for ref in bridge.shuffled)
        for i, (w, ptr, storage, expected) in enumerate(snapshots, start=1):
            assert bridge.calls[-1][0][i] is w
            assert w.data_ptr() == ptr and w.untyped_storage() is storage
            assert torch.equal(w.view(torch.uint8), expected)
            assert getattr(w, aiter_moe._SHUF_FLAG) is True
            assert not any(torch.is_tensor(v) for v in vars(w).values())


def test_external_shuffle_marker_is_preserved(bridge):
    w = bridge.inputs["w1"]
    w.is_shuffled = True
    assert aiter_moe._shuffled(w) is w
    assert w.is_shuffled and not bridge.shuffled


@pytest.mark.parametrize("kind", ["strided", "unmarkable", "capture"])
def test_temporary_shuffle_preserves_raw_storage(bridge, kind, monkeypatch):
    class Unmarkable(torch.Tensor):
        def __setattr__(self, name, value):
            raise AttributeError(name)

    w = bridge.inputs["w1"]
    if kind == "strided":
        w = w.transpose(1, 2)
    elif kind == "unmarkable":
        w = w.as_subclass(Unmarkable)
    else:
        monkeypatch.setattr(torch.Tensor, "is_cuda", True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    raw = w.view(torch.uint8).clone()
    for _ in range(2):
        out = aiter_moe._shuffled(w)
        assert torch.equal(out.view(torch.uint8), raw.roll(1, -1))
        assert torch.equal(w.view(torch.uint8), raw)
        if kind == "capture":
            monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


@pytest.mark.parametrize("status,solution", [(False, "moe_c"), (True, "triton")])
def test_config_miss_preserves_raw_weights(bridge, monkeypatch, status, solution):
    monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "auto")
    bridge.cfg.need_shuffle = True
    bridge.cfg.solution_type = solution
    bridge.vendor.get_aiter_moe_config = lambda **kwargs: (status, bridge.cfg)
    assert aiter_moe.try_aiter_fused_moe(**bridge.inputs) is None
    assert not bridge.shuffled and not bridge.calls


def test_raw_graph_keeps_its_layout_after_eager_hit(bridge, monkeypatch):
    monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "auto")
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    bridge.cfg.solution_type = "triton"
    assert aiter_moe.try_aiter_fused_moe(**bridge.inputs) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    bridge.cfg.solution_type = "moe_c"
    bridge.cfg.need_shuffle = True
    assert aiter_moe.try_aiter_fused_moe(**bridge.inputs) is not None
    for i, name in enumerate(("w1", "w2"), start=1):
        assert bridge.calls[0][0][i].data_ptr() != bridge.inputs[name].data_ptr()


@pytest.mark.parametrize("change", ["miss", "raw", "guard", "triton", "no_output"])
def test_shuffled_weights_never_fall_through(bridge, monkeypatch, change):
    monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "auto")
    pkg = "sglang.srt.layers.moe.moe_runner.triton_utils"
    module = ModuleType(f"{pkg}.fused_moe")
    stock = Mock(spec=[])
    module.fused_experts = stock
    monkeypatch.setitem(sys.modules, pkg, ModuleType(pkg))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    aiter_moe.install()

    bridge.cfg.need_shuffle = True
    assert module.fused_experts(**bridge.inputs) is bridge.inputs["hidden_states"]
    assert len(bridge.calls) == 1
    bridge.inputs["hidden_states"] = bridge.inputs["hidden_states"][:1]
    bridge.inputs["topk_output"] = (torch.ones(1, 1), torch.zeros(1, 1), None)
    if change == "miss":
        bridge.cfg.solution_type = "triton"
    elif change == "raw":
        bridge.cfg.need_shuffle = False
    elif change == "guard":
        bridge.inputs["a1_scale"] = torch.ones(1)
    elif change == "triton":
        monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "triton")
    else:
        bridge.vendor.aiter_moe = lambda *args, **kwargs: None
    with pytest.raises(RuntimeError, match="raw layout|no output"):
        module.fused_experts(**bridge.inputs)
    stock.assert_not_called()
    assert len(bridge.shuffled) == 2


def _stub_vendor(monkeypatch, solution_type):
    """aiter.moe stub whose lookup succeeds with ``solution_type``; returns
    the list the vendor kernel appends to."""
    calls = []
    vendor = ModuleType("aiter.moe")
    vendor.MoeQuantType = SimpleNamespace(FP8_W8A8="fp8", W8A8="int8")
    vendor.get_aiter_moe_config = lambda **kwargs: (
        True, SimpleNamespace(need_shuffle=False, solution_type=solution_type)
    )

    def execute(*args, **kwargs):
        calls.append(kwargs)
        return args[0]

    vendor.aiter_moe = execute
    package = ModuleType("aiter")
    package.moe = vendor
    monkeypatch.setitem(sys.modules, "aiter", package)
    monkeypatch.setitem(sys.modules, "aiter.moe", vendor)
    return calls


@pytest.fixture
def qwen4_call(monkeypatch):
    _stub_vendor(monkeypatch, "triton")
    vendor = sys.modules["aiter.moe"]
    vendor.AiterMoeConfig = SimpleNamespace
    vendor.aiter_moe = lambda *args, **kwargs: args[5]
    monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "auto")
    monkeypatch.setattr(aiter_moe, "_qwen4_asm_build", lambda: True)
    props = SimpleNamespace(gcnArchName="gfx938:sramecc+:xnack-")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    # the raw-layout pin asks the stream state of every cuda weight
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def tensor(shape, dtype):
        return SimpleNamespace(
            shape=shape, dtype=dtype, device="cuda:0", is_cuda=True,
            dim=lambda: len(shape), is_contiguous=lambda: True,
        )

    args = dict(
        hidden_states=tensor((1, 2048), torch.bfloat16),
        w1=tensor((256, 1024, 2048), torch.float8_e4m3fn),
        w2=tensor((256, 2048, 512), torch.float8_e4m3fn),
        topk_output=(torch.ones(1, 8), torch.zeros(1, 8, dtype=torch.int32), None),
        moe_runner_config=SimpleNamespace(activation="silu", gate_up_interleaved=True),
        use_fp8_w8a8=True, use_int8_w8a8=False, a1_scale=None,
        w1_scale=tensor((256, 8, 16), torch.float32),
        w2_scale=tensor((256, 16, 4), torch.float32), block_shape=[128, 128],
    )
    return args, vendor, props


@pytest.mark.parametrize("lo,hi,first,second,rows", [
    (1, 24, 10007, 20000, 16), (25, 48, 10005, 20000, 16),
    (49, 320, 10002, 20000, 16), (321, 768, 11009, 21000, 32),
    (769, 1536, 11010, 21000, 32), (1537, 3072, 12003, 22000, 64),
    (3073, 8192, 12005, 22000, 64),
])
def test_qwen4_asm_boundaries(qwen4_call, lo, hi, first, second, rows):
    args, vendor, _ = qwen4_call
    for m in (lo, hi):
        args["hidden_states"].shape = (m, 2048)
        cfg = aiter_moe.try_aiter_fused_moe(**args)
        assert cfg.solution_type == "asm" and cfg.quant_type == "fp8"
        assert not cfg.need_shuffle and not cfg.need_shuffle_scale
        assert cfg.config == dict(SOL_ID1=first, SOL_ID2=second, BLOCK_SIZE_M=rows)
        vendor.get_aiter_moe_config = lambda **kw: (False, None)


@pytest.mark.parametrize("case", [
    "arch", "wheel", "disabled", "block", "scale", "dtype", "activation",
    "clamp", "fp32", "ungated", "ep", "router", "empty", "width", "topk", "int8", "unknown",
])
def test_qwen4_asm_rejects_unsupported(qwen4_call, case, monkeypatch):
    args, vendor, props = qwen4_call
    if case == "arch":
        props.gcnArchName = "gfx936"
    elif case == "wheel":
        monkeypatch.setattr(aiter_moe, "_qwen4_asm_build", lambda: False)
    elif case == "disabled":
        monkeypatch.setenv("HCU_FUSED_MOE_IMPL", "triton")
    elif case == "block":
        args["block_shape"] = [64, 128]
    elif case == "scale":
        args["w1_scale"].shape = (256, 16, 8)
    elif case == "dtype":
        args["w2"].dtype = torch.int8
    elif case == "activation":
        args["moe_runner_config"].activation = "relu"
    elif case == "clamp":
        args["moe_runner_config"].swiglu_limit = 10
    elif case == "fp32":
        args["moe_runner_config"].silu_mul_keep_fp32 = True
    elif case == "ungated":
        args["moe_runner_config"].is_gated = False
    elif case == "ep":
        args["moe_runner_config"].num_experts = 512
    elif case == "router":
        args["moe_runner_config"].apply_router_weight_on_input = True
    elif case == "empty":
        args["hidden_states"].shape = (0, 2048)
    elif case == "width":
        args["w2"].shape = (256, 2048, 256)
    elif case == "topk":
        args["topk_output"] = (torch.ones(1, 4), torch.zeros(1, 4), None)
    elif case == "int8":
        args.update(use_fp8_w8a8=False, use_int8_w8a8=True)
    elif case == "unknown":
        vendor.get_aiter_moe_config = lambda **kw: (True, SimpleNamespace(solution_type="unknown"))
    assert aiter_moe.try_aiter_fused_moe(**args) is None


@pytest.mark.parametrize("solution", ["asm", "moe_c"])
def test_qwen4_native_config_wins(qwen4_call, solution):
    args, vendor, _ = qwen4_call
    native = SimpleNamespace(solution_type=solution)
    vendor.get_aiter_moe_config = lambda **kw: (True, native)
    assert aiter_moe.try_aiter_fused_moe(**args) is native


@pytest.mark.parametrize("solution", [None, "triton", "asm", "moe_c"])
def test_qwen4_tp4_uses_only_native_config(qwen4_call, solution, monkeypatch):
    args, vendor, _ = qwen4_call
    args["w1"].shape = (256, 256, 2048)
    args["w2"].shape = (256, 2048, 128)
    args["w1_scale"].shape = (256, 2, 16)
    args["w2_scale"].shape = (256, 16, 1)
    native = SimpleNamespace(solution_type=solution) if solution else None
    queries = []

    def lookup(**kwargs):
        queries.append(kwargs)
        return native is not None, native

    monkeypatch.setattr(vendor, "get_aiter_moe_config", lookup)
    monkeypatch.setattr(aiter_moe, "_qwen4_asm_config", lambda *a, **kw: pytest.fail("TP1 schedule"))
    result = aiter_moe.try_aiter_fused_moe(**args)
    assert [q["N1"] for q in queries] == [256]
    assert result is (native if solution in ("asm", "moe_c") else None)
