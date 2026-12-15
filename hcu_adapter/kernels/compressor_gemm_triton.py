# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Split-K Triton BF16xBF16->FP32 GEMM for DeepSeek-V4.1 compressor projection.

Replaces rocBLAS BSS MT128x128x32 (GSU1, ~81-95 us on gfx938) on
(M, 5120) @ (N, 5120)^T -> FP32 (N in {512, 1024}, M <= 256) with a
two-stage Split-K Triton GEMM (~13.8-16.3 us at M=30, 5.0-5.9x).
The fixed reduction order is independent of the batch size within this
contract. Floating-point results can still differ from native torch.mm.
"""
import os

import torch
import triton
import triton.language as tl


# Also used by the Plugin to distinguish older, batch-dependent providers.
# Changing the partition at M=65/129 could change the same token's Top-K.
SPLIT_K = 8


@triton.jit
def _bf16_fp32_splitk_kernel(
    A_ptr, B_ptr, P_ptr,
    M, N: tl.constexpr, K: tl.constexpr,
    stride_am, stride_bk, stride_bn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    offs_k = tl.arange(0, BK).to(tl.int64)
    m_mask = offs_m < M
    k_per_split = K // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    a_ptrs = A_ptr + offs_m[:, None] * stride_am + (k_start + offs_k[None, :])
    b_ptrs = B_ptr + (k_start + offs_k[:, None]) * stride_bk + offs_n[None, :] * stride_bn
    for _ in range(0, k_per_split, BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc=acc)
        a_ptrs += BK
        b_ptrs += BK * stride_bk
    p_ptrs = P_ptr + (pid_k.to(tl.int64) * M + offs_m[:, None]) * N + offs_n[None, :]
    tl.store(p_ptrs, acc, mask=m_mask[:, None])


@triton.jit
def _splitk_reduce_fp32_kernel(
    P_ptr, C_ptr, M, N: tl.constexpr, SPLIT_K: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(P_ptr + (k * M + pid_m) * N + offs_n)
    tl.store(C_ptr + pid_m * N + offs_n, acc)


def _batch_invariant_enabled():
    try:
        import vllm.envs as envs
        if getattr(envs, 'VLLM_BATCH_INVARIANT', False):
            return True
    except ImportError:
        pass
    raw = os.getenv('VLLM_BATCH_INVARIANT', '0').strip().lower()
    return raw not in ('', '0', 'false', 'no', 'off')


def supported(x, weight):
    """Admit gfx938 Decode compressor shapes (M <= 256, K=5120, N in {512, 1024})."""
    if (_batch_invariant_enabled()
            or not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor)
            or torch.is_grad_enabled() or torch.is_autocast_enabled('cuda')
            or x.ndim != 2 or weight.ndim != 2
            or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not x.is_cuda or weight.device != x.device
            or x.is_neg() or weight.is_neg()
            or not x.is_contiguous() or not weight.is_contiguous()
            or not 0 < x.shape[0] <= 256
            or x.shape[1] != 5120 or weight.shape[1] != 5120
            or weight.shape[0] not in (512, 1024)):
        return False
    props = torch.cuda.get_device_properties(x.device)
    return (torch.version.hip is not None
            and props.gcnArchName.split(':')[0] == 'gfx938')


def bf16_to_fp32_mm(x, weight):
    """Compute ``torch.mm(x, weight.T, out_dtype=torch.float32)`` via Split-K Triton."""
    if not supported(x, weight):
        raise ValueError('Unsupported compressor BF16->FP32 GEMM contract')
    m, k = x.shape
    n = weight.shape[0]
    bm, bn, bk = 32, 64, 64
    part = torch.empty((SPLIT_K, m, n), dtype=torch.float32, device=x.device)
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    _bf16_fp32_splitk_kernel[(triton.cdiv(m, bm), n // bn, SPLIT_K)](
        x, weight, part, m, n, k,
        x.stride(0), 1, weight.stride(0),
        BM=bm, BN=bn, BK=bk, SPLIT_K=SPLIT_K,
        num_warps=4, matrix_instr_nonkdim=16,
    )
    _splitk_reduce_fp32_kernel[(m, n // 128)](
        part, out, m, n, SPLIT_K=SPLIT_K, BN=128, num_warps=2,
    )
    return out
