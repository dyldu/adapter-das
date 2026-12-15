# SPDX-License-Identifier: Apache-2.0
"""Grouped channel-INT8 output projection for gfx938."""
from functools import lru_cache

import torch
import triton
import triton.language as tl

from .indexer_topk_post_triton import _supported_device


@triton.jit
def _grouped_int8(codes, weight, row_scale, channel_scale, out, rows,
                  pitch: tl.constexpr, groups: tl.constexpr, rank: tl.constexpr,
                  width: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr):
    m = tl.program_id(0) * bm + tl.arange(0, bm)
    n = tl.program_id(1) * bn + tl.arange(0, bn)
    group = tl.program_id(2)
    k = tl.arange(0, bk)
    a = codes + (m[:, None] * groups + group) * pitch + k[None, :]
    b = weight + (group * rank + n[None, :]) * width + k[:, None]
    acc = tl.full((bm, bn), 0, tl.int32)
    for tile in range(tl.cdiv(width, bk)):
        live_k = (width % bk == 0) | (tile * bk + k < width)
        live_n = (rank % bn == 0) | (n < rank)
        av = tl.load(a, (m[:, None] < rows) & live_k[None, :], other=0)
        bv = tl.load(b, live_k[:, None] & live_n[None, :], other=0)
        acc = tl.dot(av, bv, acc)
        a += bk
        b += bk
    xs = tl.load(row_scale + m * groups + group, m < rows, other=0)
    ws = tl.load(channel_scale + group * rank + n, (rank % bn == 0) | (n < rank), other=0)
    v = acc.to(tl.float32) * xs[:, None] * ws[None, :]
    tl.store(out + (m[:, None] * groups + group) * rank + n[None, :], v,
             (m[:, None] < rows) & ((rank % bn == 0) | (n < rank))[None, :])


@lru_cache(maxsize=1)
def _quantizer():
    try:
        from lightop._lmslim_native.layers.gemm.int8_utils import _per_token_quant_int8
    except ImportError:
        return None
    if (not isinstance(_per_token_quant_int8, triton.runtime.JITFunction)
            or _per_token_quant_int8.arg_names != ['x_ptr', 'xq_ptr', 'scale_ptr', 'stride_x',
                                                   'stride_xq', 'N', 'BLOCK']):
        return None
    return _per_token_quant_int8


def supports_grouped_projection(device):
    return device.type == 'cuda' and _supported_device(device.index)


def _quantize_wo_a(x, quantize, pitch):
    # A 4096-row PCP8 step has 32768 independent reductions. Two
    # wavefronts per row reduce cross-wave synchronization on gfx938.
    rows = x.shape[0]
    codes = torch.empty((rows * 8, pitch), dtype=torch.int8, device=x.device)
    scales = torch.empty(rows * 8, dtype=torch.float32, device=x.device)
    quantize[(rows * 8,)](x, codes, scales, 4096, pitch, 4096, 4096,
                          num_warps=2 if rows == 4096 else 8, num_stages=1)
    return codes, scales


def try_grouped_projection(x, weight, scale):
    if (not x.is_cuda or x.ndim != 3 or x.shape[1:] != (8, 4096)
            or not 128 <= x.shape[0] <= 16384 or not x.is_contiguous()
            or x.dtype != torch.bfloat16 or weight.shape != (8192, 4096)
            or weight.dtype != torch.int8 or not weight.is_contiguous()
            or scale.shape != (8192, 1) or scale.dtype != torch.float32 or not scale.is_contiguous()
            or x.device != weight.device or x.device != scale.device
            or not _supported_device(x.device.index)):
        return None
    quantize = _quantizer()
    if quantize is None:
        return None
    rows = x.shape[0]
    # The 64-byte pad breaks the 32 KiB row stride on full prefill batches.
    pitch = 4160 if rows >= 2048 else 4096
    codes, scales = _quantize_wo_a(x, quantize, pitch)
    out = x.new_empty((rows, 8, 1024))
    # For exactly one 128-row block, a narrower output tile increases
    # parallelism and the longer reduction tile reduces loop iterations.
    # A padded 257-row replay also benefits from the narrower output tile.
    bn, bk = (128, 128) if rows in (128, 257) else (256, 64)
    _grouped_int8[(triton.cdiv(rows, 128), triton.cdiv(1024, bn), 8)](
        codes, weight, scales, scale, out, rows, pitch, 8, 1024, 4096, 128, bn, bk,
        num_warps=8, matrix_instr_nonkdim=16)
    return out


def grouped_projection(x, weight, scale):
    from lightop.quant import per_token_quant_int8

    rows, groups, width = x.shape
    rank = weight.shape[0] // groups
    result = x.new_empty((rows, groups, rank))
    if rows:
        quantize = None
        if (x.shape == (4096, 8, 4096) and rank == 1024 and x.is_contiguous()
                and x.dtype == torch.bfloat16 and supports_grouped_projection(x.device)):
            quantize = _quantizer()
        if quantize is None:
            codes, scales = per_token_quant_int8(x.reshape(rows * groups, width).contiguous())
        else:
            codes, scales = _quantize_wo_a(x, quantize, width)
        # A full 32K-token PCP8 prefill step supplies 4096 rows per rank.
        # Wider tiles reuse activations across more output channels on gfx938.
        if rows >= 512 and (groups, rank, width) == (8, 1024, 4096) and _supported_device(x.device.index):
            bm, bn, bk, warps = 128, 256, 64, 8
        elif (rows, groups, rank, width) == (257, 8, 1024, 4096) and _supported_device(x.device.index):
            # Bounded replay has only three row tiles. A shorter reduction
            # tile retains INT32 accumulation and is faster on gfx938.
            bm, bn, bk, warps = 128, 128, 128, 8
        elif width >= 256 and rank >= 64 and _supported_device(x.device.index):
            # Decode and its padded verification rows benefit from a longer
            # integer reduction tile. Grow the row tile with the workload so
            # weights are reused instead of reloaded for every 32-row block.
            # This changes scheduling only; quantization and scale order stay
            # identical, including masked row/channel/reduction tails.
            bm = min(128, max(16, triton.next_power_of_2(rows)))
            bn = 64 if bm <= 64 else 128
            processors = torch.cuda.get_device_properties(x.device).multi_processor_count
            while (bm > 16 and
                   groups * triton.cdiv(rows, bm) * triton.cdiv(rank, bn) < processors):
                bm //= 2
                if bm <= 64:
                    bn = 64
            bk = min(256, max(64, triton.next_power_of_2(width) // 16))
            if (bk == 64 or
                    groups * triton.cdiv(rows, bm) * triton.cdiv(rank, bn) < processors):
                # Few independent groups/channels cannot fill the device with
                # wide tiles. Short reductions also favor the smaller row tile.
                bm, bn, bk, warps = 32, 64, 64, 4
            else:
                warps = 4 if bm <= 64 else 8
        else:
            bm, bn, bk, warps = 32, 64, 64, 4
        _grouped_int8[(triton.cdiv(rows, bm), triton.cdiv(rank, bn), groups)](
            codes, weight, scales, scale, result, rows, width, groups, rank, width, bm, bn, bk,
            num_warps=warps)
    return result
