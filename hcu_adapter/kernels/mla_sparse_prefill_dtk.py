# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Framework-free FlashMLA sparse prefill ABI adapter (gathered BF16 KV).

No cache format conversion, RoPE or attention math lives here. Unsupported
metadata returns False before touching output; vendor launch errors propagate.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import sys

import torch

from hcu_adapter.infra.hcu_env import resolve

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

SUPPORTED_ARCHES = frozenset({'gfx936', 'gfx938'})
SUPPORTED_HEADS = frozenset({4, 8, 16, 64, 128})
_PREFILL_OUTPUT_TILE_BYTES = 128 * 1024**2
_MIN_RETRY_TILE_ROWS = 128
_ZERO_COPY_ENV = 'HCU_MLA_PREFILL_ZERO_COPY'
_ZERO_COPY_ROOT: ContextVar[torch.Tensor | None] = ContextVar(
    'hcu_mla_prefill_zero_copy_root', default=None)
_DSV4_ROWS = (2304, 4096)
_DSV4_DIRECT = ContextVar('hcu_dsv4_direct_mla', default=False)


def can_swap_prefill_output(output: torch.Tensor) -> bool:
    value, _ = resolve(_ZERO_COPY_ENV, host='vllm')
    return ((value or '').strip().lower()
            not in ('', '0', 'false', 'off', 'no', 'none', 'refused')
            and output.is_cuda and output.ndim == 3
            and output.shape[1:] == (64, 512) and output.dtype == torch.bfloat16
            and output._base is None and output.is_contiguous()
            and output.storage_offset() == 0
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing())


@contextmanager
def zero_copy_output_scope(root: torch.Tensor, *, dsv4_direct: bool = False):
    """Carry the exact PCP-owned output through the native prefill slices."""
    # Validate before Core takes temporary slices. In inference mode even
    # a same-sized alias can have _base=None; set_ would leave it stale.
    if dsv4_direct and (root is None or not can_swap_prefill_output(root)
                        or root.shape[0] not in _DSV4_ROWS or not _has_private_storage(root)):
        root = None
        dsv4_direct = False
    token = _ZERO_COPY_ROOT.set(root)
    direct = _DSV4_DIRECT.set(dsv4_direct)
    try:
        yield
    finally:
        _DSV4_DIRECT.reset(direct)
        _ZERO_COPY_ROOT.reset(token)


def _supported_device(q):
    if q.device.type != 'cuda' or torch.version.hip is None:
        return False
    return (torch.cuda.get_device_properties(q.device).gcnArchName.split(':')[0]
            in SUPPORTED_ARCHES)


if triton is not None:
    @triton.jit(do_not_specialize=['rows'])
    def _mask_prefill_selectors(indices, lengths, prepared, rows,
                                WIDTH: tl.constexpr, BLOCK_WIDTH: tl.constexpr):
        row = tl.program_id(0) * 4 + tl.arange(0, 4)
        col = tl.arange(0, BLOCK_WIDTH)
        length = tl.load(lengths + row, row < rows, other=0)
        offset = row[:, None].to(tl.int64) * WIDTH + col[None, :]
        in_bounds = (row[:, None] < rows) & (col[None, :] < WIDTH)
        value = tl.load(indices + offset, in_bounds & (col[None, :] < length[:, None]),
                        other=-1)
        tl.store(prepared + offset, value, in_bounds)
else:
    _mask_prefill_selectors = None


def _can_fuse_prefill_mask(q, dense, lengths, provider):
    if triton is None:
        return False
    vendor = sys.modules.get('flash_mla.flash_mla_interface')
    return (vendor is not None
            and provider is getattr(vendor, 'flash_mla_sparse_fwd', None)
            and q.shape[1] == 64
            # C128A at the first 32k chunk adds 256 compressed selectors
            # to the 128-token window. Only opt-in V4 supports this width.
            and (dense.shape[-1] in (128, 640)
                 or (dense.shape[-1] == 384 and _DSV4_DIRECT.get()))
            and dense.is_contiguous() and lengths.is_contiguous()
            and torch.cuda.get_device_properties(q.device).gcnArchName.split(':', 1)[0] == 'gfx938'
            and torch.cuda.current_device() == q.device.index
            and not torch.cuda.is_current_stream_capturing())


def _verified_output_provider(provider, q):
    # Only qualified DTK builds can transfer ownership of the sparse
    # output. Other implementations may recycle a private scratch tensor.
    vendor = sys.modules.get('flash_mla.flash_mla_interface')
    package = sys.modules.get('flash_mla')
    if (provider is not getattr(vendor, 'flash_mla_sparse_fwd', None)
            or provider is not getattr(package, 'flash_mla_sparse_fwd', None)):
        return False
    try:
        from flash_mla import version
    except ImportError:
        return False
    build = getattr(version, 'git_hash', None)
    allowed = build == '07ceff1' or (_DSV4_DIRECT.get() and build == '369f851')
    return (allowed
            and getattr(version, 'dtk', None) == '2610'
            and torch.cuda.get_device_properties(q.device).gcnArchName.split(':', 1)[0] == 'gfx938')


def _has_private_storage(result):
    # Inference tensors can hide views (_base is None). Reject both slices
    # of larger allocations and same-size aliases. Count before asking for
    # untyped_storage(): its Python wrapper can itself hold a reference.
    address = getattr(torch._C, '_storage_address', None)
    count = getattr(torch._C, '_storage_Use_Count', None)
    return (result.storage_offset() == 0 and result._base is None
            and address is not None and count is not None
            and count(address(result)) == 1
            and result.untyped_storage().nbytes() == result.numel() * result.element_size())


def _prefill_tile_rows(q):
    if q.device.type == 'cuda' and torch.cuda.get_device_properties(q.device).total_memory <= 96 * 1024**3:
        row_bytes = q.shape[1] * q.shape[2] * q.element_size()
        return min(q.shape[0], _PREFILL_OUTPUT_TILE_BYTES // row_bytes)
    return q.shape[0]


def _write_prefill_tile(q, kv, dense, lengths, columns, scale, sink, output, provider):
    if lengths is None:
        selectors = dense.clone()
    elif columns is None:
        rows, _, width = dense.shape
        selectors = torch.empty_like(dense, memory_format=torch.contiguous_format)
        _mask_prefill_selectors[(triton.cdiv(rows, 4),)](
            dense, lengths, selectors, rows, width, triton.next_power_of_2(width),
            num_warps=4)
    else:
        selectors = torch.where(columns[None, None, :] < lengths[:, None, None], dense, -1)
    result, _, _ = provider(q, kv, selectors, scale, 512, sink, lengths)
    root = _ZERO_COPY_ROOT.get()
    if (root is not None and output.shape == root.shape
            and output.stride() == root.stride()
            and output.device == root.device
            and output.data_ptr() == root.data_ptr()
            and result.shape == root.shape and result.stride() == root.stride()
            and result.dtype == root.dtype and result.device == root.device
            and _verified_output_provider(provider, q)
            and _has_private_storage(result)):
        root.set_(result)
    else:
        output.copy_(result)


def try_prefill(q, kv, indices, topk_length, scale, head_dim, nope_head_dim,
                rope_head_dim, attn_sink, output, ragged_indices=None,
                ragged_indptr=None, *, provider):
    """Adapt dense selectors without mutating caller indices or reading GPU data.

    The provider's optional topk_length can still read NaN padding in its tiled
    path. Mask inactive columns to -1 and pass lengths bounded to the selector width.
    Clone even without lengths: the vendor Python wrapper may sort in place.
    """
    if (ragged_indices is not None or ragged_indptr is not None
            or (head_dim, nope_head_dim, rope_head_dim) != (512, 448, 64)):
        return False
    if (q.ndim != 3 or kv.ndim != 3 or kv.shape[1:] != (1, 512)
            or q.shape[-1] != 512 or q.shape[0] == 0 or kv.shape[0] == 0
            or q.shape[1] not in SUPPORTED_HEADS or output.shape != q.shape
            or q.dtype != torch.bfloat16 or kv.dtype != q.dtype
            or output.dtype != q.dtype or kv.device != q.device
            or output.device != q.device or q.stride(-1) != 1
            or kv.stride(-1) != 1):
        return False
    if (indices is None or indices.ndim not in (2, 3)
            or indices.shape[0] != q.shape[0]
            or (indices.ndim == 3 and indices.shape[1] != 1)
            or indices.shape[-1] == 0 or indices.shape[-1] % 128
            or indices.dtype != torch.int32 or indices.device != q.device):
        return False
    if topk_length is not None and (
            topk_length.shape != (q.shape[0],) or topk_length.dtype != torch.int32
            or topk_length.device != q.device):
        return False
    if attn_sink is not None and (
            attn_sink.ndim != 1 or attn_sink.numel() < q.shape[1]
            or attn_sink.dtype != torch.float32 or attn_sink.device != q.device):
        return False
    if not _supported_device(q):
        return False

    dense = indices.reshape(q.shape[0], 1, -1)
    columns = None
    sink = None if attn_sink is None else attn_sink[:q.shape[1]].contiguous()
    tile_rows = _prefill_tile_rows(q)
    # Try one owned output first. On OOM retry at the original 2048-row
    # tile size, including the 256-row remainder for a 2304-row tail.
    root = _ZERO_COPY_ROOT.get()
    # Larger cards normally start with one full tile. Apply the same
    # selector and ownership gates to direct V4 output on every device.
    if _DSV4_DIRECT.get():
        tile_rows = min(tile_rows, 2048)
    full_rows = _DSV4_ROWS if _DSV4_DIRECT.get() else (4096,)
    if (tile_rows == 2048 and q.shape[0] in full_rows and q.shape[1:] == (64, 512)
            and root is not None and root.shape == output.shape
            and root.device == output.device and root.stride() == output.stride()
            and root.data_ptr() == output.data_ptr()
            and topk_length is not None and can_swap_prefill_output(root)
            and _verified_output_provider(provider, q)
            and _can_fuse_prefill_mask(q, dense, topk_length, provider)):
        tile_rows = q.shape[0]
    start = 0
    while start < q.shape[0]:
        end = min(start + tile_rows, q.shape[0])
        rows = slice(start, end)
        # Retry all per-tile allocations without advancing past a failed row.
        try:
            # A width-128 native selector can read past this row when given
            # a larger length, even after the indices have been masked.
            lengths = None if topk_length is None else topk_length[rows].clamp(0, dense.shape[-1])
            # Keep the fallback index across tiles, including provider OOM retries.
            if (lengths is not None and columns is None
                    and not _can_fuse_prefill_mask(q, dense[rows], lengths, provider)):
                columns = torch.arange(dense.shape[-1], device=q.device)
            _write_prefill_tile(q[rows], kv, dense[rows], lengths, columns,
                                scale, sink, output[rows], provider)
        except torch.OutOfMemoryError:
            if end - start <= _MIN_RETRY_TILE_ROWS:
                raise
            tile_rows = (2048 if end - start == 2304 and _DSV4_DIRECT.get()
                         else max(_MIN_RETRY_TILE_ROWS, (end - start) // 2))
        else:
            start = end
    return True
