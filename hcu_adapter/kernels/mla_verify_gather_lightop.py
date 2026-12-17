# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Scoped V4.1 verify gather for the native paged sparse decode bridge.

The 32-slot SWA pages are not LightOp's 256-slot combined layout. Its dual
dedup entry accepts both actual page sizes and pitches. Keep the two compact
index spaces separate all the way into BF16 FlashMLA. Repeated *attention*
entries are preserved, even when their physical rows are decoded only once.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import logging

import torch


_LOG = logging.getLogger(__name__)
_SCOPE = ContextVar("hcu_mla_verify", default=None)
_MAX_SLOTS = 1 << 24


@dataclass
class _Scratch:
    op: object
    provider: object
    factory: object
    rows: int
    stream: object
    banks: dict = field(default_factory=dict)
    calls: int = 0

    def bank(self, name, cache, ids, lengths):
        page = cache.shape[1]
        slots = cache.shape[0] * page
        table = self.banks.get(name)
        if table is None or table[0].numel() < slots:
            # Always record initialization in this graph. Two int64 epoch
            # counters per pool let subsequent layers reuse the same table.
            table = (cache.new_zeros(slots, dtype=torch.long),
                     cache.new_zeros(2, dtype=torch.long))
            self.banks[name] = table
        dst = cache.new_empty((self.rows, ids.shape[2], 1, 512), dtype=torch.bfloat16)
        return (cache.unsqueeze(2), ids[:, 0], lengths, dst,
                torch.empty_like(ids), page, *table)


@dataclass(frozen=True)
class VerifyGather:
    """A qualified vendor pair. Only a target verify capture may opt in."""
    op: object
    provider: object
    factory: object
    device: torch.device

    @contextmanager
    def capture(self, rows):
        # A fresh scope per warmup and per real capture prevents graph-pool
        # allocations or epochs from escaping to another replay or stream.
        scope = _Scratch(self.op, self.provider, self.factory, rows,
                         torch.cuda.current_stream(self.device))
        token = _SCOPE.set(scope)
        try:
            yield scope
        finally:
            _SCOPE.reset(token)


def _supported(cache, ids, lengths, width, rows, device):
    # The outer decode bridge has already validated uint8, page pitch and
    # device. IDs are produced by the dense/CSR selector compaction kernels.
    return (cache.shape[1] in (32, 64) and cache.stride(0) % 16 == 0
            and cache.data_ptr() % 16 == 0
            and 0 < cache.shape[0] * cache.shape[1] <= _MAX_SLOTS
            and ids.shape == (rows, 1, width) and lengths.shape == (rows,)
            and all(t.dtype == torch.int32 and t.device == device
                    and not t.is_neg() and t.is_contiguous() for t in (ids, lengths)))


def try_gather(q, main, extra, main_ids, extra_ids, main_lens, extra_lens, provider, factory):
    scope = _SCOPE.get()
    if (scope is None or scope.provider is not provider or scope.factory is not factory
            or not q.is_cuda or q.shape != (scope.rows, 64, 512)
            or not 60 <= scope.rows <= 252 or scope.rows % 6
            or main_ids.shape[-1] not in (128, 192)
            or not _supported(main, main_ids, main_lens, main_ids.shape[-1], scope.rows, q.device)
            or not _supported(extra, extra_ids, extra_lens, 512, scope.rows, q.device)
            or torch.cuda.current_stream(q.device) != scope.stream):
        return None
    a = scope.bank('swa', main, main_ids, main_lens)
    b = scope.bank('topk', extra, extra_ids, extra_lens)
    # Once dispatched, vendor errors must propagate. Never retry a device fault.
    scope.op(*a, *b)
    scope.calls += 1
    return a[3].squeeze(2), b[3].squeeze(2), a[4], b[4]


def _unsupported_layout(error):
    message = str(error).lower().splitlines()
    return (not isinstance(error, torch.OutOfMemoryError) and bool(message)
            and any(tag in message[0] for tag in ('bf16', 'bfloat16', 'k_cache', 'kvcache'))
            and any(tag in message[0] for tag in ('not support', 'unsupported', 'only support'))
            and 'hip error' not in message[0] and 'cuda error' not in message[0])


@torch.inference_mode()
def prepare_verify_gather(device):
    """Check the installed LightOp/FlashMLA pair outside capture, once per runner."""
    from hcu_adapter.bridges.vllm_flashmla_decode import selected_mode, _native_provider

    if selected_mode() != 'native' or torch.version.hip is None:
        return None
    device = torch.device(device)
    props = torch.cuda.get_device_properties(device)
    if getattr(props, 'gcnArchName', '').split(':')[0] != 'gfx938':
        return None
    try:
        from lightop import op
        gather = op.dsv4_gather_upconvert_dual_dedup_k_cache_paged
        provider, factory = _native_provider()
    except (AttributeError, ImportError, OSError):
        return None
    if not callable(gather):
        return None
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return None
        plan = VerifyGather(gather, provider, factory, device)
        # Equal physical IDs in different pools must not alias. With q=0
        # the three valid entries have equal mass, including duplicate #1.
        q = torch.zeros(60, 64, 512, device=device, dtype=torch.bfloat16)
        caches, ids, lengths = [], [], []
        for page, width, count, fp8 in ((32, 128, 2, 56), (64, 512, 1, 68)):
            raw = torch.zeros(2, page * 584, dtype=torch.uint8, device=device)
            raw[:, :page * 576].view(2, page, 576)[..., :448].fill_(fp8)
            raw[:, page * 576:].fill_(127)
            caches.append(raw.view(2, page, 584))
            ids.append(torch.ones(60, 1, width, device=device, dtype=torch.int32))
            lengths.append(torch.full((60,), count, device=device, dtype=torch.int32))
        try:
            with plan.capture(60):
                a, b, ia, ib = try_gather(q, *caches, *ids, *lengths, provider, factory)
            out, _ = provider(
                q=q.unsqueeze(1), k_cache=a.unsqueeze(2),
                extra_k_cache=b.unsqueeze(2), indices=ia, extra_indices_in_kvcache=ib,
                topk_length=lengths[0], extra_topk_length=lengths[1],
                block_table=None, cache_seqlens=None, head_dim_v=512,
                tile_scheduler_metadata=factory()[0], is_fp8_kvcache=False, causal=False)
        except (TypeError, NotImplementedError, AssertionError) as error:
            _LOG.warning("V4.1 compact verify unavailable, retaining FP8: %s", error)
            return None
        except RuntimeError as error:
            # Some older vendor builds expose this ABI but reject sparse
            # BF16 in a host-side capability check. Never hide device errors.
            if not _unsupported_layout(error):
                raise
            _LOG.warning("V4.1 compact verify unavailable, retaining FP8: %s", error)
            return None
        if (not isinstance(out, torch.Tensor) or out.shape != (60, 1, 64, 512)
                or out.dtype != q.dtype or out.device != q.device
                or not torch.allclose(out[..., :448].float(), torch.full_like(
                    out[..., :448], 5 / 3, dtype=torch.float32), atol=0.01, rtol=0)
                or torch.count_nonzero(out[..., 448:]).item()):
            _LOG.warning("V4.1 compact verify probe mismatch, retaining FP8")
            return None
        return plan
