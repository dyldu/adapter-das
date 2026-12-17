# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Scoped V4.1 verify gather for the native paged sparse decode bridge.

The 32-slot SWA pages are not LightOp's 256-slot combined layout. Its dual
gather entry accepts both actual page sizes and pitches. Keep the two compact
index spaces separate all the way into BF16 FlashMLA. Each selected entry keeps its
original attention weight, including duplicates.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import logging
import os
import weakref

import torch


_LOG = logging.getLogger('vllm.hcu_adapter')
_SCOPE = ContextVar("hcu_mla_verify", default=None)
_MAX_SLOTS = 1 << 24
_PLANS = {}


@dataclass
class _Scratch:
    op: object
    provider: object
    factory: object
    rows: int
    stream: object
    dedup: bool
    banks: dict = field(default_factory=dict)
    calls: int = 0

    def bank(self, name, cache, ids, lengths):
        page = cache.shape[1]
        dst = cache.new_empty((self.rows, ids.shape[2], 1, 512), dtype=torch.bfloat16)
        args = (cache.unsqueeze(2), ids[:, 0], lengths, dst, torch.empty_like(ids), page)
        if not self.dedup:
            return args
        slots = cache.shape[0] * page
        table = self.banks.get(name)
        if table is None or table[0].numel() < slots:
            # Always record initialization in this graph. Two int64 epoch
            # counters per pool let subsequent layers reuse the same table.
            table = (cache.new_zeros(slots, dtype=torch.long),
                     cache.new_zeros(2, dtype=torch.long))
            self.banks[name] = table
        return (*args, *table)


@dataclass(frozen=True)
class VerifyGather:
    """A qualified vendor pair. Only a target verify capture may opt in."""
    op: object
    provider: object
    factory: object
    device: torch.device
    dedup: bool = False

    @contextmanager
    def capture(self, rows):
        # A fresh scope per warmup and per real capture prevents graph-pool
        # allocations from escaping to another replay or stream.
        scope = _Scratch(self.op, self.provider, self.factory, rows,
                         torch.cuda.current_stream(self.device), self.dedup)
        token = _SCOPE.set(scope)
        try:
            yield scope
        finally:
            _SCOPE.reset(token)


def _matches(config):
    model = getattr(config, 'model_config', None)
    spec = getattr(config, 'speculative_config', None)
    parallel = getattr(config, 'parallel_config', None)
    mode = getattr(getattr(config, 'compilation_config', None), 'cudagraph_mode', None)
    return (
        getattr(getattr(model, 'hf_config', None), 'model_type', None) == 'deepseek_v41'
        and getattr(model, 'quantization', None) == 'hcu_dsv41_ct_w4a8'
        and getattr(model, 'dtype', None) == torch.bfloat16
        and getattr(config, 'use_v2_model_runner', False)
        and not getattr(model, 'enforce_eager', False)
        and not getattr(model, 'enable_sleep_mode', False)
        and getattr(config, 'lora_config', None) is None
        and getattr(mode, 'name', '') in ('FULL_DECODE_ONLY', 'FULL_AND_PIECEWISE')
        and getattr(parallel, 'data_parallel_size', None) == 8
        and getattr(parallel, 'data_parallel_size_local', None) == 8
        and getattr(parallel, 'enable_expert_parallel', False)
        and getattr(parallel, 'all2all_backend', None) == 'deepep_low_latency'
        and all(getattr(parallel, field, None) == 1 for field in (
            'tensor_parallel_size', 'pipeline_parallel_size',
            'prefill_context_parallel_size', 'decode_context_parallel_size'))
        and not any(getattr(parallel, field, False) for field in (
            'enable_dbo', 'use_ubatching', 'enable_elastic_ep'))
        and getattr(spec, 'method', None) == 'dspark'
        and getattr(spec, 'num_speculative_tokens', None) == 5
        and getattr(spec, 'draft_sample_method', None) == 'probabilistic'
        and not getattr(spec, 'num_speculative_tokens_per_batch_size', None)
        and not getattr(spec, 'enable_adaptive_verification', False)
    )


def qualify_verify_gather(config, device):
    """Bind the preflight to the exact V2 compilation owner, without holding its layers."""
    owner = getattr(config, 'compilation_config', None)
    layers = getattr(owner, 'static_forward_context', None)
    if not isinstance(layers, dict):
        return
    key = os.getpid(), id(layers)
    _PLANS.pop(key, None)
    if not _matches(config):
        return
    from vllm import envs
    if envs.VLLM_BATCH_INVARIANT:
        return

    def forget(ref):
        if _PLANS.get(key, (None,))[0] is ref:
            _PLANS.pop(key, None)

    try:
        ref = weakref.ref(owner, forget)
    except TypeError:
        return
    plan = prepare_verify_gather(device)
    if plan is not None:
        _PLANS[key] = ref, plan
        _LOG.info("Qualified V4.1 DSpark compact KV gather on %s, dedup=%s", device, plan.dedup)


def _capture_context(q):
    if (not _PLANS or not q.is_cuda or q.device.index != torch.cuda.current_device()
            or not torch.cuda.is_current_stream_capturing()):
        return None
    from vllm.forward_context import get_forward_context, is_forward_context_available
    return get_forward_context() if is_forward_context_available() else None


def _capture_scope(q):
    ctx = _capture_context(q)
    if ctx is None:
        return None
    # v0.33 V2 records the FULL model with runtime mode NONE, using a fresh
    # ForwardContext per capture. Its warmup has the same mode but no capture.
    if (getattr(ctx.cudagraph_runtime_mode, 'name', None) not in ('NONE', 'FULL')
            or ctx.ubatch_slices is not None or not isinstance(ctx.attn_metadata, dict)):
        return None
    # V2 passes None for FULL capture, but set_forward_context constructs a
    # BatchDescriptor whenever num_tokens is given. Validate the actual token
    # count and use SWA metadata below to distinguish target from draft.
    rows = q.shape[0]
    desc = ctx.batch_descriptor
    if desc is not None and (
            getattr(desc, 'num_tokens', None) != rows
            or getattr(desc, 'num_reqs', None) not in (None, rows // 6)
            or getattr(desc, 'has_lora', False) or getattr(desc, 'num_active_loras', 0)):
        return None
    layers = ctx.no_compile_layers
    entry = _PLANS.get((os.getpid(), id(layers)))
    if entry is None:
        return None
    ref, plan = entry
    owner = ref()
    if (owner is None or owner.static_forward_context is not layers or plan.device != q.device):
        return None
    scope = getattr(ctx, '_hcu_mla_verify_scope', None)
    if scope is not None:
        return scope
    # Target verification has one anchor and five proposals. The DFlash
    # proposal graph has five rows per request and must not enter this path.
    swa = next((meta for key, meta in ctx.attn_metadata.items()
                if isinstance(key, str) and key.endswith('.swa_cache')), None)
    if (getattr(swa, 'num_decodes', None) != rows // 6
            or getattr(swa, 'num_decode_tokens', None) != rows
            or getattr(swa, 'num_prefill_tokens', None) != 0):
        return None
    scope = _Scratch(plan.op, plan.provider, plan.factory, rows,
                     torch.cuda.current_stream(q.device), plan.dedup)
    ctx._hcu_mla_verify_scope = scope
    return scope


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
    if not 60 <= q.shape[0] <= 252 or q.shape[0] % 6:
        return None
    scope = _SCOPE.get() or _capture_scope(q)
    if (scope is None or scope.provider is not provider or scope.factory is not factory
            or not q.is_cuda or q.shape != (scope.rows, 64, 512)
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
def prepare_verify_gather(device, *, allow_dedup=True):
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
        provider, factory = _native_provider()
    except (AttributeError, ImportError, OSError):
        return None
    return _select_gather(op, provider, factory, device, allow_dedup)


def _select_gather(op, provider, factory, device, allow_dedup):
    # Keep the original compact implementation when an older LightOp build
    # lacks dedup or when the capability probe rejects its ABI or numerics.
    if allow_dedup:
        gather = getattr(op, 'dsv4_gather_upconvert_dual_dedup_k_cache_paged', None)
        if callable(gather):
            plan = _probe(VerifyGather(gather, provider, factory, device, dedup=True))
            if plan is not None:
                return plan
    gather = getattr(op, 'dsv4_gather_upconvert_dual_k_cache_paged', None)
    if callable(gather):
        return _probe(VerifyGather(gather, provider, factory, device))
    return None


def _probe(plan):
    with torch.cuda.device(plan.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        return _check_numerics(plan)


def _check_numerics(plan):
    provider, factory, device = plan.provider, plan.factory, plan.device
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
        _LOG.warning("V4.1 compact verify unavailable (dedup=%s): %s", plan.dedup, error)
        return None
    except RuntimeError as error:
        # Some older vendor builds expose this ABI but reject sparse
        # BF16 in a host-side capability check. Never hide device errors.
        if not _unsupported_layout(error):
            raise
        _LOG.warning("V4.1 compact verify unavailable (dedup=%s): %s", plan.dedup, error)
        return None
    if (not isinstance(out, torch.Tensor) or out.shape != (60, 1, 64, 512)
            or out.dtype != q.dtype or out.device != q.device
            or not torch.allclose(out[..., :448].float(), torch.full_like(
                out[..., :448], 5 / 3, dtype=torch.float32), atol=0.01, rtol=0)
            or torch.count_nonzero(out[..., 448:]).item()):
        _LOG.warning("V4.1 compact verify probe mismatch (dedup=%s)", plan.dedup)
        return None
    return plan
