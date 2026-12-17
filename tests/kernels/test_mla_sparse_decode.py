# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Packed sparse decode ABI/preparation contracts. CPU doubles prove no vendor math.

Run: HCU_ADAPTER_HOST=none pytest tests/kernels/test_mla_sparse_decode.py -q
The provider double is not evidence that the DTK kernel, Graph or model is correct.
"""
import math

import pytest
import torch

from hcu_adapter.kernels import mla_sparse_decode_dtk as kernel


def caches(pages=5, page=32, rows=4, width=128, device='cpu'):
    generator = torch.Generator().manual_seed(907)
    def pack():
        kv = (torch.randn(pages, page, 512, generator=generator) * .2).bfloat16()
        if torch.device(device).type == 'cuda':
            # Use the target's real writer for native tests. Identity RoPE and
            # no query norm keep this a finite KV packing fixture, not a model.
            from vllm import _custom_ops  # noqa: F401; registers the native op
            kv = kv.reshape(-1, 512).to(device)
            cache = torch.zeros((pages, page, 584), dtype=torch.uint8, device=device)
            positions = torch.arange(pages * page, device=device, dtype=torch.int64)
            cos_sin = torch.zeros((pages * page, 64), device=device)
            cos_sin[:, :32] = 1
            torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                torch.zeros((pages * page, 64, 512), dtype=torch.bfloat16, device=device),
                kv, cache.view(pages, -1), positions, positions, cos_sin,
                64, 1e-6, page, False, False)
            return cache
        # CPU recorder tests need valid storage, not a vendor quantizer. A
        # fixed scale of 1 is legal for these small finite inputs. Core stores
        # all page data first, followed by seven UE8M0 scales plus one pad.
        data = torch.cat((kv[..., :448].to(torch.float8_e4m3fn).view(torch.uint8),
                          kv[..., 448:].contiguous().view(torch.uint8)), dim=-1)
        scales = torch.full((pages, page, 8), 127, dtype=torch.uint8)
        return torch.cat((data.reshape(pages, -1), scales.reshape(pages, -1)),
                         dim=-1).reshape(pages, page, 584).to(device)
    return pack(), pack()


def selectors(rows, width, slots, device='cpu'):
    dense = (torch.arange(rows * width).reshape(rows, width) % slots).int().to(device)
    dense[:, 1] = dense[:, 0]          # Duplicates are distinct softmax entries.
    dense[:, 3] = -1                   # Invalid sentinels must be compacted away.
    dense[:, 5] = slots + 7            # Out-of-range sentinels too.
    lens = ((torch.arange(rows) * 13 % (width - 1)) + 4).clamp(max=width).int().to(device)
    return dense, lens


def unpack_cache(cache):
    """Independent CPU reader of Core's page-flat data and UE8M0 regions."""
    pages, page, _ = cache.shape
    flat = cache.cpu().reshape(pages, page * 584)
    data = flat[:, :page * 576].contiguous().reshape(pages, page, 576)
    scales = flat[:, page * 576:].contiguous().reshape(pages, page, 8)
    nope = data[..., :448].contiguous().view(torch.float8_e4m3fn).float()
    scale = torch.exp2(scales[..., :7].float() - 127).repeat_interleave(64, dim=-1)
    rope = data[..., 448:].contiguous().view(torch.bfloat16).float()
    return torch.cat((nope * scale, rope), dim=-1).reshape(-1, 512)


def test_selected_fixture_cache_contains_finite_kv():
    swa, extra = caches()
    ids, lens = selectors(4, 128, swa.shape[0] * swa.shape[1])
    for cache in (swa, extra):
        kv = unpack_cache(cache)
        for row in range(4):
            valid = ids[row, :lens[row]]
            valid = valid[(valid >= 0) & (valid < kv.shape[0])]
            assert torch.isfinite(kv[valid]).all()


def decode_reference(a):
    """FP64 dense attention over decoded KV, retaining duplicates and sink."""
    q = a['q'].cpu().double()
    banks = [(unpack_cache(a['swa_k_cache']).double(), a['swa_indices'], a['swa_lens'])]
    if not a['swa_only']:
        banks.append((unpack_cache(a['kv_cache']).double(), a['topk_indices'], a['topk_lens']))
    result = torch.zeros_like(q)
    for row in range(q.shape[0]):
        selected = []
        for kv, ids, lens in banks:
            ids = ids[row].cpu().reshape(-1)[:int(lens[row])]
            valid = ids[(ids >= 0) & (ids < kv.shape[0])].long()
            selected.append(kv[valid])
        keys = torch.cat(selected)
        scores = q[row] @ keys.T * a['scale']
        if a['attn_sink'] is not None:
            scores = torch.cat((scores, a['attn_sink'][:q.shape[1]].cpu().double()[:, None]), dim=-1)
            keys = torch.cat((keys, torch.zeros(1, 512, dtype=torch.float64)))
        if keys.shape[0]:
            result[row] = torch.softmax(scores, dim=-1) @ keys
    return result


def assert_decode_numerics(a):
    expected = decode_reference(a)
    actual = a['output'].cpu().double()
    assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
    error = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected).clamp_min(1e-12)
    cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    assert error <= .02, float(error)
    assert cosine >= .9999, float(cosine)
    assert (actual - expected).abs().max() <= .02


class Recorder:
    """Provider double: capture arguments, return a shaped result, never compute."""
    def __init__(self, rows, heads, native, fill=0.5):
        self.calls = []
        self.rows, self.heads, self.native, self.fill = rows, heads, native, fill

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        q = kwargs['q']
        out = torch.full((q.shape[0], 1, q.shape[2], 512), self.fill, dtype=q.dtype)
        return out, None


def factory():
    return (object(), None)


def epilogue(result, positions, cos_sin, rope_dim, data, scale):
    epilogue.calls.append((result.shape, positions.shape, rope_dim, data.shape, scale.shape))


epilogue.calls = []


def arguments(rows=4, heads=64, width=128, mxfp8=False, swa_only=False, device='cpu'):
    swa, extra = caches(rows=rows, width=width, device=device)
    dense, lens = selectors(rows, width, swa.shape[0] * swa.shape[1], device)
    q = torch.full((rows, heads, 512), .25, dtype=torch.bfloat16, device=device)
    base = dict(q=q, kv_cache=None if swa_only else extra, swa_k_cache=swa,
        swa_only=swa_only, topk_indices=None if swa_only else dense,
        topk_lens=None if swa_only else lens, swa_indices=dense, swa_lens=lens,
        swa_ragged_indices=None, swa_ragged_indptr=None,
        topk_ragged_indices=None, topk_ragged_indptr=None,
        attn_sink=torch.linspace(-1, 1, heads).float().to(device),
        scale=1 / math.sqrt(512), head_dim=512, nope_head_dim=448,
        rope_head_dim=64, output=None if mxfp8 else torch.full_like(q, 7.),
        extra_cache_nan_free=False, adaptive_splits=False,
        inv_rope_positions=torch.arange(rows, device=device).int() if mxfp8 else None,
        inv_rope_cos_sin_cache=torch.zeros(64, 64).float().to(device) if mxfp8 else None,
        output_mxfp8=(
            torch.zeros((rows, heads * 512), dtype=torch.float8_e4m3fn, device=device),
            torch.zeros((rows, heads * 16), dtype=torch.uint8, device=device),
        ) if mxfp8 else None)
    return base


@pytest.fixture
def admitted(monkeypatch):
    monkeypatch.setattr(kernel, '_supported_device', lambda q: True)
    epilogue.calls = []


@pytest.mark.parametrize('heads,native', [(4, 64), (64, 64), (128, 128), (16, 64)])
def test_head_padding_keeps_cache_bytes(admitted, heads, native):
    a = arguments(heads=heads)
    record = Recorder(a['q'].shape[0], heads, native)
    assert kernel.try_decode(**a, provider=record, metadata_factory=factory,
                             epilogue=epilogue) == 0
    call = record.calls[0]
    # No BF16 KV gather: the packed uint8 cache goes straight to the vendor.
    assert call['k_cache'].dtype == torch.uint8 and call['k_cache'].shape[2:] == (1, 584)
    assert call['is_fp8_kvcache'] is True
    assert call['q'].shape == (a['q'].shape[0], 1, native, 512)
    assert torch.equal(call['q'][:, 0, :heads], a['q'])
    assert torch.count_nonzero(call['q'][:, 0, heads:]) == 0
    assert call['attn_sink'].shape == (native,)
    assert torch.isinf(call['attn_sink'][heads:]).all()
    assert (call['attn_sink'][heads:] < 0).all()
    assert torch.equal(a['output'], torch.full_like(a['output'], .5))


def test_mxfp8_delegates_epilogue_and_returns_all_rows(admitted):
    a = arguments(heads=64, mxfp8=True)
    record = Recorder(a['q'].shape[0], 64, 64)
    assert kernel.try_decode(**a, provider=record, metadata_factory=factory,
                             epilogue=epilogue) == a['q'].shape[0]
    assert len(epilogue.calls) == 1
    shape, positions, rope_dim, data, scale = epilogue.calls[0]
    assert shape == (a['q'].shape[0], 64, 512) and rope_dim == 64
    assert positions == (a['q'].shape[0],) and data == a['output_mxfp8'][0].shape


def test_zero_rotation_is_a_success_not_a_fallback(admitted):
    a = arguments()
    record = Recorder(a['q'].shape[0], 64, 64)
    original = kernel.try_decode(**a, provider=record, metadata_factory=factory,
                                 epilogue=epilogue)
    assert original == 0 and original is not None and len(record.calls) == 1


def test_empty_rows_zero_their_output(admitted):
    a = arguments(rows=4)
    a['swa_lens'] = torch.zeros(4, dtype=torch.int32)
    a['topk_lens'] = torch.zeros(4, dtype=torch.int32)
    record = Recorder(4, 64, 64, fill=9.)
    assert kernel.try_decode(**a, provider=record, metadata_factory=factory,
                             epilogue=epilogue) == 0
    assert torch.count_nonzero(a['output']) == 0


def test_csr_selectors_are_repacked_without_host_reads(admitted):
    a = arguments(rows=3, width=128)
    slots = a['swa_k_cache'].shape[0] * a['swa_k_cache'].shape[1]
    dense, lens = selectors(3, 128, slots)
    rows, width = dense.shape
    flat = torch.full((rows * width,), -1, dtype=torch.int32)
    indptr = torch.empty(rows + 1, dtype=torch.int32)
    # Fill at the actual CSR offsets, leaving unused capacity at the end.
    indptr[0] = 0
    cursor = 0
    for row in range(rows):
        count = int(lens[row])
        flat[cursor:cursor + count] = dense[row, :count]
        cursor += count
        indptr[row + 1] = cursor
    a['swa_indices'] = None
    a['swa_lens'] = None
    a['swa_ragged_indices'] = flat
    a['swa_ragged_indptr'] = indptr
    record = Recorder(3, 64, 64)
    assert kernel.try_decode(**a, provider=record, metadata_factory=factory,
                             epilogue=epilogue) == 0
    got, got_lens = record.calls[0]['indices'], record.calls[0]['topk_length']
    expected_ids, expected_lens = kernel._selectors_eager(
        dense, lens, None, None, rows, slots)
    assert torch.equal(got, expected_ids)
    assert torch.equal(got_lens, expected_lens)


@pytest.mark.parametrize('change', ['dims', 'dtype', 'heads', 'cache_dtype', 'cache_rows',
                                    'adaptive', 'no_output', 'both_outputs', 'sink',
                                    'swa_missing', 'extra_missing', 'mxfp8_data',
                                    'mxfp8_scale', 'positions'])
def test_unsupported_falls_back_before_any_write(admitted, change):
    a = arguments(mxfp8=change.startswith('mxfp8') or change in ('positions', 'both_outputs'))
    if change == 'dims': a['head_dim'] = 576
    if change == 'dtype': a['q'] = a['q'].float(); a['output'] = a['output'].float()
    if change == 'heads':
        # 129 heads exceeds the validated native width (H64/H128).
        a['q'] = torch.zeros((4, 129, 512), dtype=torch.bfloat16)
        a['output'] = torch.zeros_like(a['q'])
    if change == 'cache_dtype': a['swa_k_cache'] = a['swa_k_cache'].view(torch.int8)
    if change == 'cache_rows': a['swa_k_cache'] = a['swa_k_cache'][:, :, :512]
    if change == 'adaptive': a['adaptive_splits'] = True
    if change == 'no_output': a['output'] = None
    if change == 'both_outputs':
        a['output'] = torch.zeros((4, 64, 512), dtype=torch.bfloat16)
    if change == 'sink': a['attn_sink'] = torch.zeros(1)
    if change == 'swa_missing': a['swa_indices'] = None
    if change == 'extra_missing': a['topk_indices'] = None
    if change == 'mxfp8_data':
        a['output_mxfp8'] = (torch.zeros(4, 64 * 512), a['output_mxfp8'][1])
    if change == 'mxfp8_scale':
        a['output_mxfp8'] = (a['output_mxfp8'][0], torch.zeros(4, 64))
    if change == 'positions': a['inv_rope_positions'] = None
    before = None if a['output'] is None else a['output'].clone()
    record = Recorder(4, 64, 64)
    assert kernel.try_decode(**a, provider=record, metadata_factory=factory,
                             epilogue=epilogue) is None
    assert record.calls == [] and epilogue.calls == []
    if before is not None:
        assert torch.equal(a['output'], before)


@pytest.mark.parametrize('field', ['swa_k_cache', 'kv_cache', 'inv_rope_positions',
                                   'inv_rope_cos_sin_cache', 'data', 'scales'])
def test_packed_decode_declines_negative_views_before_provider(admitted, field):
    a = arguments(mxfp8=True)
    if field in ('data', 'scales'):
        data, scales = a['output_mxfp8']
        a['output_mxfp8'] = ((torch._neg_view(data), scales) if field == 'data'
                             else (data, torch._neg_view(scales)))
    else:
        a[field] = torch._neg_view(a[field])
    record = Recorder(4, 64, 64)
    assert kernel.try_decode(**a, provider=record, metadata_factory=factory,
                             epilogue=epilogue) is None
    assert record.calls == [] and epilogue.calls == []


def test_swa_only_skips_the_extra_cache(admitted):
    a = arguments(swa_only=True)
    record = Recorder(a['q'].shape[0], 64, 64)
    assert kernel.try_decode(**a, provider=record, metadata_factory=factory,
                             epilogue=epilogue) == 0
    assert record.calls[0]['extra_k_cache'] is None
    assert record.calls[0]['extra_indices_in_kvcache'] is None


def test_vendor_errors_propagate(admitted):
    a = arguments()
    def broken(**kwargs): raise RuntimeError('vendor decode failure')
    with pytest.raises(RuntimeError, match='vendor decode failure'):
        kernel.try_decode(**a, provider=broken, metadata_factory=factory, epilogue=epilogue)
    assert torch.equal(a['output'], torch.full_like(a['output'], 7.))


def test_real_cpu_input_is_not_admitted():
    a = arguments()
    assert kernel.try_decode(**a, provider=Recorder(4, 64, 64),
                             metadata_factory=factory, epilogue=epilogue) is None


@pytest.mark.parametrize('versionless', [False, True])
@pytest.mark.parametrize('hoist', [False, True])
@pytest.mark.parametrize('swa_only', [False, True])
def test_inplace_selector_updates_within_one_forward(admitted, monkeypatch, versionless, hoist, swa_only):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import vllm.forward_context as context

    ctx = SimpleNamespace()
    monkeypatch.setattr(context, 'is_forward_context_available', lambda: True)
    monkeypatch.setattr(context, 'get_forward_context', lambda: ctx)
    monkeypatch.setenv('HCU_DISABLE_OPS', '' if hoist else 'vllm_mla_step_hoist')
    a = arguments(rows=1, heads=64, width=8, swa_only=swa_only)
    scope = torch.inference_mode if versionless else nullcontext
    with scope():
        a['swa_indices'] = torch.tensor([[1, 2]], dtype=torch.int32)
        a['swa_lens'] = torch.tensor([2], dtype=torch.int32)
        if not swa_only:
            a['topk_indices'] = torch.tensor([[3, 4]], dtype=torch.int32)
            a['topk_lens'] = torch.tensor([2], dtype=torch.int32)
        record = Recorder(1, 64, 64)
        for mutate in (False, False, True):
            if mutate:
                a['swa_indices'][0, 0] = 7
                a['swa_lens'].fill_(1)
                if not swa_only:
                    a['topk_indices'][0, 0] = 9
                    a['topk_lens'].fill_(1)
            assert kernel.try_decode(**a, provider=record, metadata_factory=factory,
                                     epilogue=epilogue) == 0
    assert record.calls[0]['indices'][0, 0, :2].tolist() == [1, 2]
    assert record.calls[0]['topk_length'].tolist() == [2]
    assert record.calls[2]['indices'][0, 0, :2].tolist() == [7, -1]
    assert record.calls[2]['topk_length'].tolist() == [1]
    reused = record.calls[0]['indices'] is record.calls[1]['indices']
    assert reused == (hoist and not versionless)
    if not swa_only:
        assert record.calls[2]['extra_indices_in_kvcache'][0, 0, :2].tolist() == [9, -1]
        assert record.calls[2]['extra_topk_length'].tolist() == [1]


@pytest.mark.parametrize('heads', [64, 128])
def test_decode_writeback_honors_negative_views_and_empty_rows(heads, monkeypatch):
    from hcu_adapter.kernels import mla_decode_io_triton as io

    if (not torch.cuda.is_available() or torch.version.hip is None
            or torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx938'):
        pytest.skip('requires gfx938 mask/copy kernel')
    a = arguments(rows=3, heads=heads)
    a = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in a.items()}
    # One SWA-only row, one extra-only row and one empty row.
    a['swa_lens'].copy_(torch.tensor([1, 0, 0], device='cuda'))
    a['topk_lens'].copy_(torch.tensor([0, 1, 0], device='cuda'))
    source = torch.full_like(a['q'], .5)
    backing = a['output']
    expected = source.clone()
    expected[2].zero_()
    calls = []
    raw_copy = io.try_mask_copy

    def track(*args):
        calls.append(raw_copy(*args))
        return calls[-1]

    def decode(value):
        def provider(**kwargs):
            return value.unsqueeze(1), None

        assert kernel.try_decode(**a, provider=provider, metadata_factory=factory,
                                 epilogue=epilogue) == 0

    monkeypatch.setattr(io, 'try_mask_copy', track)
    decode(source)
    assert calls == [True]
    assert torch.equal(backing, expected)

    # Even with an identity RoPE, both raw writeback paths must decline this
    # contiguous view. The fallback applies the logical sign exactly once.
    a['inv_rope_positions'] = torch.zeros(3, device='cuda', dtype=torch.int64)
    a['inv_rope_cos_sin_cache'] = torch.zeros(1, 64, device='cuda')
    a['inv_rope_cos_sin_cache'][:, :32] = 1
    a['output'] = torch._neg_view(backing)
    decode(source)
    assert torch.equal(a['output'], expected)
    assert torch.equal(backing, -expected)
    assert calls[-1] is False

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode(source)
    for value in (-.75, .25):
        source.fill_(value)
        backing.fill_(7.)
        graph.replay()
        expected[:2].fill_(value)
        assert torch.equal(a['output'], expected)

    a['output'] = backing
    decode(torch._neg_view(source))
    assert torch.equal(backing, -expected)
    assert calls[-1] is False

    # The lengths also enter the Triton kernel as raw pointers.
    lengths = torch.ones(3, device='cuda', dtype=torch.int32)
    negative = torch._neg_view(lengths)
    backing.fill_(7.)
    assert not raw_copy(source, backing, negative, None)
    assert not raw_copy(source, backing, lengths, negative)
    assert (backing == 7.).all()


@pytest.fixture
def native_provider():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip('requires native HCU; CPU doubles do not qualify vendor decode')
    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] not in ('gfx936', 'gfx938'):
        pytest.skip('packed decode candidate requires gfx936/gfx938')
    from flash_mla.flash_mla_interface import flash_mla_with_kvcache, get_mla_metadata
    return flash_mla_with_kvcache, get_mla_metadata


@pytest.mark.parametrize('heads', [64, 128])
def test_graph_builds_selectors_after_eager_warmup_in_same_forward(
        native_provider, heads, monkeypatch):
    from vllm.forward_context import ForwardContext, override_forward_context

    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    provider, meta = native_provider
    # Move the finite, independently packed fixture to HCU. This exercises
    # the native reader without depending on the installed KV writer.
    a = arguments(rows=8, heads=heads)
    a = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in a.items()}
    slots = a['swa_k_cache'].shape[0] * a['swa_k_cache'].shape[1]

    def run():
        assert kernel.try_decode(**a, provider=provider, metadata_factory=meta,
                                 epilogue=epilogue) == 0

    ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    with override_forward_context(ctx):
        run()
        assert ctx._hcu_mla_decode_step_cache['sel']
        graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        for graph in graphs:
            with torch.cuda.graph(graph):
                run()
        for step, graph in enumerate(graphs * 2, start=1):
            a['swa_indices'].add_(step).remainder_(slots)
            a['topk_lens'].add_(1)
            a['output'].fill_(7.)
            graph.replay()
            assert_decode_numerics(a)


@pytest.mark.xfail(
    strict=False,
    reason="known-baseline (2026-11-19): vllm _C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert "
           "registers but writes NOTHING on this stack (probed: cache nonzero bytes 0/93440), so the "
           "fixture cache is all zeros and both reference and output are zeros -> cosine 0/0, not an "
           "adapter read-path issue (triton and emu readers agree). Ledger: docs/tier-disposition.md.",
)
@pytest.mark.parametrize('heads', [64, 128])
def test_native_decode_graph_fresh_plans(native_provider, heads):
    provider, meta = native_provider
    rows, width = 8, 128
    a = arguments(rows=rows, heads=heads, device='cuda')
    swa, extra = caches(rows=rows, width=width, device='cuda')
    a['swa_k_cache'], a['kv_cache'] = swa, extra
    slots = swa.shape[0] * swa.shape[1]
    a['swa_indices'], a['swa_lens'] = selectors(rows, width, slots, 'cuda')
    a['topk_indices'], a['topk_lens'] = selectors(rows, width, extra.shape[0] * extra.shape[1], 'cuda')
    a['q'] = torch.randn(rows, heads, 512, device='cuda').bfloat16() * .2
    a['output'] = torch.zeros_like(a['q'])
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_inverse_rope_mxfp8_rows
    for _ in range(3):
        assert kernel.try_decode(**a, provider=provider, metadata_factory=meta,
                                 epilogue=rocm_inverse_rope_mxfp8_rows) == 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert kernel.try_decode(**a, provider=provider, metadata_factory=meta,
                                 epilogue=rocm_inverse_rope_mxfp8_rows) == 0
    graph.replay()
    assert_decode_numerics(a)
    for step in range(3):
        a['q'].add_(.03)
        a['swa_indices'].add_(step + 1).remainder_(slots)
        a['topk_lens'].add_(1)
        graph.replay()
        assert_decode_numerics(a)


@pytest.mark.parametrize('heads', [64, 128])
def test_native_decode_logical_views_match_materialized_inputs(native_provider, heads):
    from hcu_adapter.kernels.mla_decode_io_triton import native_query_and_sink

    provider, meta = native_provider
    a = arguments(rows=4, heads=heads)
    a = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in a.items()}
    a['swa_lens'][-1] = a['topk_lens'][-1] = 0
    q, sink = native_query_and_sink(a['q'], a['attn_sink'], heads)
    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] == 'gfx938':
        assert q.data_ptr() == a['q'].data_ptr()
        assert sink.data_ptr() == a['attn_sink'].data_ptr()

    def run():
        assert kernel.try_decode(**a, provider=provider, metadata_factory=meta,
                                 epilogue=epilogue) == 0

    run()
    assert_decode_numerics(a)
    expected = a['output'].clone()
    for key in ('q', 'attn_sink', 'swa_indices', 'swa_lens', 'topk_indices', 'topk_lens'):
        a[key] = torch._neg_view(-a[key])
    a['output'] = torch._neg_view(torch.full_like(expected, 7.))
    run()
    assert torch.equal(a['output'], expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for step in (1, 2):
        a['q'].add_(.125)
        a['attn_sink'].sub_(.25)
        a['swa_indices'].add_(step)
        a['topk_lens'][:-1].add_(1)
        graph.replay()
        assert_decode_numerics(a)


@pytest.mark.parametrize("extra_page", [32, 64])
def test_compact_verify_graph_reuses_rows_but_preserves_softmax(native_provider, extra_page):
    from hcu_adapter.kernels import mla_verify_gather_lightop as verify

    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938"):
        pytest.skip("compact verify is qualified for gfx938 only")
    op = getattr(pytest.importorskip("lightop"), "op", None)
    if not hasattr(op, "dsv4_gather_upconvert_dual_dedup_k_cache_paged"):
        pytest.skip("installed LightOp lacks dual dedup gather")
    plan = verify.prepare_verify_gather(torch.device("cuda:0"))
    assert plan is not None and plan.dedup
    provider, factory = native_provider
    rows = 72
    a = arguments(rows=rows, device="cuda")
    a["q"].normal_(std=.2)
    extra = caches(pages=7, page=extra_page, device="cuda")[1]
    # Pages may be interleaved with other layers in real KV allocations.
    storage = extra.new_full((extra.shape[0], 2, extra_page, 584), 255)
    a["kv_cache"] = storage[:, 1].copy_(extra)
    slots = extra.shape[0] * extra_page
    dense, lens = selectors(rows, 512, slots, "cuda")
    a.update(topk_indices=dense, topk_lens=lens)
    # Repeated rows, asymmetric bank lengths, sentinels and fully empty rows.
    a["swa_lens"][::3] = 0
    a["topk_lens"][::5] = 0
    a["topk_indices"][1:6].copy_(dense[:1].expand(5, -1))

    def run():
        with plan.capture(rows) as scope:
            for _ in range(2):
                assert kernel.try_decode(**a, provider=provider, metadata_factory=factory,
                                         epilogue=None) == 0
            assert scope.calls == 2
            banks = scope.banks
            assert set(banks) == {"swa", "topk"}
            assert banks["swa"][0] is not banks["topk"][0]

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for step in range(3):
        graph.replay()
        assert_decode_numerics(a)
        a["output"].fill_(float("nan"))
        a["q"].add_(.01)
        dense.add_(17).remainder_(slots)
        lens.copy_(lens.roll(1))
        a["swa_indices"].copy_(a["swa_indices"].roll(5, dims=0))
        a["kv_cache"].copy_(extra.roll(step + 1, dims=0))
