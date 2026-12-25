# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Sparse prefill ABI contracts. CPU doubles do NOT qualify the DTK kernel.

Run CPU wiring/preparation: pytest tests/kernels/test_mla_sparse_prefill.py -k 'not native'
Run native numerical/Graph gates on an idle HCU: pytest tests/kernels/test_mla_sparse_prefill.py -k native -v
Reference: FP32 dot/softmax, explicit zero-valued sink, duplicate selectors retained.
"""
import math

import pytest
import torch

from hcu_adapter.kernels import mla_sparse_prefill_dtk as kernel


def inputs(rows=3, heads=4, width=128, kv_rows=129, device='cpu', lengths=True):
    generator = torch.Generator().manual_seed(311)
    q = (torch.randn(rows, heads, 512, generator=generator) * .3).bfloat16().to(device)
    kv = (torch.randn(kv_rows, 1, 512, generator=generator) * .3).bfloat16().to(device)
    ids = (torch.arange(rows * width).reshape(rows, width) % (kv_rows - 1)).int().to(device)
    ids[:, 1] = ids[:, 0]  # Keep duplicated entries in the softmax multiset.
    ids[:, 3] = -1
    lens = ((torch.arange(rows) * 7 % (width - 1)) + 5).clamp(max=width).int().to(device)
    sink = torch.linspace(-1, 1, heads + 4, device=device)[::1]
    return dict(q=q, kv=kv, indices=ids, topk_length=lens if lengths else None,
                scale=1 / math.sqrt(512), head_dim=512, nope_head_dim=448,
                rope_head_dim=64, attn_sink=sink, output=torch.full_like(q, 9.))


def reference(a):
    q, kv = a['q'].cpu().float(), a['kv'].cpu().float()
    ids = a['indices'].cpu().reshape(q.shape[0], -1)
    lens = a['topk_length']
    sink = a['attn_sink']
    result = torch.empty_like(q)
    for row in range(q.shape[0]):
        limit = ids.shape[1] if lens is None else int(lens[row])
        valid = [int(x) for x in ids[row, :limit] if 0 <= int(x) < kv.shape[0]]
        keys = kv[valid, 0]
        scores = q[row] @ keys.T * a['scale']
        values = keys
        if sink is not None:
            scores = torch.cat((scores, sink[:q.shape[1]].cpu()[:, None]), dim=1)
            values = torch.cat((values, torch.zeros(1, 512)), dim=0)
        result[row] = torch.nan_to_num(torch.softmax(scores, dim=-1)) @ values
    return result


def vector_provider(q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None):
    """CPU provider double: independent vectorization of vendor input contract."""
    flat = indices[:, 0].long()
    valid = (flat >= 0) & (flat < kv.shape[0])
    if topk_length is not None:
        valid &= torch.arange(flat.shape[1])[None, :] < topk_length[:, None]
    bank = kv[:, 0][flat.clamp(0, kv.shape[0] - 1)].float()
    bank = torch.where(valid[..., None], bank, 0.)
    scores = torch.einsum('mhd,mkd->mhk', q.float(), bank) * sm_scale
    scores.masked_fill_(~valid[:, None, :], -torch.inf)
    if attn_sink is not None:
        scores = torch.cat((scores, attn_sink[None, :, None].expand(q.shape[0], -1, 1)), -1)
        bank = torch.cat((bank, torch.zeros(q.shape[0], 1, 512)), 1)
    weights = torch.nan_to_num(torch.softmax(scores, -1))
    return torch.einsum('mhk,mkd->mhd', weights, bank).to(q.dtype), None, None


def assert_numerics(out, expected):
    out, expected = out.cpu().float(), expected.float()
    assert torch.isfinite(out).all()
    cosine = torch.nn.functional.cosine_similarity(out.flatten(), expected.flatten(), dim=0)
    # Elementwise hybrid bound (isclose-style): a bare max-relative ratio
    # blows up on low-weight attention tails, where |expected| sits 2-3
    # orders below the output scale and benign bf16 accumulation noise
    # (abs <= 8e-4 on a ~0.02-0.5 scale, plus 1e-9 op-order noise on the
    # CPU double) reads as 8%-4500% "error" (2026-11-16 image run). The
    # floor (1% of the output scale) keeps the 5% relative contract
    # meaningful exactly where magnitudes are real; real corruption
    # (wrong keys, dropped sink, lost duplicates) lands at O(scale) and
    # still trips this bound.
    atol = 1e-2 * float(expected.abs().max())
    bad = (out - expected).abs() > (0.05 * expected.abs() + atol)
    assert cosine >= .9999, float(cosine)
    assert not bad.any(), (int(bad.sum()), float((out - expected).abs().max()))


@pytest.mark.parametrize('rows,heads', [(1,4), (17,8), (64,16), (129,4), (3,64), (1,128)])
@pytest.mark.parametrize('lengths', [False, True])
def test_cpu_preparation_contract(monkeypatch, rows, heads, lengths):
    monkeypatch.setattr(kernel, '_supported_device', lambda q: True)
    a = inputs(rows, heads, lengths=lengths)
    original_ids = a['indices'].clone()
    expected = reference(a)
    assert kernel.try_prefill(**a, provider=vector_provider)
    assert_numerics(a['output'], expected)
    assert torch.equal(a['indices'], original_ids)


@pytest.mark.parametrize('lengths', [False, True])
def test_tiled_prefill_preserves_attention_and_selector_order(monkeypatch, lengths):
    monkeypatch.setattr(kernel, '_supported_device', lambda q: True)
    monkeypatch.setattr(kernel, '_prefill_tile_rows', lambda q: 2)
    a = inputs(rows=5, lengths=lengths)
    original = a['indices'].clone()
    sizes = []

    def provider(q, *args):
        sizes.append(q.shape[0])
        return vector_provider(q, *args)

    assert kernel.try_prefill(**a, provider=provider)
    assert sizes == [2, 2, 1]
    assert_numerics(a['output'], reference(a))
    assert torch.equal(a['indices'], original)



@pytest.mark.parametrize('exhausted', [False, True])
def test_prefill_retries_length_clamp_oom(monkeypatch, exhausted):
    monkeypatch.setattr(kernel, '_supported_device', lambda _: True)
    a = inputs(rows=4096, heads=4, width=128)
    lengths = a['topk_length']
    lengths[::2], lengths[1::2] = -1, 129
    original = lengths.clone()
    clamp = torch.Tensor.clamp
    attempts, writes = [], []

    def inject_oom(tensor, *args, **kwargs):
        if tensor.dtype == torch.int32 and tensor.ndim == 1:
            attempts.append(len(tensor))
            if exhausted or len(tensor) == 4096:
                raise torch.OutOfMemoryError('length clamp')
        return clamp(tensor, *args, **kwargs)

    def provider(q, kv, selectors, scale, dim, sink, valid):
        writes.append(len(q))
        assert valid[::2].eq(0).all() and valid[1::2].eq(128).all()
        return q, None, None

    monkeypatch.setattr(torch.Tensor, 'clamp', inject_oom)
    if exhausted:
        with pytest.raises(torch.OutOfMemoryError, match='length clamp'):
            kernel.try_prefill(**a, provider=provider)
        assert attempts == [4096, 2048, 1024, 512, 256, 128]
        assert not writes and a['output'].eq(9).all()
    else:
        assert kernel.try_prefill(**a, provider=provider)
        assert attempts == [4096, 2048, 2048]
        assert writes == [2048, 2048]
        assert torch.equal(a['output'], a['q'])
    assert torch.equal(lengths, original)


def test_prefill_retries_smaller_tiles_on_vendor_oom(monkeypatch):
    monkeypatch.setattr(kernel, '_supported_device', lambda q: True)
    monkeypatch.setattr(kernel, '_MIN_RETRY_TILE_ROWS', 2)
    a = inputs(rows=5)
    sizes = []

    def provider(q, *args):
        sizes.append(q.shape[0])
        if q.shape[0] > 2:
            raise torch.OutOfMemoryError("provider output does not fit")
        return vector_provider(q, *args)

    assert kernel.try_prefill(**a, provider=provider)
    assert sizes == [5, 2, 2, 1]
    assert_numerics(a['output'], reference(a))


@pytest.mark.parametrize('lengths', [False, True])
def test_caller_indices_protected_from_vendor_sort(monkeypatch, lengths):
    monkeypatch.setattr(kernel, '_supported_device', lambda q: True)
    a = inputs(lengths=lengths)
    before = a['indices'].clone()
    def mutate(q, kv, ids, *args):
        ids.fill_(55)
        return torch.zeros_like(q), None, None
    assert kernel.try_prefill(**a, provider=mutate)
    assert torch.equal(a['indices'], before)


def test_mask_nan_padding_and_empty_rows(monkeypatch):
    monkeypatch.setattr(kernel, '_supported_device', lambda q: True)
    a = inputs()
    a['kv'][-1] = torch.nan
    a['topk_length'][0] = 0
    a['indices'][:, 10:] = a['kv'].shape[0] - 1
    a['topk_length'][1:] = 5
    assert kernel.try_prefill(**a, provider=vector_provider)
    assert_numerics(a['output'], reference(a))
    assert torch.count_nonzero(a['output'][0]) == 0


@pytest.mark.parametrize('change', ['ragged', 'dims', 'dtype', 'width', 'heads', 'length_dtype', 'empty', 'sink'])
def test_unsupported_falls_back_without_writes(monkeypatch, change):
    monkeypatch.setattr(kernel, '_supported_device', lambda q: True)
    a = inputs()
    if change == 'ragged': a['ragged_indices'] = torch.zeros(1)
    if change == 'dims': a['head_dim'] = 576
    if change == 'dtype': a['q'] = a['q'].float()
    if change == 'width': a['indices'] = a['indices'][:, :-1]
    if change == 'heads': a['q'] = a['q'][:, :3]; a['output'] = a['output'][:, :3]
    if change == 'length_dtype': a['topk_length'] = a['topk_length'].long()
    if change == 'empty': a['q'] = a['q'][:0]; a['output'] = a['output'][:0]
    if change == 'sink': a['attn_sink'] = torch.zeros(1)
    original = a['output'].clone()
    assert not kernel.try_prefill(**a, provider=lambda *args: pytest.fail('unexpected launch'))
    assert torch.equal(a['output'], original)


def test_real_cpu_input_is_not_admitted():
    a = inputs()
    assert not kernel.try_prefill(**a, provider=lambda *args: pytest.fail('unexpected launch'))


def test_vendor_errors_propagate(monkeypatch):
    monkeypatch.setattr(kernel, '_supported_device', lambda q: True)
    a = inputs()
    def broken(*args): raise RuntimeError('vendor launch failure')
    with pytest.raises(RuntimeError, match='vendor launch failure'):
        kernel.try_prefill(**a, provider=broken)
    assert (a['output'] == 9).all()


def test_can_fuse_prefill_mask_guards(monkeypatch):
    import sys
    from types import SimpleNamespace

    provider = object()
    monkeypatch.setitem(
        sys.modules,
        'flash_mla.flash_mla_interface',
        SimpleNamespace(flash_mla_sparse_fwd=provider),
    )
    arch = {'value': 'gfx938:sramecc+:xnack-'}
    capturing = {'value': False}
    monkeypatch.setattr(
        torch.cuda, 'get_device_properties', lambda dev: SimpleNamespace(gcnArchName=arch['value'])
    )
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: capturing['value'])

    q = SimpleNamespace(shape=(3, 64, 512), device=SimpleNamespace(index=0))
    dense = torch.zeros((3, 1, 128), dtype=torch.int32)
    lengths = torch.full((3,), 10, dtype=torch.int32)

    monkeypatch.setattr(kernel, 'triton', None)
    assert not kernel._can_fuse_prefill_mask(q, dense, lengths, provider)

    monkeypatch.setattr(kernel, 'triton', SimpleNamespace())
    assert kernel._can_fuse_prefill_mask(q, dense, lengths, provider)
    assert kernel._can_fuse_prefill_mask(
        q, torch.zeros((3, 1, 640), dtype=torch.int32), lengths, provider
    )
    c128 = torch.zeros((3, 1, 384), dtype=torch.int32)
    assert not kernel._can_fuse_prefill_mask(q, c128, lengths, provider)
    monkeypatch.setattr(kernel, "can_swap_prefill_output", lambda root: True)
    monkeypatch.setattr(kernel, "_has_private_storage", lambda root: True)
    with kernel.zero_copy_output_scope(torch.empty((4096, 64, 512), device="meta"),
                                       dsv4_direct=True):
        assert kernel._can_fuse_prefill_mask(q, c128, lengths, provider)
    assert not kernel._can_fuse_prefill_mask(q, c128, lengths, provider)
    assert not kernel._can_fuse_prefill_mask(q, dense, lengths, object())
    assert not kernel._can_fuse_prefill_mask(
        SimpleNamespace(shape=(3, 16, 512), device=SimpleNamespace(index=0)), dense, lengths, provider
    )
    assert not kernel._can_fuse_prefill_mask(q, torch.zeros((3, 1, 256), dtype=torch.int32), lengths, provider)
    assert not kernel._can_fuse_prefill_mask(q, dense.transpose(0, 2), lengths, provider)
    assert not kernel._can_fuse_prefill_mask(q, dense, torch.empty((6,), dtype=torch.int32)[::2], provider)

    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 1)
    assert not kernel._can_fuse_prefill_mask(q, dense, lengths, provider)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)

    arch['value'] = 'gfx936'
    assert not kernel._can_fuse_prefill_mask(q, dense, lengths, provider)
    arch['value'] = 'gfx938'
    capturing['value'] = True
    assert not kernel._can_fuse_prefill_mask(q, dense, lengths, provider)
    capturing['value'] = False
    monkeypatch.delitem(sys.modules, 'flash_mla.flash_mla_interface', raising=False)
    assert not kernel._can_fuse_prefill_mask(q, dense, lengths, provider)


@pytest.mark.parametrize('rows,width,expected_grid,expected_block', [
    (5, 128, (2,), 128),
    (5, 640, (2,), 1024),
])
def test_fused_prefill_mask_path_preserves_caller_indices(
    monkeypatch, rows, width, expected_grid, expected_block
):
    from types import SimpleNamespace

    monkeypatch.setattr(kernel, '_supported_device', lambda q: True)
    monkeypatch.setattr(kernel, '_can_fuse_prefill_mask', lambda q, dense, lengths, provider: True)
    seen = {}

    class _FakeKernel:
        def __getitem__(self, grid):
            seen['grid'] = grid

            def launch(indices, lengths, prepared, rows, width, block_width, *, num_warps):
                seen['args'] = (rows, width, block_width, num_warps, prepared.is_contiguous())
                cols = torch.arange(width, device=indices.device)[None, None, :]
                prepared.copy_(torch.where(cols < lengths[:, None, None], indices, -1))

            return launch

    monkeypatch.setattr(
        kernel,
        'triton',
        SimpleNamespace(
            cdiv=lambda a, b: (a + b - 1) // b,
            next_power_of_2=lambda x: 1 << (x - 1).bit_length(),
        ),
    )
    monkeypatch.setattr(kernel, '_mask_prefill_selectors', _FakeKernel())

    a = inputs(rows=rows, heads=64, width=width, kv_rows=max(129, width + 1))
    a['topk_length'][0] = 0
    a['topk_length'][1] = width + 5
    original_ids = a['indices'].clone()
    expected = reference(a)
    assert kernel.try_prefill(**a, provider=vector_provider)
    assert seen['grid'] == expected_grid
    assert seen['args'] == (rows, width, expected_block, 4, True)
    assert_numerics(a['output'], expected)
    assert torch.count_nonzero(a['output'][0]) == 0
    assert torch.equal(a['indices'], original_ids)


def test_can_swap_prefill_output_guards(monkeypatch):
    from types import SimpleNamespace

    from hcu_adapter.infra import hcu_env

    monkeypatch.delenv('HCU_MLA_PREFILL_ZERO_COPY', raising=False)
    monkeypatch.delenv('HCU_CONFIG', raising=False)
    assert 'HCU_MLA_PREFILL_ZERO_COPY' in hcu_env.REGISTRY
    assert hcu_env.resolve('HCU_MLA_PREFILL_ZERO_COPY', host='vllm') == ('1', 'default')

    monkeypatch.setattr(torch, 'is_grad_enabled', lambda: False)
    monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: False)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)

    assert not kernel.can_swap_prefill_output(torch.empty((4, 64, 512), dtype=torch.bfloat16))

    def fake_tensor(**overrides):
        attrs = dict(
            is_cuda=True,
            ndim=3,
            shape=(4, 64, 512),
            dtype=torch.bfloat16,
            _base=None,
            is_contiguous=lambda: True,
            storage_offset=lambda: 0,
        )
        attrs.update(overrides)
        return SimpleNamespace(**attrs)

    assert kernel.can_swap_prefill_output(fake_tensor())
    for off_val in ('0', 'false', 'off', 'no', 'FALSE', 'none', 'refused'):
        monkeypatch.setenv('HCU_MLA_PREFILL_ZERO_COPY', off_val)
        assert not kernel.can_swap_prefill_output(fake_tensor())
    monkeypatch.setenv('HCU_MLA_PREFILL_ZERO_COPY', '1')
    assert kernel.can_swap_prefill_output(fake_tensor())

    assert not kernel.can_swap_prefill_output(fake_tensor(_base=object()))
    assert not kernel.can_swap_prefill_output(fake_tensor(is_contiguous=lambda: False))
    assert not kernel.can_swap_prefill_output(fake_tensor(storage_offset=lambda: 1))
    assert not kernel.can_swap_prefill_output(fake_tensor(shape=(4, 16, 512)))
    assert not kernel.can_swap_prefill_output(fake_tensor(dtype=torch.float16))

    monkeypatch.setattr(torch, 'is_grad_enabled', lambda: True)
    assert not kernel.can_swap_prefill_output(fake_tensor())
    monkeypatch.setattr(torch, 'is_grad_enabled', lambda: False)

    monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: True)
    assert not kernel.can_swap_prefill_output(fake_tensor())
    monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: False)

    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    assert not kernel.can_swap_prefill_output(fake_tensor())


@pytest.mark.parametrize('case', ['oversized', 'same_size', 'unknown'])
@torch.inference_mode()
def test_inference_output_never_borrows_provider_scratch(monkeypatch, case):
    monkeypatch.setattr(kernel, '_supported_device', lambda _: True)
    if case != 'unknown':
        monkeypatch.setattr(kernel, '_verified_output_provider', lambda *_: True)
    a = inputs(rows=257, heads=64)
    root = a['output']
    before = root.data_ptr()
    backing = torch.ones((259 if case == 'oversized' else 257, 64, 512), dtype=root.dtype)

    def provider(*args):
        result = backing if case == 'unknown' else backing[:257]
        assert result._base is None and result.storage_offset() == 0
        return result, None, None

    with kernel.zero_copy_output_scope(root):
        assert kernel.try_prefill(**a, provider=provider)
    assert root.data_ptr() == before
    root[..., -64:].neg_()
    assert backing.eq(1).all()
    backing.zero_()
    assert root[..., :448].eq(1).all() and root[..., -64:].eq(-1).all()


@pytest.mark.parametrize('retry', [False, True])
def test_fallback_columns_reused_across_tiles_and_oom(monkeypatch, retry):
    monkeypatch.setattr(kernel, '_supported_device', lambda _: True)
    monkeypatch.setattr(kernel, '_prefill_tile_rows', lambda _: 2048)
    a = inputs(rows=4096, heads=4, width=256)
    arange = torch.arange
    calls, sizes = [], []

    def counted(*args, **kwargs):
        calls.append(args)
        return arange(*args, **kwargs)

    def provider(q, *args):
        sizes.append(len(q))
        if retry and len(sizes) == 1:
            raise torch.OutOfMemoryError('first tile')
        return q, None, None

    monkeypatch.setattr(torch, 'arange', counted)
    assert kernel.try_prefill(**a, provider=provider)
    assert sizes == ([2048] + [1024] * 4 if retry else [2048, 2048])
    assert calls == [(256,)]
    assert torch.equal(a['output'], a['q'])


def test_zero_copy_output_scope_swaps_and_falls_back(monkeypatch):
    monkeypatch.setattr(kernel, '_verified_output_provider', lambda *_: True)
    monkeypatch.setattr(kernel, '_supported_device', lambda q: True)

    a = inputs(rows=4, heads=64)
    expected = reference(a)
    root = a['output']
    orig_ptr = root.data_ptr()
    owned_result, _, _ = vector_provider(
        a['q'], a['kv'],
        torch.where(
            torch.arange(128)[None, None, :] < a['topk_length'][:, None, None],
            a['indices'].reshape(4, 1, -1),
            -1,
        ),
        a['scale'], 512, a['attn_sink'][:64], a['topk_length'],
    )
    assert owned_result._base is None and owned_result.storage_offset() == 0
    owned_ptr = owned_result.data_ptr()
    assert owned_ptr != orig_ptr

    with kernel.zero_copy_output_scope(root):
        assert kernel.try_prefill(**a, provider=lambda *args: (owned_result, None, None))
    assert kernel._ZERO_COPY_ROOT.get() is None
    assert root.data_ptr() == owned_ptr
    assert_numerics(root, expected)

    # Same-shape view output (e.g. output[0:]) sharing root storage still swaps root.
    a_same_view = inputs(rows=4, heads=64)
    root_sv = a_same_view['output']
    orig_sv_ptr = root_sv.data_ptr()
    view_output = root_sv[0:]
    assert view_output is not root_sv and view_output._base is root_sv
    assert view_output.data_ptr() == orig_sv_ptr
    owned_sv, _, _ = vector_provider(
        a_same_view['q'], a_same_view['kv'],
        torch.where(
            torch.arange(128)[None, None, :] < a_same_view['topk_length'][:, None, None],
            a_same_view['indices'].reshape(4, 1, -1),
            -1,
        ),
        a_same_view['scale'], 512, a_same_view['attn_sink'][:64], a_same_view['topk_length'],
    )
    assert owned_sv._base is None and owned_sv.data_ptr() != orig_sv_ptr
    a_same_view['output'] = view_output
    expected_sv = reference(a_same_view)
    with kernel.zero_copy_output_scope(root_sv):
        assert kernel.try_prefill(**a_same_view, provider=lambda *args: (owned_sv, None, None))
    assert kernel._ZERO_COPY_ROOT.get() is None
    assert root_sv.data_ptr() == owned_sv.data_ptr()
    assert_numerics(root_sv, expected_sv)

    # View result (_base is not None) must fall back to copy_ instead of set_.
    a_view = inputs(rows=4, heads=64)
    root_view = a_view['output']
    view_orig_ptr = root_view.data_ptr()
    backing = torch.empty((6, 64, 512), dtype=torch.bfloat16)
    view_res = backing[:4]
    assert view_res._base is backing
    with kernel.zero_copy_output_scope(root_view):
        def return_view(*args):
            computed, _, _ = vector_provider(*args)
            view_res.copy_(computed)
            return view_res, None, None
        assert kernel.try_prefill(**a_view, provider=return_view)
    assert root_view.data_ptr() == view_orig_ptr
    assert_numerics(root_view, reference(a_view))

    # Slice output whose shape differs from root must fall back to copy_.
    a_slice = inputs(rows=4, heads=64)
    full_root = torch.full((6, 64, 512), 9., dtype=torch.bfloat16)
    full_ptr = full_root.data_ptr()
    a_slice['output'] = full_root[:4]
    with kernel.zero_copy_output_scope(full_root):
        assert kernel.try_prefill(**a_slice, provider=vector_provider)
    assert full_root.data_ptr() == full_ptr
    assert_numerics(full_root[:4], reference(a_slice))

    # Exception inside scope still restores ContextVar.
    with pytest.raises(RuntimeError, match='scope error'):
        with kernel.zero_copy_output_scope(root):
            raise RuntimeError('scope error')
    assert kernel._ZERO_COPY_ROOT.get() is None


def test_pcp_fork_forward_mqa_zero_copy_scope(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    from hcu_adapter.kernels import pcp_fork

    calls = []
    root_ref = {}
    can_swap = {'value': True}
    ctx = {'value': None}

    class _FakeRoCmAttention:
        def forward_mqa(self, q, kv, positions, output):
            calls.append((output is root_ref['tensor'], output.shape[0], kernel._ZERO_COPY_ROOT.get()))
            return 'ok'

    class _FakeBackend:
        pass

    class _FakeSwaBackend:
        pass

    class _FakeSparseIndexer:
        pass

    class _FakeIndexer:
        pass

    class _FakeAttention:
        forward = lambda self, *args, **kwargs: None
        _alloc_attn_out = lambda self, *args, **kwargs: None

    stubs = {
        'vllm': (),
        'vllm.config': (('get_current_vllm_config', lambda: None),),
        'vllm.forward_context': (('get_forward_context', lambda: ctx['value']),),
        'vllm.model_executor': (),
        'vllm.model_executor.layers': (),
        'vllm.model_executor.layers.sparse_attn_indexer': (('SparseAttnIndexer', _FakeSparseIndexer),),
        'vllm.models': (),
        'vllm.models.deepseek_v41': (),
        'vllm.models.deepseek_v41.amd': (),
        'vllm.models.deepseek_v41.amd.rocm': (
            ('DeepseekV41ROCMAiterMLAAttention', _FakeRoCmAttention),
            ('DeepseekV41ROCMAiterMLASparseBackend', _FakeBackend),
            ('DeepseekV41ROCMAiterSparseSWABackend', _FakeSwaBackend),
        ),
        'vllm.models.deepseek_v41.attention': (
            ('DeepseekV4Attention', _FakeAttention),
            ('DeepseekV4Indexer', _FakeIndexer),
        ),
    }
    for name, attrs in stubs.items():
        mod = ModuleType(name)
        mod.__path__ = []
        for attr, val in attrs:
            setattr(mod, attr, val)
        monkeypatch.setitem(sys.modules, name, mod)
    for name in stubs:
        if '.' in name:
            parent, child = name.rsplit('.', 1)
            setattr(sys.modules[parent], child, sys.modules[name])

    monkeypatch.setattr(pcp_fork, '_classes', None)
    monkeypatch.setattr(pcp_fork, '_forward_mqa_provider', None)
    monkeypatch.setattr(pcp_fork, '_forward_context_resolver', lambda: ctx['value'])
    monkeypatch.setattr(kernel, 'can_swap_prefill_output', lambda out: can_swap['value'])

    attn_cls = pcp_fork.build_classes()['attention']
    attn = attn_cls.__new__(attn_cls)
    attn.swa_cache_layer = SimpleNamespace(prefix='swa')

    q = torch.empty((4, 64, 512), dtype=torch.bfloat16)
    kv = torch.empty((4, 1, 512), dtype=torch.bfloat16)
    positions = torch.zeros((4,), dtype=torch.int64)

    def run_case(*, decodes=0, decode_tokens=0, prefill_tokens=4, swap_opt=True, can_swap_flag=True):
        calls.clear()
        out = torch.full((4, 64, 512), 9., dtype=torch.bfloat16)
        root_ref['tensor'] = out
        attn._hcu_flashmla_prefill_storage_swap = swap_opt
        can_swap['value'] = can_swap_flag
        swa = SimpleNamespace(
            num_decodes=decodes,
            num_decode_tokens=decode_tokens,
            num_prefill_tokens=prefill_tokens,
        )
        ctx['value'] = SimpleNamespace(attn_metadata={'swa': swa})
        assert attn.forward_mqa(q, kv, positions, out) == 'ok'
        assert kernel._ZERO_COPY_ROOT.get() is None
        return calls[-1], out

    # 1. Pure full-row prefill with swap flag & guard active -> enters zero_copy_output_scope.
    (is_root, rows, scoped), _ = run_case()
    assert is_root and rows == 4 and scoped is root_ref['tensor']

    # 2. Storage swap disabled on attention layer -> no scope, sliced output passed.
    (is_root, rows, scoped), _ = run_case(swap_opt=False)
    assert not is_root and rows == 4 and scoped is None

    # 3. Mixed decode/prefill -> no scope, sliced output passed.
    (is_root, rows, scoped), _ = run_case(decodes=1, decode_tokens=1, prefill_tokens=3)
    assert not is_root and rows == 4 and scoped is None

    # 4. Partial active count (< output.shape[0]) -> zeroes tail and skips scope.
    (is_root, rows, scoped), out_partial = run_case(prefill_tokens=2)
    assert not is_root and rows == 2 and scoped is None
    assert torch.count_nonzero(out_partial[2:]) == 0

    # 5. can_swap_prefill_output returns False -> no scope, sliced output passed.
    (is_root, rows, scoped), _ = run_case(can_swap_flag=False)
    assert not is_root and rows == 4 and scoped is None


@pytest.fixture
def native_provider():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip('requires native HCU; CPU tests do not qualify vendor math')
    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] not in kernel.SUPPORTED_ARCHES:
        pytest.skip('requires gfx936/gfx938')
    # A missing/broken vendor on an admitted HCU is a failure, never a skip.
    from flash_mla.flash_mla_interface import flash_mla_sparse_fwd
    return flash_mla_sparse_fwd


@pytest.mark.parametrize('rows,width,direct', [
    (257, 640, False), (4096, 640, False),
    (2304, 128, True), (2304, 640, True),
    (4096, 128, True), (4096, 384, True), (4096, 640, True),
    (2304, 384, True),
])
@torch.inference_mode()
def test_native_prefill_output_lifetime_and_inverse_rope(
    native_provider, monkeypatch, rows, width, direct, record_property,
):
    from contextlib import nullcontext
    from importlib.metadata import PackageNotFoundError, version

    # Identify the acceptance image independently of the production check
    # (module exports and flash_mla.version). A broken check must fail here.
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
    try:
        wheel = version('flash-mla')
    except PackageNotFoundError:
        wheel = None
    target = arch == 'gfx938' and wheel == '1.2.0+dtk2610.torch2130.2611261254.g07ceff'

    v4_build = arch == 'gfx938' and wheel == '1.2.0+dtk2610.torch2130.2612231610.g369f85'
    if v4_build:
        target = direct
    a = inputs(rows=rows, heads=64, width=width, kv_rows=700, device='cuda')
    angles = torch.randn(rows, 32, device='cuda')
    cos, sin = angles.cos()[:, None], angles.sin()[:, None]

    def run(enabled):
        monkeypatch.setenv('HCU_MLA_PREFILL_ZERO_COPY', str(int(enabled)))
        out = torch.empty_like(a['q'])
        ptr = out.data_ptr()
        swap = kernel.can_swap_prefill_output(out)
        assert swap == enabled
        with kernel.zero_copy_output_scope(out, dsv4_direct=direct) if swap else nullcontext():
            assert kernel.try_prefill(**dict(a, output=out), provider=native_provider)
        changed = out.data_ptr() != ptr
        record_property('zero_copy_on' if enabled else 'zero_copy_off', changed)
        if not enabled:
            assert not changed, 'disabled zero-copy replaced the output storage'
        elif target:
            assert changed, f'{arch} {wheel}: expected storage transfer for {rows} rows'
        elif v4_build:
            assert not changed, 'V4-only build swapped storage outside the opt-in scope'
        # Exercise the in-place consumer without importing a serving framework.
        tail = out[..., -64:]
        even, odd = tail[..., ::2].float(), tail[..., 1::2].float()
        tail[..., ::2] = even * cos + odd * sin
        tail[..., 1::2] = odd * cos - even * sin
        return out

    first = run(True)
    saved = first.clone()
    a['kv'].neg_()
    second = run(True)
    assert first.data_ptr() != second.data_ptr()
    assert torch.equal(first, saved) and not torch.equal(first, second)
    torch.testing.assert_close(second, run(False), rtol=0, atol=0)
    a['kv'].neg_()
    torch.testing.assert_close(first, run(False), rtol=0, atol=0)


@torch.inference_mode()
def test_native_unverified_build_keeps_output_storage(native_provider, monkeypatch):
    from types import SimpleNamespace
    import flash_mla

    monkeypatch.setattr(flash_mla, 'version', SimpleNamespace(dtk='2610', git_hash='unverified'), raising=False)
    monkeypatch.setenv('HCU_MLA_PREFILL_ZERO_COPY', '1')
    a = inputs(rows=257, heads=64, width=640, kv_rows=700, device='cuda')
    out = a['output']
    ptr = out.data_ptr()
    with kernel.zero_copy_output_scope(out):
        assert kernel.try_prefill(**a, provider=native_provider)
    assert out.data_ptr() == ptr
    expected = torch.empty_like(out)
    assert kernel.try_prefill(**dict(a, output=expected), provider=native_provider)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize('rows,heads,kv_rows', [(1,4,7), (17,8,129), (64,16,257), (129,4,1023), (3,64,129), (1,128,129)])
@pytest.mark.parametrize('lengths', [False, True])
def test_native_numerical_matrix(native_provider, rows, heads, kv_rows, lengths):
    a = inputs(rows, heads, kv_rows=kv_rows, device='cuda', lengths=lengths)
    before = {k: v.clone() for k, v in a.items() if isinstance(v, torch.Tensor) and k != 'output'}
    expected = reference(a)
    assert kernel.try_prefill(**a, provider=native_provider)
    assert_numerics(a['output'], expected)
    for key, value in before.items():
        assert torch.equal(a[key], value), key


@pytest.mark.parametrize('width', [128, 640])
def test_native_fused_selector_edges(native_provider, width):
    a = inputs(rows=5, heads=64, width=width, kv_rows=700, device='cuda', lengths=True)
    a['topk_length'][0] = 0
    a['topk_length'][1] = width + 7
    before = {k: v.clone() for k, v in a.items() if isinstance(v, torch.Tensor) and k != 'output'}
    expected = reference(a)
    assert kernel.try_prefill(**a, provider=native_provider)
    assert_numerics(a['output'], expected)
    assert torch.count_nonzero(a['output'][0]) == 0
    for key, value in before.items():
        assert torch.equal(a[key], value), key


def test_native_graph_fresh_inputs(native_provider):
    a = inputs(17, 8, device='cuda')
    for _ in range(3):
        assert kernel.try_prefill(**a, provider=native_provider)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert kernel.try_prefill(**a, provider=native_provider)
    graph.replay()  # Capture itself does not execute the graph.
    assert_numerics(a['output'], reference(a))
    for step in range(3):
        a['q'].add_(.05)
        a['kv'].mul_(-.8)
        a['indices'].copy_((a['indices'] + step + 2).remainder(a['kv'].shape[0]))
        a['topk_length'].add_(1)
        graph.replay()
        assert_numerics(a['output'], reference(a))


@pytest.mark.parametrize("case,expected", [
    ("full", [4096]),
    ("tail", [2304]),
    ("tail_oom", [2304, 2048, 256]),
    ("no_scope", [2048, 2048]),
    ("wrong_root", [2048, 2048]),
    ("guard_off", [2048, 2048]),
    ("no_lengths", [2048, 2048]),
    ("other_provider", [2048, 2048]),
    ("oom", [4096, 2048, 2048]),
    ("short", [257]),
])
def test_full_tile_requires_owned_prefill_output(monkeypatch, case, expected):
    # Shape-only views. The fake writer never reads or mutates the storage.
    rows = 257 if case == "short" else (2304 if case.startswith("tail") else 4096)
    q = torch.empty(1, 64, 512, dtype=torch.bfloat16).expand(rows, -1, -1)
    output = torch.empty(1, 64, 512, dtype=q.dtype).expand_as(q)
    root = q if case == "wrong_root" else output
    kv = torch.empty(1, 1, 512, dtype=q.dtype)
    selectors = torch.empty(rows, 128, dtype=torch.int32)
    lengths = None if case == "no_lengths" else torch.full((rows,), 131, dtype=torch.int32)
    seen = []

    def writer(query, kv, indices, valid, *args):
        seen.append(query.shape[0])
        if valid is not None:
            assert valid.eq(128).all()
        if case in ("oom", "tail_oom") and len(seen) == 1:
            raise torch.OutOfMemoryError("full tile")

    monkeypatch.setattr(kernel, "_supported_device", lambda _: True)
    monkeypatch.setattr(kernel, "_prefill_tile_rows", lambda x: min(2048, len(x)))
    monkeypatch.setattr(kernel, "can_swap_prefill_output", lambda _: case != "guard_off")
    monkeypatch.setattr(kernel, "_has_private_storage", lambda _: True)
    monkeypatch.setattr(kernel, "_can_fuse_prefill_mask", lambda *_: case != "other_provider")
    monkeypatch.setattr(kernel, "_verified_output_provider", lambda *_: True)
    monkeypatch.setattr(kernel, "_write_prefill_tile", writer)
    with kernel.zero_copy_output_scope(None if case == "no_scope" else root,
                                       dsv4_direct=case.startswith("tail")):
        assert kernel.try_prefill(q, kv, selectors, lengths, 1., 512, 448, 64,
                                  None, output, provider=object())
    assert seen == expected
    assert kernel._ZERO_COPY_ROOT.get() is None
    if lengths is not None:
        assert lengths.eq(131).all()


def test_dsv4_direct_scope_restored_on_error(monkeypatch):
    monkeypatch.setattr(kernel, 'can_swap_prefill_output', lambda _: True)
    monkeypatch.setattr(kernel, '_has_private_storage', lambda _: True)
    root = torch.empty((2304, 64, 512), device='meta')
    with pytest.raises(RuntimeError, match='nested'):
        with kernel.zero_copy_output_scope(root, dsv4_direct=True):
            with kernel.zero_copy_output_scope(None):
                assert not kernel._DSV4_DIRECT.get()
                assert kernel._ZERO_COPY_ROOT.get() is None
            assert kernel._DSV4_DIRECT.get() and kernel._ZERO_COPY_ROOT.get() is root
            raise RuntimeError('nested')
    assert not kernel._DSV4_DIRECT.get() and kernel._ZERO_COPY_ROOT.get() is None


@pytest.mark.parametrize('case', ['disabled', 'partial', 'aliased'])
@torch.inference_mode()
def test_dsv4_direct_rejects_unowned_root(monkeypatch, case):
    monkeypatch.setattr(kernel, 'can_swap_prefill_output', lambda _: case != 'disabled')
    rows = 257 if case == 'partial' else 2304
    root = torch.empty((rows, 64, 512), device='meta', dtype=torch.bfloat16)
    if case == 'aliased':
        alias = root.view_as(root)
        assert alias._base is None and not kernel._has_private_storage(root)
    with kernel.zero_copy_output_scope(root, dsv4_direct=True):
        assert kernel._ZERO_COPY_ROOT.get() is None
        assert not kernel._DSV4_DIRECT.get()


@pytest.mark.parametrize("rows", [2304, 4096])
@pytest.mark.parametrize("case", ["no_lengths", "width_256", "strided"])
def test_direct_large_card_rejects_unqualified_selectors(monkeypatch, rows, case):
    # Simulate the unbounded initial tile used on a 144 GiB card.
    monkeypatch.setattr(kernel, "_supported_device", lambda _: True)
    monkeypatch.setattr(kernel, "_prefill_tile_rows", len)
    monkeypatch.setattr(kernel, "can_swap_prefill_output", lambda _: True)
    monkeypatch.setattr(kernel, "_has_private_storage", lambda _: True)
    monkeypatch.setattr(kernel, "_verified_output_provider", lambda *_: True)
    import sys
    from types import SimpleNamespace
    provider = object()
    monkeypatch.setitem(sys.modules, "flash_mla.flash_mla_interface",
                        SimpleNamespace(flash_mla_sparse_fwd=provider))
    monkeypatch.setattr(kernel, "triton", object())
    q = torch.empty(1, 64, 512, dtype=torch.bfloat16).expand(rows, -1, -1)
    output = torch.empty(1, 64, 512, dtype=q.dtype).expand_as(q)
    indices = torch.empty(rows, 256 if case == "width_256" else 384, dtype=torch.int32)
    if case == "strided":
        indices = indices.t().contiguous().t()
    lengths = None if case == "no_lengths" else torch.ones(rows, dtype=torch.int32)
    seen = []
    monkeypatch.setattr(kernel, "_write_prefill_tile", lambda tile, *_: seen.append(len(tile)))
    with kernel.zero_copy_output_scope(output, dsv4_direct=True):
        assert kernel.try_prefill(q, q[:1, :1], indices, lengths, 1., 512, 448, 64,
                                  None, output, provider=provider)
    assert seen == [2048, rows - 2048]


@pytest.mark.parametrize("retry_twice", [False, True])
def test_direct_tail_oom_writes_all_rows(monkeypatch, retry_twice):
    # Use the real tile writer. Encode row IDs exactly in two BF16 columns.
    rows = 2304
    ids = torch.arange(rows)
    q = torch.stack((ids // 128, ids % 128), dim=1).bfloat16().repeat(1, 256)
    q = q[:, None, :].expand(-1, 64, -1)
    out = torch.full_like(q, -1)
    ptr = out.data_ptr()
    indices = torch.zeros(rows, 128, dtype=torch.int32)
    lengths = torch.full((rows,), 128, dtype=torch.int32)
    calls = []

    def provider(tile, *_):
        calls.append(len(tile))
        if len(tile) > (1024 if retry_twice else 2048):
            raise torch.OutOfMemoryError("injected")
        return tile.contiguous(), None, None

    monkeypatch.setattr(kernel, "_supported_device", lambda _: True)
    monkeypatch.setattr(kernel, "can_swap_prefill_output", lambda _: True)
    monkeypatch.setattr(kernel, "_verified_output_provider", lambda *_: True)
    # All selectors are valid. Only replace the device mask launch on CPU.
    class Mask:
        def __getitem__(self, grid):
            return lambda dense, lengths, dest, *args, **kwargs: dest.copy_(dense)

    from types import SimpleNamespace
    monkeypatch.setattr(kernel, "triton", SimpleNamespace(cdiv=lambda a, b: a // b,
                                                        next_power_of_2=lambda n: n))
    monkeypatch.setattr(kernel, "_mask_prefill_selectors", Mask())
    monkeypatch.setattr(kernel, "_can_fuse_prefill_mask", lambda *_: True)
    with kernel.zero_copy_output_scope(out, dsv4_direct=True):
        assert kernel.try_prefill(q, q[:1, :1], indices, lengths, 1., 512, 448, 64,
                                  None, out, provider=provider)
    assert calls == ([2304, 2048, 1024, 1024, 256] if retry_twice else [2304, 2048, 256])
    assert out.data_ptr() == ptr
    assert torch.equal(out, q)
