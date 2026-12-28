# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Targeted regressions for TRA-114 review fixes (F-002, F-005..F-010, Manual P1)."""
from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from hcu_adapter.bridges import vllm_mhc
from hcu_adapter.kernels import compressor_gemm_triton
from hcu_adapter.kernels import mhc_aiter
from hcu_adapter.kernels import mhc_boundary_triton as boundary_mod
from hcu_adapter.kernels import mla_decode_rope_triton as rope_mod
from hcu_adapter.kernels import mla_sparse_decode_dtk as dtk_mod


def _is_gfx938():
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    return arch.split(":", 1)[0] == "gfx938"


def _make_mhc_inputs(m, *, with_post=False, with_prev=True, with_norm=True, seed=7):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    residual = torch.randn((m, 4, 5120), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.5
    with torch.inference_mode(False):
        with torch.no_grad():
            fn = torch.randn((24, 20480), device="cuda", dtype=torch.float32, generator=gen) * 0.25
    scale = torch.tensor([0.4, 0.5, 0.3], device="cuda", dtype=torch.float32)
    base = torch.randn((24,), device="cuda", dtype=torch.float32, generator=gen) * 0.1
    previous = (
        torch.rand((m, 4), device="cuda", dtype=torch.float32, generator=gen) + 0.1
        if with_prev
        else None
    )
    x = (
        torch.randn((m, 5120), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25
        if with_post
        else None
    )
    post_in = (
        torch.rand((m, 4, 1), device="cuda", dtype=torch.float32, generator=gen) * 0.5
        if with_post
        else None
    )
    comb_in = (
        torch.rand((m, 4, 4), device="cuda", dtype=torch.float32, generator=gen) * 0.25
        if with_post
        else None
    )
    norm_weight = (
        torch.randn((5120,), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25 + 1.0
        if with_norm
        else None
    )
    return residual, fn, scale, base, previous, x, post_in, comb_in, norm_weight


def test_f002_hot_reload_captured_hip_graph_and_edge_cases():
    if not _is_gfx938():
        pytest.skip("gfx938 ROCm GPU required")
    boundary_mod._PACKED_FN_CACHE.clear()

    residual, fn, scale, base, previous, _, _, _, norm_weight = _make_mhc_inputs(16, seed=11)
    with torch.inference_mode(False):
        with torch.no_grad():
            fn2 = fn * -1.75 + 0.35
            fn3 = fn * 0.5 - 0.6

    # Warmup populates cache outside capture.
    with torch.inference_mode():
        _, ref1_post, ref1_comb, ref1_layer, ref1_pre, _, _ = boundary_mod.boundary_with_norm(
            residual, fn, scale, base, previous, norm_weight=norm_weight
        )
    key = (id(fn), 32)
    assert key in boundary_mod._PACKED_FN_CACHE
    orig_packed = boundary_mod._PACKED_FN_CACHE[key][3][0]
    orig_ptr = orig_packed.data_ptr()

    # Capture HIP graph reading the live cached packed buffer.
    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode():
        with torch.cuda.graph(graph):
            _, g_post, g_comb, g_layer, g_pre, _, _ = boundary_mod.boundary_with_norm(
                residual, fn, scale, base, previous, norm_weight=norm_weight
            )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(g_pre, ref1_pre)
    torch.testing.assert_close(g_layer, ref1_layer)

    # 1) Mutate fn.data in-place (no _version bump) + prepare_weight_mutation.
    fn.data.copy_(fn2)
    cfg = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=False))
    vllm_mhc.prepare_weight_mutation(cfg)
    assert key in boundary_mod._PACKED_FN_CACHE
    assert boundary_mod._PACKED_FN_CACHE[key][3][0].data_ptr() == orig_ptr

    graph.replay()
    torch.cuda.synchronize()
    with torch.inference_mode():
        _, ref2_post, ref2_comb, ref2_layer, ref2_pre, _, _ = boundary_mod.boundary_with_norm(
            residual, fn2, scale, base, previous, norm_weight=norm_weight
        )
    torch.testing.assert_close(g_post, ref2_post)
    torch.testing.assert_close(g_comb, ref2_comb)
    torch.testing.assert_close(g_layer, ref2_layer)
    torch.testing.assert_close(g_pre, ref2_pre)
    assert not torch.allclose(g_pre, ref1_pre)

    # 2) Mutate fn via .copy_() (bumps _version) -> next refresh updates same buffer in-place.
    fn.copy_(fn3)
    vllm_mhc.finish_weight_mutation(cfg)
    assert boundary_mod._PACKED_FN_CACHE[key][3][0].data_ptr() == orig_ptr
    graph.replay()
    torch.cuda.synchronize()
    with torch.inference_mode():
        _, _, _, ref3_layer, ref3_pre, _, _ = boundary_mod.boundary_with_norm(
            residual, fn3, scale, base, previous, norm_weight=norm_weight
        )
    torch.testing.assert_close(g_pre, ref3_pre)
    torch.testing.assert_close(g_layer, ref3_layer)

    # 3) Missing _version falls back cleanly without caching or crashing.
    class VersionlessTensor(torch.Tensor):
        @property
        def _version(self):
            raise RuntimeError("inference tensor without version")

    fn_vl = fn.as_subclass(VersionlessTensor)
    packed_vl = boundary_mod._pack_fn(fn_vl, 32)
    assert (id(fn_vl), 32) not in boundary_mod._PACKED_FN_CACHE
    assert torch.equal(packed_vl, orig_packed)

    # 4) Shape mismatch drops dead cache entry cleanly during refresh.
    fn_bad = torch.randn((24, 20480), device="cuda", dtype=torch.float32)
    boundary_mod._pack_fn(fn_bad, 32)
    bad_key = (id(fn_bad), 32)
    assert bad_key in boundary_mod._PACKED_FN_CACHE
    fn_bad.resize_((12, 20480))
    boundary_mod.refresh_packed_weights()
    assert bad_key not in boundary_mod._PACKED_FN_CACHE
    boundary_mod._PACKED_FN_CACHE.clear()


@pytest.mark.parametrize("mutation", ["version", "dirty"])
def test_packed_weight_capture_does_not_publish_pending_refresh(monkeypatch, mutation):
    if not _is_gfx938():
        pytest.skip("gfx938 ROCm GPU required")
    monkeypatch.setattr(boundary_mod, "_PACKED_FN_CACHE", {})
    with torch.inference_mode(False), torch.no_grad():
        fn = torch.zeros((24, 20480), dtype=torch.float32, device="cuda")
    packed = boundary_mod._pack_fn(fn)
    if mutation == "version":
        fn.fill_(1.)
    else:
        boundary_mod.invalidate_packed_weights()
        fn.data.fill_(1.)  # Weight loaders can bypass the version counter.

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = boundary_mod._pack_fn(fn).clone()
    # No graph replay yet. Capturing a copy does not execute it. An eager
    # consumer must see the new weights at the original shared address.
    eager = boundary_mod._pack_fn(fn)
    assert eager.data_ptr() == packed.data_ptr()
    assert torch.equal(eager, boundary_mod._pack_dense_fn(fn))
    for value in (2., -3.):
        fn.fill_(value)
        boundary_mod.refresh_packed_weights()
        graph.replay()
        ref = boundary_mod._pack_dense_fn(fn)
        assert torch.equal(captured, ref)
        assert torch.equal(packed, ref)


def test_f002_worker_reload_and_finish_weight_update_refresh(monkeypatch):
    from hcu_adapter.bridges import vllm_worker

    events = []
    monkeypatch.setattr(vllm_worker, "_check_optimized_owners", lambda: events.append("owners"))
    monkeypatch.setattr(
        vllm_worker,
        "dispatch_model_mutation",
        lambda *_a, **kw: events.append(("dispatch", kw["operation"])),
    )
    monkeypatch.setattr(
        vllm_worker,
        "prepare_weight_mutation",
        lambda _cfg: events.append("prepare"),
    )
    monkeypatch.setattr(
        vllm_worker,
        "finish_weight_mutation",
        lambda _cfg: events.append("finish"),
    )
    monkeypatch.setattr(
        vllm_worker.OfficialWorker,
        "reload_weights",
        lambda _self, *a, **kw: events.append("super_reload"),
    )
    monkeypatch.setattr(
        vllm_worker.OfficialWorker,
        "finish_weight_update",
        lambda _self: events.append("super_finish"),
    )

    inst = object.__new__(vllm_worker.Worker)
    inst.vllm_config = SimpleNamespace()
    model = torch.nn.Module()
    inst.model_runner = SimpleNamespace(get_model=lambda: model)
    inst.reload_weights(iter(()))
    inst.finish_weight_update()
    assert events == [
        "owners",
        ("dispatch", "reload_weights"),
        "prepare",
        "super_reload",
        "finish",
        "super_finish",
        "finish",
    ]


def test_f005_custom_ops_non_aliasing_and_opcheck():
    if not _is_gfx938():
        pytest.skip("gfx938 ROCm GPU required")
    from vllm import ir
    from vllm.model_executor.layers import mhc
    from vllm.model_executor.kernels.mhc import torch as kernels

    provider = SimpleNamespace(
        pre=None,
        project=object(),
        tilelang_enabled=True,
        tilelang_pre=object(),
        require_healthy=lambda: None,
    )
    declarations, _ = vllm_mhc._declare_aiter(mhc, kernels, ir, mhc_aiter, provider, "auto")
    boundary_fn, boundary_fake, _ = declarations[4]
    boundary_pre_fn, boundary_pre_fake, _ = declarations[5]

    ns = "tra114_f005"
    ns_obj = getattr(torch.ops, ns)
    if not hasattr(ns_obj, "boundary"):
        op_full = torch.library.custom_op(f"{ns}::boundary", mutates_args=())(boundary_fn)
        op_full.register_fake(boundary_fake)
        op_pre = torch.library.custom_op(f"{ns}::boundary_pre", mutates_args=())(boundary_pre_fn)
        op_pre.register_fake(boundary_pre_fake)
    else:
        op_full = ns_obj.boundary
        op_pre = ns_obj.boundary_pre

    residual, fn, scale, base, previous, x, post_in, comb_in, norm_weight = _make_mhc_inputs(
        8, with_post=True, seed=21
    )

    # sublayer_out is None -> boundary_pre returns 4 newly computed tensors; none alias residual.
    pre_args = (residual, fn, scale, base, previous, norm_weight, 1e-6, 1e-20, 1e-6, 2.0, 20)
    out_pre = op_pre(*pre_args)
    assert len(out_pre) == 4
    assert all(t.data_ptr() != residual.data_ptr() for t in out_pre)
    torch.library.opcheck(op_pre, pre_args, test_utils=("test_schema", "test_faketensor"))

    # sublayer_out is not None -> boundary returns 5 newly computed tensors; none alias residual.
    full_args = (
        residual, x, post_in, comb_in, fn, scale, base, previous, norm_weight, 1e-6, 1e-20, 1e-6, 2.0, 20
    )
    out_full = op_full(*full_args)
    assert len(out_full) == 5
    assert all(t.data_ptr() != residual.data_ptr() for t in out_full)
    torch.library.opcheck(op_full, full_args, test_utils=("test_schema", "test_faketensor"))

    # Singleton rows are contiguous views even when their storage aliases the
    # updated residual. Exercise the actual no-mix/no-norm device path too.
    residual, fn, scale, base, previous, x, post_in, comb_in, norm_weight = _make_mhc_inputs(
        1, with_post=True, with_prev=False, with_norm=False, seed=22)
    single_args = (residual, x, post_in, comb_in, fn, scale, base, previous,
                   norm_weight, 1e-6, 1e-20, 1e-6, 2.0, 20)
    single = op_full(*single_args)
    assert len({t.untyped_storage().data_ptr() for t in single}) == 5
    torch.library.opcheck(op_full, single_args, test_utils=('test_schema', 'test_faketensor'))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = op_full(*single_args)
    for _ in range(2):
        residual.add_(.02)
        x.add_(.01)
        graph.replay()
        eager = op_full(*single_args)
        assert captured[0].untyped_storage().data_ptr() != captured[3].untyped_storage().data_ptr()
        for actual, expected in zip(captured, eager):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_f006_no_v1_contract_bypass_and_real_fma_probe(monkeypatch):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as native

    saved = dict(rope_mod._qualified_inverse_rope)
    try:
        rope_mod._qualified_inverse_rope.clear()
        monkeypatch.setattr(
            native,
            "HCU_OPERATOR_CONTRACTS",
            {"mla_bf16_inverse_rope": 1},
            raising=False,
        )
        dev = torch.device("cuda", 0)
        # Old v1 contract must never bypass qualification.
        assert not rope_mod._native_matches(dev)
        if _is_gfx938():
            assert rope_mod.qualify_inverse_rope(dev)
            key = (os.getpid(), dev, *rope_mod._native_entries(native))
            assert key in rope_mod._qualified_inverse_rope
            selected = rope_mod._selected_fma_mode(dev)
            assert selected == rope_mod._qualified_inverse_rope[key]
            assert selected in range(6)
            assert rope_mod._native_matches(dev)

            with torch.cuda.device(dev), torch.inference_mode():
                generator = torch.Generator(device=dev).manual_seed(231214)
                result = torch.randn((3, 64, 512), device=dev, generator=generator).bfloat16()
                output = torch.empty_like(result)
                main = torch.tensor([0, 2, -1], device=dev, dtype=torch.int32)
                extra = torch.tensor([0, 0, 3], device=dev, dtype=torch.int32)
                positions = torch.tensor([3, 7, 17], device=dev, dtype=torch.int64)
                angle = torch.arange(24 * 32, device=dev, dtype=torch.float32).reshape(24, 32) / 61
                cos_sin = torch.cat((angle.cos(), angle.sin()), dim=1)

                def check_native_bytes():
                    expected = torch.where((main + extra > 0)[:, None, None], result, 0.)
                    native.rocm_inverse_rope_rows_(expected, positions, cos_sin, 64)
                    torch.testing.assert_close(
                        output.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)

                assert rope_mod.try_mask_copy_rope(result, output, main, extra, positions, cos_sin)
                check_native_bytes()
                stream = torch.cuda.Stream(device=dev)
                stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        assert rope_mod.try_mask_copy_rope(
                            result, output, main, extra, positions, cos_sin)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    assert rope_mod.try_mask_copy_rope(
                        result, output, main, extra, positions, cos_sin)
                graph.replay()
                check_native_bytes()
                for turn, (main_values, extra_values) in enumerate(
                        (([2, -1, 0], [0, 0, 3]), ([1, 0, -1], [0, 2, 0])), start=1):
                    result.normal_(mean=.1 * turn, std=.25 * turn, generator=generator)
                    main.copy_(torch.tensor(main_values, device=dev, dtype=torch.int32))
                    extra.copy_(torch.tensor(extra_values, device=dev, dtype=torch.int32))
                    positions.add_(5).remainder_(24)
                    graph.replay()
                    check_native_bytes()
    finally:
        rope_mod._qualified_inverse_rope.clear()
        rope_mod._qualified_inverse_rope.update(saved)


def test_f007_compressor_gemm_rejects_batch_invariant(monkeypatch):
    if not _is_gfx938():
        pytest.skip("gfx938 ROCm GPU required")
    x = torch.randn((8, 5120), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((512, 5120), device="cuda", dtype=torch.bfloat16)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    try:
        import vllm.envs as envs
        monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False, raising=False)
    except ImportError:
        pass
    with torch.inference_mode():
        assert compressor_gemm_triton.supported(x, w)
        assert not compressor_gemm_triton.supported(torch._neg_view(x), w)
        assert not compressor_gemm_triton.supported(x, torch._neg_view(w))

        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
        assert not compressor_gemm_triton.supported(x, w)

        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
        try:
            import vllm.envs as envs
            monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True, raising=False)
            assert not compressor_gemm_triton.supported(x, w)
        except ImportError:
            pass


@pytest.mark.parametrize('width,rows', [(1024, 64), (512, 128)])
@torch.inference_mode()
def test_compressor_batch_boundary_keeps_reduction_order(monkeypatch, width, rows):
    if not _is_gfx938():
        pytest.skip('gfx938 ROCm GPU required')
    monkeypatch.setenv('VLLM_BATCH_INVARIANT', '0')
    if 'vllm.envs' in sys.modules:
        monkeypatch.setattr(sys.modules['vllm.envs'], 'VLLM_BATCH_INVARIANT', False, raising=False)

    # Small dyadic inputs make all ordinary dot products exactly representable.
    # The first dot product isolates the previous split-count transition.
    gen = torch.Generator(device='cuda').manual_seed(749)

    def inputs(m):
        return torch.randint(-8, 9, (m, 5120), generator=gen, device='cuda').bfloat16() / 128

    x, w = inputs(rows + 1), inputs(width)
    x[0].zero_()
    w[0].zero_()
    x[0, 0] = x[0, 1280] = w[0, 0] = 1
    w[0, 1280] = -1
    x[0, 1920] = w[0, 1920] = 2 ** -13

    def project():
        return (compressor_gemm_triton.bf16_to_fp32_mm(x[:rows], w),
                compressor_gemm_triton.bf16_to_fp32_mm(x, w))

    def check(pair):
        low, high = pair
        assert torch.equal(low, high[:rows])
        assert low[0, 0].item() == 2 ** -26
        for values, score in ((x[:rows], low), (x, high)):
            native = torch.mm(values, w.T, out_dtype=torch.float32)
            torch.testing.assert_close(score, native, atol=0, rtol=0)

    check(project())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = project()
    for factor in (-1, 2):
        x[1:].mul_(factor)
        w[1:].neg_()
        graph.replay()
        check(outputs)


def test_f009_block_k_warps_forwarding():
    if not _is_gfx938():
        pytest.skip("gfx938 ROCm GPU required")

    residual, fn, scale, base, previous, x, post_in, comb_in, _ = _make_mhc_inputs(
        8, with_post=True, with_norm=False, seed=33
    )
    upd_128, post_128, comb_128, layer_128, pre_128 = boundary_mod.boundary(
        residual, fn, scale, base, previous, x, post_in, comb_in, block_k=128, warps=4
    )
    upd_32, post_32, comb_32, layer_32, pre_32 = boundary_mod.boundary(
        residual, fn, scale, base, previous, x, post_in, comb_in, block_k=32, warps=2
    )
    torch.testing.assert_close(upd_128, upd_32, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(post_128, post_32, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(comb_128, comb_32, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(layer_128, layer_32, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(pre_128, pre_32, atol=2e-4, rtol=2e-4)


def test_f010_tensor_id_key_tracks_version_and_invalidates_inplace():
    t = torch.zeros((4, 4), dtype=torch.float32)
    k1 = dtk_mod._tensor_id_key((t,), ("meta",))
    t.copy_(torch.ones((4, 4), dtype=torch.float32))
    k2 = dtk_mod._tensor_id_key((t,), ("meta",))
    assert k1 != k2
    assert k1[0][:4] == k2[0][:4]  # same id, ptr, shape, stride; version bumped

    # Missing _version must refuse caching: an inference tensor may be mutable.
    class NoVerTensor(torch.Tensor):
        @property
        def _version(self):
            raise RuntimeError("no version counter")

    tv = t.as_subclass(NoVerTensor)
    kv = dtk_mod._tensor_id_key((tv,), ())
    assert kv is None

    class NoVer:
        @property
        def _version(self):
            raise RuntimeError('no version counter')

    assert dtk_mod._tensor_id_key((NoVer(),), ()) is None


def test_inference_tensor_key_skips_version_lookup():
    class CountVersion(torch.Tensor):
        version_reads = 0

        @property
        def _version(self):
            type(self).version_reads += 1
            return super()._version

    with torch.inference_mode():
        tensor = torch.zeros(4).as_subclass(CountVersion)
        assert torch.is_inference(tensor)
        for _ in range(40):
            assert dtk_mod._tensor_id_key((tensor,), ()) is None
        tensor.fill_(2)
        assert dtk_mod._tensor_id_key((tensor,), ()) is None
    assert CountVersion.version_reads == 0


@pytest.fixture
def cpu_boundary(monkeypatch):
    """Run the boundary on CPU, replacing only the device launches and packing."""
    def reject_probe(name):
        raise AssertionError(f"unexpected vendor probe: {name}")

    vendor = ModuleType("lightop.attention.mhc")
    vendor.__getattr__ = reject_probe
    monkeypatch.setitem(sys.modules, vendor.__name__, vendor)

    calls = []

    class Launch:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            return self.fn

    def partials(*args, **kwargs):
        if kwargs["HAS_POST"]:
            args[6].copy_(args[1] + args[0][:, None, :])
        if kwargs["HAS_COMBINE"]:
            args[7].copy_(args[6][:, 0])
        args[8].zero_()
        args[9].fill_(1)
        calls.append(("partials", kwargs["BLOCK_K"], kwargs["num_warps"]))

    def reduce(*args, **kwargs):
        calls.append(("reduce", kwargs["NUM_SLICES"]))
        for tensor in args[5:8]:
            tensor.fill_(1)

    monkeypatch.setattr(boundary_mod, "_pack_fn", lambda fn, block_k: fn)
    monkeypatch.setattr(boundary_mod, "_boundary_partials_packed", Launch(partials))
    monkeypatch.setattr(boundary_mod, "_mix_reduce", Launch(reduce))
    return calls


@pytest.mark.parametrize("block_k", [32, 64, 128])
@pytest.mark.parametrize("mode", ["bf16", "int8", "oom"])
def test_boundary_reduction_and_norm(monkeypatch, cpu_boundary, block_k, mode):
    """Exercise the pre-only path, including both former 80/160-slice fast cases."""
    def normalize(x, weight, eps):
        assert weight is norm and eps == 1e-5
        cpu_boundary.append(("norm",))
        if mode == "oom":
            raise torch.cuda.OutOfMemoryError("norm")
        return x + 1

    def quantize(x, weight, eps):
        y = normalize(x, weight, eps)
        return y, y.to(torch.int8), torch.ones(y.size(0), 1)

    monkeypatch.setitem(sys.modules, "vllm.ir.ops.layernorm", SimpleNamespace(rms_norm=normalize))
    monkeypatch.setitem(sys.modules, "hcu_adapter.kernels.rms_int8_cpp",
                        SimpleNamespace(module=lambda: SimpleNamespace(apply=quantize)))
    residual = torch.ones(2, 4, 5120, dtype=torch.bfloat16)
    norm = torch.ones(5120, dtype=torch.bfloat16)

    def run():
        return boundary_mod.boundary_with_norm(
            residual, torch.empty(24, 20480), torch.ones(3), torch.zeros(24),
            torch.ones(2, 4), block_k=block_k, warps=4,
            norm_weight=norm, norm_eps=1e-5, emit_int8=mode == "int8",
        )

    if mode == "oom":
        with pytest.raises(torch.cuda.OutOfMemoryError, match="norm"):
            run()
    else:
        updated, post, comb, layer, pre, codes, scales = run()
        assert updated is None
        assert (post.shape, comb.shape, pre.shape) == ((2, 4, 1), (2, 4, 4), (2, 4))
        torch.testing.assert_close(layer, residual[:, 0] + 1)
        if mode == "int8":
            torch.testing.assert_close(codes, layer.to(torch.int8))
            torch.testing.assert_close(scales, torch.ones(2, 1))
        else:
            assert codes is None and scales is None
    assert cpu_boundary == [("partials", block_k, 4), ("reduce", 5120 // block_k), ("norm",)]


@pytest.mark.parametrize("rows", [1, 2])
def test_single_row_post_without_mix_has_independent_outputs(cpu_boundary, rows):
    def compute(residual: torch.Tensor, x: torch.Tensor, post: torch.Tensor,
                comb: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor,
                base: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                             torch.Tensor, torch.Tensor]:
        return boundary_mod.boundary_with_norm(
            residual, fn, scale, base, None, x, post, comb)[:5]

    residual = torch.ones(rows, 4, 5120, dtype=torch.bfloat16)
    args = (residual, torch.ones(rows, 5120, dtype=torch.bfloat16),
            torch.ones(rows, 4, 1), torch.ones(rows, 4, 4),
            torch.zeros(24, 20480), torch.ones(3), torch.zeros(24))
    updated, _, _, layer, _ = compute(*args)
    assert layer.untyped_storage().data_ptr() != updated.untyped_storage().data_ptr()
    before = updated.clone()
    with torch.inference_mode():
        layer.fill_(9)
    assert torch.equal(updated, before)

    assert cpu_boundary == [("partials", 32, 2), ("reduce", 160)]
    op = torch.library.custom_op(
        f'tra114_review::boundary_{rows}', mutates_args=())(compute)

    @op.register_fake
    def fake(residual, x, post, comb, fn, scale, base):
        m, c, h = residual.shape
        return (torch.empty_like(residual), residual.new_empty((m, c, 1), dtype=torch.float32),
                residual.new_empty((m, c, c), dtype=torch.float32),
                residual.new_empty((m, h)), residual.new_empty((m, c), dtype=torch.float32))

    torch.library.opcheck(op, args, test_utils=('test_schema', 'test_faketensor'))


@pytest.mark.parametrize('all_fail', [False, True])
def test_inverse_rope_preflight_streams_cases_and_keeps_mode_priority(monkeypatch, all_fail):
    import weakref
    from contextlib import nullcontext

    old = []
    calls = []

    def cases(device, native):
        for sample in range(20):
            assert all(ref() is None for ref in old)
            result = torch.full((1, 1, 512), float(sample), dtype=torch.bfloat16)
            expected = result.clone()
            old[:] = [weakref.ref(result), weakref.ref(expected)]
            yield ('sample', 1, 1, False, result, torch.ones(1, dtype=torch.int32),
                   None, torch.zeros(1, dtype=torch.int32), torch.zeros(1, 64), expected)
            del result, expected

    class Probe:
        def __getitem__(self, grid):
            def run(result, output, main, extra, positions, cs, heads, with_extra,
                    block_heads, mode, **kwargs):
                sample = int(result[0, 0, 0])
                calls.append((sample, mode))
                output.copy_(result)
                if all_fail or (mode == 1 and sample == 2) or (mode == 3 and sample == 5):
                    output.add_(1)
            return run

    class TorchProxy:
        cuda = SimpleNamespace(
            get_device_properties=lambda device: SimpleNamespace(gcnArchName='gfx938'),
            is_current_stream_capturing=lambda: False,
            device=lambda device: nullcontext())

        def __getattr__(self, name):
            return getattr(torch, name)

    entries = (lambda *args: None, lambda *args: None)
    monkeypatch.setattr(rope_mod, 'torch', TorchProxy())
    monkeypatch.setattr(rope_mod, '_native_entries', lambda native: entries)
    monkeypatch.setattr(rope_mod, '_native_matches', lambda device: False)
    monkeypatch.setattr(rope_mod, '_qualified_inverse_rope', {})
    monkeypatch.setattr(rope_mod, '_preflight', {'refusal': None})
    monkeypatch.setattr(rope_mod, '_inverse_rope_cases', cases)
    monkeypatch.setattr(rope_mod, '_mask_copy_inverse_rope_heads', Probe())
    device = torch.device('cuda:0')
    assert rope_mod.qualify_inverse_rope(device) is (not all_fail)
    if all_fail:
        assert not rope_mod._qualified_inverse_rope
        assert 'output bytes differ' in rope_mod.inverse_rope_refusal()
    else:
        assert rope_mod._selected_fma_mode(device) == 2
        assert [sample for sample, mode in calls if mode == 2] == list(range(20))
    assert all(ref() is None for ref in old)


def test_mega_seam_plus_norm_and_triton_reference_at_64_and_128_gpu():
    if not _is_gfx938():
        pytest.skip("gfx938 ROCm GPU required")
    from vllm import ir
    from hcu_adapter.kernels import mhc_mega

    mega_provider = mhc_mega.load_provider()
    if mega_provider is None:
        pytest.skip("DeepGEMM mega_mhc provider unavailable")
    collapse = lambda upd, pre: torch.einsum("mkh,mk->mh", upd.float(), pre).to(upd.dtype)
    mega_rt = mhc_mega.MhcMegaRuntime(mega_provider, collapse)
    aiter_rt = mhc_aiter.MhcAiterRuntime(
        SimpleNamespace(pre=None, project=object(), tilelang_enabled=True, tilelang_pre=object()),
        SimpleNamespace(mhc_pre_torch=None, mhc_post_torch=None),
        ir.ops.rms_norm,
        None,
        None,
        "auto",
    )

    for m in (64, 128):
        residual, fn, scale, base, previous, x, post_in, comb_in, norm_weight = _make_mhc_inputs(
            m, with_post=True, with_norm=True, seed=50 + m
        )
        with torch.inference_mode():
            b_upd, b_post, b_comb, b_layer, b_pre, _, _ = boundary_mod.boundary_with_norm(
                residual, fn, scale, base, previous, x, post_in, comb_in, norm_weight=norm_weight
            )
            m_upd, m_post, m_comb, m_raw_layer, m_pre = mega_rt.seam(
                residual, fn, scale, base, 1e-20, 1e-6, 1e-6, 2.0, 20, previous, x, post_in, comb_in
            )
            m_layer = aiter_rt._norm(m_raw_layer, norm_weight, 1e-6)
        torch.testing.assert_close(m_upd, b_upd, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(m_post, b_post, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(m_comb, b_comb, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(m_layer, b_layer, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(m_pre, b_pre, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("has_int8", [True, False])
def test_lightop_fuse_requires_quantized_abi(monkeypatch, has_int8):
    vendor = ModuleType("lightop.attention.mhc")

    def old(x, residual, pre, post, comb, fn, scales, bases, norm):
        pytest.fail("a BF16-only provider must not run")

    def current(*args, return_int8=False, **kwargs):
        pytest.fail("probing the provider must not execute it")

    vendor.fuse_mhc = current if has_int8 else old
    vendor.prepare_fuse_mhc_weight = lambda fn: fn
    monkeypatch.setitem(sys.modules, vendor.__name__, vendor)
    boundary_mod.load_fuse_mhc.cache_clear()
    try:
        resolved = boundary_mod.load_fuse_mhc()
        assert (resolved is not None) is has_int8
        assert boundary_mod.load_fuse_mhc() is resolved
    finally:
        boundary_mod.load_fuse_mhc.cache_clear()


@pytest.mark.parametrize("rows", [1, 32, 63])
@pytest.mark.parametrize("quantized", [False, True])
def test_fuse_mhc_replaces_both_stages(monkeypatch, rows, quantized):
    from hcu_adapter import rms_int8_scope as scope

    calls = []
    residual = SimpleNamespace(shape=(rows, 4, 5120), is_cuda=True, data_ptr=lambda: 16)
    fn = object()
    x = torch.empty(rows, 5120, dtype=torch.bfloat16)
    pre, post, comb = torch.empty(rows, 4), torch.empty(rows, 4), torch.empty(rows, 4, 4)
    scale, base, weight = torch.empty(3), torch.empty(24), x[0]
    packed = object()
    updated, normed = object(), torch.empty_like(x)
    next_pre, next_post, next_comb = object(), object(), object()
    codes, scales = torch.empty_like(x, dtype=torch.int8), torch.empty(rows, 1)

    def fuse(*args, **kwargs):
        calls.append("fuse")
        assert args[0] is x and args[1] is residual and args[2] is pre
        assert args[3].shape == (rows, 4, 1) and args[3].data_ptr() == post.data_ptr()
        assert args[4] is comb and args[5] is packed
        assert args[6] is scale and args[7] is base and args[8] is weight
        assert kwargs == dict(num_sinkhorn_iters=12, hc_norm_eps=1e-20, hc_pre_eps=1e-5,
                              hc_post_scale=1.75, sinkhorn_eps=1e-5, rmsnorm_eps=1e-4,
                              combine_fma=False, return_int8=quantized)
        out = (updated, normed, next_pre, next_post, next_comb)
        return (*out, codes, scales) if quantized else out

    def prepare(source):
        assert source is fn
        return packed

    monkeypatch.setattr(boundary_mod, "load_fuse_mhc", lambda: (fuse, prepare))
    monkeypatch.setattr(boundary_mod, "_cached_weight", lambda source, layout: layout(source))
    monkeypatch.setattr(boundary_mod, "_pack_fn", lambda *_: pytest.fail("unexpected Triton"))
    runtime = mhc_aiter.MhcAiterRuntime(SimpleNamespace(pre=None), None, None, None, None, "auto")

    def run():
        return runtime.boundary(residual, fn, scale, base, pre, x, post, comb,
                                1e-20, 1e-5, 1e-5, 1.75, 12, norm_weight=weight, norm_eps=1e-4)

    if quantized:
        with scope.attention_norm_scope():
            actual = run()
            q, sf = scope.lookup(actual[3])
            assert q is codes and sf is scales
    else:
        actual = run()
    assert all(got is expected for got, expected in
               zip(actual, (updated, next_post, next_comb, normed, next_pre), strict=True))
    assert scope.lookup(normed) is None
    assert calls == ["fuse"]


@pytest.mark.parametrize("rows,offset", [(0, 0), (64, 0), (65, 0), (128, 0), (63, 2)])
def test_fuse_mhc_rejects_outside_contract_before_loading(monkeypatch, rows, offset):
    tensor = SimpleNamespace(shape=(rows, 4, 5120), is_cuda=True, data_ptr=lambda: 16 + offset)
    monkeypatch.setattr(boundary_mod, "load_fuse_mhc", lambda: pytest.fail("unexpected probe"))
    assert boundary_mod._try_fuse_mhc(
        *([tensor] * 8), 1e-6, tensor, 1e-6, True, 2., 1e-6, 20) is None


def test_lightop_fuse_graph_uses_refreshed_weight_and_returns_quantization(monkeypatch):
    if not _is_gfx938():
        pytest.skip("gfx938 ROCm GPU required")
    provider = boundary_mod.load_fuse_mhc()
    if provider is None:
        pytest.skip("LightOP fuse_mhc with INT8 required")
    fuse, prepare = provider
    monkeypatch.setattr(boundary_mod, "_PACKED_FN_CACHE", {})
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        args = _make_mhc_inputs(63, with_post=True)
        r, fn, scale, base, pre, x, post, comb, weight = args

        def run():
            return boundary_mod.boundary_with_norm(
                *args[:8], rms_eps=1e-6, norm_weight=weight, emit_int8=True)

        run()
        ptr = boundary_mod._cached_weight(fn, prepare).data_ptr()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            actual = run()
        for step in range(2):
            if step:
                fn.mul_(-.25)
                x.neg_()
                boundary_mod.refresh_packed_weights()
            graph.replay()
            assert boundary_mod._cached_weight(fn, prepare).data_ptr() == ptr
            z, y, p, q, c, codes, scales = fuse(
                x, r, pre, post, comb, prepare(fn), scale, base, weight,
                combine_fma=False, return_int8=True)
            for got, ref in zip(actual, (z, q, c, y, p, codes, scales), strict=True):
                assert torch.equal(got, ref)
