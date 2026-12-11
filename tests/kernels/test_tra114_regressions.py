# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Targeted regressions for TRA-114 review fixes (F-002, F-005..F-010, Manual P1)."""
from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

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
            assert rope_mod._selected_fma_mode(dev) in (0, 1)
            assert rope_mod._native_matches(dev)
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

        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
        assert not compressor_gemm_triton.supported(x, w)

        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
        try:
            import vllm.envs as envs
            monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True, raising=False)
            assert not compressor_gemm_triton.supported(x, w)
        except ImportError:
            pass


def test_f008_f009_lightop_probe_fallback_oom_and_block_k_warps_forwarding(monkeypatch):
    # Capability failures are a CPU dispatch contract. Importing the vendor
    # package itself probes a live GPU before these injected failures run.
    lightop_mhc = ModuleType("lightop.attention.mhc")
    lightop_mhc.mhc_stage2_dual = lambda *a, **kw: None
    lightop_mhc.supports_mhc_stage2_dual = lambda _dev: False
    monkeypatch.setitem(sys.modules, lightop_mhc.__name__, lightop_mhc)

    # Transient probe errors fall back cleanly without raising.
    with monkeypatch.context() as mp:
        for exc_cls in (ImportError, OSError, RuntimeError):
            mp.setattr(
                lightop_mhc,
                "supports_mhc_stage2_dual",
                lambda _dev, _e=exc_cls: (_ for _ in ()).throw(_e("transient probe failure")),
            )
            assert boundary_mod.stage2_lightop_available() is None

        # OutOfMemoryError must propagate.
        mp.setattr(
            lightop_mhc,
            "supports_mhc_stage2_dual",
            lambda _dev: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("oom")),
        )
        with pytest.raises(torch.cuda.OutOfMemoryError):
            boundary_mod.stage2_lightop_available()

    if not _is_gfx938():
        return

    # F-009: boundary(..., block_k=128, warps=4) forwards args -> slices=40 -> skips LightOp cleanly.
    residual, fn, scale, base, previous, x, post_in, comb_in, _ = _make_mhc_inputs(
        8, with_post=True, with_norm=False, seed=33
    )
    with patch.object(boundary_mod, "stage2_lightop_available", side_effect=AssertionError("must skip for slices=40")):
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

    # Missing _version falls back cleanly to None in tuple.
    class NoVerTensor(torch.Tensor):
        @property
        def _version(self):
            raise RuntimeError("no version counter")

    tv = t.as_subclass(NoVerTensor)
    kv = dtk_mod._tensor_id_key((tv,), ())
    assert kv[0][4] is None


def test_manual_p1_mega_seam_plus_norm_m128_and_boundary_m64_gpu_parity():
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
