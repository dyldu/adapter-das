# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Vendor query boundary without importing AITER or pretending to have a GPU."""

from types import SimpleNamespace

import pytest

from hcu_adapter.bridges import vllm_moe_aiter as bridge


@pytest.fixture(autouse=True)
def clear_query_cache():
    bridge._raw_layout_support.cache_clear()
    yield
    bridge._raw_layout_support.cache_clear()


def install_router(monkeypatch, query):
    router = SimpleNamespace(
        FusedMoeProblem=lambda **values: SimpleNamespace(**values),
        feasible_layouts=query,
    )

    def load(name):
        assert name == "aiter.fused_moe_router"
        return router

    monkeypatch.setattr(bridge, "import_module", load)
    return router


def arguments(**changes):
    values = dict(pid=101, architecture="gfx938", dtype="bf16", experts=256,
                  hidden=2048, intermediate=512, topk=8, activation="silu")
    values.update(changes)
    return values


@pytest.mark.parametrize("architecture", ("gfx928", "gfx92a", "gfx936", "gfx938"))
@pytest.mark.parametrize("dtype,activation", (("bf16", "silu"), ("fp16", "gelu")))
def test_query_carries_real_identity_and_canonical_raw_problem(
    monkeypatch, architecture, dtype, activation
):
    observed = []

    def query(problem):
        observed.append(vars(problem))
        return frozenset({"raw", "asm_shuffle"})

    install_router(monkeypatch, query)
    assert bridge._raw_layout_support(**arguments(
        architecture=architecture, dtype=dtype, activation=activation
    )) == (True, None)
    assert observed == [dict(
        arch=architecture, M=1, topk=8, E=256, model_dim=2048, inter_dim=512,
        dtype=dtype, q_dtype_a="none", q_dtype_w="none", quant_kind="none",
        quant_type="no", g1u1=True, activation=activation,
        weight_layout="raw", local_E=256, is_ep=False,
    )]


@pytest.mark.parametrize("layouts", (frozenset(), frozenset({"asm_shuffle", "marlin"})))
def test_absent_raw_route_is_refused(monkeypatch, layouts):
    install_router(monkeypatch, lambda problem: layouts)
    supported, reason = bridge._raw_layout_support(**arguments())
    assert not supported
    assert "no raw-weight route" in reason and "gfx938" in reason


def test_explicit_vendor_refusal_is_returned(monkeypatch):
    def query(problem):
        raise NotImplementedError("no matching native configuration")

    install_router(monkeypatch, query)
    supported, reason = bridge._raw_layout_support(**arguments())
    assert not supported and "no matching native configuration" in reason


@pytest.mark.parametrize("error", (RuntimeError, AttributeError, ValueError))
def test_unexpected_vendor_query_errors_propagate(monkeypatch, error):
    def query(problem):
        raise error("broken vendor query")

    install_router(monkeypatch, query)
    with pytest.raises(error, match="broken vendor query"):
        bridge._raw_layout_support(**arguments())


def test_missing_vendor_is_refused(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError("No module named aiter")

    monkeypatch.setattr(bridge, "import_module", missing)
    supported, reason = bridge._raw_layout_support(**arguments())
    assert not supported and "capability API unavailable" in reason


@pytest.mark.parametrize("missing", ("FusedMoeProblem", "feasible_layouts"))
def test_older_vendor_without_query_api_is_refused(monkeypatch, missing):
    router = install_router(monkeypatch, lambda problem: frozenset({"raw"}))
    delattr(router, missing)
    supported, reason = bridge._raw_layout_support(**arguments())
    assert not supported and "capability API unavailable" in reason


@pytest.mark.parametrize("change", (
    {"pid": 102}, {"architecture": "gfx928"}, {"dtype": "fp16"},
    {"experts": 8}, {"hidden": 256}, {"intermediate": 128},
    {"topk": 2}, {"activation": "gelu"},
))
def test_cache_is_process_and_configuration_specific(monkeypatch, change):
    calls = []

    def query(problem):
        calls.append(problem)
        return frozenset({"raw"})

    install_router(monkeypatch, query)
    assert bridge._raw_layout_support(**arguments()) == (True, None)
    assert bridge._raw_layout_support(**arguments()) == (True, None)
    assert len(calls) == 1
    assert bridge._raw_layout_support(**arguments(**change)) == (True, None)
    assert len(calls) == 2


@pytest.mark.parametrize("architecture,ep_size,experts,hidden,intermediate,vendor_experts", [
    ("gfx938", 4, 128, 4096, 1536, 129),
    ("gfx938", 4, 256, 3072, 1024, 257),
    ("gfx936", 2, 128, 2048, 768, 128),
    ("gfx938", 2, 128, 2048, 768, 129),
    ("gfx936", 8, 256, 3072, 1536, 256),
])
def test_ep_vendor_problem_tracks_local_shards_and_mask_sentinel(
    monkeypatch, architecture, ep_size, experts, hidden, intermediate, vendor_experts
):
    observed = []

    def query(problem):
        observed.append((problem.E, problem.local_E, problem.is_ep))
        return frozenset({"raw"})

    install_router(monkeypatch, query)
    local_experts = experts // ep_size
    problem = arguments(architecture=architecture, experts=local_experts,
                        hidden=hidden, intermediate=intermediate)
    assert bridge._raw_layout_support(**problem) == (True, None)
    assert bridge._raw_layout_support(**problem, global_experts=experts + 1) == (True, None)
    # AITER takes E from expert_mask.numel(), local_E from w1.shape[0].
    assert observed == [(local_experts, local_experts, False), (vendor_experts, local_experts, True)]


@pytest.mark.parametrize("architecture,ep_size,experts,hidden,width,vendor_size", [
    ("gfx936", 2, 128, 2048, 768, 128),
    ("gfx938", 2, 128, 2048, 768, 129),
    ("gfx936", 8, 256, 3072, 1536, 256),
    ("gfx938", 4, 128, 4096, 1536, 129),
    ("gfx938", 4, 256, 3072, 1024, 257),
])
def test_apply_preserves_core_mask_and_routes_last_expert(
    monkeypatch, architecture, ep_size, experts, hidden, width, vendor_size,
):
    import sys
    import torch

    activation = SimpleNamespace(SILU="silu", GELU="gelu")
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.activation",
                        SimpleNamespace(MoEActivation=activation))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=SimpleNamespace(
        VLLM_MOE_SKIP_PADDING=False,
    )))
    monkeypatch.setitem(sys.modules, "vllm._aiter_ops", SimpleNamespace(
        rocm_aiter_ops=SimpleNamespace(is_fused_moe_enabled=lambda: True),
    ))
    monkeypatch.setattr(bridge, "_OP_STATE", "ready")
    monkeypatch.setattr(bridge, "_PUBLICATION", SimpleNamespace(require_runtime_healthy=lambda: None))
    queries = []

    def query(problem):
        queries.append(problem.E)
        return frozenset({"raw"})

    install_router(monkeypatch, query)
    provider = bridge.HcuUnquantizedAiterCompatibility(architecture)
    local = experts // ep_size
    moe = SimpleNamespace(
        num_experts=experts, num_logical_experts=experts, num_local_experts=local,
        hidden_dim=hidden, hidden_dim_unpadded=hidden, intermediate_size_per_partition=width,
        intermediate_size_per_partition_unpadded=width, intermediate_pad=None,
        tp_shard_with_padding=False, experts_per_token=8, activation=activation.SILU,
        in_dtype=torch.bfloat16, moe_backend="aiter", has_bias=False, is_lora_enabled=False,
        aiter_fmoe_shared_expert_enabled=False, swiglu_limit=None, swiglu_alpha=None,
        swiglu_beta=None, activation_situ_beta=None, activation_situ_linear_beta=None,
        moe_parallel_config=SimpleNamespace(
            use_ep=True, ep_size=ep_size, ep_rank=ep_size - 1, dp_size=1, tp_size=1,
            pcp_size=1, sp_size=1, enable_eplb=False, all2all_backend="allgather_reducescatter",
        ),
    )
    quant = SimpleNamespace(w1_scale=None, w2_scale=None, w1_bias=None, w2_bias=None,
                            gemm1_alpha=None, gemm1_beta=None, gemm1_clamp_limit=None)
    mapping = torch.full((experts,), -1, dtype=torch.int32)
    mapping[-local:] = torch.arange(local, dtype=torch.int32)
    layer = SimpleNamespace(_expert_map=mapping, expert_mask=None)
    bridge._install_expert_mask(layer, moe)
    mask = layer.expert_mask
    before = mask.clone()
    assert before.tolist() == [0] * (experts - local) + [1] * local + [0]
    ids = torch.stack((torch.arange(8), torch.arange(experts - 8, experts)))
    x = torch.zeros(2, hidden, dtype=torch.bfloat16)

    def weight(shape):
        return SimpleNamespace(shape=shape, dtype=x.dtype, device=x.device,
                               ndim=3, is_contiguous=lambda: True)

    def vendor(inputs, w1, w2, weights, routes, received, act):
        assert queries == [vendor_size]
        assert received.shape == (vendor_size,)
        assert torch.equal(received, before[:vendor_size])
        assert received.data_ptr() == mask.data_ptr()
        if vendor_size == experts + 1:
            assert received is mask
        assert torch.equal(routes, ids)
        assert received[routes[0]].sum() == 0
        assert received[routes[1, -1]] == 1
        return inputs

    monkeypatch.setattr(bridge, "_OP", vendor)
    provider.apply(moe, quant, torch.empty_like(x), x, weight((local, 2 * width, hidden)),
                   weight((local, hidden, width)), torch.ones(2, 8), ids, activation.SILU,
                   experts, mask, None, None, None, None, None, False)
    assert layer.expert_mask is mask and torch.equal(mask, before)
