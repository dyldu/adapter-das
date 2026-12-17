# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU doubles for scope, admission and workspace lifetime. HCU math lives in
test_mla_sparse_decode.py alongside the independent FP64 reader.
"""
import sys
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from hcu_adapter.kernels import mla_verify_gather_lightop as verify


@pytest.fixture
def case(monkeypatch):
    stream = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    device = torch.device("cpu")
    op = Mock()
    plan = verify.VerifyGather(op, object(), object(), device)
    args = dict(
        q=NS(shape=(60, 64, 512), device=device, is_cuda=True),
        main=torch.empty(6, 32, 584, dtype=torch.uint8),
        extra=torch.empty(7, 64, 584, dtype=torch.uint8),
        main_ids=torch.zeros(60, 1, 128, dtype=torch.int32),
        extra_ids=torch.zeros(60, 1, 512, dtype=torch.int32),
        main_lens=torch.ones(60, dtype=torch.int32),
        extra_lens=torch.ones(60, dtype=torch.int32),
        provider=plan.provider, factory=plan.factory,
    )
    return plan, args


def test_separate_pools_and_fresh_outputs(case):
    plan, args = case
    assert verify.try_gather(**args) is None
    with plan.capture(60) as scope:
        main, extra, ia, ib = verify.try_gather(**args)
        assert main.shape == (60, 128, 512) and extra.shape == (60, 512, 512)
        assert ia.shape == args["main_ids"].shape and ib.shape == args["extra_ids"].shape
        first = plan.op.call_args.args
        assert len(first) == 12 and first[5] == 32 and first[11] == 64
        assert first[0].data_ptr() == args["main"].data_ptr()
        assert first[6].data_ptr() == args["extra"].data_ptr()
        verify.try_gather(**args)
        second = plan.op.call_args.args
        assert scope.calls == 2
        assert all(first[i] is not second[i] for i in (3, 4, 9, 10))
    assert verify.try_gather(**args) is None
    assert plan.op.call_count == 2


@pytest.mark.parametrize("field", [
    "small", "misaligned", "slots", "provider", "factory", "width", "strided",
    "page", "stream", "negative", "heads", "nonuniform",
])
def test_unsupported_path_never_calls_device_op(case, field, monkeypatch):
    plan, args = case
    rows = 60
    with plan.capture(rows):
        if field == "small":
            with plan.capture(48):
                args["q"].shape = (48, 64, 512)
                assert verify.try_gather(**args) is None
                plan.op.assert_not_called()
            return
        if field == "misaligned":
            buf = torch.empty(args["main"].numel() + 1, dtype=torch.uint8)
            args["main"] = buf[1:].view_as(args["main"])
        elif field == "slots":
            monkeypatch.setattr(verify, "_MAX_SLOTS", 256)
        elif field in ("provider", "factory"):
            args[field] = object()
        elif field == "width":
            args["main_ids"] = args["main_ids"][:, :, :64].contiguous()
        elif field == "strided":
            args["extra_ids"] = torch.empty(60, 1, 1024, dtype=torch.int32)[:, :, ::2]
        elif field == "page":
            args["main"] = torch.empty(2, 128, 584, dtype=torch.uint8)
        elif field == "stream":
            monkeypatch.setattr(torch.cuda, "current_stream", lambda _: object())
        elif field == "negative":
            args["main_lens"] = torch._neg_view(args["main_lens"])
        elif field == "heads":
            args["q"].shape = (60, 128, 512)
        elif field == "nonuniform":
            args["q"].shape = (59, 64, 512)
        assert verify.try_gather(**args) is None
    plan.op.assert_not_called()


def test_failed_dispatch_is_not_retried_or_leaked(case):
    plan, args = case
    plan.op.side_effect = RuntimeError("vendor fault")
    with pytest.raises(RuntimeError, match="vendor fault"), plan.capture(60):
        verify.try_gather(**args)
    assert verify.try_gather(**args) is None
    plan.op.assert_called_once()


@pytest.mark.parametrize("installed", [None, NS(op=NS())])
def test_missing_lightop_symbol_falls_back(monkeypatch, installed):
    from hcu_adapter.bridges import vllm_flashmla_decode as bridge

    monkeypatch.setattr(bridge, "selected_mode", lambda: "native")
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: NS(gcnArchName="gfx938"))
    monkeypatch.setitem(sys.modules, "lightop", installed)
    assert verify.prepare_verify_gather("cuda:0") is None


@pytest.mark.parametrize("error,unsupported", [
    (RuntimeError("sparse BF16 not supported"), True),
    (RuntimeError("Only support FP8 k_cache"), True),
    (RuntimeError("device fault"), False),
    (RuntimeError("HIP error: unsupported bf16 access"), False),
    (RuntimeError("out of memory\nunsupported bf16"), False),
    (torch.OutOfMemoryError("unsupported BF16"), False),
    (RuntimeError(), False),
])
def test_only_known_vendor_layout_rejections_can_fall_back(error, unsupported):
    assert verify._unsupported_layout(error) is unsupported


def test_two_pools_reuse_only_inside_the_same_forward(case):
    plan, args = case
    plan = replace(plan, dedup=True)
    assert verify.try_gather(**args) is None
    with plan.capture(60):
        main, extra, ia, ib = verify.try_gather(**args)
        assert main.shape == (60, 128, 512) and extra.shape == (60, 512, 512)
        assert ia.shape == args["main_ids"].shape and ib.shape == args["extra_ids"].shape
        first = plan.op.call_args.args
        assert first[6].numel() == 6 * 32 and first[14].numel() == 7 * 64
        assert first[7].tolist() == first[15].tolist() == [0, 0]
        assert first[7] is not first[15]
        with plan.capture(60):
            verify.try_gather(**args)
            assert plan.op.call_args.args[6] is not first[6]
        args["extra"] = torch.empty(9, 64, 584, dtype=torch.uint8)
        verify.try_gather(**args)
        second = plan.op.call_args.args
        assert second[6] is first[6] and second[7] is first[7]
        assert second[14].numel() == 9 * 64 and second[15] is not first[15]
    assert verify.try_gather(**args) is None
    assert plan.op.call_count == 3


@pytest.mark.parametrize("reason", ["missing", "disabled", "rejected", "qualified", "fault"])
def test_probe_only_falls_back_on_missing_or_rejected_dedup(reason, monkeypatch):
    op = NS(dsv4_gather_upconvert_dual_k_cache_paged=Mock())
    if reason != "missing":
        op.dsv4_gather_upconvert_dual_dedup_k_cache_paged = Mock()
    attempts = []

    def probe(plan):
        attempts.append(plan.dedup)
        if plan.dedup and reason == "fault":
            raise RuntimeError("device fault")
        return None if plan.dedup and reason == "rejected" else plan

    monkeypatch.setattr(verify, "_probe", probe)
    args = op, object(), object(), torch.device("cpu"), reason != "disabled"
    if reason == "fault":
        with pytest.raises(RuntimeError, match="device fault"):
            verify._select_gather(*args)
        assert attempts == [True]
        return
    plan = verify._select_gather(*args)
    assert plan.dedup == (reason == "qualified")
    assert attempts == ([True, False] if reason == "rejected" else [plan.dedup])


class Compilation:
    def __init__(self):
        self.static_forward_context = {}
        self.cudagraph_mode = NS(name="FULL_AND_PIECEWISE")


def make_config():
    return NS(
        model_config=NS(hf_config=NS(model_type="deepseek_v41"), dtype=torch.bfloat16,
                        quantization="hcu_dsv41_ct_w4a8"),
        use_v2_model_runner=True, compilation_config=Compilation(),
        speculative_config=NS(method="dspark", num_speculative_tokens=5,
                              draft_sample_method="probabilistic"),
        parallel_config=NS(
            tensor_parallel_size=1, pipeline_parallel_size=1, prefill_context_parallel_size=1,
            decode_context_parallel_size=1, data_parallel_size=8, data_parallel_size_local=8,
            all2all_backend="deepep_low_latency", enable_expert_parallel=True,
        ),
    )


@pytest.mark.parametrize("owner,field,value", [
    (None, "use_v2_model_runner", False),
    (None, "lora_config", object()),
    ("model_config", "hf_config", NS(model_type="deepseek_v4")),
    ("model_config", "quantization", "fp8"),
    ("model_config", "dtype", torch.float16),
    ("model_config", "enable_sleep_mode", True),
    ("model_config", "enforce_eager", True),
    ("speculative_config", "method", "dflash"),
    ("speculative_config", "draft_sample_method", "greedy"),
    ("speculative_config", "num_speculative_tokens", 4),
    ("speculative_config", "num_speculative_tokens_per_batch_size", {8: 4}),
    ("speculative_config", "enable_adaptive_verification", True),
    ("parallel_config", "data_parallel_size_local", 4),
    ("parallel_config", "data_parallel_size", 16),
    ("parallel_config", "enable_expert_parallel", False),
    ("parallel_config", "all2all_backend", "deepep_high_throughput"),
    ("parallel_config", "tensor_parallel_size", 2),
    ("parallel_config", "prefill_context_parallel_size", 2),
    ("parallel_config", "decode_context_parallel_size", 2),
    ("parallel_config", "pipeline_parallel_size", 2),
    ("parallel_config", "enable_dbo", True),
    ("parallel_config", "use_ubatching", True),
    ("parallel_config", "enable_elastic_ep", True),
    ("compilation_config", "cudagraph_mode", NS(name="PIECEWISE")),
])
def test_worker_admission(owner, field, value):
    config = make_config()
    assert verify._matches(config)
    setattr(getattr(config, owner) if owner else config, field, value)
    assert not verify._matches(config)


@pytest.fixture
def worker(monkeypatch, case):
    plan, args = case
    cfg = make_config()
    monkeypatch.setattr(verify, "_PLANS", {})
    monkeypatch.setitem(sys.modules, "vllm", NS(envs=NS(VLLM_BATCH_INVARIANT=False)))
    monkeypatch.setattr(verify, "prepare_verify_gather", lambda _: plan)
    verify.qualify_verify_gather(cfg, plan.device)
    assert len(verify._PLANS) == 1
    swa = NS(num_decodes=10, num_decode_tokens=60, num_prefill_tokens=0)
    ctx = NS(no_compile_layers=cfg.compilation_config.static_forward_context,
             attn_metadata={"layer.swa_cache": swa}, batch_descriptor=None,
             ubatch_slices=None, cudagraph_runtime_mode=NS(name="NONE"))
    monkeypatch.setattr(verify, "_capture_context", lambda _: ctx)
    return cfg, ctx, swa


@pytest.mark.parametrize("requests", [None, 10])
def test_v2_generated_batch_descriptor_allows_target(worker, case, requests):
    _, ctx, _ = worker
    _, args = case
    ctx.batch_descriptor = NS(num_tokens=60, num_reqs=requests, has_lora=False, num_active_loras=0)
    assert verify.try_gather(**args) is not None
    assert ctx._hcu_mla_verify_scope.calls == 1


@pytest.mark.parametrize("field,value", [
    ("num_tokens", 54), ("num_reqs", 12), ("has_lora", True), ("num_active_loras", 1),
])
def test_conflicting_batch_descriptor_rejected(worker, case, field, value):
    _, ctx, _ = worker
    plan, args = case
    ctx.batch_descriptor = NS(num_tokens=60, num_reqs=None, has_lora=False, num_active_loras=0)
    setattr(ctx.batch_descriptor, field, value)
    assert verify.try_gather(**args) is None
    plan.op.assert_not_called()


def test_draft_with_matching_descriptor_still_skips(worker, case):
    _, ctx, swa = worker
    plan, args = case
    ctx.batch_descriptor = NS(num_tokens=60, num_reqs=None, has_lora=False, num_active_loras=0)
    swa.num_decodes = 12
    assert verify.try_gather(**args) is None
    plan.op.assert_not_called()


def test_registration_follows_owner_and_capture(worker, case, monkeypatch):
    cfg, ctx, _ = worker
    plan, args = case
    assert verify.try_gather(**args) is not None
    assert verify.try_gather(**args) is not None
    assert ctx._hcu_mla_verify_scope.calls == 2
    other = NS(**{k: v for k, v in vars(ctx).items() if not k.startswith("_")})
    monkeypatch.setattr(verify, "_capture_context", lambda _: other)
    assert verify.try_gather(**args) is not None
    assert other._hcu_mla_verify_scope.calls == 1
    assert other._hcu_mla_verify_scope is not ctx._hcu_mla_verify_scope
    cfg.model_config.enforce_eager = True
    verify.qualify_verify_gather(cfg, plan.device)
    assert not verify._PLANS
    assert verify.try_gather(**args) is None


@pytest.mark.parametrize("field", [
    "process", "owner", "metadata", "draft", "mixed", "tokens", "ubatch",
    "descriptor", "mode", "destroyed", "warmup",
])
def test_foreign_or_non_target_graph_skips_before_dispatch(worker, case, field, monkeypatch):
    cfg, ctx, swa = worker
    plan, args = case
    if field == "process":
        monkeypatch.setattr(verify, "os", NS(getpid=lambda: -1))
    elif field == "owner":
        ctx.no_compile_layers = {}
    elif field == "metadata":
        ctx.attn_metadata = [{}]
    elif field == "draft":
        swa.num_decodes = 12
    elif field == "mixed":
        swa.num_prefill_tokens = 5
    elif field == "tokens":
        swa.num_decode_tokens = 48
    elif field == "ubatch":
        ctx.ubatch_slices = [object()]
    elif field == "descriptor":
        ctx.batch_descriptor = object()
    elif field == "mode":
        ctx.cudagraph_runtime_mode.name = "PIECEWISE"
    elif field == "destroyed":
        cfg.compilation_config = None
        assert not verify._PLANS
    elif field == "warmup":
        monkeypatch.setattr(verify, "_capture_context", lambda _: None)
    assert verify.try_gather(**args) is None
    plan.op.assert_not_called()
