# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU doubles for scope, admission and workspace lifetime. HCU math lives in
test_mla_sparse_decode.py alongside the independent FP64 reader.
"""
import sys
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


def test_two_pools_reuse_only_inside_the_same_forward(case):
    plan, args = case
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
