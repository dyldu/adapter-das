# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hcu_adapter.features.aiter import quant_aiter
from hcu_adapter.infra import hcu_env, registry


FP8 = torch.float8_e4m3fn
GROUPS = ["per_token_group_quant_fp8", "sglang_per_token_group_quant_fp8"]


@pytest.fixture
def installed(monkeypatch):
    def quantize(q, x, s):
        s.copy_(x.abs().amax(dim=1, keepdim=True) / 448)
        q.copy_((x / s).to(FP8))

    def quantize_tensor(q, x, s):
        s.fill_(x.abs().max() / 448)
        q.copy_((x / s).to(FP8))

    vendor = SimpleNamespace(
        dynamic_per_token_scaled_quant=Mock(side_effect=quantize),
        dynamic_per_tensor_quant=Mock(side_effect=quantize_tensor),
        fuse_silu_mul_per_token_quant=Mock(), per_token_group_quant_fp8=Mock(),
    )
    originals = {name: Mock() for name in [*GROUPS, "scaled_fp8_quant"]}
    fk = SimpleNamespace(fp8_dtype=FP8, sglang_per_token_quant_fp8=None, **originals)
    fu = SimpleNamespace(sglang_per_token_quant_fp8=None)
    monkeypatch.setitem(sys.modules, "aiter", vendor)
    monkeypatch.setitem(sys.modules, "sglang.kernels.ops.quantization", SimpleNamespace(fp8_kernel=fk))
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.quantization", SimpleNamespace(fp8_utils=fu))
    monkeypatch.setattr(hcu_env, "resolve", lambda name: ("aiter", None))
    monkeypatch.setattr(registry, "register", Mock())
    quant_aiter.install()
    assert fu.sglang_per_token_quant_fp8 is fk.sglang_per_token_quant_fp8
    return fk, vendor.dynamic_per_token_scaled_quant, originals


@pytest.mark.parametrize("entry", ["sglang_per_token_quant_fp8", *GROUPS])
@pytest.mark.parametrize("buffers", ["", "q", "s", "qs"])
@pytest.mark.parametrize("fallback", [False, True])
def test_rowwise_outputs(installed, entry, buffers, fallback):
    fk, kernel, _ = installed
    if fallback:
        kernel.side_effect = RuntimeError("unavailable")
    x = torch.tensor([[0., 1., -2., 4.], [2., -8., 4., 0.]])
    weights = torch.zeros(4, 4, dtype=FP8)
    scales = torch.full((1, 4), -1.)
    q = weights[1:3]
    s = scales[:, 1:3].t()
    kwargs = {}
    if "q" in buffers:
        kwargs["output_q"] = q
    if "s" in buffers:
        kwargs["output_s"] = s
    args = (x, x.shape[-1]) if entry in GROUPS else (x,)
    actual_q, actual_s = getattr(fk, entry)(*args, **kwargs)
    kernel.assert_called_once()
    if "q" in buffers:
        assert actual_q is q
    if "s" in buffers:
        assert actual_s is s
    assert actual_q.dtype == FP8
    torch.testing.assert_close(actual_q.float(), torch.tensor([[0., 112., -224., 448.], [112., -448., 224., 0.]]))
    torch.testing.assert_close(actual_s, torch.tensor([[4.], [8.]]) / 448)
    assert not weights.float()[[0, 3]].any()
    assert (scales[:, [0, 3]] == -1).all()


@pytest.mark.parametrize("entry", GROUPS)
def test_group_buffers_forwarded(installed, entry):
    fk, kernel, originals = installed
    x = torch.ones(2, 8)
    q = torch.empty_like(x, dtype=FP8)
    s = torch.empty(2, 2)
    original = originals[entry]
    result = getattr(fk, entry)(x, 4, output_q=q, output_s=s)
    assert result is original.return_value
    assert original.call_args.kwargs["output_q"] is q
    assert original.call_args.kwargs["output_s"] is s
    kernel.assert_not_called()


@pytest.mark.parametrize("padding", [None, 5])
def test_scaled_dynamic_tensor_uses_public_aiter_entry(installed, padding):
    fk, rowwise, originals = installed
    kernel = sys.modules["aiter"].dynamic_per_tensor_quant
    x = torch.tensor([[0., 1., -2., 4.], [2., -8., 4., 0.]])
    q, s = fk.scaled_fp8_quant(x, num_token_padding=padding)
    kernel.assert_called_once()
    rowwise.assert_not_called()
    originals["scaled_fp8_quant"].assert_not_called()
    assert q.shape == (padding or 2, 4)
    torch.testing.assert_close(s, torch.tensor([8. / 448]))
    torch.testing.assert_close(q[:2].float(), torch.tensor(
        [[0., 56., -112., 224.], [112., -448., 224., 0.]]))


def test_scaled_dynamic_tensor_falls_back_to_public_original(installed):
    fk, _, originals = installed
    kernel = sys.modules["aiter"].dynamic_per_tensor_quant
    kernel.side_effect = RuntimeError("unavailable")
    x = torch.ones(2, 4)
    result = fk.scaled_fp8_quant(x, num_token_padding=5)
    assert result is originals["scaled_fp8_quant"].return_value
    originals["scaled_fp8_quant"].assert_called_once_with(
        x, None, num_token_padding=5, use_per_token_if_dynamic=False)


def test_scaled_other_arms_keep_public_original(installed):
    fk, _, originals = installed
    kernel = sys.modules["aiter"].dynamic_per_tensor_quant
    x = torch.ones(2, 4)
    scale = torch.tensor([0.01])
    assert fk.scaled_fp8_quant(x, scale=scale) is originals[
        "scaled_fp8_quant"].return_value
    assert fk.scaled_fp8_quant(x, use_per_token_if_dynamic=True) is originals[
        "scaled_fp8_quant"].return_value
    assert originals["scaled_fp8_quant"].call_count == 2
    kernel.assert_not_called()
