# SPDX-License-Identifier: Apache-2.0
"""GPU contracts and numerical parity tests for fused_topk_bias_384_k6."""
from __future__ import annotations

import pytest
import torch

from hcu_adapter.kernels.fused_topk_bias_384_triton import (
    fused_topk_bias_384_k6,
    supported_topk_384_k6,
)

_EXPERTS = 384
_TOPK = 6


def _is_gfx938() -> bool:
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return arch == "gfx938"


pytestmark = pytest.mark.skipif(not _is_gfx938(), reason="requires gfx938 HIP device")


def _reference_topk_bias_384_k6(
    logits: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    indices_dtype: torch.dtype = torch.int32,
    is_padding: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Core-parity sqrtsoftplus reference with lowest-ID ties."""
    x = logits.to(torch.float32)
    scores = torch.sqrt(torch.where(x > 20.0, x, torch.log(1.0 + torch.exp(x))))
    scores = torch.where(torch.isnan(scores) | (scores == float("-inf")), 0.0, scores)

    if bias is not None:
        eff_bias = bias.to(torch.float32).unsqueeze(0).expand_as(scores).clone()
    else:
        eff_bias = torch.zeros_like(scores)

    if bias_vl is not None and image_sentinel_lo > 0 and input_ids is not None:
        tok = input_ids[: logits.shape[0]].to(torch.int64)
        is_img = (tok >= image_sentinel_lo) & (tok < image_sentinel_lo + 5)
        vl_row = bias_vl.to(torch.float32).unsqueeze(0).expand_as(scores)
        eff_bias = torch.where(is_img.unsqueeze(1), vl_row, eff_bias)

    cand = scores + eff_bias
    cand = torch.where(torch.isnan(cand), float("-inf"), cand)

    # Sort descending while preserving lowest expert index on exact ties.
    topk_ids = torch.argsort(-cand, dim=-1, stable=True)[:, :_TOPK]
    topk_weights = torch.gather(scores, dim=-1, index=topk_ids)

    if renormalize:
        denom = topk_weights.sum(dim=-1, keepdim=True)
        denom = torch.where(denom > 0.0, denom, 1.0)
        topk_weights = topk_weights * (routed_scaling_factor / denom)
    else:
        topk_weights = topk_weights * routed_scaling_factor

    if is_padding is not None:
        pad = is_padding[: logits.shape[0]].unsqueeze(1)
        topk_weights = torch.where(pad, 0.0, topk_weights)
        topk_ids = torch.where(pad, -1, topk_ids)

    return topk_weights.to(torch.float32), topk_ids.to(indices_dtype)


@torch.inference_mode()
def test_supported_contract_rejects_sigmoid_bf16_fp16_and_short_padding() -> None:
    dev = torch.device("cuda:0")
    logits = torch.randn((12, _EXPERTS), dtype=torch.float32, device=dev)
    bias = torch.randn((_EXPERTS,), dtype=torch.float32, device=dev)

    assert supported_topk_384_k6(logits, bias, scoring_func="sqrtsoftplus")

    # F-006: only FP32 + sqrtsoftplus are qualified.
    assert not supported_topk_384_k6(logits, bias, scoring_func="sigmoid")
    assert not supported_topk_384_k6(
        logits.to(torch.bfloat16), bias, scoring_func="sqrtsoftplus"
    )
    assert not supported_topk_384_k6(
        logits.to(torch.float16), bias, scoring_func="sqrtsoftplus"
    )

    # F-001: shorter is_padding mask must be rejected (not truncated/dropped).
    short_pad = torch.zeros((8,), dtype=torch.bool, device=dev)
    assert not supported_topk_384_k6(
        logits, bias, scoring_func="sqrtsoftplus", is_padding=short_pad
    )
    exact_pad = torch.zeros((12,), dtype=torch.bool, device=dev)
    assert supported_topk_384_k6(
        logits, bias, scoring_func="sqrtsoftplus", is_padding=exact_pad
    )

    # Structural rejections.
    assert not supported_topk_384_k6(
        logits[:, ::2], bias[:192], scoring_func="sqrtsoftplus"
    )
    assert not supported_topk_384_k6(
        logits.t().contiguous().t(), bias, scoring_func="sqrtsoftplus"
    )
    assert not supported_topk_384_k6(logits, bias, scoring_func="sqrtsoftplus", topk=8)
    assert not supported_topk_384_k6(
        logits,
        bias,
        scoring_func="sqrtsoftplus",
        bias_vl=bias,
        image_sentinel_lo=100,
        input_ids=None,
    )
    assert not supported_topk_384_k6(
        logits.cpu(), bias.cpu(), scoring_func="sqrtsoftplus"
    )
    with torch.enable_grad():
        assert not supported_topk_384_k6(logits, bias, scoring_func="sqrtsoftplus")


@torch.inference_mode()
def test_sqrtsoftplus_matches_core_threshold_and_underflow() -> None:
    """F-003: -20/-18 underflow and >20 clamp match Core dsv4_topk.py:85."""
    dev = torch.device("cuda:0")
    vals = [-30.0, -20.0, -18.0, -16.0, -15.0, -10.0, -2.0, 0.0, 1.0, 19.9, 20.0, 20.1, 35.0]
    logits = torch.full((len(vals), _EXPERTS), -40.0, dtype=torch.float32, device=dev)
    for row, val in enumerate(vals):
        logits[row, :_TOPK] = val
    bias = torch.zeros((_EXPERTS,), dtype=torch.float32, device=dev)

    w, idx = fused_topk_bias_384_k6(
        logits,
        bias,
        scoring_func="sqrtsoftplus",
        renormalize=False,
        routed_scaling_factor=1.0,
    )
    ref_w, ref_idx = _reference_topk_bias_384_k6(
        logits,
        bias,
        renormalize=False,
        routed_scaling_factor=1.0,
    )
    assert torch.equal(idx, ref_idx)
    torch.testing.assert_close(w, ref_w, atol=1e-6, rtol=1e-6)
    # Specifically verify -20.0 (row 1) and -18.0 (row 2) match Core FP32 underflow (0.0).
    assert torch.equal(w[1], torch.zeros(_TOPK, dtype=torch.float32, device=dev))
    assert torch.equal(w[2], torch.zeros(_TOPK, dtype=torch.float32, device=dev))


@pytest.mark.parametrize("case", ("all_nan", "all_neginf", "partial_neginf", "nan_bigbias", "neg_inf_bias"))
@torch.inference_mode()
def test_nan_and_inf_rows_emit_strictly_unique_experts(case: str) -> None:
    """F-005: NaN/-inf rows must always produce 6 strictly distinct expert IDs."""
    dev = torch.device("cuda:0")
    logits = torch.full((4, _EXPERTS), -40.0, dtype=torch.float32, device=dev)
    bias = torch.zeros((_EXPERTS,), dtype=torch.float32, device=dev)

    if case == "all_nan":
        logits.fill_(float("nan"))
    elif case == "all_neginf":
        logits.fill_(float("-inf"))
    elif case == "partial_neginf":
        logits.fill_(float("-inf"))
        logits[:, 7] = 2.0
        logits[:, 133] = float("nan")
        logits[:, 300] = 0.5
    elif case == "nan_bigbias":
        logits.fill_(1.0)
        logits[:, 0] = float("nan")
        bias[0] = 100.0
    elif case == "neg_inf_bias":
        logits.fill_(float("nan"))
        bias.fill_(float("-inf"))

    w, idx = fused_topk_bias_384_k6(
        logits,
        bias,
        scoring_func="sqrtsoftplus",
        renormalize=True,
        routed_scaling_factor=1.0,
    )
    ref_w, ref_idx = _reference_topk_bias_384_k6(
        logits,
        bias,
        renormalize=True,
        routed_scaling_factor=1.0,
    )
    assert torch.isfinite(w).all()
    for row in range(idx.shape[0]):
        row_ids = idx[row].tolist()
        assert len(set(row_ids)) == _TOPK, f"{case} row {row} duplicated expert ids: {row_ids}"
        assert all(0 <= eid < _EXPERTS for eid in row_ids)

    assert torch.equal(idx, ref_idx)
    torch.testing.assert_close(w, ref_w, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("num_tokens", (0, 1, 8, 12, 30, 64, 128, 256))
@pytest.mark.parametrize("renormalize", (True, False))
@pytest.mark.parametrize("indices_dtype", (torch.int32, torch.int64))
@torch.inference_mode()
def test_decode_parity_with_bias_padding_vl_and_ties(
    num_tokens: int,
    renormalize: bool,
    indices_dtype: torch.dtype,
) -> None:
    torch.manual_seed(42 + num_tokens)
    dev = torch.device("cuda:0")
    logits = torch.randn((num_tokens, _EXPERTS), dtype=torch.float32, device=dev) * 3.0
    if num_tokens >= 3:
        # Inject exact tie on row 1 to validate deterministic lowest-ID tie breaking.
        logits[1, :12] = 5.0
    bias = torch.randn((_EXPERTS,), dtype=torch.bfloat16, device=dev) * 0.2
    bias_vl = torch.randn((_EXPERTS,), dtype=torch.float32, device=dev) * 0.3
    is_padding = (
        (torch.arange(num_tokens, device=dev) % 5 == 4)
        if num_tokens > 0
        else torch.zeros((0,), dtype=torch.bool, device=dev)
    )
    input_ids = torch.full((num_tokens,), 10, dtype=torch.int64, device=dev)
    if num_tokens >= 2:
        input_ids[0] = 1002
    scaling = 2.5

    w, idx = fused_topk_bias_384_k6(
        logits,
        bias,
        scoring_func="sqrtsoftplus",
        renormalize=renormalize,
        routed_scaling_factor=scaling,
        indices_dtype=indices_dtype,
        is_padding=is_padding,
        input_ids=input_ids,
        bias_vl=bias_vl,
        image_sentinel_lo=1000,
    )
    ref_w, ref_idx = _reference_topk_bias_384_k6(
        logits,
        bias,
        renormalize=renormalize,
        routed_scaling_factor=scaling,
        indices_dtype=indices_dtype,
        is_padding=is_padding,
        input_ids=input_ids,
        bias_vl=bias_vl,
        image_sentinel_lo=1000,
    )

    assert w.dtype == torch.float32
    assert idx.dtype == indices_dtype
    assert torch.equal(idx, ref_idx)
    torch.testing.assert_close(w, ref_w, atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_cudagraph_capture_replay_determinism() -> None:
    dev = torch.device("cuda:0")
    num_tokens = 16
    logits_buf = torch.randn((num_tokens, _EXPERTS), dtype=torch.float32, device=dev)
    bias = torch.randn((_EXPERTS,), dtype=torch.float32, device=dev)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused_topk_bias_384_k6(logits_buf, bias, scoring_func="sqrtsoftplus")
    stream.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        w_graph, idx_graph = fused_topk_bias_384_k6(
            logits_buf, bias, scoring_func="sqrtsoftplus"
        )

    new_logits = torch.randn((num_tokens, _EXPERTS), dtype=torch.float32, device=dev)
    logits_buf.copy_(new_logits)
    g.replay()
    torch.cuda.synchronize()

    w_eager, idx_eager = fused_topk_bias_384_k6(
        new_logits, bias, scoring_func="sqrtsoftplus"
    )
    assert torch.equal(idx_graph, idx_eager)
    torch.testing.assert_close(w_graph, w_eager, atol=0.0, rtol=0.0)
