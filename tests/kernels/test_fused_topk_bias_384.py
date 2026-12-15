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
    topk_weights = (torch.gather(cand, dim=-1, index=topk_ids)
                    - torch.gather(eff_bias, dim=-1, index=topk_ids))
    topk_weights = torch.where(torch.isnan(topk_weights), 0.0, topk_weights)

    if renormalize:
        denom = torch.zeros_like(topk_weights[:, :1])
        for slot in range(_TOPK):
            denom += topk_weights[:, slot:slot + 1]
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


@pytest.mark.parametrize('renormalize', [False, True])
@pytest.mark.parametrize('indices_dtype', [torch.int32, torch.int64])
@torch.inference_mode()
def test_correction_bias_roundtrip_matches_native_and_graph(renormalize, indices_dtype):
    from vllm import _custom_ops  # noqa: F401; load the installed HCU kernels

    logits = torch.full((2, 384), -24., device='cuda')
    logits[:, :5] = -16.
    logits[:, 5] = -14.
    bias = torch.zeros(384, device='cuda')
    bias[:6] = 1.
    options = dict(renormalize=renormalize, routed_scaling_factor=2.5,
                   indices_dtype=indices_dtype)

    def native():
        weights = torch.empty(2, 6, device='cuda', dtype=torch.float32)
        ids = torch.empty(2, 6, device='cuda', dtype=indices_dtype)
        sources = torch.empty(2, 6, device='cuda', dtype=torch.int32)
        torch.ops._moe_C.topk_softplus_sqrt(
            weights, ids, sources, logits, renormalize, 2.5, bias,
            None, None, None, None, 0)
        return weights, ids

    expected_w, expected_ids = native()
    actual_w, actual_ids = fused_topk_bias_384_k6(logits, bias, **options)
    assert torch.equal(actual_ids, expected_ids)
    torch.testing.assert_close(actual_w, expected_w, atol=1e-5, rtol=1e-5)
    # The host reference must model the same rounded add/sub, independently
    # verified against the installed native operator rather than against itself.
    ref_w, ref_ids = _reference_topk_bias_384_k6(logits, bias, **options)
    assert torch.equal(ref_ids, expected_ids)
    torch.testing.assert_close(ref_w, expected_w, atol=1e-5, rtol=1e-5)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused_topk_bias_384_k6(logits, bias, **options)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured_w, captured_ids = fused_topk_bias_384_k6(logits, bias, **options)
    for offset, value in ((0, -13.), (100, -12.), (378, -14.)):
        logits.fill_(-24.)
        logits[:, offset:offset + 6] = value
        bias.zero_()
        bias[offset:offset + 6] = 1.
        graph.replay()
        expected_w, expected_ids = native()
        assert torch.equal(captured_ids, expected_ids)
        torch.testing.assert_close(captured_w, expected_w, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("renormalize", [False, True])
@torch.inference_mode()
def test_adjacent_fp32_logits_preserve_native_sixth_expert(renormalize):
    from vllm import _custom_ops  # noqa: F401

    # A one-ULP difference after sqrt can turn a native tie into a different
    # sixth expert. Include both a known counterexample and a sweep of pairs.
    device = torch.device("cuda")
    values = torch.linspace(-16., 4., 4096, device=device)
    values[0] = -1.1223828792572021
    higher = torch.nextafter(values, torch.full_like(values, float("inf")))
    rows = values.numel()
    logits = torch.full((rows, _EXPERTS), -24., device=device)
    logits[:, :5] = 6.
    bias = torch.zeros(_EXPERTS, device=device)
    weights = torch.empty(rows, _TOPK, device=device)
    ids = torch.empty_like(weights, dtype=torch.int32)
    sources = torch.empty_like(ids)

    def fused():
        return fused_topk_bias_384_k6(logits, bias, renormalize=renormalize,
                                      routed_scaling_factor=2.5)

    def compare(result):
        torch.ops._moe_C.topk_softplus_sqrt(
            weights, ids, sources, logits, renormalize, 2.5, bias,
            None, None, None, None, 0)
        assert torch.equal(result[1], ids)
        torch.testing.assert_close(result[0], weights, rtol=0, atol=0)

    logits[:, 5], logits[:, 6] = values, higher
    compare(fused())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused()
    for lo, hi in ((6, 5), (65, 383)):
        logits[:, 5:] = -24.
        logits[:, lo], logits[:, hi] = values, higher
        graph.replay()
        compare(captured)


@torch.inference_mode()
def test_topk_declines_unresolved_negative_views():
    logits = torch.randn(2, _EXPERTS, device="cuda")
    bias = torch.randn(_EXPERTS, device="cuda")
    tokens = torch.tensor([1000, 1004], device="cuda")
    assert supported_topk_384_k6(logits, bias, input_ids=tokens,
                                 bias_vl=bias, image_sentinel_lo=1000)
    assert not supported_topk_384_k6(logits, bias, bias_vl=bias, image_sentinel_lo=0)
    assert not supported_topk_384_k6(logits, bias, input_ids=tokens,
                                     bias_vl=bias[:2], image_sentinel_lo=0)
    assert not supported_topk_384_k6(torch._neg_view(logits), bias)
    assert not supported_topk_384_k6(logits, torch._neg_view(bias))
    assert not supported_topk_384_k6(logits, bias, input_ids=tokens,
                                     bias_vl=torch._neg_view(bias), image_sentinel_lo=1000)
    assert not supported_topk_384_k6(logits, bias, input_ids=torch._neg_view(tokens),
                                     bias_vl=bias, image_sentinel_lo=1000)


@pytest.mark.parametrize("case", (
    "all_nan", "all_neginf", "partial_neginf", "nan_bigbias", "neg_inf_bias",
    "finite_bias_below_sentinel",
))
@torch.inference_mode()
def test_nan_and_inf_rows_emit_strictly_unique_experts(case: str) -> None:
    """NaN/-inf and extreme finite bias must still produce six distinct IDs."""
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
    elif case == "finite_bias_below_sentinel":
        # Core clears each winner to -10000 and can reselect it after four
        # ordinary experts. The provider preserves its unique-expert contract.
        logits.zero_()
        bias.fill_(-20000.)
        bias[:4] = 0.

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
    if case == "finite_bias_below_sentinel":
        assert torch.equal(idx, torch.arange(_TOPK, device=dev, dtype=idx.dtype).expand_as(idx))
        torch.testing.assert_close(w.sum(dim=1), torch.ones(4, device=dev), atol=1e-6, rtol=1e-6)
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
