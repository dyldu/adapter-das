# SPDX-License-Identifier: Apache-2.0
"""Check WO-A retile arithmetic and graph replay against integer references."""
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or
    getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx938",
    reason="requires gfx938",
)


def _reference(x, weight, scales):
    from lightop.quant import per_token_quant_int8

    m, g, k = x.shape
    n = weight.shape[0] // g
    q, sx = per_token_quant_int8(x.flatten(0, 1).contiguous())
    q, sx = q.reshape(m, g, k).int(), sx.reshape(m, g, 1)
    # Explicit integer multiplication/reduction is independent of Triton tile
    # choices. Check channels at both edges and the middle, including tails.
    cols = [0, n // 2, n - 1]
    w = weight.reshape(g, n, k)[:, cols].int()
    accum = (q.unsqueeze(2) * w).sum(-1, dtype=torch.int32)
    return (accum.float() * sx * scales.reshape(g, n)[:, cols]).bfloat16(), cols


@pytest.mark.parametrize("m,g,k,n", [
    (0, 8, 4096, 1024), (1, 8, 4096, 1024), (12, 8, 4096, 1024),
    (31, 3, 513, 129), (33, 3, 513, 129), (63, 3, 513, 129),
    (65, 3, 513, 129), (72, 8, 4096, 1024), (127, 3, 513, 129),
    (129, 3, 513, 129), (256, 8, 4096, 1024), (257, 8, 4096, 1024),
    (513, 8, 4096, 1024),
    (65, 4, 2048, 256), (129, 5, 3073, 257),
])
@torch.inference_mode()
def test_projection_matches_integer_reduction(m, g, k, n):
    from hcu_adapter.kernels.dsv41_grouped_int8_triton import grouped_projection

    torch.manual_seed(912)
    x = torch.randn((m, g, k), device="cuda", dtype=torch.bfloat16)
    if m:
        x[0, 0].zero_()
        x[-1, -1] *= .001
    weight = torch.randint(-128, 128, (g * n, k), device="cuda", dtype=torch.int8)
    scales = torch.rand((g * n, 1), device="cuda") * .02
    actual = grouped_projection(x, weight, scales)
    assert actual.shape == (m, g, n) and actual.is_contiguous()
    if m:
        expected, cols = _reference(x, weight, scales)
        torch.testing.assert_close(actual[:, :, cols], expected, rtol=0, atol=0)


@pytest.mark.parametrize("m,g,k,n,padded", [
    (72, 3, 513, 129, False),
    (257, 8, 4096, 1024, False), (257, 8, 4096, 1024, True),
    (4096, 8, 4096, 1024, False), (4096, 8, 4096, 1024, True),
])
@torch.inference_mode()
def test_graph_replay_consumes_changed_values(m, g, k, n, padded):
    from hcu_adapter.kernels.dsv41_grouped_int8_triton import (
        grouped_projection, try_grouped_projection,
    )

    project = try_grouped_projection if padded else grouped_projection
    torch.manual_seed(193)
    x = torch.randn((m, g, k), device="cuda", dtype=torch.bfloat16)
    weight = torch.randint(-128, 128, (g * n, k), device="cuda", dtype=torch.int8)
    scales = torch.rand((g * n, 1), device="cuda") * .02
    for _ in range(3):
        if project(x, weight, scales) is None:
            pytest.skip("native LightOP quantizer unavailable")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = project(x, weight, scales)
    graph.replay()
    initial = out.clone()
    x.normal_()
    weight.random_(-128, 128)
    scales.mul_(.5)
    graph.replay()
    # Sample the large step to bound the explicit integer reference's workspace.
    rows = [0, m // 2, m - 1] if m == 4096 else slice(None)
    expected, cols = _reference(x[rows], weight, scales)
    torch.testing.assert_close(out[rows][:, :, cols], expected, rtol=0, atol=0)
    assert not torch.equal(out, initial)


@pytest.mark.parametrize("pitch", [4096, 4160])
@torch.inference_mode()
def test_prefill_quantization_matches_lightop(pitch):
    from lightop.quant import per_token_quant_int8
    from hcu_adapter.kernels.dsv41_grouped_int8_triton import _quantize_wo_a, _quantizer

    quantize = _quantizer()
    if quantize is None:
        pytest.skip("native LightOP quantizer unavailable")
    torch.manual_seed(643)
    x = torch.randn((4096, 8, 4096), device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[-1].mul_(1e-12)
    expected, scales = per_token_quant_int8(x.flatten(0, 1))
    actual, row_scale = _quantize_wo_a(x, quantize, pitch)
    assert torch.equal(actual[:, :4096], expected)
    assert torch.equal(row_scale, scales.flatten())


@torch.inference_mode()
def test_padded_replay_matches_grouped_projection():
    from hcu_adapter.kernels.dsv41_grouped_int8_triton import (
        grouped_projection, try_grouped_projection,
    )

    torch.manual_seed(113)
    x = torch.randn((257, 8, 4096), device="cuda", dtype=torch.bfloat16)
    weight = torch.randint(-128, 128, (8192, 4096), device="cuda", dtype=torch.int8)
    scales = torch.rand((8192, 1), device="cuda") * .02
    actual = try_grouped_projection(x, weight, scales)
    if actual is None:
        pytest.skip("native LightOP quantizer unavailable")
    assert torch.equal(actual, grouped_projection(x, weight, scales))
