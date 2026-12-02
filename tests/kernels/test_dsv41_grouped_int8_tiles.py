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
    (129, 3, 513, 129), (256, 8, 4096, 1024), (513, 8, 4096, 1024),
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


@torch.inference_mode()
def test_graph_replay_consumes_changed_values():
    from hcu_adapter.kernels.dsv41_grouped_int8_triton import grouped_projection

    torch.manual_seed(193)
    x = torch.randn((72, 3, 513), device="cuda", dtype=torch.bfloat16)
    weight = torch.randint(-128, 128, (3 * 129, 513), device="cuda", dtype=torch.int8)
    scales = torch.rand((3 * 129, 1), device="cuda") * .02
    for _ in range(3):
        grouped_projection(x, weight, scales)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = grouped_projection(x, weight, scales)
    graph.replay()
    initial = out.clone()
    x.normal_()
    weight.random_(-128, 128)
    scales.mul_(.5)
    graph.replay()
    expected, cols = _reference(x, weight, scales)
    torch.testing.assert_close(out[:, :, cols], expected, rtol=0, atol=0)
    assert not torch.equal(out, initial)
