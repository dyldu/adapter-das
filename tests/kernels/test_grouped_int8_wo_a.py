# SPDX-License-Identifier: Apache-2.0
"""Numerical and graph contracts for grouped channel-INT8 WO-A."""
import pytest
import torch
import triton

from hcu_adapter.kernels.grouped_int8_wo_a_triton import (
    _apply,
    _quantize_grouped_wo_a,
    grouped_int8_wo_a,
    supported,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="requires an HCU GPU",
)


@pytest.mark.parametrize("m,g,k,n", [
    (31, 8, 4096, 1024), (33, 8, 4096, 1024), (63, 8, 4096, 1024),
    (65, 8, 4096, 1024), (127, 8, 4096, 1024), (129, 8, 4096, 1024),
    (255, 8, 4096, 1024), (257, 8, 4096, 1024), (383, 8, 4096, 1024),
    (385, 8, 4096, 1024), (511, 8, 4096, 1024), (513, 8, 4096, 1024),
    (1024, 8, 4096, 1024), (385, 3, 513, 129),
])
@torch.inference_mode()
def test_tile_ranges_preserve_integer_projection(m, g, k, n):
    """Retiling must preserve the validated INT32 reduction and BF16 scale order."""
    torch.manual_seed(194)
    storage = torch.randn((m, g * 2, k), device="cuda", dtype=torch.bfloat16)
    storage[:, g:] = float("nan")
    x = storage[:, :g]
    w = torch.randint(-128, 128, (g * n, k), device="cuda", dtype=torch.int8).T
    ws = torch.rand((g * n, 1), device="cuda") * .001
    old_config = (16, 64, 256, 4) if m <= 16 else (32, 64, 128, 4)
    expected = _apply(x, w, ws, g, n, config=old_config)
    torch.testing.assert_close(
        grouped_int8_wo_a(x, w, ws, g, n), expected, rtol=0, atol=0,
    )


def reference(x, weight, scales, groups, rank):
    # The existing serving quantizer is the authority for code/scale parity.
    from vllm import _custom_ops as ops

    m, heads, dim = x.shape
    k = heads * dim // groups
    q, sx, _ = ops.scaled_int8_quant(
        x.reshape(m, groups, k).transpose(0, 1).reshape(groups*m, k).contiguous(),
        symmetric=True,
    )
    q = q.view(groups, m, k)
    sx = sx.view(groups, m)
    out = torch.stack([
        (q[g].float() @ weight[:, g*rank:(g+1)*rank].float())
        * sx[g, :, None] * scales.reshape(groups, rank)[g, None, :]
        for g in range(groups)
    ], dim=1).flatten(1).bfloat16()
    return out, q, sx


@pytest.mark.parametrize("m,g,k,n,padded", [
    (1, 1, 64, 17, False), (3, 3, 96, 47, True),
    (17, 4, 512, 65, False), (19, 2, 513, 129, True),
    (7, 8, 4096, 1024, True), (42, 8, 4096, 1024, False),
    (129, 8, 4096, 1024, True), (257, 8, 4096, 1024, True),
])
@torch.inference_mode()
def test_quantization_and_integer_projection(m, g, k, n, padded):
    torch.manual_seed(42)
    storage = torch.randn((m, g*(2 if padded else 1), k), device="cuda", dtype=torch.bfloat16)
    x = storage[:, :g]
    storage[:, g:] = float("nan")  # Padding must never participate in absmax.
    x[0, 0] = 0
    if m > 1:
        x[1, 0] *= 1e-20
    if m > 2:
        x[2, 0] *= 1e20
    w = torch.randint(-128, 128, (g*n, k), device="cuda", dtype=torch.int8).T
    ws = torch.rand((g*n, 1), device="cuda")*.01
    expected, rq, rs = reference(x, w, ws, g, n)
    q, sx = torch.empty_like(rq), torch.empty_like(rs)
    _quantize_grouped_wo_a[(g, m)](
        x, q, sx, m, g, k, x.stride(0), triton.next_power_of_2(k),
        num_warps=4, enable_fp_fusion=False,
    )
    assert torch.equal(q, rq)
    assert torch.equal(sx, rs)
    assert supported(x, w, ws, g, n)
    actual = grouped_int8_wo_a(x, w, ws, g, n)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=.008, atol=1e-25)


@torch.inference_mode()
def test_graph_replay_reads_changed_inputs_and_weights():
    torch.manual_seed(7)
    g, k, n, m = 3, 96, 47, 19
    x = torch.randn((m, g, k), device="cuda", dtype=torch.bfloat16)
    w = torch.randint(-128, 128, (g*n, k), device="cuda", dtype=torch.int8).T
    ws = torch.rand((g*n, 1), device="cuda")*.01
    for _ in range(3):
        grouped_int8_wo_a(x, w, ws, g, n)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = grouped_int8_wo_a(x, w, ws, g, n)
    graph.replay()
    first = out.clone()
    x.normal_()
    w.copy_(torch.randint_like(w, -128, 128))
    ws.mul_(.5)
    graph.replay()
    expected, _, _ = reference(x, w, ws, g, n)
    torch.testing.assert_close(out, expected, rtol=.008, atol=1e-6)
    assert not torch.equal(first, out)


@torch.inference_mode()
def test_native_ties_to_even():
    g, m, k, n = 3, 2, 64, 17
    x = torch.zeros((m, g, k), device="cuda", dtype=torch.bfloat16)
    values = torch.tensor([127., .5, 1.5, 2.5, -.5, -1.5, -2.5],
                          device="cuda", dtype=torch.bfloat16)
    x[:, :, :len(values)] = values
    w = torch.randint(-128, 128, (g*n, k), device="cuda", dtype=torch.int8).T
    ws = torch.ones((g*n, 1), device="cuda")
    expected, rq, rs = reference(x, w, ws, g, n)
    q, sx = torch.empty_like(rq), torch.empty_like(rs)
    _quantize_grouped_wo_a[(g, m)](
        x, q, sx, m, g, k, x.stride(0), k,
        num_warps=4, enable_fp_fusion=False,
    )
    assert torch.equal(q, rq) and torch.equal(sx, rs)
    assert q[0, 0, :7].tolist() == [127, 0, 2, 2, 0, -2, -2]
    torch.testing.assert_close(grouped_int8_wo_a(x, w, ws, g, n), expected,
                               rtol=0, atol=0)


@torch.inference_mode()
def test_empty_and_layout_rejection():
    w = torch.zeros((2*33, 96), device="cuda", dtype=torch.int8).T
    ws = torch.ones((66, 1), device="cuda")
    x = torch.empty((0, 2, 96), device="cuda", dtype=torch.bfloat16)
    out = grouped_int8_wo_a(x, w, ws, 2, 33)
    assert out.shape == (0, 66) and out.dtype == torch.bfloat16
    assert not supported(x, w.contiguous(), ws, 2, 33)
    assert not supported(x.float(), w, ws, 2, 33)
    assert not supported(x, w, ws[:, :0], 2, 33)
    with pytest.raises(ValueError):
        grouped_int8_wo_a(x, w.contiguous(), ws, 2, 33)
