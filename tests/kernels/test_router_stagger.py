# SPDX-License-Identifier: Apache-2.0
"""Native accumulation order across variable rows and changing Graph inputs."""
import pytest
import torch

from hcu_adapter.kernels.router_stagger_triton import project, supported


@pytest.mark.parametrize('m',list(range(5))+list(range(32,65,2)))
@torch.inference_mode()
def test_native_logit_bytes_for_every_admitted_row_count(m):
    if not torch.cuda.is_available():pytest.skip('HCU required')
    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]!='gfx938':
        pytest.skip('Qualified gfx938 required')
    torch.manual_seed(231141+m)
    x=torch.randn(m,5120,device='cuda',dtype=torch.bfloat16)
    w=torch.randn(384,5120,device='cuda',dtype=torch.bfloat16)
    assert supported(x,w)
    if not m:
        y=project(x,w);assert y.shape==(0,384) and y.dtype==torch.float32
        return
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):project(x,w)
    stream.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):out=project(x,w)
    for amplitude in (.01,.25,8.):
        x.normal_(std=amplitude);w.normal_(std=.014)
        w[:192].copy_(w[0].expand(192,-1))
        before=x.clone();weight_before=w.clone()
        graph.replay()
        reference=torch.mm(x,w.T,out_dtype=torch.float32)
        torch.testing.assert_close(out.view(torch.uint8),reference.view(torch.uint8),rtol=0,atol=0)
        torch.testing.assert_close(before,x,rtol=0,atol=0)
        torch.testing.assert_close(weight_before,w,rtol=0,atol=0)


@torch.inference_mode()
def test_unsupported_cpu_shape_and_dtype():
    assert not supported(torch.zeros(7,5120,dtype=torch.bfloat16),
                         torch.zeros(384,5120,dtype=torch.bfloat16))


@torch.inference_mode()
def test_cancellation_keeps_native_experts_across_capture_buckets():
    if not torch.cuda.is_available():
        pytest.skip('HCU required')
    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx938':
        pytest.skip('Qualified gfx938 required')
    w = torch.zeros(384, 5120, device='cuda', dtype=torch.bfloat16)
    w[:, 0] = -1
    w[0, 0], w[0, 512], w[0, 640] = 64, -64, 2 ** -20
    w[1:6, 0], w[6, 0] = 1, 2 ** -21
    first_ids = None
    for m in (1, 2, 4, 32, 48, 64):
        x = torch.ones(m, 5120, device='cuda', dtype=torch.bfloat16)
        assert not supported(torch._neg_view(x), w)
        assert not supported(x, torch._neg_view(w))
        actual = project(x, w)
        native = torch.mm(x, w.T, out_dtype=torch.float32)
        torch.testing.assert_close(actual, native, rtol=0, atol=0)
        ids = actual[0].argsort(descending=True, stable=True)[:6]
        native_ids = native[0].argsort(descending=True, stable=True)[:6]
        assert torch.equal(ids, native_ids)
        if first_ids is not None:
            assert torch.equal(ids, first_ids)
        first_ids = ids


@pytest.mark.parametrize('renormalize', [False, True])
@torch.inference_mode()
def test_sqrtsoftplus_negative_logits_preserve_native_zero_ties(renormalize):
    if not torch.cuda.is_available():
        pytest.skip('HCU required')
    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx938':
        pytest.skip('Qualified gfx938 required')
    from hcu_adapter.kernels.fused_topk_bias_384_triton import fused_topk_bias_384_k6

    logits = torch.full((2, 384), -24., device='cuda')
    logits[:, -6:] = -19.
    bias = torch.zeros(384, device='cuda')
    kwargs = dict(scoring_func='sqrtsoftplus', renormalize=renormalize)
    weights, ids = fused_topk_bias_384_k6(logits, bias, **kwargs)
    assert torch.equal(ids, torch.arange(6, device='cuda').expand(2, -1))
    assert torch.equal(weights, torch.zeros_like(weights))
    # Reuse the captured addresses with different winning experts.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused_topk_bias_384_k6(logits, bias, **kwargs)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out_weights, out_ids = fused_topk_bias_384_k6(logits, bias, **kwargs)
    for start in (0, 100, 378):
        logits.fill_(-24.)
        logits[:, start:start + 6] = 1.
        graph.replay()
        eager_weights, eager_ids = fused_topk_bias_384_k6(logits, bias, **kwargs)
        assert torch.equal(out_ids, eager_ids)
        torch.testing.assert_close(out_weights, eager_weights, rtol=0, atol=0)
