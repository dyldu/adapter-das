# SPDX-License-Identifier: Apache-2.0
"""Check the gfx938 PCP compressor against an independent FP32 projection."""
import weakref
from functools import wraps
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from hcu_adapter.kernels import pcp_fork

torch = pytest.importorskip("torch")


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or
    getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx938",
    reason="requires gfx938",
)


@pytest.fixture
def projection():
    pytest.importorskip("vllm.models.deepseek_v41.attention")
    cls = pcp_fork.build_classes()["attention"]
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.aux_stream_list = None
    torch.manual_seed(29)
    x = torch.randn(4096, 5120, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(1024, 5120, device=x.device, dtype=x.dtype)
    layer.compressor = SimpleNamespace(fused_wkv_wgate=SimpleNamespace(weight=w))
    layer._fused_wqa_wkv_gemm = lambda hidden: hidden
    layer.indexer = SimpleNamespace(weights_proj=lambda hidden: (hidden[:, :1], None))
    return layer, x, w


@torch.inference_mode()
def test_pcp_compressor_channels(projection):
    layer, x, w = projection
    cls = type(layer)
    qr, score, idx = layer._run_parallel_input_projections(x)
    assert qr is x and score.is_contiguous() and score.dtype == torch.float32
    torch.testing.assert_close(idx, x[:, :1])
    torch.testing.assert_close(score, x.float() @ w.float().T, atol=2e-3, rtol=2e-5)
    with patch.object(cls.__base__, "_run_parallel_input_projections") as original:
        for other in (x[:257], x[:, ::2]):
            assert layer._run_parallel_input_projections(other) is original.return_value
        layer.aux_stream_list = []
        assert layer._run_parallel_input_projections(x) is original.return_value
        layer.aux_stream_list = None
        layer.compressor = None
        assert layer._run_parallel_input_projections(x) is original.return_value
        assert original.call_count == 4


@pytest.mark.parametrize("failure", ["second_mm", "cat"])
@torch.inference_mode()
def test_compressor_oom_retries_only_score(projection, monkeypatch, failure):
    layer, x, weight = projection
    layer._fused_wqa_wkv_gemm = Mock(return_value=x)
    layer.indexer.weights_proj = Mock(return_value=(x[:, :1], None))
    mm = torch.mm
    widths = []
    tiles = []

    def project(a, b, *, out_dtype):
        widths.append(b.shape[1])
        if failure == "second_mm" and len(widths) == 2:
            raise torch.OutOfMemoryError("second tile")
        if b.shape[1] == 1024:
            assert all(ref() is None for ref in tiles)
        result = mm(a, b, out_dtype=out_dtype)
        if b.shape[1] == 512:
            tiles.append(weakref.ref(result))
        return result

    def fail_cat(parts, dim):
        assert failure == "cat" and len(parts) == 2 and dim == 1
        raise torch.OutOfMemoryError("concatenation")

    monkeypatch.setattr(torch, "mm", project)
    monkeypatch.setattr(torch, "cat", fail_cat)
    qr, score, idx = layer._run_parallel_input_projections(x)
    assert widths == [512, 512, 1024]
    assert qr is x and torch.equal(idx, x[:, :1])
    assert torch.equal(score, mm(x, weight.T, out_dtype=torch.float32))
    layer._fused_wqa_wkv_gemm.assert_called_once_with(x)
    layer.indexer.weights_proj.assert_called_once_with(x)


@torch.inference_mode()
def test_compressor_defers_to_wrapped_core_projection(projection, monkeypatch):
    from vllm.models.deepseek_v41.attention import DeepseekV4Attention

    layer, x, _ = projection
    expected = (x, x[:, :1024].float(), None)

    @wraps(DeepseekV4Attention._run_parallel_input_projections)
    def plugin_projection(self, hidden_states):
        assert self is layer and hidden_states is x
        return expected

    monkeypatch.setattr(DeepseekV4Attention, "_run_parallel_input_projections", plugin_projection)
    assert layer._run_parallel_input_projections(x) is expected
