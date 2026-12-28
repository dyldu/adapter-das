import pytest
import torch
from hcu_adapter.kernels.qsa_scatter_triton import scatter_rows


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("dtype,shape", [(torch.bfloat16,(11,2,8)), (torch.int64,(11,3)), (torch.float8_e4m3fn,(11,2,8))])
def test_qsa_scatter_reserved_duplicates_and_replay(dtype, shape):
    loc = torch.tensor([0, 1, 0, 3, 0, 5], device="cuda")
    dest = torch.zeros(shape, dtype=dtype, device="cuda")
    values = torch.arange(6 * dest[0].numel(), device="cuda").reshape(6,*shape[1:]).to(dtype)
    scatter_rows(dest, loc, values)
    torch.testing.assert_close(dest.float()[[1,3,5]], values.float()[[1,3,5]], rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scatter_rows(dest, loc, values)
    loc.copy_(torch.tensor([0, 2, 0, 4, 0, 7], device="cuda"))
    values.copy_(torch.full_like(values, 3))
    graph.replay()
    torch.testing.assert_close(dest.float()[[2,4,7]], values.float()[[1,3,5]], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("width", [3, 128, 129, 512, 513, 4096, 4097])
def test_scatter_strided_rows_and_clamped_indices(width):
    dest = torch.zeros((5, width), device="cuda", dtype=torch.int64)
    values = torch.arange(3 * width, device="cuda").reshape(width, 3).T
    loc = torch.tensor([-1, 2, 9], device="cuda", dtype=torch.int32)
    expected = dest.clone()
    expected[loc.long().clamp(0, 4)] = values
    scatter_rows(dest, loc, values)
    torch.testing.assert_close(dest, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_scatter_fp8_bytes(dtype):
    dest = torch.zeros((4, 128), device="cuda", dtype=torch.uint8)
    values = torch.arange(256, device="cuda").to(torch.uint8).reshape(2, 128)
    loc = torch.tensor([3, 1], device="cuda")
    scatter_rows(dest.view(dtype), loc, values.view(dtype))
    torch.testing.assert_close(dest[loc], values)


def test_scatter_empty_and_invalid_rows():
    dest = torch.ones(2, 3)
    scatter_rows(dest, torch.empty(0), torch.empty(0, 3))
    assert dest.sum().item() == 6
    with pytest.raises(ValueError, match="row count"):
        scatter_rows(dest, torch.tensor([0]), torch.empty(2, 3))
    with pytest.raises(ValueError, match="destination size"):
        scatter_rows(dest, torch.tensor([0]), torch.empty(1, 4))
