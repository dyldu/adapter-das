# SPDX-License-Identifier: Apache-2.0
"""GPU-free admission checks for grouped WO-A's INT32 pointer offsets."""

import pytest
import torch

pytest.importorskip("triton")

from torch._subclasses.fake_tensor import FakeTensorMode

from hcu_adapter.kernels.grouped_int8_wo_a_triton import (
    grouped_int8_wo_a,
    supported,
)


@pytest.mark.parametrize("rows", [0, 3, 7, 19, 41, 257])
def test_live_heads_keep_token_major_fake_output(rows):
    with FakeTensorMode():
        x = torch.empty((rows, 128, 512), device="cuda", dtype=torch.bfloat16)[:, :64]
        weight = torch.empty((8192, 4096), device="cuda", dtype=torch.int8).T
        scales = torch.empty((8192, 1), device="cuda", dtype=torch.float32)
        assert supported(x, weight, scales, 8, 1024)
        out = grouped_int8_wo_a(x, weight, scales, 8, 1024)
        assert out.shape == (rows, 8192)
        assert out.dtype == torch.bfloat16 and out.is_contiguous()


def test_output_offsets_must_fit_int32_even_when_inputs_fit():
    # Small K and a wide output can fit both input/weight bounds while the
    # output offsets overflow. Fake tensors avoid allocating those buffers.
    with FakeTensorMode():
        groups, width, rank = 1, 64, 2**20
        weight = torch.empty((rank, width), device="cuda", dtype=torch.int8).T
        scales = torch.empty((rank, 1), device="cuda", dtype=torch.float32)
        below = torch.empty((2047, groups, width), device="cuda", dtype=torch.bfloat16)
        overflow = torch.empty((2048, groups, width), device="cuda", dtype=torch.bfloat16)
        assert supported(below, weight, scales, groups, rank)
        assert not supported(overflow, weight, scales, groups, rank)
