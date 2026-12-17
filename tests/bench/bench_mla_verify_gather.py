# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Compare compact BF16 with and without dedup for target verification on one gfx938."""
import statistics

import torch
from vllm import _custom_ops  # noqa: F401  register the selector operators

from hcu_adapter.kernels import mla_sparse_decode_dtk, mla_verify_gather_lightop
from hcu_adapter.kernels.mla_native_plan_triton import qualify_native_plan


def make_inputs(rows, shared, device):
    g = torch.Generator().manual_seed(81208)
    requests = rows // 6

    def pack(slots):
        pages = requests * slots // 32
        kv = (torch.randn(pages, 32, 512, generator=g) * .2).bfloat16()
        # Per page: all FP8/BF16 data followed by the scale bytes. UE8M0 127 = 1.
        data = torch.cat((kv[..., :448].to(torch.float8_e4m3fn).view(torch.uint8),
                          kv[..., 448:].contiguous().view(torch.uint8)), dim=-1)
        scales = torch.full((pages, 32 * 8), 127, dtype=torch.uint8)
        return torch.cat((data.flatten(1), scales), 1).view(pages, 32, 584).to(device)

    swa, extra = pack(256), pack(1536)
    seq = torch.arange(rows)[:, None] // 6
    window = 256 * seq + torch.arange(rows)[:, None] % 6 + torch.arange(128)
    keys = torch.stack([torch.randperm(1536, generator=g)[:512]
                        for _ in range(requests if shared else rows)])
    if shared:
        keys = keys.repeat_interleave(6, 0)
    q = (torch.randn(rows, 64, 512, generator=g) * .2).bfloat16().to(device)
    return dict(
        q=q, kv_cache=extra, swa_k_cache=swa, swa_only=False,
        topk_indices=(keys + 1536 * seq).int().to(device),
        topk_lens=torch.full((rows,), 512, device=device, dtype=torch.int32),
        swa_indices=window.int().to(device),
        swa_lens=torch.full((rows,), 128, device=device, dtype=torch.int32),
        swa_ragged_indices=None, swa_ragged_indptr=None,
        topk_ragged_indices=None, topk_ragged_indptr=None,
        attn_sink=torch.linspace(-1, 1, 64, device=device), scale=512 ** -.5,
        head_dim=512, nope_head_dim=448, rope_head_dim=64, epilogue=None,
    )


def measure(plan, args):
    rows = len(args['q'])
    output = torch.empty_like(args['q'])

    def run():
        with plan.capture(rows) as scope:
            result = mla_sparse_decode_dtk.try_decode(
                **args, provider=plan.provider, metadata_factory=plan.factory, output=output)
            assert result == 0
            assert scope.calls == 1

    for _ in range(3):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        run()
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(8):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(21):
            graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / 21)
    return output, statistics.median(times)


@torch.inference_mode()
def main():
    device = torch.device('cuda', torch.cuda.current_device())
    assert qualify_native_plan(device)
    plan = mla_verify_gather_lightop.prepare_verify_gather(device)
    plain = mla_verify_gather_lightop.prepare_verify_gather(device, allow_dedup=False)
    if plan is None or not plan.dedup or plain is None:
        raise RuntimeError('requires gfx938, native FlashMLA and LightOp dual and dedup gather')
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    print('rows pattern plain_us dedup_us time_delta relative_L2')
    with torch.cuda.stream(stream):
        for rows in (60, 72, 96, 144, 252):
            for shared in (True, False):
                args = make_inputs(rows, shared, device)
                expected, base = measure(plain, args)
                actual, new = measure(plan, args)
                error = (actual.float() - expected.float()).norm() / expected.float().norm()
                assert error < .01, (rows, shared, error)
                print(rows, 'shared' if shared else 'random', f'{base:.2f} {new:.2f}',
                      f'{new / base - 1:+.2%} {float(error):.5g}', flush=True)


if __name__ == '__main__':
    main()
