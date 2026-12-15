"""Exercise two bridge captures replaying concurrently after eager vendor use."""
import ctypes
from threading import Event
from types import SimpleNamespace

import torch
from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
from vllm.plugins import load_general_plugins


@torch.inference_mode()
def main():
    load_general_plugins()
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    from hcu_adapter.bridges.vllm_scaled_mm import install
    from hcu_adapter.kernels.fp8_scaled_mm_cpp import _library, try_scaled_mm
    from vllm.model_executor.kernels.linear.scaled_mm import triton as core

    config = VllmConfig(compilation_config=CompilationConfig(mode=0, custom_ops=["all"]))
    config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    with set_current_vllm_config(config):
        install()
    dtype = torch.float8_e4m3fn
    w = torch.randn(1024, 1024, device="cuda").to(dtype).T
    sw = torch.rand(1024, 2, device="cuda")[:, :1]
    assert not sw.is_contiguous()

    def call(x, sx):
        return core.triton_scaled_mm(x, w, sx, sw, torch.bfloat16, None)

    # No legacy-stream warmup yet. Even the first qualified explicit call
    # must leave handle creation to the legacy stream.
    x = torch.ones((42, 1024), device="cuda", dtype=dtype)
    sx = torch.ones((42, 1), device="cuda")
    cold_stream = torch.cuda.Stream()
    cold_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cold_stream):
        assert try_scaled_mm(x, w.T, sx, sw.contiguous()) is None
    cold_stream.synchronize()

    cases = []
    capture_stream = torch.cuda.Stream()
    for rows in (42, 57, 1):
        x = torch.randn(rows, 1024, device="cuda").to(dtype)
        sx = torch.rand(rows, 2, device="cuda")[:, :1]
        if rows == 1:
            x = x.expand(3, -1)[:1]
            assert x.is_contiguous() and x.stride() == (0, 1)
        else:
            assert not sx.is_contiguous()
        call(x, sx)
        assert _library.cache_info().currsize == 1
        capture_stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            y = call(x, sx)
        cases.append((graph, torch.cuda.Stream(), x, sx, y))

    for _ in range(3):
        for graph, stream, x, sx, _ in cases:
            x.copy_(torch.randn_like(x, dtype=torch.float32).to(dtype))
            sx.uniform_(.001, .1)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
        torch.cuda.synchronize()
        for _, _, x, sx, y in cases:
            expected = call(x, sx).float()
            assert float((y.float() - expected).norm() / expected.norm()) <= .005
    # Saturate all four eager handles on the same warmed shape. Two further
    # streams must both be able to compute the GEMM via the bridge.
    _, _, x, sx, _ = cases[0]
    sa, sb = sx.contiguous(), sw.contiguous()
    expected = call(x, sx).float()
    streams = [torch.cuda.Stream() for _ in range(6)]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    # A first allocator reservation on a stream may synchronize the device.
    # Warm the Triton launch and its transient allocations before closing the gate.
    from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
        triton_scaled_mm,
    )
    for stream in streams:
        with torch.cuda.stream(stream):
            triton_scaled_mm(x, w, sx.contiguous(), sw.contiguous(), torch.bfloat16, None)
        stream.synchronize()
    # Gate the legacy stream before any explicit stream claims a handle.
    # The four first-use calls must enqueue and return without synchronizing
    # the legacy stream. The gate also keeps all four completion events busy.
    gate_stream = torch.cuda.default_stream()
    gate = torch.cuda.Event()
    release = Event()
    timed_out = Event()
    callback_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

    @callback_type
    def hold_stream(_):
        if not release.wait(30):
            timed_out.set()

    launch = ctypes.CDLL("libgalaxyhip.so").hipLaunchHostFunc
    launch.argtypes = [ctypes.c_void_p, callback_type, ctypes.c_void_p]
    launch.restype = ctypes.c_int
    assert launch(gate_stream.cuda_stream, hold_stream, None) == 0
    outputs = []
    try:
        gate.record(gate_stream)
        for stream in streams[:4]:
            stream.wait_event(gate)
            with torch.cuda.stream(stream):
                assert try_scaled_mm(x, w.T, sa, sb) is not None
        for stream in streams[4:]:
            with torch.cuda.stream(stream):
                assert try_scaled_mm(x, w.T, sa, sb) is None
                outputs.append(call(x, sx))
    finally:
        release.set()
        torch.cuda.synchronize()
    assert not timed_out.is_set()
    for output in outputs:
        assert float((output.float() - expected).norm() / expected.norm()) <= .005
    print("Triton fallback: concurrent changed-input replays passed", flush=True)


if __name__ == "__main__":
    main()
