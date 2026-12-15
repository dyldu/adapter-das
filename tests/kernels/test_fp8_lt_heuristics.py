"""Installed native provider, graph ownership and metadata fallback contracts."""
import pytest
import torch

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='HCU required')

@pytest.fixture(scope='module',autouse=True)
def gfx938():
    if getattr(torch.cuda.get_device_properties(0),'gcnArchName','').split(':')[0]!='gfx938':
        pytest.skip('qualified gfx938 vendor family')

@pytest.mark.parametrize('m',[1,7,17,35,42,48,64,65,129,256])
@pytest.mark.parametrize('shape',[(1024,1024),(2048,4096)])
@torch.inference_mode()
def test_native_provider_changed_inputs_and_streams(m,shape):
    from hcu_adapter.kernels.fp8_scaled_mm_cpp import try_scaled_mm
    from hcu_adapter.kernels.scaled_mm_lightop import scaled_mm
    from lightop.gemm_ops import hipblaslt_w8a8_channelwise_gemm
    n,k=shape;torch.manual_seed(240000+m+n)
    a=torch.randn(m,k,device='cuda').to(torch.float8_e4m3fn)
    w=torch.randn(n,k,device='cuda').to(a.dtype)
    sa=torch.rand(m,1,device='cuda')*.1+.001
    sw=torch.rand(n,1,device='cuda')*.1+.001
    def call():return try_scaled_mm(a,w,sa,sw)
    def native():return scaled_mm(a,w.T,sa,sw,torch.bfloat16,None,gemm=hipblaslt_w8a8_channelwise_gemm)
    first=call();assert first is not None
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    for repeat in range(3):
        a.copy_((torch.randn_like(a,dtype=torch.float32)*(repeat+1)).to(a.dtype))
        sa.uniform_(.001,.1);sw.uniform_(.001,.1)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            result=call()
        eager=call();expected=native();torch.cuda.synchronize()
        assert result is not None
        assert torch.equal(result.view(torch.uint8),eager.view(torch.uint8))
        for actual in (result,eager):
            af,bf=actual.float(),expected.float()
            assert float((af-bf).norm()/bf.norm())<=.005
            assert float(torch.nn.functional.cosine_similarity(af.flatten(),bf.flatten(),dim=0))>=.99999
        for _ in range(5):assert torch.equal(call().view(torch.uint8),eager.view(torch.uint8))

@pytest.mark.parametrize('m,n,k,dtype',[(0,1024,1024,torch.float8_e4m3fn),
    (257,1024,1024,torch.float8_e4m3fn),(7,128,256,torch.float8_e4m3fn),
    (7,1024,1000,torch.float8_e4m3fn),(7,1024,1024,torch.int8)])
@torch.inference_mode()
def test_unsupported_is_untouched(m,n,k,dtype):
    from hcu_adapter.kernels.fp8_scaled_mm_cpp import try_scaled_mm
    a=torch.zeros(m,k,device='cuda',dtype=dtype);w=torch.ones(n,k,device='cuda',dtype=dtype)
    sa=torch.ones(m,1,device='cuda');sw=torch.ones(n,1,device='cuda')
    assert try_scaled_mm(a,w,sa,sw) is None
    assert (a.float()==0).all() and (w.float()==1).all()

@torch.inference_mode()
@pytest.mark.parametrize('warm', [False, True])
def test_capture_returns_triton_without_using_a_stream_handle(warm):
    from hcu_adapter.kernels.fp8_scaled_mm_cpp import try_scaled_mm
    a=torch.ones(23,1152,device='cuda').to(torch.float8_e4m3fn)
    w=torch.ones(1088,1152,device='cuda').to(a.dtype)
    sa=torch.ones(23,1,device='cuda');sw=torch.ones(1088,1,device='cuda')
    if warm:
        assert try_scaled_mm(a,w,sa,sw) is not None
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):assert try_scaled_mm(a,w,sa,sw) is None
    graph.replay()


def test_tuned_eager_and_concurrent_triton_replays_in_fresh_process():
    import subprocess
    import sys
    from pathlib import Path
    pytest.importorskip('vllm')
    script=Path(__file__).resolve().parents[1]/'tools/_probe_fp8_lt_cold_capture.py'
    result=subprocess.run([sys.executable,str(script)],stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,text=True,timeout=180)
    assert result.returncode==0,result.stdout
    assert 'concurrent changed-input replays passed' in result.stdout


def test_stream_slots_after_completion_event_failure(tmp_path):
    """Fault only this test DSO's completion fences, after real GEMM launches."""
    import ctypes
    import subprocess
    from pathlib import Path
    from hcu_adapter.kernels import fp8_scaled_mm_cpp as kernel

    shim = tmp_path / 'fault.cpp'
    shim.write_text('''
#include <hip/hip_runtime.h>
static bool fail_record, fail_drain;
extern "C" void arm(bool drain) { fail_record=true; fail_drain=drain; }
extern "C" hipError_t __real_hipEventRecord(hipEvent_t, hipStream_t);
extern "C" hipError_t __wrap_hipEventRecord(hipEvent_t event, hipStream_t stream) {
    if (fail_record) { fail_record=false; return hipErrorInvalidValue; }
    return __real_hipEventRecord(event, stream);
}
extern "C" hipError_t __real_hipStreamSynchronize(hipStream_t);
extern "C" hipError_t __wrap_hipStreamSynchronize(hipStream_t stream) {
    if (stream && fail_drain) { fail_drain=false; return hipErrorInvalidValue; }
    return __real_hipStreamSynchronize(stream);
}
''')
    lib_path = tmp_path / 'fault.so'
    subprocess.run(['g++', '-std=c++17', '-shared', '-fPIC', '-D__HIP_PLATFORM_AMD__',
                    '-I/opt/dtk/include', '-L/opt/dtk/lib', '-Wl,-rpath,/opt/dtk/lib',
                    '-Wl,--wrap=hipEventRecord,--wrap=hipStreamSynchronize',
                    str(Path(kernel.__file__).with_suffix('.cpp')), str(shim),
                    '-lhipblaslt', '-o', str(lib_path)], check=True)
    lib = ctypes.CDLL(str(lib_path))
    lib.arm.argtypes = [ctypes.c_bool]
    lib.arm.restype = None
    run = lib.hcu_fp8_lt_run
    run.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6 + [ctypes.c_int]
    a = torch.ones((1, 1024), device='cuda', dtype=torch.float8_e4m3fn)
    w = a.expand(1024, -1).contiguous()
    sa = torch.ones(1, device='cuda')
    sw = torch.ones(1024, device='cuda')
    out = torch.empty((1, 1024), dtype=torch.bfloat16, device='cuda')
    ptrs = [tensor.data_ptr() for tensor in (a, w, sa, sw, out)]
    def launch(stream):
        return run(1, 1024, 1024, *ptrs, stream.cuda_stream, 1)

    assert launch(torch.cuda.current_stream()) == 1  # Warm the shape before injecting failures.
    torch.cuda.synchronize()
    streams = [torch.cuda.Stream() for _ in range(5)]
    for stream in streams[:4]:
        lib.arm(True)
        assert launch(stream) == -1
        stream.synchronize()  # Test output is shared; the cache cannot observe this fence.
    assert launch(streams[4]) == 0  # Neither the completion event nor the drain succeeded.
    lib.arm(False)
    assert launch(streams[0]) == -1  # A successful drain now releases this slot.
    assert launch(streams[4]) == 1
    streams[4].synchronize()
    assert torch.all(out == 1024)
