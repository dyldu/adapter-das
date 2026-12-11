# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Vendor algorithm changes preserve integer math, tails, and graph input ownership."""
import subprocess
import sys
import ctypes
import os
from functools import lru_cache
from pathlib import Path

import pytest
import torch

pytestmark=pytest.mark.skipif(
    not torch.cuda.is_available()
    or getattr(torch.cuda.get_device_properties(0),'gcnArchName','').split(':')[0]!='gfx938',
    reason='requires installed gfx938 hipBLASLt INT8 provider',
)


def _inputs(m,n,k):
    a=torch.randint(-8,9,(m,k),device='cuda',dtype=torch.int8)
    w=torch.randint(-8,9,(n,k),device='cuda',dtype=torch.int8)
    sa=2.**torch.randint(-12,-4,(m,1),device='cuda',dtype=torch.float32)
    sw=2.**torch.randint(-12,-4,(n,1),device='cuda',dtype=torch.float32)
    return a,w,sa,sw


def _independent(actual,a,w,sa,sw):
    expected=((a.cpu().int()@w.cpu().int().t()).float()*sa.cpu())*sw.cpu().t()
    torch.testing.assert_close(actual.cpu(),expected.bfloat16(),rtol=0,atol=0)


@lru_cache(maxsize=1)
def _capture_stream():
    return torch.cuda.Stream()


def _capture_scaled_mm(stream, a, w, sa, sw):
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert try_scaled_mm(a, w, sa, sw) is not None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = try_scaled_mm(a, w, sa, sw)
        assert output is not None  # This test must capture the vendor provider.
    return graph, output


def _run_with_fresh_stream_cache(check):
    subprocess.run(
        [sys.executable, '-c',
         'import runpy, sys; runpy.run_path(sys.argv[1])[sys.argv[2]]()',
         __file__, check.__name__],
        check=True, timeout=180,
    )


@pytest.fixture(scope='module')
def handle_fault_shim(tmp_path_factory):
    path = tmp_path_factory.mktemp('int8-handle-faults') / 'shim.so'
    source = Path(__file__).with_name('int8_handle_fault_shim.cpp')
    result = subprocess.run(['g++', '-std=c++17', '-shared', '-fPIC',
                             '-D__HIP_PLATFORM_AMD__', '-I/opt/dtk/include',
                             str(source), '-ldl', '-o', str(path)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert result.returncode == 0, result.stdout.decode(errors='replace')
    return path


def _run_with_handle_faults(check, shim, *args):
    preload = str(shim)
    if os.environ.get('LD_PRELOAD'):
        preload += ':' + os.environ['LD_PRELOAD']
    subprocess.run([sys.executable, '-c',
                    'import runpy,sys; runpy.run_path(sys.argv[1])[sys.argv[2]](*map(int,sys.argv[3:]))',
                    __file__, check.__name__, *map(str, args)],
                   env=dict(os.environ, LD_PRELOAD=preload), check=True, timeout=180)


@pytest.mark.parametrize('fail_from', [2, 4])
def test_optional_spare_allocation_failure_preserves_eager(handle_fault_shim, fail_from):
    _run_with_handle_faults(_check_optional_spare_oom, handle_fault_shim, fail_from)


@torch.inference_mode()
def _check_optional_spare_oom(fail_from):
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    values = _inputs(29, 160, 240)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    shim = ctypes.CDLL(None)
    shim.int8_test_reset()
    os.environ.update(INT8_TEST_LT_FAIL_FROM=str(fail_from), INT8_TEST_LT_FAILURE='alloc')
    with torch.cuda.stream(stream):
        output = try_scaled_mm(*values)
    assert output is not None
    stream.synchronize()
    _independent(output, *values)
    assert shim.int8_test_creates() == fail_from
    # A partial reserve remains usable; exhausted reserve falls back in capture.
    captures = []
    for _ in range(fail_from - 2):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = try_scaled_mm(*values)
        assert captured is not None
        captures.append((graph, captured))
    with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
        assert try_scaled_mm(*values) is None
    for graph, captured in captures:
        graph.replay()
        _independent(captured, *values)
    with torch.cuda.stream(stream):
        again = try_scaled_mm(*values)
    assert again is not None
    stream.synchronize()
    _independent(again, *values)


def test_nonallocation_spare_failure_still_propagates(handle_fault_shim):
    _run_with_handle_faults(_check_spare_internal_error, handle_fault_shim)


@torch.inference_mode()
def _check_spare_internal_error():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    values = _inputs(29, 160, 240)
    shim = ctypes.CDLL(None)
    shim.int8_test_reset()
    os.environ.update(INT8_TEST_LT_FAIL_FROM='2', INT8_TEST_LT_FAILURE='internal')
    with pytest.raises(RuntimeError, match='execution failed'):
        try_scaled_mm(*values)


def test_fifth_stream_reuses_handles_without_waiting_for_unrelated_work(handle_fault_shim):
    _run_with_handle_faults(_check_completed_slot_no_destroy, handle_fault_shim)


@torch.inference_mode()
def _check_completed_slot_no_destroy():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    values = _inputs(29, 160, 240)
    streams = [torch.cuda.Stream() for _ in range(5)]
    for stream in streams[:4]:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            assert try_scaled_mm(*values) is not None
        stream.synchronize()
    # Warm the allocator on stream 5 without creating a provider cache entry.
    with torch.cuda.stream(streams[4]):
        temporary = torch.empty((29, 160), device='cuda', dtype=torch.bfloat16)
    streams[4].synchronize()
    del temporary
    unrelated = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(unrelated):
        torch.cuda._sleep(2_000_000_000)
    assert not unrelated.query()
    shim = ctypes.CDLL(None)
    shim.int8_test_reset()
    with torch.cuda.stream(streams[4]):
        output = try_scaled_mm(*values)
    assert output is not None
    assert shim.int8_test_creates() == shim.int8_test_destroys() == 0
    assert not unrelated.query(), 'admission synchronized unrelated work'
    streams[4].synchronize()
    _independent(output, *values)
    unrelated.synchronize()


def test_retired_graph_handles_are_reused_without_destroy(handle_fault_shim):
    _run_with_handle_faults(_check_retired_handle_reuse, handle_fault_shim)


@torch.inference_mode()
def _check_retired_handle_reuse():
    import gc
    import time
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    values = _inputs(29, 160, 240)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    shim = ctypes.CDLL(None)
    shim.int8_test_reset()
    with torch.cuda.stream(stream):
        assert try_scaled_mm(*values) is not None
    stream.synchronize()
    graphs = []
    for _ in range(4):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            assert try_scaled_mm(*values) is not None
        graphs.append(graph)
    assert shim.int8_test_creates() == 5
    for graph in graphs:
        graph.reset()
    graphs.clear()
    gc.collect()
    torch.cuda.synchronize()
    os.environ.update(INT8_TEST_LT_FAIL_FROM='6', INT8_TEST_LT_FAILURE='alloc')
    deadline = time.monotonic() + 5
    while True:
        with torch.cuda.stream(stream):
            assert try_scaled_mm(*values) is not None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = try_scaled_mm(*values)
        if output is not None:
            break
        graph.reset()
        assert time.monotonic() < deadline, 'completed handles were not reusable'
        time.sleep(.01)
    assert shim.int8_test_destroys() == 0
    graph.replay()
    _independent(output, *values)


@torch.inference_mode()
def test_continuous_rows_and_odd_matrix_tails():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    torch.set_num_threads(2)
    torch.manual_seed(52)
    for m in range(1,258):
        args=_inputs(m,16*(m%7+1)+1,16*(m%9+1)+3)
        out=try_scaled_mm(*args)
        assert out is not None
        _independent(out,*args)


@pytest.mark.parametrize('m,n,k',[(7,192,256),(65,1024,512),(129,3073,513),
                                (513,257,131),(4096,257,131)])
@torch.inference_mode()
def test_graph_replay_reads_changed_inputs(m,n,k):
    a,w,sa,sw=_inputs(m,n,k)
    graph,out=_capture_scaled_mm(_capture_stream(),a,w,sa,sw)
    for _ in range(2):
        a.random_(-8,9);w.random_(-8,9);sa.mul_(.5);sw.mul_(2.)
        graph.replay()
        _independent(out,a,w,sa,sw)


def test_two_graphs_captured_on_one_stream_can_replay_on_two_streams():
    _run_with_fresh_stream_cache(_check_concurrent_graph_replays)


@torch.inference_mode()
def _check_concurrent_graph_replays():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm

    inputs = [_inputs(29, 160, 240), _inputs(43, 128, 256)]
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        for args in inputs:
            assert try_scaled_mm(*args) is not None
    captures = [_capture_scaled_mm(capture_stream, *args) for args in inputs]
    replay_streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in replay_streams:
        stream.wait_stream(capture_stream)
    for _ in range(4):
        for (graph, _), stream in zip(captures, replay_streams):
            with torch.cuda.stream(stream):
                graph.replay()
        # Eager work on the capture stream must not reuse either graph handle.
        with torch.cuda.stream(capture_stream):
            assert try_scaled_mm(*inputs[0]) is not None
    for stream in replay_streams:
        torch.cuda.current_stream().wait_stream(stream)
    for (_, output), args in zip(captures, inputs):
        _independent(output, *args)


def test_graph_survives_capturing_thread_exit():
    _run_with_fresh_stream_cache(_check_capture_thread_exit)


def test_parallel_branches_of_one_graph_use_separate_handles():
    _run_with_fresh_stream_cache(_check_multistream_capture)


@torch.inference_mode()
def _check_multistream_capture():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    inputs = [_inputs(29, 160, 240), _inputs(43, 128, 256)]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream, args in zip(streams, inputs):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            assert try_scaled_mm(*args) is not None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=streams[0]):
        streams[1].wait_stream(streams[0])
        first = try_scaled_mm(*inputs[0])
        with torch.cuda.stream(streams[1]):
            second = try_scaled_mm(*inputs[1])
        streams[0].wait_stream(streams[1])
        assert first is not None and second is not None
    for _ in range(4):
        for args in inputs:
            args[0].random_(-8, 9)
        graph.replay()
        for output, args in zip((first, second), inputs):
            _independent(output, *args)


@torch.inference_mode()
def _check_capture_thread_exit():
    from concurrent.futures import ThreadPoolExecutor
    args = _inputs(29, 160, 240)
    torch.cuda.synchronize()

    @torch.inference_mode()
    def capture():
        return _capture_scaled_mm(torch.cuda.Stream(), *args)

    with ThreadPoolExecutor(max_workers=1) as executor:
        graph, output = executor.submit(capture).result()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        args[0].random_(-8, 9)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    _independent(output, *args)


def test_cold_capture_does_not_create_handles_or_plans():
    _run_with_fresh_stream_cache(_check_cold_capture)


@torch.inference_mode()
def _check_cold_capture():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm, _library
    args = _inputs(29, 160, 240)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
        assert try_scaled_mm(*args) is None
    assert _library.cache_info().currsize == 0
    with torch.cuda.stream(stream):
        assert try_scaled_mm(*args) is not None
    cold_args = _inputs(31, 160, 240)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
        assert try_scaled_mm(*cold_args) is None


def test_serial_warmup_supports_concurrent_graphs_with_cold_auxiliary_streams():
    _run_with_fresh_stream_cache(_check_cold_auxiliary_capture)


@torch.inference_mode()
def _check_cold_auxiliary_capture():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    main=torch.cuda.Stream()
    auxiliaries=[torch.cuda.Stream(),torch.cuda.Stream()]
    captured=[]
    for _ in range(2):
        inputs=[_inputs(29,160,240) for _ in range(3)]
        main.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(main):
            for args in inputs:
                assert try_scaled_mm(*args) is not None
        # Core's overlap policy enables these auxiliary streams only during
        # capture. They have no eager cache, and every call shares one warmed
        # geometry while using different scale/input/output addresses.
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=main):
            outputs=[try_scaled_mm(*inputs[0])]
            for auxiliary,args in zip(auxiliaries,inputs[1:]):
                auxiliary.wait_stream(main)
                with torch.cuda.stream(auxiliary):
                    outputs.append(try_scaled_mm(*args))
            for auxiliary in auxiliaries:
                main.wait_stream(auxiliary)
        assert all(output is not None for output in outputs)
        captured.append((graph,inputs,outputs))
    replays=[torch.cuda.Stream(),torch.cuda.Stream()]
    for _ in range(3):
        for stream,(graph,inputs,outputs) in zip(replays,captured):
            for args in inputs:
                args[0].random_(-8,9)
                args[2].mul_(.5)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
        for stream,(graph,inputs,outputs) in zip(replays,captured):
            stream.synchronize()
            for output,args in zip(outputs,inputs):
                _independent(output,*args)


def test_graph_handle_budget_and_release_without_intervening_eager():
    _run_with_fresh_stream_cache(_check_graph_handle_budget)


@torch.inference_mode()
def _check_graph_handle_budget():
    import gc
    import time
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    args = _inputs(29, 160, 240)
    stream = torch.cuda.Stream()
    # Leave a prewarmed donor reserve available even when all 128 live graph
    # handles exhaust the budget. Re-admission must not rely on another eager
    # call to prune expired graph records or refill this reserve.
    reserve = torch.cuda.Stream()
    reserve.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(reserve):
        assert try_scaled_mm(*args) is not None
    reserve.synchronize()
    graphs = [_capture_scaled_mm(stream, *args)[0] for _ in range(128)]
    with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
        assert try_scaled_mm(*args) is None
    for graph in graphs:
        graph.reset()
    graphs.clear()
    gc.collect()
    torch.cuda.synchronize()
    # HIP may finish user-object callbacks asynchronously after reset().
    deadline = time.monotonic() + 5
    while True:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = try_scaled_mm(*args)
        if output is not None:
            graph.replay()
            _independent(output, *args)
            break
        assert time.monotonic() < deadline, 'graph handles were not released'
        time.sleep(.01)


def test_different_shapes_on_concurrent_streams():
    _run_with_fresh_stream_cache(_check_concurrent_eager_streams)


@torch.inference_mode()
def _check_concurrent_eager_streams():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm

    inputs = [_inputs(71, 192, 256), _inputs(93, 128, 512)]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for args, stream in zip(inputs, streams):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            assert try_scaled_mm(*args) is not None
    results = []
    for _ in range(4):
        for args, stream in zip(inputs, streams):
            with torch.cuda.stream(stream):
                results.append((try_scaled_mm(*args), args))
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    for out, args in results:
        _independent(out, *args)


def test_completed_stream_slots_recycle_while_their_graphs_remain_live():
    _run_with_fresh_stream_cache(_check_stream_cache_bound)


@torch.inference_mode()
def _check_stream_cache_bound():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm

    caller_stream = torch.cuda.current_stream()
    streams = [torch.cuda.Stream() for _ in range(12)]
    # V2 has separate streams for temporary memory-profiling graphs and real
    # target/draft graph banks. Sequential completed streams must not consume
    # the four eager slots permanently. Retain all graphs across evictions.
    captured = []
    for stream in streams:
        args = _inputs(29, 160, 240)
        graph, output = _capture_scaled_mm(stream, *args)
        stream.synchronize()
        captured.append((graph, output, args))
    for stream, (graph, output, args) in zip(streams, captured):
        args[0].random_(-8, 9)
        stream.wait_stream(caller_stream)
        with torch.cuda.stream(stream):
            graph.replay()
    for stream, (graph, output, args) in zip(streams, captured):
        stream.synchronize()
        _independent(output, *args)
    with torch.cuda.stream(streams[0]):
        assert try_scaled_mm(*args) is not None
    streams[0].synchronize()
    _independent(try_scaled_mm(*args), *args)


def test_busy_eager_stream_slots_are_not_recycled():
    _run_with_fresh_stream_cache(_check_busy_stream_slots)


@torch.inference_mode()
def _check_busy_stream_slots():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    args = _inputs(29, 160, 240)
    caller = torch.cuda.current_stream()
    streams = [torch.cuda.Stream() for _ in range(5)]
    for stream in streams[:4]:
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            assert try_scaled_mm(*args) is not None
        stream.synchronize()
    outputs=[]
    for stream in streams[:4]:
        with torch.cuda.stream(stream):
            torch.cuda._sleep(2_000_000_000)
            outputs.append(try_scaled_mm(*args))
    assert all(not stream.query() for stream in streams[:4])
    with torch.cuda.stream(streams[4]):
        assert try_scaled_mm(*args) is None
    for stream, output in zip(streams[:4], outputs):
        stream.synchronize()
        _independent(output, *args)
    with torch.cuda.stream(streams[4]):
        output = try_scaled_mm(*args)
        assert output is not None
    streams[4].synchronize()
    _independent(output, *args)


@pytest.mark.parametrize('m,n,k',[(6,32768,1280),(1,129280,5120),(42,5120,8192)])
@torch.inference_mode()
def test_projection_and_lm_head_match_current_provider_exactly(m,n,k,tmp_path,monkeypatch):
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm, _library
    from lightop.gemm_ops import hipblaslt_w8a8_channelwise_gemm
    # Regression tuning must not publish plans into the following service run.
    lib = _library()
    assert lib is not None
    monkeypatch.setattr(lib, 'plan_root', tmp_path)
    torch.manual_seed(91)
    a=torch.randint(-127,128,(m,k),device='cuda',dtype=torch.int8)
    w=torch.randint(-127,128,(n,k),device='cuda',dtype=torch.int8)
    sa=torch.rand(m,1,device='cuda')*.003
    sw=torch.rand(n,1,device='cuda')*.003
    ok,reference=hipblaslt_w8a8_channelwise_gemm(a,w,sa,sw,m,n,k,'NT',torch.bfloat16,None)
    assert ok
    actual=try_scaled_mm(a,w,sa,sw,tune=True)
    assert actual is not None
    torch.testing.assert_close(actual,reference.view(m,n),rtol=0,atol=0)


@pytest.mark.parametrize('m', [112, 128])
@pytest.mark.parametrize('k', [3072, 6144, 8192, 12288])
@torch.inference_mode()
def test_former_legacy_failures_write_correct_results_and_replay(m, k):
    """Previously blacklisted geometries need an independent numerical oracle."""
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    torch.set_num_threads(2)
    torch.manual_seed(m + k)
    a, w, sa, sw = _inputs(m, 6144, k)
    columns = [0, 3071, 6143]
    actual = try_scaled_mm(a, w, sa, sw)
    assert actual is not None
    _independent(actual[:, columns], a, w[columns], sa, sw[columns])
    graph, replayed = _capture_scaled_mm(_capture_stream(), a, w, sa, sw)
    a.random_(-8, 9)
    w.random_(-8, 9)
    sa.mul_(.5)
    graph.replay()
    _independent(replayed[:, columns], a, w[columns], sa, sw[columns])


@torch.inference_mode()
def test_offline_plan_reloads_and_unknown_names_fall_back(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm, _library
    args = _inputs(19, 192, 256)
    lib = _library()
    assert lib is not None
    monkeypatch.setattr(lib, 'plan_root', tmp_path)

    # Descriptors live per host thread. A new thread models a fresh process's
    # cold descriptor cache without serializing any vendor algorithm object.
    def fresh(tune=False):
        with ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(try_scaled_mm, *args, tune=tune).result()

    _independent(fresh(tune=True), *args)
    plans = list(tmp_path.glob('*/*.plan'))
    assert len(plans) == 1
    saved = plans[0].read_text()
    assert saved.strip()
    _independent(fresh(), *args)
    assert plans[0].read_text() == saved
    plans[0].write_text('unknown solution name\n')
    _independent(fresh(), *args)
    assert plans[0].read_text() == 'unknown solution name\n'


def test_shared_capture_group_retains_second_graph_after_first_destroyed():
    _run_with_fresh_stream_cache(_check_shared_capture_group_two_graphs)


@torch.inference_mode()
def _check_shared_capture_group_two_graphs():
    import gc
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm

    args_a = _inputs(29, 160, 240)
    args_b = _inputs(31, 160, 240)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert try_scaled_mm(*args_a) is not None
        assert try_scaled_mm(*args_b) is not None
    stream.synchronize()

    # Use raw HIP stream capture/instantiation so graph A is destroyed while
    # exec A stays alive, allowing graph B to potentially reuse graph A's hipGraph_t.
    hip = ctypes.CDLL('libamdhip64.so')
    hip.hipStreamBeginCapture.argtypes = [ctypes.c_void_p, ctypes.c_int]
    hip.hipStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    hip.hipGraphInstantiate.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
    ]
    hip.hipGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    hip.hipGraphDestroy.argtypes = [ctypes.c_void_p]
    hip.hipGraphExecDestroy.argtypes = [ctypes.c_void_p]

    raw_stream = ctypes.c_void_p(stream.cuda_stream)
    graph_a = ctypes.c_void_p()
    exec_a = ctypes.c_void_p()
    with torch.cuda.stream(stream):
        assert hip.hipStreamBeginCapture(raw_stream, 0) == 0
        out_a = try_scaled_mm(*args_a, capture_group=1)
        assert out_a is not None
        assert hip.hipStreamEndCapture(raw_stream, ctypes.byref(graph_a)) == 0
    assert hip.hipGraphInstantiate(ctypes.byref(exec_a), graph_a, None, None, 0) == 0
    assert hip.hipGraphDestroy(graph_a) == 0

    graph_b = ctypes.c_void_p()
    exec_b = ctypes.c_void_p()
    with torch.cuda.stream(stream):
        assert hip.hipStreamBeginCapture(raw_stream, 0) == 0
        out_b = try_scaled_mm(*args_b, capture_group=1)
        assert out_b is not None
        assert hip.hipStreamEndCapture(raw_stream, ctypes.byref(graph_b)) == 0
    assert hip.hipGraphInstantiate(ctypes.byref(exec_b), graph_b, None, None, 0) == 0
    assert hip.hipGraphDestroy(graph_b) == 0

    # Destroy exec A first: if graph B skipped attaching its own user-object
    # token (e.g. because graph_b reused graph_a's pointer), its shared handle
    # would be retired and potentially borrowed while exec B replays.
    assert hip.hipGraphExecDestroy(exec_a) == 0
    gc.collect()
    stream.synchronize()

    args_b[0].random_(-8, 9)
    args_b[2].mul_(0.5)
    assert hip.hipGraphLaunch(exec_b, raw_stream) == 0
    stream.synchronize()
    _independent(out_b, *args_b)
    assert hip.hipGraphExecDestroy(exec_b) == 0

    # Also verify standard PyTorch CUDAGraph A -> destroy A -> capture B -> replay B.
    g_a = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_a, stream=stream):
        p_a = try_scaled_mm(*args_a, capture_group=1)
        assert p_a is not None
    g_b = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_b, stream=stream):
        p_b = try_scaled_mm(*args_b, capture_group=1)
        assert p_b is not None
    g_a.reset()
    del g_a
    gc.collect()
    args_b[0].random_(-8, 9)
    g_b.replay()
    stream.synchronize()
    _independent(p_b, *args_b)


@torch.inference_mode()
def test_markov_noncontiguous_anchor_and_argmax_validation():
    from hcu_adapter.kernels.dsv41_int8_markov_triton import (
        fused_int8_markov_argmax,
        fused_int8_markov_greedy,
    )

    torch.manual_seed(77)
    m, n_spec, v, k = 4, 3, 512, 256
    w1 = torch.randn((v, k), device="cuda", dtype=torch.bfloat16)
    w2_q = torch.randint(-8, 9, (v, k), device="cuda", dtype=torch.int8)
    w2_s = torch.rand((v, 1), device="cuda", dtype=torch.float32) * 0.05
    base_logits = torch.randn((m, n_spec, v), device="cuda", dtype=torch.bfloat16)
    full_anchors = torch.arange(m * 2, device="cuda", dtype=torch.int64) * 13 % v
    strided_anchors = full_anchors[::2]
    assert not strided_anchors.is_contiguous()

    got_strided = fused_int8_markov_greedy(w1, w2_q, w2_s, base_logits, strided_anchors)
    got_contig = fused_int8_markov_greedy(w1, w2_q, w2_s, base_logits, strided_anchors.contiguous())
    assert torch.equal(got_strided, got_contig)

    q_embed = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
    s_embed = torch.rand((m,), device="cuda", dtype=torch.float32) * 0.05
    base_2d = base_logits[:, 0]
    expected = (
        base_2d.float()
        + ((q_embed.float() @ w2_q.float().t()) * s_embed[:, None] * w2_s.view(1, -1)).bfloat16().float()
    ).bfloat16().argmax(dim=-1)
    got_argmax = fused_int8_markov_argmax(q_embed, w2_q, s_embed, w2_s, base_logits=base_2d)
    assert torch.equal(got_argmax, expected)

    with pytest.raises(ValueError):
        fused_int8_markov_argmax(q_embed, w2_q, s_embed, w2_s[:-1])
    with pytest.raises(ValueError):
        fused_int8_markov_argmax(q_embed, w2_q, s_embed[:-1], w2_s)
    with pytest.raises(ValueError):
        fused_int8_markov_argmax(q_embed, w2_q, s_embed, w2_s, base_logits=base_2d.t())
    with pytest.raises(ValueError):
        fused_int8_markov_argmax(q_embed.float(), w2_q, s_embed, w2_s)
