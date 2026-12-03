# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Vendor algorithm changes preserve integer math, tails, and graph input ownership."""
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


@pytest.mark.parametrize('m,n,k',[(7,192,256),(65,1024,512),(129,3073,513),(513,257,131)])
@torch.inference_mode()
def test_graph_replay_reads_changed_inputs(m,n,k):
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    a,w,sa,sw=_inputs(m,n,k)
    assert try_scaled_mm(a,w,sa,sw) is not None
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=try_scaled_mm(a,w,sa,sw)
    for _ in range(2):
        a.random_(-8,9);w.random_(-8,9);sa.mul_(.5);sw.mul_(2.)
        graph.replay()
        _independent(out,a,w,sa,sw)


@pytest.mark.parametrize('m,n,k',[(6,32768,1280),(1,129280,5120),(42,5120,8192)])
@torch.inference_mode()
def test_projection_and_lm_head_match_current_provider_exactly(m,n,k):
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    from lightop.gemm_ops import hipblaslt_w8a8_channelwise_gemm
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
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = try_scaled_mm(a, w, sa, sw)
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


@torch.inference_mode()
def test_bundled_plan_loads_with_empty_cache_and_local_plan_takes_priority(tmp_path, monkeypatch):
    import ctypes
    from concurrent.futures import ThreadPoolExecutor
    from hcu_adapter.kernels import int8_scaled_mm_cpp as kernel

    lib = kernel._library()
    assert lib is not None
    device = torch.device('cuda', torch.cuda.current_device())
    plans = kernel._bundled_plans(lib.vendor_digests, device)
    if not plans:
        pytest.skip('requires the DTK and CU count qualified by the bundled plans')
    assert kernel._bundled_plans((b'', b''), device) == {}
    monkeypatch.setattr(lib, 'plan_root', tmp_path)
    shapes = ((6, 32768, 1280), (1, 129280, 5120), (6, 5120, 2304))
    get_name = lib.hcu_int8_lt_name
    get_name.argtypes = [ctypes.c_int] * 4 + [ctypes.c_char_p, ctypes.c_size_t]
    get_name.restype = ctypes.c_int

    def execute(args, shape):
        out = kernel.try_scaled_mm(*args)
        name = ctypes.create_string_buffer(256)
        assert get_name(device.index, *shape, name, len(name)) == 1
        torch.cuda.synchronize(device)
        return out, name.value

    def fresh(args, shape):
        with ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(execute, args, shape).result()

    for shape in shapes:
        args = _inputs(*shape)
        torch.cuda.synchronize(device)
        output, selected = fresh(args, shape)
        assert selected == plans[shape]
        columns = [0, shape[1] // 2, shape[1] - 1]
        a, w, sa, sw = args
        _independent(output[:, columns], a, w[columns], sa, sw[columns])
        with monkeypatch.context() as context:
            context.setattr(kernel, '_bundled_plans', lambda *_: {})
            _, default = fresh(args, shape)
        if default != selected:
            break
    else:
        pytest.fail('expected a bundled selection distinct from the default heuristic')

    assert not list(tmp_path.rglob('*.plan'))
    plan, = tmp_path.glob('*/')
    (plan / ('_'.join(map(str, shape)) + '.plan')).write_bytes(default + b'\n')
    _, local = fresh(args, shape)
    assert local == default
