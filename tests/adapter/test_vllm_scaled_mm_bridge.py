# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU binding contracts for both supported upstream INT8 call sites.

Run with HCU_ADAPTER_HOST=none; vendor/custom-op doubles execute no device math.
"""
from types import ModuleType, SimpleNamespace

import pytest
import torch

from hcu_adapter.infra import registry
from hcu_adapter.infra import hcu_config
from hcu_adapter.bridges import vllm as host, vllm_scaled_mm as bridge


@pytest.fixture
def startup(monkeypatch):
    module = ModuleType('vllm.model_executor.kernels.linear.scaled_mm.triton')
    exec('''
def triton_scaled_mm(input, weight, scale_a, scale_b, out_dtype, bias=None):
    return 'official'
class TritonFP8ScaledMMLinearKernel:
    def apply_scaled_mm(self, *args):
        return triton_scaled_mm(*args)
class TritonInt8ScaledMMLinearKernel:
    def apply_weights(self, *args):
        return triton_scaled_mm(*args)
''', module.__dict__)
    def vendor(a, b, scale_a, scale_b, m, n, k, transpose_flag, out_dtype, bias):
        raise AssertionError('CPU tests must not execute vendor math')
    monkeypatch.setattr(bridge, 'import_module', lambda name: {
        module.__name__: module,
        'lightop.gemm_ops': SimpleNamespace(hipblaslt_w8a8_channelwise_gemm=vendor),
    }[name])
    monkeypatch.setattr(host, 'detect_hcu', lambda: host.HcuDetection(True, 'gfx938', 'fixture'))
    monkeypatch.setattr(hcu_config, '_STATE', {'loaded': True, 'path': None,
                         'ops': {}, 'overrides': {}, 'hosts': {}})
    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    monkeypatch.setattr(registry, '_RECORDS', {})
    monkeypatch.setattr(registry, '_BOUND', {})
    publications = []
    class Op:
        def register_fake(self, fake):
            pass
        def __call__(self, *args):
            return 'custom-op'
    def custom_op(*args, **kwargs):
        publications.append(args[0])
        return Op()
    monkeypatch.setattr(torch.library, 'custom_op', custom_op)
    return module, publications


@pytest.mark.parametrize('site', ['v032-direct', 'v033-custom-op'])
@pytest.mark.parametrize('choice', ['auto', 'lightop'])
def test_both_supported_int8_sites_keep_official_methods(startup, site, choice):
    module, publications = startup
    hcu_config._STATE['ops']['vllm_scaled_mm'] = choice
    if site == 'v033-custom-op':
        exec('''
def _int8_scaled_mm_func(*args):
    return triton_scaled_mm(*args)
def apply_weights(self, *args):
    return _int8_scaled_mm_func(*args)
TritonInt8ScaledMMLinearKernel.apply_weights = apply_weights
''', module.__dict__)
    int8_method = module.TritonInt8ScaledMMLinearKernel.apply_weights
    fp8_method = module.TritonFP8ScaledMMLinearKernel.apply_scaled_mm
    assert bridge.install()
    assert module.TritonInt8ScaledMMLinearKernel.apply_weights is int8_method
    assert module.TritonFP8ScaledMMLinearKernel.apply_scaled_mm is fp8_method
    assert module.TritonInt8ScaledMMLinearKernel().apply_weights(*range(5)) == 'custom-op'
    assert module.TritonFP8ScaledMMLinearKernel().apply_scaled_mm(*range(5)) == 'custom-op'
    assert bridge.install() is False
    assert len(publications) == 1


@pytest.mark.parametrize('choice', ['auto', 'lightop'])
def test_unknown_host_site_stays_stock_in_auto_and_refuses_explicit(startup, choice):
    module, publications = startup
    hcu_config._STATE['ops']['vllm_scaled_mm'] = choice
    del module.TritonInt8ScaledMMLinearKernel
    original = module.triton_scaled_mm
    if choice == 'auto':
        assert bridge.install() is False
    else:
        with pytest.raises(host.VllmCompatibilityError, match='call site'):
            bridge.install()
    assert module.triton_scaled_mm is original
    assert registry.get('vllm_scaled_mm') is None
    assert not publications


@pytest.mark.parametrize('explicit_stream', [False, True])
@pytest.mark.parametrize('capturing', [False, True])
@pytest.mark.parametrize('optimized', [False, True])
@pytest.mark.parametrize('dtype', [torch.int8, torch.float8_e4m3fn])
def test_scaled_mm_warmup_and_fallback_use_tensor_device(
        startup, monkeypatch, capturing, optimized, dtype, explicit_stream):
    """CPU ownership doubles, with opposite capture states on the two devices."""
    from contextlib import contextmanager
    from hcu_adapter.kernels import fp8_scaled_mm_cpp, int8_scaled_mm_cpp, scaled_mm_lightop

    module, _ = startup
    original_scales = []

    def official(input, weight, scale_a, scale_b, out_dtype, bias=None):
        original_scales.append((scale_a, scale_b))
        return 'official'

    module.triton_scaled_mm = official
    caller, owner = torch.device('cuda:0'), torch.device('cuda:1')
    state = {'device': caller, 'native_calls': 0}

    @contextmanager
    def device_context(device):
        previous = state['device']
        state['device'] = device
        try:
            yield
        finally:
            state['device'] = previous

    def native(*args, **kwargs):
        assert state['device'] == owner
        state['native_calls'] += 1
        return 'native'

    def tuned(*args):
        assert state['device'] == owner
        return 'optimized' if optimized else None

    class Op:
        def __init__(self, dispatch):
            self.dispatch = dispatch
        def register_fake(self, fake):
            pass
        def __call__(self, *args):
            return self.dispatch(*args)

    monkeypatch.setattr(torch.library, 'custom_op', lambda name, fn, **kw: Op(fn))
    monkeypatch.setattr(torch.cuda, 'device', device_context)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda:
        capturing if state['device'] == owner else not capturing)
    monkeypatch.setattr(torch.cuda, 'default_stream', lambda device: 0)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: int(explicit_stream))
    monkeypatch.setattr(scaled_mm_lightop, 'supported', lambda *args: True)
    monkeypatch.setattr(scaled_mm_lightop, 'scaled_mm', native)
    monkeypatch.setattr(fp8_scaled_mm_cpp, 'try_scaled_mm', tuned)
    monkeypatch.setattr(int8_scaled_mm_cpp, 'try_scaled_mm', tuned)
    assert bridge.install()
    a = SimpleNamespace(device=owner, dtype=dtype, shape=(7, 1024))
    b = SimpleNamespace(shape=(1024, 1024), t=lambda: object())
    sb = torch.arange(2048, dtype=torch.float32).reshape(1024, 2)[:, :1]
    sa = torch.arange(14, dtype=torch.float32).reshape(7, 2)[:, :1]
    if dtype == torch.int8:
        expected = 'optimized' if optimized else 'official'
    elif capturing:
        expected = 'official'
    elif optimized:
        expected = 'optimized'
    elif explicit_stream:
        expected = 'official'
    else:
        expected = 'native'
    for _ in range(2):
        assert module.triton_scaled_mm(a, b, sa, sb, torch.bfloat16) == expected
        assert state['device'] == caller
    assert state['native_calls'] == (2 if expected == 'native' else 0)
    if dtype == torch.float8_e4m3fn and expected == 'official':
        assert len(original_scales) == 2
        for actual_a, actual_b in original_scales:
            assert actual_a.is_contiguous() and actual_b.is_contiguous()
            assert torch.equal(actual_a, sa)
            assert torch.equal(actual_b, sb)


@pytest.mark.parametrize('rows,has_bias,hip_result,capturing,expected', [
    (1, False, 'hip', False, 'hip'),
    (48, True, 'hip', True, 'hip'),
    (49, False, 'hip', False, 'lt'),
    (16, False, None, False, 'lt'),
    (16, True, None, False, 'official'),
    (0, False, 'hip', False, 'lt'),
    (8, False, None, True, 'lt'),
    (8, False, 'hip', True, 'hip'),
])
def test_native_hip_gemm_admission_keeps_vendor_and_official_fallback(
        startup, monkeypatch, rows, has_bias, hip_result, capturing, expected):
    """Use CPU tensors and provider doubles; never launch vendor/device math."""
    from contextlib import nullcontext
    from unittest.mock import Mock
    from hcu_adapter.kernels import int8_hip_gemm_cpp as int8_hip_gemm, int8_scaled_mm_cpp, scaled_mm_lightop

    module, _ = startup
    class Op:
        def __init__(self, dispatch):
            self.dispatch = dispatch
        def register_fake(self, fake):
            pass
        def __call__(self, *args):
            return self.dispatch(*args)
    monkeypatch.setattr(torch.library, 'custom_op', lambda name, fn, **kw: Op(fn))
    monkeypatch.setattr(torch.cuda, 'device', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: capturing)
    monkeypatch.setattr(scaled_mm_lightop, 'supported', lambda *args: True)
    hip = Mock(return_value=hip_result)
    lt = Mock(return_value='lt')
    warmup = Mock(return_value=True)
    monkeypatch.setattr(int8_hip_gemm, 'try_hip_scaled_mm', hip)
    monkeypatch.setattr(int8_hip_gemm, 'warmup', warmup)
    monkeypatch.setattr(int8_scaled_mm_cpp, 'try_scaled_mm', lt)
    assert bridge.install()
    a = torch.zeros((rows, 256), dtype=torch.int8)
    b = torch.zeros((256, 512), dtype=torch.int8)
    bias = torch.zeros(512, dtype=torch.bfloat16) if has_bias else None
    result = module.triton_scaled_mm(a, b, torch.ones(rows, 1), torch.ones(512, 1),
                                    torch.bfloat16, bias)
    assert result == expected
    admitted = 1 <= rows <= 48
    assert hip.call_count == int(admitted)
    assert warmup.call_count == int(admitted and not capturing)
    assert lt.call_count == int(not has_bias and (not admitted or hip_result is None))
    if admitted:
        assert hip.call_args.kwargs['bias'] is bias
