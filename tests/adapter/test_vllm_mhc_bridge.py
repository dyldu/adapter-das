# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Offline mHC publication/failure contracts; real installed/GPU probes separate.

Run: HIP_VISIBLE_DEVICES='' HCU_ADAPTER_HOST=none python -m pytest
tests/adapter/test_vllm_mhc_bridge.py. No framework/provider math is executed.
"""
import importlib
import json
import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hcu_adapter.bridges import vllm as host
from hcu_adapter.bridges import vllm_mhc as module
from hcu_adapter.infra import registry


@pytest.fixture
def seams(monkeypatch):
    m = importlib.reload(module)
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL','torch')
    monkeypatch.delenv('HCU_VLLM_MHC_MEGA', raising=False)
    monkeypatch.delenv('HCU_VLLM_MHC_DELAYED_FUSION', raising=False)
    monkeypatch.delenv('HCU_DISABLE_OPS',raising=False)
    monkeypatch.setattr(host,'detect_hcu',lambda:host.HcuDetection(True,'gfx936','test'))
    monkeypatch.setattr(host,'_installed_vllm_version',lambda:'0.33.0+compatible')
    selection={}; calls=[]; records=[]
    class Base:
        def __new__(cls):return object.__new__(selection.get(cls,cls))
        @classmethod
        def register_oot(cls,replacement):selection[cls]=replacement;return replacement
    class Pre(Base):
        def forward_hip(self,residual,fn,hc_scale,hc_base,rms_eps,hc_pre_eps,hc_sinkhorn_eps,
                        hc_post_mult_value,sinkhorn_repeat,n_splits=1,norm_weight=None,norm_eps=0.0):pass
    class Fused(Base):
        def forward_hip(self,x,residual,post_layer_mix,comb_res_mix,fn,hc_scale,hc_base,
                        rms_eps,hc_pre_eps,hc_sinkhorn_eps,hc_post_mult_value,sinkhorn_repeat,
                        n_splits=1,tile_n=1,norm_weight=None,norm_eps=0.0):pass
    class Delayed(Base):
        def _maybe_post(self,residual,sublayer_out,post_layer_mix,comb_res_mix):return residual
        def forward_hip(self,residual,fn,hc_scale,hc_base,rms_eps,hc_pre_eps,hc_sinkhorn_eps,
                        hc_post_mult_value,sinkhorn_repeat,pre_mix=None,x=None,norm_weight=None,
                        norm_eps=1e-6,sublayer_out=None,post_layer_mix=None,comb_res_mix=None):pass
    class Post(Base):
        def forward_hip(self,x,residual,post_layer_mix,comb_res_mix):pass
    def pre(residual,fn,hc_scale,hc_base,rms_eps,hc_pre_eps,hc_sinkhorn_eps,hc_post_mult_value,
            sinkhorn_repeat,n_splits=1):raise AssertionError('offline math forbidden')
    def post(x,residual,post_layer_mix,comb_res_mix):raise AssertionError('offline math forbidden')
    def register(name,function,*,mutates_args,fake_impl):calls.append(name)
    class ReplacementPre(Pre):pass
    class ReplacementFused(Fused):pass
    class ReplacementDelayed(Delayed):pass
    class ReplacementPost(Post):pass
    mhc=SimpleNamespace(MHCPreOp=Pre,MHCFusedPostPreOp=Fused,
                        MHCPreDelayedOp=Delayed,MHCPostOp=Post)
    envs=SimpleNamespace(environment_variables={})
    kernels=SimpleNamespace(mhc_pre_torch=pre,mhc_post_torch=post)
    modules={'vllm.model_executor.layers.mhc':mhc,
        'vllm.model_executor.kernels.mhc.torch':kernels,'vllm.ir':object(),'vllm.envs':envs,
        'vllm.ir.ops.layernorm':object(),
        'vllm.utils.torch_utils':SimpleNamespace(direct_register_custom_op=register)}
    monkeypatch.setattr(m,'import_module',modules.__getitem__)
    monkeypatch.setattr(m.inspect,'getfile',lambda obj:__file__)
    monkeypatch.setattr(m,'_declare',lambda *args:((pre,object(),ReplacementPre),
        (post,object(),ReplacementFused),(None,None,ReplacementPost),(None,None,ReplacementDelayed)))
    monkeypatch.setattr(m,'torch',SimpleNamespace(__version__='test',version=SimpleNamespace(hip='test')),raising=False)
    monkeypatch.setattr(registry,'register',lambda **kw:records.append(kw))
    yield SimpleNamespace(m=m,selection=selection,calls=calls,records=records,mhc=mhc,envs=envs,modules=modules)
    # Do not let an offline publication affect unrelated host tests.
    importlib.reload(module)


@pytest.mark.parametrize('arch',['gfx936','gfx938'])
def test_stock_and_kill_switch_import_no_framework(seams,monkeypatch,arch):
    s=seams
    monkeypatch.setattr(host,'detect_hcu',lambda:host.HcuDetection(True,arch,'test'))
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL','stock')
    monkeypatch.setattr(s.m,'import_module',lambda name:pytest.fail('stock imported '+name))
    assert not s.m.install()
    s.m.require_healthy()
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL','torch');monkeypatch.setenv('HCU_DISABLE_OPS','vllm_mhc')
    assert not s.m.install() and not s.calls


def test_kill_switch_precedes_invalid_mode(seams,monkeypatch):
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL','invalid')
    monkeypatch.setenv('HCU_DISABLE_OPS','vllm_mhc')
    assert not seams.m.install()
    seams.m.require_healthy()
    assert not seams.calls


def test_partial_framework_import_baseexception_cannot_be_retried(seams,monkeypatch):
    def broken_import(name):
        raise SystemExit('framework import interrupted')
    monkeypatch.setattr(seams.m,'import_module',broken_import)
    with pytest.raises(seams.m.MhcCompatibilityError,match='activation failed'):
        seams.m.install()
    for action in (seams.m.require_healthy,seams.m.install):
        with pytest.raises(seams.m.MhcCompatibilityError):action()
    assert not seams.calls


def test_publication_once_and_stable_cache_factor(seams):
    s=seams
    assert s.m.install() and s.m.install()
    assert s.calls==['hcu_adapter_mhc_pre','hcu_adapter_mhc_fused']
    assert s.records[0]['mechanism']==registry.MECH_SEAM
    assert s.records[0]['op']=='vllm_mhc'
    assert s.envs.environment_variables[s.m.COMPILE_FACTOR]().startswith('official-torch:')


@pytest.mark.parametrize('arch',['gfx936','gfx938'])
def test_admitted_arch_publishes_official_torch_candidate(seams,monkeypatch,arch):
    s=seams
    monkeypatch.setattr(host,'detect_hcu',lambda:host.HcuDetection(True,arch,'test'))
    assert s.m.install()
    s.m.require_healthy()
    assert s.calls==['hcu_adapter_mhc_pre','hcu_adapter_mhc_fused']
    assert len(s.records)==1 and s.records[0]['impl']=='torch'
    assert type(s.mhc.MHCPreOp()) is s.selection[s.mhc.MHCPreOp]
    assert type(s.mhc.MHCFusedPostPreOp()) is s.selection[s.mhc.MHCFusedPostPreOp]
    assert s.envs.environment_variables[s.m.COMPILE_FACTOR]().startswith('official-torch:')


@pytest.mark.parametrize('arch',['gfx928','gfx92a','gfx942',None])
def test_unvalidated_arch_rejected_before_import(seams,monkeypatch,arch):
    monkeypatch.setattr(host,'detect_hcu',lambda:host.HcuDetection(True,arch,'test'))
    monkeypatch.setattr(seams.m,'import_module',lambda name:pytest.fail('unvalidated arch imported '+name))
    with pytest.raises(seams.m.MhcCompatibilityError) as failure:seams.m.install()
    assert f'got detected=True, arch={arch!r}' in str(failure.value)
    assert not seams.calls and not seams.records


@pytest.mark.parametrize('arch',['gfx936','gfx938'])
def test_arch_name_without_detected_hcu_rejected_before_import(seams,monkeypatch,arch):
    monkeypatch.setattr(host,'detect_hcu',lambda:host.HcuDetection(False,arch,'test'))
    monkeypatch.setattr(seams.m,'import_module',lambda name:pytest.fail('non-HCU imported '+name))
    with pytest.raises(seams.m.MhcCompatibilityError) as failure:seams.m.install()
    assert f'got detected=False, arch={arch!r}' in str(failure.value)
    assert not seams.calls and not seams.records


@pytest.mark.parametrize('version',['0.32.1','1!0.33.0','0.34.0'])
def test_feature_release_line_does_not_widen_host_admission(seams,monkeypatch,version):
    monkeypatch.setattr(host,'_installed_vllm_version',lambda:version)
    with pytest.raises(seams.m.MhcCompatibilityError,match='0.33'):seams.m.install()
    assert not seams.calls


def test_abi_change_and_preexisting_owner_fail_before_publication(seams,monkeypatch):
    s=seams;monkeypatch.setattr(s.mhc.MHCPreOp,'forward_hip',lambda self,unknown:None)
    with pytest.raises(s.m.MhcCompatibilityError,match='ABI'):s.m.install()
    assert not s.calls and not s.records


def test_preexisting_owner_is_not_replaced(seams):
    s=seams
    class Foreign(s.mhc.MHCPreOp):pass
    s.selection[s.mhc.MHCPreOp]=Foreign
    with pytest.raises(s.m.MhcCompatibilityError,match='another owner'):s.m.install()
    assert s.selection[s.mhc.MHCPreOp] is Foreign and not s.calls


@pytest.mark.parametrize('mutation',['clear','foreign','factor','policy'])
def test_late_drift_refuses_read_and_retry_without_repair(seams,monkeypatch,mutation):
    s=seams;s.m.install();original=s.mhc.MHCPreOp
    if mutation=='clear':s.selection.clear()
    elif mutation=='foreign':
        class Foreign(original):pass
        s.selection[original]=Foreign
    elif mutation=='factor':s.envs.environment_variables[s.m.COMPILE_FACTOR]=lambda:'foreign'
    else:monkeypatch.setenv('HCU_VLLM_MHC_IMPL','stock')
    with pytest.raises(s.m.MhcCompatibilityError):s.m.require_healthy()
    with pytest.raises(s.m.MhcCompatibilityError):s.m.install()
    assert len(s.calls)==2


def test_mega_policy_change_after_publication_is_latched(seams, monkeypatch):
    s = seams
    s.m.install()
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '1')
    with pytest.raises(s.m.MhcCompatibilityError, match='mega startup policy changed'):
        s.m.require_healthy()
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '0')
    with pytest.raises(s.m.MhcCompatibilityError):
        s.m.require_healthy()
    assert len(s.calls) == 2


@pytest.mark.parametrize(('mode', 'arch'), [('stock', 'gfx938'),
                                             ('torch', 'gfx938'), ('aiter', 'gfx936')])
def test_mega_rejects_unsupported_startup_before_import(seams, monkeypatch, mode, arch):
    s = seams
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL', mode)
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '1')
    monkeypatch.setattr(host, 'detect_hcu', lambda: host.HcuDetection(True, arch, 'test'))
    monkeypatch.setattr(s.m, 'import_module', lambda name: pytest.fail('imported ' + name))
    with pytest.raises(s.m.MhcCompatibilityError, match='requires aiter mode on gfx938'):
        s.m.install()
    assert not s.calls and not s.records


@pytest.mark.parametrize(('mode', 'arch', 'deepgemm', 'expected'), [
    ('aiter', 'gfx938', True, True),
    ('aiter', 'gfx936', True, False),
    ('aiter', 'gfx938', False, False),
    ('stock', 'gfx938', True, False),
    ('torch', 'gfx938', True, False),
])
def test_mega_default_is_scoped_and_can_be_disabled(seams, monkeypatch, mode, arch, deepgemm, expected):
    m = seams.m
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL', mode)
    monkeypatch.setattr(host, 'detect_hcu', lambda: host.HcuDetection(True, arch, 'test'))
    monkeypatch.setattr(m.metadata, 'version', lambda _: '2.1.0+dtk2610.torch2130.2611122142.g793351')

    def load():
        assert mode == 'aiter' and arch == 'gfx938'
        if not deepgemm:
            raise AttributeError('mega_mhc_prepare_fn unavailable')
        return object()

    seams.modules['hcu_adapter.kernels.mhc_mega'] = SimpleNamespace(load_provider=load)
    assert m.selected_mega() is expected
    assert not m._mega_requires_pcp()
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '0')
    assert not m.selected_mega()


@pytest.mark.parametrize('vllm_version', ['0.33.0+compatible', '0.33.0+dtk2610.torch2130.2612070000.gabcdef'])
@pytest.mark.parametrize('version', ['2.1.0+dtk2610.torch2130.2611252006.g5a7dc6',
                                    '2.2.0+later-build', None])
def test_compatible_deepgemm_defaults_to_global_mega(seams, monkeypatch, vllm_version, version):
    m = seams.m
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL', 'aiter')
    monkeypatch.setattr(host, '_installed_vllm_version', lambda: vllm_version)
    monkeypatch.setattr(host, 'detect_hcu', lambda: host.HcuDetection(True, 'gfx938', 'test'))
    def installed_version(name):
        if version is None:
            raise m.metadata.PackageNotFoundError(name)
        return version
    monkeypatch.setattr(m.metadata, 'version', installed_version)
    seams.modules['hcu_adapter.kernels.mhc_mega'] = SimpleNamespace(load_provider=object)
    assert m.selected_mega()
    assert not m._mega_requires_pcp()
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '1')
    assert m.selected_mega() and not m._mega_requires_pcp()
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '0')
    assert not m.selected_mega()


def test_mega_requires_binary_override_and_respects_kill_switch(seams, monkeypatch):
    s = seams
    assert not s.m.selected_mega()
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', 'true')
    with pytest.raises(ValueError, match='must be 0 or 1'):
        s.m.install()
    assert not s.calls
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '1')
    monkeypatch.setenv('HCU_DISABLE_OPS', 'vllm_mhc')
    assert not s.m.install()
    s.m.require_healthy()
    assert not s.calls


def _mega_seams(s, monkeypatch):
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL', 'aiter')
    monkeypatch.setattr(host, 'detect_hcu', lambda: host.HcuDetection(True, 'gfx938', 'test'))
    aiter = SimpleNamespace(available=True, tilelang_enabled=True, tilelang_pre=None,
                            project=object(), stage2_ready=True,
                            require_healthy=lambda: None, fingerprint=lambda: {})
    monkeypatch.setattr(s.m, '_load_aiter_provider', lambda: aiter)
    ops = SimpleNamespace(mhc_pre_mix_triton=object(), hc_collapse_triton=object())
    s.m.torch.ops = SimpleNamespace(vllm=ops)
    s.modules['torch'] = s.m.torch
    s.modules['vllm.ir'] = SimpleNamespace(ops=SimpleNamespace(rms_norm=object()))
    aiter_runtime = SimpleNamespace(pre_mix_collapse=None)
    s.modules['hcu_adapter.kernels.mhc_aiter'] = SimpleNamespace(
        MhcAiterRuntime=lambda *args: aiter_runtime)
    monkeypatch.setitem(sys.modules, 'hcu_adapter.kernels.mhc_boundary_triton',
                        SimpleNamespace(MEGA_MIN_ROWS=64, supported=lambda *args: False))
    fake = object()
    s.modules['hcu_adapter.kernels.mhc_fused_triton'] = SimpleNamespace(
        pre_mix_collapse=fake, pre_mix_collapse_meta=object())
    def register(name, function, *, mutates_args, fake_impl):
        assert not mutates_args
        assert fake_impl is not None
        s.calls.append(name)
        setattr(ops, name, function)
    s.modules['vllm.utils.torch_utils'].direct_register_custom_op = register
    return aiter_runtime, ops


@dataclass(frozen=True)
class _OfflineProvider:
    """Keep the publication fixture independent of Torch and vendor imports."""
    tilelang_enabled: bool
    tilelang_pre: object
    post: object
    project: object
    tilelang_module: object = None
    tilelang_source_digest: str = ''
    available = True

    @property
    def stage2_ready(self):
        return not self.tilelang_enabled or self.tilelang_pre is not None

    def fingerprint(self):
        return {'tilelang_pre': self.tilelang_pre is not None}

    def require_healthy(self):
        pass


@pytest.mark.parametrize('arch,enabled,ready', [
    ('gfx936', True, False), ('gfx938', True, True), ('gfx936', False, True),
])
def test_tilelang_pre_respects_device_before_publication(seams, monkeypatch, arch, enabled, ready):
    runtime, _ = _mega_seams(seams, monkeypatch)
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '0')
    monkeypatch.setattr(host, 'detect_hcu', lambda: host.HcuDetection(True, arch, 'test'))
    provider = _OfflineProvider(project=object(), post=object(), tilelang_enabled=enabled,
                                tilelang_pre=object() if enabled else None)
    monkeypatch.setattr(seams.m, '_load_aiter_provider', lambda: provider)
    assert seams.m.install()
    assert runtime.architecture == arch
    active = seams.m._publication.provider
    assert active.tilelang_enabled is enabled
    assert active.stage2_ready is ready
    assert active.post is provider.post
    assert active.fingerprint()['tilelang_pre'] is (enabled and ready)
    if not ready:
        assert active.tilelang_pre is None
        assert active.tilelang_module is None
        assert active.tilelang_source_digest == 'unsupported-gfx936'
        assert provider.tilelang_pre is not None
    else:
        assert active is provider


def _head_seams(s, monkeypatch, arch='gfx936', mode='aiter', tilelang=True):
    _, ops = _mega_seams(s, monkeypatch)
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '0')
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL', mode)
    monkeypatch.setattr(host, 'detect_hcu', lambda: host.HcuDetection(True, arch, 'test'))

    class Head(s.mhc.MHCPostOp):
        def forward_hip(self, hidden_states, hc_fn, hc_scale, hc_base, rms_norm_eps, hc_eps):
            raise AssertionError('unexpected TileLang call')

    s.mhc.HCHeadOp = Head
    s.mhc.HAS_TILELANG_MHC = tilelang
    ops.hc_head_triton = Mock()
    return Head, ops


@pytest.mark.parametrize('mode', ['torch', 'aiter'])
def test_gfx936_head_uses_core_triton_and_preserves_outer_shape(seams, monkeypatch, mode):
    s = seams
    head, ops = _head_seams(s, monkeypatch, mode=mode)
    s.m.torch.bfloat16 = object()
    x = Mock(shape=(2, 3, 4, 4096), device='hcu')
    flat = x.view.return_value
    flat.shape = (6, 4, 4096)
    assert s.m.install()
    assert s.mhc.HAS_TILELANG_MHC
    assert s.mhc.MHCPostOp in s.selection
    assert head in s.selection
    result = head().forward_hip(x, 'fn', 'scale', 'base', 1e-6, 1e-5)
    x.view.assert_called_once_with(-1, 4, 4096)
    x.new_empty.assert_called_once_with((6, 4096), dtype=s.m.torch.bfloat16)
    out = x.new_empty.return_value
    ops.hc_head_triton.assert_called_once_with(flat, 'fn', 'scale', 'base', out, 4096, 1e-6, 1e-5, 4)
    out.view.assert_called_once_with(2, 3, 4096)
    assert result is out.view.return_value
    s.m.require_healthy()
    del s.selection[head]
    with pytest.raises(s.m.MhcCompatibilityError, match='constructor selection changed'):
        s.m.require_healthy()


@pytest.mark.parametrize('arch,mode,tilelang', [
    ('gfx938', 'aiter', True), ('gfx936', 'stock', True), ('gfx936', 'torch', False),
])
def test_head_preserves_other_routes(seams, monkeypatch, arch, mode, tilelang):
    head, ops = _head_seams(seams, monkeypatch, arch, mode, tilelang)
    del ops.hc_head_triton
    assert seams.m.install() is (mode != 'stock')
    assert head not in seams.selection


@pytest.mark.parametrize('failure', ['missing', 'abi', 'owner'])
def test_head_checks_before_publication(seams, monkeypatch, failure):
    head, ops = _head_seams(seams, monkeypatch)
    if failure == 'missing':
        del ops.hc_head_triton
    elif failure == 'abi':
        head.forward_hip = lambda self: None
    else:
        seams.selection[head] = type('ExistingHead', (head,), {})
    with pytest.raises(seams.m.MhcCompatibilityError):
        seams.m.install()
    assert not seams.calls and not seams.records and not seams.envs.environment_variables


def test_mega_default_keeps_delayed_fusion_without_vendor_import(seams, monkeypatch):
    s = seams
    aiter_runtime, ops = _mega_seams(s, monkeypatch)
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '0')
    monkeypatch.setenv('HCU_VLLM_MHC_DELAYED_FUSION', '1')
    assert s.m.install()
    # An accidental Mega import would fail against the fixture's closed module map.
    assert s.m._publication.mega_provider is None
    assert not hasattr(ops, 'hcu_adapter_mhc_mega_seam')
    assert aiter_runtime.pre_mix_collapse is ops.hcu_adapter_mhc_pre_mix_collapse


@pytest.mark.parametrize('error', [ImportError('no Mega mHC'), RuntimeError('Mega mHC ABI changed')])
def test_mega_default_keeps_serving_when_deepgemm_probe_fails(seams, monkeypatch, caplog, error):
    s = seams
    _, ops = _mega_seams(s, monkeypatch)
    calls = []

    def load():
        calls.append('load')
        raise error

    s.modules['hcu_adapter.kernels.mhc_mega'] = SimpleNamespace(load_provider=load)
    with caplog.at_level('INFO', logger='hcu.adapter'):
        assert s.m.install()
        s.m.require_healthy()
    assert s.m._publication.mega_provider is None
    assert not hasattr(ops, 'hcu_adapter_mhc_mega_seam')
    assert calls == ['load']
    assert str(error) in caplog.text


def test_mega_provider_missing_refuses_before_publication(seams, monkeypatch):
    s = seams
    _mega_seams(s, monkeypatch)
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '1')
    def missing_provider():
        raise ModuleNotFoundError('deepgemm.mega_mhc')
    s.modules['hcu_adapter.kernels.mhc_mega'] = SimpleNamespace(load_provider=missing_provider)
    with pytest.raises(s.m.MhcCompatibilityError, match='deepgemm.mega_mhc'):
        s.m.install()
    monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '0')
    with pytest.raises(s.m.MhcCompatibilityError, match='activation failed'):
        s.m.install()
    assert not s.calls and not s.records


@pytest.mark.parametrize('entry', ['fallback', 'mega', 'opaque'])
@pytest.mark.parametrize('via_default', [False, True])
def test_mega_route_fallback_and_health_at_both_entries(seams, monkeypatch, entry, via_default):
    s = seams
    aiter_runtime, ops = _mega_seams(s, monkeypatch)
    if via_default:
        monkeypatch.setattr(s.m.metadata, 'version', lambda _: '2.2.0+new-build')
        active = SimpleNamespace(width=1)
        monkeypatch.setitem(sys.modules, 'vllm.config',
                            SimpleNamespace(get_current_vllm_config_or_none=lambda: active))
        monkeypatch.setattr(s.m, 'supports_native_pcp_defaults', lambda cfg: cfg.width in (4, 8))
    else:
        monkeypatch.setenv('HCU_VLLM_MHC_MEGA', '1')
    monkeypatch.setenv('HCU_VLLM_MHC_DELAYED_FUSION', '1')
    events = []
    health_checks = []
    provider = SimpleNamespace(require_healthy=lambda: health_checks.append('check'),
                               fingerprint=lambda: {'source': 'vendor'})
    mega_runtime = SimpleNamespace(supported=lambda *args: args[5] is None,
        seam=lambda *args: events.append('mega') or ('updated', 'post', 'comb', 'layer', 'next'),
        seam_meta=object())
    loads = []
    def load():
        loads.append('load')
        return provider
    s.modules['hcu_adapter.kernels.mhc_mega'] = SimpleNamespace(
        load_provider=load, MhcMegaRuntime=lambda *args: mega_runtime)
    aiter_runtime.delayed = lambda *args: events.append('delayed') or ('post', 'comb', 'layer', 'next')
    def maybe_post(*args):
        events.append('post')
        return 'updated'
    monkeypatch.setattr(s.mhc.MHCPreDelayedOp, '_maybe_post', maybe_post)
    factor_inputs = []
    def dumps(content, **kwargs):
        factor_inputs.append(content)
        return json.dumps(content, **kwargs)
    monkeypatch.setattr(s.m, 'json', SimpleNamespace(dumps=dumps))
    assert s.m.install()
    assert s.m._publication.mega_provider is provider
    assert factor_inputs[0]['mega_requested'] is True
    assert factor_inputs[0]['mega_requires_pcp'] is False
    assert factor_inputs[0]['mega'] == {'source': 'vendor'}
    assert len(factor_inputs[0]['sources']) == 7
    assert factor_inputs[0]['delayed_fusion_requested'] is True
    assert len(factor_inputs[0]['delayed_fusion_sources']) == 2
    assert aiter_runtime.pre_mix_collapse is ops.hcu_adapter_mhc_pre_mix_collapse
    factor = s.envs.environment_variables[s.m.COMPILE_FACTOR]()
    assert factor.startswith('aiter:') and s.m.install()
    assert s.envs.environment_variables[s.m.COMPILE_FACTOR]() == factor
    assert loads == ['load']
    delayed = s.mhc.MHCPreDelayedOp().forward_hip
    args = ('residual', 'fn', 'scale', 'base', 1e-6, 1e-6, 1e-6, 2.0, 20, 'pre_mix')
    kwargs = dict(sublayer_out='sublayer', post_layer_mix='p', comb_res_mix='c')
    health_checks.clear()
    assert delayed(*args, **kwargs) == ('updated', 'post', 'comb', 'layer', 'next')
    assert health_checks == ['check']
    assert delayed(*args, x='entry x', **kwargs) == ('updated', 'post', 'comb', 'layer', 'next')
    assert events == ['mega', 'post', 'delayed']
    opaque = ops.hcu_adapter_mhc_mega_seam
    direct_args = args + tuple(kwargs.values())
    health_checks.clear()
    assert opaque(*direct_args) == ('updated', 'post', 'comb', 'layer', 'next')
    assert health_checks == ['check']

    def unhealthy():
        raise RuntimeError('provider binding changed')

    provider.require_healthy = unhealthy
    with pytest.raises(s.m.MhcCompatibilityError, match='provider binding changed'):
        if entry == 'fallback':
            delayed(*args, x='entry x', **kwargs)
        elif entry == 'mega':
            delayed(*args, **kwargs)
        else:
            opaque(*direct_args)
    assert events == ['mega', 'post', 'delayed', 'mega']
    provider.require_healthy = lambda: None
    with pytest.raises(s.m.MhcCompatibilityError):
        s.m.require_healthy()


def test_invalid_policy_direct_retry_latches_before_restoring_mode(seams,monkeypatch):
    s=seams
    s.m.install()
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL','invalid')
    with pytest.raises(s.m.MhcCompatibilityError,match='policy invalid'):
        s.m.install()
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL','torch')
    for action in (s.m.require_healthy,s.m.install):
        with pytest.raises(s.m.MhcCompatibilityError):action()
    assert len(s.calls)==2


def test_invalid_policy_before_publication_does_not_poison_process(seams,monkeypatch):
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL','invalid')
    with pytest.raises(ValueError):seams.m.install()
    assert not seams.calls and not seams.records
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL','torch')
    assert seams.m.install()
    seams.m.require_healthy()


@pytest.mark.parametrize('format_error',[AssertionError,SystemExit])
def test_partial_publication_latches_before_bad_exception_format(seams,format_error):
    s=seams
    class BadError(RuntimeError):
        def __str__(self):
            assert s.m._failure is not None
            with pytest.raises(s.m.MhcCompatibilityError):s.m.require_healthy()
            raise format_error('diagnostic formatting failed')
    def broken(name,function,**kwargs):
        s.calls.append(name)
        if len(s.calls)==2:raise BadError()
    s.modules['vllm.utils.torch_utils'].direct_register_custom_op=broken
    with pytest.raises(s.m.MhcCompatibilityError,match='publication failed'):s.m.install()
    with pytest.raises(s.m.MhcCompatibilityError):s.m.require_healthy()
    with pytest.raises(s.m.MhcCompatibilityError):s.m.install()
    assert len(s.calls)==2 and not s.records


@pytest.mark.skipif(not hasattr(os,'fork'),reason='fork required')
def test_publication_failure_is_inherited_during_exception_formatting(seams):
    s=seams;children=[]
    class ForkError(RuntimeError):
        def __str__(self):
            assert s.m._failure is not None
            pid=os.fork()
            if pid==0:
                try:
                    for action in (s.m.require_healthy,s.m.install):
                        with pytest.raises(s.m.MhcCompatibilityError):action()
                except BaseException:os._exit(1)
                os._exit(0)
            _,status=os.waitpid(pid,0)
            children.append(os.waitstatus_to_exitcode(status))
            return 'fork refused after publication failure'
    def broken(name,function,**kwargs):
        s.calls.append(name)
        raise ForkError()
    s.modules['vllm.utils.torch_utils'].direct_register_custom_op=broken
    with pytest.raises(s.m.MhcCompatibilityError):s.m.install()
    assert children==[0] and len(s.calls)==1
    with pytest.raises(s.m.MhcCompatibilityError):s.m.require_healthy()


@pytest.mark.skipif(not hasattr(os,'fork'),reason='fork required')
def test_successful_fork_requires_child_activation_then_adopts_without_registering(seams):
    s=seams;s.m.install()
    pid=os.fork()
    if pid==0:
        try:
            with pytest.raises(s.m.MhcCompatibilityError,match='another PID'):s.m.require_healthy()
            s.m.install();s.m.require_healthy();assert len(s.calls)==2
        except BaseException:os._exit(1)
        os._exit(0)
    _,status=os.waitpid(pid,0);assert os.waitstatus_to_exitcode(status)==0
    s.m.require_healthy()


def _clean_mode_environment(monkeypatch):
    """Remove every knob that could outrank the registry default."""
    for name in ('HCU_VLLM_MHC_IMPL','HCU_DISABLE_OPS','HCU_CONFIG'):
        monkeypatch.delenv(name,raising=False)


def test_default_mode_is_aiter_without_any_environment(monkeypatch):
    """An unconfigured supported host keeps the AITER tier."""
    _clean_mode_environment(monkeypatch)
    monkeypatch.setattr(host,'detect_hcu',lambda:host.HcuDetection(True,'gfx938','test'))
    monkeypatch.setattr(host,'_installed_vllm_version',lambda:'0.33.0')
    value,source=module.hcu_env.resolve(module.MODE_VARIABLE)
    assert value=='aiter' and source=='default'
    assert module.selected_mode()=='aiter'
    assert module.selected_split_k('aiter')=='auto'


def test_tilelang_stage2_is_default_on_with_explicit_opt_out(monkeypatch):
    _clean_mode_environment(monkeypatch)
    monkeypatch.delenv('VLLM_HCU_USE_AITER_TILELANG_MHC',raising=False)
    value,source=module.hcu_env.resolve('VLLM_HCU_USE_AITER_TILELANG_MHC')
    assert value=='1' and source=='default'
    assert module.hcu_env.enabled('VLLM_HCU_USE_AITER_TILELANG_MHC')
    monkeypatch.setenv('VLLM_HCU_USE_AITER_TILELANG_MHC','0')
    assert not module.hcu_env.enabled('VLLM_HCU_USE_AITER_TILELANG_MHC')


def test_kill_switch_still_forces_stock_over_the_default(monkeypatch):
    """HCU_DISABLE_OPS outranks the new default, not the other way round."""
    _clean_mode_environment(monkeypatch)
    monkeypatch.setenv('HCU_DISABLE_OPS','vllm_mhc')
    assert module.selected_mode()=='stock'


def test_explicit_stock_still_opts_out(monkeypatch):
    """Explicit HCU_VLLM_MHC_IMPL=stock remains a valid opt-out."""
    _clean_mode_environment(monkeypatch)
    monkeypatch.setenv('HCU_VLLM_MHC_IMPL','stock')
    assert module.selected_mode()=='stock'


# The AR host check runs INSIDE the host runtime callback, i.e. before the
# owner install steps that same callback performs. Owner aggregation there is
# a boot-order fact, not a failure; the post-activation gate stays the real
# "requested but never activated" defense.
_OWNER_BOOT_CASES=(
    ('mhc-aiter',{'HCU_VLLM_MHC_IMPL':'aiter','HCU_VLLM_SPARSE_INDEXER_IMPL':'stock'}),
    ('indexer-native',{'HCU_VLLM_MHC_IMPL':'stock','HCU_VLLM_SPARSE_INDEXER_IMPL':'native'}),
)


def _owner_modules(monkeypatch,env):
    monkeypatch.delenv('HCU_DISABLE_OPS',raising=False)
    monkeypatch.delenv('HCU_CONFIG',raising=False)
    for name,value in env.items():
        monkeypatch.setenv(name,value)
    importlib.reload(module)
    indexer=importlib.import_module('hcu_adapter.bridges.vllm_sparse_indexer')
    importlib.reload(indexer)
    assert module._publication is None and indexer._publication is None
    return indexer


@pytest.fixture
def booting(monkeypatch):
    """A fresh host lifecycle, so boot-order cases do not share latches."""
    actions=host.ProcessLocalActions()
    monkeypatch.setattr(host,'_RUNTIME_ACTIONS',actions)
    return actions


@pytest.mark.parametrize('label,env',_OWNER_BOOT_CASES)
def test_boot_time_host_health_check_precedes_owner_install(booting,monkeypatch,label,env):
    """RED before the ordering fix: the host check refused an uninstalled owner."""
    _owner_modules(monkeypatch,env)
    checked=[]
    def during_boot():
        host.require_runtime_healthy()
        checked.append(label)
    booting.run_once('vllm-runtime',during_boot)
    assert checked==[label]


@pytest.mark.parametrize('label,env',_OWNER_BOOT_CASES)
def test_post_activation_host_health_check_still_refuses_unactivated_owner(
        booting,monkeypatch,label,env):
    """The fix must not narrow the gate that runs after activation."""
    _owner_modules(monkeypatch,env)
    booting.run_once('vllm-runtime',lambda:None)
    with pytest.raises(RuntimeError,match='before runtime activation'):
        host.require_runtime_healthy()


@pytest.mark.parametrize("packed_default", [None, "unexpected"])
def test_known_delayed_packed_cache_abi_is_strict(seams, monkeypatch, packed_default):
    s = seams

    def delayed(self, residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
                hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
                pre_mix=None, x=None, norm_weight=None, norm_eps=1e-6,
                sublayer_out=None, post_layer_mix=None, comb_res_mix=None,
                fn_packed=packed_default):
        pass

    monkeypatch.setattr(s.mhc.MHCPreDelayedOp, "forward_hip", delayed)
    if packed_default is None:
        assert s.m.install()
        s.m.require_healthy()
    else:
        with pytest.raises(s.m.MhcCompatibilityError, match="ABI"):
            s.m.install()
        assert not s.calls


def test_unknown_delayed_cache_abi_fails_before_publication(seams, monkeypatch):
    s = seams

    def delayed(self, residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
                hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
                pre_mix=None, x=None, norm_weight=None, norm_eps=1e-6,
                sublayer_out=None, post_layer_mix=None, comb_res_mix=None,
                other_cache=None):
        pass

    monkeypatch.setattr(s.mhc.MHCPreDelayedOp, "forward_hip", delayed)
    with pytest.raises(s.m.MhcCompatibilityError, match="ABI"):
        s.m.install()
    assert not s.calls


@pytest.mark.parametrize("route", ["delayed", "boundary", "mega", "mega_fallback",
                                  "mega_boundary", "mega_boundary_large"])
@pytest.mark.parametrize("latched", [False, True])
@pytest.mark.parametrize("packed", [None, object()])
def test_delayed_wrapper_uses_dense_weight_not_optional_packed_cache(packed, route, latched):
    import ast
    from pathlib import Path

    tree = ast.parse(Path(module.__file__).read_text())
    parent = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_declare_aiter")
    cls = next(n for n in parent.body if isinstance(n, ast.ClassDef)
               and n.name == "HcuMHCPreDelayedOp")
    from hcu_adapter.kernels.mhc_boundary_triton import MEGA_MIN_ROWS

    captured, predicates, health_calls, post_calls = [], [], [], []
    result = (object(), object(), object(), object())

    def op(*args):
        captured.append(args)
        return result

    def supported(*args):
        predicates.append(args)
        return route in ("mega", "mega_boundary", "mega_boundary_large")

    def boundary_supported(*args):
        predicates.append(args)
        return route in ("boundary", "mega_boundary", "mega_boundary_large")

    class Base:
        def _maybe_post(self, residual, sublayer_out, post_mix, comb_mix):
            post_calls.append(residual)
            return residual

    mega_provider = object()
    namespace = dict(
        mhc=SimpleNamespace(MHCPreDelayedOp=Base),
        torch=SimpleNamespace(ops=SimpleNamespace(vllm=SimpleNamespace(
            hcu_adapter_mhc_delayed=op, hcu_adapter_mhc_boundary=op,
            hcu_adapter_mhc_boundary_pre=op, hcu_adapter_mhc_mega_seam=op))),
        MEGA_MIN_ROWS=MEGA_MIN_ROWS,
        _failure="latched provider failure" if latched else None,
        MhcCompatibilityError=module.MhcCompatibilityError,
        mega=SimpleNamespace(supported=supported) if route.startswith("mega") else None,
        mega_provider=mega_provider, mega_requires_pcp=False,
        _check_dispatch_provider=health_calls.append,
        split_k="auto" if route in ("boundary", "mega_boundary", "mega_boundary_large") else "1",
        provider=SimpleNamespace(project=object(), tilelang_enabled=True,
                                 tilelang_pre=object()),
        boundary_supported=boundary_supported,
        runtime=SimpleNamespace(_norm=lambda layer, w, eps: layer),
        require_healthy=lambda: pytest.fail("forward must not resolve startup policy"),
    )
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "<delayed-wrapper>", "exec"),
         namespace)
    residual, dense_fn, scale, base = (object() for _ in range(4))
    if route in ("mega_boundary", "mega_boundary_large"):
        residual = SimpleNamespace(shape=(42 if route == "mega_boundary" else 129,
                                          4, 5120))

    def invoke():
        return namespace["HcuMHCPreDelayedOp"]().forward_hip(
            residual, dense_fn, scale, base, 1e-6, 1e-6, 1e-6, 2.0, 20,
            fn_packed=packed)

    if latched:
        with pytest.raises(module.MhcCompatibilityError, match="latched provider failure"):
            invoke()
        assert not captured and not predicates and not post_calls and not health_calls
        return
    output = invoke()
    mega_direct = route in ("mega", "mega_boundary_large")
    fast_path = route in ("boundary", "mega", "mega_boundary", "mega_boundary_large")
    assert output == (result if mega_direct else (residual, *result))
    assert len(captured) == 1
    assert captured[0][0] is residual
    assert captured[0][1] is dense_fn
    assert post_calls == ([] if fast_path else [residual])
    assert health_calls == ([mega_provider] if route in ("mega_fallback", "mega_boundary") else [])
    for args in captured + predicates:
        if packed is not None:
            assert all(value is not packed for value in args)


@pytest.mark.parametrize("m,sublayer_out,expected_op", [
    (63, None, "boundary_pre"),
    (64, None, "boundary_pre"),  # No preceding post, so Mega cannot run.
    (1, object(), "boundary"),
    (63, object(), "boundary"),
    (64, object(), "mega_norm"),
    (65, object(), "mega_norm"),
    (128, object(), "mega_norm"),
])
@pytest.mark.parametrize("with_norm", [False, True])
def test_delayed_wrapper_full_seam_selects_mega_starting_at_64(
        m, sublayer_out, expected_op, with_norm):
    import ast
    from pathlib import Path

    tree = ast.parse(Path(module.__file__).read_text())
    parent = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_declare_aiter")
    cls = next(n for n in parent.body if isinstance(n, ast.ClassDef)
               and n.name == "HcuMHCPreDelayedOp")
    from hcu_adapter.kernels.mhc_boundary_triton import MEGA_MIN_ROWS

    calls = []
    out_layer = object()
    normed_layer = object()

    class FakeTensor:
        def __init__(self, shape):
            self.shape = shape
            self.is_cuda = True
            self.device = "cuda:0"
            self.dtype = "bf16"
            self.ndim = len(shape)

        def is_contiguous(self):
            return True

    def make_op(tag):
        def _op(*args):
            calls.append((tag, args))
            if tag == "boundary_pre":
                return ("p", "c", out_layer, "pre")
            return ("upd", "p", "c", out_layer, "pre")
        return _op

    class Base:
        def _maybe_post(self, residual, sub_out, post_mix, comb_mix):
            return residual

    namespace = dict(
        mhc=SimpleNamespace(MHCPreDelayedOp=Base),
        torch=SimpleNamespace(
            Tensor=FakeTensor,
            ops=SimpleNamespace(vllm=SimpleNamespace(
                hcu_adapter_mhc_delayed=make_op("delayed"),
                hcu_adapter_mhc_boundary=make_op("boundary"),
                hcu_adapter_mhc_boundary_pre=make_op("boundary_pre"),
                hcu_adapter_mhc_mega_seam=make_op("mega"),
            )),
        ),
        MEGA_MIN_ROWS=MEGA_MIN_ROWS,
        _failure=None,
        MhcCompatibilityError=module.MhcCompatibilityError,
        mega=SimpleNamespace(supported=lambda *args: args[6] is None and args[7] is not None),
        mega_provider=object(),
        mega_requires_pcp=False,
        _check_dispatch_provider=lambda *_: None,
        split_k="auto",
        provider=SimpleNamespace(project=object(), tilelang_enabled=True,
                                 tilelang_pre=object()),
        boundary_supported=lambda *args: True,
        runtime=SimpleNamespace(_norm=lambda layer, w, eps: (calls.append(("norm", (layer, w, eps))) or normed_layer)),
    )
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "<delayed-norm-wrapper>", "exec"),
         namespace)
    residual = FakeTensor((m, 4, 5120))
    norm_weight = FakeTensor((5120,)) if with_norm else None
    dense_fn, scale, base, pre_mix, post_mix, comb_mix = (object() for _ in range(6))

    output = namespace["HcuMHCPreDelayedOp"]().forward_hip(
        residual, dense_fn, scale, base, 1e-20, 1e-6, 1e-6, 2.0, 20,
        pre_mix=pre_mix, norm_weight=norm_weight, norm_eps=1e-6,
        sublayer_out=sublayer_out, post_layer_mix=post_mix, comb_res_mix=comb_mix,
    )
    if expected_op == "boundary_pre":
        assert [c[0] for c in calls] == ["boundary_pre"]
        assert output == (residual, "p", "c", out_layer, "pre")
    elif expected_op == "boundary":
        assert [c[0] for c in calls] == ["boundary"]
        assert output == ("upd", "p", "c", out_layer, "pre")
    elif not with_norm:
        assert [c[0] for c in calls] == ["mega"]
        assert output == ("upd", "p", "c", out_layer, "pre")
    else:
        assert [c[0] for c in calls] == ["mega", "norm"]
        assert output == ("upd", "p", "c", normed_layer, "pre")


def test_gfx936_avoids_unsupported_tilelang_bf16_conversion():
    from hcu_adapter.kernels.mhc_aiter import MhcAiterProvider

    provider = MhcAiterProvider(tilelang_enabled=True, tilelang_pre=object(),
                                big_fuse=object(), post=object())
    selected = module._provider_for_arch(provider, "gfx936")
    assert selected.tilelang_enabled and not selected.stage2_ready
    assert selected.post is provider.post
    assert module._provider_for_arch(provider, "gfx938") is provider
    legacy = MhcAiterProvider(big_fuse=object())
    assert module._provider_for_arch(legacy, "gfx936") is legacy


@pytest.mark.parametrize("outer", [(0,), (1,), (3,), (2, 3)])
def test_triton_head_keeps_outer_shape_and_abi(monkeypatch, outer):
    import torch

    x = torch.randn(*outer, 4, 16, dtype=torch.bfloat16)
    fn = torch.randn(4, 64)
    scale, base = torch.ones(1), torch.zeros(4)

    def head(flat, weight, s, b, out, width, rms_eps, hc_eps, mult):
        assert flat.shape == (x.numel() // 64, 4, 16)
        assert weight is fn and s is scale and b is base
        assert (width, rms_eps, hc_eps, mult) == (16, 1e-6, 1e-5, 4)
        out.copy_(flat[:, 0])

    monkeypatch.setattr(torch.ops.vllm, "hc_head_triton", head, raising=False)
    op = module._triton_head(SimpleNamespace(HCHeadOp=object))()
    result = op.forward_hip(x, fn, scale, base, 1e-6, 1e-5)
    torch.testing.assert_close(result, x[..., 0, :])


def test_gfx936_torch_post_uses_native_residual():
    from types import SimpleNamespace
    from hcu_adapter.bridges import vllm_mhc

    args = tuple(object() for _ in range(4))
    op = vllm_mhc._torch_post(SimpleNamespace(MHCPostOp=object),
                              SimpleNamespace(mhc_post_torch=lambda *values: values))()
    assert op.forward_hip(*args) == args
