# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU coverage for the SGLang 1.0 DSA validator bridge."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from hcu_adapter.bridges import sglang_dsa_guards
from hcu_adapter.features import hadamard
from hcu_adapter.infra import registry


@pytest.fixture
def check(monkeypatch):
    calls = []

    def upstream(kv_cache_dtype, prefill_backend, decode_backend, *, hip, dcp_size=1):
        # SGLang 1.0 checks reached by these cases, before any device query.
        calls.append((kv_cache_dtype, prefill_backend, decode_backend, hip, dcp_size))
        chosen = {prefill_backend, decode_backend}
        if "prims_ts" in chosen and (hip or kv_cache_dtype != "fp8_e4m3"):
            raise ValueError("prims_ts needs CUDA and FP8")
        if not hip and "triton" in chosen:
            raise ValueError("triton needs HIP")
        if hip and dcp_size > 1 and chosen - {"triton", None}:
            raise ValueError("no DCP path on ROCm")

    root = ModuleType("sglang")
    monkeypatch.setitem(sys.modules, "sglang", root)
    overrides = root
    for name in ("srt", "arg_groups", "overrides"):
        child = ModuleType(f"{overrides.__name__}.{name}")
        monkeypatch.setitem(sys.modules, child.__name__, child)
        setattr(overrides, name, child)
        overrides = child
    overrides._check_dsa_backend_constraints = upstream
    monkeypatch.setattr(sglang_dsa_guards, "sys", SimpleNamespace(modules={}))
    monkeypatch.setattr(hadamard, "hadamard_triton", Mock(), raising=False)
    monkeypatch.setattr(registry, "register", Mock())
    sglang_dsa_guards.install()
    return overrides._check_dsa_backend_constraints, calls


@pytest.mark.parametrize("keywords", [False, True])
@pytest.mark.parametrize(
    "backend,size,expected_hip",
    [
        ("flashmla_kv", 4, False),
        ("flashmla_kv", 1, True),
        ("triton", 1, True),
        ("triton", 4, True),
    ],
)
def test_dsa_backend_validation(check, keywords, backend, size, expected_hip):
    validate, calls = check
    options = {"hip": False, "dcp_size": size}
    if keywords:
        validate(
            kv_cache_dtype="fp8_e4m3",
            prefill_backend=backend,
            decode_backend=backend,
            **options,
        )
    else:
        validate("fp8_e4m3", backend, backend, **options)
    assert calls == [("fp8_e4m3", backend, backend, expected_hip, size)]


@pytest.mark.parametrize(
    "prefill,decode",
    [
        ("flashmla_sparse", "flashmla_sparse"),
        ("tilelang", "tilelang"),
        ("trtllm", "trtllm"),
        ("flashmla_kv", "triton"),
        ("triton", "flashmla_kv"),
        ("flashmla_kv", None),
        (None, "flashmla_kv"),
    ],
)
def test_other_dcp_backends_remain_blocked(check, prefill, decode):
    validate, _ = check
    with pytest.raises(ValueError, match="no DCP path"):
        validate("fp8_e4m3", prefill, decode, hip=False, dcp_size=4)


def test_prims_ts_blocked_even_with_fp8_and_default_dcp(check):
    validate, _ = check
    with pytest.raises(ValueError, match="prims_ts"):
        validate("fp8_e4m3", "prims_ts", "prims_ts", hip=False)
