# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Per-call token-FP8 handoff for one qualified attention projection.

The ordinary BF16 normalization result stays public. Quantized data belongs
only to the exact consumer and tensor identities in this decoder call.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch


@dataclass
class _Call:
    value: object = None
    consumer: object = None
    codes: object = None
    scales: object = None


_CURRENT = ContextVar('hcu_v41_rms_token_fp8_call', default=None)


@contextmanager
def attention_norm_scope():
    token = _CURRENT.set(_Call())
    try:
        yield
    finally:
        _CURRENT.reset(token)


def active():
    return _CURRENT.get() is not None


def publish(value, consumer, codes, scales):
    call = _CURRENT.get()
    if call is None:
        raise RuntimeError('RMS/token-FP8 handoff requires an owned decoder call')
    if (value.ndim != 2 or value.dtype != torch.bfloat16
            or codes.shape != value.shape or codes.dtype != torch.float8_e4m3fn
            or scales.shape != (value.shape[0], 1) or scales.dtype != torch.float32
            or codes.device != value.device or scales.device != value.device
            or not codes.is_contiguous() or not scales.is_contiguous()):
        raise ValueError('RMS/token-FP8 handoff metadata mismatch')
    call.value, call.consumer, call.codes, call.scales = value, consumer, codes, scales


def lookup(value, consumer):
    call = _CURRENT.get()
    if call is not None and call.value is value and call.consumer is consumer:
        return call.codes, call.scales
    return None
