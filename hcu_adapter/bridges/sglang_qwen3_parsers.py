# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Backport the Qwen3 non-streaming tool boundary to SGLang 1.0.0 and 1.0.1."""

from hcu_adapter.infra import post_import, registry

# Hosts predating sgl-project/sglang#60716: v1.0.1 ships the same stock
# Qwen3Detector as v1.0.0 (no _detect_and_parse_impl override).
_SUPPORTED = ("1.0.0", "1.0.1")


def _reasoning(module):
    from sglang.version import __version__

    if __version__.partition("+")[0] not in _SUPPORTED:
        return

    original = getattr(module, "Qwen3Detector", None)
    base = getattr(module, "BaseReasoningFormatDetector", None)
    detectors = getattr(getattr(module, "ReasoningParser", None), "DetectorMap", {})
    # Leave newer upstream implementations and custom registrations alone.
    if (
        original is None
        or hasattr(original, "_non_stream_tool_start")
        or not hasattr(base, "_detect_and_parse_impl")
        or getattr(original, "_detect_and_parse_impl", None)
        is not base._detect_and_parse_impl
    ):
        return
    names = [
        name for name in ("qwen3", "qwen3-thinking") if detectors.get(name) is original
    ]
    if not names:
        return

    from ._sglang.qwen3_reasoning import Qwen3ReasoningDetector

    registry.register(
        "sglang_qwen3_parsers",
        "qwen3-compat",
        "sglang.srt.parser.reasoning_parser:ReasoningParser.DetectorMap.qwen3",
        registry.MECH_SEAM,
        source=__name__,
    )
    for name in names:
        detectors[name] = Qwen3ReasoningDetector


def install(_he=None):
    post_import.on_module_loaded("sglang.srt.parser.reasoning_parser", _reasoning)
