# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3 one-shot parsing for hosts predating sgl-project/sglang#60716."""

from sglang.srt.parser.reasoning_parser import Qwen3Detector


class Qwen3ReasoningDetector(Qwen3Detector):
    def _detect_and_parse_impl(self, text):
        result = super()._detect_and_parse_impl(text)
        if not (self._in_reasoning or text.startswith(self.think_start_token)):
            return result
        if not result.normal_text.startswith(self.tool_start_token):
            return result

        # The host returns the untouched suffix starting at its chosen marker.
        # Preserve its handling of prompt-prefilled and echoed <think> openers.
        start = len(text) - len(result.normal_text)
        end = text.find(self.think_end_token)
        if start < end:
            answer = text[end + len(self.think_end_token) :]
            # A bare </think> can also occur inside a real tool argument.
            if answer.lstrip().startswith(self.tool_start_token):
                result.reasoning_text += text[start:end]
                result.normal_text = answer
        return result
