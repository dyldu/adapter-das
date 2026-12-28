# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from hcu_adapter.bridges import sglang_qwen3_parsers as bridge


def _call(city):
    return (
        "<tool_call>\n<function=get_weather>\n"
        f"<parameter=city>\n{city}\n</parameter>\n"
        "</function>\n</tool_call>"
    )


def test_only_replace_stock_qwen3_entries(monkeypatch):
    class Base:
        def _detect_and_parse_impl(self, text):
            return self.result

    class Stock(Base):
        pass

    custom = object()
    table = {"qwen3": Stock, "qwen3-thinking": custom, "dots": Stock}
    host = NS(
        BaseReasoningFormatDetector=Base,
        Qwen3Detector=Stock,
        ReasoningParser=NS(DetectorMap=table),
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.parser.reasoning_parser", host)
    version = NS(__version__="1.0.0+local")
    monkeypatch.setitem(sys.modules, "sglang.version", version)
    path = Path(bridge.__file__).parent / "_sglang" / "qwen3_reasoning.py"
    detector = runpy.run_path(str(path))["Qwen3ReasoningDetector"]
    monkeypatch.setitem(
        sys.modules,
        "hcu_adapter.bridges._sglang.qwen3_reasoning",
        NS(Qwen3ReasoningDetector=detector),
    )
    registered = []
    monkeypatch.setattr(
        bridge.registry, "register", lambda *args, **kw: registered.append(args)
    )

    for other_version in ("0.5.22", "1.0.0rc1", "1.0.2"):
        version.__version__ = other_version
        bridge._reasoning(host)
        assert table["qwen3"] is Stock
    version.__version__ = "1.0.0+local"
    Stock._non_stream_tool_start = object()
    bridge._reasoning(host)
    assert table["qwen3"] is Stock
    del Stock._non_stream_tool_start

    bridge._reasoning(host)
    bridge._reasoning(host)
    assert table == {"qwen3": detector, "qwen3-thinking": custom, "dots": Stock}
    assert len(registered) == 1

    # 1.0.1 ships the same stock detector and takes the backport too.
    table = {"qwen3": Stock, "qwen3-thinking": Stock, "dots": Stock}
    host.ReasoningParser.DetectorMap = table
    version.__version__ = "1.0.1"
    bridge._reasoning(host)
    assert table == {"qwen3": detector, "qwen3-thinking": detector, "dots": Stock}
    assert len(registered) == 2

    # Exercise the boundary even on CPU runners without SGLang installed.
    parser = detector()
    parser._in_reasoning = True
    parser.think_end_token = "</think>"
    parser.tool_start_token = "<tool_call>"
    example, answer = _call("Lima"), "\n\n" + _call("Paris")
    suffix = example + "</think>" + answer
    parser.result = NS(reasoning_text="Plan", normal_text=suffix)
    result = parser._detect_and_parse_impl("<think>Plan" + suffix)
    assert result.reasoning_text == "Plan" + example
    assert result.normal_text == answer


def _exercise_host(import_first):
    if not import_first:
        bridge.install()
    from sglang.srt.parser.reasoning_parser import Qwen3Detector, ReasoningParser
    from sglang.version import __version__

    table = ReasoningParser.DetectorMap
    before = table.copy()
    bridge.install()
    bridge.install()
    if __version__.partition("+")[0] not in ("1.0.0", "1.0.1") or hasattr(
        Qwen3Detector, "_non_stream_tool_start"
    ):
        assert table == before
        return

    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
    from sglang.srt.function_call.function_call_parser import FunctionCallParser

    assert table["qwen3"] is table["qwen3-thinking"]
    assert table["qwen3"] is not Qwen3Detector
    assert (
        table["qwen3"].parse_streaming_increment
        is Qwen3Detector.parse_streaming_increment
    )
    assert all(
        table[k] is v for k, v in before.items() if k not in ("qwen3", "qwen3-thinking")
    )
    assert "sglang_qwen3_parsers" in bridge.registry.records()

    req = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "Weather?"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ],
    )
    plan = f"Examples:\n{_call('Rome')}\n{_call('Lima')}\n{_call('Rome')}"
    for name in ("qwen3", "qwen3-thinking"):
        parser = ReasoningParser(name, stream_reasoning=False, force_reasoning=True)
        for text, reasoning, cities in (
            (f"{plan}</think>\n\n{_call('Paris')}", plan, ["Paris"]),
            (
                f"<think>{plan}</think>{_call('Paris')}\n{_call('Oslo')}",
                plan,
                ["Paris", "Oslo"],
            ),
            ("Plan" + _call("Paris"), "Plan", ["Paris"]),
            ("Plan" + _call("literal </think>"), "Plan", ["literal </think>"]),
        ):
            reason, normal = parser.parse_non_stream(text)
            assert reason == reasoning
            _, calls = FunctionCallParser(req.tools, "qwen3_coder").parse_non_stream(
                normal
            )
            assert [(c.name, json.loads(c.parameters)) for c in calls] == [
                ("get_weather", {"city": city}) for city in cities
            ]
    plain = ReasoningParser("qwen3", force_reasoning=False)
    raw = _call("literal </think>") + _call("Paris")
    assert plain.parse_non_stream(raw) == ("", raw)


@pytest.mark.skipif(importlib.util.find_spec("sglang") is None, reason="needs SGLang")
@pytest.mark.parametrize("import_first", [False, True])
def test_process_registration(import_first):
    subprocess.run(
        [sys.executable, __file__, str(int(import_first))],
        env={**os.environ, "HCU_ADAPTER_HOST": "none"},
        check=True,
        timeout=120,
    )


if __name__ == "__main__":
    _exercise_host(bool(int(sys.argv[1])))
