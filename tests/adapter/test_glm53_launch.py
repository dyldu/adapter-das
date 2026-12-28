# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the pre-torch bootstrap and plugin ownership."""

import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from hcu_adapter.bridges import sglang_slimquant_guard
from hcu_adapter.infra import bootstrap, hcu_config, model_env
from hcu_adapter.infra import glm53_launch as launch

MAIN = {"model_type": "glm_moe_dsa", "hidden_size": 6144, "num_hidden_layers": 78, "n_routed_experts": 256}
FLASH = {"model_type": "glm5_next_text", "hidden_size": 4096, "n_routed_experts": 288}


def compressed(kind, *bits):
    return {
        "quant_method": "compressed-tensors",
        "config_groups": {
            str(n): {
                "weights": {"type": kind, "num_bits": n, "strategy": "channel"},
                "input_activations": {"type": kind, "num_bits": 8, "strategy": "token", "dynamic": True},
            }
            for n in bits
        },
    }


@pytest.fixture
def process(tmp_path, monkeypatch):
    # Never let the test interpreter replace itself, even on the HIP worker.
    monkeypatch.setattr(os, "execve", Mock())
    monkeypatch.setattr(hcu_config, "_STATE", {"loaded": False})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(launch.Path, "exists", lambda p: p.as_posix() == "/dev/kfd")
    monkeypatch.setattr(launch, "importlib", SimpleNamespace(util=Mock()))
    monkeypatch.setattr(launch, "_hcu_entry_point", Mock(return_value=True))
    with patch.dict(os.environ, {}, clear=True):
        yield tmp_path


def run(path, config, *flags, module="sglang.launch_server"):
    (path / "config.json").write_text(json.dumps(config))
    if module == "hcu-sglang-serve":
        argv = ["/bin/hcu-sglang-serve", "--model-path", str(path), *flags]
        original = ["python", *argv]
    elif module:
        argv = ["-m", "--model-path=" + str(path), *flags]
        original = ["python", "-X", "utf8", "-m", module, *argv[1:]]
    else:
        argv = ["sglang", "serve", str(path), *flags]
        original = ["python", *argv]
    launch.apply_launch_defaults(argv, original)
    os.execve.assert_called_once()
    binary, command, env = os.execve.call_args.args
    assert binary == sys.executable and command == [binary, *original[1:]]
    assert env["_HCU_GLM53_REEXEC_PID"] == str(os.getpid())
    return env


@pytest.mark.parametrize("mode", [None, "prefill", "decode"])
@pytest.mark.parametrize(("model", "quant", "family"), [
    (MAIN, compressed("int", 8, 4), "glm53-w4a8"),
    (MAIN, {"quant_method": "slimquant_w4a8_v2"}, "glm53-w4a8"),
    (MAIN, compressed("float", 8), "glm53-fp8"),
    (MAIN, {"quant_method": "fp8"}, "glm53-fp8"),
    (FLASH, compressed("float", 8), "glm53-flash-fp8"),
    (FLASH, {"quant_method": "fp8"}, "glm53-flash-fp8"),
    (FLASH, {"quant_method": "w8a8_int8"}, "glm53-flash-int8"),
    (FLASH, compressed("int", 8), "glm53-flash-int8"),
    (FLASH, {"quant_method": "slimquant_w4a8_v2"}, "glm53-flash-w4a8"),
])
def test_family_and_defaults(process, model, quant, family, mode):
    text = {**model, "quantization_config": quant}
    cfg = {"model_type": "glm5v_next", "text_config": text} if model is FLASH else text
    assert launch.checkpoint_family(cfg) == family
    flags = ["--encoder-only" if family.endswith("int8") else "--trust-remote-code"]
    if mode:
        flags.append(f"--disaggregation-mode={mode}")
    env = run(process, cfg, *flags)
    assert "SGLANG_PLUGINS" not in env
    assert env["HIP_GRAPH_ACCUMULATE_DISPATCH"] == "0"
    if family == "glm53-w4a8" and mode == "prefill":
        assert "HIP_GRAPH_USE_CMD_CACHE" not in env
        assert "HIP_KERNEL_EVENT_SYSTENFENCE" not in env
    else:
        assert env["HIP_GRAPH_USE_CMD_CACHE"] == ("1" if family == "glm53-w4a8" else "0")
        assert env["HIP_KERNEL_EVENT_SYSTENFENCE"] == "1"
    assert env.get("HCU_SLIMQUANT") == ("0" if family.endswith("w4a8") else None)
    assert env["GLIBC_TUNABLES"] == "glibc.rtld.optional_static_tls=0x40000"
    assert env["TOKENIZERS_PARALLELISM"] == "false"
    assert not any(k.startswith(("SGLANG_DSA", "ROCSHMEM", "DEEP_EP")) for k in env)


@pytest.mark.parametrize("quant", ["w8a8_int8", "slimquant_w4a8"])
def test_cli_overrides(process, quant):
    env = run(process, FLASH, "--quantization", quant, module="hcu_sglang.launch_server")
    assert env["HIP_GRAPH_ACCUMULATE_DISPATCH"] == "0"
    assert ("HCU_SLIMQUANT" in env) == quant.startswith("slimquant")


@pytest.mark.parametrize(("model", "role", "heap", "queues"), [
    (FLASH, "decode", "4737418240", "4"),
    (FLASH, "prefill", "3173741824", "4"),
    (MAIN, "prefill", "3173741824", "5"),
    (MAIN, "decode", "1073741824", "3"),
    (MAIN, "null", "3173741824", "3"),
])
def test_deepep_mooncake(process, model, role, heap, queues):
    os.environ.update(IB_DEVICES="ib0", NCCL_SOCKET_IFNAME="eth0")
    env = run(process, {"text_config": model, "quantization_config": {"quant_method": "fp8"}},
              "--moe-a2a-backend=deepep", "--ep", "8", "--nnodes=2",
              "--disaggregation-mode", role, "--disaggregation-ib-device=ib1", module=None)
    assert env["GPU_MAX_HW_QUEUES"] == queues
    assert env["ROCSHMEM_HEAP_SIZE"] == heap
    assert env["ROCSHMEM_IPC_MNVL"] == "0" and "DEEP_EP_NORMAL_MNVL" not in env
    assert env["ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX"] == "288"
    assert env["ROCSHMEM_MAX_NUM_CONTEXTS"] == "96"
    assert env["ROCSHMEM_ALLOWED_IBV_DEVICES"] == "ib0"
    assert env["MC_TE_FILTERS"] == env["MC_ALLOWED_IBV_DEVICES"] == "ib1"
    assert env["GLOO_SOCKET_IFNAME"] == "eth0"
    assert env["AITER_AR_TRANSPORT"] == "fabric" and env["AITER_AR_MAX_SIZE_MB"] == "128"


def test_config_precedence_and_reexec(process):
    file = process / "runtime.json"
    settings = {"OMP_NUM_THREADS": 4, "NCCL_IB_HCA": "ib2", "HCU_SLIMQUANT": 1, "MKL_NUM_THREADS": 2}
    file.write_text(json.dumps({"version": 1, "hosts": {"sglang": {"env": settings}}}))
    os.environ.update(HIP_GRAPH_ACCUMULATE_DISPATCH="1",
                      HCU_CONFIG=str(file), OMP_NUM_THREADS="8", SGLANG_PLUGINS="other, hcu",
                      GLIBC_TUNABLES="custom", SGLANG_USE_AITER_AR="0", IB_DEVICES="ib0")
    env = run(process, {**MAIN, "quantization_config": compressed("int", 4)},
              "--disaggregation-mode=prefill", "--moe-a2a-backend", "deepep", "--ep-size=8",
              "--nnodes=2", "--disaggregation-transfer-backend=fake", "--disaggregation-ib-device=ib0")
    assert env["HIP_GRAPH_ACCUMULATE_DISPATCH"] == "1"
    assert env["OMP_NUM_THREADS"] == "8" and env["MKL_NUM_THREADS"] == "2"
    assert env["SGLANG_PLUGINS"] == "other, hcu" and env["HCU_SLIMQUANT"] == "1"
    assert env["GLIBC_TUNABLES"] == "custom" and env["ROCSHMEM_ALLOWED_IBV_DEVICES"] == "ib2"
    assert env["HSA_FORCE_FINE_GRAIN_PCIE"] == "1" and env["GPU_MAX_HW_QUEUES"] == "5"
    assert env["HIP_D2H_DIRECT_COPY_THRESHOLD"] == "512" and env["HIP_H2D_HSAAPI_COPY_THRESHOLD"] == "32768"
    assert "AITER_AR_TRANSPORT" not in env and "MC_TE_FILTERS" not in env
    os.environ.update(env)
    del os.environ["MKL_NUM_THREADS"]
    argv = ["sglang", "serve", "--model-path", str(process)]
    launch.apply_launch_defaults(argv, ["python", *argv])
    os.execve.assert_called_once()


def test_skips(process, monkeypatch):
    argv = ["sglang", "serve", "--model-path", str(process)]
    for config in [MAIN, {**FLASH, "hidden_size": 6144}, {**MAIN, "num_hidden_layers": 79},
                   {**FLASH, "model_type": "unknown"}]:
        assert launch.checkpoint_family(config) is None
    quant = compressed("float", 8)
    quant["config_groups"]["8"]["input_activations"]["dynamic"] = False
    dynamic = compressed("float", 8)
    dynamic["config_groups"]["8"]["weights"]["dynamic"] = True
    for bad in [quant, dynamic, compressed("float"), compressed("int", 4), {}]:
        assert launch.checkpoint_family({**FLASH, "quantization_config": bad}) is None
    launch.apply_launch_defaults(argv, ["python", *argv])
    (process / "config.json").write_text(json.dumps({**FLASH, "quantization_config": {"quant_method": "fp8"}}))
    for cmd in [argv + ["-h"], argv + ["--help"], ["sglang", "bench", *argv[2:]], ["vllm", *argv[1:]]]:
        launch.apply_launch_defaults(cmd, ["python", *cmd])
    for plugins in ["none", "  ", "other,hcu_alt"]:
        os.environ["SGLANG_PLUGINS"] = plugins
        launch.apply_launch_defaults(argv, ["python", *argv])
    del os.environ["SGLANG_PLUGINS"]
    monkeypatch.setattr(launch.Path, "exists", lambda p: False)
    launch.apply_launch_defaults(argv, ["python", *argv])
    os.execve.assert_not_called()


def test_bootstrap_order_and_child(process, monkeypatch):
    (process / "config.json").write_text(json.dumps({**FLASH, "quantization_config": {"quant_method": "fp8"}}))
    argv = ["-m", "--model-path", str(process), "--moe-a2a-backend=deepep", "--ep-size=1"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "sglang.launch_server", *argv[1:]])
    monkeypatch.setattr(bootstrap, "_installed_pid", None)
    monkeypatch.setattr(bootstrap, "_is_hip", Mock(return_value=False))
    launch.importlib.util.find_spec.return_value = None
    os.environ[bootstrap.ACTIVE_HOST_ENV] = "sglang"
    bootstrap.install()
    os.execve.assert_not_called()
    del os.environ[bootstrap.ACTIVE_HOST_ENV]
    bootstrap._installed_pid = None
    bootstrap._is_hip.reset_mock()
    os.execve.side_effect = SystemExit
    with pytest.raises(SystemExit):
        bootstrap.install()
    bootstrap._is_hip.assert_not_called()
    env = os.execve.call_args.args[2]
    assert "SGLANG_PLUGINS" not in env and "ROCSHMEM_HEAP_SIZE" not in env


@pytest.mark.parametrize(("plugins", "installed", "enabled", "owns"), [
    ("", True, "1", True), ("   ", True, "1", False), ("none", True, "1", False),
    ("other, hcu", True, "1", True), ("hcu", False, "1", False),
    ("other", True, "1", False), ("", False, "1", False), ("other", True, "0", False),
])
def test_plugin_ownership(process, plugins, installed, enabled, owns):
    from hcu_adapter.features.slimquant import slimquant

    launch.importlib.util.find_spec.return_value = object() if installed else None
    os.environ.update(SGLANG_PLUGINS=plugins, HCU_SLIMQUANT=enabled)
    with patch.object(slimquant, "activate") as activate:
        sglang_slimquant_guard.install()
        assert activate.called == (enabled == "1" and not owns)
    cfg = {**FLASH, "index_kpool": 4}
    (process / "config.json").write_text(json.dumps({"text_config": cfg}))
    assert bool(model_env.apply_from_argv(["sglang", "serve", str(process)])) != owns
    for key in ("SGLANG_DSA_FUSE_TOPK", "SGLANG_DISABLE_DSA_INDEXER_FUSION"):
        os.environ.pop(key, None)
    assert bool(model_env.apply_model_env(SimpleNamespace(**MAIN, index_kpool=4))) != owns
    if owns:
        assert len(model_env.apply_model_env(SimpleNamespace(index_kpool=4))) == 2


def test_unchanged_environment_needs_no_exec(process):
    cfg = {**MAIN, "quantization_config": {"quant_method": "fp8"}}
    env = run(process, cfg, module=None)
    env.pop("_HCU_GLM53_REEXEC_PID")
    os.environ.update(env)
    os.execve.reset_mock()
    argv = ["sglang", "serve", "--model-type", "llm", str(process)]
    launch.apply_launch_defaults(argv, ["python", *argv])
    os.execve.assert_not_called()


def test_config_limits_launch_keys():
    with pytest.raises(hcu_config.HcuConfigError):
        hcu_config._validate({"version": 1, "hosts": {"sglang": {"env": {"PYTHONPATH": "x"}}}}, "test")


@pytest.mark.parametrize("launcher", ["hcu_sglang", "hcu-sglang-serve"])
def test_hcu_launchers(process, launcher):
    os.environ["SGLANG_PLUGINS"] = ""
    env = run(process, {**MAIN, "compression_config": compressed("int", 4)}, module=launcher)
    assert env["SGLANG_PLUGINS"] == "" and env["HCU_SLIMQUANT"] == "0"


@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("key", ["compression_config", "quantization_config"])
@pytest.mark.parametrize(("quant", "suffix"), [
    (dict(compressed("float", 8), quant_method="compressed_tensors"), "fp8"),
    (compressed("int", 8), "int8"),
    ({"quant_method": "slimquant_w4a8_v2"}, "w4a8"),
])
def test_flash_config_aliases(nested, key, quant, suffix):
    text = dict(FLASH, model_type="glm5next_text")
    config = {"text_config": text}
    (text if nested else config)[key] = quant
    assert launch.checkpoint_family(config) == "glm53-flash-" + suffix


@pytest.mark.parametrize(("plugins", "package", "entry"), [
    (None, False, False), ("hcu", False, True), ("hcu", True, False),
])
def test_adapter_keeps_slimquant_after_launch(process, plugins, package, entry):
    from hcu_adapter.features.slimquant import slimquant

    if plugins is not None:
        os.environ["SGLANG_PLUGINS"] = plugins
    launch.importlib.util.find_spec.return_value = object() if package else None
    launch._hcu_entry_point.return_value = entry
    env = run(process, {**FLASH, "compression_config": {"quant_method": "slimquant_w4a8"}})
    assert "HCU_SLIMQUANT" not in env
    os.environ.update(env)
    with patch.object(slimquant, "activate") as activate:
        sglang_slimquant_guard.install()
        activate.assert_called_once()
