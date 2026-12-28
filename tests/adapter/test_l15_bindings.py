# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Upstream binding manifests pin the release bytes, never a local checkout.

Every L1.5/L1.6 gate refuses a tree whose python/pyproject.toml or
python/sglang/version.py differs from the binding manifest, so a binding must
be the sha256 of the release's git blobs. #152 re-hashed the v0.5.22
manifests from a Windows checkout with core.autocrlf=true and thereby bound
them to CRLF bytes that no Linux tree carries (a0edfad9... / 65e0e4a3...);
every v0.5.22 gate failed with "upstream binding mismatch" from then on.
These pins are the offline reproduction of that regression.

Verify a pin against upstream history with:
    git cat-file blob <tag>:python/pyproject.toml | sha256sum
"""

import json
import os
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "tests" / "manifests"
BINDING_FILES = ("python/pyproject.toml", "python/sglang/version.py")
# sha256 of the tag's blobs: v0.5.22 = baa9befa, v0.5.23 = 297e54fd,
# v1.0.0 = 168f85b3, v1.0.1 = 48602b70.
RELEASES = {
    "l15_v0522.json": (
        "6bf7a1f03c235ed0404d91067987995e6f1e06ea8182c206853a7f4cdb830f3c",
        "b10f7d9ea276972352b1e9de0eb0bbb47d8ebe64c29469e15ea016a12019bb22",
    ),
    "l15_v0523.json": (
        "c87afe1f55e4072c044e051dc8deb072b5c89cc5c2ffffca0e97e4cc0494ef73",
        "b10f7d9ea276972352b1e9de0eb0bbb47d8ebe64c29469e15ea016a12019bb22",
    ),
    "l15_v100.json": (
        "ac359f25ee40fa2548e2937c32b7029197fbc7abf25e631bc0a36a11bc94becb",
        "b10f7d9ea276972352b1e9de0eb0bbb47d8ebe64c29469e15ea016a12019bb22",
    ),
    "l15_v101.json": (
        "a0593b5a91751736886ee6b7e7f2aa75203789bb67442af17270bfe2cb5bdb94",
        "b10f7d9ea276972352b1e9de0eb0bbb47d8ebe64c29469e15ea016a12019bb22",
    ),
}
# The exact-nodeid snapshots carry the same binding as the release manifest.
V0522_SNAPSHOTS = (
    "l15_v0522_classified.json",
    "l15_v0522_candidate_baseline.json",
    "l15_v0522_classification_report.json",
)


def _load(name):
    return json.loads((MANIFESTS / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(RELEASES))
def test_release_binding_pins_the_tag_blobs(name):
    upstream = _load(name)["upstream"]
    assert upstream["project"] == "sglang"
    assert tuple(upstream["binding_files"]) == BINDING_FILES
    assert tuple(upstream["binding_files"].values()) == RELEASES[name]
    assert set(upstream["tree_markers"]) >= {"python/sglang", "test/registered"}


@pytest.mark.parametrize("name", V0522_SNAPSHOTS)
def test_v0522_snapshots_share_the_release_binding(name):
    assert _load(name)["upstream"]["binding_files"] == _load("l15_v0522.json")["upstream"]["binding_files"]


def test_family_matrix_default_binding_is_a_registered_release():
    matrix = _load("l15_family_matrix_v1.json")
    binding = json.loads((ROOT / matrix["upstream_manifest"]).read_text(encoding="utf-8"))
    assert tuple(binding["upstream"]["binding_files"].values()) == RELEASES["l15_v0522.json"]


@pytest.mark.skipif(os.name != "posix", reason="Linux Bash gate")
@pytest.mark.parametrize("binding", [None, "tests/manifests/l15_v100.json"])
def test_readiness_gates_forward_an_explicit_binding(tmp_path, binding):
    """Both one-entry gates stay on the default binding unless a release is named."""
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "python3").write_bytes(b'#!/bin/bash\nprintf "PY3"; printf " <%s>" "$@"; echo\n')
    (shim / "python3").chmod(0o755)
    env = dict(os.environ, PATH=f"{shim}{os.pathsep}{os.environ['PATH']}")
    env.pop("L15_UPSTREAM_MANIFEST", None)
    if binding:
        env["L15_UPSTREAM_MANIFEST"] = binding

    def capture(script, *arguments):
        result = subprocess.run(["bash", str(ROOT / "ci" / script), *(str(a) for a in arguments)],
                                env=env, cwd=tmp_path, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        # The shim frames every argument: PY3 <arg> <arg> ...
        return [word[1:-1] for word in result.stdout.removeprefix("PY3").split()]

    out15, out16 = str(tmp_path / "l15.json"), str(tmp_path / "l16.json")
    release = ["--upstream-manifest", "tests/manifests/l15_v100.json"] if binding else []
    assert capture("l15_readiness_gate.sh", "/up", out15) == [
        "tools/l15_family_matrix.py", "run", "--adapter-root", str(ROOT),
        "--up-tree", "/up", "--out", out15, *release]
    assert capture("l16_model_readiness_gate.sh", "/up", "/ckpt", out16) == [
        "-m", "tools.l16_model_readiness", "run", "--up-tree", "/up", "--out", out16,
        "--checkpoint", "/ckpt",
        *(["--binding-manifest", "tests/manifests/l15_v100.json"] if binding else [])]
