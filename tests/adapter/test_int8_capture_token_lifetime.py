# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Graph address reuse must retain ownership for the new capture; no GPU work."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_recycled_graph_address_retains_shared_capture_handle(tmp_path):
    compiler = shutil.which('g++')
    dtk = Path('/opt/dtk')
    if compiler is None or not (dtk / 'include/hipblaslt/hipblaslt-ext.hpp').is_file():
        pytest.skip('requires DTK headers/libraries and a C++17 compiler')
    source = Path(__file__).parents[1] / 'kernels/int8_capture_token_lifetime.cpp'
    binary = tmp_path / 'capture_token_lifetime'
    subprocess.run([
        compiler, '-std=c++17', '-Wno-unused-result', '-D__HIP_PLATFORM_AMD__',
        '-I' + str(dtk / 'include'), str(source), '-L' + str(dtk / 'lib'),
        '-Wl,-rpath,' + str(dtk / 'lib'), '-lhipblaslt', '-lamdhip64',
        '-o', str(binary),
    ], check=True, capture_output=True, text=True, timeout=90)
    subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=30,
                   env=dict(os.environ, HIP_VISIBLE_DEVICES=''))
