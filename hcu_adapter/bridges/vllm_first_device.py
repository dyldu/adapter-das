# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Choose the worker's logical device before the first HIP property query."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping


def _ordinal(value: object) -> int | None:
    if type(value) is int:
        return value if value >= 0 else None
    if isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]*", value):
        return int(value)
    return None


def worker_index(process, env: Mapping[str, str]) -> int | None:
    # Once available, the executor's assignment takes precedence over inherited
    # launcher variables. In particular DP can offset the local ordinal.
    args = getattr(process, "_kwargs", None)
    if isinstance(args, dict) and "vllm_config" in args and "local_rank" in args:
        parallel = getattr(args["vllm_config"], "parallel_config", None)
        local = _ordinal(args["local_rank"])
        # A physical assignment requires the platform mapper, which isn't
        # installed during discovery. Leave this case to GPUWorker.init_device.
        if local is None or getattr(parallel, "assigned_physical_gpu_ids", None) is not None:
            return None
        return _ordinal(parallel.get_local_gpu_index(local))

    # During spawn imports Python has restored the vLLM worker name but may
    # not have unpickled the executor kwargs yet. The suffix is a global rank.
    match = re.fullmatch(r"VllmWorker-([0-9]+)", process.name)
    if match is None:
        return None
    rank = _ordinal(match[1])
    if rank is None or ("RANK" in env and _ordinal(env["RANK"]) != rank):
        return None
    world = _ordinal(env.get("WORLD_SIZE"))
    if "WORLD_SIZE" in env and (world is None or rank >= world):
        return None
    size = _ordinal(env.get("LOCAL_WORLD_SIZE"))
    if "LOCAL_WORLD_SIZE" in env and (not size or (world and size > world)):
        return None
    # vLLM's mp executor assigns consecutive ranks within each node.
    if size:
        local = rank % size
        if "LOCAL_RANK" in env and _ordinal(env["LOCAL_RANK"]) != local:
            return None
        return local
    if "LOCAL_RANK" in env:
        local = _ordinal(env["LOCAL_RANK"])
        if local is None or local > rank:
            return None
        # An inherited launcher rank must not redirect every child to one GPU.
        if local != rank and "RANK" not in env:
            return None
        return local
    return rank


def select_first_device(accelerator) -> int | None:
    """Bind a visible ordinal only. HIP already handles visibility and ordering."""
    from multiprocessing import current_process

    try:
        device = worker_index(current_process(), os.environ)
        if device is None or accelerator.is_initialized():
            return None
        if device >= accelerator.device_count():
            return None
        accelerator.set_device(device)
    except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
        # Discovery must keep working when no reliable early binding exists.
        return None
    return device
