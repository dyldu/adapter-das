# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""First property query for single-node PCP8 producers with rank == local_rank.

On HIP the first torch device property query may allocate queues. vLLM
0.33 names spawned workers during multiprocessing preparation, before
platform detection. Select the assigned logical device at this point.
Never change visibility, process names, vLLM or multiprocessing functions.
"""
from __future__ import annotations

import os
import re
from collections.abc import Mapping


def worker_index(name: str, env: Mapping[str, str]) -> int | None:
    # The existing HY4 EP-HT deployment uses one local 8-rank producer.
    # The child may not yet have a vLLM config during platform detection.
    if (env.get("_HCU_ADAPTER_ACTIVE_HOST") != "vllm"
            or env.get("VLLM_WORKER_MULTIPROC_METHOD") != "spawn"
            or env.get("HCU_HY4_FLASH_EXPERIMENTAL_PCP") != "1"
            or env.get("HCU_HY4_FLASH_EXPERIMENTAL_PCP_EP_HT") != "1"
            or env.get("HCU_HY4_FLASH_EXPERIMENTAL_PD") != "1"
            or env.get("HCU_HY4_FLASH_PCP_MQA_G4", "1") != "1"
            or env.get("HIP_VISIBLE_DEVICES") != "0,1,2,3,4,5,6,7"
            or env.get("ROCR_VISIBLE_DEVICES")
            or env.get("CUDA_VISIBLE_DEVICES") not in (None, "", env["HIP_VISIBLE_DEVICES"])):
        return None
    match = re.fullmatch(r"VllmWorker-([0-7])", name)
    if not match:
        return None
    rank = match[1]
    if (env.get("LOCAL_RANK", rank) != rank or env.get("RANK", rank) != rank
            or env.get("WORLD_SIZE", "8") != "8"
            or env.get("LOCAL_WORLD_SIZE", "8") != "8"):
        return None
    return int(rank)


def select_first_device(accelerator) -> int | None:
    """Bind once, before lazy init. Respect already-initialized runtimes."""
    from multiprocessing import current_process

    if os.environ.get("HCU_HY4_FLASH_EXPERIMENTAL_PCP_EP_HT") != "1":
        return None
    device = worker_index(current_process().name, os.environ)
    if device is None:
        return None
    try:
        if accelerator.is_initialized() or accelerator.device_count() != 8:
            return None
        accelerator.set_device(device)
    except (AttributeError, RuntimeError, ValueError):
        # Device selection is an optimization. Keep existing detection
        # behavior when the runtime cannot bind during early startup.
        return None
    return device
