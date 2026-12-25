# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Exercise vLLM device discovery without a GPU or a vLLM installation."""

import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from hcu_adapter.bridges.vllm_first_device import select_first_device, worker_index


class FirstDeviceTest(unittest.TestCase):
    def test_no_launch_flags_or_fixed_world_size(self):
        for count in (1, 2, 4, 6, 8, 16, 32):
            for rank in range(count):
                with self.subTest(count=count, rank=rank):
                    worker = NS(name=f"VllmWorker-{rank}")
                    self.assertEqual(worker_index(worker, {}), rank)
                    self.assertEqual(worker_index(worker, {"WORLD_SIZE": str(count)}), rank)

    def test_unrelated_processes(self):
        for name in ("MainProcess", "EngineCore", "VllmWorker-00", "VllmWorker-1-extra",
                     "VllmWorker-1\n", "xVllmWorker-0", "VllmWorker--1"):
            self.assertIsNone(worker_index(NS(name=name), {"LOCAL_RANK": "1"}))

    def test_executor_local_mapping_wins(self):
        parallel = NS(get_local_gpu_index=Mock(return_value=5))
        worker = NS(name="worker", _kwargs={
            "vllm_config": NS(parallel_config=parallel), "local_rank": 1,
        })
        self.assertEqual(worker_index(worker, {"LOCAL_RANK": "0"}), 5)
        parallel.get_local_gpu_index.assert_called_once_with(1)
        parallel.assigned_physical_gpu_ids = [5, 2]
        self.assertIsNone(worker_index(worker, {}))

    def test_multinode_and_conflicting_ranks(self):
        worker = NS(name="VllmWorker-13")
        env = {"RANK": "13", "WORLD_SIZE": "16", "LOCAL_WORLD_SIZE": "4"}
        self.assertEqual(worker_index(worker, env), 1)
        self.assertEqual(worker_index(worker, {**env, "LOCAL_RANK": "1"}), 1)
        self.assertEqual(worker_index(worker, {"RANK": "13", "LOCAL_RANK": "1"}), 1)
        for key, value in (("RANK", "12"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "13"),
                           ("LOCAL_WORLD_SIZE", "0"), ("LOCAL_WORLD_SIZE", "bad"),
                           ("LOCAL_RANK", "-1"), ("WORLD_SIZE", "x")):
            self.assertIsNone(worker_index(worker, {**env, key: value}))
        self.assertIsNone(worker_index(worker, {"LOCAL_RANK": "0"}))

    def test_logical_ordinals_ignore_physical_order(self):
        from hcu_adapter.bridges.vllm import detect_hcu

        for count, rank, env in (
            (1, 0, {}), (2, 1, {"HIP_VISIBLE_DEVICES": "7,3"}),
            (4, 3, {"ROCR_VISIBLE_DEVICES": "6,2,4,0"}),
            (8, 6, {"HCU_HY4_FLASH_PCP_MQA_G4": "0"}),
            (16, 15, {"VLLM_WORKER_MULTIPROC_METHOD": "fork"}),
        ):
            runtime = Mock()
            runtime.device_count.return_value = count
            runtime.is_initialized.return_value = False
            runtime.get_device_properties.return_value.gcnArchName = "gfx936"
            worker = NS(name=f"VllmWorker-{rank}")
            with patch.dict(os.environ, env, clear=True), \
                    patch("multiprocessing.current_process", return_value=worker):
                detect_hcu(NS(cuda=runtime, version=NS(hip="test")))
                runtime.set_device.assert_called_once_with(rank)
                runtime.get_device_properties.assert_called_once_with(rank)
                self.assertEqual(dict(os.environ), env)

    def test_early_binding_failures_preserve_detection(self):
        from hcu_adapter.bridges.vllm import detect_hcu

        runtime = Mock()
        runtime.device_count.return_value = 4
        runtime.is_initialized.return_value = False
        runtime.get_device_properties.return_value.gcnArchName = "gfx936"
        worker = NS(name="VllmWorker-4")
        with patch.dict(os.environ, {}, clear=True), \
                patch("multiprocessing.current_process", return_value=worker):
            self.assertIsNone(select_first_device(runtime))
            worker.name = "VllmWorker-2"
            runtime.is_initialized.return_value = True
            self.assertIsNone(select_first_device(runtime))
            runtime.set_device.assert_not_called()
            runtime.is_initialized.return_value = False
            runtime.set_device.side_effect = RuntimeError("unavailable")
            detect_hcu(NS(cuda=runtime, version=NS(hip="test")))
            runtime.get_device_properties.assert_called_once_with(0)


if __name__ == "__main__":
    unittest.main()
