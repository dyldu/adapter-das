# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""No accelerator or vLLM required."""
import os
import unittest
from unittest.mock import Mock, patch

from hcu_adapter.bridges.vllm_first_device import select_first_device, worker_index


ENV = {
    "HCU_HY4_FLASH_EXPERIMENTAL_PCP": "1",
    "HCU_HY4_FLASH_EXPERIMENTAL_PCP_EP_HT": "1",
    "HCU_HY4_FLASH_EXPERIMENTAL_PD": "1",
    "_HCU_ADAPTER_ACTIVE_HOST": "vllm",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "HIP_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
}


class FirstDeviceTest(unittest.TestCase):
    def test_exact_worker_only(self):
        for i in range(8):
            self.assertEqual(worker_index(f"VllmWorker-{i}", ENV), i)
        for name in ("MainProcess", "EngineCore", "VllmWorker-8", "VllmWorker-00",
                     "VllmWorker-1-extra", "VllmWorker-1\n", "xVllmWorker-0"):
            self.assertIsNone(worker_index(name, ENV))

    def test_guards(self):
        for key in ENV:
            env = ENV.copy()
            del env[key]
            self.assertIsNone(worker_index("VllmWorker-3", env))
        for k in (*ENV, "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
            self.assertIsNone(worker_index("VllmWorker-7", {**ENV, k: "0"}))

    def test_topology_conflicts_and_existing_g4_setting(self):
        for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
                    "HCU_HY4_FLASH_PCP_MQA_G4"):
            self.assertIsNone(worker_index("VllmWorker-3", {**ENV, key: "0"}))
        env = {**ENV, "LOCAL_RANK": "3", "RANK": "3", "WORLD_SIZE": "8",
               "LOCAL_WORLD_SIZE": "8", "HCU_HY4_FLASH_PCP_MQA_G4": "1"}
        self.assertEqual(worker_index("VllmWorker-3", env), 3)

    def test_detect_queries_bound_device_or_falls_back(self):
        from hcu_adapter.bridges.vllm import detect_hcu

        torch = Mock()
        runtime = torch.cuda
        runtime.is_available.return_value = True
        runtime.device_count.return_value = 8
        runtime.is_initialized.return_value = False
        runtime.get_device_properties.return_value.gcnArchName = "gfx936"
        with patch.dict(os.environ, ENV, clear=True), patch("multiprocessing.current_process") as proc:
            proc.return_value.name = "VllmWorker-6"
            detect_hcu(torch)
            runtime.set_device.assert_called_once_with(6)
            runtime.get_device_properties.assert_called_once_with(6)
            runtime.set_device.side_effect = RuntimeError("unavailable")
            detect_hcu(torch)
            runtime.get_device_properties.assert_called_with(0)
            runtime.set_device.reset_mock()
            proc.return_value.name = "MainProcess"
            detect_hcu(torch)
            runtime.set_device.assert_not_called()
            runtime.get_device_properties.assert_called_with(0)

    def test_first_query(self):
        runtime = Mock()
        runtime.device_count.return_value = 8
        runtime.is_initialized.return_value = False
        with patch.dict(os.environ, ENV, clear=True), patch("multiprocessing.current_process") as proc:
            proc.return_value.name = "VllmWorker-6"
            self.assertEqual(select_first_device(runtime), 6)
            runtime.is_initialized.return_value = True
            self.assertIsNone(select_first_device(runtime))
            runtime.is_initialized.return_value = False
            runtime.device_count.return_value = 4
            self.assertIsNone(select_first_device(runtime))
            self.assertEqual(dict(os.environ), ENV)
        runtime.set_device.assert_called_once_with(6)


if __name__ == "__main__":
    unittest.main()
