# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared hardware queries preserve deadlines and caller failure policy."""
import subprocess
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest
from xr_ai_gpu import (
    GPUInventoryError,
    query_gpu_inventory,
    query_gpu_pci_bus_ids,
    query_gpu_processes,
)
from xr_ai_launcher import detect_gpu_config


@pytest.fixture
def cloudxr_runtime(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "services" / "cloudxr-runtime")
    )
    return import_module("cloudxr_runtime.__main__")


@pytest.mark.parametrize("query", [query_gpu_inventory, query_gpu_pci_bus_ids, query_gpu_processes])
@pytest.mark.parametrize("error", [
    FileNotFoundError("missing"), PermissionError("not executable"),
    subprocess.CalledProcessError(1, "nvidia-smi", stderr="driver unavailable"),
    subprocess.TimeoutExpired("nvidia-smi", 5),
])
def test_public_queries_normalize_failures(query, error):
    with patch("xr_ai_gpu._query.subprocess.check_output", side_effect=error):
        with pytest.raises(GPUInventoryError) as raised:
            query(timeout=5)
    assert raised.value.__cause__ is error


def test_inventory_records_each_gpu_capacity():
    rows = (
        "0, GPU-0, 00000000:01:00.0, L40S, 8.9, 46068, 45000, 1068\n"
        "1, GPU-1, 00000000:02:00.0, L40S, 8.9, 46068, 44000, 2068"
    )
    with patch("xr_ai_gpu._query.subprocess.check_output", return_value=rows):
        inventory = query_gpu_inventory()
    assert [gpu.index for gpu in inventory] == [0, 1]
    assert inventory[0].total_memory_gib == pytest.approx(44.988, abs=0.001)
    assert inventory[1].free_memory_gib == pytest.approx(42.969, abs=0.001)


@pytest.mark.parametrize("sentinel", ["[N/A]", "Not Supported", "[Not Supported]"])
def test_unreported_inventory_memory_is_nullable(sentinel):
    row = f"0, GPU-0, 00000000:01:00.0, GB10, 12.1, {sentinel}, {sentinel}, {sentinel}"
    with patch("xr_ai_gpu._query.subprocess.check_output", return_value=row):
        (gpu,) = query_gpu_inventory()
    assert gpu.total_memory_gib is None
    assert gpu.free_memory_gib is None
    assert gpu.used_memory_gib is None


@pytest.mark.parametrize("row, error", [
    ("", "no GPUs"),
    ("not a valid row", "unparseable"),
    ("0, GPU-0, 00000000:01:00.0, L40S, 8.9, , , ", "unparseable"),
])
def test_invalid_inventory_is_rejected(row, error):
    with patch("xr_ai_gpu._query.subprocess.check_output", return_value=row):
        with pytest.raises(GPUInventoryError, match=error):
            query_gpu_inventory()


def test_pci_query_ignores_cuda_remapping_and_tolerates_bad_rows(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    with patch("xr_ai_gpu._query.subprocess.check_output", return_value=(
        "broken\nno-index, ignored\n0, 00000000:01:00.0\n1, 00000000:02:00.0\n"
    )) as command:
        assert query_gpu_pci_bus_ids(timeout=5) == {
            0: "00000000:01:00.0", 1: "00000000:02:00.0",
        }
    assert command.call_args.kwargs["timeout"] == 5
    assert command.call_args.args[0] == [
        "nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader,nounits",
    ]


def test_launcher_inventory_and_diagnostic_query_keep_no_deadline():
    with patch("xr_ai_gpu._query.subprocess.check_output", side_effect=[
        "0, GPU-0, 00000000:01:00.0, L40S, 8.9, 46068, 46068, 0", "",
    ]) as command:
        with pytest.raises(GPUInventoryError, match="no existing"):
            detect_gpu_config()
    assert command.call_count == 2
    assert all("timeout" not in call.kwargs for call in command.call_args_list)


def test_cloudxr_uses_shared_pci_query_with_existing_deadline(monkeypatch, cloudxr_runtime):
    module = cloudxr_runtime
    monkeypatch.setattr(module.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    with patch("xr_ai_gpu._query.subprocess.check_output", return_value="1, 00000000:2a:00.0") as command:
        assert module._xr_gpu_env(1) == {
            "CUDA_VISIBLE_DEVICES": "1", "VK_LOADER_DEVICE_SELECT": "PCI:2a:00:0",
            "DRI_PRIME": "pci-0000_2a_00_0",
        }
    assert command.call_args.kwargs["timeout"] == 5.0


@pytest.mark.parametrize("result", ["", "malformed", "0, invalid-bus", "2, 00000000:02:00.0"])
def test_cloudxr_skips_pinning_for_unusable_inventory(monkeypatch, result, cloudxr_runtime):
    module = cloudxr_runtime
    monkeypatch.setattr(module.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    with patch("xr_ai_gpu._query.subprocess.check_output", return_value=result):
        assert module._xr_gpu_env(0) is None


@pytest.mark.parametrize("error", [PermissionError(), subprocess.TimeoutExpired("nvidia-smi", 5)])
def test_cloudxr_continues_without_pinning_on_driver_failure(monkeypatch, error, cloudxr_runtime):
    module = cloudxr_runtime
    monkeypatch.setattr(module.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    with patch("xr_ai_gpu._query.subprocess.check_output", side_effect=error):
        assert module._xr_gpu_env(0) is None


@pytest.mark.parametrize("query", [query_gpu_inventory, query_gpu_pci_bus_ids, query_gpu_processes])
@pytest.mark.parametrize("timeout", [0, -1, -0.5, float("nan"), float("inf"), -float("inf"), 10**1000])
def test_invalid_numeric_deadlines_never_launch_command(query, timeout):
    with patch("xr_ai_gpu._query.subprocess.check_output") as command:
        with pytest.raises(ValueError, match="positive and finite"):
            query(timeout=timeout)
        command.assert_not_called()


@pytest.mark.parametrize("query", [query_gpu_inventory, query_gpu_pci_bus_ids, query_gpu_processes])
@pytest.mark.parametrize("timeout", [True, False, "5", [], object(), complex(1, 2)])
def test_invalid_deadline_types_never_launch_command(query, timeout):
    with patch("xr_ai_gpu._query.subprocess.check_output") as command:
        with pytest.raises(TypeError, match="float, integer, or None"):
            query(timeout=timeout)
        command.assert_not_called()


@pytest.mark.parametrize("query", [query_gpu_inventory, query_gpu_pci_bus_ids, query_gpu_processes])
@pytest.mark.parametrize("timeout", [None, 0.25, 5])
def test_valid_deadline_reaches_command(query, timeout):
    with patch("xr_ai_gpu._query.subprocess.check_output", return_value=(
        "0, GPU-0, 00000000:01:00.0, GB10, 10.0, 131072, 131072, 0"
        if query is query_gpu_inventory else ""
    )) as command:
        query(timeout=timeout)
    if timeout is None:
        assert "timeout" not in command.call_args.kwargs
    else:
        assert command.call_args.kwargs["timeout"] == timeout
