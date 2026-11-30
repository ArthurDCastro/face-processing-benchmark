"""Test diagnostic failures and strict device policy without a GPU."""

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from face_processing_benchmark.methods.segmentation.deep_learning._torch_device import select_device


def test_device_selection_only_falls_back_in_auto():
    torch = SimpleNamespace(device=lambda value: value)
    probe = Mock(return_value="probe failed")
    assert select_device(torch, "cpu", "model", probe) == ("cpu", None)
    probe.assert_not_called()
    assert select_device(torch, "auto", "model", probe) == ("cpu", "probe failed")
    with pytest.raises(RuntimeError, match="requested.*probe failed"):
        select_device(torch, "cuda", "model", probe)
    probe.return_value = None
    assert select_device(torch, "cuda", "model", probe) == ("cuda", None)


def test_diagnose_no_cuda_and_offline(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    cli = importlib.import_module("check_gpu")
    import torch

    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(cli, "nvidia_devices", lambda: {"devices": [], "error": "missing"})
    monkeypatch.setattr(cli, "installed", lambda _: None)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    report = cli.diagnose(SimpleNamespace(device="cuda", model=[]))
    assert report["checks"][-1]["stage"] == "cuda_availability"
    assert report["checks"][-1]["status"] == "error"
    assert cli.os.environ["HF_HUB_OFFLINE"] == "1"
