import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

TINY_CFG = [8, "M", 16, "M", 16]


@pytest.fixture(autouse=True)
def _threads():
    torch.set_num_threads(1)  # deterministic, fast CPU tests
    yield


@pytest.fixture
def tiny_data():
    from prunelab.data import CIFAR10Device
    return CIFAR10Device.synthetic(n_train=64, n_test=32, device="cpu", seed=0)
