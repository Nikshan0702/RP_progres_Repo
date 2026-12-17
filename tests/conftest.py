"""tests/conftest.py — configure path for all tests."""
import sys
from pathlib import Path

# Code lives in <project root>/src
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


import pytest


@pytest.fixture(scope="session")
def v2_predictor_ckpt(tmp_path_factory):
    """Randomly initialised (untrained) schema-v2 predictor checkpoint, for plumbing tests only."""
    import torch
    from models.inverse_fx_net import InverseFXNet
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("ckpt") / "predictor_v2.pth"
    InverseFXNet().save_checkpoint(path, progress={"epoch": 0}, selection={"note": "untrained test fixture"})
    return path
