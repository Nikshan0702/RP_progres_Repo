"""
common/paths.py
===============
Single place that knows the project folder layout.

    <project root>/
        src/             all Python code (this file lives in src/common/)
        config/          YAML configuration
        data/            datasets and test audio
        trained_models/  model checkpoints
        results/         generated outputs
        tests/           test suite

Dataset metadata stores audio paths relative to the project root
(e.g. ``data/synthetic_v2/train/audio/sample_000001_wet.wav``), so they are
resolved with ``PROJECT_ROOT / path``.
"""
from __future__ import annotations

from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_DIR.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "trained_models"
LEGACY_MODELS_DIR = MODELS_DIR / "legacy"
RESULTS_DIR = PROJECT_ROOT / "results"
TEST_AUDIO_DIR = DATA_DIR / "test_audio"


def project_path(p: str | Path) -> Path:
    """Resolve a project-relative path (as stored in metadata) to an absolute path."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p
