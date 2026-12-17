"""
audio_io.py (Root entrypoint wrapper)
Re-exports audio_io functionality from routefiles/audio_io.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "routefiles") not in sys.path:
    sys.path.insert(0, str(ROOT / "routefiles"))

from routefiles.audio_io import *  # noqa: F401, F403
