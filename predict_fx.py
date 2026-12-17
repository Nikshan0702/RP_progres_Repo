"""
predict_fx.py (Root entrypoint wrapper)
Delegates execution to routefiles/predict_fx.py while maintaining backward-compatibility.
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "routefiles") not in sys.path:
    sys.path.insert(0, str(ROOT / "routefiles"))

target = ROOT / "routefiles" / "predict_fx.py"
runpy.run_path(str(target), run_name="__main__")
