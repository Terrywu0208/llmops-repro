import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "app"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
