"""Roll serving back (or forward) to another local model version.

Writes the chosen model directory to data/active_model.txt and touches
data/reload_model.flag; the consumer's file watcher rebuilds its Ray
actor pool on that model within ~1s. This is the manual counterpart of
the retraining worker's automatic promotion.

Usage:
    python scripts/rollback.py --list
    python scripts/rollback.py models/smollm2-135m-instruct
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ACTIVE_MODEL_FILE = PROJECT_ROOT / "data" / "active_model.txt"
RELOAD_FLAG = PROJECT_ROOT / "data" / "reload_model.flag"


def current_active() -> str:
    try:
        return ACTIVE_MODEL_FILE.read_text(encoding="utf-8").strip() or "(unset)"
    except OSError:
        return "(unset)"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", help="model directory to serve")
    parser.add_argument("--list", action="store_true", help="list model dirs")
    args = parser.parse_args()

    if args.list or not args.model:
        print(f"active: {current_active()}")
        for path in sorted(MODELS_DIR.iterdir()):
            if path.is_dir():
                print(f"  {path.relative_to(PROJECT_ROOT)}")
        return 0 if args.list else 2

    target = Path(args.model)
    if not target.is_absolute():
        target = PROJECT_ROOT / target
    if not (target / "config.json").exists():
        print(f"error: {target} has no config.json", file=sys.stderr)
        return 1
    previous = current_active()
    ACTIVE_MODEL_FILE.write_text(str(target), encoding="utf-8")
    RELOAD_FLAG.touch()
    print(f"rollback/switch: {previous} -> {target}")
    print("consumer will rebuild its actor pool on the new model (~1s + engine load)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
