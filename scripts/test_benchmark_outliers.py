"""Regression test for issue #3: contention-outlier flagging.

Runs the flagger over the recorded Phase 4 final benchmark (real
data with a known contention round) and over synthetic round sets.
Usage: .venv/bin/python scripts/test_benchmark_outliers.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from benchmark import flag_contention_outliers  # noqa: E402

EV = Path(__file__).parent.parent / "evidence"


def check(name, rounds, expected_flagged):
    rs = [dict(r) for r in rounds]
    flag_contention_outliers(rs)
    got = [r["round"] for r in rs if r["suspected_contention"]]
    assert got == expected_flagged, f"{name}: flagged {got}, want {expected_flagged}"
    print(f"ok: {name} -> flagged {got}")


def main() -> int:
    data = json.loads((EV / "benchmark_results_phase4.json").read_text())
    for level in data:
        rounds = [{"round": r["round"], "req_per_s": r["req_per_s"]}
                  for r in level["rounds"]]
        # Phase 4 truth: only concurrency 4 has a contention round,
        # and it is round 1 (0.297 vs siblings 0.951 / 0.981).
        want = [1] if level["concurrency"] == 4 else []
        check(f"phase4 conc {level['concurrency']}", rounds, want)

    check("uniform rounds", [
        {"round": 1, "req_per_s": 1.00},
        {"round": 2, "req_per_s": 0.97},
        {"round": 3, "req_per_s": 1.03},
    ], [])
    check("one slow round of five", [
        {"round": 1, "req_per_s": 1.00},
        {"round": 2, "req_per_s": 0.20},
        {"round": 3, "req_per_s": 1.02},
        {"round": 4, "req_per_s": 0.99},
        {"round": 5, "req_per_s": 1.01},
    ], [2])
    check("two rounds never flag", [
        {"round": 1, "req_per_s": 0.10},
        {"round": 2, "req_per_s": 1.00},
    ], [])
    check("mild dip does not flag", [
        {"round": 1, "req_per_s": 1.00},
        {"round": 2, "req_per_s": 0.62},
        {"round": 3, "req_per_s": 1.00},
    ], [])
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
