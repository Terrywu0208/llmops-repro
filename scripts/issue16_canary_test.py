"""Issue #16 live verification: canary promotion, end to end.

Drives the real stack through the gateway (Kafka -> consumer) exactly
the way the retrain worker triggers a promotion: write the candidate
to data/active_model.txt and touch data/reload_model.flag.

Phase A (healthy candidate): the canary must collect its sample,
decide "promoted", and afterwards 100% of traffic is served by the
candidate version. During the canary, results.db must show BOTH the
incumbent and the candidate model_version (this also proves the
served-version labeling fix).

Phase B (broken candidate): a model directory whose config names a
nonexistent architecture cannot build an engine. The canary must roll
back with reason warmup_failed, restore active_model.txt to the
incumbent, and the incumbent must keep completing requests throughout.

Preconditions: the stack is up on the SmolLM2 profile with
LLMOPS_CANARY_PERCENT=50 and LLMOPS_CANARY_MIN_SAMPLES=10, and
data/active_model.txt names the incumbent. Results are written to
evidence/issue16_canary.json.
"""
import json
import os
import sqlite3
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATEWAY = "http://127.0.0.1:8000"
ACTIVE = os.path.join(ROOT, "data", "active_model.txt")
FLAG = os.path.join(ROOT, "data", "reload_model.flag")
STATE = os.path.join(ROOT, "data", "canary_state.json")
DB = os.path.join(ROOT, "data", "results.db")
OUT = os.path.join(ROOT, "evidence", "issue16_canary.json")

PROMPTS = [
    "The capital of France is",
    "Water is made of hydrogen and",
    "The largest planet in our solar system is",
    "To make bread, you first need to",
    "The quick brown fox jumps over the",
]


def post_generate(prompt: str, max_tokens: int = 16) -> str:
    body = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(
        GATEWAY + "/generate", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read())["request_id"]


def get_result(rid: str) -> dict:
    with urllib.request.urlopen(f"{GATEWAY}/result/{rid}", timeout=10) as r:
        return json.loads(r.read())


def wait_result(rid: str, timeout: float = 240.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        row = get_result(rid)
        if row.get("status") in ("completed",) or str(
                row.get("status", "")).startswith("error"):
            return row
        time.sleep(1.5)
    raise TimeoutError(rid)


def send_batch(n: int, tag: str) -> list:
    rows = []
    ids = [post_generate(PROMPTS[i % len(PROMPTS)]) for i in range(n)]
    for rid in ids:
        rows.append(wait_result(rid))
    done = sum(1 for r in rows if r.get("status") == "completed")
    print(f"[{tag}] {done}/{n} completed", flush=True)
    return rows


def read_state() -> dict:
    try:
        with open(STATE, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def wait_decision(timeout: float = 600.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = read_state()
        if st.get("decision"):
            return st
        time.sleep(3)
    raise TimeoutError(f"no canary decision; state={read_state()}")


def trigger(candidate: str) -> None:
    with open(ACTIVE, "w", encoding="utf-8") as fh:
        fh.write(candidate)
    with open(FLAG, "w", encoding="utf-8") as fh:
        fh.write(str(time.time()))


def versions_in_db_since(ts: float) -> dict:
    conn = sqlite3.connect(DB)
    try:
        rows = conn.execute(
            "SELECT model_version, status, COUNT(*) FROM results "
            "WHERE created_at >= ? GROUP BY model_version, status",
            (ts,)).fetchall()
    finally:
        conn.close()
    return {f"{v}|{s}": c for v, s, c in rows}


def main() -> int:
    evidence = {"phases": {}}
    with open(ACTIVE, encoding="utf-8") as fh:
        incumbent = fh.read().strip()
    print(f"[setup] incumbent={incumbent}", flush=True)

    # ---------------- Phase A: healthy candidate -> promote ----------
    candidate_a = os.path.join(ROOT, "models", "smollm2-135m-instruct-v5")
    assert os.path.isdir(candidate_a), candidate_a
    t0 = time.time()
    trigger(candidate_a)
    # Drive traffic in waves until the controller decides: a canary
    # can only accumulate samples while requests keep flowing, and the
    # candidate needs ~a minute to warm before it takes any traffic.
    rows_a = []
    for wave in range(40):
        if read_state().get("decision"):
            break
        rows_a += send_batch(8, f"phaseA-wave{wave}")
    state_a = wait_decision(timeout=300)
    during = versions_in_db_since(t0)
    rows_after = send_batch(6, "phaseA-after-promotion")
    evidence["phases"]["A_healthy_candidate"] = {
        "incumbent": os.path.basename(incumbent),
        "candidate": os.path.basename(candidate_a),
        "decision": state_a.get("decision"),
        "reason": state_a.get("reason"),
        "stats": state_a.get("stats"),
        "versions_during_canary": during,
        "versions_after": sorted({r.get("model_version")
                                  for r in rows_after}),
        "completed_after": sum(1 for r in rows_after
                               if r.get("status") == "completed"),
    }
    print(json.dumps(evidence["phases"]["A_healthy_candidate"],
                     indent=2), flush=True)

    # ---------------- Phase B: broken candidate -> rollback ----------
    broken = os.path.join(ROOT, "models", "broken-candidate")
    os.makedirs(broken, exist_ok=True)
    with open(os.path.join(broken, "config.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"architectures": ["NoSuchArchitectureForCausalLM"],
                   "model_type": "nosuch", "vocab_size": 1000}, fh)
    incumbent_b = open(ACTIVE, encoding="utf-8").read().strip()
    if os.path.exists(STATE):
        os.unlink(STATE)
    t1 = time.time()
    trigger(broken)
    rows_b = send_batch(8, "phaseB-stable-during-broken-canary")
    state_b = wait_decision()
    with open(ACTIVE, encoding="utf-8") as fh:
        active_after_b = fh.read().strip()
    evidence["phases"]["B_broken_candidate"] = {
        "incumbent": os.path.basename(incumbent_b),
        "candidate": "broken-candidate",
        "decision": state_b.get("decision"),
        "reason": state_b.get("reason"),
        "stable_completed_during": sum(
            1 for r in rows_b if r.get("status") == "completed"),
        "stable_versions_during": sorted({r.get("model_version")
                                          for r in rows_b}),
        "active_model_restored": active_after_b == incumbent_b,
    }
    print(json.dumps(evidence["phases"]["B_broken_candidate"],
                     indent=2), flush=True)

    a = evidence["phases"]["A_healthy_candidate"]
    b = evidence["phases"]["B_broken_candidate"]
    evidence["verdict"] = {
        "phase_a_promoted": a["decision"] == "promoted",
        "phase_a_both_cohorts_served": any(
            "smollm2-135m-instruct-v6" in k for k in a["versions_during_canary"])
            and any("smollm2-135m-instruct-v5" in k
                    for k in a["versions_during_canary"]),
        "phase_a_full_cutover": a["versions_after"] == [
            "smollm2-135m-instruct-v5"],
        "phase_b_rolled_back": b["decision"] == "rolled_back"
            and str(b["reason"]).startswith("warmup_failed"),
        "phase_b_stable_unaffected": b["stable_completed_during"] == 8,
        "phase_b_active_restored": b["active_model_restored"],
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(evidence, fh, indent=2)
    print(json.dumps(evidence["verdict"], indent=2), flush=True)
    return 0 if all(evidence["verdict"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
