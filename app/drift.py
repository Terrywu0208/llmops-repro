"""Evidently AI data-drift job for the local LLMOps reproduction.

Per ARCHITECTURE.md:
- Features: prompt_len, output_len, latency_ms, cpu_pct
- Source (preferred): sqlite data/results.db
  Source (fallback):  CSV data/features.csv with the same columns
- Reference = first half (or first 20 rows), Current = the rest
- Output: evidence/evidently_drift.html
          data/drift_score.json {drift_detected, drift_share, n_rows, ts}
- If drift detected -> publish JSON to Kafka topic ``retraining.triggers``
  (kafka-python, localhost:9092). Kafka failures never fail the job.

Evidently API compatibility:
- Primary: evidently >=0.4 style
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset
- Fallback: evidently 0.7-style
    from evidently.presets import DataDriftPreset
    from evidently import Report
A small shim tries both. If Evidently is not installed at all, a
defensive fallback computes a simple mean-shift drift share so the
pipeline still produces drift_score.json / HTML locally.

CLI:
    python app/drift.py     # exit 0 even when no drift; prints verdict
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EVIDENCE_DIR = BASE_DIR / "evidence"
DB_PATH = DATA_DIR / "results.db"
CSV_PATH = DATA_DIR / "features.csv"
HTML_PATH = EVIDENCE_DIR / "evidently_drift.html"
SCORE_PATH = DATA_DIR / "drift_score.json"

FEATURES = ["prompt_len", "output_len", "latency_ms", "cpu_pct"]
KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "[::1]:19092")
RETRAIN_TOPIC = os.environ.get("LLMOPS_RETRAIN_TOPIC", "retraining.triggers")
MIN_ROWS = 10  # need at least this many rows to split ref/current


# ---------------------------------------------------------------- data loading
def _load_from_sqlite():
    """Return a pandas DataFrame from results.db, or None."""
    if not DB_PATH.exists():
        return None
    try:
        import pandas as pd

        conn = sqlite3.connect(str(DB_PATH))
        try:
            # Discover a table that has our feature columns.
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            ]
            for table in tables:
                cols = [
                    r[1] for r in conn.execute(f"PRAGMA table_info({table})")
                ]
                if all(f in cols for f in FEATURES):
                    df = pd.read_sql_query(
                        f"SELECT {', '.join(FEATURES)} FROM {table}", conn
                    )
                    if len(df) >= MIN_ROWS:
                        return df[FEATURES].apply(
                            pd.to_numeric, errors="coerce"
                        ).dropna()
                    return None
            return None
        finally:
            conn.close()
    except Exception as exc:
        print(f"[drift] sqlite load failed: {exc}")
        return None


def _load_from_csv():
    if not CSV_PATH.exists():
        return None
    try:
        import pandas as pd

        df = pd.read_csv(CSV_PATH)
        if not all(f in df.columns for f in FEATURES):
            print(f"[drift] {CSV_PATH} missing columns {FEATURES}")
            return None
        return df[FEATURES].apply(pd.to_numeric, errors="coerce").dropna()
    except Exception as exc:
        print(f"[drift] csv load failed: {exc}")
        return None


def _load_synthetic():
    """Deterministic synthetic fallback so the job is demonstrable
    even before any real traffic has been collected. Clearly labelled
    in output; not used when real data exists."""
    try:
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(42)
        ref = pd.DataFrame(
            {
                "prompt_len": rng.normal(40, 8, 30),
                "output_len": rng.normal(60, 12, 30),
                "latency_ms": rng.normal(900, 150, 30),
                "cpu_pct": rng.normal(45, 8, 30),
            }
        )
        cur = pd.DataFrame(
            {
                "prompt_len": rng.normal(85, 10, 30),  # shifted prompts
                "output_len": rng.normal(62, 12, 30),
                "latency_ms": rng.normal(1500, 200, 30),  # shifted latency
                "cpu_pct": rng.normal(78, 9, 30),  # shifted cpu
            }
        )
        return pd.concat([ref, cur], ignore_index=True)
    except Exception:
        return None


def load_features():
    """sqlite first, then CSV, then synthetic demo data."""
    for loader, name in (
        (_load_from_sqlite, "sqlite"),
        (_load_from_csv, "csv"),
    ):
        df = loader()
        if df is not None and len(df) >= MIN_ROWS:
            print(f"[drift] loaded {len(df)} rows from {name}")
            return df, name
    df = _load_synthetic()
    if df is not None:
        print(f"[drift] no real history found; using synthetic demo data ({len(df)} rows)")
        return df, "synthetic"
    return None, "none"


def split_reference_current(df):
    """Reference = first half / first 20 rows, current = rest."""
    n_ref = min(20, len(df) // 2)
    if n_ref < 2:
        n_ref = len(df) // 2
    return df.iloc[:n_ref].reset_index(drop=True), df.iloc[n_ref:].reset_index(
        drop=True
    )


# ---------------------------------------------------------------- evidently shim
def _run_evidently(reference, current):
    """Run DataDriftPreset via either Evidently API generation.

    Returns the report object, or raises ImportError if neither works.
    """
    # --- Generation 1: evidently >= 0.4 -----------------------------------
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference, current_data=current)
        return report
    except Exception:
        pass
    # --- Generation 2: evidently 0.7-style --------------------------------
    try:
        from evidently import Report as Report2
        from evidently.presets import DataDriftPreset as Preset2

        report = Report2([Preset2()])
        # 0.7 API: report.run(reference, current) positional snapshot style
        try:
            result = report.run(reference, current)
            return result if result is not None else report
        except TypeError:
            report.run(reference_data=reference, current_data=current)
            return report
    except Exception as exc:
        raise ImportError(f"no compatible Evidently API found: {exc}") from exc


def _extract_verdict(report):
    """Defensively parse report.json() for drift verdict.

    Returns (drift_detected: bool, drift_share: float).
    """
    try:
        raw = report.json() if hasattr(report, "json") else None
        if raw is None and hasattr(report, "to_dict"):
            data = report.to_dict()
        elif isinstance(raw, str):
            data = json.loads(raw)
        elif isinstance(raw, dict):
            data = raw
        else:
            return False, 0.0

        # Evidently 0.7 DataDriftPreset: metrics[0] is DriftedColumnsCount
        # with value.count / value.share (the config.drift_share=0.5 entry
        # is only the threshold — do NOT mistake it for the result).
        metrics = data.get("metrics") if isinstance(data, dict) else None
        if isinstance(metrics, list):
            for metric in metrics:
                value = metric.get("value") if isinstance(metric, dict) else None
                if isinstance(value, dict) and "count" in value and "share" in value:
                    share = float(value["share"])
                    threshold = 0.5
                    cfg = metric.get("config")
                    if isinstance(cfg, dict) and isinstance(
                        cfg.get("drift_share"), (int, float)
                    ):
                        threshold = float(cfg["drift_share"])
                    return share >= threshold, share

        # Walk the JSON looking for known drift fields.
        text = json.dumps(data)
        drift_share = None
        dataset_drift = None

        def walk(obj):
            nonlocal drift_share, dataset_drift
            if isinstance(obj, dict):
                for k, v in obj.items():
                    lk = str(k).lower()
                    if lk in ("share_of_drifted_columns", "drift_share") and isinstance(
                        v, (int, float)
                    ):
                        drift_share = float(v)
                    if lk in ("dataset_drift", "drift_detected") and isinstance(v, bool):
                        dataset_drift = bool(v)
                    walk(v)
            elif isinstance(obj, list):
                for item in obj:
                    walk(item)

        walk(data)
        if drift_share is None:
            # Heuristic: count drifted columns in the JSON text.
            drift_share = 0.0
        if dataset_drift is None:
            dataset_drift = drift_share >= 0.5 if drift_share else ("drift_detected" in text and drift_share > 0)
        return bool(dataset_drift), float(drift_share or 0.0)
    except Exception as exc:
        print(f"[drift] verdict extraction failed (default no-drift): {exc}")
        return False, 0.0


def _fallback_drift(reference, current):
    """Mean-shift fallback when Evidently is unavailable.

    A column counts as drifted if |mean shift| > 1 pooled std.
    Also writes a minimal standalone HTML report.
    """
    import math

    drifted = 0
    details = {}
    for col in FEATURES:
        r, c = reference[col], current[col]
        pooled = float(((r.std() or 0) ** 2 + (c.std() or 0) ** 2) ** 0.5 / math.sqrt(2) or 1.0)
        shift = abs(float(c.mean() - r.mean())) / pooled if pooled else 0.0
        is_drift = shift > 1.0
        drifted += int(is_drift)
        details[col] = {"shift_in_std": round(shift, 3), "drift": is_drift}
    share = drifted / len(FEATURES) if FEATURES else 0.0
    detected = share >= 0.5
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    rows = "".join(
        f"<tr><td>{k}</td><td>{v['shift_in_std']}</td><td>{v['drift']}</td></tr>"
        for k, v in details.items()
    )
    HTML_PATH.write_text(
        "<html><head><title>Data Drift (fallback)</title></head><body>"
        "<h1>Data Drift Report — mean-shift fallback (Evidently unavailable)</h1>"
        f"<p>drift_detected={detected} drift_share={share}</p>"
        f"<table border='1'><tr><th>column</th><th>shift (std)</th><th>drift</th></tr>{rows}</table>"
        "</body></html>",
        encoding="utf-8",
    )
    return detected, share


# ---------------------------------------------------------------- kafka
def publish_retrain_trigger(verdict: dict) -> bool:
    try:
        from kafka import KafkaProducer

        producer = KafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            request_timeout_ms=5000,
            max_block_ms=5000,
        )
        try:
            producer.send(RETRAIN_TOPIC, verdict)
            producer.flush(timeout=5)
            print(f"[drift] published retrain trigger to {RETRAIN_TOPIC}")
            return True
        finally:
            producer.close(timeout=5)
    except Exception as exc:
        print(f"[drift] Kafka publish skipped/failed: {exc}")
        return False


# ---------------------------------------------------------------- main
def main() -> int:
    df, source = load_features()
    ts = time.time()
    if df is None or len(df) < MIN_ROWS:
        verdict = {
            "drift_detected": False,
            "drift_share": 0.0,
            "n_rows": int(len(df)) if df is not None else 0,
            "ts": ts,
        }
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        SCORE_PATH.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
        print(f"[drift] insufficient data, verdict={verdict}")
        return 0

    reference, current = split_reference_current(df)
    print(f"[drift] reference={len(reference)} rows, current={len(current)} rows (source={source})")

    drift_detected, drift_share = False, 0.0
    try:
        report = _run_evidently(reference, current)
        EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
        try:
            report.save_html(str(HTML_PATH))
        except Exception:
            # 0.7 snapshot objects expose save_html differently; try alt.
            if hasattr(report, "save_html"):
                report.save_html(str(HTML_PATH))
        drift_detected, drift_share = _extract_verdict(report)
        print("[drift] Evidently report generated")
    except Exception as exc:
        print(f"[drift] Evidently unavailable, using fallback: {exc}")
        drift_detected, drift_share = _fallback_drift(reference, current)

    verdict = {
        "drift_detected": bool(drift_detected),
        "drift_share": float(drift_share),
        "n_rows": int(len(df)),
        "ts": ts,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SCORE_PATH.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(f"[drift] verdict={verdict} -> {SCORE_PATH}")

    if verdict["drift_detected"]:
        publish_retrain_trigger({**verdict, "source": source, "reason": "data_drift"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
