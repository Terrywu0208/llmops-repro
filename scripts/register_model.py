#!/usr/bin/env python3
"""Register models/tiny-gpt2 in the local MLflow registry.

- Tracking URI: env MLFLOW_TRACKING_URI, default http://localhost:5000
- Experiment: "llmops-platform"
- Run: "register-tiny-gpt2-v1"
- Logs params (engine=vllm-cpu, device=cpu, max_model_len=128,
  continuous_batching=true), logs config.json as an artifact, logs the whole
  model dir under artifact path "tiny-gpt2", then registers it as
  "llmops-tiny-gpt2" via mlflow.register_model(runs:/...).

Defensive by design: if a registry call variant fails, we print what
succeeded and keep going, so the run is still visible in MLflow.

Runnable (with `mlflow server` on :5000):
  python scripts/register_model.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "models" / "tiny-gpt2"
REGISTERED_NAME = "llmops-tiny-gpt2"
EXPERIMENT = "llmops-platform"
DEFAULT_URI = "http://localhost:5000"


def main() -> int:
    if not MODEL_DIR.exists():
        print(f"ERROR: model dir not found: {MODEL_DIR} — run make_tiny_model.py first", file=sys.stderr)
        return 1
    if not (MODEL_DIR / "config.json").exists():
        print(f"ERROR: {MODEL_DIR / 'config.json'} missing — model dir looks incomplete", file=sys.stderr)
        return 1

    import mlflow
    from mlflow.tracking import MlflowClient

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI)
    mlflow.set_tracking_uri(tracking_uri)
    print(f"MLflow tracking URI: {tracking_uri}")

    client = MlflowClient(tracking_uri=tracking_uri)

    # Ensure experiment exists (set_experiment creates it if needed).
    mlflow.set_experiment(EXPERIMENT)
    print(f"Experiment: {EXPERIMENT}")

    run_id: str | None = None
    artifact_uri_for_registry: str | None = None

    with mlflow.start_run(run_name="register-tiny-gpt2-v1") as run:
        run_id = run.info.run_id
        print(f"Run ID: {run_id}")

        mlflow.log_params(
            {
                "engine": "vllm-cpu",
                "device": "cpu",
                "max_model_len": 128,
                "continuous_batching": "true",
                "model_dir": str(MODEL_DIR),
                "registered_name": REGISTERED_NAME,
            }
        )
        print("Logged params: engine=vllm-cpu device=cpu max_model_len=128 continuous_batching=true")

        # Log the single config file (explicit task requirement).
        try:
            mlflow.log_artifact(str(MODEL_DIR / "config.json"))
            print("Logged artifact: config.json")
        except Exception as exc:
            print(f"WARNING: log_artifact(config.json) failed: {exc}")

        # Log the whole model dir under "tiny-gpt2" so runs:/ URI points at
        # a complete, loadable model directory.
        try:
            mlflow.log_artifacts(str(MODEL_DIR), artifact_path="tiny-gpt2")
            print(f"Logged artifacts: {MODEL_DIR} -> tiny-gpt2/")
        except Exception as exc:
            print(f"WARNING: log_artifacts(model dir) failed: {exc}")

        artifact_uri_for_registry = f"runs:/{run_id}/tiny-gpt2"
        print(f"Artifact URI for registry: {artifact_uri_for_registry}")

    # --- Registration (pragmatic + defensive) ---
    assert run_id is not None and artifact_uri_for_registry is not None
    version = None
    try:
        version = mlflow.register_model(
            model_uri=artifact_uri_for_registry, name=REGISTERED_NAME
        )
        print(
            f"Registered model '{REGISTERED_NAME}' version={getattr(version, 'version', '?')} "
            f"status={getattr(version, 'status', '?')}"
        )
    except Exception as exc:
        print(f"mlflow.register_model failed ({exc}); trying MlflowClient fallback ...")
        try:
            # Ensure the registered model container exists, then create a version
            # whose source is the local model dir URI (file://) — valid for a
            # local artifact store.
            try:
                client.create_registered_model(REGISTERED_NAME)
                print(f"Created registered model: {REGISTERED_NAME}")
            except Exception as create_exc:
                print(f"create_registered_model note: {create_exc} (may already exist)")
            # MLflow 3.x: a version source must live inside the run's
            # artifact directory (a bare file:// path is rejected).
            run_info = client.get_run(run_id).info
            source_uri = run_info.artifact_uri + "/tiny-gpt2"
            mv = client.create_model_version(
                name=REGISTERED_NAME,
                source=source_uri,
                run_id=run_id,
                description="Tiny GPT-2 (local, CPU) registered by scripts/register_model.py",
            )
            print(
                f"Fallback succeeded: '{REGISTERED_NAME}' version={mv.version} source={source_uri}"
            )
            version = mv
        except Exception as fallback_exc:
            print(f"ERROR: fallback registration also failed: {fallback_exc}")
            print(
                "What succeeded: MLflow run + params + artifacts are logged under "
                f"experiment '{EXPERIMENT}' (run {run_id}). Registry step needs a "
                "live MLflow server on :5000 with a registry-capable backend store."
            )
            return 1

    # MLflow 3.x quirk (observed 2026-11-08): register_model may create the
    # registered model yet no version. Verify and repair via the client.
    try:
        existing = client.search_model_versions(f"name='{REGISTERED_NAME}'")
        if not existing:
            run_info = client.get_run(run_id).info
            mv = client.create_model_version(
                name=REGISTERED_NAME,
                source=run_info.artifact_uri + "/tiny-gpt2",
                run_id=run_id,
                description="Tiny GPT-2 (local, CPU) registered by scripts/register_model.py",
            )
            print(f"Repaired registry: created version={mv.version} status={mv.status}")
    except Exception as exc:
        print(f"(registry verify/repair skipped: {exc})")

    # Best-effort read-back for the operator.
    try:
        latest = client.search_model_versions(f"name='{REGISTERED_NAME}'")
        for mv in latest:
            print(f"  registry: {mv.name} v{mv.version} status={mv.status} source={mv.source}")
    except Exception as exc:
        print(f"(read-back of model versions skipped: {exc})")

    print(f"Done. Registered name: {REGISTERED_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
