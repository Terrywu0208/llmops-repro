"""Register the downloaded Hugging Face base model in MLflow.

Creates registered model "llmops-smollm2" version 1 from
models/smollm2-135m-instruct (idempotent: exits quietly if a version
with the same source run already exists). MLflow 3.x requires the
version source to be a runs:/ artifact URI, so the model files are
logged as run artifacts first.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Issue #19: parameterizable so other HF bases (e.g. Qwen2.5-1.5B) can
# be registered the same way; defaults keep the original SmolLM2 use.
import os

MODEL_DIR = Path(
    os.environ.get("LLMOPS_REGISTER_DIR")
    or (PROJECT_ROOT / "models" / "smollm2-135m-instruct"))
TRACKING_URI = "http://localhost:5000"
REGISTERED_NAME = os.environ.get("LLMOPS_REGISTER_NAME", "llmops-smollm2")
RUN_NAME = os.environ.get(
    "LLMOPS_REGISTER_RUN", f"register-{MODEL_DIR.name}-base")
HF_ID = os.environ.get(
    "LLMOPS_REGISTER_HF_ID", "HuggingFaceTB/SmolLM2-135M-Instruct")


def main() -> int:
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)
    existing = client.search_model_versions(f"name='{REGISTERED_NAME}'")
    if existing:
        print(f"already registered: {REGISTERED_NAME} versions "
              f"{[v.version for v in existing]}")
        return 0

    # Reuse the artifact-logging run if a previous attempt created one.
    exp = client.get_experiment_by_name("llmops-platform")
    run_id = None
    if exp is not None:
        runs = client.search_runs(
            [exp.experiment_id],
            filter_string=f"attributes.run_name = '{RUN_NAME}'",
            max_results=1,
        )
        if runs:
            run_id = runs[0].info.run_id
    if run_id is None:
        mlflow.set_experiment("llmops-platform")
        with mlflow.start_run(run_name=RUN_NAME) as run:
            mlflow.log_param("base_model", HF_ID)
            mlflow.log_param("source", "huggingface hub download (local copy)")
            mlflow.log_artifacts(str(MODEL_DIR), artifact_path="model")
            run_id = run.info.run_id
    # MLflow 3.x REST store requires the registered model to exist
    # before a version can be created under it.
    try:
        client.create_registered_model(REGISTERED_NAME)
    except Exception:
        pass  # already exists
    mv = client.create_model_version(
        name=REGISTERED_NAME,
        source=f"runs:/{run_id}/model",
        run_id=run_id,
    )
    print(f"registered {REGISTERED_NAME} version {mv.version} (run {run_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
