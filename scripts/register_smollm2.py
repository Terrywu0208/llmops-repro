"""Register the installed SmolLM2 checkpoint in the local MLflow registry."""
from pathlib import Path
import os

import mlflow
from mlflow.tracking import MlflowClient


def main() -> None:
    model_dir = Path(os.environ.get("LLMOPS_HF_BASE", "/app/models/smollm2-135m-instruct"))
    if not (model_dir / "config.json").is_file() or not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"incomplete model directory: {model_dir}")

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    name = os.environ.get("LLMOPS_REGISTRY_NAME", "llmops-smollm2")
    existing = list(client.search_model_versions(f"name='{name}'"))
    if existing:
        print(f"{name} already has version(s): {[v.version for v in existing]}")
        return
    if not any(model.name == name for model in client.search_registered_models()):
        client.create_registered_model(name)

    mlflow.set_experiment("llmops-platform")
    with mlflow.start_run(run_name=f"register-{name}-cpu") as run:
        mlflow.log_params({"model": os.environ.get("LLMOPS_MODEL_ID", "HuggingFaceTB/SmolLM2-135M-Instruct"),
                           "device": "cpu", "engine": "vllm"})
        for artifact in model_dir.iterdir():
            if artifact.is_file() and artifact.suffix in {".json", ".txt", ".model", ".safetensors", ".jinja"}:
                mlflow.log_artifact(str(artifact), artifact_path="model")
        model_source = f"{run.info.artifact_uri}/model"
        version = client.create_model_version(name, source=model_source, run_id=run.info.run_id,
                                              description="Local CPU serving checkpoint")
        print(f"registered {name} version {version.version}, run {run.info.run_id}")


if __name__ == "__main__":
    main()
