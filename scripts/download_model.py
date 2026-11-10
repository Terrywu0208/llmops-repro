"""Resumable Hugging Face model download into models/ (issue #14).

snapshot_download resumes partial files on re-run; wrap it in a retry
loop because the egress proxy cuts long transfers. Local-only, $0 —
public model weights only.

    LLMOPS_HF_REPO=Qwen/Qwen2.5-1.5B-Instruct \
    LLMOPS_MODEL_DIR=models/qwen2.5-1.5b-instruct \
        .venv/bin/python scripts/download_model.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get("LLMOPS_HF_REPO", "Qwen/Qwen2.5-1.5B-Instruct")
DEST = os.environ.get(
    "LLMOPS_MODEL_DIR",
    os.path.join(ROOT, "models", "qwen2.5-1.5b-instruct"))

from huggingface_hub import snapshot_download  # noqa: E402


def main() -> int:
    dest = os.path.abspath(DEST)
    for attempt in range(1, 9):
        try:
            path = snapshot_download(repo_id=REPO, local_dir=dest)
            total = 0
            for name in os.listdir(path):
                fp = os.path.join(path, name)
                if os.path.isfile(fp):
                    total += os.path.getsize(fp)
            print(f"[download] DONE attempt={attempt} repo={REPO} "
                  f"path={path} bytes={total}", flush=True)
            return 0
        except Exception as exc:  # noqa: BLE001 - retry any transfer failure
            print(f"[download] attempt {attempt} failed: {exc!r}",
                  flush=True)
            time.sleep(10)
    print("[download] FAILED after all attempts", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
