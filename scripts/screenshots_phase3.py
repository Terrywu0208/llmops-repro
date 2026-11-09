"""Phase-3 screenshots: Grafana (14 panels incl. TTFT/TPOT), the
merged Jaeger end-to-end trace, the MLflow dual-gate retraining run,
and the registry versions page (v1/v2/v3)."""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = PROJECT_ROOT / "evidence"
CHROME = str(Path.home() / ".cache/ms-playwright/chromium-1248/chrome-linux/chrome")
TRACE_ID = "1617200eefe1e40365eeb04bcda5a072"
RUN_ID = "ff6b1c98ab0846f2ab8d0fbc0347b1e2"

TARGETS = [
    (
        "grafana_dashboard_phase3.png",
        "http://localhost:3000/d/llmops-overview/llmops-overview"
        "?orgId=1&from=now-30m&to=now&timezone=browser&refresh=5s",
        1600, 3600, 12000,
    ),
    (
        "jaeger_merged_trace.png",
        f"http://localhost:16686/trace/{TRACE_ID}",
        1600, 1100, 9000,
    ),
    (
        "mlflow_dual_gate_run.png",
        f"http://localhost:5000/#/experiments/2/runs/{RUN_ID}",
        1600, 1400, 9000,
    ),
    (
        "mlflow_smollm2_versions_v3.png",
        "http://localhost:5000/#/models/llmops-smollm2",
        1600, 1200, 9000,
    ),
]


def main() -> int:
    from playwright.sync_api import sync_playwright

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        for name, url, width, height, wait_ms in TARGETS:
            page = browser.new_page(viewport={"width": width, "height": height})
            try:
                page.goto(url, timeout=90000)
                page.wait_for_timeout(wait_ms)
                out = EVIDENCE / name
                page.screenshot(path=str(out), timeout=180000)
                print(f"OK {name} ({out.stat().st_size} bytes)")
            except Exception as exc:  # noqa: BLE001
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
            finally:
                page.close()
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
