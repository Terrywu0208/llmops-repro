#!/usr/bin/env python3
"""Phase-2 evidence screenshots: Grafana perf dashboard (12 panels,
tall viewport instead of full-page stitching — full_page times out on
this box), MLflow training-run metrics, MLflow llmops-smollm2 registry.
"""
import pathlib

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "evidence"
CHROME = "/home/hatch/.cache/ms-playwright/chromium-1248/chrome-linux/chrome"
RUN_ID = "bd24d86b75c7482387649cd2842218b6"
EXP_ID = "2"  # llmops-retraining


def shot(page, url, name, wait_ms=6000):
    page.goto(url, timeout=90000)
    page.wait_for_timeout(wait_ms)
    page.screenshot(path=str(OUT / name), timeout=180000)
    print("saved", name, flush=True)


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])

        grafana = browser.new_page(viewport={"width": 1600, "height": 3300})
        shot(
            grafana,
            "http://localhost:3000/d/llmops-overview/llmops-overview"
            "?orgId=1&from=now-6h&to=now&kiosk=1",
            "grafana_dashboard_phase2.png",
            wait_ms=10000,
        )
        grafana.close()

        page = browser.new_page(viewport={"width": 1600, "height": 1200})
        shot(
            page,
            f"http://localhost:5000/#/experiments/{EXP_ID}/runs/{RUN_ID}",
            "mlflow_training_run.png",
            wait_ms=9000,
        )
        shot(
            page,
            "http://localhost:5000/#/models/llmops-smollm2",
            "mlflow_smollm2_versions.png",
            wait_ms=8000,
        )
        browser.close()


if __name__ == "__main__":
    main()
