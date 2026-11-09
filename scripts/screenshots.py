#!/usr/bin/env python3
"""Capture evidence screenshots of the running LLMOps stack with
Playwright/Chromium (full build — the sandbox proxy cannot fetch the
headless-shell variant reliably, so pass executable_path explicitly).

Saves PNGs into evidence/:
  grafana_dashboard.png  Jaeger traces list + one trace detail
  mlflow_experiments.png MLflow registry page
  fastapi_docs.png       gateway OpenAPI docs
  evidently_drift.png    Evidently drift report HTML
Run AFTER the load test / drift job so the dashboards show real data.
"""
import pathlib

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "evidence"
CHROME = "/home/hatch/.cache/ms-playwright/chromium-1248/chrome-linux/chrome"


def shot(page, url, name, wait_ms=4000, full_page=False):
    page.goto(url, timeout=60000)
    page.wait_for_timeout(wait_ms)
    page.screenshot(path=str(OUT / name), full_page=full_page)
    print("saved", name)


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROME, args=["--no-sandbox"]
        )
        page = browser.new_page(viewport={"width": 1600, "height": 1000})

        # Grafana: anonymous access is on; open the provisioned dashboard
        # with a 1h window so the burst period is visible.
        shot(
            page,
            "http://localhost:3000/d/llmops-overview/llmops-overview"
            "?orgId=1&from=now-1h&to=now&refresh=5s",
            "grafana_dashboard.png",
            wait_ms=9000,
        )
        # Jaeger: gateway service traces.
        shot(
            page,
            "http://localhost:16686/search?service=gateway",
            "jaeger_traces.png",
            wait_ms=6000,
        )
        # MLflow: registered models view.
        shot(
            page,
            "http://localhost:5000/#/models",
            "mlflow_models.png",
            wait_ms=6000,
        )
        # FastAPI docs for the gateway.
        shot(page, "http://localhost:8000/docs", "fastapi_docs.png",
             wait_ms=3000)
        # Evidently drift report (static HTML produced by app/drift.py).
        drift_html = OUT / "evidently_drift.html"
        if drift_html.exists():
            shot(page, drift_html.as_uri(), "evidently_drift.png",
                 wait_ms=5000)
        browser.close()


if __name__ == "__main__":
    main()
