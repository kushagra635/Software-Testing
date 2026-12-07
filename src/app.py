"""Read-only local status page for the reviewed-baseline FMCIB project.

Launch with ``python -m src.app --port 8080``. The page never loads CTs or
trains a model; it only displays the evaluation summary if one already exists.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

app = FastAPI(title="Reviewed-baseline lung nodule image model", version="0.2.0")
SUMMARY_PATH = Path("outputs/baseline_72/run_summary.json")


def _read_summary() -> dict[str, Any] | None:
    if not SUMMARY_PATH.is_file():
        return None
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "mode": "read-only", "cohort": "72-row reviewed baseline"}


@app.get("/api/results")
def results() -> JSONResponse:
    summary = _read_summary()
    if summary is None:
        return JSONResponse(
            {"status": "not_run", "message": "No evaluation summary is present yet."},
            status_code=404,
        )
    return JSONResponse(summary)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    summary = _read_summary()
    result_block = (
        '<p id="status">Evaluation summary found. Open <a href="/api/results">/api/results</a>.</p>'
        if summary is not None
        else '<p id="status">No evaluation has been run. This page does not load study data or make predictions.</p>'
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Baseline Lung Nodule FMCIB Analysis</title>
  <style>
    body {{ margin: 0; background: #0f172a; color: #e2e8f0; font: 16px system-ui, sans-serif; }}
    main {{ max-width: 860px; margin: 9vh auto; padding: 28px; background: #1e293b; border: 1px solid #334155; border-radius: 12px; }}
    h1 {{ color: #38bdf8; }} h2 {{ margin-top: 30px; font-size: 18px; }}
    li, p {{ line-height: 1.65; }} code {{ color: #a7f3d0; }} a {{ color: #7dd3fc; }}
    .note {{ border-left: 3px solid #f59e0b; padding-left: 12px; color: #cbd5e1; }}
  </style>
</head>
<body><main>
  <h1>Missed vs. reported baseline nodules</h1>
  <p>Primary coding target: the separate reviewed-baseline cohort, with 12 missed and 60 reported nodules from 45 participants.</p>
  <h2>Image-model plan</h2>
  <ul>
    <li>Use the reviewed mask to locate the nodule center on its paired baseline CT.</li>
    <li>Extract fixed 4,096-dimensional embeddings using pretrained FMCIB; do not fine-tune its encoder.</li>
    <li>Compare L2-regularized FMCIB logistic models with size and existing radiomics baselines.</li>
    <li>Use nested participant-grouped cross-validation and participant-level bootstrap uncertainty.</li>
  </ul>
  <p class="note">Labels represent retrospective baseline report status, not confirmed perceptual errors, cancer diagnoses, or clinical utility.</p>
  <h2>Local report status</h2>
  {result_block}
  <p>Evaluation is a separate explicit CLI step. This status page never reads CTs, extracts embeddings, or fits a model.</p>
</main></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the read-only local project status page")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
