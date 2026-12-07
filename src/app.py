"""Local research dashboard integrating OrganizedData, the nodule viewer, and Kush's AI workflow.

Run with ``python -m src.app --port 8080``. The server binds to loopback by
default. Existing data repositories are read-only; generated model artifacts
are written under this repository's ignored ``work/`` and ``outputs/`` folders.
"""

from __future__ import annotations

import argparse
import importlib.util
import threading
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from src.handoff_data import (
    baseline_ct_coverage,
    discover_paths,
    get_dashboard_data,
    prepare_model_cohort_csv,
)

APP_ROOT = Path(__file__).resolve().parents[1]
JOB_LOCK = threading.Lock()
JOB: dict[str, Any] = {
    "id": None,
    "status": "idle",
    "stage": "No model job has been started.",
    "error": None,
    "summary": None,
    "updated_at": None,
}


class OrganizedDataStaticFiles(StaticFiles):
    """Serve only the existing browser viewer and its canonical CT-crop assets."""

    ALLOWED_PREFIXES = (
        "viewer browser/",
        "data/06_nodule_masks_and_radiomics/viewer/",
    )

    async def get_response(self, path: str, scope):
        decoded_path = unquote(path).replace("\\", "/")
        parts = PurePosixPath(decoded_path).parts
        if any(part in {".", ".."} or part.startswith(".") for part in parts):
            raise HTTPException(status_code=404, detail="Project asset is not served")
        allowed = any(
            decoded_path == prefix.rstrip("/") or decoded_path.startswith(prefix)
            for prefix in self.ALLOWED_PREFIXES
        )
        if not allowed:
            raise HTTPException(status_code=404, detail="Project asset is not served")
        return await super().get_response(decoded_path, scope)


app = FastAPI(title="Nodule Signal Lab", version="1.0.0")
_initial_paths = discover_paths()
_organized_root = _initial_paths.get("organized_root")
if _organized_root and (_organized_root / "viewer browser" / "index.html").is_file():
    app.mount(
        "/organized",
        OrganizedDataStaticFiles(directory=str(_organized_root), html=True),
        name="organized-viewer",
    )


def _update_job(**updates: Any) -> None:
    with JOB_LOCK:
        JOB.update(updates)
        JOB["updated_at"] = time.time()


def _model_input_check(body: dict[str, Any] | None = None) -> dict[str, Any]:
    body = body or {}
    paths = discover_paths()
    organized_value = body.get("organized_data_root") or paths["organized_root"]
    organized_root = Path(organized_value) if organized_value else None
    ct_root_value = body.get("ct_root") or paths["ct_root"] or paths["partial_ct_root"]
    weights_value = body.get("weights_path") or paths["fmcib_weights"]

    organized_ok = bool(organized_root and organized_root.is_dir())
    base = organized_root or Path(".")
    cohort_csv = base / "data/06_nodule_masks_and_radiomics/tables/reviewed_baseline_nodules.csv"
    masks_csv = base / "data/06_nodule_masks_and_radiomics/tables/masks.csv"
    mask_root = base / "data/06_nodule_masks_and_radiomics"
    ct_root = Path(ct_root_value) if ct_root_value else None
    weights = Path(weights_value) if weights_value else None
    ct_coverage = baseline_ct_coverage(organized_root, ct_root)
    complete_mask_set = ct_coverage["total"] == 72 and ct_coverage["mask_available"] == 72
    complete_ct_set = ct_coverage["total"] == 72 and ct_coverage["available"] == 72

    dependencies = {
        name: importlib.util.find_spec(name) is not None
        for name in ("pandas", "nibabel", "torch", "monai", "fmcib", "sklearn")
    }
    checks = [
        {
            "key": "organized_data",
            "label": "OrganizedData checkout",
            "ok": organized_ok,
            "path": str(organized_root) if organized_ok else None,
        },
        {
            "key": "baseline_tables",
            "label": "Reviewed baseline tables",
            "ok": cohort_csv.is_file() and masks_csv.is_file(),
            "path": str(cohort_csv) if cohort_csv.is_file() else None,
        },
        {
            "key": "reviewed_masks",
            "label": f"Reviewed mask files ({ct_coverage['mask_available']}/72)",
            "ok": complete_mask_set,
            "path": str(mask_root / "masks/reviewed_baseline") if mask_root.is_dir() else None,
        },
        {
            "key": "ct_root",
            "label": f"Baseline CT coverage ({ct_coverage['available']}/{ct_coverage['total']})",
            "ok": complete_ct_set,
            "path": str(ct_root) if ct_root else None,
            "coverage": ct_coverage,
        },
        {
            "key": "fmcib_weights",
            "label": "Approved FMCIB checkpoint",
            "ok": bool(weights and weights.is_file()),
            "path": str(weights) if weights else None,
        },
        {
            "key": "python_dependencies",
            "label": "pandas / nibabel / PyTorch / MONAI / FMCIB / scikit-learn",
            "ok": all(dependencies.values()),
            "packages": dependencies,
        },
    ]
    return {
        "ready": all(check["ok"] for check in checks),
        "checks": checks,
        "organized_data_root": str(organized_root) if organized_ok else None,
        "ct_root": str(ct_root) if ct_root else "",
        "ct_coverage": ct_coverage,
        "weights_path": str(weights) if weights else "",
        "cohort_csv": str(cohort_csv),
        "masks_csv": str(masks_csv),
        "mask_root": str(mask_root),
    }


def _model_worker(settings: dict[str, Any], job_id: str) -> None:
    try:
        from src.workflow import run_full_fmcib_workflow

        def set_stage(message: str) -> None:
            _update_job(stage=message)

        result = run_full_fmcib_workflow(
            settings["organized_data_root"],
            settings["ct_root"],
            settings["weights_path"],
            output_root=APP_ROOT,
            on_stage=set_stage,
        )
        with JOB_LOCK:
            if JOB.get("id") == job_id:
                JOB.update(
                    status="complete",
                    stage="FMCIB extraction and grouped evaluation completed.",
                    error=None,
                    summary=result,
                    updated_at=time.time(),
                )
    except Exception as exc:
        with JOB_LOCK:
            if JOB.get("id") == job_id:
                JOB.update(
                    status="failed",
                    stage="Workflow stopped; see the error detail.",
                    error=f"{type(exc).__name__}: {exc}",
                    updated_at=time.time(),
                )


@app.get("/api/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "mode": "local research dashboard",
        "scope": "reviewed baseline + separated follow-up",
    }


@app.get("/api/dashboard")
def dashboard_data() -> JSONResponse:
    payload = get_dashboard_data()
    payload["viewer_url"] = "/organized/viewer%20browser/" if _organized_root else None
    payload["model_inputs"] = _model_input_check()
    return JSONResponse(payload)


@app.post("/api/model/check")
async def check_model_inputs(request: Request) -> JSONResponse:
    body = await request.json()
    return JSONResponse(_model_input_check(body))


@app.post("/api/model/run")
async def start_model_run(request: Request) -> JSONResponse:
    body = await request.json()
    settings = _model_input_check(body)
    if not settings["ready"]:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "Complete the listed local prerequisites before running FMCIB.",
                **settings,
            },
        )
    with JOB_LOCK:
        if JOB.get("status") == "running":
            raise HTTPException(status_code=409, detail="A model workflow is already running")
        job_id = uuid.uuid4().hex
        JOB.update(
            id=job_id,
            status="running",
            stage="Starting the reviewed-baseline workflow…",
            error=None,
            summary=None,
            updated_at=time.time(),
        )
    settings["output_dir"] = str(APP_ROOT)
    thread = threading.Thread(target=_model_worker, args=(settings, job_id), daemon=True)
    thread.start()
    return JSONResponse({"id": job_id, "status": "running", "stage": JOB["stage"]}, status_code=202)


@app.get("/api/model/job")
def model_job_status() -> JSONResponse:
    with JOB_LOCK:
        return JSONResponse(dict(JOB))


@app.post("/api/model/prepare-cohort")
def prepare_cohort() -> JSONResponse:
    try:
        summary = prepare_model_cohort_csv()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cohort preparation failed: {exc}") from exc
    return JSONResponse({"status": "prepared", **summary})


@app.get("/api/model/results")
def model_results() -> JSONResponse:
    path = APP_ROOT / "outputs/baseline_72/run_summary.json"
    if not path.is_file():
        return JSONResponse(
            {"status": "not_run", "message": "No new baseline FMCIB results yet."}, status_code=404
        )
    import json

    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/model/figure/{name}")
def model_figure(name: str) -> FileResponse:
    allowed = {
        "separation_fmcib.svg",
        "separation_fmcib_plus_size.svg",
        "separation_size.svg",
    }
    if name not in allowed:
        raise HTTPException(status_code=404, detail="Figure not found")
    path = APP_ROOT / "outputs" / "baseline_72" / name
    if not path.is_file():
        raise HTTPException(
            status_code=404, detail="The FMCIB evaluation has not created this figure yet"
        )
    return FileResponse(path, media_type="image/svg+xml")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return APP_HTML


APP_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#070a12">
  <link rel="icon" href="data:,">
  <title>Nodule Signal Lab</title>
  <style>
    :root{color-scheme:dark;--bg:#070a12;--panel:#111827;--panel2:#0d1421;--raised:#182337;--line:#253248;--text:#eef2ff;--muted:#9ba8bd;--cyan:#67e8f9;--blue:#6fa8dc;--orange:#f4a261;--violet:#b493e0;--mint:#5bd68a;--amber:#ffd166;--rose:#ff7f8e;--radius:14px;--shadow:0 12px 32px rgba(0,0,0,.20)}
    *{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 70% -15%,rgba(73,95,160,.17),transparent 38%),var(--bg);color:var(--text);font:14px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;min-height:100vh}button,input{font:inherit}button{cursor:pointer}a{color:var(--cyan);text-decoration:none}a:hover{text-decoration:underline}.shell{min-height:100vh;display:grid;grid-template-columns:230px minmax(0,1fr)}aside{border-right:1px solid var(--line);background:rgba(9,14,24,.94);padding:20px 14px;display:flex;flex-direction:column;gap:22px;position:sticky;top:0;height:100vh}.brand{display:flex;align-items:center;gap:11px;padding:4px 8px}.brand-mark{width:34px;height:34px;border-radius:11px;background:linear-gradient(135deg,#62e7ea,#8d7cff);display:grid;place-items:center;color:#071018;font-weight:900;letter-spacing:-.08em}.brand small{display:block;color:var(--muted);font-size:10px;letter-spacing:.13em;text-transform:uppercase}.brand strong{font-size:14px;letter-spacing:.01em}.nav-label{padding:0 10px;color:#66758c;font-size:10px;text-transform:uppercase;letter-spacing:.14em}.nav{display:grid;gap:5px}.nav button{width:100%;height:42px;border:1px solid transparent;border-radius:10px;background:transparent;color:#aab6c9;text-align:left;padding:0 11px;display:flex;align-items:center;gap:10px;transition:.16s ease}.nav button:hover{background:#121c2c;color:var(--text)}.nav button[aria-current=true]{background:rgba(103,232,249,.10);border-color:rgba(103,232,249,.22);color:var(--cyan)}.nav .icon{width:20px;text-align:center;font-size:16px}.side-foot{margin-top:auto;border-top:1px solid var(--line);padding:14px 9px 0;color:var(--muted);font-size:11px}.privacy-chip{display:inline-flex;align-items:center;gap:6px;border:1px solid rgba(91,214,138,.25);color:#89e5ad;background:rgba(91,214,138,.07);border-radius:999px;padding:5px 8px;font-size:10px;margin-bottom:8px}.main{min-width:0;padding:24px clamp(16px,3vw,42px) 48px;max-width:1700px;width:100%;margin:auto}.topline{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:20px}.breadcrumb{font-size:11px;color:var(--muted);letter-spacing:.08em;text-transform:uppercase}.refresh{border:1px solid var(--line);border-radius:9px;background:var(--panel);color:var(--text);padding:8px 11px}.refresh:hover{border-color:#4c6584;background:var(--raised)}.page{display:none;animation:rise .18s ease}.page.active{display:block}@keyframes rise{from{opacity:.55;transform:translateY(4px)}to{opacity:1;transform:none}}.hero{position:relative;overflow:hidden;padding:28px 30px;border:1px solid #293852;border-radius:18px;background:linear-gradient(115deg,rgba(24,36,61,.96),rgba(17,24,39,.96) 58%,rgba(29,22,47,.90));box-shadow:var(--shadow);margin-bottom:18px}.hero:after{content:"";position:absolute;right:-75px;top:-105px;width:320px;height:260px;background:radial-gradient(circle,rgba(103,232,249,.13),transparent 65%);pointer-events:none}.eyebrow{font-size:10px;letter-spacing:.15em;text-transform:uppercase;color:var(--cyan);font-weight:750;margin:0 0 7px}.hero h1{font-size:clamp(25px,3vw,38px);line-height:1.12;letter-spacing:-.04em;margin:0;max-width:760px}.hero p{color:#b4bfd1;max-width:800px;margin:12px 0 0}.hero-row{display:flex;justify-content:space-between;align-items:flex-end;gap:22px;position:relative;z-index:1}.pill{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--line);border-radius:999px;padding:7px 10px;background:#0c1320;color:#c6d0e0;font-size:11px;white-space:nowrap}.pill-dot{width:7px;height:7px;border-radius:50%;background:var(--mint)}.grid{display:grid;gap:12px}.metrics{grid-template-columns:repeat(4,minmax(0,1fr));margin:14px 0}.card{border:1px solid var(--line);border-radius:var(--radius);background:linear-gradient(180deg,rgba(18,27,42,.96),rgba(13,20,33,.98));padding:16px;box-shadow:var(--shadow);min-width:0}.metric .label{color:var(--muted);font-size:10px;text-transform:uppercase;letter-spacing:.1em}.metric .value{font-size:27px;font-weight:760;letter-spacing:-.04em;margin:6px 0 2px;font-variant-numeric:tabular-nums}.metric .note{font-size:11px;color:var(--muted)}.c-orange{color:var(--orange)}.c-blue{color:var(--blue)}.c-cyan{color:var(--cyan)}.c-violet{color:var(--violet)}.section-head{display:flex;align-items:flex-end;justify-content:space-between;gap:15px;margin:25px 0 11px}.section-head h2{margin:0;font-size:17px;letter-spacing:-.02em}.section-head p{margin:3px 0 0;color:var(--muted);font-size:11px}.two-col{grid-template-columns:minmax(0,1.3fr) minmax(300px,.8fr)}.three-col{grid-template-columns:repeat(3,minmax(0,1fr))}.card h3{margin:0 0 7px;font-size:14px;letter-spacing:-.01em}.card .sub{color:var(--muted);font-size:11px;margin:0 0 10px}.callout{border-left:3px solid var(--amber);background:rgba(255,209,102,.07);padding:11px 13px;border-radius:9px;color:#d9dfeb;font-size:12px;margin:12px 0}.callout.info{border-color:var(--cyan);background:rgba(103,232,249,.06)}.callout.danger{border-color:var(--rose);background:rgba(255,127,142,.06)}.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:10px}table{width:100%;border-collapse:collapse;min-width:640px;font-size:11px}th,td{padding:9px 10px;border-bottom:1px solid rgba(37,50,72,.72);text-align:left;white-space:nowrap}th{position:sticky;top:0;background:#111b2b;color:#8f9eb5;text-transform:uppercase;letter-spacing:.08em;font-size:9px}td{color:#d5deeb}tr:last-child td{border-bottom:0}tbody tr:hover{background:rgba(103,232,249,.035)}.tag{display:inline-flex;align-items:center;border:1px solid var(--line);border-radius:999px;padding:4px 7px;font-size:10px;color:#cad5e5;background:#0b1220}.tag.ready{color:var(--mint);border-color:rgba(91,214,138,.25)}.tag.pending{color:var(--amber);border-color:rgba(255,209,102,.25)}.tag.blocked{color:var(--rose);border-color:rgba(255,127,142,.25)}.bar-list{display:grid;gap:12px}.bar-row{display:grid;grid-template-columns:minmax(115px,165px) minmax(0,1fr) 120px;gap:10px;align-items:center}.bar-label{color:#dce5f2;font-size:11px}.bar-track{height:8px;background:#0a101b;border-radius:99px;display:flex;overflow:hidden}.bar-fill{height:100%;border-radius:99px}.bar-fill.missed{background:var(--orange)}.bar-fill.reported{background:var(--blue)}.bar-values{text-align:right;font-size:10px;color:var(--muted);font-variant-numeric:tabular-nums}.auc-chart{width:100%;height:230px;display:block}.auc-chart text{font-family:inherit;fill:#9ba8bd;font-size:10px}.auc-chart .axis{stroke:#3a4a60;stroke-width:1}.auc-chart .ci{stroke-width:3;stroke-linecap:round}.auc-chart .dot{stroke:#080d16;stroke-width:2}.legend{display:flex;gap:12px;flex-wrap:wrap;color:var(--muted);font-size:10px}.legend span{display:inline-flex;align-items:center;gap:6px}.swatch{width:8px;height:8px;border-radius:3px}.case-links{display:grid;gap:7px}.case-link{display:grid;grid-template-columns:1fr auto auto;gap:12px;align-items:center;padding:9px 10px;border:1px solid var(--line);border-radius:9px;background:#0c1421;color:#d8e2f0}.case-link:hover{border-color:#47617e;text-decoration:none;background:#121d2e}.case-link code{font-size:10px;color:#b8c5d8}.viewer-frame{width:100%;height:min(78vh,1000px);border:1px solid var(--line);border-radius:12px;background:#050505}.viewer-tools{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.button{border:1px solid #2e465d;background:#13243a;border-radius:9px;color:#c9f8ff;padding:9px 13px;font-weight:650;font-size:11px;transition:.15s ease}.button:hover:not(:disabled){background:#1b334e;border-color:#4f728f;transform:translateY(-1px)}.button.primary{background:#087e91;border-color:#13a5b1;color:white}.button.primary:hover:not(:disabled){background:#0894a4}.button:disabled{opacity:.42;cursor:not-allowed}.input{width:100%;padding:10px 11px;border:1px solid var(--line);border-radius:9px;background:#090f1a;color:var(--text);font-size:11px;outline:none}.input:focus{border-color:var(--cyan);box-shadow:0 0 0 2px rgba(103,232,249,.1)}.form-grid{display:grid;grid-template-columns:1fr 1fr;gap:11px}.field label{display:block;color:var(--muted);font-size:10px;margin:0 0 5px;text-transform:uppercase;letter-spacing:.06em}.field.full{grid-column:1/-1}.checks{display:grid;gap:7px;margin:12px 0}.check{display:flex;gap:8px;align-items:center;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:#0b1320;font-size:11px;color:#cbd5e1}.check .tag{margin-left:auto}.job{min-height:20px;color:var(--muted);font-size:11px;margin-top:8px}.note-list{display:grid;gap:8px}.note-item{border-left:2px solid #52647e;padding:4px 0 4px 10px;color:#bec8d8;font-size:11px}.note-item strong{color:var(--text)}.footer-note{margin-top:22px;color:#738198;font-size:10px;line-height:1.6;border-top:1px solid var(--line);padding-top:12px}.empty{padding:22px;border:1px dashed #34445a;border-radius:10px;color:var(--muted);font-size:12px;text-align:center}.mini-kpi{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}.mini-kpi>div{background:#0b1320;border:1px solid var(--line);padding:10px;border-radius:9px}.mini-kpi b{display:block;font-size:16px}.mini-kpi span{color:var(--muted);font-size:9px}.page-title{font-size:24px;margin:0 0 5px;letter-spacing:-.03em}.page-intro{margin:0 0 18px;color:var(--muted);font-size:12px;max-width:900px}.hidden{display:none!important}.loading{color:var(--cyan);font-size:11px}.small{font-size:10px;color:var(--muted)}
    @media(max-width:1050px){.shell{grid-template-columns:190px minmax(0,1fr)}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.two-col{grid-template-columns:minmax(0,1fr)}.three-col{grid-template-columns:repeat(2,minmax(0,1fr))}}
    @media(max-width:700px){.shell{grid-template-columns:1fr}aside{height:auto;position:sticky;z-index:5;padding:10px;border-right:0;border-bottom:1px solid var(--line)}.brand{padding:0 4px}.nav-label,.side-foot{display:none}.nav{display:flex;overflow:auto;gap:5px}.nav button{width:auto;flex:none;height:36px;padding:0 9px;font-size:11px}.main{padding:16px 12px 28px}.hero{padding:20px}.hero-row{display:block}.hero .pill{margin-top:12px}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.three-col{grid-template-columns:1fr}.form-grid{grid-template-columns:1fr}.field.full{grid-column:auto}.bar-row{grid-template-columns:100px minmax(0,1fr) 95px}.mini-kpi{grid-template-columns:repeat(2,1fr)}}
  </style>
</head>
<body>
<div class="shell">
  <aside>
    <div class="brand"><div class="brand-mark">NS</div><div><strong>Nodule Signal Lab</strong><small>CT research workspace</small></div></div>
    <div><p class="nav-label">Workspace</p><nav class="nav" aria-label="Pages">
      <button data-page="overview" aria-current="true"><span class="icon">◈</span>Overview</button>
      <button data-page="phenotype"><span class="icon">◉</span>Shreyas · phenotype</button>
      <button data-page="baseline"><span class="icon">▥</span>Prakhar · baseline</button>
      <button data-page="cases"><span class="icon">⌕</span>Right / wrong cases</button>
      <button data-page="viewer"><span class="icon">▣</span>CT viewer</button>
      <button data-page="ai"><span class="icon">✳</span>Kush · AI workflow</button>
      <button data-page="methods"><span class="icon">≡</span>Methods & limits</button>
    </nav></div>
    <div class="side-foot"><span class="privacy-chip"><span class="pill-dot"></span>Local · read-only source data</span><br>Study labels are retrospective review status—not diagnosis or proof of error.</div>
  </aside>
  <main class="main">
    <div class="topline"><div class="breadcrumb" id="breadcrumb">Project / Overview</div><button class="refresh" id="refresh">↻ &nbsp;Refresh data</button></div>

    <section class="page active" id="page-overview">
      <div class="hero"><div class="hero-row"><div><p class="eyebrow">Science Fair · Imaging Signatures</p><h1>Can CT appearance separate missed from reported nodules?</h1><p>A research workspace joining Shreyas’s phenotype analysis, Prakhar’s reviewed-mask benchmark, and Kush’s pretrained-image workflow—without mixing their cohorts.</p></div><span class="pill"><span class="pill-dot"></span>Research prototype · not clinical</span></div></div>
      <div class="grid metrics" id="overview-metrics"></div>
      <div class="callout info" id="scope-note">Loading cohort and provenance checks…</div>
      <div class="section-head"><div><h2>Existing model evidence</h2><p>Precomputed results from Prakhar’s 72-row baseline analysis; not new FMCIB results.</p></div><span class="tag" id="baseline-data-tag">Loading…</span></div>
      <div class="grid two-col"><div class="card"><h3>Participant-held-out AUC</h3><p class="sub">95% participant-bootstrap intervals; models fitted to reviewed baseline nodules.</p><div id="auc-chart"></div></div><div class="card"><h3>What the existing benchmark says</h3><div id="model-summary" class="note-list"></div><p class="footer-note">The radiomics/size benchmark is a useful baseline. It does not evaluate FMCIB on the same-scan image cohort.</p></div></div>
      <div class="section-head"><div><h2>Readiness</h2><p>Local inputs needed before a new FMCIB run.</p></div><span class="tag pending" id="workflow-readiness">Checking…</span></div>
      <div class="card"><div class="checks" id="readiness-checks"></div></div>
      <div class="footer-note">No scan pixels are uploaded or committed. The embedded viewer uses the checked-in, de-identified 6 cm CT crops in OrganizedData; full CT files and FMCIB weights are separate inputs.</div>
    </section>

    <section class="page" id="page-phenotype">
      <h1 class="page-title">Shreyas · Imaging phenotype</h1><p class="page-intro">Corrected 152-lesion follow-up/retroactive-baseline cohort: 22 pseudo-new (missed shorthand) versus 130 truly-new (reported when they appeared). These characteristics describe group differences, not reader error or cancer.</p>
      <div class="callout">The missed group’s median longest diameter is <strong>9.5 mm</strong> versus <strong>8.0 mm</strong> in the detected group; the direction is larger, not smaller. No conventional comparison reached p &lt; 0.05. Keep follow-up results separate from the 72-row baseline model cohort.</div>
      <div class="card"><h3>Side-by-side conventional measurements</h3><p class="sub">Source annotations; median/range or proportions. Nominal tests are lesion-row exploratory summaries; participant clustering and the small missed group limit inference.</p><div class="table-wrap"><table><thead><tr><th>Characteristic</th><th>Missed</th><th>Detected</th><th>p-value</th><th>Effect</th><th>Project use</th><th>Do not claim</th></tr></thead><tbody id="phenotype-table"></tbody></table></div></div>
      <div class="section-head"><div><h2>Distribution shifts</h2><p>Continuous features; bars show group medians on a per-feature scale.</p></div></div><div class="card"><div id="feature-bars" class="bar-list"></div></div>
      <div class="callout info">Mask-based radiomics, HU context and FMCIB embeddings exist only as DVC-managed follow-up outputs in SciFair and are exploratory. Automatic masks cover only an eligible subset and still require human review. See “Kush · AI workflow” for the selected 72-row baseline model.</div>
      <div class="section-head"><div><h2>Supplementary whole-scan detector result</h2><p>Historical pre-trained MONAI detector evaluation on the separate follow-up cohort.</p></div></div><div class="grid three-col" id="detector-summary"></div>
    </section>

    <section class="page" id="page-baseline">
      <h1 class="page-title">Prakhar · Reviewed-baseline benchmark</h1><p class="page-intro">72 unique baseline nodules: 12 missed and 60 reported across 45 participants. The cohort excludes 12 masks rejected at review and removes five duplicated lesions using the documented keep/remove choices.</p>
      <div class="grid metrics" id="baseline-metrics"></div>
      <div class="card"><h3>Participant-grouped model comparison</h3><p class="sub">These saved results are from Prakhar’s 5-fold × 10-repeat baseline analysis; FMCIB image results will be shown separately after a local run.</p><div class="table-wrap"><table><thead><tr><th>Model</th><th>Source</th><th>AUROC (95% CI)</th><th>AP</th><th>Sensitivity @ 0.5</th><th>Specificity @ 0.5</th><th>Brier</th><th>Δ AUC vs size</th></tr></thead><tbody id="baseline-model-table"></tbody></table></div><div class="callout info">Existing radiomics AUC 0.622 vs size AUC 0.585; paired difference 0.036 (95% CI −0.142 to 0.228), so improvement is inconclusive. Radiomics sensitivity at 0.5 was 9.3%; this fixed threshold misses most positive cases.</div></div>
      <div id="new-fmcib-results"></div>
      <div class="section-head"><div><h2>Radiomics selection stability</h2><p>L1 feature selection frequency from the existing size + radiomics model; exploratory, not confirmed biomarkers.</p></div></div><div class="card"><div class="table-wrap"><table><thead><tr><th>Feature</th><th>Selected outer fits</th><th>Median coefficient</th><th>Direction</th><th>Consistency</th></tr></thead><tbody id="feature-stability-table"></tbody></table></div></div>
    </section>

    <section class="page" id="page-cases">
      <h1 class="page-title">Right / wrong case review</h1><p class="page-intro">Case categories use average per-nodule out-of-fold radiomics probabilities across ten repeated grouped splits at threshold 0.5. Open the corresponding case in the viewer to inspect its CT crop, reviewed mask, and notes.</p>
      <div class="grid four-col metrics" id="case-count-cards"></div>
      <div class="card"><div class="section-head" style="margin-top:0"><div><h3>Out-of-fold cases · existing radiomics benchmark</h3><p class="sub">Select a model and case type. Probabilities are averaged across the ten participant-held-out repeats.</p></div><div class="viewer-tools"><select id="case-model-select" class="input"><option>Radiomics (L1)</option><option>Size</option><option>Size + radiomics (L1)</option></select><select id="case-category-select" class="input"><option value="errors">Errors only</option><option value="all">All cases</option><option value="FN_missed_predicted_reported">False negatives</option><option value="FP_reported_predicted_missed">False positives</option><option value="TP_missed_correctly_flagged">True positives</option><option value="TN_reported_correctly_flagged">True negatives</option></select></div></div><div class="table-wrap"><table><thead><tr><th>Prediction</th><th>Case</th><th>Observed group</th><th>P(missed)</th><th>Mask diameter</th><th>Mean HU</th><th>Mask review</th><th>Viewer</th></tr></thead><tbody id="error-case-table"></tbody></table></div></div>
      <div id="local-case-review"></div>
      <div class="callout">FMCIB image-level errors are not available yet for the selected baseline cohort. Once CTs and approved weights are configured, this page can show its new out-of-fold case predictions separately. Do not interpret radiomics errors as explanations of why a reader missed a nodule.</div>
    </section>

    <section class="page" id="page-viewer">
      <div class="section-head"><div><h1 class="page-title">CT and mask viewer</h1><p class="page-intro">The canonical NiiVue viewer has Review, Compare, Plots, and Evaluation modes. It uses local embedded crops and does not require the full CT dataset.</p></div><a class="button" id="viewer-open" target="_blank" rel="noopener">Open in new tab ↗</a></div>
      <div id="viewer-empty" class="empty hidden">OrganizedData viewer assets were not found. Set <code>ORGANIZED_DATA_ROOT</code> to the local OrganizedData checkout, then restart this app.</div>
      <iframe id="viewer-frame" class="viewer-frame" title="OrganizedData CT nodule viewer" loading="lazy"></iframe>
    </section>

    <section class="page" id="page-ai">
      <h1 class="page-title">Kush · Pretrained image-model workflow</h1><p class="page-intro">Primary algorithm target selected for this workspace: the same-scan 72-row reviewed-baseline cohort. FMCIB stays frozen; only a small L2 logistic classifier is fitted. The model scores a known nodule crop, not a whole scan.</p>
      <div class="callout info">The earlier 72-row benchmark contains radiomics/size models only. There are no baseline FMCIB embeddings in the supplied results. Do not reuse the 152-row follow-up FMCIB embeddings here: they are a different timepoint and cohort.</div>
      <div class="card"><h3>Local data and checkpoint paths</h3><p class="sub">Nothing is uploaded; paths are read by this loopback-only process.</p><div class="form-grid"><div class="field full"><label for="ct-root">NLST CT dataset root</label><input id="ct-root" class="input" placeholder="Path to NLST-New-lesion-LongCT"></div><div class="field full"><label for="weights-path">Official FMCIB checkpoint</label><input id="weights-path" class="input" placeholder="Path to model_weights.torch"></div></div><div class="viewer-tools" style="margin-top:12px"><button class="button" id="prepare-cohort">Prepare 72-row cohort CSV</button><button class="button" id="check-model">Check prerequisites</button><button class="button primary" id="run-model" disabled>Run FMCIB + grouped evaluation</button></div><div class="job" id="cohort-status">Cohort preparation reads the reviewed table only; it does not read CT voxels or train.</div><div class="checks" id="model-checks"></div><div class="job" id="job-status">The workflow runs only after an explicit button click.</div></div>
      <div class="grid two-col" style="margin-top:12px"><div class="card"><h3>What the workflow does</h3><div class="note-list"><div class="note-item"><strong>1 · Cohort:</strong> use reviewed masks, accepted/edited only, apply the five prespecified duplicate choices to obtain 12 missed / 60 reported.</div><div class="note-item"><strong>2 · CT center:</strong> pair each mask to its baseline CT; calculate mask centroid in physical coordinates and confirm it maps inside that CT.</div><div class="note-item"><strong>3 · Image encoder:</strong> official FMCIB preprocessing extracts 4,096 frozen features from each CT crop; labels and participant IDs are not sent as image inputs.</div><div class="note-item"><strong>4 · Evaluation:</strong> 5 outer × 3 inner participant-grouped folds, 10 repeats, participant bootstrap, plus size/radiomics comparators and error-case exports.</div></div></div><div class="card"><h3>What is still needed locally</h3><div class="checks" id="workflow-checklist"></div><p class="callout danger" id="ct-coverage-note"></p><p class="small">The handoff ZIP includes reviewed masks, small viewer crops, tables, and prior radiomics results. Full CT scans and FMCIB weights are external/DVC-managed assets.</p></div></div>
    </section>

    <section class="page" id="page-methods">
      <h1 class="page-title">Methods, scope & limitations</h1><p class="page-intro">This page keeps the approved label definition, cohort boundaries, and predictive claims explicit for future reporting and the trifold.</p>
      <div class="grid two-col"><div class="card"><h3>Primary 72-row AI cohort</h3><div class="note-list"><div class="note-item"><strong>Positive:</strong> `missed_baseline` — visible on baseline in retrospective review but absent from the original report.</div><div class="note-item"><strong>Comparator:</strong> `reported_baseline` — nodule reported on that baseline scan.</div><div class="note-item"><strong>Input:</strong> baseline CT crop around the reviewed-mask centroid; mask locates the ROI but is not a predictor channel.</div><div class="note-item"><strong>Encoder:</strong> pretrained FMCIB, frozen weights, 4,096-dimensional embeddings.</div><div class="note-item"><strong>Classifier:</strong> L2 logistic regression; size and reviewed-mask radiomics baselines; no 3D CNN fine-tuning on 12 missed nodules.</div></div></div><div class="card"><h3>Evaluation and limitations</h3><div class="note-list"><div class="note-item"><strong>Splits:</strong> nested stratified folds grouped by participant; all nodules from one participant stay in one fold.</div><div class="note-item"><strong>Metrics:</strong> fold-averaged AUROC, average precision, fixed-threshold sensitivity/specificity/PPV/NPV, Brier score, participant bootstrap CI, and paired AUC difference vs size.</div><div class="note-item"><strong>Case review:</strong> average repeated out-of-fold predictions, report TP/FN/FP/TN and inspect each through the linked CT/mask viewer.</div><div class="note-item"><strong>Limits:</strong> only 12 missed nodules, no external test cohort, labels are retrospective report status, masks may reflect different localization pathways, and baseline FMCIB results are not yet produced.</div></div></div></div>
      <div class="callout danger">This retrospective prototype does not locate every nodule in a whole CT scan, diagnose cancer, establish clinical utility, or prove that a radiologist made a perceptual error. This workspace implements the 72-row baseline target selected earlier, while the supplied SEFH plan describes the separate 152-row follow-up study as its main cohort. Confirm the approved primary cohort/timepoint with the teacher or sponsor before final trifold claims; never merge the cohorts.</div>
      <div class="card"><h3>Existing separate follow-up results (Shreyas plan)</h3><p class="sub">Oct 12 exploratory result on 152 lesions, not the baseline AI cohort: input measurements were from follow-up CT, corrected geometry, and unreviewed masks.</p><div class="table-wrap"><table><thead><tr><th>Model</th><th>AUROC</th><th>95% interval</th><th>Interpretation</th></tr></thead><tbody id="followup-table"></tbody></table></div></div>
      <div class="callout info">The SEFH form also describes marking candidate locations. That is a distinct whole-scan detection aim requiring complete scans, candidate matching, and false positives per scan. The handoff has an exploratory follow-up MONAI detector result, shown on Shreyas · phenotype; it does not validate baseline localization or replace the selected 72-row known-nodule classifier.</div>
    </section>
    <div class="footer-note">Local-only research interface · source repos are read-only · generated files remain ignored in this repository · no diagnostic use.</div>
  </main>
</div>
<script>
const pages = {overview:"Overview",phenotype:"Shreyas · phenotype",baseline:"Prakhar · baseline",cases:"Right / wrong cases",viewer:"CT viewer",ai:"Kush · AI workflow",methods:"Methods & limits"};
let dashboard = null;
const $ = (id) => document.getElementById(id);
function node(tag, cls, text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=String(text);return e;}
function td(row,text){const cell=document.createElement("td");cell.textContent=text==null||text===""?"—":String(text);row.append(cell);return cell;}
function num(value,digits=3){return Number.isFinite(Number(value))?Number(value).toFixed(digits):"—";}
document.querySelectorAll(".nav button").forEach(button=>button.addEventListener("click",()=>setPage(button.dataset.page)));
function metricCard(label,value,note,color){const card=node("div","card metric");card.append(node("div","label",label),node("div",`value ${color||""}`,value),node("div","note",note));return card;}
function renderOverview(data){const org=data.organized_data||{}, baseline=org.baseline||{}, model=baseline.model_cohort||{}, hist=data.handoff||{};const metrics=$("overview-metrics");metrics.replaceChildren();metrics.append(metricCard("Kush baseline cohort",`${model.missed??12} / ${model.reported??60}`,"missed / reported · reviewed masks · 45 participants","c-orange"),metricCard("Shreyas plan cohort","22 / 130","pseudo-new / truly-new · follow-up cohort","c-blue"),metricCard("Existing radiomics AUC",num(hist.model_metrics?.find(x=>x.model==="Radiomics (L1)")?.mean_auc,3),"72-row baseline · not FMCIB","c-violet"),metricCard("Baseline FMCIB","Not run","CT root + official weights are not present","c-cyan"));
const review=baseline.mask_review||{};const final=baseline.final_masks_after_review||{};const note=$("scope-note");note.textContent=`Cohorts remain separate: this workspace implements the previously selected 72-row same-scan baseline AI target (12/60). The supplied SEFH plan describes the 152-lesion follow-up cohort (22/130) as its main cohort; confirm the approved primary cohort/timepoint with the teacher or sponsor before final trifold claims. The baseline set contains ${baseline.reviewed_baseline_source_rows??89} reviewed masks; ${final.total??77} final masks remain before five duplicate rows are removed.`;
$("baseline-data-tag").textContent=hist.available?"Prior analysis available":"Analysis archive unavailable";$("baseline-data-tag").className=hist.available?"tag ready":"tag pending";
renderReadiness(data.readiness||{});renderModelSummary(hist);renderFeatureBars(org.conventional_comparison||[]);renderFollowupTable(data.shreyas_followup_historical||[]);renderStability(hist.selected_radiomics_features||[]);renderViewerState(data);renderWorkflowChecklist(data.readiness||{});}
function renderReadiness(readiness){const coverage=readiness.baseline_ct_coverage||{};const ctLabel=coverage.total?`Baseline CT files (${coverage.available}/${coverage.total})`:`Baseline CT files`;const checks=[["OrganizedData viewer",readiness.organized_data&&readiness.viewer],["Reviewed mask + feature tables",readiness.reviewed_baseline_masks],[ctLabel,readiness.full_ct_available],["FMCIB checkpoint",readiness.fmcib_weights_available],["Baseline FMCIB outputs",readiness.baseline_fmcib_model_results]];const box=$("readiness-checks");box.replaceChildren();for(const [label,ok] of checks){const row=node("div","check");row.append(node("span","",label),node("span",`tag ${ok?"ready":"pending"}`,ok?"Ready":"Needs setup"));box.append(row);}const all=checks.slice(0,4).every(x=>x[1]);$("workflow-readiness").textContent=all?"Inputs ready":"Model inputs missing";$("workflow-readiness").className=`tag ${all?"ready":"pending"}`;const note=$("ct-coverage-note");if(coverage.available===coverage.total&&coverage.total===72){note.textContent="All 72 paired baseline scans are available. Confirm the full cohort provenance and checkpoint before running.";note.className="callout info";}else if(coverage.available>0){note.textContent=`Only ${coverage.available}/${coverage.total} paired baseline CTs are present (${coverage.missed} missed, ${coverage.reported} reported across ${coverage.participants} participants). The current subset was assembled around missed cases, so it is not an unbiased model cohort; the full 72 scans and official FMCIB checkpoint are required.`;note.className="callout danger";}else{note.textContent="No matched baseline CT files are present. Restore the approved CT dataset and official FMCIB checkpoint before model extraction.";note.className="callout danger";}}
function renderModelSummary(hist){const box=$("model-summary");box.replaceChildren();const rad=hist.model_metrics?.find(x=>x.model==="Radiomics (L1)");const size=hist.model_metrics?.find(x=>x.model==="Size");if(!rad||!size){box.append(node("div","empty","Existing handoff model metrics are unavailable."));return;}box.append(node("div","note-item","Radiomics AUC 0.622 (95% participant-bootstrap CI 0.541–0.720); size-only AUC 0.585 (0.440–0.739)."),node("div","note-item","Paired AUC gain over size: 0.036 (95% CI −0.142 to 0.228), inconclusive."),node("div","note-item","At threshold 0.5, radiomics sensitivity 9.3%, specificity 92.0%: most missed cases were still classified as reported."),node("div","note-item","No one of the 181 radiomics features passed FDR q < 0.05 in the handoff’s group comparison."));}
function renderAucChart(models){const host=$("auc-chart");host.replaceChildren();if(!models.length){host.append(node("div","empty","No historical model table found."));return;}const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");svg.setAttribute("viewBox","0 0 620 220");svg.setAttribute("class","auc-chart");const x0=190,x1=580,min=.35,max=.85;for(let i=0;i<=5;i++){const value=min+i*.1,x=x0+(value-min)/(max-min)*(x1-x0),line=document.createElementNS(svg.namespaceURI,"line");line.setAttribute("x1",x);line.setAttribute("x2",x);line.setAttribute("y1","22");line.setAttribute("y2","190");line.setAttribute("class","axis");svg.append(line);const text=document.createElementNS(svg.namespaceURI,"text");text.setAttribute("x",x);text.setAttribute("y","210");text.setAttribute("text-anchor","middle");text.textContent=value.toFixed(1);svg.append(text);}const zero=.5,xz=x0+(zero-min)/(max-min)*(x1-x0),zline=document.createElementNS(svg.namespaceURI,"line");zline.setAttribute("x1",xz);zline.setAttribute("x2",xz);zline.setAttribute("y1","16");zline.setAttribute("y2","192");zline.setAttribute("stroke","#68758a");zline.setAttribute("stroke-dasharray","4 4");svg.append(zline);models.forEach((m,i)=>{const y=55+i*48,x=x0+(m.mean_auc-min)/(max-min)*(x1-x0),low=x0+(m.auc_low-min)/(max-min)*(x1-x0),high=x0+(m.auc_high-min)/(max-min)*(x1-x0);const label=document.createElementNS(svg.namespaceURI,"text");label.setAttribute("x","8");label.setAttribute("y",y+4);label.textContent=m.model;svg.append(label);const ci=document.createElementNS(svg.namespaceURI,"line");ci.setAttribute("x1",low);ci.setAttribute("x2",high);ci.setAttribute("y1",y);ci.setAttribute("y2",y);ci.setAttribute("stroke",i===1?"#b493e0":"#6fa8dc");ci.setAttribute("class","ci");svg.append(ci);const dot=document.createElementNS(svg.namespaceURI,"circle");dot.setAttribute("cx",x);dot.setAttribute("cy",y);dot.setAttribute("r","6");dot.setAttribute("fill",i===1?"#b493e0":"#6fa8dc");dot.setAttribute("class","dot");svg.append(dot);const val=document.createElementNS(svg.namespaceURI,"text");val.setAttribute("x",x+10);val.setAttribute("y",y-9);val.textContent=num(m.mean_auc,3);svg.append(val);});const title=document.createElementNS(svg.namespaceURI,"text");title.setAttribute("x",x0);title.setAttribute("y","12");title.textContent="AUROC (0.50 = chance)";svg.append(title);host.append(svg);}
function renderBaselineTable(models){const body=$("baseline-model-table");body.replaceChildren();for(const m of models){const row=document.createElement("tr");td(row,m.model);td(row,`${num(m.mean_auc,3)} (${num(m.auc_low,3)}–${num(m.auc_high,3)})`);td(row,num(m.mean_average_precision,3));td(row,`${num(m.mean_sensitivity_at_0_5*100,1)}%`);td(row,`${num(m.mean_specificity_at_0_5*100,1)}%`);td(row,num(m.mean_brier,3));td(row,m.auc_minus_size==null?"—":`${num(m.auc_minus_size,3)} (${num(m.auc_minus_size_low,3)}–${num(m.auc_minus_size_high,3)})`);body.append(row);}}
function renderStability(features){const body=$("feature-stability-table");body.replaceChildren();for(const f of features.slice(0,8)){const row=document.createElement("tr");td(row,f.feature);td(row,`${num(f.selection_frequency*100,0)}%`);td(row,num(f.median_coefficient_when_selected,3));td(row,f.majority_direction);td(row,`${num(f.direction_consistency*100,0)}%`);body.append(row);}if(!features.length){const row=document.createElement("tr");td(row,"No stability file found");body.append(row);}}
function renderFeatureBars(rows){const host=$("feature-bars");host.replaceChildren();const candidates=rows.filter(r=>r.type==="continuous").slice(0,5);if(!candidates.length){host.append(node("div","empty","Conventional feature comparison table unavailable."));return;}for(const item of candidates){const row=node("div","bar-row");const label=node("div","bar-label",item.feature.replaceAll("_"," "));const track=node("div","bar-track");const missed=Number(item.missed_median),reported=Number(item.detected_median),max=Math.max(Math.abs(missed),Math.abs(reported),1);const mb=node("div","bar-fill missed"),rb=node("div","bar-fill reported");mb.style.width=`${Math.max(3,Math.abs(missed)/max*49)}%`;rb.style.width=`${Math.max(3,Math.abs(reported)/max*49)}%`;track.append(mb,rb);row.append(label,track,node("div","bar-values",`${num(missed,1)} / ${num(reported,1)}`));host.append(row);}}
function renderFeatureTable(rows,dictionary=[]){const body=$("phenotype-table"),meanings=new Map(dictionary.map(item=>[item.current_field,item]));body.replaceChildren();for(const item of rows){const row=document.createElement("tr"),meaning=meanings.get(item.feature);td(row,item.feature.replaceAll("_"," "));if(item.type==="continuous"){td(row,`${num(item.missed_median,2)} (${item.missed_iqr||"—"})`);td(row,`${num(item.detected_median,2)} (${item.detected_iqr||"—"})`);}else{const parts=(item.category_breakdown||"").split(";").map(value=>value.trim().split(" vs "));td(row,parts.map(value=>value[0]).join("; ")||"—");td(row,parts.map(value=>value[1]||"—").join("; ")||"—");}td(row,num(item.p_value,4));td(row,`${item.effect_size_label||""} ${num(item.effect_size,3)}`);td(row,meaning?.clinical_use_for_project||"Descriptive exploratory comparison.");td(row,meaning?.do_not_claim||"Association only; not diagnostic evidence.");body.append(row);}}
function renderCaseCounts(hist){const root=$("case-count-cards");root.replaceChildren();const model=$("case-model-select")?.value||"Radiomics (L1)",counts=hist.case_counts?.[model]||{};const labels=[["True positive","TP_missed_correctly_flagged","c-orange"],["False negative","FN_missed_predicted_reported","c-rose"],["False positive","FP_reported_predicted_missed","c-blue"],["True negative","TN_reported_correctly_flagged","c-mint"]];for(const [title,key,color] of labels)root.append(metricCard(title,counts[key]??"—","average repeated OOF score at 0.5",color));}
function renderCases(hist){const body=$("error-case-table");body.replaceChildren();const model=$("case-model-select")?.value||"Radiomics (L1)",filter=$("case-category-select")?.value||"errors";let cases=(hist.case_predictions||[]).filter(c=>c.model===model);if(filter==="errors")cases=cases.filter(c=>c.case_category.startsWith("F"));else if(filter!=="all")cases=cases.filter(c=>c.case_category===filter);cases.sort((a,b)=>a.case_category.localeCompare(b.case_category)||((a.case_category.startsWith("FN"))?a.mean_oof_probability_missed-b.mean_oof_probability_missed:b.mean_oof_probability_missed-a.mean_oof_probability_missed));for(const c of cases){const row=document.createElement("tr");td(row,c.case_category.replaceAll("_"," "));td(row,c.nodule_id);td(row,c.group==="missed_baseline"?"Missed baseline":"Reported baseline");td(row,num(c.mean_oof_probability_missed,3));td(row,c.roi_equivalent_diameter_mm==null?"—":`${num(c.roi_equivalent_diameter_mm,1)} mm`);td(row,c.mask_mean_hu==null?"—":`${num(c.mask_mean_hu,1)} HU`);td(row,c.mask_decision);const cell=document.createElement("td"),a=document.createElement("a");a.href=`/organized/viewer%20browser/#review/${c.group}/${encodeURIComponent(c.nodule_id)}`;a.target="_blank";a.rel="noopener";a.textContent="Open CT ↗";cell.append(a);row.append(cell);body.append(row);}if(!cases.length){const row=document.createElement("tr");td(row,"No cases match this model/category selection.");body.append(row);}}
function renderFollowupTable(rows){const body=$("followup-table");body.replaceChildren();for(const item of rows){const row=document.createElement("tr");td(row,item.model);td(row,num(item.auc,2));td(row,`${num(item.ci_low,2)}–${num(item.ci_high,2)}`);td(row,"Separate follow-up cohort; exploratory");body.append(row);}}
function renderViewerState(data){const available=Boolean(data.viewer_url);$("viewer-frame").classList.toggle("hidden",!available);$("viewer-empty").classList.toggle("hidden",available);$("viewer-open").href=data.viewer_url||"#";}
function combinedModelRows(data){const previous=(data.handoff?.model_metrics||[]).map(row=>({...row,source:"Prakhar · archived"}));const current=(data.local_fmcib_results?.model_performance||[]).filter(row=>String(row.model).startsWith("FMCIB")).map(row=>({model:row.model,source:"New local FMCIB run",nodules:row.n,participants:row.participants,mean_auc:row.mean_outer_fold_auroc,auc_low:row.auroc_ci_low_participant_bootstrap,auc_high:row.auroc_ci_high_participant_bootstrap,mean_average_precision:row.averaged_oof_case_average_precision,mean_sensitivity_at_0_5:row.sensitivity,mean_specificity_at_0_5:row.specificity,mean_precision_at_0_5:row.ppv,mean_brier:row.brier,auc_minus_size:row.auroc_delta_vs_size,auc_minus_size_low:row.auroc_delta_ci_low,auc_minus_size_high:row.auroc_delta_ci_high}));return [...previous,...current];}
function caseRowsFor(data,model){if(String(model).startsWith("FMCIB"))return (data.local_case_predictions||[]).filter(row=>row.model===model);return (data.handoff?.case_predictions||[]).filter(row=>row.model===model);}
function renderDynamicModelOptions(data){const select=$("case-model-select"),selected=select.value||"Radiomics (L1)",names=[...new Set(combinedModelRows(data).map(row=>row.model))];select.replaceChildren();for(const name of names){const option=document.createElement("option");option.value=name;option.textContent=name;select.append(option);}select.value=names.includes(selected)?selected:(names.includes("Radiomics (L1)")?"Radiomics (L1)":names[0]||"");}
function updateFmcibMetric(data){const image=(data.local_fmcib_results?.model_performance||[]).find(row=>row.model==="FMCIB image (L2)"),card=$("overview-metrics").lastElementChild;if(!card||!image)return;card.querySelector(".value").textContent=num(image.mean_outer_fold_auroc,3);card.querySelector(".note").textContent=`new local run · participant-bootstrap 95% CI ${num(image.auroc_ci_low_participant_bootstrap,3)}–${num(image.auroc_ci_high_participant_bootstrap,3)}`;}
function renderCombinedAucChart(data){const models=combinedModelRows(data),host=$("auc-chart");host.replaceChildren();if(!models.length){host.append(node("div","empty","No historical model table found."));return;}const width=620,rowGap=38,height=Math.max(210,42+models.length*rowGap),svg=document.createElementNS("http://www.w3.org/2000/svg","svg");svg.setAttribute("viewBox",`0 0 ${width} ${height}`);svg.setAttribute("class","auc-chart");const x0=190,x1=580,min=.35,max=.85,baseY=34;for(let i=0;i<=5;i++){const value=min+i*.1,x=x0+(value-min)/(max-min)*(x1-x0),line=document.createElementNS(svg.namespaceURI,"line");line.setAttribute("x1",x);line.setAttribute("x2",x);line.setAttribute("y1","20");line.setAttribute("y2",String(height-27));line.setAttribute("class","axis");svg.append(line);const text=document.createElementNS(svg.namespaceURI,"text");text.setAttribute("x",x);text.setAttribute("y",String(height-7));text.setAttribute("text-anchor","middle");text.textContent=value.toFixed(1);svg.append(text);}const chance=x0+(.5-min)/(max-min)*(x1-x0),chanceLine=document.createElementNS(svg.namespaceURI,"line");chanceLine.setAttribute("x1",chance);chanceLine.setAttribute("x2",chance);chanceLine.setAttribute("y1","15");chanceLine.setAttribute("y2",String(height-25));chanceLine.setAttribute("stroke","#68758a");chanceLine.setAttribute("stroke-dasharray","4 4");svg.append(chanceLine);models.forEach((m,index)=>{const y=baseY+index*rowGap,x=x0+(m.mean_auc-min)/(max-min)*(x1-x0),low=x0+(m.auc_low-min)/(max-min)*(x1-x0),high=x0+(m.auc_high-min)/(max-min)*(x1-x0),color=m.source==="New local FMCIB run"?"#67e8f9":m.model.startsWith("Radiomics")?"#b493e0":"#6fa8dc";const label=document.createElementNS(svg.namespaceURI,"text");label.setAttribute("x","7");label.setAttribute("y",String(y+4));label.textContent=m.model;svg.append(label);const ci=document.createElementNS(svg.namespaceURI,"line");ci.setAttribute("x1",String(low));ci.setAttribute("x2",String(high));ci.setAttribute("y1",String(y));ci.setAttribute("y2",String(y));ci.setAttribute("stroke",color);ci.setAttribute("class","ci");svg.append(ci);const dot=document.createElementNS(svg.namespaceURI,"circle");dot.setAttribute("cx",String(x));dot.setAttribute("cy",String(y));dot.setAttribute("r","6");dot.setAttribute("fill",color);dot.setAttribute("class","dot");svg.append(dot);const value=document.createElementNS(svg.namespaceURI,"text");value.setAttribute("x",String(x+10));value.setAttribute("y",String(y-8));value.textContent=num(m.mean_auc,3);svg.append(value);});const title=document.createElementNS(svg.namespaceURI,"text");title.setAttribute("x",String(x0));title.setAttribute("y","11");title.textContent="AUROC · intervals are participant bootstrap";svg.append(title);host.append(svg);}
function renderCombinedModelTable(data){const body=$("baseline-model-table"),models=combinedModelRows(data);body.replaceChildren();for(const m of models){const row=document.createElement("tr");td(row,m.model);td(row,m.source);td(row,`${num(m.mean_auc,3)} (${num(m.auc_low,3)}–${num(m.auc_high,3)})`);td(row,num(m.mean_average_precision,3));td(row,`${num((m.mean_sensitivity_at_0_5??0)*100,1)}%`);td(row,`${num((m.mean_specificity_at_0_5??0)*100,1)}%`);td(row,num(m.mean_brier,3));td(row,m.auc_minus_size==null?"—":`${num(m.auc_minus_size,3)} (${num(m.auc_minus_size_low,3)}–${num(m.auc_minus_size_high,3)})`);body.append(row);}}
function renderSelectedCases(data){const model=$("case-model-select").value,filter=$("case-category-select").value,body=$("error-case-table");body.replaceChildren();let cases=caseRowsFor(data,model);if(filter==="errors")cases=cases.filter(row=>String(row.case_category).startsWith("F"));else if(filter!=="all")cases=cases.filter(row=>row.case_category===filter);cases.sort((a,b)=>a.case_category.localeCompare(b.case_category)||((a.case_category.startsWith("FN"))?caseProbability(a)-caseProbability(b):caseProbability(b)-caseProbability(a)));for(const c of cases){const probability=caseProbability(c),group=c.group||((Number(c.true_label??c.observed_missed)===1)?"missed_baseline":"reported_baseline"),diameter=c.roi_equivalent_diameter_mm,hu=c.mask_mean_hu??c.bl_firstorder_Mean,row=document.createElement("tr");td(row,String(c.case_category).replaceAll("_"," "));td(row,c.nodule_id);td(row,group==="missed_baseline"?"Missed baseline":"Reported baseline");td(row,num(probability,3));td(row,diameter==null?"—":`${num(diameter,1)} mm`);td(row,hu==null?"—":`${num(hu,1)} HU`);td(row,c.mask_decision);const cell=document.createElement("td"),a=document.createElement("a");a.href=`/organized/data/06_nodule_masks_and_radiomics/viewer/nodule_viewer.html#review/${group}/${encodeURIComponent(c.nodule_id)}`;a.target="_blank";a.rel="noopener";a.textContent="Open CT ↗";cell.append(a);row.append(cell);}if(!cases.length){const row=document.createElement("tr");td(row,"No cases match this model/category selection.");body.append(row);}}
function caseProbability(row){return Number(row.mean_oof_probability_missed??row.mean_probability_missed??0);}
function renderSelectedCaseCounts(data){const model=$("case-model-select").value,cases=caseRowsFor(data,model),counts=cases.reduce((result,row)=>{result[row.case_category]=(result[row.case_category]||0)+1;return result;},{}),root=$("case-count-cards");root.replaceChildren();const labels=[["True positive","TP_missed_correctly_flagged","c-orange"],["False negative","FN_missed_predicted_reported","c-rose"],["False positive","FP_reported_predicted_missed","c-blue"],["True negative","TN_reported_correctly_flagged","c-mint"]];for(const [title,key,color] of labels)root.append(metricCard(title,counts[key]??"—","participant-held-out case probability",color));}
function paintCases(data){
  const body=document.getElementById("error-case-table");
  const selectedModel=document.getElementById("case-model-select").value;
  const filter=document.getElementById("case-category-select").value;
  let rows=caseRowsFor(data,selectedModel);
  if(filter==="errors")rows=rows.filter(item=>String(item.case_category).startsWith("F"));
  else if(filter!=="all")rows=rows.filter(item=>item.case_category===filter);
  rows.sort((a,b)=>a.case_category.localeCompare(b.case_category)||
    (a.case_category.startsWith("FN")?caseProbability(a)-caseProbability(b):caseProbability(b)-caseProbability(a)));
  body.replaceChildren();
  if(!rows.length){const empty=document.createElement("tr");td(empty,"No cases match this model/category selection.");body.appendChild(empty);return;}
  for(const item of rows){
    const group=item.group||((Number(item.true_label??item.observed_missed)===1)?"missed_baseline":"reported_baseline");
    const cells=[String(item.case_category).replaceAll("_"," "),item.nodule_id,
      group==="missed_baseline"?"Missed baseline":"Reported baseline",
      num(caseProbability(item),3),item.roi_equivalent_diameter_mm==null?"—":`${num(item.roi_equivalent_diameter_mm,1)} mm`,
      (item.mask_mean_hu??item.bl_firstorder_Mean)==null?"—":`${num(item.mask_mean_hu??item.bl_firstorder_Mean,1)} HU`,item.mask_decision];
    const tr=document.createElement("tr");
    for(const value of cells)td(tr,value);
    const viewerCell=document.createElement("td"),link=document.createElement("a");
    link.href=`/organized/data/06_nodule_masks_and_radiomics/viewer/nodule_viewer.html#review/${group}/${encodeURIComponent(item.nodule_id)}`;
    link.target="_blank";link.rel="noopener";link.textContent="Open CT ↗";viewerCell.appendChild(link);tr.appendChild(viewerCell);body.appendChild(tr);
  }
}
function renderNewModelResults(data){updateFmcibMetric(data);renderDynamicModelOptions(data);renderCombinedAucChart(data);renderCombinedModelTable(data);renderSelectedCaseCounts(data);paintCases(data);}
function renderWorkflowChecklist(readiness){const box=$("workflow-checklist");box.replaceChildren();if(Array.isArray(readiness.checks)){for(const check of readiness.checks){const row=node("div","check");row.append(node("span","",check.label),node("span",`tag ${check.ok?"ready":"pending"}`,check.ok?"Ready":"Missing"));box.append(row);}return;}const items=[["OrganizedData reviewed tables",readiness.organized_data&&readiness.reviewed_baseline_masks],["72-row cohort CSV prepared",readiness.baseline_model_cohort_prepared],["Full baseline CT root",readiness.full_ct_available],["Official FMCIB checkpoint",readiness.fmcib_weights_available],["FMCIB + PyTorch + imaging dependencies",readiness.fmcib_package_available&&readiness.torch_available]];for(const [label,ok] of items){const row=node("div","check");row.append(node("span","",label),node("span",`tag ${ok?"ready":"pending"}`,ok?"Ready":"Missing"));box.append(row);}}
function renderDetectorSummary(data){const host=$("detector-summary");if(!host)return;host.replaceChildren();const detector=data.shreyas_detector_historical;if(!detector){host.append(node("div","empty","Historical detector results are unavailable."));return;}const missedRate=100*detector.missed_matches/detector.missed_total,detectedRate=100*detector.detected_matches/detector.detected_total;host.append(metricCard("Missed/pseudo-new matched",`${detector.missed_matches}/${detector.missed_total}`,`${num(missedRate,1)}% at detector score ${detector.score_threshold}`,"c-orange"),metricCard("Truly-new matched",`${detector.detected_matches}/${detector.detected_total}`,`${num(detectedRate,1)}% at the same threshold`,"c-blue"),metricCard("Adjusted odds ratio",num(detector.adjusted_odds_ratio,2),`95% CI ${num(detector.adjusted_or_ci_low,2)}–${num(detector.adjusted_or_ci_high,2)} · adjusted for diameter`,"c-violet"));const note=node("p","small",detector.status);note.style.gridColumn="1/-1";host.append(note);}
function renderDashboard(data){dashboard=data;renderOverview(data);renderFeatureTable(data.organized_data?.conventional_comparison||[],data.organized_data?.feature_dictionary||[]);renderDetectorSummary(data);$("ct-root").value=data.local_paths?.ct_root||data.local_paths?.partial_ct_root||"";$("weights-path").value=data.local_paths?.fmcib_weights||"";}
async function loadDashboard(){const response=await fetch("/api/dashboard");if(!response.ok)throw new Error(`Dashboard API returned ${response.status}`);const data=await response.json();renderDashboard(data);renderNewModelResults(data);}
async function prepareCohort(){const status=$("cohort-status");status.textContent="Applying mask-review exclusions and deduplicating…";const response=await fetch("/api/model/prepare-cohort",{method:"POST"});const result=await response.json();if(!response.ok){status.textContent=result.detail||"Cohort preparation failed";return;}status.textContent=`Prepared ${result.cohort_rows} rows: ${result.missed} missed, ${result.reported} reported, ${result.participants} participants. Saved to ${result.output_path}. No CT voxels were read and no model was fitted.`;}
async function checkInputs(){const response=await fetch("/api/model/check",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({ct_root:$("ct-root").value,weights_path:$("weights-path").value})});const result=await response.json();renderWorkflowChecklist(result);const box=$("model-checks");box.replaceChildren();for(const check of result.checks||[]){const row=node("div","check");row.append(node("span","",check.label),node("span",`tag ${check.ok?"ready":"pending"}`,check.ok?"Ready":"Missing"));box.append(row);}$("run-model").disabled=!result.ready;$("job-status").textContent=result.ready?"All inputs are ready. Start is explicit and runs locally.":"Model execution is blocked until the missing paths and packages are restored.";return result;}
async function runModel(){const check=await checkInputs();if(!check.ready)return;$("run-model").disabled=true;const res=await fetch("/api/model/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({ct_root:$("ct-root").value,weights_path:$("weights-path").value})});const data=await res.json();if(!res.ok){$("job-status").textContent=data.detail?.message||data.detail||"Could not start workflow";$("run-model").disabled=false;return;}pollJob();}
async function pollJob(){const response=await fetch("/api/model/job");const job=await response.json();$("job-status").textContent=job.error?`${job.stage} ${job.error}`:job.stage;if(job.status==="running"){setTimeout(pollJob,1600);}else if(job.status==="complete"){await loadDashboard();$("run-model").disabled=false;}else{$("run-model").disabled=false;}}
document.querySelectorAll(".nav button").forEach(button=>button.addEventListener("click",()=>{setPage(button.dataset.page);}));
$("case-model-select").addEventListener("change",()=>{if(dashboard){renderSelectedCaseCounts(dashboard);paintCases(dashboard);}});$("case-category-select").addEventListener("change",()=>{if(dashboard)paintCases(dashboard);});
function setPage(page){document.querySelectorAll(".page").forEach(section=>section.classList.toggle("active",section.id===`page-${page}`));document.querySelectorAll(".nav button").forEach(button=>button.setAttribute("aria-current",String(button.dataset.page===page)));$("breadcrumb").textContent=`Workspace / ${pages[page]||"Overview"}`;if(page==="viewer"&&dashboard?.viewer_url&&!$("viewer-frame").dataset.loaded){$("viewer-frame").src=dashboard.viewer_url;$("viewer-frame").dataset.loaded="true";}}
$("refresh").addEventListener("click",()=>loadDashboard().catch(showLoadError));$("check-model").addEventListener("click",()=>checkInputs().catch(err=>$("job-status").textContent=err.message));$("run-model").addEventListener("click",()=>runModel().catch(err=>{$("job-status").textContent=err.message;$("run-model").disabled=false;}));
function showLoadError(error){$("scope-note").textContent=`Dashboard data could not load: ${error.message}`;}
document.getElementById("prepare-cohort").addEventListener("click",()=>prepareCohort().catch(err=>document.getElementById("cohort-status").textContent=err.message));
loadDashboard().catch(showLoadError);
</script>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Nodule Signal Lab locally")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
