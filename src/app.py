"""Local interactive web application for the Missed vs. Detected Lung Nodule CT Baseline.

Launch locally with:
    python -m src.app --port 8080
"""

from __future__ import annotations

import argparse
import base64
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
import numpy as np
import uvicorn

from src.explainability import compute_3d_saliency_map
from src.models import (
    RADIOMICS_FEATURE_NAMES,
    DualScale3DCNN,
    MultiView25DBaseline,
    RadiomicsBaselineModel,
    extract_3d_radiomics_features,
)
from src.preprocessing import (
    PreprocessConfig,
    extract_multiscale_nodule_crops,
    load_ct_volume,
    load_mask_volume,
)

app = FastAPI(
    title="Missed vs. Detected Lung Nodule CT Baseline",
    version="0.1.0",
)

# Initialize baseline model instances
DUAL_3D_CNN = DualScale3DCNN(backend="auto", seed=42)
MULTIVIEW_25D = MultiView25DBaseline(seed=42)
RADIOMICS_MODEL = RadiomicsBaselineModel(seed=42)


def _array2d_to_svg_data_uri(
    slice_2d: np.ndarray,
    overlay_2d: np.ndarray | None = None,
    overlay_color: str = "255,60,60",
) -> str:
    """Render a 2D normalized slice (32x32) and optional mask/saliency overlay to an SVG data URI."""
    h, w = slice_2d.shape
    rects: list[str] = []
    for y in range(h):
        for x in range(w):
            v = int(np.clip(round(float(slice_2d[y, x]) * 255.0), 0, 255))
            rects.append(
                f'<rect x="{x}" y="{y}" width="1" height="1" fill="rgb({v},{v},{v})"/>'
            )
            if overlay_2d is not None:
                ov = float(np.clip(overlay_2d[y, x], 0.0, 1.0))
                if ov > 0.12:
                    alpha = round(ov * 0.65, 2)
                    rects.append(
                        f'<rect x="{x}" y="{y}" width="1" height="1" '
                        f'fill="rgba({overlay_color},{alpha})"/>'
                    )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="160" height="160" shape-rendering="crispEdges">'
        + "".join(rects)
        + "</svg>"
    )
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def _build_interactive_test_volume(
    diameter_mm: float = 6.0,
    attenuation_type: str = "ground_glass",
    location_zone: str = "juxtavascular",
    slice_thickness_mm: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], tuple[float, float, float]]:
    """Create an on-demand 3D CT phantom volume (in HU) and 3D nodule mask for interactive testing."""
    rng = np.random.default_rng(101)
    shape = (64, 64, 64)
    vz, vy, vx = shape
    cz, cy, cx = 32, 32, 32
    zz, yy, xx = np.ogrid[:vz, :vy, :vx]
    dist = np.sqrt((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2).astype(np.float32)
    radius = diameter_mm / 2.0

    vol = rng.normal(-860.0, 28.0, size=shape).astype(np.float32)
    mask = (dist <= radius).astype(np.float32)

    if attenuation_type == "ground_glass":
        envelope = np.exp(-0.5 * (dist / max(radius * 0.8, 1.0)) ** 2)
        vol += 340.0 * envelope
    elif attenuation_type == "part_solid":
        gg_env = np.exp(-0.5 * (dist / max(radius * 0.85, 1.0)) ** 2)
        solid_core = np.exp(-0.5 * (dist / max(radius * 0.45, 0.8)) ** 4)
        vol += 320.0 * gg_env + 420.0 * solid_core
    else:
        profile = 1.0 / (1.0 + np.exp(np.clip((dist - radius) / 0.6, -40.0, 40.0)))
        vol = vol * (1.0 - profile) + 35.0 * profile

    if location_zone in ("juxtavascular", "central"):
        vessel_dist = np.sqrt((yy - (cy + radius * 0.85)) ** 2 + (xx - cx) ** 2)
        vessel_mask = 1.0 / (1.0 + np.exp(np.clip((vessel_dist - 2.3) / 0.5, -40.0, 40.0)))
        vol = np.maximum(vol, -860.0 + 900.0 * vessel_mask)
    elif location_zone == "juxtapleural":
        wall_x = min(vx - 1, int(round(cx + radius + 2.0)))
        vol[:, :, wall_x:] = 40.0

    vol = np.clip(vol, -1024.0, 500.0).astype(np.float32)
    spacing = (float(slice_thickness_mm), 1.0, 1.0)
    return vol, mask, spacing, (float(cz), float(cy), float(cx))


def _evaluate_single_nodule(
    vol_zyx: np.ndarray,
    mask_zyx: np.ndarray | None,
    spacing_zyx: tuple[float, float, float],
    center_zyx: tuple[float, float, float],
) -> dict[str, Any]:
    cfg = PreprocessConfig()
    crops = extract_multiscale_nodule_crops(
        vol_zyx,
        spacing_zyx=spacing_zyx,
        center_zyx=center_zyx,
        mask_zyx=mask_zyx,
        config=cfg,
    )

    batch = {
        "local_crop": crops.local_crop[np.newaxis, np.newaxis, ...],
        "context_crop": crops.context_crop[np.newaxis, np.newaxis, ...],
        "local_mask": crops.local_mask[np.newaxis, np.newaxis, ...],
        "context_mask": crops.context_mask[np.newaxis, np.newaxis, ...],
        "views_25d": crops.views_25d[np.newaxis, ...],
        "rel_coords": crops.rel_coords_zyx[np.newaxis, ...],
    }

    prob_3d = float(DUAL_3D_CNN.predict_proba(batch)[0])
    prob_25d = float(MULTIVIEW_25D.predict_proba(batch)[0])
    prob_rad = float(RADIOMICS_MODEL.predict_proba(batch)[0])

    cam_3d, sal_summary = compute_3d_saliency_map(DUAL_3D_CNN, crops, nodule_id="LIVE_SAMPLE")
    rad_vec = extract_3d_radiomics_features(
        crops.local_crop,
        crops.context_crop,
        crops.rel_coords_zyx,
        local_mask=crops.local_mask,
    )
    radiomics_dict = {
        name: round(float(val), 4) for name, val in zip(RADIOMICS_FEATURE_NAMES, rad_vec)
    }

    mid = crops.local_crop.shape[0] // 2
    images = {
        "local_axial": _array2d_to_svg_data_uri(crops.local_crop[mid]),
        "local_mask_overlay": _array2d_to_svg_data_uri(
            crops.local_crop[mid], crops.local_mask[mid], overlay_color="34,197,94"
        ),
        "context_axial": _array2d_to_svg_data_uri(crops.context_crop[mid]),
        "mip_axial": _array2d_to_svg_data_uri(crops.views_25d[3]),
        "gradcam_axial": _array2d_to_svg_data_uri(
            crops.local_crop[mid], cam_3d[mid], overlay_color="239,68,68"
        ),
        "gradcam_coronal": _array2d_to_svg_data_uri(
            crops.local_crop[:, mid, :], cam_3d[:, mid, :], overlay_color="239,68,68"
        ),
    }

    return {
        "shapes": {
            "raw_volume_zyx": list(vol_zyx.shape),
            "local_crop_zyx": list(crops.local_crop.shape),
            "context_crop_zyx": list(crops.context_crop.shape),
            "local_mask_zyx": list(crops.local_mask.shape),
            "views_25d": list(crops.views_25d.shape),
        },
        "predictions": {
            "dual_scale_3d_cnn_prob_missed": round(prob_3d, 4),
            "multiview_25d_prob_missed": round(prob_25d, 4),
            "radiomics_3d_prob_missed": round(prob_rad, 4),
            "backend": DUAL_3D_CNN.backend,
        },
        "saliency_summary": {
            "core_attention_mean": sal_summary.core_attention_mean,
            "border_attention_mean": sal_summary.border_attention_mean,
            "extrinsic_context_attention_mean": sal_summary.extrinsic_context_attention_mean,
            "dominant_focus_region": sal_summary.dominant_focus_region,
        },
        "radiomics_features": radiomics_dict,
        "images": images,
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "models_loaded": [
            "DualScale3DCNN",
            "MultiView25DBaseline",
            "RadiomicsBaselineModel",
        ],
        "backend": DUAL_3D_CNN.backend,
    }


@app.post("/api/analyze-preset")
async def analyze_preset(
    diameter_mm: float = Form(6.0),
    attenuation_type: str = Form("ground_glass"),
    location_zone: str = Form("juxtavascular"),
    slice_thickness_mm: float = Form(1.0),
    mask_url: str = Form(""),
) -> JSONResponse:
    vol, mask, spacing, center = _build_interactive_test_volume(
        diameter_mm=diameter_mm,
        attenuation_type=attenuation_type,
        location_zone=location_zone,
        slice_thickness_mm=slice_thickness_mm,
    )
    if mask_url.strip():
        mask, _ = load_mask_volume(mask_url.strip())
    result = _evaluate_single_nodule(vol, mask, spacing, center)
    return JSONResponse(result)


@app.post("/api/analyze-upload")
async def analyze_upload(
    ct_file: UploadFile = File(...),
    center_z: float = Form(16.0),
    center_y: float = Form(16.0),
    center_x: float = Form(16.0),
    mask_url: str = Form(""),
) -> JSONResponse:
    suffix = "".join(Path(ct_file.filename or "volume.npy").suffixes) or ".npy"
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / f"uploaded{suffix}"
        content = await ct_file.read()
        tmp_path.write_bytes(content)
        vol, spacing, _ = load_ct_volume(tmp_path)

    mask = None
    if mask_url.strip():
        mask, _ = load_mask_volume(mask_url.strip())

    result = _evaluate_single_nodule(vol, mask, spacing, (center_z, center_y, center_x))
    return JSONResponse(result)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Missed vs. Detected Lung Nodule CT Baseline</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #0f172a; color: #f8fafc; }
    header { background: #1e293b; padding: 18px 28px; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; }
    header h1 { margin: 0; font-size: 20px; color: #38bdf8; }
    header span { font-size: 13px; color: #94a3b8; }
    .container { max-width: 1240px; margin: 24px auto; padding: 0 24px; display: grid; grid-template-columns: 340px 1fr; gap: 24px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px; }
    .card h2 { margin-top: 0; font-size: 16px; color: #e2e8f0; border-bottom: 1px solid #334155; padding-bottom: 10px; }
    label { display: block; font-size: 12px; color: #94a3b8; margin-top: 12px; margin-bottom: 4px; }
    input, select { width: 100%; box-sizing: border-box; padding: 8px 10px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-size: 13px; }
    button { margin-top: 16px; width: 100%; padding: 10px; background: #0284c7; color: white; border: none; border-radius: 6px; font-weight: 600; cursor: pointer; }
    button:hover { background: #0369a1; }
    .metrics-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 18px; }
    .metric-box { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 12px; text-align: center; }
    .metric-box .val { font-size: 22px; font-weight: 700; color: #38bdf8; margin-top: 4px; }
    .views-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 18px; }
    .view-card { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px; text-align: center; }
    .view-card img { width: 150px; height: 150px; border-radius: 4px; border: 1px solid #334155; }
    .view-card p { margin: 6px 0 0; font-size: 12px; color: #cbd5e1; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #334155; }
    th { color: #94a3b8; }
  </style>
</head>
<body>
  <header>
    <h1>Missed vs. Detected Lung Nodule 3D CT Baseline</h1>
    <span>Dual-Scale 3D CNN + 2.5D Multi-View + 3D Mask-Guided Radiomics</span>
  </header>
  <div class="container">
    <div class="card">
      <h2>1. Configure 3D CT & Mask Input</h2>
      <form id="presetForm">
        <label>Nodule Diameter (mm)</label>
        <input type="number" step="0.5" name="diameter_mm" value="5.5" />
        <label>Attenuation Subtype</label>
        <select name="attenuation_type">
          <option value="ground_glass">Ground-Glass (Subsolid)</option>
          <option value="part_solid">Part-Solid</option>
          <option value="solid">Solid</option>
        </select>
        <label>Anatomical Context / Location</label>
        <select name="location_zone">
          <option value="juxtavascular">Juxtavascular (Vessel-Adjacent)</option>
          <option value="central">Central / Perihilar</option>
          <option value="juxtapleural">Juxtapleural</option>
          <option value="peripheral">Peripheral Parenchyma</option>
        </select>
        <label>CT Slice Thickness (mm)</label>
        <input type="number" step="0.25" name="slice_thickness_mm" value="1.25" />
        <label>Optional Online 3D Mask URL (.nii.gz / .npz)</label>
        <input type="text" name="mask_url" placeholder="https://.../nodule_mask.nii.gz" />
        <button type="submit">Run 3D Baseline Models</button>
      </form>
    </div>

    <div>
      <div class="card" style="margin-bottom: 20px;">
        <h2>2. Baseline Model Outputs — P(Missed | CT, Mask)</h2>
        <div class="metrics-grid">
          <div class="metric-box">
            <div>Dual-Scale 3D CNN</div>
            <div class="val" id="prob3d">--</div>
          </div>
          <div class="metric-box">
            <div>2.5D Multi-View CNN</div>
            <div class="val" id="prob25d">--</div>
          </div>
          <div class="metric-box">
            <div>3D Radiomics Baseline</div>
            <div class="val" id="probRad">--</div>
          </div>
        </div>

        <h2>3. Multi-Scale 3D Crops, Segmentation Mask & 3D Grad-CAM</h2>
        <div class="views-grid">
          <div class="view-card"><img id="imgLocal" alt="Local"/><p>Local 3D Crop (Axial 32x32)</p></div>
          <div class="view-card"><img id="imgMask" alt="Mask"/><p>3D Mask Overlay (Green)</p></div>
          <div class="view-card"><img id="imgContext" alt="Context"/><p>Context 3D Crop (64mm -> 32)</p></div>
          <div class="view-card"><img id="imgMip" alt="MIP"/><p>2.5D Slab Axial MIP</p></div>
          <div class="view-card"><img id="imgCamAx" alt="GradCAM Axial"/><p>3D Grad-CAM Saliency (Axial)</p></div>
          <div class="view-card"><img id="imgCamCor" alt="GradCAM Coronal"/><p>3D Grad-CAM Saliency (Coronal)</p></div>
        </div>

        <h2>4. Extracted 3D Radiomics & Saliency Attribution</h2>
        <div id="saliencyInfo" style="font-size: 13px; color: #38bdf8; margin-bottom: 12px;"></div>
        <table id="radTable">
          <thead><tr><th>3D Feature Name</th><th>Value</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    async function runAnalysis(formData) {
      const res = await fetch('/api/analyze-preset', { method: 'POST', body: formData });
      const data = await res.json();
      document.getElementById('prob3d').textContent = data.predictions.dual_scale_3d_cnn_prob_missed.toFixed(3);
      document.getElementById('prob25d').textContent = data.predictions.multiview_25d_prob_missed.toFixed(3);
      document.getElementById('probRad').textContent = data.predictions.radiomics_3d_prob_missed.toFixed(3);

      document.getElementById('imgLocal').src = data.images.local_axial;
      document.getElementById('imgMask').src = data.images.local_mask_overlay;
      document.getElementById('imgContext').src = data.images.context_axial;
      document.getElementById('imgMip').src = data.images.mip_axial;
      document.getElementById('imgCamAx').src = data.images.gradcam_axial;
      document.getElementById('imgCamCor').src = data.images.gradcam_coronal;

      const sal = data.saliency_summary;
      document.getElementById('saliencyInfo').textContent =
        `Dominant 3D Saliency Region: ${sal.dominant_focus_region} ` +
        `(Core: ${sal.core_attention_mean}, Margin: ${sal.border_attention_mean}, Extrinsic Context: ${sal.extrinsic_context_attention_mean})`;

      const tbody = document.querySelector('#radTable tbody');
      tbody.innerHTML = '';
      for (const [k, v] of Object.entries(data.radiomics_features)) {
        const tr = document.createElement('tr');
        tr.innerHTML = `<td>${k}</td><td>${v}</td>`;
        tbody.appendChild(tr);
      }
    }

    document.getElementById('presetForm').addEventListener('submit', (e) => {
      e.preventDefault();
      runAnalysis(new FormData(e.target));
    });

    // Run initial view on load
    runAnalysis(new FormData(document.getElementById('presetForm')));
  </script>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the local 3D CT Nodule Baseline web UI.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
