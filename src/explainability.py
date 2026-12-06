"""Explainability (3D Grad-CAM / Saliency) and Right-vs-Wrong Case Analysis.

Answers the final project requirement:
'The final project should show how well the model separates missed from detected nodules
and what can be learned from the cases it gets right and wrong.'
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.dataset import MissedNoduleDataset, NoduleManifestRecord
from src.evaluate import compute_auprc, compute_auroc, compute_pr_curve, compute_roc_curve
from src.models import DualScale3DCNN
from src.preprocessing import NoduleSampleCrops


@dataclass
class SaliencySummary:
    """Summary of where a 3D saliency map concentrates its attention around a nodule."""

    nodule_id: str
    core_attention_mean: float
    border_attention_mean: float
    extrinsic_context_attention_mean: float
    dominant_focus_region: str  # "intrinsic_nodule_core", "nodule_margin", or "extrinsic_vascular_or_pleural_context"


@dataclass
class CaseAnalysisReport:
    """Structured analysis of True Positives, False Negatives, False Positives, and True Negatives."""

    threshold: float
    category_counts: dict[str, int]
    category_trait_profiles: dict[str, dict[str, Any]]
    notable_cases: dict[str, list[dict[str, Any]]]
    saliency_summaries: list[dict[str, Any]]
    clinical_findings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_3d_saliency_map(
    model: DualScale3DCNN,
    crops: NoduleSampleCrops,
    nodule_id: str = "sample",
) -> tuple[np.ndarray, SaliencySummary]:
    """Compute a 32x32x32 3D saliency map and quantify intrinsic vs. extrinsic focus."""
    cam_3d = model.compute_3d_cam(
        crops.local_crop,
        crops.context_crop,
        crops.rel_coords_zyx,
        local_mask=crops.local_mask,
        context_mask=crops.context_mask,
    )
    dz, dy, dx = cam_3d.shape
    cz, cy, cx = dz / 2.0, dy / 2.0, dx / 2.0
    zz, yy, xx = np.ogrid[:dz, :dy, :dx]
    dist = np.sqrt((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2)

    core_mean = float(np.mean(cam_3d[dist <= 4.5]))
    border_mean = float(np.mean(cam_3d[(dist > 4.5) & (dist <= 8.0)]))
    extrinsic_mean = float(np.mean(cam_3d[dist > 8.0]))

    scores = {
        "intrinsic_nodule_core": core_mean,
        "nodule_margin": border_mean,
        "extrinsic_vascular_or_pleural_context": extrinsic_mean,
    }
    dominant = max(scores.items(), key=lambda kv: kv[1])[0]

    summary = SaliencySummary(
        nodule_id=nodule_id,
        core_attention_mean=round(core_mean, 4),
        border_attention_mean=round(border_mean, 4),
        extrinsic_context_attention_mean=round(extrinsic_mean, 4),
        dominant_focus_region=dominant,
    )
    return cam_3d, summary


def analyze_predictions_and_cases(
    records: list[NoduleManifestRecord],
    probs: np.ndarray,
    threshold: float = 0.5,
    dataset: MissedNoduleDataset | None = None,
    model: DualScale3DCNN | None = None,
    max_saliency_cases: int = 8,
) -> CaseAnalysisReport:
    """Categorize right and wrong model predictions and synthesize clinical insights.

    Categories:
      - TP (True Positive - Missed Nodule Correctly Flagged as Missed):
        Reveals image-based perceptual risk factors (small diameter, ground-glass density,
        juxtavascular/hilar camouflage).
      - FN (False Negative - Missed Nodule Predicted as Easily Detectable):
        Large, high-contrast solid nodules that were missed in clinical practice despite
        being visually conspicuous -> points to non-image factors (e.g., satisfaction of
        search, reader fatigue, or incomplete viewing).
      - FP (False Positive - Detected Nodule Predicted as Likely to Be Missed):
        Subtle, low-contrast, or vessel-adjacent nodules that the reading radiologist
        successfully detected despite high visual difficulty.
      - TN (True Negative - Detected Nodule Correctly Predicted as Detected):
        Conspicuous nodules with clear margins and high contrast.
    """
    p = np.asarray(probs, dtype=np.float64).ravel()
    buckets: dict[str, list[tuple[NoduleManifestRecord, float]]] = {
        "TP_missed_correctly_flagged": [],
        "FN_missed_predicted_as_detected": [],
        "FP_detected_predicted_as_missed": [],
        "TN_detected_correctly_flagged": [],
    }

    for rec, prob in zip(records, p):
        pred = 1 if prob >= threshold else 0
        if rec.label == 1 and pred == 1:
            buckets["TP_missed_correctly_flagged"].append((rec, float(prob)))
        elif rec.label == 1 and pred == 0:
            buckets["FN_missed_predicted_as_detected"].append((rec, float(prob)))
        elif rec.label == 0 and pred == 1:
            buckets["FP_detected_predicted_as_missed"].append((rec, float(prob)))
        else:
            buckets["TN_detected_correctly_flagged"].append((rec, float(prob)))

    category_counts = {k: len(v) for k, v in buckets.items()}
    category_profiles: dict[str, dict[str, Any]] = {}
    notable_cases: dict[str, list[dict[str, Any]]] = {}

    for cat_name, items in buckets.items():
        if not items:
            category_profiles[cat_name] = {"count": 0}
            notable_cases[cat_name] = []
            continue

        diameters = [r.diameter_mm for r, _ in items]
        subsolid_frac = np.mean(
            [1.0 if r.attenuation_type in ("ground_glass", "part_solid") else 0.0 for r, _ in items]
        )
        camouflaged_frac = np.mean(
            [1.0 if r.location_zone in ("juxtavascular", "central") else 0.0 for r, _ in items]
        )
        thick_slice_frac = np.mean([1.0 if r.slice_thickness_mm > 1.5 else 0.0 for r, _ in items])

        category_profiles[cat_name] = {
            "count": len(items),
            "mean_predicted_missed_prob": round(float(np.mean([pr for _, pr in items])), 4),
            "mean_diameter_mm": round(float(np.mean(diameters)), 2),
            "subsolid_or_ggo_fraction": round(float(subsolid_frac), 3),
            "juxtavascular_or_central_fraction": round(float(camouflaged_frac), 3),
            "thick_slice_fraction": round(float(thick_slice_frac), 3),
        }

        # Sort to surface the most extreme/informative examples per category
        reverse_sort = cat_name in (
            "TP_missed_correctly_flagged",
            "FP_detected_predicted_as_missed",
        )
        sorted_items = sorted(items, key=lambda pair: pair[1], reverse=reverse_sort)[:3]
        notable_cases[cat_name] = [
            {
                "nodule_id": r.nodule_id,
                "patient_id": r.patient_id,
                "true_label": r.label,
                "predicted_missed_prob": round(pr, 4),
                "diameter_mm": r.diameter_mm,
                "attenuation_type": r.attenuation_type,
                "location_zone": r.location_zone,
                "slice_thickness_mm": r.slice_thickness_mm,
                "clinical_note": r.clinical_note,
            }
            for r, pr in sorted_items
        ]

    saliency_summaries: list[dict[str, Any]] = []
    if dataset is not None and model is not None:
        n_sal = min(len(dataset), max_saliency_cases)
        for idx in range(n_sal):
            crops, _, rec = dataset.get_sample(idx)
            _, sal_summary = compute_3d_saliency_map(model, crops, nodule_id=rec.nodule_id)
            saliency_summaries.append(asdict(sal_summary))

    findings: list[str] = []
    tp_prof = category_profiles.get("TP_missed_correctly_flagged", {})
    tn_prof = category_profiles.get("TN_detected_correctly_flagged", {})
    fn_prof = category_profiles.get("FN_missed_predicted_as_detected", {})
    fp_prof = category_profiles.get("FP_detected_predicted_as_missed", {})

    if tp_prof.get("count", 0) > 0 and tn_prof.get("count", 0) > 0:
        findings.append(
            f"True Positives (correctly identified missed nodules) averaged {tp_prof['mean_diameter_mm']} mm "
            f"with {tp_prof['subsolid_or_ggo_fraction']*100:.0f}% subsolid/ground-glass attenuation and "
            f"{tp_prof['juxtavascular_or_central_fraction']*100:.0f}% juxtavascular/central location, "
            f"compared to {tn_prof['mean_diameter_mm']} mm and "
            f"{tn_prof['subsolid_or_ggo_fraction']*100:.0f}% subsolid among True Negatives (correctly identified detected nodules)."
        )
    if fn_prof.get("count", 0) > 0:
        findings.append(
            f"False Negatives ({fn_prof['count']} cases: missed clinically but predicted as easily detectable by the model) "
            f"had a larger mean diameter ({fn_prof['mean_diameter_mm']} mm), indicating misses likely driven by "
            f"non-image clinical factors such as 'satisfaction of search' or reader fatigue rather than visual obscurity."
        )
    if fp_prof.get("count", 0) > 0:
        findings.append(
            f"False Positives ({fp_prof['count']} cases: detected clinically but flagged as high-risk for being missed) "
            f"averaged {fp_prof['mean_diameter_mm']} mm with {fp_prof['juxtavascular_or_central_fraction']*100:.0f}% "
            f"vascular/central crowding, representing visually subtle nodules successfully caught by an attentive reader."
        )

    return CaseAnalysisReport(
        threshold=round(threshold, 4),
        category_counts=category_counts,
        category_trait_profiles=category_profiles,
        notable_cases=notable_cases,
        saliency_summaries=saliency_summaries,
        clinical_findings=findings,
    )


def save_separation_svg(
    labels: np.ndarray,
    probs: np.ndarray,
    output_path: str | Path,
    title: str = "Missed vs. Detected Lung Nodule Separation",
) -> Path:
    """Render a dependency-free SVG diagnostic figure with ROC, PR, and Probability Separation."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    y = np.asarray(labels, dtype=np.int64).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()

    fpr, tpr, _ = compute_roc_curve(y, p)
    rec, prec, _ = compute_pr_curve(y, p)
    auroc = compute_auroc(y, p)
    auprc = compute_auprc(y, p)

    def _to_polyline(xs: np.ndarray, ys: np.ndarray, x0: float, y0: float, w: float, h: float) -> str:
        pts = [f"{x0 + float(x) * w:.1f},{y0 + (1.0 - float(yv)) * h:.1f}" for x, yv in zip(xs, ys)]
        return " ".join(pts)

    roc_pts = _to_polyline(fpr, tpr, 55, 60, 210, 190)
    pr_pts = _to_polyline(rec, prec, 335, 60, 210, 190)

    # Histogram bins for probability separation
    bins = np.linspace(0.0, 1.0, 11)
    pos_hist, _ = np.histogram(p[y == 1], bins=bins)
    neg_hist, _ = np.histogram(p[y == 0], bins=bins)
    max_count = max(int(np.max(pos_hist)) if len(pos_hist) else 1, int(np.max(neg_hist)) if len(neg_hist) else 1, 1)

    bars_svg = []
    hx0, hy0, hw, hh = 615.0, 60.0, 230.0, 190.0
    bin_w = hw / 10.0
    for b_idx in range(10):
        bx = hx0 + b_idx * bin_w
        nh = (neg_hist[b_idx] / max_count) * hh
        ph = (pos_hist[b_idx] / max_count) * hh
        bars_svg.append(
            f'<rect x="{bx + 1:.1f}" y="{hy0 + hh - nh:.1f}" width="{bin_w * 0.45:.1f}" '
            f'height="{nh:.1f}" fill="#2563eb" opacity="0.75" />'
        )
        bars_svg.append(
            f'<rect x="{bx + bin_w * 0.48:.1f}" y="{hy0 + hh - ph:.1f}" width="{bin_w * 0.45:.1f}" '
            f'height="{ph:.1f}" fill="#dc2626" opacity="0.75" />'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="880" height="310" viewBox="0 0 880 310">
  <rect width="880" height="310" fill="#ffffff" />
  <text x="440" y="28" text-anchor="middle" font-family="Arial, sans-serif" font-size="16" font-weight="bold" fill="#111827">{title}</text>

  <!-- Panel 1: ROC Curve -->
  <rect x="55" y="60" width="210" height="190" fill="#f9fafb" stroke="#d1d5db" />
  <line x1="55" y1="250" x2="265" y2="60" stroke="#9ca3af" stroke-dasharray="4,4" />
  <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{roc_pts}" />
  <text x="160" y="50" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" font-weight="bold" fill="#1f2937">ROC Curve (AUROC = {auroc:.3f})</text>
  <text x="160" y="275" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#4b5563">False Positive Rate (1 - Specificity)</text>
  <text x="22" y="155" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#4b5563" transform="rotate(-90 22,155)">True Positive Rate</text>

  <!-- Panel 2: PR Curve -->
  <rect x="335" y="60" width="210" height="190" fill="#f9fafb" stroke="#d1d5db" />
  <polyline fill="none" stroke="#059669" stroke-width="2.5" points="{pr_pts}" />
  <text x="440" y="50" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" font-weight="bold" fill="#1f2937">PR Curve (AUPRC = {auprc:.3f})</text>
  <text x="440" y="275" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#4b5563">Recall (Sensitivity)</text>
  <text x="305" y="155" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#4b5563" transform="rotate(-90 305,155)">Precision (PPV)</text>

  <!-- Panel 3: Probability Separation Histogram -->
  <rect x="615" y="60" width="230" height="190" fill="#f9fafb" stroke="#d1d5db" />
  {"".join(bars_svg)}
  <text x="730" y="50" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" font-weight="bold" fill="#1f2937">Predicted P(Missed) Separation</text>
  <text x="730" y="275" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#4b5563">Predicted Probability (Blue=Detected, Red=Missed)</text>
</svg>
"""
    out.write_text(svg, encoding="utf-8")
    return out
