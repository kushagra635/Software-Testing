"""Case-level right/wrong review summaries and probability-separation SVGs."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def summarize_error_cases(case_predictions):
    """Summarize TP/FN/FP/TN counts and selected measured traits by model."""
    import pandas as pd

    required = {"model", "case_category", "mean_probability_missed"}
    if not required.issubset(case_predictions.columns):
        raise ValueError(
            f"Case table missing columns: {sorted(required - set(case_predictions.columns))}"
        )

    trait_columns = [
        name
        for name in (
            "roi_equivalent_diameter_mm",
            "bl_firstorder_Mean",
            "bl_ngtdm_Contrast",
        )
        if name in case_predictions
    ]
    rows: list[dict] = []
    for (model_name, category), group in case_predictions.groupby(
        ["model", "case_category"], sort=True, dropna=False
    ):
        row = {
            "model": model_name,
            "case_category": category,
            "n_nodules": int(len(group)),
            "mean_probability_missed": float(group["mean_probability_missed"].mean()),
        }
        for trait in trait_columns:
            row[f"median_{trait}"] = float(pd.to_numeric(group[trait], errors="coerce").median())
        if "mask_decision" in group:
            row["edited_mask_fraction"] = float(group["mask_decision"].eq("edit").mean())
        rows.append(row)

    categories = [
        "TP_missed_correctly_flagged",
        "FN_missed_predicted_reported",
        "FP_reported_predicted_missed",
        "TN_reported_correctly_flagged",
    ]
    models = sorted(case_predictions["model"].unique())
    index = {(row["model"], row["case_category"]): row for row in rows}
    for model_name in models:
        for category in categories:
            if (model_name, category) not in index:
                empty = {
                    "model": model_name,
                    "case_category": category,
                    "n_nodules": 0,
                    "mean_probability_missed": float("nan"),
                }
                for trait in trait_columns:
                    empty[f"median_{trait}"] = float("nan")
                if "mask_decision" in case_predictions:
                    empty["edited_mask_fraction"] = float("nan")
                rows.append(empty)
    return pd.DataFrame(rows).sort_values(["model", "case_category"]).reset_index(drop=True)


def _roc_points(labels: np.ndarray, probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-probabilities, kind="mergesort")
    y = labels[order]
    p = probabilities[order]
    positive = int(np.sum(y == 1))
    negative = int(np.sum(y == 0))
    if not positive or not negative:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])

    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    tie_end = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    tpr = np.r_[0.0, tp[tie_end] / positive]
    fpr = np.r_[0.0, fp[tie_end] / negative]
    return fpr.astype(np.float64), tpr.astype(np.float64)


def _pr_points(labels: np.ndarray, probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-probabilities, kind="mergesort")
    y = labels[order]
    p = probabilities[order]
    positive = int(np.sum(y == 1))
    if not positive:
        return np.array([0.0, 1.0]), np.array([0.0, 0.0])

    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    tie_end = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    recall = np.r_[0.0, tp[tie_end] / positive]
    precision = np.r_[1.0, tp[tie_end] / np.maximum(tp[tie_end] + fp[tie_end], 1)]
    return recall.astype(np.float64), precision.astype(np.float64)


def _polyline(
    x_values: np.ndarray, y_values: np.ndarray, x: float, y: float, w: float, h: float
) -> str:
    points = [
        f"{x + float(xv) * w:.1f},{y + (1.0 - float(yv)) * h:.1f}"
        for xv, yv in zip(x_values, y_values, strict=True)
    ]
    return " ".join(points)


def save_separation_svg(
    labels: np.ndarray,
    probabilities: np.ndarray,
    output_path: str | Path,
    title: str = "Missed vs reported baseline nodule separation",
) -> Path:
    """Write ROC, precision-recall, and class-probability distribution panels as SVG."""
    from src.evaluate import binary_metrics

    y = np.asarray(labels, dtype=np.int64).ravel()
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    if len(y) != len(p) or not len(y) or not np.isfinite(p).all():
        raise ValueError("Need matching non-empty labels and finite probabilities")

    fpr, tpr = _roc_points(y, p)
    recall, precision = _pr_points(y, p)
    metrics = binary_metrics(y, p)
    roc_line = _polyline(fpr, tpr, 55, 66, 215, 180)
    pr_line = _polyline(recall, precision, 340, 66, 215, 180)

    bins = np.linspace(0.0, 1.0, 11)
    missed_counts, _ = np.histogram(p[y == 1], bins=bins)
    reported_counts, _ = np.histogram(p[y == 0], bins=bins)
    max_count = max(int(max(missed_counts.max(initial=0), reported_counts.max(initial=0))), 1)
    x0, y0, width, height = 625.0, 66.0, 230.0, 180.0
    bar_width = width / 10.0
    bars: list[str] = []
    for index in range(10):
        left = x0 + index * bar_width
        reported_height = reported_counts[index] / max_count * height
        missed_height = missed_counts[index] / max_count * height
        bars.append(
            f'<rect x="{left + 1:.1f}" y="{y0 + height - reported_height:.1f}" '
            f'width="{bar_width * 0.43:.1f}" height="{reported_height:.1f}" fill="#2563eb"/>'
        )
        bars.append(
            f'<rect x="{left + bar_width * 0.5:.1f}" y="{y0 + height - missed_height:.1f}" '
            f'width="{bar_width * 0.43:.1f}" height="{missed_height:.1f}" fill="#dc2626"/>'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="900" height="300" viewBox="0 0 900 300">
<rect width="900" height="300" fill="white"/>
<text x="450" y="27" text-anchor="middle" font-family="Arial" font-size="16" font-weight="bold">{title}</text>
<rect x="55" y="66" width="215" height="180" fill="#f8fafc" stroke="#cbd5e1"/>
<line x1="55" y1="246" x2="270" y2="66" stroke="#94a3b8" stroke-dasharray="4,4"/>
<polyline points="{roc_line}" fill="none" stroke="#2563eb" stroke-width="2.5"/>
<text x="162" y="54" text-anchor="middle" font-family="Arial" font-size="12">ROC (AUC {metrics["auroc"]:.3f})</text>
<text x="162" y="267" text-anchor="middle" font-family="Arial" font-size="10">False-positive rate</text>
<rect x="340" y="66" width="215" height="180" fill="#f8fafc" stroke="#cbd5e1"/>
<polyline points="{pr_line}" fill="none" stroke="#059669" stroke-width="2.5"/>
<text x="447" y="54" text-anchor="middle" font-family="Arial" font-size="12">PR (AP {metrics["average_precision"]:.3f})</text>
<text x="447" y="267" text-anchor="middle" font-family="Arial" font-size="10">Recall</text>
<rect x="625" y="66" width="230" height="180" fill="#f8fafc" stroke="#cbd5e1"/>
{"".join(bars)}
<text x="740" y="54" text-anchor="middle" font-family="Arial" font-size="12">Mean OOF P(missed)</text>
<text x="740" y="267" text-anchor="middle" font-family="Arial" font-size="10">Blue: reported; red: missed</text>
</svg>'''
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(svg, encoding="utf-8")
    return output
