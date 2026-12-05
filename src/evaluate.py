"""Evaluation metrics, patient-level bootstrap confidence intervals, and subgroup analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from src.dataset import NoduleManifestRecord


@dataclass
class EvaluationReport:
    """Complete evaluation summary including overall metrics, 95% CIs, and subgroup breakdowns."""

    overall: dict[str, float | int]
    bootstrap_95ci: dict[str, tuple[float, float]]
    subgroups: dict[str, dict[str, dict[str, float | int]]]
    roc_curve: dict[str, list[float]]
    pr_curve: dict[str, list[float]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_roc_curve(labels: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute False Positive Rate (FPR), True Positive Rate (TPR), and thresholds."""
    y = np.asarray(labels, dtype=np.int64).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()

    thresholds = np.unique(np.concatenate([[1.0 + 1e-6], np.sort(p)[::-1], [-1e-6]]))
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0])

    tpr_list = []
    fpr_list = []
    for thr in thresholds:
        pred = p >= thr
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        tpr_list.append(tp / n_pos)
        fpr_list.append(fp / n_neg)

    return np.array(fpr_list), np.array(tpr_list), thresholds


def compute_auroc(labels: np.ndarray, probs: np.ndarray) -> float:
    """Compute Area Under the Receiver Operating Characteristic curve (AUROC)."""
    y = np.asarray(labels, dtype=np.int64).ravel()
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, _ = compute_roc_curve(y, probs)
    order = np.argsort(fpr)
    return float(np.trapezoid(tpr[order], fpr[order]))


def compute_pr_curve(labels: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Recall, Precision, and thresholds."""
    y = np.asarray(labels, dtype=np.int64).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0])

    thresholds = np.unique(np.sort(p)[::-1])
    recalls = [0.0]
    precisions = [1.0]

    for thr in thresholds:
        pred = p >= thr
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        recalls.append(tp / n_pos)
        precisions.append(tp / max(tp + fp, 1))

    return np.array(recalls), np.array(precisions), thresholds


def compute_auprc(labels: np.ndarray, probs: np.ndarray) -> float:
    """Compute Area Under the Precision-Recall Curve (AUPRC)."""
    y = np.asarray(labels, dtype=np.int64).ravel()
    if int(np.sum(y == 1)) == 0:
        return 0.0
    recalls, precisions, _ = compute_pr_curve(y, probs)
    order = np.argsort(recalls)
    return float(np.trapezoid(precisions[order], recalls[order]))


def find_optimal_threshold(
    labels: np.ndarray,
    probs: np.ndarray,
    method: Literal["youden", "target_sensitivity"] = "youden",
    target_sensitivity: float = 0.80,
) -> float:
    """Select an operating decision threshold using Youden's J statistic or target sensitivity."""
    fpr, tpr, thresholds = compute_roc_curve(labels, probs)
    valid = (thresholds >= 0.0) & (thresholds <= 1.0)
    if not np.any(valid):
        return 0.5
    fpr_v, tpr_v, thr_v = fpr[valid], tpr[valid], thresholds[valid]

    if method == "target_sensitivity":
        idx = int(np.argmin(np.abs(tpr_v - target_sensitivity)))
        return float(thr_v[idx])

    youden_j = tpr_v - fpr_v
    best_idx = int(np.argmax(youden_j))
    return float(thr_v[best_idx])


def compute_binary_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float | int]:
    """Compute discrimination and classification metrics for missed (1) vs. detected (0) nodules."""
    y = np.asarray(labels, dtype=np.int64).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()

    if len(y) == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    thr = find_optimal_threshold(y, p) if threshold is None else float(threshold)
    preds = (p >= thr).astype(np.int64)

    tp = int(np.sum((preds == 1) & (y == 1)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    fp = int(np.sum((preds == 1) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))

    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    f1 = 2.0 * ppv * sensitivity / max(ppv + sensitivity, 1e-8)
    accuracy = (tp + tn) / max(len(y), 1)

    auroc = compute_auroc(y, p)
    auprc = compute_auprc(y, p)

    pos_probs = p[y == 1]
    neg_probs = p[y == 0]
    mean_pos = float(np.mean(pos_probs)) if len(pos_probs) > 0 else 0.0
    mean_neg = float(np.mean(neg_probs)) if len(neg_probs) > 0 else 0.0

    return {
        "n_samples": len(y),
        "n_missed": int(np.sum(y == 1)),
        "n_detected": int(np.sum(y == 0)),
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "threshold": round(thr, 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "ppv": round(float(ppv), 4),
        "npv": round(float(npv), 4),
        "f1": round(float(f1), 4),
        "accuracy": round(float(accuracy), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "mean_prob_missed": round(mean_pos, 4),
        "mean_prob_detected": round(mean_neg, 4),
        "separation_gap": round(mean_pos - mean_neg, 4),
    }


def bootstrap_patient_ci(
    records: list[NoduleManifestRecord],
    probs: np.ndarray,
    n_bootstraps: int = 200,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Compute patient-level bootstrapped 95% confidence intervals for AUROC and AUPRC."""
    rng = np.random.default_rng(seed)
    patient_to_indices: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        patient_to_indices.setdefault(rec.patient_id, []).append(idx)

    unique_pids = list(patient_to_indices.keys())
    labels = np.array([r.label for r in records], dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64).ravel()

    aurocs: list[float] = []
    auprcs: list[float] = []

    for _ in range(n_bootstraps):
        sampled_pids = rng.choice(unique_pids, size=len(unique_pids), replace=True)
        boot_idx = [i for pid in sampled_pids for i in patient_to_indices[pid]]
        y_b = labels[boot_idx]
        p_b = p[boot_idx]
        if len(np.unique(y_b)) < 2:
            continue
        aurocs.append(compute_auroc(y_b, p_b))
        auprcs.append(compute_auprc(y_b, p_b))

    if not aurocs:
        base_auroc = compute_auroc(labels, p)
        base_auprc = compute_auprc(labels, p)
        return {
            "auroc_95ci": (round(base_auroc, 4), round(base_auroc, 4)),
            "auprc_95ci": (round(base_auprc, 4), round(base_auprc, 4)),
        }

    return {
        "auroc_95ci": (
            round(float(np.percentile(aurocs, 2.5)), 4),
            round(float(np.percentile(aurocs, 97.5)), 4),
        ),
        "auprc_95ci": (
            round(float(np.percentile(auprcs, 2.5)), 4),
            round(float(np.percentile(auprcs, 97.5)), 4),
        ),
    }


def evaluate_predictions(
    records: list[NoduleManifestRecord],
    probs: np.ndarray,
    threshold: float | None = None,
    n_bootstraps: int = 200,
    seed: int = 42,
) -> EvaluationReport:
    """Evaluate model predictions overall and across radiological subgroups."""
    labels = np.array([r.label for r in records], dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64).ravel()

    overall = compute_binary_metrics(labels, p, threshold=threshold)
    chosen_thr = float(overall["threshold"])
    cis = bootstrap_patient_ci(records, p, n_bootstraps=n_bootstraps, seed=seed)

    subgroup_axes = {
        "by_size": [r.size_group for r in records],
        "by_attenuation": [r.attenuation_type for r in records],
        "by_location": [r.location_zone for r in records],
        "by_slice_thickness": [r.slice_thickness_group for r in records],
    }

    subgroups_result: dict[str, dict[str, dict[str, float | int]]] = {}
    for axis_name, group_labels in subgroup_axes.items():
        axis_dict: dict[str, dict[str, float | int]] = {}
        for g_val in sorted(set(group_labels)):
            mask = np.array([g == g_val for g in group_labels], dtype=bool)
            if int(np.sum(mask)) == 0:
                continue
            axis_dict[g_val] = compute_binary_metrics(
                labels[mask], p[mask], threshold=chosen_thr
            )
        subgroups_result[axis_name] = axis_dict

    fpr, tpr, _ = compute_roc_curve(labels, p)
    rec, prec, _ = compute_pr_curve(labels, p)

    return EvaluationReport(
        overall=overall,
        bootstrap_95ci=cis,
        subgroups=subgroups_result,
        roc_curve={"fpr": [round(float(x), 4) for x in fpr], "tpr": [round(float(x), 4) for x in tpr]},
        pr_curve={
            "recall": [round(float(x), 4) for x in rec],
            "precision": [round(float(x), 4) for x in prec],
        },
    )
