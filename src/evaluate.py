"""Participant-grouped nested evaluation for the reviewed-baseline nodule cohort."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.dataset import BASELINE_GROUP_LABELS
from src.models import build_model_inputs, make_logistic_pipeline

DEFAULT_C_VALUES = (0.001, 0.01, 0.1, 1.0)
DEFAULT_OUTER_FOLDS = 5
DEFAULT_INNER_FOLDS = 3
DEFAULT_REPEATS = 10
DEFAULT_BOOTSTRAPS = 1000
DEFAULT_SEED = 2026
DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class EvaluationResult:
    """Artifacts returned by the grouped nested-CV evaluator."""

    performance: object
    outer_fold_metrics: object
    model_settings: object
    out_of_fold_predictions: object
    case_predictions: object


def binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, float | int]:
    """Calculate rank, threshold, and calibration metrics without fitting a model."""
    y = np.asarray(labels, dtype=np.int64).ravel()
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    if len(y) == 0 or y.shape != p.shape:
        raise ValueError("labels and probabilities must be non-empty arrays of equal length")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
        raise ValueError("labels must be binary and probabilities finite")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probabilities must lie in [0, 1]")

    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    if positives == 0 or negatives == 0:
        auc = float("nan")
    else:
        positive_scores = p[y == 1]
        negative_scores = p[y == 0]
        pairwise = positive_scores[:, None] - negative_scores[None, :]
        auc = float((np.sum(pairwise > 0) + 0.5 * np.sum(pairwise == 0)) / pairwise.size)

    if positives:
        order = np.argsort(-p, kind="mergesort")
        sorted_y = y[order]
        sorted_scores = p[order]
        cumulative_tp = np.cumsum(sorted_y == 1)
        cumulative_fp = np.cumsum(sorted_y == 0)
        tie_end = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(sorted_scores) - 1]
        precision_at_threshold = cumulative_tp[tie_end] / np.maximum(
            cumulative_tp[tie_end] + cumulative_fp[tie_end], 1
        )
        recall_gain = np.diff(np.r_[0.0, cumulative_tp[tie_end] / positives])
        average_precision = float(np.sum(recall_gain * precision_at_threshold))
    else:
        average_precision = 0.0

    predicted = p >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    tn = int(np.sum(~predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    f1 = 2.0 * ppv * sensitivity / max(ppv + sensitivity, 1e-12)

    return {
        "n": len(y),
        "missed_n": positives,
        "reported_n": negatives,
        "prevalence": positives / len(y),
        "auroc": auc,
        "average_precision": average_precision,
        "threshold": float(threshold),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "f1": f1,
        "balanced_accuracy": 0.5 * (sensitivity + specificity),
        "brier": float(np.mean((p - y) ** 2)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _participant_folds(
    labels: np.ndarray,
    participant_ids: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create stratified grouped folds and fail on participant leakage or empty classes."""
    try:
        from sklearn.model_selection import StratifiedGroupKFold
    except ImportError as exc:
        raise RuntimeError("Grouped evaluation requires scikit-learn") from exc

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(labels)), labels, participant_ids))
    for train_index, test_index in folds:
        if set(participant_ids[train_index]) & set(participant_ids[test_index]):
            raise RuntimeError("Participant leakage detected in a CV split")
        if len(np.unique(labels[train_index])) != 2 or len(np.unique(labels[test_index])) != 2:
            raise ValueError(
                f"A {n_splits}-fold participant split lacks one outcome class; "
                "reduce the fold count or confirm the cohort"
            )
    return folds


def _fold_auc(
    labels: np.ndarray,
    test_indices: list[np.ndarray],
    fold_probabilities: list[np.ndarray],
    sample_weights: np.ndarray | None = None,
) -> float:
    """Mean test-fold AUROC, ranking only within each fitted fold model."""
    auc_values: list[float] = []
    for indices, probabilities in zip(test_indices, fold_probabilities, strict=True):
        weights = None if sample_weights is None else sample_weights[indices]
        included = np.ones(len(indices), dtype=bool) if weights is None else weights > 0
        if len(np.unique(labels[indices][included])) < 2:
            continue
        from sklearn.metrics import roc_auc_score

        auc_values.append(
            float(
                roc_auc_score(
                    labels[indices],
                    probabilities,
                    sample_weight=weights,
                )
            )
        )
    return float(np.mean(auc_values)) if auc_values else float("nan")


def _participant_bootstrap_auc(
    labels: np.ndarray,
    participant_ids: np.ndarray,
    test_indices: list[np.ndarray],
    fold_probabilities: dict[str, list[np.ndarray]],
    n_bootstraps: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Paired participant-cluster bootstrap intervals over fixed OOF predictions."""
    unique_participants, participant_index = np.unique(participant_ids, return_inverse=True)
    rng = np.random.default_rng(seed)
    values = {name: np.full(n_bootstraps, np.nan, dtype=np.float64) for name in fold_probabilities}

    for bootstrap_index in range(n_bootstraps):
        counts = np.bincount(
            rng.integers(0, len(unique_participants), size=len(unique_participants)),
            minlength=len(unique_participants),
        )
        weights = counts[participant_index]
        for name, probabilities in fold_probabilities.items():
            values[name][bootstrap_index] = _fold_auc(
                labels, test_indices, probabilities, sample_weights=weights
            )
    return values


def run_nested_grouped_cv(
    frame,
    *,
    outer_folds: int = DEFAULT_OUTER_FOLDS,
    inner_folds: int = DEFAULT_INNER_FOLDS,
    repeats: int = DEFAULT_REPEATS,
    bootstrap_samples: int = DEFAULT_BOOTSTRAPS,
    c_values: tuple[float, ...] = DEFAULT_C_VALUES,
    threshold: float = DEFAULT_THRESHOLD,
    seed: int = DEFAULT_SEED,
) -> EvaluationResult:
    """Compare size, radiomics, and FMCIB models with participant-held-out nested CV.

    All split-dependent preprocessing and C selection stay inside the training
    participants. Every model uses identical outer and inner splits. The point
    estimate is the mean test-fold AUROC, not a pooled cross-fold ranking.
    """
    try:
        import pandas as pd
        from sklearn.model_selection import GridSearchCV
    except ImportError as exc:
        raise RuntimeError("Nested model evaluation requires pandas and scikit-learn") from exc

    if outer_folds < 2 or inner_folds < 2 or repeats < 1 or bootstrap_samples < 1:
        raise ValueError("Fold, repeat, and bootstrap counts must be positive (fold counts >= 2)")
    if not c_values or any(value <= 0 for value in c_values):
        raise ValueError("c_values must contain positive regularization strengths")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must lie strictly between 0 and 1")

    work = frame.reset_index(drop=True).copy()
    required = {"nodule_id", "participant_id", "group"}
    if not required.issubset(work.columns):
        raise ValueError(
            f"Evaluation frame missing columns: {sorted(required - set(work.columns))}"
        )
    if work["nodule_id"].duplicated().any():
        raise ValueError("The baseline evaluation frame must have one row per nodule")
    labels = work["group"].map(BASELINE_GROUP_LABELS)
    if labels.isna().any():
        raise ValueError("Unexpected baseline group label")
    labels_array = labels.to_numpy(dtype=np.int64)
    participant_ids = work["participant_id"].astype(str).to_numpy()
    if len(np.unique(labels_array)) != 2:
        raise ValueError("Both missed and reported baseline nodules are required")

    inputs = build_model_inputs(work)
    model_names = list(inputs)
    all_test_indices: list[np.ndarray] = []
    fold_probabilities = {name: [] for name in model_names}
    prediction_rows: list[dict] = []
    settings_rows: list[dict] = []
    fold_metric_rows: list[dict] = []

    for repeat in range(repeats):
        repeat_seed = seed + repeat
        outer = _participant_folds(labels_array, participant_ids, outer_folds, repeat_seed)
        per_model_repeat_probs = {name: [] for name in model_names}
        repeat_tests: list[np.ndarray] = []

        for fold_index, (train_indices, test_indices) in enumerate(outer):
            train_participants = participant_ids[train_indices]
            inner = _participant_folds(
                labels_array[train_indices],
                train_participants,
                inner_folds,
                repeat_seed * 100 + fold_index,
            )
            repeat_tests.append(test_indices)
            all_test_indices.append(test_indices)

            for model_name, (features, penalty, prune_correlations, protected) in inputs.items():
                search = GridSearchCV(
                    make_logistic_pipeline(
                        penalty,
                        c_values[-1],
                        seed=repeat_seed,
                        feature_names=tuple(features.columns),
                        correlation_prune=prune_correlations,
                        protected_features=protected,
                    ),
                    {"model__C": list(c_values)},
                    cv=inner,
                    scoring="neg_log_loss",
                    n_jobs=1,
                    error_score="raise",
                )
                train_features = features.iloc[train_indices]
                test_features = features.iloc[test_indices]
                search.fit(train_features, labels_array[train_indices])
                probability = search.predict_proba(test_features)[:, 1]
                per_model_repeat_probs[model_name].append(probability)
                fold_probabilities[model_name].append(probability)
                settings_rows.append(
                    {
                        "model": model_name,
                        "repeat": repeat,
                        "fold": fold_index,
                        "C": float(search.best_params_["model__C"]),
                        "training_nodules": len(train_indices),
                        "test_nodules": len(test_indices),
                        "test_missed": int(labels_array[test_indices].sum()),
                    }
                )
                for row_index, score in zip(test_indices, probability, strict=True):
                    prediction_rows.append(
                        {
                            "model": model_name,
                            "repeat": repeat,
                            "fold": fold_index,
                            "nodule_id": str(work.iloc[row_index]["nodule_id"]),
                            "participant_id": participant_ids[row_index],
                            "true_label": int(labels_array[row_index]),
                            "probability_missed": float(score),
                        }
                    )

        for model_name in model_names:
            repeat_auc = _fold_auc(
                labels_array,
                repeat_tests,
                per_model_repeat_probs[model_name],
            )
            fold_metric_rows.append(
                {"model": model_name, "repeat": repeat, "mean_test_fold_auroc": repeat_auc}
            )

    bootstrap_auc = _participant_bootstrap_auc(
        labels_array,
        participant_ids,
        all_test_indices,
        fold_probabilities,
        bootstrap_samples,
        seed,
    )
    predictions = pd.DataFrame(prediction_rows)
    case_predictions = _average_case_predictions(predictions, work, threshold)

    performance_rows: list[dict] = []
    fold_metrics = pd.DataFrame(fold_metric_rows)
    size_model = "Size (L2)"
    for model_name in model_names:
        model_folds = fold_probabilities[model_name]
        point_auc = _fold_auc(labels_array, all_test_indices, model_folds)
        boot = bootstrap_auc[model_name]
        valid_boot = boot[np.isfinite(boot)]
        ci_low, ci_high = (
            np.quantile(valid_boot, [0.025, 0.975])
            if len(valid_boot)
            else (float("nan"), float("nan"))
        )
        case_rows = case_predictions.loc[case_predictions["model"].eq(model_name)]
        case_metrics = binary_metrics(
            case_rows["true_label"].to_numpy(),
            case_rows["mean_probability_missed"].to_numpy(),
            threshold,
        )
        case_auroc = case_metrics.pop("auroc")
        case_average_precision = case_metrics.pop("average_precision")
        repeat_aucs = fold_metrics.loc[fold_metrics["model"].eq(model_name), "mean_test_fold_auroc"]
        row = {
            "model": model_name,
            "participants": int(work["participant_id"].nunique()),
            **case_metrics,
            "mean_outer_fold_auroc": float(point_auc),
            "averaged_oof_case_auroc": float(case_auroc),
            "averaged_oof_case_average_precision": float(case_average_precision),
            "auroc_ci_low_participant_bootstrap": float(ci_low),
            "auroc_ci_high_participant_bootstrap": float(ci_high),
            "repeat_auroc_min": float(repeat_aucs.min()),
            "repeat_auroc_max": float(repeat_aucs.max()),
            "bootstrap_valid_draws": int(len(valid_boot)),
        }
        if model_name != size_model and size_model in bootstrap_auc:
            paired_delta = bootstrap_auc[model_name] - bootstrap_auc[size_model]
            paired_delta = paired_delta[np.isfinite(paired_delta)]
            delta_ci = (
                np.quantile(paired_delta, [0.025, 0.975])
                if len(paired_delta)
                else (float("nan"), float("nan"))
            )
            row.update(
                {
                    "auroc_delta_vs_size": float(
                        point_auc
                        - _fold_auc(labels_array, all_test_indices, fold_probabilities[size_model])
                    ),
                    "auroc_delta_ci_low": float(delta_ci[0]),
                    "auroc_delta_ci_high": float(delta_ci[1]),
                }
            )
        else:
            row.update(
                {"auroc_delta_vs_size": 0.0, "auroc_delta_ci_low": 0.0, "auroc_delta_ci_high": 0.0}
            )
        performance_rows.append(row)

    return EvaluationResult(
        performance=pd.DataFrame(performance_rows),
        outer_fold_metrics=fold_metrics,
        model_settings=pd.DataFrame(settings_rows),
        out_of_fold_predictions=predictions,
        case_predictions=case_predictions,
    )


def _average_case_predictions(predictions, cohort, threshold: float):
    """Average each nodule's repeated held-out predictions for case review."""
    averaged = (
        predictions.groupby(["model", "nodule_id", "participant_id", "true_label"])
        .agg(
            mean_probability_missed=("probability_missed", "mean"),
            sd_probability_missed=("probability_missed", "std"),
            oof_predictions=("probability_missed", "count"),
        )
        .reset_index()
    )
    metadata_columns = [
        column
        for column in (
            "group",
            "mask_decision",
            "roi_equivalent_diameter_mm",
            "bl_firstorder_Mean",
            "bl_ngtdm_Contrast",
            "review_notes",
        )
        if column in cohort.columns
    ]
    metadata = cohort[["nodule_id", *metadata_columns]].drop_duplicates("nodule_id")
    averaged = averaged.merge(metadata, on="nodule_id", validate="many_to_one")
    averaged["predicted_label"] = (averaged["mean_probability_missed"] >= threshold).astype(int)
    averaged["case_category"] = np.select(
        [
            (averaged["true_label"] == 1) & (averaged["predicted_label"] == 1),
            (averaged["true_label"] == 1) & (averaged["predicted_label"] == 0),
            (averaged["true_label"] == 0) & (averaged["predicted_label"] == 1),
        ],
        [
            "TP_missed_correctly_flagged",
            "FN_missed_predicted_reported",
            "FP_reported_predicted_missed",
        ],
        default="TN_reported_correctly_flagged",
    )
    return averaged
