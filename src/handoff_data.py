"""Read-only adapters for the supplied OrganizedData repo and research handoff ZIP."""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import os
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.dataset import resolve_ct_path


HANDOFF_ARCHIVE_NAME = "Lung_Nodule_Software_Handoff_2026-12-06-20261207T004329Z-1-001.zip"
HANDOFF_PREFIX = "Lung_Nodule_Software_Handoff_2026-12-06/02_Prakhar_Analysis/"
PRIOR_DUPLICATES = {
    "P201288-Y2-L2": "P201288-Y1-A2",
    "P211092-Y1-L1": "P211092-Y0-A1",
    "P214655-Y1-L1": "P214655-Y0-A1",
    "P216465-Y2-L3": "P216465-Y1-A5",
    "P203749-Y1-A3": "P203749-Y1-A2",
}


def _first_existing(paths: list[Path]) -> Path | None:
    return next((path.resolve() for path in paths if path.exists()), None)


def discover_paths() -> dict[str, Path | None]:
    """Resolve local project inputs without downloading or modifying the source repos."""
    home = Path.home()
    desktop = home / "Desktop"
    downloads = home / "Downloads"
    organized_root = _first_existing(
        [
            Path(os.environ["ORGANIZED_DATA_ROOT"])
            if os.environ.get("ORGANIZED_DATA_ROOT")
            else desktop / "OrganizedData",
        ]
    )
    handoff_zip = _first_existing(
        [
            Path(os.environ["LUNG_HANDOFF_ZIP"])
            if os.environ.get("LUNG_HANDOFF_ZIP")
            else downloads / HANDOFF_ARCHIVE_NAME,
        ]
    )
    ct_root = _first_existing(
        [
            Path(os.environ["LUNG_SCI_FAIR_DATA_ROOT"])
            if os.environ.get("LUNG_SCI_FAIR_DATA_ROOT")
            else downloads / "Sci-fair_Dataset_Analysis" / "NLST-New-lesion-LongCT",
            desktop / "SciFair-26-27" / "data" / "NLST-New-lesion-LongCT",
        ]
    )
    partial_ct_root = _first_existing(
        [
            Path(os.environ["LUNG_MISSED_NODULES_ROOT"])
            if os.environ.get("LUNG_MISSED_NODULES_ROOT")
            else desktop / "SciFair-26-27" / "data" / "missed_nodules",
        ]
    )
    weights = _first_existing(
        [
            Path(os.environ["FMCIB_WEIGHTS_PATH"])
            if os.environ.get("FMCIB_WEIGHTS_PATH")
            else desktop / "SciFair-26-27" / "models" / "fmcib" / "model_weights.torch",
            downloads / "model_weights.torch",
        ]
    )
    return {
        "organized_root": organized_root,
        "handoff_zip": handoff_zip,
        "ct_root": ct_root,
        "partial_ct_root": partial_ct_root,
        "fmcib_weights": weights,
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def prepare_model_cohort_csv(output_path: str | Path | None = None) -> dict[str, Any]:
    """Materialize the prespecified 72-row model table from OrganizedData's reviewed table.

    This is metadata/table preparation only: it reads no CT voxels, downloads
    nothing, and does not fit a model. The output is written under ignored
    ``work/`` by default, never back into the read-only collaborator repository.
    """
    paths = discover_paths()
    root = paths["organized_root"]
    if root is None:
        raise FileNotFoundError("OrganizedData checkout was not found")
    source = root / "data/06_nodule_masks_and_radiomics/tables/reviewed_baseline_nodules.csv"
    if not source.is_file():
        raise FileNotFoundError(f"Reviewed baseline table not found: {source}")

    rows = _read_csv(source)
    if not rows:
        raise ValueError("Reviewed baseline table is empty")
    mask_decisions = Counter((row.get("group", ""), row.get("mask_decision", "")) for row in rows)
    eligible = [row for row in rows if row.get("mask_decision") in {"accept", "edit"}]
    eligible_ids = {row.get("nodule_id", "") for row in eligible}
    for duplicate, retained in PRIOR_DUPLICATES.items():
        if duplicate not in eligible_ids or retained not in eligible_ids:
            raise ValueError(
                f"Duplicate rule is not satisfied in the source table: {duplicate} -> {retained}"
            )

    kept = [row for row in eligible if row.get("nodule_id") not in PRIOR_DUPLICATES]
    group_counts = Counter(row.get("group", "") for row in kept)
    participant_groups: dict[str, set[str]] = defaultdict(set)
    for row in kept:
        participant_groups[row.get("participant_id", "")].add(row.get("group", ""))
    mixed_participants = sum(1 for groups in participant_groups.values() if len(groups) > 1)
    if (
        len(kept) != 72
        or group_counts.get("missed_baseline", 0) != 12
        or group_counts.get("reported_baseline", 0) != 60
        or len(participant_groups) != 45
        or mixed_participants != 4
    ):
        raise ValueError(
            "Source table did not produce the handoff's 72-row 12/60, 45-participant cohort"
        )

    target = (
        Path(output_path)
        if output_path
        else Path(__file__).resolve().parents[1] / "work" / "reviewed_baseline_model_cohort.csv"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(kept)

    return {
        "output_path": str(target.resolve()),
        "source_rows": len(rows),
        "mask_review_counts": {
            f"{group}:{decision}": count for (group, decision), count in mask_decisions.items()
        },
        "accepted_or_edited": len(eligible),
        "duplicate_rows_removed": len(eligible) - len(kept),
        "cohort_rows": len(kept),
        "participants": len(participant_groups),
        "participants_in_both_groups": mixed_participants,
        "missed": group_counts["missed_baseline"],
        "reported": group_counts["reported_baseline"],
        "radiomics_feature_count": sum(column.startswith("bl_") for column in rows[0]),
    }


def _read_zip_csv(archive: zipfile.ZipFile, member: str) -> list[dict[str, str]]:
    with archive.open(member) as binary:
        text = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
        return list(csv.DictReader(text))


def _number(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if number == number else None


def _organized_summary(root: Path | None) -> dict[str, Any]:
    if root is None:
        return {"available": False, "error": "OrganizedData repository not found"}

    data = root / "data"
    table_path = data / "06_nodule_masks_and_radiomics" / "tables" / "reviewed_baseline_nodules.csv"
    features_path = data / "03_compare_groups" / "feature_comparison_results.csv"
    dictionary_path = (
        data
        / "02_measure_imaging_characteristics"
        / "conventional"
        / "nodule_comparison_feature_dictionary.csv"
    )
    conventional_path = (
        data
        / "02_measure_imaging_characteristics"
        / "conventional"
        / "cohort_image_characterization.csv"
    )
    viewer_entry = root / "viewer browser" / "index.html"
    canonical_viewer = data / "06_nodule_masks_and_radiomics" / "viewer" / "nodule_viewer.html"

    cohort_summary: dict[str, Any] = {
        "reviewed_baseline_source_rows": None,
        "mask_review": {},
        "model_cohort": {},
        "radiomics_feature_count": 181,
        "radiomics_missing_cells": None,
    }

    if table_path.is_file():
        rows = _read_csv(table_path)
        review_counts: Counter[str] = Counter()
        eligible_counts: Counter[str] = Counter()
        model_group_counts: Counter[str] = Counter()
        eligible_rows = []
        included = []
        for row in rows:
            group = row.get("group", "")
            decision = row.get("mask_decision", "")
            review_counts[f"{group}:{decision}"] += 1
            if decision in {"accept", "edit"}:
                eligible_rows.append(row)
                eligible_counts[group] += 1
                if row.get("nodule_id") not in PRIOR_DUPLICATES:
                    included.append(row)
                    model_group_counts[group] += 1
        participants = {row.get("participant_id", "") for row in included}
        mixed = defaultdict(set)
        for row in included:
            mixed[row.get("participant_id", "")].add(row.get("group", ""))
        mixed_participants = sum(1 for labels in mixed.values() if len(labels) > 1)
        radiomics_columns = [
            column for column in (rows[0].keys() if rows else []) if column.startswith("bl_")
        ]
        missing_cells = sum(
            1 for row in included for column in radiomics_columns if row.get(column, "") == ""
        )
        cohort_summary = {
            "reviewed_baseline_source_rows": len(rows),
            "mask_review": dict(review_counts),
            "final_masks_after_review": {
                "missed": eligible_counts.get("missed_baseline", 0),
                "reported": eligible_counts.get("reported_baseline", 0),
                "total": len(eligible_rows),
            },
            "model_cohort": {
                "nodules": len(included),
                "missed": model_group_counts.get("missed_baseline", 0),
                "reported": model_group_counts.get("reported_baseline", 0),
                "participants": len(participants),
                "participants_in_both_groups": mixed_participants,
                "duplicate_rows_removed": len(eligible_rows) - len(included),
                "excluded_by_mask_review": len(rows) - len(eligible_rows),
            },
            "radiomics_feature_count": len(radiomics_columns),
            "radiomics_missing_cells": missing_cells,
        }

    comparison = _read_csv(features_path) if features_path.is_file() else []
    feature_dictionary = _read_csv(dictionary_path) if dictionary_path.is_file() else []
    conventional_rows = _read_csv(conventional_path) if conventional_path.is_file() else []
    viewer_data = data / "06_nodule_masks_and_radiomics" / "viewer" / "data" / "nodules"
    viewer_case_files = sum(1 for _ in viewer_data.rglob("*.js")) if viewer_data.is_dir() else 0
    return {
        "available": True,
        "root": str(root),
        "viewer_browser": viewer_entry.is_file(),
        "canonical_viewer": canonical_viewer.is_file(),
        "viewer_case_files": viewer_case_files,
        "conventional_comparison": comparison,
        "feature_dictionary": feature_dictionary,
        "conventional_rows": len(conventional_rows),
        "baseline": cohort_summary,
        "full_ct_in_repo": False,
    }


def baseline_ct_coverage(organized_root: Path | None, ct_root: Path | None) -> dict[str, Any]:
    """Count available paired baseline CT files for the exact deduplicated cohort."""
    empty = {
        "available": 0,
        "mask_available": 0,
        "total": 72,
        "missed": 0,
        "reported": 0,
        "participants": 0,
    }
    if organized_root is None or ct_root is None or not ct_root.is_dir():
        return empty

    tables = organized_root / "data" / "06_nodule_masks_and_radiomics" / "tables"
    review_path = tables / "reviewed_baseline_nodules.csv"
    mask_index_path = tables / "masks.csv"
    if not review_path.is_file() or not mask_index_path.is_file():
        return empty

    review = _read_csv(review_path)
    eligible = [
        row
        for row in review
        if row.get("mask_decision") in {"accept", "edit"}
        and row.get("nodule_id") not in PRIOR_DUPLICATES
    ]
    mask_rows = [
        row for row in _read_csv(mask_index_path) if row.get("group") == "reviewed_baseline"
    ]
    mask_by_key = {
        (row.get("nodule_id", ""), row.get("participant_id", "")): row for row in mask_rows
    }
    available_rows = []
    mask_available = 0
    for row in eligible:
        indexed = mask_by_key.get((row.get("nodule_id", ""), row.get("participant_id", "")))
        if indexed is None:
            continue
        mask_text = indexed.get("mask_file", "")
        mask_value = Path(mask_text)
        mask_path = (
            mask_value
            if mask_value.is_absolute()
            else organized_root / "data" / "06_nodule_masks_and_radiomics" / mask_value
        )
        if not mask_path.is_file():
            continue
        mask_available += 1
        path_text = indexed.get("ct_path", "")
        try:
            resolve_ct_path(ct_root, path_text)
        except (FileNotFoundError, ValueError):
            continue
        else:
            available_rows.append(row)

    return {
        "available": len(available_rows),
        "mask_available": mask_available,
        "total": len(eligible),
        "missed": sum(row.get("group") == "missed_baseline" for row in available_rows),
        "reported": sum(row.get("group") == "reported_baseline" for row in available_rows),
        "participants": len({row.get("participant_id", "") for row in available_rows}),
    }


def _handoff_summary(archive_path: Path | None) -> dict[str, Any]:
    if archive_path is None:
        return {"available": False, "error": "Handoff archive not found"}
    prefix = HANDOFF_PREFIX
    performance_member = prefix + "results/analysis/prediction/model_performance.csv"
    predictions_member = prefix + "results/analysis/prediction/out_of_fold_predictions.csv"
    cohort_member = prefix + "results/analysis/reviewed_baseline_nodules_analysis.csv"
    stability_member = prefix + "results/analysis/prediction/feature_selection_stability.csv"
    shreyas_prefix = "Lung_Nodule_Software_Handoff_2026-12-06/01_Shreyas_Team_Project/"
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = set(archive.namelist())
            if not {performance_member, predictions_member, cohort_member}.issubset(members):
                return {"available": False, "error": "Prakhar model outputs missing from handoff"}
            performance = _read_zip_csv(archive, performance_member)
            predictions = _read_zip_csv(archive, predictions_member)
            cohort = _read_zip_csv(archive, cohort_member)
            stability = (
                _read_zip_csv(archive, stability_member) if stability_member in members else []
            )
            dvc_pointers = {
                "followup_dvc_pointer": shreyas_prefix + "data/followup.dvc" in members,
                "models_dvc_pointer": shreyas_prefix + "models.dvc" in members,
            }
    except (OSError, zipfile.BadZipFile) as exc:
        return {"available": False, "error": f"Unable to read handoff archive: {exc}"}

    cohort_by_id = {row.get("nodule_id", ""): row for row in cohort}
    per_case: dict[tuple[str, str], dict[str, Any]] = {}
    for row in predictions:
        model = row.get("model", "")
        identifier = row.get("nodule_id", "")
        key = (model, identifier)
        probability = _number(row.get("predicted_missed_probability"))
        label = int(float(row.get("observed_missed", 0)))
        if probability is None:
            continue
        record = per_case.setdefault(
            key,
            {
                "model": model,
                "nodule_id": identifier,
                "participant_id": row.get("participant_id", ""),
                "observed_missed": label,
                "probabilities": [],
            },
        )
        record["probabilities"].append(probability)

    case_rows: list[dict[str, Any]] = []
    counts_by_model: dict[str, Counter[str]] = defaultdict(Counter)
    for record in per_case.values():
        probability = sum(record["probabilities"]) / len(record["probabilities"])
        predicted = int(probability >= 0.5)
        observed = record["observed_missed"]
        category = (
            "TP_missed_correctly_flagged"
            if observed and predicted
            else "FN_missed_predicted_reported"
            if observed
            else "FP_reported_predicted_missed"
            if predicted
            else "TN_reported_correctly_flagged"
        )
        counts_by_model[record["model"]][category] += 1
        metadata = cohort_by_id.get(record["nodule_id"], {})
        case_rows.append(
            {
                "model": record["model"],
                "nodule_id": record["nodule_id"],
                "group": "missed_baseline" if observed else "reported_baseline",
                "mean_oof_probability_missed": round(probability, 4),
                "case_category": category,
                "roi_equivalent_diameter_mm": _number(metadata.get("roi_equivalent_diameter_mm")),
                "mask_decision": metadata.get("mask_decision", ""),
                "mask_mean_hu": _number(metadata.get("bl_firstorder_Mean")),
                "ngtdm_contrast": _number(metadata.get("bl_ngtdm_Contrast")),
            }
        )

    metrics: list[dict[str, Any]] = []
    for row in performance:
        metrics.append(
            {
                "model": row.get("model", ""),
                "nodules": int(float(row.get("nodules", 0))),
                "participants": int(float(row.get("participants", 0))),
                "missed_nodules": int(float(row.get("missed_nodules", 0))),
                "reported_nodules": int(float(row.get("reported_nodules", 0))),
                "mean_auc": _number(row.get("mean_auc")),
                "auc_low": _number(row.get("auc_low")),
                "auc_high": _number(row.get("auc_high")),
                "mean_average_precision": _number(row.get("mean_average_precision")),
                "mean_brier": _number(row.get("mean_brier")),
                "mean_sensitivity_at_0_5": _number(row.get("mean_sensitivity_at_0_5")),
                "mean_specificity_at_0_5": _number(row.get("mean_specificity_at_0_5")),
                "mean_precision_at_0_5": _number(row.get("mean_precision_at_0_5")),
                "auc_minus_size": _number(row.get("auc_minus_size")),
                "auc_minus_size_low": _number(row.get("auc_minus_size_low")),
                "auc_minus_size_high": _number(row.get("auc_minus_size_high")),
            }
        )
    selected_features = [
        {
            "feature": row.get("feature", ""),
            "selection_frequency": _number(row.get("selection_frequency")),
            "median_coefficient_when_selected": _number(
                row.get("median_coefficient_when_selected")
            ),
            "majority_direction": row.get("majority_direction", ""),
            "direction_consistency": _number(row.get("direction_consistency")),
        }
        for row in stability
        if row.get("model") == "Size + radiomics (L1)"
    ]
    selected_features.sort(key=lambda row: row["selection_frequency"] or 0, reverse=True)
    return {
        "available": True,
        "source": "Prakhar reviewed-baseline nested participant-grouped CV (existing output)",
        "model_metrics": metrics,
        "selected_radiomics_features": selected_features[:10],
        "case_counts": {model: dict(counts) for model, counts in counts_by_model.items()},
        "case_predictions": case_rows,
        "case_probability_method": "Mean of each nodule's ten out-of-fold probabilities, threshold 0.5",
        **dvc_pointers,
    }


def get_dashboard_data() -> dict[str, Any]:
    """Combine local OrganizedData summaries and handoff analysis, never modifying either."""
    paths = discover_paths()
    organized = _organized_summary(paths["organized_root"])
    handoff = _handoff_summary(paths["handoff_zip"])

    ct_root = paths["ct_root"]
    partial_ct_root = paths["partial_ct_root"]
    coverage_root = ct_root if ct_root and ct_root.is_dir() else partial_ct_root
    baseline_coverage = baseline_ct_coverage(paths["organized_root"], coverage_root)
    weights = paths["fmcib_weights"]
    app_root = Path(__file__).resolve().parents[1]
    work_root = app_root / "work"
    prepared_cohort = work_root / "reviewed_baseline_model_cohort.csv"
    baseline_embeddings = work_root / "fmcib_embeddings.csv"
    result_path = app_root / "outputs" / "baseline_72" / "run_summary.json"
    local_model_results = (
        json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else None
    )
    local_case_path = app_root / "outputs" / "baseline_72" / "case_predictions.csv"
    local_case_predictions: list[dict[str, Any]] = []
    if local_case_path.is_file():
        for row in _read_csv(local_case_path):
            local_case_predictions.append(
                {
                    **row,
                    "true_label": int(float(row.get("true_label", 0))),
                    "predicted_label": int(float(row.get("predicted_label", 0))),
                    "mean_probability_missed": _number(row.get("mean_probability_missed")),
                    "roi_equivalent_diameter_mm": _number(row.get("roi_equivalent_diameter_mm")),
                    "bl_firstorder_Mean": _number(row.get("bl_firstorder_Mean")),
                    "bl_ngtdm_Contrast": _number(row.get("bl_ngtdm_Contrast")),
                }
            )
    scifair_root = Path.home() / "Desktop" / "SciFair-26-27"
    scifair_data = scifair_root / "data"
    dvc_outputs_present = (scifair_data / "followup").is_dir()
    return {
        "project": "Imaging Signatures of Missed Pulmonary Nodules on CT",
        "status": "research prototype; no clinical use",
        "organized_data": organized,
        "handoff": handoff,
        "local_fmcib_results": local_model_results,
        "local_case_predictions": local_case_predictions,
        "shreyas_followup_historical": [
            {"model": "Size only", "auc": 0.58, "ci_low": 0.44, "ci_high": 0.69},
            {"model": "NLST reader fields", "auc": 0.53, "ci_low": 0.40, "ci_high": 0.64},
            {"model": "FMCIB embeddings", "auc": 0.52, "ci_low": 0.40, "ci_high": 0.62},
        ],
        "shreyas_detector_historical": {
            "model": "MONAI lung_nodule_ct_detection bundle 0.6.10",
            "score_threshold": 0.02,
            "missed_matches": 13,
            "missed_total": 22,
            "detected_matches": 106,
            "detected_total": 130,
            "adjusted_odds_ratio": 0.32,
            "adjusted_or_ci_low": 0.13,
            "adjusted_or_ci_high": 0.78,
            "status": "Exploratory; not in the primary plan; unmatched boxes were not exhaustively reviewed.",
        },
        "shreyas_followup_note": (
            "Historical Oct 12 exploratory result on the separate 152-lesion follow-up cohort; "
            "corrected geometry, automatic unreviewed outlines, no model beat chance. Not a "
            "baseline-cohort FMCIB result."
        ),
        "readiness": {
            "organized_data": paths["organized_root"] is not None,
            "viewer": bool(organized.get("viewer_browser")),
            "reviewed_baseline_masks": baseline_coverage["mask_available"] == 72,
            "full_ct_root": str(ct_root) if ct_root else None,
            "full_ct_available": bool(ct_root and ct_root.is_dir()),
            "partial_ct_root": str(partial_ct_root) if partial_ct_root else None,
            "baseline_ct_coverage": baseline_coverage,
            "baseline_model_cohort_prepared": prepared_cohort.is_file(),
            "fmcib_weights": str(weights) if weights else None,
            "fmcib_weights_available": weights is not None,
            "baseline_fmcib_embeddings": baseline_embeddings.is_file(),
            "baseline_fmcib_model_results": local_model_results is not None,
            "existing_baseline_radiomics_results": bool(handoff.get("model_metrics")),
            "followup_dvc_pointer": (scifair_data / "followup.dvc").is_file()
            or bool(handoff.get("followup_dvc_pointer")),
            "followup_dvc_outputs_present": dvc_outputs_present,
            "models_dvc_pointer": (scifair_root / "models.dvc").is_file()
            or bool(handoff.get("models_dvc_pointer")),
            "fmcib_package_available": importlib.util.find_spec("fmcib") is not None,
            "torch_available": importlib.util.find_spec("torch") is not None,
        },
        "local_paths": {key: str(value) if value else None for key, value in paths.items()},
    }
