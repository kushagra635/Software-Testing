"""Input validation and FMCIB manifest preparation for the reviewed-baseline cohort."""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.preprocessing import load_mask_centroid_lps

BASELINE_GROUP_LABELS = {"reported_baseline": 0, "missed_baseline": 1}
EXPECTED_BASELINE_COUNTS = {"missed_baseline": 12, "reported_baseline": 60}
DUPLICATE_ROW_KEEP = {
    "P201288-Y2-L2": "P201288-Y1-A2",
    "P211092-Y1-L1": "P211092-Y0-A1",
    "P214655-Y1-L1": "P214655-Y0-A1",
    "P216465-Y2-L3": "P216465-Y1-A5",
    "P203749-Y1-A3": "P203749-Y1-A2",
}


def _read_csv(path: str | Path, *, participant_as_text: bool = False):
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("CSV input requires pandas; install the analysis dependencies") from exc

    dtypes = {"participant_id": str, "nodule_id": str} if participant_as_text else None
    return pd.read_csv(path, dtype=dtypes)


def validate_baseline_cohort(frame, strict_counts: bool = True):
    """Validate the already-reviewed, deduplicated cohort without changing its rows."""
    required = {
        "nodule_id",
        "participant_id",
        "group",
        "mask_decision",
        "mask_file",
        "roi_equivalent_diameter_mm",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Baseline cohort is missing columns: {sorted(missing)}")
    if (
        frame.empty
        or frame["nodule_id"].isna().any()
        or frame["nodule_id"].astype(str).eq("").any()
        or frame["nodule_id"].duplicated().any()
    ):
        raise ValueError("Cohort must contain unique, non-empty nodule IDs")
    if frame["participant_id"].isna().any() or frame["participant_id"].astype(str).eq("").any():
        raise ValueError("Every nodule requires a participant ID for grouped validation")
    if frame["group"].isna().any() or set(frame["group"]) != set(BASELINE_GROUP_LABELS):
        raise ValueError(
            "Expected only missed_baseline and reported_baseline; do not combine this cohort "
            "with follow-up pseudo-new/truly-new rows"
        )
    if not frame["mask_decision"].isin(["accept", "edit"]).all():
        raise ValueError("Only accepted or edited baseline masks are eligible")
    if frame["mask_file"].isna().any() or frame["mask_file"].astype(str).eq("").any():
        raise ValueError("Every included nodule needs its reviewed mask file")

    diameter = np.asarray(frame["roi_equivalent_diameter_mm"], dtype=np.float64)
    if not np.isfinite(diameter).all() or np.any(diameter <= 0):
        raise ValueError("ROI equivalent diameter must be finite and positive")

    if strict_counts:
        observed = frame["group"].value_counts().to_dict()
        if observed != EXPECTED_BASELINE_COUNTS:
            raise ValueError(
                f"Expected the 72-row reviewed-baseline cohort {EXPECTED_BASELINE_COUNTS}; "
                f"got {observed}"
            )
        if frame["participant_id"].nunique() != 45:
            raise ValueError(
                "Expected 45 participants after the prespecified exclusions/deduplication"
            )
        present_ids = set(frame["nodule_id"].astype(str))
        removed_duplicates = set(DUPLICATE_ROW_KEEP)
        retained_duplicates = set(DUPLICATE_ROW_KEEP.values())
        if present_ids & removed_duplicates or not retained_duplicates.issubset(present_ids):
            raise ValueError("Cohort does not match the handoff's prespecified duplicate decisions")
        mixed_participants = int(frame.groupby("participant_id")["group"].nunique().gt(1).sum())
        if mixed_participants != 4:
            raise ValueError("Expected four participants with nodules in both baseline groups")
    return frame.copy()


def load_baseline_cohort(cohort_csv: str | Path, strict_counts: bool = True):
    """Load `reviewed_baseline_nodules_analysis.csv` and validate its 72-row cohort."""
    frame = _read_csv(cohort_csv, participant_as_text=True)
    frame["participant_id"] = frame["participant_id"].astype(str)
    frame["nodule_id"] = frame["nodule_id"].astype(str)
    return validate_baseline_cohort(frame, strict_counts=strict_counts)


def select_reviewed_baseline_cohort(
    reviewed_csv: str | Path,
    output_csv: str | Path | None = None,
):
    """Apply the handoff's mask-review exclusions and predetermined duplicate choices.

    Accepts the 89-row source `reviewed_baseline_nodules.csv` or the already
    prepared 72-row analysis table. Excluded masks and the five specified
    duplicate rows are never silently retained.
    """
    frame = _read_csv(reviewed_csv, participant_as_text=True)
    required = {"nodule_id", "participant_id", "group", "mask_decision", "mask_file"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Reviewed baseline table is missing columns: {sorted(missing)}")
    frame["nodule_id"] = frame["nodule_id"].astype(str)
    frame["participant_id"] = frame["participant_id"].astype(str)

    reviewed = frame.loc[frame["mask_decision"].isin(["accept", "edit"])].copy()
    observed_ids = set(reviewed["nodule_id"])
    present_removed = set(DUPLICATE_ROW_KEEP) & observed_ids
    if present_removed:
        missing_retained = {
            DUPLICATE_ROW_KEEP[nodule_id]
            for nodule_id in present_removed
            if DUPLICATE_ROW_KEEP[nodule_id] not in observed_ids
        }
        if missing_retained:
            raise ValueError(
                f"Duplicate table lacks prespecified retained rows: {sorted(missing_retained)}"
            )
        reviewed = reviewed.loc[~reviewed["nodule_id"].isin(DUPLICATE_ROW_KEEP)].copy()
    elif not set(DUPLICATE_ROW_KEEP.values()).issubset(observed_ids):
        raise ValueError("Reviewed table lacks one or more prespecified retained duplicate rows")

    reviewed = reviewed.reset_index(drop=True)
    reviewed = validate_baseline_cohort(reviewed, strict_counts=True)
    if output_csv is not None:
        output = Path(output_csv)
        output.parent.mkdir(parents=True, exist_ok=True)
        reviewed.to_csv(output, index=False)
    return reviewed


def _resolve_under(root: str | Path, value: str, kind: str) -> Path:
    raw_path = Path(value)
    if raw_path.is_absolute():
        candidate = raw_path
    else:
        candidate = Path(root) / raw_path
    resolved = candidate.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{kind} file not found: {resolved}")
    return resolved


@lru_cache(maxsize=4)
def _nifti_suffix_index(root: str) -> dict[tuple[str, ...], tuple[Path, ...]]:
    """Index NIfTI file suffixes once for dataset exports with an extra wrapper folder."""
    base = Path(root)
    matches: dict[tuple[str, ...], list[Path]] = {}
    for pattern in ("*.nii", "*.nii.gz"):
        for path in base.rglob(pattern):
            key = tuple(path.parts[-3:])
            matches.setdefault(key, []).append(path.resolve())
    return {key: tuple(value) for key, value in matches.items()}


def resolve_ct_path(root: str | Path, value: str) -> Path:
    """Resolve a CT path using the OrganizedData suffix-matching convention.

    The table's ``ct_path`` is normally relative to the dataset root. When a
    source export adds a wrapper directory, match the final participant/study/
    filename triplet as ``open_nodule_data.find_ct`` does; reject ambiguous
    matches instead of silently choosing a scan.
    """
    base = Path(root).resolve()
    raw_path = Path(value)
    direct = raw_path if raw_path.is_absolute() else base / raw_path
    if direct.is_file():
        return direct.resolve()

    suffix = tuple(raw_path.parts[-3:])
    if len(suffix) != 3:
        raise FileNotFoundError(f"CT path not found: {direct}")
    found = _nifti_suffix_index(str(base)).get(suffix, ())
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise ValueError(f"CT path suffix is ambiguous ({len(found)} matches): {suffix}")
    raise FileNotFoundError(f"CT path not found under {base}: {value}")


def prepare_fmcib_input(
    cohort_csv: str | Path,
    masks_csv: str | Path,
    ct_root: str | Path,
    mask_root: str | Path,
    output_csv: str | Path,
    strict_counts: bool = True,
) -> Path:
    """Build the label-free FMCIB input manifest using reviewed masks only for ROI centers.

    Expected cohort input is the prespecified analysis table generated by the
    handoff's `analysis/compare_features.py`. `masks.csv` supplies the matching
    baseline CT path. Labels, participant IDs, mask voxels, and radiomics are not
    written to the FMCIB input manifest; the mask is reduced to an LPS center.
    """
    cohort = (
        select_reviewed_baseline_cohort(cohort_csv)
        if strict_counts
        else validate_baseline_cohort(
            _read_csv(cohort_csv, participant_as_text=True), strict_counts=False
        )
    )
    masks = _read_csv(masks_csv, participant_as_text=True)
    required_mask_columns = {
        "group",
        "nodule_id",
        "participant_id",
        "mask_file",
        "ct_role",
        "ct_path",
    }
    missing = required_mask_columns - set(masks.columns)
    if missing:
        raise ValueError(f"Mask index is missing columns: {sorted(missing)}")

    reviewed = masks.loc[masks["group"].eq("reviewed_baseline")].copy()
    if reviewed["nodule_id"].duplicated().any():
        raise ValueError("Mask index has duplicate reviewed-baseline nodule IDs")
    reviewed["nodule_id"] = reviewed["nodule_id"].astype(str)
    joined = cohort.merge(
        reviewed[["nodule_id", "participant_id", "mask_file", "ct_role", "ct_path"]],
        on=["nodule_id", "participant_id"],
        how="left",
        suffixes=("_cohort", "_index"),
        validate="one_to_one",
    )
    if joined["ct_path"].isna().any() or joined["mask_file_index"].isna().any():
        missing_ids = joined.loc[joined["ct_path"].isna(), "nodule_id"].tolist()
        raise ValueError(f"No matching reviewed-baseline CT/mask rows for: {missing_ids}")
    if not joined["ct_role"].astype(str).str.contains("baseline", case=False).all():
        raise ValueError("All CT paths must refer to the baseline timepoint")

    rows: list[dict[str, str | float]] = []
    for row in joined.itertuples(index=False):
        row_data = row._asdict()
        cohort_mask = str(row_data["mask_file_cohort"])
        index_mask = str(row_data["mask_file_index"])
        if Path(cohort_mask.replace("\\", "/")).name != Path(index_mask.replace("\\", "/")).name:
            raise ValueError(f"Cohort and mask index disagree for {row_data['nodule_id']}")

        mask_path = _resolve_under(mask_root, index_mask, "Reviewed mask")
        ct_path = resolve_ct_path(ct_root, str(row_data["ct_path"]))
        center_x, center_y, center_z = load_mask_centroid_lps(mask_path, ct_path)
        rows.append(
            {
                "observation_id": str(row_data["nodule_id"]),
                "image_path": str(ct_path),
                "coordX": center_x,
                "coordY": center_y,
                "coordZ": center_z,
            }
        )

    if len(rows) != len(cohort) or len({str(row["observation_id"]) for row in rows}) != len(rows):
        raise ValueError("Prepared FMCIB inputs do not match the cohort IDs one-to-one")

    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["observation_id", "image_path", "coordX", "coordY", "coordZ"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return output


def merge_fmcib_embeddings(
    cohort,
    embeddings_csv: str | Path,
    strict_counts: bool = True,
):
    """Join 4,096 pretrained FMCIB values to the reviewed-baseline cohort by nodule ID."""
    import pandas as pd

    validated = validate_baseline_cohort(cohort, strict_counts=strict_counts)
    embeddings = _read_csv(embeddings_csv, participant_as_text=False)
    from src.models import FMCIB_FEATURE_COLUMNS

    required = {"observation_id", *FMCIB_FEATURE_COLUMNS}
    missing = required - set(embeddings.columns)
    if missing:
        raise ValueError(f"FMCIB file is missing required columns: {sorted(missing)[:8]}")
    if embeddings["observation_id"].isna().any() or embeddings["observation_id"].duplicated().any():
        raise ValueError("FMCIB observation_id values must be non-empty and unique")

    embeddings["observation_id"] = embeddings["observation_id"].astype(str)
    cohort_ids = set(validated["nodule_id"].astype(str))
    embedding_ids = set(embeddings["observation_id"])
    if cohort_ids != embedding_ids:
        missing_ids = sorted(cohort_ids - embedding_ids)
        extra_ids = sorted(embedding_ids - cohort_ids)
        raise ValueError(
            "FMCIB IDs must match the reviewed-baseline cohort exactly; "
            f"missing={missing_ids}, unexpected={extra_ids}"
        )
    values = embeddings[list(FMCIB_FEATURE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=np.float64)).all():
        raise ValueError("FMCIB features contain missing or non-finite values")
    embeddings = embeddings[["observation_id", *FMCIB_FEATURE_COLUMNS]].copy()

    merged = validated.merge(
        embeddings,
        left_on="nodule_id",
        right_on="observation_id",
        how="left",
        validate="one_to_one",
    )
    if merged[list(FMCIB_FEATURE_COLUMNS)].isna().any().any():
        absent = merged.loc[merged["pred_0"].isna(), "nodule_id"].astype(str).tolist()
        raise ValueError(f"Missing FMCIB embeddings for baseline nodules: {absent}")
    if len(merged) != len(validated):
        raise ValueError("FMCIB join changed the baseline cohort row count")
    return merged
