"""Code-contract tests only; these tests do not load CT data or fit a model."""

from __future__ import annotations

import importlib.util
import numpy as np
import pytest

from src.dataset import resolve_ct_path, validate_baseline_cohort
from src.evaluate import binary_metrics
from src.models import CorrelationFilter, FMCIB_FEATURE_COLUMNS, build_model_inputs
from src.preprocessing import world_center_lps_from_mask


def _small_metadata():
    pd = pytest.importorskip("pandas")
    return pd.DataFrame(
        {
            "nodule_id": ["N1", "N2", "N3", "N4"],
            "participant_id": ["P1", "P2", "P3", "P4"],
            "group": [
                "missed_baseline",
                "missed_baseline",
                "reported_baseline",
                "reported_baseline",
            ],
            "mask_decision": ["accept", "edit", "accept", "edit"],
            "mask_file": ["N1.nii.gz", "N2.nii.gz", "N3.nii.gz", "N4.nii.gz"],
            "roi_equivalent_diameter_mm": [5.0, 6.0, 7.0, 8.0],
        }
    )


def test_mask_center_uses_nifti_ras_to_fmcib_lps_and_ct_grid() -> None:
    mask = np.zeros((5, 5, 5), dtype=np.uint8)
    mask[1, 1, 1] = 1
    mask[3, 3, 3] = 1
    affine = np.array(
        [[2.0, 0.0, 0.0, 10.0], [0.0, 3.0, 0.0, 20.0], [0.0, 0.0, 4.0, 30.0], [0, 0, 0, 1]],
        dtype=np.float64,
    )

    center = world_center_lps_from_mask(mask, affine, affine, (5, 5, 5))

    assert center == pytest.approx((-14.0, -26.0, 38.0))


def test_mask_center_outside_paired_ct_is_rejected() -> None:
    mask = np.zeros((4, 4, 4), dtype=np.uint8)
    mask[3, 3, 3] = 1
    mask_affine = np.eye(4)
    ct_affine = np.eye(4)
    ct_affine[0, 3] = 10.0

    with pytest.raises(ValueError, match="outside"):
        world_center_lps_from_mask(mask, mask_affine, ct_affine, (4, 4, 4))


def test_ct_path_resolves_the_documented_dataset_suffix(tmp_path) -> None:
    ct = tmp_path / "NIFTI" / "201288" / "study" / "scan.nii.gz"
    ct.parent.mkdir(parents=True)
    ct.write_bytes(b"not read by the path resolver")
    table_path = (
        "data/PKG - NLST-New-lesion-LongCT/NLST-New-lesion-LongCT/NIFTI/201288/study/scan.nii.gz"
    )

    assert resolve_ct_path(tmp_path, table_path) == ct.resolve()


def test_baseline_cohort_validation_keeps_two_labels_distinct() -> None:
    validated = validate_baseline_cohort(_small_metadata(), strict_counts=False)
    assert len(validated) == 4
    with pytest.raises(ValueError, match="do not combine"):
        validate_baseline_cohort(
            _small_metadata().assign(group=["pseudo_new", "pseudo_new", "truly_new", "truly_new"]),
            strict_counts=False,
        )


def test_model_input_sets_exclude_ids_labels_and_scan_paths() -> None:
    pytest.importorskip("pandas")
    frame = _small_metadata()
    for column in ("ct_path", "mask_file", "review_notes", "group", "participant_id"):
        frame[column] = "metadata"
    frame["roi_equivalent_diameter_mm"] = [5.0, 6.0, 7.0, 8.0]
    for index in range(181):
        frame[f"bl_feature_{index}"] = float(index)
    for column in FMCIB_FEATURE_COLUMNS:
        frame[column] = 0.0

    inputs = build_model_inputs(frame)

    assert set(inputs) == {
        "Size (L2)",
        "Radiomics (L1)",
        "Size + radiomics (L1)",
        "FMCIB image (L2)",
        "FMCIB image + size (L2)",
    }
    for features, *_ in inputs.values():
        assert not {"group", "participant_id", "nodule_id", "ct_path", "mask_file"}.intersection(
            features.columns
        )


def test_radiomics_correlation_filter_preserves_size_baseline() -> None:
    values = np.array(
        [
            [1.0, 2.0, 4.0],
            [2.0, 4.0, 1.0],
            [3.0, 6.0, 3.0],
            [4.0, 8.0, 0.0],
        ]
    )
    selector = CorrelationFilter(
        ("log_size", "duplicate_texture", "other_texture"),
        protected=("log_size",),
    ).fit(values)

    assert selector.get_feature_names_out().tolist() == ["log_size", "other_texture"]
    assert selector.transform(values).shape == (4, 2)


def test_binary_metrics_at_fixed_threshold() -> None:
    metrics = binary_metrics(
        np.array([1, 1, 0, 0]),
        np.array([0.8, 0.2, 0.6, 0.1]),
        threshold=0.5,
    )

    assert metrics["auroc"] == pytest.approx(0.75)
    assert metrics["average_precision"] == pytest.approx(5.0 / 6.0)
    assert metrics["sensitivity"] == pytest.approx(0.5)
    assert metrics["specificity"] == pytest.approx(0.5)
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1


def test_local_dashboard_and_cohort_preparation_when_source_checkout_exists() -> None:
    if importlib.util.find_spec("fastapi") is None or importlib.util.find_spec("httpx") is None:
        pytest.skip("Local dashboard integration extras are not installed")
    from fastapi.testclient import TestClient

    from src.app import _organized_root, app

    if _organized_root is None:
        pytest.skip("OrganizedData collaborator checkout is not present on this machine")

    client = TestClient(app)
    dashboard = client.get("/api/dashboard")
    assert dashboard.status_code == 200
    payload = dashboard.json()
    assert payload["organized_data"]["baseline"]["model_cohort"]["nodules"] == 72
    assert payload["handoff"]["case_counts"]["Radiomics (L1)"]["FN_missed_predicted_reported"] == 11

    viewer = client.get("/organized/viewer%20browser/")
    assert viewer.status_code == 200
    assert "Lung nodule imaging phenotype" in viewer.text
    assert client.get("/organized/README.md").status_code == 404
    assert client.get("/organized/.git/config").status_code == 404
    assert client.get("/organized/viewer%20browser/%2e%2e/.git/config").status_code == 404

    prepared = client.post("/api/model/prepare-cohort")
    assert prepared.status_code == 200
    assert prepared.json()["cohort_rows"] == 72
    assert prepared.json()["missed"] == 12
    assert prepared.json()["reported"] == 60
