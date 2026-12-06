"""Unit tests verifying Python module contracts for CT preprocessing, masks, models, and metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.dataset import (
    NoduleManifestRecord,
    load_manifest_csv,
    patient_stratified_split,
    save_manifest_csv,
)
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
    resample_mask_isotropic,
    resample_volume_isotropic,
    window_and_normalize_hu,
)


def test_preprocessing_and_mask_resampling() -> None:
    vol = np.zeros((16, 32, 32), dtype=np.float32) - 850.0
    mask = np.zeros((16, 32, 32), dtype=np.float32)
    mask[6:10, 14:18, 14:18] = 1.0

    iso_vol = resample_volume_isotropic(vol, (2.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    iso_mask = resample_mask_isotropic(mask, (2.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    assert iso_vol.shape == (32, 32, 32)
    assert iso_mask.shape == (32, 32, 32)
    assert set(np.unique(iso_mask)).issubset({0.0, 1.0})

    norm = window_and_normalize_hu(iso_vol)
    assert 0.0 <= float(np.min(norm)) <= float(np.max(norm)) <= 1.0

    crops = extract_multiscale_nodule_crops(
        vol,
        spacing_zyx=(2.0, 1.0, 1.0),
        center_zyx=(8.0, 16.0, 16.0),
        mask_zyx=mask,
        config=PreprocessConfig(),
    )
    assert crops.local_crop.shape == (32, 32, 32)
    assert crops.local_mask.shape == (32, 32, 32)
    assert crops.context_crop.shape == (32, 32, 32)
    assert crops.context_mask.shape == (32, 32, 32)
    assert crops.views_25d.shape == (6, 32, 32)


def test_manifest_and_patient_split(tmp_path: Path) -> None:
    records = [
        NoduleManifestRecord(
            nodule_id=f"N_{i}",
            patient_id=f"P_{i // 2}",
            label=i % 2,
            center_zyx=(16.0, 16.0, 16.0),
            volume_path="scan.nii.gz",
            mask_url="https://example.org/masks/mask_01.nii.gz",
        )
        for i in range(12)
    ]
    csv_file = tmp_path / "manifest.csv"
    save_manifest_csv(records, csv_file)
    loaded = load_manifest_csv(csv_file)
    assert len(loaded) == 12
    assert loaded[0].mask_url == "https://example.org/masks/mask_01.nii.gz"

    tr, va, te = patient_stratified_split(loaded, seed=42)
    assert {r.patient_id for r in tr}.isdisjoint({r.patient_id for r in va})
    assert {r.patient_id for r in tr}.isdisjoint({r.patient_id for r in te})


def test_model_forward_contracts() -> None:
    batch = {
        "local_crop": np.zeros((4, 1, 32, 32, 32), dtype=np.float32),
        "context_crop": np.zeros((4, 1, 32, 32, 32), dtype=np.float32),
        "local_mask": np.ones((4, 1, 32, 32, 32), dtype=np.float32),
        "context_mask": np.ones((4, 1, 32, 32, 32), dtype=np.float32),
        "views_25d": np.zeros((4, 6, 32, 32), dtype=np.float32),
        "rel_coords": np.full((4, 3), 0.5, dtype=np.float32),
        "labels": np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32),
    }

    feats = extract_3d_radiomics_features(
        batch["local_crop"][0],
        batch["context_crop"][0],
        batch["rel_coords"][0],
        local_mask=batch["local_mask"][0],
    )
    assert feats.shape == (len(RADIOMICS_FEATURE_NAMES),)

    rad = RadiomicsBaselineModel()
    assert rad.predict_proba(batch).shape == (4,)

    mv = MultiView25DBaseline()
    assert mv.predict_proba(batch).shape == (4,)

    cnn = DualScale3DCNN(backend="numpy")
    assert cnn.predict_proba(batch).shape == (4,)

    vol = np.zeros((32, 32, 32), dtype=np.float32)
    crops = extract_multiscale_nodule_crops(vol, (1.0, 1.0, 1.0), (16.0, 16.0, 16.0))
    cam_3d, _ = compute_3d_saliency_map(cnn, crops)
    assert cam_3d.shape == (32, 32, 32)
