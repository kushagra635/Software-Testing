"""Unit and integration tests for the missed vs. detected lung nodule CT baseline pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.dataset import (
    MissedNoduleDataset,
    generate_synthetic_dataset,
    load_manifest_csv,
    patient_stratified_kfold,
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
    augment_3d_crops,
    extract_multiscale_nodule_crops,
    resample_volume_isotropic,
    window_and_normalize_hu,
)
from src.train import run_training_pipeline


def test_isotropic_resampling_and_hu_windowing() -> None:
    raw_vol = np.linspace(-1200.0, 600.0, 20 * 32 * 32, dtype=np.float32).reshape((20, 32, 32))
    # Resample thick-slice CT (2.5 mm z-spacing) to 1.0x1.0x1.0 mm^3 isotropic
    iso_vol = resample_volume_isotropic(
        raw_vol,
        current_spacing_zyx=(2.5, 1.0, 1.0),
        target_spacing_zyx=(1.0, 1.0, 1.0),
    )
    assert iso_vol.shape == (50, 32, 32)

    norm_vol = window_and_normalize_hu(iso_vol, hu_min=-1000.0, hu_max=400.0, mode="zero_to_one")
    assert norm_vol.dtype == np.float32
    assert float(np.min(norm_vol)) >= 0.0
    assert float(np.max(norm_vol)) <= 1.0


def test_multiscale_crop_and_augmentation() -> None:
    rng = np.random.default_rng(7)
    vol = rng.normal(-850.0, 40.0, size=(64, 64, 64)).astype(np.float32)
    vol[28:36, 28:36, 28:36] = 20.0  # Solid nodule at center

    cfg = PreprocessConfig(
        local_shape=(32, 32, 32),
        context_extract_shape=(56, 56, 56),
        context_output_shape=(32, 32, 32),
    )
    crops = extract_multiscale_nodule_crops(
        vol,
        spacing_zyx=(1.25, 0.9, 0.9),
        center_zyx=(32.0, 32.0, 32.0),
        config=cfg,
    )
    assert crops.local_crop.shape == (32, 32, 32)
    assert crops.context_crop.shape == (32, 32, 32)
    assert crops.views_25d.shape == (6, 32, 32)
    assert crops.rel_coords_zyx.shape == (3,)
    assert float(crops.local_crop[16, 16, 16]) > float(crops.local_crop[2, 2, 2])

    aug = augment_3d_crops(crops, rng=rng)
    assert aug.local_crop.shape == (32, 32, 32)
    assert aug.views_25d.shape == (6, 32, 32)


def test_patient_stratified_split_no_leakage(tmp_path: Path) -> None:
    records, _ = generate_synthetic_dataset(
        num_patients=30,
        nodules_per_patient=(2, 3),
        volume_shape=(48, 48, 48),
        seed=11,
    )
    csv_path = tmp_path / "manifest.csv"
    save_manifest_csv(records, csv_path)
    loaded = load_manifest_csv(csv_path)
    assert len(loaded) == len(records)

    train_r, val_r, test_r = patient_stratified_split(loaded, seed=11)
    train_pids = {r.patient_id for r in train_r}
    val_pids = {r.patient_id for r in val_r}
    test_pids = {r.patient_id for r in test_r}

    assert train_pids.isdisjoint(val_pids)
    assert train_pids.isdisjoint(test_pids)
    assert val_pids.isdisjoint(test_pids)

    folds = patient_stratified_kfold(loaded, n_splits=4, seed=11)
    assert len(folds) == 4
    for f_tr, f_va in folds:
        assert {r.patient_id for r in f_tr}.isdisjoint({r.patient_id for r in f_va})


def test_models_and_3d_saliency(tmp_path: Path) -> None:
    records, volumes = generate_synthetic_dataset(
        num_patients=24,
        nodules_per_patient=(1, 1),
        volume_shape=(64, 64, 64),
        seed=21,
    )
    ds = MissedNoduleDataset(records, in_memory_volumes=volumes, augment=False, seed=21)
    batch = next(ds.iter_batches(batch_size=12, shuffle=False))

    # 1. Radiomics feature extraction & model
    sample_crops, _, _ = ds.get_sample(0)
    feats = extract_3d_radiomics_features(
        sample_crops.local_crop, sample_crops.context_crop, sample_crops.rel_coords_zyx
    )
    assert feats.shape == (len(RADIOMICS_FEATURE_NAMES),)

    rad_model = RadiomicsBaselineModel(seed=21)
    batch_feats = rad_model.extract_batch_features(batch)
    rad_model.fit_normalizer(batch_feats)
    loss_0 = rad_model.train_step(batch_feats, batch["labels"], lr=0.05)
    for _ in range(10):
        loss_1 = rad_model.train_step(batch_feats, batch["labels"], lr=0.05)
    assert loss_1 <= loss_0
    rad_probs = rad_model.predict_proba(batch)
    assert rad_probs.shape == (12,)

    # 2. 2.5D Multi-View Baseline
    mv_model = MultiView25DBaseline(seed=21)
    desc = mv_model.extract_25d_descriptors(batch["views_25d"], batch["rel_coords"])
    mv_model.fit_normalizer(desc)
    mv_loss0 = mv_model.train_step(desc, batch["labels"], lr=0.05)
    for _ in range(10):
        mv_loss1 = mv_model.train_step(desc, batch["labels"], lr=0.05)
    assert mv_loss1 <= mv_loss0

    # 3. Dual-Scale 3D CNN + Checkpoint + 3D Saliency Map
    cnn = DualScale3DCNN(backend="numpy", seed=21)
    cnn.fit_normalizer([batch])
    cnn_loss0 = cnn.train_step(batch, lr=0.01)
    for _ in range(10):
        cnn_loss1 = cnn.train_step(batch, lr=0.01)
    assert cnn_loss1 <= cnn_loss0

    ckpt = tmp_path / "cnn.npz"
    cnn.save_checkpoint(ckpt)
    cnn_reloaded = DualScale3DCNN(backend="numpy", seed=99)
    cnn_reloaded.load_checkpoint(ckpt)
    assert np.allclose(cnn.predict_proba(batch), cnn_reloaded.predict_proba(batch))

    cam_3d, sal_summary = compute_3d_saliency_map(cnn, sample_crops, nodule_id="NOD_0001")
    assert cam_3d.shape == (32, 32, 32)
    assert 0.0 <= float(np.min(cam_3d)) <= float(np.max(cam_3d)) <= 1.0 + 1e-5
    assert sal_summary.dominant_focus_region in {
        "intrinsic_nodule_core",
        "nodule_margin",
        "extrinsic_vascular_or_pleural_context",
    }


def test_end_to_end_pipeline_and_case_analysis(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    ckpt_dir = tmp_path / "checkpoints"

    results = run_training_pipeline(
        manifest_path=None,
        output_dir=out_dir,
        checkpoint_dir=ckpt_dir,
        num_synthetic_patients=45,
        epochs=15,
        batch_size=12,
        backend="numpy",
        seed=42,
    )

    cnn_metrics = results["summary"]["models"]["dual_scale_3d_cnn"]["overall"]
    assert cnn_metrics["auroc"] >= 0.70
    assert cnn_metrics["separation_gap"] > 0.10
    assert (out_dir / "evaluation_summary.json").exists()
    assert (out_dir / "case_analysis_report.json").exists()
    assert (out_dir / "separation_plot.svg").exists()
    assert len(results["case_analysis"]["saliency_summaries"]) > 0
