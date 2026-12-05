"""Training, validation, evaluation, and case-analysis pipeline for the lung nodule baselines.

Can be run either on a clinical CT manifest CSV (`--manifest path/to/manifest.csv`) or in
self-contained synthetic verification mode (`python -m src.train`) before clinical datasets
are attached.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.dataset import (
    MissedNoduleDataset,
    NoduleManifestRecord,
    generate_synthetic_dataset,
    load_manifest_csv,
    patient_stratified_split,
)
from src.evaluate import compute_auroc, evaluate_predictions, find_optimal_threshold
from src.explainability import analyze_predictions_and_cases, save_separation_svg
from src.models import DualScale3DCNN, MultiView25DBaseline, RadiomicsBaselineModel
from src.preprocessing import PreprocessConfig


def _collect_dataset_predictions(
    model: DualScale3DCNN | RadiomicsBaselineModel | MultiView25DBaseline,
    dataset: MissedNoduleDataset,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, list[NoduleManifestRecord]]:
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_records: list[NoduleManifestRecord] = []

    for batch in dataset.iter_batches(batch_size=batch_size, shuffle=False, balanced_sampling=False):
        probs = model.predict_proba(batch)
        all_probs.append(probs)
        all_labels.append(batch["labels"])
        all_records.extend(batch["records"])

    return (
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_probs, axis=0),
        all_records,
    )


def train_radiomics_baseline(
    train_ds: MissedNoduleDataset,
    val_ds: MissedNoduleDataset,
    epochs: int = 40,
    lr: float = 0.03,
    seed: int = 42,
) -> RadiomicsBaselineModel:
    """Train the interpretable 3D Radiomics + Contextual baseline classifier."""
    model = RadiomicsBaselineModel(seed=seed)
    train_batches = list(train_ds.iter_batches(batch_size=len(train_ds), shuffle=False))
    feats = model.extract_batch_features(train_batches[0])
    labels = train_batches[0]["labels"]
    model.fit_normalizer(feats)

    best_val_auroc = -1.0
    best_state = (
        model.w_linear.copy(),
        model.w1.copy(),
        model.b1.copy(),
        model.w2.copy(),
        model.b_out,
    )

    for _ in range(epochs):
        model.train_step(feats, labels, lr=lr)
        val_y, val_p, _ = _collect_dataset_predictions(model, val_ds)
        val_auroc = compute_auroc(val_y, val_p)
        if val_auroc >= best_val_auroc:
            best_val_auroc = val_auroc
            best_state = (
                model.w_linear.copy(),
                model.w1.copy(),
                model.b1.copy(),
                model.w2.copy(),
                model.b_out,
            )

    model.w_linear, model.w1, model.b1, model.w2, model.b_out = best_state
    return model


def train_25d_baseline(
    train_ds: MissedNoduleDataset,
    val_ds: MissedNoduleDataset,
    epochs: int = 40,
    lr: float = 0.025,
    seed: int = 42,
) -> MultiView25DBaseline:
    """Train the 2.5D Multi-View (orthogonal slices + MIPs) baseline classifier."""
    model = MultiView25DBaseline(seed=seed)
    train_batches = list(train_ds.iter_batches(batch_size=len(train_ds), shuffle=False))
    desc = model.extract_25d_descriptors(
        train_batches[0]["views_25d"], train_batches[0]["rel_coords"]
    )
    labels = train_batches[0]["labels"]
    model.fit_normalizer(desc)

    best_val_auroc = -1.0
    best_state = (model.w1.copy(), model.b1.copy(), model.w2.copy(), model.b2)

    for _ in range(epochs):
        model.train_step(desc, labels, lr=lr)
        val_y, val_p, _ = _collect_dataset_predictions(model, val_ds)
        val_auroc = compute_auroc(val_y, val_p)
        if val_auroc >= best_val_auroc:
            best_val_auroc = val_auroc
            best_state = (model.w1.copy(), model.b1.copy(), model.w2.copy(), model.b2)

    model.w1, model.b1, model.w2, model.b2 = best_state
    return model


def train_dual_scale_3d_cnn(
    train_ds: MissedNoduleDataset,
    val_ds: MissedNoduleDataset,
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 0.008,
    backend: str = "auto",
    checkpoint_path: str | Path | None = None,
    seed: int = 42,
) -> tuple[DualScale3DCNN, list[dict[str, float]]]:
    """Train the primary Dual-Scale 3D CNN with balanced mini-batches and validation early stopping."""
    model = DualScale3DCNN(backend=backend, seed=seed)  # type: ignore[arg-type]

    # Fit feature normalizer on non-augmented training pass
    was_aug = train_ds.augment
    train_ds.augment = False
    init_batches = list(train_ds.iter_batches(batch_size=batch_size, shuffle=False))
    model.fit_normalizer(init_batches)
    train_ds.augment = was_aug

    history: list[dict[str, float]] = []
    best_val_auroc = -1.0
    tmp_ckpt = Path(checkpoint_path) if checkpoint_path else None

    best_numpy_state = (
        model.w_skip.copy(),
        model.w1.copy(),
        model.b1.copy(),
        model.w2.copy(),
        model.b2,
    )

    for epoch in range(1, epochs + 1):
        batch_losses: list[float] = []
        # Cosine-style learning rate decay
        curr_lr = lr * (0.5 * (1.0 + float(np.cos(np.pi * (epoch - 1) / max(epochs, 1)))))
        curr_lr = max(curr_lr, lr * 0.15)

        for batch in train_ds.iter_batches(
            batch_size=batch_size, shuffle=True, balanced_sampling=True
        ):
            loss = model.train_step(batch, lr=curr_lr)
            batch_losses.append(loss)

        val_y, val_p, _ = _collect_dataset_predictions(model, val_ds, batch_size=batch_size)
        val_auroc = compute_auroc(val_y, val_p)
        mean_loss = float(np.mean(batch_losses)) if batch_losses else 0.0

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(mean_loss, 4),
                "val_auroc": round(val_auroc, 4),
            }
        )

        if val_auroc >= best_val_auroc:
            best_val_auroc = val_auroc
            if model.backend == "numpy":
                best_numpy_state = (
                    model.w_skip.copy(),
                    model.w1.copy(),
                    model.b1.copy(),
                    model.w2.copy(),
                    model.b2,
                )
            if tmp_ckpt is not None:
                model.save_checkpoint(tmp_ckpt)

    if model.backend == "numpy":
        model.w_skip, model.w1, model.b1, model.w2, model.b2 = best_numpy_state
    elif tmp_ckpt is not None and tmp_ckpt.exists():
        model.load_checkpoint(tmp_ckpt)

    return model, history


def run_training_pipeline(
    manifest_path: str | Path | None = None,
    output_dir: str | Path = "outputs",
    checkpoint_dir: str | Path = "checkpoints",
    num_synthetic_patients: int = 75,
    epochs: int = 25,
    batch_size: int = 16,
    backend: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Execute end-to-end preparation, patient-level splitting, training, evaluation, and case analysis."""
    out_path = Path(output_dir)
    ckpt_path = Path(checkpoint_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path.mkdir(parents=True, exist_ok=True)

    if manifest_path is not None:
        records = load_manifest_csv(manifest_path)
        in_memory_volumes: dict[str, np.ndarray] = {}
    else:
        records, in_memory_volumes = generate_synthetic_dataset(
            num_patients=num_synthetic_patients,
            nodules_per_patient=(1, 2),
            seed=seed,
        )

    train_recs, val_recs, test_recs = patient_stratified_split(
        records, val_fraction=0.18, test_fraction=0.22, seed=seed
    )

    cfg = PreprocessConfig()
    train_ds = MissedNoduleDataset(
        train_recs, in_memory_volumes=in_memory_volumes, config=cfg, augment=True, seed=seed
    )
    train_eval_ds = MissedNoduleDataset(
        train_recs, in_memory_volumes=in_memory_volumes, config=cfg, augment=False, seed=seed
    )
    val_ds = MissedNoduleDataset(
        val_recs, in_memory_volumes=in_memory_volumes, config=cfg, augment=False, seed=seed
    )
    test_ds = MissedNoduleDataset(
        test_recs, in_memory_volumes=in_memory_volumes, config=cfg, augment=False, seed=seed
    )

    # 1. Train Interpretable 3D Radiomics Baseline
    rad_model = train_radiomics_baseline(train_eval_ds, val_ds, epochs=45, seed=seed)
    val_y, rad_val_p, _ = _collect_dataset_predictions(rad_model, val_ds)
    rad_thr = find_optimal_threshold(val_y, rad_val_p)
    _, rad_test_p, test_records_ordered = _collect_dataset_predictions(rad_model, test_ds)
    rad_eval = evaluate_predictions(test_records_ordered, rad_test_p, threshold=rad_thr, seed=seed)

    # 2. Train 2.5D Multi-View Baseline
    mv_model = train_25d_baseline(train_eval_ds, val_ds, epochs=45, seed=seed)
    _, mv_val_p, _ = _collect_dataset_predictions(mv_model, val_ds)
    mv_thr = find_optimal_threshold(val_y, mv_val_p)
    _, mv_test_p, _ = _collect_dataset_predictions(mv_model, test_ds)
    mv_eval = evaluate_predictions(test_records_ordered, mv_test_p, threshold=mv_thr, seed=seed)

    # 3. Train Primary Dual-Scale 3D CNN
    ckpt_ext = ".pt" if backend == "torch" else ".npz"
    best_ckpt_file = ckpt_path / f"dual_scale_3d_cnn_best{ckpt_ext}"
    cnn_model, cnn_history = train_dual_scale_3d_cnn(
        train_ds,
        val_ds,
        epochs=epochs,
        batch_size=batch_size,
        backend=backend,
        checkpoint_path=best_ckpt_file,
        seed=seed,
    )
    _, cnn_val_p, _ = _collect_dataset_predictions(cnn_model, val_ds)
    cnn_thr = find_optimal_threshold(val_y, cnn_val_p)
    test_y, cnn_test_p, _ = _collect_dataset_predictions(cnn_model, test_ds)
    cnn_eval = evaluate_predictions(test_records_ordered, cnn_test_p, threshold=cnn_thr, seed=seed)

    # 4. Right vs. Wrong Case Analysis & 3D Grad-CAM Saliency Analysis
    case_report = analyze_predictions_and_cases(
        test_records_ordered,
        cnn_test_p,
        threshold=cnn_thr,
        dataset=test_ds,
        model=cnn_model,
    )

    svg_path = save_separation_svg(
        test_y,
        cnn_test_p,
        output_path=out_path / "separation_plot.svg",
        title="Dual-Scale 3D CNN: Missed vs. Detected Lung Nodule Separation (Test Set)",
    )

    summary_payload = {
        "split_counts": {
            "train_nodules": len(train_recs),
            "val_nodules": len(val_recs),
            "test_nodules": len(test_recs),
            "train_patients": len({r.patient_id for r in train_recs}),
            "val_patients": len({r.patient_id for r in val_recs}),
            "test_patients": len({r.patient_id for r in test_recs}),
        },
        "models": {
            "dual_scale_3d_cnn": cnn_eval.to_dict(),
            "multiview_25d_baseline": mv_eval.to_dict(),
            "radiomics_3d_baseline": rad_eval.to_dict(),
        },
        "radiomics_top_feature_weights": rad_model.get_feature_importances(),
        "training_history": cnn_history,
        "artifacts": {
            "checkpoint": str(best_ckpt_file),
            "separation_svg": str(svg_path),
        },
    }

    (out_path / "evaluation_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    (out_path / "case_analysis_report.json").write_text(
        json.dumps(case_report.to_dict(), indent=2), encoding="utf-8"
    )

    return {
        "summary": summary_payload,
        "case_analysis": case_report.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate baseline CT models for missed vs. detected lung nodules."
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to clinical CT nodule manifest CSV. If omitted, runs on synthetic 3D CT data.",
    )
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patients", type=int, default=75)
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "numpy", "torch"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results = run_training_pipeline(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        num_synthetic_patients=args.patients,
        epochs=args.epochs,
        batch_size=args.batch_size,
        backend=args.backend,
        seed=args.seed,
    )

    models_summary = results["summary"]["models"]
    print("\n=== Test Set Model Comparison (Missed vs. Detected Lung Nodules) ===")
    for name, report in models_summary.items():
        ov = report["overall"]
        ci = report["bootstrap_95ci"]["auroc_95ci"]
        print(
            f"- {name:24s} | AUROC: {ov['auroc']:.3f} (95% CI: {ci[0]:.3f}-{ci[1]:.3f}) "
            f"| AUPRC: {ov['auprc']:.3f} | Sens: {ov['sensitivity']:.3f} | Spec: {ov['specificity']:.3f}"
        )

    print("\n=== Key Insights from Right & Wrong Predictions ===")
    for finding in results["case_analysis"]["clinical_findings"]:
        print(f"* {finding}")


if __name__ == "__main__":
    main()
