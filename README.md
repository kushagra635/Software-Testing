# Missed vs. Detected Lung Nodule CT Baseline

Python implementation of the baseline CT preprocessing, online 3D mask integration, model architectures, training loop, and evaluation/explainability modules for distinguishing missed vs. detected lung nodules.

## Modules

- `src/preprocessing.py` — 3D CT volume loading (`.nii.gz`, DICOM, `.npz`), online 3D segmentation mask downloading (`download_mask_file`, `load_mask_volume`), isotropic voxel resampling (`resample_volume_isotropic`, `resample_mask_isotropic`), $[-1000, +400]\text{ HU}$ lung windowing, and multi-scale 3D patch + 2.5D view extraction.
- `src/dataset.py` — Manifest loader (`NoduleManifestRecord`, `MissedNoduleDataset`) supporting local or online mask URLs (`mask_path`, `mask_url`) and strict patient-level stratified splitting (`patient_stratified_split`, `patient_stratified_kfold`).
- `src/models.py` — Baseline model implementations:
  - `DualScale3DCNN`: Two-stream 3D CNN fusing the local nodule crop ($32^3$), wider anatomical context crop ($64^3 \rightarrow 32^3$), 3D segmentation masks, and normalized 3D lung coordinates.
  - `MultiView25DBaseline`: 2.5D orthogonal slice and Maximum Intensity Projection (MIP) classifier.
  - `RadiomicsBaselineModel`: 24-feature mask-guided 3D radiomics and contextual classifier.
- `src/evaluate.py` — AUROC, AUPRC, Youden's index operating threshold, patient-level bootstrap 95% confidence intervals, and subgroup evaluation across nodule size, attenuation, location, and slice thickness.
- `src/explainability.py` — 3D Grad-CAM / saliency attribution (`compute_3d_saliency_map`), True Positive / False Negative / False Positive / True Negative case taxonomy (`analyze_predictions_and_cases`), and SVG ROC/PR/separation plot export.
- `src/train.py` — Training and evaluation pipeline entry point (`python -m src.train --manifest <path_to_manifest.csv>`).
