# Missed vs. Detected Lung Nodule CT Baseline

Baseline 3D CT analysis pipeline to determine whether chest CT images contain intrinsic and contextual patterns that distinguish **missed lung nodules** (`label = 1`) from **correctly detected lung nodules** (`label = 0`) during clinical interpretation.

---

## Project Architecture & How Each Design Question Is Addressed

### 1. CT Image Preparation (`src/preprocessing.py`)
- **Multi-Format 3D Volume Loading:** Loads `.nii` / `.nii.gz` (NIfTI), DICOM series directories, or `.npy` / `.npz` volumes (`load_ct_volume`).
- **Isotropic Voxel Resampling:** Resamples anisotropic CT volumes (e.g., thick-slice $2.5\text{ mm}$ scans) to uniform $1.0 \times 1.0 \times 1.0\text{ mm}^3$ voxel spacing via 3D trilinear interpolation (`resample_volume_isotropic`).
- **Lung Hounsfield Unit (HU) Windowing:** Clips intensities to $[-1000, +400]\text{ HU}$ to preserve lung parenchyma, subsolid/ground-glass opacities, solid soft-tissue density, and adjacent vasculature (`window_and_normalize_hu`).
- **Multi-Scale 3D Patch Extraction (`extract_multiscale_nodule_crops`):**
  - **Local Nodule Crop ($32 \times 32 \times 32\text{ mm}^3$):** Captures intrinsic nodule diameter, solid vs. ground-glass attenuation, and border gradient sharpness.
  - **Anatomical Context Crop ($64 \times 64 \times 64\text{ mm}^3 \rightarrow 32^3$):** Captures extrinsic anatomical camouflage (adjacent blood vessels, hilar clutter, or pleural attachment).
  - **2.5D Orthogonal Slices + Slab MIPs ($6 \times 32 \times 32$):** Extracts central axial, coronal, sagittal slices plus Maximum Intensity Projections (MIPs).
  - **Normalized 3D Lung Coordinates:** Encodes relative $(z, y, x) \in [0, 1]^3$ position.

### 2. Baseline Image Models (`src/models.py`)
1. **`DualScale3DCNN` (Primary Model):**
   - Two-stream 3D Convolutional Neural Network processing the **Local 3D Nodule Stream** and **Anatomical Context 3D Stream** in parallel, fused with 3D relative coordinates and multi-scale volumetric features.
   - Supports both a native PyTorch 3D ResNet (`TorchDualScale3DResNet`) when `torch` is installed and a self-contained differentiable NumPy 3D CNN backend so training, evaluation, and 3D saliency mapping work out of the box in any environment.
2. **`MultiView25DBaseline` (Lightweight 2.5D Alternative):**
   - Operates on the 6-channel 2.5D orthogonal slice + slab MIP representation.
3. **`RadiomicsBaselineModel` (Interpretable Benchmark):**
   - Extracts 24 3D radiomic and contextual features (`extract_3d_radiomics_features`: core HU statistics, lesion-to-surround contrast, solid/GGO voxel fractions, equivalent spherical diameter, 3D border gradients, and juxtavascular attachment index) and outputs ranked feature importances.

### 3. Training & Evaluation Protocol (`src/dataset.py`, `src/train.py`, `src/evaluate.py`)
- **Strict Patient-Level Stratified Splitting (`patient_stratified_split`, `patient_stratified_kfold`):** Ensures all nodules and repeat scans from the same `patient_id` remain in the same split with zero patient leakage.
- **Class Imbalance Handling:** Supports **Focal Loss** and **Weighted Binary Cross-Entropy** alongside balanced mini-batch sampling and 3D spatial augmentations (3D flips, $90^\circ$ axial rotations, $\pm 3\text{ mm}$ center jitter, and mild Gaussian noise).
- **Evaluation Metrics:** Computes **AUROC**, **AUPRC**, **95% patient-level bootstrap confidence intervals**, **Sensitivity, Specificity, PPV, NPV, F1**, and **stratified subgroup breakdowns** by nodule size ($<6\text{ mm}$, $6\text{–}10\text{ mm}$, $>10\text{ mm}$), attenuation (`ground_glass`, `part_solid`, `solid`), anatomical zone (`peripheral`, `central`, `juxtavascular`, `juxtapleural`), and slice thickness.

### 4. Separation Visualizations & Learning from Right and Wrong Cases (`src/explainability.py`)
- **True Positives (Missed Nodules Correctly Flagged):** Highlights perceptual risk factors (small size, low-contrast ground-glass attenuation, juxtavascular/hilar camouflage).
- **False Negatives (Missed Nodules Predicted as Detected):** Identifies large, high-contrast nodules missed clinically despite high visual conspicuity—pointing to *non-image clinical factors* such as reader distraction ("satisfaction of search") or fatigue.
- **False Positives (Detected Nodules Predicted as Missed):** Identifies visually subtle or vessel-adjacent nodules successfully caught by an attentive reader.
- **3D Saliency / Grad-CAM Attribution (`compute_3d_saliency_map`):** Quantifies whether model attention focuses on the intrinsic nodule core, nodule margin, or extrinsic vascular/pleural context.

---

## Quick Start

### 1. Run the End-to-End Baseline Pipeline (Synthetic Verification Mode)
Before attaching a clinical CT dataset, run the full training, evaluation, and case-analysis pipeline on generated 3D lung CT volumes:

```bash
python -m src.train --epochs 25 --batch-size 16 --output-dir outputs
```

This generates:
- `outputs/evaluation_summary.json` — Overall and subgroup AUROC, AUPRC, 95% CIs, and Radiomics feature weights.
- `outputs/case_analysis_report.json` — Breakdown of TP, FN, FP, and TN cases, 3D saliency summaries, and clinical takeaways.
- `outputs/separation_plot.svg` — ROC curve, Precision-Recall curve, and predicted probability separation histogram.
- `checkpoints/dual_scale_3d_cnn_best.npz` — Saved best model weights.

### 2. Train on a Clinical CT Dataset Manifest
Prepare a CSV manifest with columns:
`nodule_id,patient_id,label,center_z,center_y,center_x,spacing_z,spacing_y,spacing_x,volume_path,diameter_mm,attenuation_type,location_zone,slice_thickness_mm,clinical_note`

Then run:
```bash
python -m src.train --manifest path/to/manifest.csv --epochs 40 --batch-size 16 --output-dir outputs
```

### 3. Run Unit & Integration Tests
```bash
pytest
```
