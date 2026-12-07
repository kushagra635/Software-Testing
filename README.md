# Baseline CT image model: missed vs. reported nodules

This repository contains the Python workflow for the **72-row reviewed-baseline cohort** selected from the project handoff. It uses a pretrained FMCIB image encoder to represent CT crops and evaluates whether those image-derived features separate nodules absent from the original baseline report from nodules reported on that same baseline scan.

## Cohort and interpretation

The handoff describes two separate cohorts; they must not be merged:

- **Selected here — reviewed baseline:** 72 nodules (12 missed, 60 reported), 45 participants. Masks were accepted or edited by review; 12 additional masks were excluded and five duplicate-lesion rows were removed by prespecified decisions. This is the cohort whose image timepoint matches the missed/reported comparison.
- **Separate main-plan follow-up cohort:** 152 lesions (22 pseudo-new, 130 truly-new) on follow-up CT. Its labels and timepoint differ, so it is not used by this code path.

“Missed” is the retrospective baseline-report group, not a confirmed perceptual error. The model scores an **already located nodule**; it is not a full-CT nodule detector, cancer classifier, or clinically validated tool.

The handoff’s existing baseline analysis found no radiomics feature significant after FDR correction. Its exploratory participant-grouped results were AUC 0.622 (95% participant-bootstrap CI 0.541–0.720) for radiomics and 0.585 (0.440–0.739) for size; the paired difference was 0.036 (−0.142–0.228). At threshold 0.5, radiomics sensitivity was 9.3% and specificity 92.0%; the radiomics Brier score was 0.165 versus 0.144 for size. These are **existing radiomics/size results, not FMCIB results**. This repository provides code to evaluate FMCIB on the baseline cohort; no new model results are claimed here.

## Image preparation and model

1. Use the paired **baseline CT** path from the cohort’s mask index and preserve its recorded image geometry. The CT source is clipped to −1000…1000 HU by the dataset release.
2. Use the reviewed mask only to compute a physical nodule-center coordinate and validate that it maps inside the paired scan. Convert NIfTI RAS coordinates to the FMCIB input’s LPS convention. The mask itself is **not** supplied as a classifier channel.
3. Use the official pretrained FMCIB pipeline to extract a fixed 4,096-value embedding from the nodule-centered CT crop. FMCIB owns its crop, intensity, and resampling transforms; this code does not add a competing HU window or fine-tune its encoder.
4. Fit an L2-regularized logistic regression on FMCIB embeddings. Compare it with log mask-equivalent diameter, the existing 181-feature mask radiomics model (L1, fold-local |r| ≥ 0.90 pruning with size protected), and image-plus-size models. All imputing, scaling, correlation pruning, and regularization selection occur inside the training folds.

The cohort tables, CT scans, reviewed masks, FMCIB weights, and generated outputs belong outside Git. The handoff ZIP contains mask/table exports but not the full CT scans or DVC-restored model weights. Obtain the approved local data and weights through the project’s documented DVC workflow before running extraction.

Sources used by the project handoff include Gong et al., *NLST-New-lesion-LongCT*, TCIA (2025), doi:10.7937/eyvh-ag54; Pai et al., *Foundation model for cancer imaging biomarkers*, *Nature Machine Intelligence* (2024), doi:10.1038/s42256-024-00807-9; and the TRIPOD+AI reporting guidance (2024), doi:10.1136/bmj-2023-078378. The handoff notes that no external validation or mask-perturbation reliability study is available.

## Python modules

- `src/preprocessing.py` — validated mask centroid calculation, NIfTI geometry checks, RAS-to-LPS conversion, and optional mask download helper.
- `src/dataset.py` — strict 72-row cohort validation, reviewed-mask/CT pairing, label-free FMCIB input generation, and embedding-table validation.
- `src/fmcib.py` — CLI for preparing CT-center inputs and calling the official frozen FMCIB encoder.
- `src/models.py` — size/radiomics/FMCIB input definitions and fold-local logistic-regression pipeline construction.
- `src/evaluate.py` — repeated nested participant-grouped cross-validation, paired participant bootstrap intervals, and fixed-threshold metrics.
- `src/explainability.py` — per-nodule out-of-fold error categories, trait summaries, and ROC/PR/probability-separation SVGs. FMCIB embeddings do not imply Grad-CAM pixel attribution.
- `src/train.py` — explicit evaluation command. Importing it does not fit a model or read study data.
- `src/app.py` — read-only local status page; it never loads CTs or runs predictions.

## Prepare FMCIB features

Use the 72-row output `reviewed_baseline_nodules_analysis.csv`, the corresponding `masks.csv`, and their matching CT files. For example, after restoring the project data and official FMCIB weights to local paths:

```bash
python -m src.fmcib prepare \
  --cohort-csv /path/to/results/analysis/reviewed_baseline_nodules_analysis.csv \
  --masks-csv /path/to/data/nodule_masks_and_radiomics/tables/masks.csv \
  --ct-root /path/to/NLST-New-lesion-LongCT \
  --mask-root /path/to/data/nodule_masks_and_radiomics \
  --output-csv work/fmcib_input.csv

python -m src.fmcib extract \
  --input-csv work/fmcib_input.csv \
  --weights /path/to/models/fmcib/model_weights.torch \
  --output-csv work/fmcib_embeddings.csv
```

The first CSV passed to FMCIB contains only an observation key, CT path, and physical center coordinates; it contains no group label or participant ID. The embedding output contains the observation key plus `pred_0` through `pred_4095`.

## Evaluate later, when the cohort inputs are ready

```bash
python -m src.train \
  --cohort-csv /path/to/results/analysis/reviewed_baseline_nodules_analysis.csv \
  --embeddings-csv work/fmcib_embeddings.csv \
  --output-dir outputs/baseline_72
```

The default design matches the baseline handoff: 5 outer participant-stratified folds, 3 inner folds, 10 repeated splits, `C ∈ {0.001, 0.01, 0.1, 1.0}`, and 1,000 participant bootstrap draws. The operating threshold is fixed at 0.5. Report mean fold AUROC (not a pooled ranking across separately fitted folds), average precision, sensitivity, specificity, PPV, NPV, Brier score, uncertainty, and paired differences from the size-only comparator.

Outputs include model metrics/settings, out-of-fold probabilities, one averaged held-out prediction per nodule, TP/FN/FP/TN case summaries, and separation figures. Review the case CSVs alongside the source CT/mask viewer. Interpret errors as cases for review, not explanations of radiologist behavior.

## Checks and local status page

```bash
pytest
python -m src.app --host 127.0.0.1 --port 8080
```

The tests exercise code contracts only; they do not load CT data, extract embeddings, or fit models. The status page at `http://127.0.0.1:8080` only displays an already-written summary.
