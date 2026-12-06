"""Baseline CT lung nodule analysis package for distinguishing missed vs. detected nodules."""

from src.dataset import (
    MissedNoduleDataset,
    NoduleManifestRecord,
    load_manifest_csv,
    patient_stratified_kfold,
    patient_stratified_split,
    save_manifest_csv,
)
from src.evaluate import (
    EvaluationReport,
    compute_binary_metrics,
    evaluate_predictions,
)
from src.explainability import (
    CaseAnalysisReport,
    analyze_predictions_and_cases,
    compute_3d_saliency_map,
    save_separation_svg,
)
from src.models import (
    DualScale3DCNN,
    MultiView25DBaseline,
    RadiomicsBaselineModel,
    extract_3d_radiomics_features,
)
from src.preprocessing import (
    NoduleSampleCrops,
    PreprocessConfig,
    augment_3d_crops,
    download_mask_file,
    extract_multiscale_nodule_crops,
    load_ct_volume,
    load_mask_volume,
    resample_mask_isotropic,
    resample_volume_isotropic,
    window_and_normalize_hu,
)

__all__ = [
    "PreprocessConfig",
    "NoduleSampleCrops",
    "download_mask_file",
    "load_ct_volume",
    "load_mask_volume",
    "resample_volume_isotropic",
    "resample_mask_isotropic",
    "window_and_normalize_hu",
    "extract_multiscale_nodule_crops",
    "augment_3d_crops",
    "NoduleManifestRecord",
    "MissedNoduleDataset",
    "save_manifest_csv",
    "load_manifest_csv",
    "patient_stratified_split",
    "patient_stratified_kfold",
    "extract_3d_radiomics_features",
    "RadiomicsBaselineModel",
    "MultiView25DBaseline",
    "DualScale3DCNN",
    "EvaluationReport",
    "compute_binary_metrics",
    "evaluate_predictions",
    "CaseAnalysisReport",
    "compute_3d_saliency_map",
    "analyze_predictions_and_cases",
    "save_separation_svg",
]
