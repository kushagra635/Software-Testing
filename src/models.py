"""Small classifiers over fixed FMCIB image embeddings for the reviewed-baseline study.

FMCIB is the image model: its pretrained weights are frozen and convert the CT
patch around a known nodule into 4,096 features. A regularized logistic model
is fitted on those features; the CNN itself is not fine-tuned. This keeps the
number of learned parameters appropriate for the small missed group.
"""

from __future__ import annotations

import numpy as np

FMCIB_FEATURE_COLUMNS = tuple(f"pred_{index}" for index in range(4096))
SIZE_FEATURE = "roi_equivalent_diameter_mm"


class CorrelationFilter:
    """Sklearn-compatible fold-local filter for highly correlated radiomics."""

    def __init__(
        self,
        feature_names: tuple[str, ...],
        protected: tuple[str, ...] = (),
        threshold: float = 0.90,
    ) -> None:
        self.feature_names = feature_names
        self.protected = protected
        self.threshold = threshold

    def get_params(self, deep: bool = True) -> dict[str, object]:
        return {
            "feature_names": self.feature_names,
            "protected": self.protected,
            "threshold": self.threshold,
        }

    def set_params(self, **params) -> CorrelationFilter:
        for key, value in params.items():
            if key not in self.get_params():
                raise ValueError(f"Unknown correlation-filter parameter: {key}")
            setattr(self, key, value)
        return self

    def fit(self, values: np.ndarray, y=None) -> CorrelationFilter:
        matrix = np.asarray(values, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.feature_names):
            raise ValueError("Correlation-filter feature names do not match the input matrix")
        with np.errstate(divide="ignore", invalid="ignore"):
            correlation = np.corrcoef(matrix, rowvar=False)
        correlation = np.atleast_2d(np.nan_to_num(correlation, nan=0.0))
        priority = [
            index for index, name in enumerate(self.feature_names) if name in self.protected
        ] + [index for index, name in enumerate(self.feature_names) if name not in self.protected]
        kept: list[int] = []
        for index in priority:
            if not any(abs(correlation[index, previous]) >= self.threshold for previous in kept):
                kept.append(index)
        self.keep_indices_ = np.asarray(sorted(kept), dtype=int)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if not hasattr(self, "keep_indices_"):
            raise RuntimeError("CorrelationFilter must be fitted before transform")
        return np.asarray(values, dtype=np.float64)[:, self.keep_indices_]

    def fit_transform(self, values: np.ndarray, y=None) -> np.ndarray:
        return self.fit(values, y=y).transform(values)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        names = self.feature_names if input_features is None else input_features
        return np.asarray(names, dtype=object)[self.keep_indices_]


def build_model_inputs(frame):
    """Return the prespecified size, radiomics, and FMCIB comparison inputs.

    Labels, IDs, paths, mask-review notes, and scan metadata are not predictors.
    The segmentation mask contributes to the optional radiomics comparator and
    supplies the center point used during FMCIB crop extraction.
    """
    import pandas as pd

    from src.dataset import BASELINE_GROUP_LABELS

    if not set(FMCIB_FEATURE_COLUMNS).issubset(frame.columns):
        raise ValueError("The cohort must be joined to all 4,096 FMCIB features")
    if SIZE_FEATURE not in frame:
        raise ValueError(f"Missing size comparator {SIZE_FEATURE!r}")
    radiomics_columns = [column for column in frame if column.startswith("bl_")]
    if len(radiomics_columns) != 181:
        raise ValueError(
            f"Expected 181 baseline radiomics features; found {len(radiomics_columns)}"
        )

    size_values = np.asarray(frame[SIZE_FEATURE], dtype=np.float64)
    if not np.isfinite(size_values).all() or np.any(size_values <= 0):
        raise ValueError("Mask-derived equivalent diameter must be finite and positive")

    size = pd.DataFrame({"log_roi_equivalent_diameter_mm": np.log(size_values)}, index=frame.index)
    radiomics = frame[radiomics_columns].apply(pd.to_numeric, errors="coerce")
    fmcib = frame[list(FMCIB_FEATURE_COLUMNS)].apply(pd.to_numeric, errors="coerce")

    inputs = {
        "Size (L2)": (size, "l2", False, ()),
        "Radiomics (L1)": (radiomics, "l1", True, ()),
        "Size + radiomics (L1)": (
            pd.concat([size, radiomics], axis=1),
            "l1",
            True,
            ("log_roi_equivalent_diameter_mm",),
        ),
        "FMCIB image (L2)": (fmcib, "l2", False, ()),
        "FMCIB image + size (L2)": (pd.concat([size, fmcib], axis=1), "l2", False, ()),
    }
    if set(BASELINE_GROUP_LABELS) != {"missed_baseline", "reported_baseline"}:
        raise RuntimeError("Unexpected baseline label mapping")
    return inputs


def make_logistic_pipeline(
    penalty: str,
    c_value: float,
    seed: int = 2026,
    *,
    feature_names: tuple[str, ...] = (),
    correlation_prune: bool = False,
    protected_features: tuple[str, ...] = (),
):
    """Build fold-local imputation/scaling and a regularized logistic classifier."""
    if penalty not in {"l1", "l2"}:
        raise ValueError("penalty must be 'l1' or 'l2'")
    if c_value <= 0:
        raise ValueError("C must be positive")

    try:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError(
            "Nested model evaluation requires scikit-learn; install the analysis extra"
        ) from exc

    classifier = LogisticRegression(
        C=c_value,
        solver="liblinear" if penalty == "l1" else "lbfgs",
        l1_ratio=1.0 if penalty == "l1" else 0.0,
        intercept_scaling=100 if penalty == "l1" else 1,
        max_iter=10000,
        random_state=seed,
    )
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if correlation_prune:
        if not feature_names:
            raise ValueError("feature_names are required when correlation pruning is enabled")
        steps.append(
            (
                "correlation",
                CorrelationFilter(feature_names, protected=protected_features, threshold=0.90),
            )
        )
    steps.extend([("scale", StandardScaler()), ("model", classifier)])
    return Pipeline(steps)
