"""Run the nested participant-grouped FMCIB baseline experiment when authorized data are ready.

Importing this module performs no image loading, model fitting, or data exploration.
The CLI requires the 72-row reviewed-baseline cohort and its separately extracted
FMCIB embeddings; no synthetic-data fallback is provided.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.dataset import load_baseline_cohort, merge_fmcib_embeddings
from src.evaluate import (
    DEFAULT_BOOTSTRAPS,
    DEFAULT_C_VALUES,
    DEFAULT_INNER_FOLDS,
    DEFAULT_OUTER_FOLDS,
    DEFAULT_REPEATS,
    DEFAULT_SEED,
    DEFAULT_THRESHOLD,
    run_nested_grouped_cv,
)
from src.explainability import save_separation_svg, summarize_error_cases


def run_baseline_experiment(
    cohort_csv: str | Path,
    embeddings_csv: str | Path,
    output_dir: str | Path = "outputs/baseline_72",
    *,
    outer_folds: int = DEFAULT_OUTER_FOLDS,
    inner_folds: int = DEFAULT_INNER_FOLDS,
    repeats: int = DEFAULT_REPEATS,
    bootstrap_samples: int = DEFAULT_BOOTSTRAPS,
    threshold: float = DEFAULT_THRESHOLD,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Fit/evaluate comparison models and write local performance and error-case artifacts.

    This function is provided for later use on the approved local data. It is not
    called by import, tests, or the local status application.
    """
    cohort = load_baseline_cohort(cohort_csv)
    frame = merge_fmcib_embeddings(cohort, embeddings_csv)
    result = run_nested_grouped_cv(
        frame,
        outer_folds=outer_folds,
        inner_folds=inner_folds,
        repeats=repeats,
        bootstrap_samples=bootstrap_samples,
        c_values=DEFAULT_C_VALUES,
        threshold=threshold,
        seed=seed,
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result.performance.to_csv(output / "model_performance.csv", index=False)
    result.outer_fold_metrics.to_csv(output / "auc_by_repeat.csv", index=False)
    result.model_settings.to_csv(output / "model_settings.csv", index=False)
    result.out_of_fold_predictions.to_csv(output / "out_of_fold_predictions.csv", index=False)
    result.case_predictions.to_csv(output / "case_predictions.csv", index=False)
    case_summary = summarize_error_cases(result.case_predictions)
    case_summary.to_csv(output / "case_category_summary.csv", index=False)

    for model_name, filename in (
        ("FMCIB image (L2)", "separation_fmcib.svg"),
        ("FMCIB image + size (L2)", "separation_fmcib_plus_size.svg"),
        ("Size (L2)", "separation_size.svg"),
    ):
        cases = result.case_predictions.loc[result.case_predictions["model"].eq(model_name)]
        save_separation_svg(
            cases["true_label"].to_numpy(),
            cases["mean_probability_missed"].to_numpy(),
            output / filename,
            title=f"{model_name}: participant-held-out predictions",
        )

    summary = {
        "cohort": "reviewed-baseline nodules",
        "label_mapping": {"missed_baseline": 1, "reported_baseline": 0},
        "cohort_size": int(len(frame)),
        "participants": int(frame["participant_id"].nunique()),
        "missed_nodules": int(frame["group"].eq("missed_baseline").sum()),
        "reported_nodules": int(frame["group"].eq("reported_baseline").sum()),
        "image_encoder": "FMCIB pretrained; frozen weights; 4096-dimensional CT embedding",
        "validation": {
            "outer_grouped_folds": outer_folds,
            "inner_grouped_folds": inner_folds,
            "repeats": repeats,
            "participant_bootstrap_draws": bootstrap_samples,
            "threshold": threshold,
            "seed": seed,
            "regularization_C_values": list(DEFAULT_C_VALUES),
        },
        "interpretation_limit": (
            "Internal participant-grouped cross-validation only. Labels are retrospective "
            "baseline report status, not confirmed perceptual errors, cancer diagnoses, "
            "or evidence of clinical utility."
        ),
        "model_performance": json.loads(result.performance.to_json(orient="records")),
        "artifacts": [
            "model_performance.csv",
            "auc_by_repeat.csv",
            "model_settings.csv",
            "out_of_fold_predictions.csv",
            "case_predictions.csv",
            "case_category_summary.csv",
            "separation_fmcib.svg",
            "separation_fmcib_plus_size.svg",
            "separation_size.svg",
        ],
    }
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate pretrained FMCIB CT embeddings on the reviewed-baseline cohort"
    )
    parser.add_argument(
        "--cohort-csv", required=True, help="72-row reviewed baseline analysis table"
    )
    parser.add_argument(
        "--embeddings-csv", required=True, help="FMCIB observation_id + pred_0..pred_4095"
    )
    parser.add_argument("--output-dir", default="outputs/baseline_72")
    parser.add_argument("--outer-folds", type=int, default=DEFAULT_OUTER_FOLDS)
    parser.add_argument("--inner-folds", type=int, default=DEFAULT_INNER_FOLDS)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    summary = run_baseline_experiment(
        args.cohort_csv,
        args.embeddings_csv,
        args.output_dir,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        repeats=args.repeats,
        bootstrap_samples=args.bootstrap_samples,
        threshold=args.threshold,
        seed=args.seed,
    )
    print(
        f"Wrote participant-grouped evaluation for {summary['cohort_size']} nodules to "
        f"{Path(args.output_dir).resolve()}"
    )


if __name__ == "__main__":
    main()
