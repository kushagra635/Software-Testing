"""Explicit full workflow from reviewed baseline masks to FMCIB evaluation.

Nothing runs on import. The workflow is called only by an explicit CLI command
or local dashboard button after the user supplies the full CT root and approved
FMCIB checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

from src.dataset import prepare_fmcib_input, select_reviewed_baseline_cohort
from src.fmcib import extract_fmcib_embeddings
from src.train import run_baseline_experiment


def run_full_fmcib_workflow(
    organized_data_root: str | Path,
    ct_root: str | Path,
    weights_path: str | Path,
    *,
    output_root: str | Path,
    on_stage: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Prepare the 72-row analysis table, extract FMCIB embeddings, and evaluate models."""

    def stage(message: str) -> None:
        if on_stage is not None:
            on_stage(message)

    data_root = Path(organized_data_root).resolve()
    ct_directory = Path(ct_root).resolve()
    checkpoint = Path(weights_path).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"OrganizedData directory not found: {data_root}")
    if not ct_directory.is_dir():
        raise FileNotFoundError(f"Full NLST CT directory not found: {ct_directory}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Approved FMCIB weights not found: {checkpoint}")

    data_06 = data_root / "data" / "06_nodule_masks_and_radiomics"
    reviewed_csv = data_06 / "tables" / "reviewed_baseline_nodules.csv"
    masks_csv = data_06 / "tables" / "masks.csv"
    if not reviewed_csv.is_file() or not masks_csv.is_file():
        raise FileNotFoundError("OrganizedData reviewed baseline tables are missing")

    output = Path(output_root).resolve()
    work = output / "work"
    results = output / "baseline_72"
    work.mkdir(parents=True, exist_ok=True)

    stage("Applying reviewed-mask exclusions and prespecified duplicate decisions")
    cohort_csv = work / "reviewed_baseline_model_cohort.csv"
    select_reviewed_baseline_cohort(
        reviewed_csv,
        output_csv=cohort_csv,
    )

    stage("Pairing each reviewed mask with its baseline CT and mask-center coordinates")
    input_csv = prepare_fmcib_input(
        cohort_csv,
        masks_csv,
        ct_directory,
        data_06,
        work / "fmcib_input.csv",
    )

    stage("Extracting fixed pretrained FMCIB embeddings from CT crops")
    embeddings_csv = extract_fmcib_embeddings(
        input_csv,
        checkpoint,
        work / "fmcib_embeddings.csv",
        batch_size=1,
        num_workers=0,
    )

    stage("Running nested participant-grouped model evaluation and case review")
    summary = run_baseline_experiment(
        cohort_csv,
        embeddings_csv,
        results,
    )
    summary["workflow"] = "completed"
    summary["results_directory"] = str(results)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run reviewed-baseline FMCIB extraction and participant-grouped evaluation"
    )
    parser.add_argument("--organized-data-root", required=True)
    parser.add_argument("--ct-root", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output-root", default=".")
    args = parser.parse_args()
    summary = run_full_fmcib_workflow(
        args.organized_data_root,
        args.ct_root,
        args.weights,
        output_root=args.output_root,
        on_stage=print,
    )
    print(f"Completed evaluation: {summary['results_directory']}")


if __name__ == "__main__":
    main()
