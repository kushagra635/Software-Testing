"""Prepare label-free FMCIB inputs and extract fixed pretrained CT embeddings.

This module wraps the project's official ``fmcib.run.get_features`` interface.
It does not train or fine-tune FMCIB. The cohort label is deliberately absent
from the input manifest passed to the image model.
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from src.dataset import prepare_fmcib_input
from src.models import FMCIB_FEATURE_COLUMNS


def extract_fmcib_embeddings(
    input_csv: str | Path,
    weights_path: str | Path,
    output_csv: str | Path,
    batch_size: int = 1,
    num_workers: int = 0,
) -> Path:
    """Use official pretrained FMCIB weights to embed point-centered CT crops."""
    try:
        import pandas as pd
        import torch
        from fmcib.run import get_features
    except ImportError as exc:
        raise RuntimeError(
            "FMCIB extraction requires the project's FMCIB, PyTorch, and pandas environment"
        ) from exc

    source = Path(input_csv)
    weights = Path(weights_path)
    if not source.is_file():
        raise FileNotFoundError(f"FMCIB input CSV not found: {source}")
    if not weights.is_file():
        raise FileNotFoundError(
            f"FMCIB checkpoint not found: {weights}. Restore the approved project model weights first."
        )

    inputs = pd.read_csv(source)
    required = {"observation_id", "image_path", "coordX", "coordY", "coordZ"}
    missing = required - set(inputs.columns)
    if missing:
        raise ValueError(f"FMCIB input CSV is missing columns: {sorted(missing)}")
    if inputs["observation_id"].isna().any() or inputs["observation_id"].duplicated().any():
        raise ValueError("FMCIB observation IDs must be present and unique")
    if inputs[list(required - {"observation_id", "image_path"})].isna().any().any():
        raise ValueError("FMCIB center coordinates must be present")
    missing_images = [path for path in inputs["image_path"].astype(str) if not Path(path).is_file()]
    if missing_images:
        raise FileNotFoundError(
            f"CT image path(s) are missing; first missing path: {missing_images[0]}"
        )
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers cannot be negative")

    with torch.inference_mode():
        extracted = get_features(
            str(source),
            weights_path=str(weights),
            batch_size=batch_size,
            num_workers=num_workers,
        )
    required_output = {"observation_id", *FMCIB_FEATURE_COLUMNS}
    missing_output = required_output - set(extracted.columns)
    if missing_output:
        raise ValueError(
            f"FMCIB returned an incomplete embedding table: {sorted(missing_output)[:8]}"
        )
    if extracted["observation_id"].isna().any() or extracted["observation_id"].duplicated().any():
        raise ValueError("FMCIB output observation IDs must be unique")
    feature_values = extracted[list(FMCIB_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    if feature_values.shape != (len(inputs), 4096) or not np.isfinite(feature_values).all():
        raise ValueError("FMCIB output must contain one finite 4,096-value row per input")
    if set(extracted["observation_id"].astype(str)) != set(inputs["observation_id"].astype(str)):
        raise ValueError("FMCIB output IDs do not exactly match the input IDs")

    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep only the row key and image embeddings; never export labels or scan paths here.
    extracted[["observation_id", *FMCIB_FEATURE_COLUMNS]].to_csv(output, index=False)
    runtime = {
        "model": "FMCIB pretrained image encoder (weights frozen)",
        "embedding_dimension": len(FMCIB_FEATURE_COLUMNS),
        "rows": len(inputs),
        "torch_version": str(torch.__version__),
        "fmcib_version": _package_version("foundation-cancer-image-biomarker"),
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
    }
    output.with_name("fmcib_runtime.json").write_text(
        json.dumps(runtime, indent=2), encoding="utf-8"
    )
    return output


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare and extract pretrained FMCIB CT embeddings"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser(
        "prepare", help="make mask-centered, label-free input rows for the 72 baseline nodules"
    )
    prepare.add_argument("--cohort-csv", required=True)
    prepare.add_argument("--masks-csv", required=True)
    prepare.add_argument("--ct-root", required=True)
    prepare.add_argument("--mask-root", required=True)
    prepare.add_argument("--output-csv", default="work/fmcib_input.csv")

    extract = commands.add_parser("extract", help="extract fixed FMCIB embeddings from CT images")
    extract.add_argument("--input-csv", required=True)
    extract.add_argument("--weights", required=True)
    extract.add_argument("--output-csv", default="work/fmcib_embeddings.csv")
    extract.add_argument("--batch-size", type=int, default=1)
    extract.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    if args.command == "prepare":
        output = prepare_fmcib_input(
            args.cohort_csv,
            args.masks_csv,
            args.ct_root,
            args.mask_root,
            args.output_csv,
        )
    else:
        output = extract_fmcib_embeddings(
            args.input_csv,
            args.weights,
            args.output_csv,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
