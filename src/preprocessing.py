"""Geometry-preserving ROI preparation for reviewed baseline CT masks.

FMCIB owns CT intensity normalization, resampling, and crop preprocessing. This
module only uses an aligned reviewed mask to find the nodule center in physical
coordinates, then checks that point against the corresponding CT geometry.
Masks are not model input channels.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np


def world_center_lps_from_mask(
    mask_ijk: np.ndarray,
    mask_affine_ras: np.ndarray,
    ct_affine_ras: np.ndarray,
    ct_shape_ijk: tuple[int, int, int],
) -> tuple[float, float, float]:
    """Return the mask centroid in LPS mm after checking it lies on the paired CT.

    NIfTI affines map voxel coordinates to RAS+ physical coordinates. FMCIB's
    input convention in this project is physical LPS, so the R and A axes are
    negated. Voxel coordinates use the NIfTI ``(i, j, k)`` array order.
    """
    mask = np.asarray(mask_ijk)
    mask_affine = np.asarray(mask_affine_ras, dtype=np.float64)
    ct_affine = np.asarray(ct_affine_ras, dtype=np.float64)

    if mask.ndim != 3:
        raise ValueError(f"Expected a 3D segmentation mask, got shape {mask.shape}")
    if mask_affine.shape != (4, 4) or ct_affine.shape != (4, 4):
        raise ValueError("Mask and CT affines must both have shape (4, 4)")
    if len(ct_shape_ijk) != 3 or any(int(size) <= 0 for size in ct_shape_ijk):
        raise ValueError(f"Expected a positive 3D CT shape, got {ct_shape_ijk}")

    foreground = np.argwhere(mask > 0)
    if foreground.size == 0:
        raise ValueError("Segmentation mask is empty")

    center_ijk = foreground.mean(axis=0)
    center_h = np.append(center_ijk, 1.0)
    center_ras = (mask_affine @ center_h)[:3]
    try:
        center_ct_ijk = (np.linalg.inv(ct_affine) @ np.append(center_ras, 1.0))[:3]
    except np.linalg.LinAlgError as exc:
        raise ValueError("CT affine is singular") from exc

    upper = np.asarray(ct_shape_ijk, dtype=np.float64) - 1.0
    if (
        not np.isfinite(center_ct_ijk).all()
        or np.any(center_ct_ijk < -1e-3)
        or np.any(center_ct_ijk > upper + 1e-3)
    ):
        raise ValueError("Mask centroid falls outside its paired CT volume")

    center_lps = center_ras * np.array([-1.0, -1.0, 1.0])
    return tuple(float(value) for value in center_lps)


def load_mask_centroid_lps(
    mask_path: str | Path,
    ct_path: str | Path,
) -> tuple[float, float, float]:
    """Load a NIfTI mask and CT geometry and return the nodule center in physical LPS mm."""
    try:
        import nibabel as nib
    except ImportError as exc:
        raise RuntimeError(
            "NIfTI mask preparation requires nibabel; install the medical extra"
        ) from exc

    mask_img = nib.load(str(mask_path))
    ct_img = nib.load(str(ct_path))
    if len(mask_img.shape) != 3 or len(ct_img.shape) != 3:
        raise ValueError("Expected a 3D NIfTI mask and a 3D NIfTI CT")
    mask = np.asanyarray(mask_img.dataobj)
    return world_center_lps_from_mask(
        mask,
        mask_img.affine,
        ct_img.affine,
        tuple(int(value) for value in ct_img.shape),
    )


def download_mask_file(
    url: str,
    destination: str | Path,
    timeout: int = 60,
    overwrite: bool = False,
) -> Path:
    """Download a mask file over HTTP(S), caching it at ``destination``.

    The baseline analysis should use the reviewed cohort masks from the handoff.
    This helper is available for authorized, matching mask sources; it does not
    select or substitute masks automatically.
    """
    if urlparse(url).scheme not in {"http", "https"}:
        raise ValueError("Mask URL must use http or https")

    target = Path(destination)
    if target.exists() and not overwrite:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "lung-nodule-research/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        target.write_bytes(response.read())
    return target
