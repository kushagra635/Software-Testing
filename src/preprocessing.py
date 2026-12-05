"""CT image preprocessing for distinguishing missed vs. detected lung nodules.

Implements:
1. NIfTI / DICOM / NumPy 3D CT volume loading
2. Isotropic voxel resampling (e.g., 1.0 x 1.0 x 1.0 mm^3)
3. Hounsfield Unit (HU) lung windowing [-1000, +400 HU] and normalization
4. Multi-scale 3D patch extraction (tight local nodule crop + wider anatomical context crop)
5. 2.5D orthogonal slice & Maximum Intensity Projection (MIP) extraction
6. 3D data augmentations (flips, 90-degree rotations, translation jitter, Gaussian noise)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for CT volume preparation and multi-scale patch extraction."""

    target_spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0)
    hu_min: float = -1000.0
    hu_max: float = 400.0
    normalization: Literal["zero_to_one", "zscore"] = "zero_to_one"
    local_shape: tuple[int, int, int] = (32, 32, 32)
    context_extract_shape: tuple[int, int, int] = (64, 64, 64)
    context_output_shape: tuple[int, int, int] = (32, 32, 32)
    mip_slab_voxels: int = 8
    max_jitter_voxels: int = 3


@dataclass
class NoduleSampleCrops:
    """Prepared multi-scale representations for a single candidate lung nodule."""

    local_crop: np.ndarray  # shape: (D, H, W), e.g. (32, 32, 32), float32 in [0, 1]
    context_crop: np.ndarray  # shape: (D, H, W), e.g. (32, 32, 32), float32 in [0, 1]
    views_25d: np.ndarray  # shape: (6, H, W) -> [axial, coronal, sagittal, mip_ax, mip_cor, mip_sag]
    rel_coords_zyx: np.ndarray  # shape: (3,), normalized relative position in [0, 1]^3


def load_ct_volume(
    path: str | Path,
) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]:
    """Load a 3D CT scan from .npy, .npz, NIfTI (.nii/.nii.gz), or DICOM file/directory.

    Returns:
        volume_zyx: 3D float32 array in (Z, Y, X) axis order (Hounsfield Units)
        spacing_zyx: Voxel spacing (dz, dy, dx) in millimeters
        origin_zyx: World origin (oz, oy, ox) in millimeters
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"CT volume path does not exist: {file_path}")

    suffixes = "".join(file_path.suffixes).lower()

    if suffixes == ".npy":
        vol = np.load(file_path).astype(np.float32)
        if vol.ndim != 3:
            raise ValueError(f"Expected 3D CT volume in {file_path}, got shape {vol.shape}")
        return vol, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)

    if suffixes == ".npz":
        data = np.load(file_path)
        vol = data["volume"].astype(np.float32)
        spacing = (
            tuple(float(x) for x in data["spacing_zyx"])
            if "spacing_zyx" in data
            else (1.0, 1.0, 1.0)
        )
        origin = (
            tuple(float(x) for x in data["origin_zyx"])
            if "origin_zyx" in data
            else (0.0, 0.0, 0.0)
        )
        return vol, (spacing[0], spacing[1], spacing[2]), (origin[0], origin[1], origin[2])

    # Prefer SimpleITK for DICOM directories or NIfTI volumes when available
    try:
        import SimpleITK as sitk

        if file_path.is_dir():
            reader = sitk.ImageSeriesReader()
            series_ids = reader.GetGDCMSeriesIDs(str(file_path))
            if not series_ids:
                raise ValueError(f"No DICOM series found in directory: {file_path}")
            dicom_names = reader.GetGDCMSeriesFileNames(str(file_path), series_ids[0])
            reader.SetFileNames(dicom_names)
            img = reader.Execute()
        else:
            img = sitk.ReadImage(str(file_path))

        vol_zyx = sitk.GetArrayFromImage(img).astype(np.float32)
        spacing_xyz = img.GetSpacing()
        origin_xyz = img.GetOrigin()
        spacing_zyx = (float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0]))
        origin_zyx = (float(origin_xyz[2]), float(origin_xyz[1]), float(origin_xyz[0]))
        return vol_zyx, spacing_zyx, origin_zyx
    except ImportError:
        pass

    # Fallback to NiBabel for .nii / .nii.gz
    if suffixes.endswith(".nii") or suffixes.endswith(".nii.gz"):
        import nibabel as nib

        nii = nib.load(str(file_path))
        data_xyz = np.asarray(nii.get_fdata(), dtype=np.float32)
        vol_zyx = np.transpose(data_xyz, (2, 1, 0))
        zooms_xyz = nii.header.get_zooms()[:3]
        spacing_zyx = (float(zooms_xyz[2]), float(zooms_xyz[1]), float(zooms_xyz[0]))
        affine = nii.affine
        origin_zyx = (float(affine[2, 3]), float(affine[1, 3]), float(affine[0, 3]))
        return vol_zyx, spacing_zyx, origin_zyx

    raise ValueError(f"Unsupported CT file format for {file_path}")


def resize_3d_trilinear(volume: np.ndarray, output_shape: tuple[int, int, int]) -> np.ndarray:
    """Resize a 3D array (Z, Y, X) to output_shape using separable 1D linear interpolation."""
    in_z, in_y, in_x = volume.shape
    out_z, out_y, out_x = output_shape

    if (in_z, in_y, in_x) == (out_z, out_y, out_x):
        return volume.astype(np.float32, copy=True)

    def _interp_axis0(arr: np.ndarray, new_len: int) -> np.ndarray:
        old_len = arr.shape[0]
        if old_len == new_len:
            return arr
        if old_len == 1:
            return np.repeat(arr, new_len, axis=0)
        coords = np.linspace(0.0, old_len - 1.0, new_len, dtype=np.float32)
        idx0 = np.floor(coords).astype(np.int64)
        idx1 = np.minimum(idx0 + 1, old_len - 1)
        weight = (coords - idx0).reshape((-1,) + (1,) * (arr.ndim - 1))
        return (1.0 - weight) * arr[idx0] + weight * arr[idx1]

    out = _interp_axis0(volume.astype(np.float32, copy=False), out_z)
    out = np. moveaxis(_interp_axis0(np.moveaxis(out, 1, 0), out_y), 0, 1)
    out = np.moveaxis(_interp_axis0(np.moveaxis(out, 2, 0), out_x), 0, 2)
    return out.astype(np.float32, copy=False)


def resample_volume_isotropic(
    volume_zyx: np.ndarray,
    current_spacing_zyx: tuple[float, float, float],
    target_spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Resample a 3D CT volume to uniform isotropic voxel spacing (default 1x1x1 mm^3)."""
    if np.allclose(current_spacing_zyx, target_spacing_zyx, atol=1e-3):
        return volume_zyx.astype(np.float32, copy=True)

    scale_factors = np.array(current_spacing_zyx, dtype=np.float64) / np.array(
        target_spacing_zyx, dtype=np.float64
    )
    new_shape = tuple(
        max(1, int( round(dim * scale)))
        for dim, scale in zip(volume_zyx.shape, scale_factors)
    )
    return resize_3d_trilinear(volume_zyx, new_shape)


def window_and_normalize_hu(
    volume_zyx: np.ndarray,
    hu_min: float = -1000.0,
    hu_max: float = 400.0,
    mode: Literal["zero_to_one", "zscore"] = "zero_to_one",
) -> np.ndarray:
    """Clip CT Hounsfield Units to standard lung window and normalize intensity values."""
    if hu_max <= hu_min:
        raise ValueError(f"hu_max ({hu_max}) must be greater than hu_min ({hu_min})")

    clipped = np.clip(volume_zyx.astype(np.float32), hu_min, hu_max)
    norm_01 = (clipped - hu_min) / (hu_max - hu_min)

    if mode == "zero_to_one":
        return norm_01.astype(np.float32)
    if mode == "zscore":
        mean = float(np.mean(norm_01))
        std = float(np.std(norm_01))
        return ((norm_01 - mean) / max(std, 1e-6)).astype(np.float32)

    raise ValueError(f"Unknown normalization mode: {mode}")


def extract_3d_patch(
    volume_zyx: np.ndarray,
    center_zyx: tuple[float, float, float] | np.ndarray,
    patch_shape: tuple[int, int, int],
    pad_value: float = 0.0,
) -> np.ndarray:
    """Extract a 3D patch of shape `patch_shape` centered at `center_zyx` with boundary padding."""
    cz, cy, cx = [int(round(float(c))) for c in center_zyx]
    dz, dy, dx = patch_shape
    vz, vy, vx = volume_zyx.shape

    z0, y0, x0 = cz - dz // 2, cy - dy // 2, cx - dx // 2
    z1, y1, x1 = z0 + dz, y0 + dy, x0 + dx

    src_z0, src_y0, src_x0 = max(0, z0), max(0, y0), max(0, x0)
    src_z1, src_y1, src_x1 = min(vz, z1), min(vy, y1), min(vx, x1)

    patch = np.full(patch_shape, pad_value, dtype=np.float32)

    dst_z0 = src_z0 - z0
    dst_y0 = src_y0 - y0
    dst_x0 = src_x0 - x0
    dst_z1 = dst_z0 + max(0, src_z1 - src_z0)
    dst_y1 = dst_y0 + max(0, src_y1 - src_y0)
    dst_x1 = dst_x0 + max(0, src_x1 - src_x0)

    if src_z1 > src_z0 and src_y1 > src_y0 and src_x1 > src_x0:
        patch[dst_z0:dst_z1, dst_y0:dst_y1, dst_x0:dst_x1] = volume_zyx[
            src_z0:src_z1, src_y0:src_y1, src_x0:src_x1
        ]

    return patch


def extract_25d_views(local_crop: np.ndarray, mip_slab_voxels: int = 8) -> np.ndarray:
    """Extract 6-channel 2.5D representation: orthogonal central slices + slab MIPs.

    Channels:
        0: Central axial slice (Z-mid)
        1: Central coronal slice (Y-mid)
        2: Central sagittal slice (X-mid)
        3: Axial Maximum Intensity Projection (MIP) across central slab
        4: Coronal MIP across central slab
        5: Sagittal MIP across central slab
    """
    dz, dy, dx = local_crop.shape
    if not (dz == dy == dx):
        target = max(dz, dy, dx)
        local_crop = resize_3d_trilinear(local_crop, (target, target, target))
        dz = dy = dx = target

    mz, my, mx = dz // 2, dy // 2, dx // 2
    half_slab = max(1, mip_slab_voxels // 2)

    axial_slice = local_crop[mz, :, :]
    coronal_slice = local_crop[:, my, :]
    sagittal_slice = local_crop[:, :, mx]

    z0, z1 = max(0, mz - half_slab), min(dz, mz + half_slab)
    y0, y1 = max(0, my - half_slab), min(dy, my + half_slab)
    x0, x1 = max(0, mx - half_slab), min(dx, mx + half_slab)

    axial_mip = np.max(local_crop[z0:z1, :, :], axis=0)
    coronal_mip = np.max(local_crop[:, y0:y1, :], axis=1)
    sagittal_mip = np.max(local_crop[:, :, x0:x1], axis=2)

    return np.stack(
        [axial_slice, coronal_slice, sagittal_slice, axial_mip, coronal_mip, sagittal_mip],
        axis=0,
    ).astype(np.float32)


def extract_multiscale_nodule_crops(
    volume_zyx: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    center_zyx: tuple[float, float, float] | np.ndarray,
    config: PreprocessConfig | None = None,
    center_offset_zyx: tuple[int, int, int] = (0, 0, 0),
) -> NoduleSampleCrops:
    """Prepare isotropic, lung-windowed multi-scale 3D crops and 2.5D views around a nodule.

    To avoid resampling an entire 512x512x400 CT volume when extracting a single nodule,
    this function crops a physical bounding box around the nodule first, resamples that
    subvolume to isotropic spacing, applies lung HU windowing, and extracts the local
    and contextual patches.
    """
    cfg = config or PreprocessConfig()
    vz, vy, vx = volume_zyx.shape
    cz, cy, cx = [float(c) for c in center_zyx]

    rel_coords = np.array(
        [
            np.clip(cz / max(vz - 1, 1), 0.0, 1.0),
            np.clip(cy / max(vy - 1, 1), 0.0, 1.0),
            np.clip(cx / max(vx - 1, 1), 0.0, 1.0),
        ],
        dtype=np.float32,
    )

    # Physical size needed in mm for the wider context crop + jitter margin
    margin_mm = np.array(cfg.context_extract_shape, dtype=np.float64) * np.array(
        cfg.target_spacing_zyx, dtype=np.float64
    ) + 12.0
    raw_box_voxels = tuple(
        int(np.ceil(m_mm / max(sp, 0.1)))
        for m_mm, sp in zip(margin_mm, spacing_zyx)
    )

    raw_subvol = extract_3d_patch(
        volume_zyx,
        center_zyx=(cz, cy, cx),
        patch_shape=raw_box_voxels,
        pad_value=cfg.hu_min,
    )

    iso_subvol = resample_volume_isotropic(
        raw_subvol,
        current_spacing_zyx=spacing_zyx,
        target_spacing_zyx=cfg.target_spacing_zyx,
    )
    norm_subvol = window_and_normalize_hu(
        iso_subvol,
        hu_min=cfg.hu_min,
        hu_max=cfg.hu_max,
        mode=cfg.normalization,
    )

    iso_center = (
        norm_subvol.shape[0] // 2 + int(center_offset_zyx[0]),
        norm_subvol.shape[1] // 2 + int(center_offset_zyx[1]),
        norm_subvol.shape[2] // 2 + int(center_offset_zyx[2]),
    )

    local_crop = extract_3d_patch(
        norm_subvol,
        center_zyx=iso_center,
        patch_shape=cfg.local_shape,
        pad_value=0.0,
    )
    context_raw = extract_3d_patch(
        norm_subvol,
        center_zyx=iso_center,
        patch_shape=cfg.context_extract_shape,
        pad_value=0.0,
    )
    context_crop = resize_3d_trilinear(context_raw, cfg.context_output_shape)
    views_25d = extract_25d_views(local_crop, mip_slab_voxels=cfg.mip_slab_voxels)

    return NoduleSampleCrops(
        local_crop=local_crop,
        context_crop=context_crop,
        views_25d=views_25d,
        rel_coords_zyx=rel_coords,
    )


def augment_3d_crops(
    sample: NoduleSampleCrops,
    rng: np.random.Generator,
    noise_std: float = 0.015,
    mip_slab_voxels: int = 8,
) -> NoduleSampleCrops:
    """Apply 3D spatial flips, 90-degree axial rotations, and mild Gaussian noise.

    Intensity scaling is intentionally avoided because Hounsfield Unit values have
    direct physical meaning (air vs. ground-glass vs. solid soft-tissue density).
    """
    local = sample.local_crop.copy()
    context = sample.context_crop.copy()
    coords = sample.rel_coords_zyx.copy()

    # Random 3D axis flips
    for axis in (0, 1, 2):
        if rng.random() < 0.5:
            local = np.flip(local, axis=axis)
            context = np.flip(context, axis=axis)
            coords[axis] = 1.0 - coords[axis]

    # Random 90-degree rotations in the axial (Y, X) plane
    k_rot = int(rng.integers(0, 4))
    if k_rot > 0:
        local = np.rot90(local, k=k_rot, axes=(1, 2))
        context = np.rot90(context, k=k_rot, axes=(1, 2))

    # Mild Gaussian detector noise
    if noise_std > 0:
        local = np.clip(
            local + rng.normal(0.0, noise_std, size=local.shape).astype(np.float32),
            0.0,
            1.0,
        )
        context = np.clip(
            context + rng.normal(0.0, noise_std, size=context.shape).astype(np.float32),
            0.0,
            1.0,
        )

    local = np.ascontiguousarray(local, dtype=np.float32)
    context = np.ascontiguousarray(context, dtype=np.float32)
    views_25d = extract_25d_views(local, mip_slab_voxels=mip_slab_voxels)

    return NoduleSampleCrops(
        local_crop=local,
        context_crop=context,
        views_25d=views_25d,
        rel_coords_zyx=coords,
    )
