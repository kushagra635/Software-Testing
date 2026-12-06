"""Dataset manifest loader, online mask resolution, and patient-level stratified splitting."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from src.preprocessing import (
    NoduleSampleCrops,
    PreprocessConfig,
    augment_3d_crops,
    extract_multiscale_nodule_crops,
    load_ct_volume,
    load_mask_volume,
)


@dataclass
class NoduleManifestRecord:
    """Metadata, CT path, and local/online segmentation mask reference for a lung nodule."""

    nodule_id: str
    patient_id: str
    label: int  # 1 = Missed during clinical interpretation, 0 = Correctly detected
    center_zyx: tuple[float, float, float]
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0)
    volume_path: str | None = None
    mask_path: str | None = None
    mask_url: str | None = None
    diameter_mm: float = 8.0
    attenuation_type: str = "solid"  # "solid", "part_solid", "ground_glass"
    location_zone: str = "peripheral"  # "peripheral", "central", "juxtavascular", "juxtapleural"
    slice_thickness_mm: float = 1.0
    clinical_note: str = ""

    @property
    def size_group(self) -> str:
        if self.diameter_mm < 6.0:
            return "<6mm"
        if self.diameter_mm <= 10.0:
            return "6-10mm"
        return ">10mm"

    @property
    def slice_thickness_group(self) -> str:
        return "thin_<=1.5mm" if self.slice_thickness_mm <= 1.5 else "thick_>1.5mm"


def save_manifest_csv(records: list[NoduleManifestRecord], csv_path: str | Path) -> None:
    """Save a list of NoduleManifestRecord items to a CSV manifest file."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "nodule_id",
        "patient_id",
        "label",
        "center_z",
        "center_y",
        "center_x",
        "spacing_z",
        "spacing_y",
        "spacing_x",
        "volume_path",
        "mask_path",
        "mask_url",
        "diameter_mm",
        "attenuation_type",
        "location_zone",
        "slice_thickness_mm",
        "clinical_note",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "nodule_id": r.nodule_id,
                    "patient_id": r.patient_id,
                    "label": int(r.label),
                    "center_z": r.center_zyx[0],
                    "center_y": r.center_zyx[1],
                    "center_x": r.center_zyx[2],
                    "spacing_z": r.spacing_zyx[0],
                    "spacing_y": r.spacing_zyx[1],
                    "spacing_x": r.spacing_zyx[2],
                    "volume_path": r.volume_path or "",
                    "mask_path": r.mask_path or "",
                    "mask_url": r.mask_url or "",
                    "diameter_mm": r.diameter_mm,
                    "attenuation_type": r.attenuation_type,
                    "location_zone": r.location_zone,
                    "slice_thickness_mm": r.slice_thickness_mm,
                    "clinical_note": r.clinical_note,
                }
            )


def load_manifest_csv(csv_path: str | Path) -> list[NoduleManifestRecord]:
    """Load NoduleManifestRecord items from a CSV manifest file."""
    path = Path(csv_path)
    records: list[NoduleManifestRecord] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(
                NoduleManifestRecord(
                    nodule_id=str(row["nodule_id"]),
                    patient_id=str(row["patient_id"]),
                    label=int(row["label"]),
                    center_zyx=(
                        float(row["center_z"]),
                        float(row["center_y"]),
                        float(row["center_x"]),
                    ),
                    spacing_zyx=(
                        float(row.get("spacing_z", 1.0)),
                        float(row.get("spacing_y", 1.0)),
                        float(row.get("spacing_x", 1.0)),
                    ),
                    volume_path=row.get("volume_path") or None,
                    mask_path=row.get("mask_path") or None,
                    mask_url=row.get("mask_url") or None,
                    diameter_mm=float(row.get("diameter_mm", 8.0)),
                    attenuation_type=str(row.get("attenuation_type", "solid")),
                    location_zone=str(row.get("location_zone", "peripheral")),
                    slice_thickness_mm=float(row.get("slice_thickness_mm", 1.0)),
                    clinical_note=str(row.get("clinical_note", "")),
                )
            )
    return records


def patient_stratified_split(
    records: list[NoduleManifestRecord],
    val_fraction: float = 0.15,
    test_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[list[NoduleManifestRecord], list[NoduleManifestRecord], list[NoduleManifestRecord]]:
    """Split nodule records into Train, Validation, and Test sets strictly by patient_id.

    Guarantees zero patient overlap across splits while stratifying patients by whether
    they have at least one missed nodule (label == 1).
    """
    if not records:
        raise ValueError("Cannot split an empty record list.")

    rng = np.random.default_rng(seed)
    patient_to_records: dict[str, list[NoduleManifestRecord]] = {}
    for rec in records:
        patient_to_records.setdefault(rec.patient_id, []).append(rec)

    pos_patients: list[str] = []
    neg_patients: list[str] = []
    for pid, recs in patient_to_records.items():
        if any(r.label == 1 for r in recs):
            pos_patients.append(pid)
        else:
            neg_patients.append(pid)

    rng.shuffle(pos_patients)
    rng.shuffle(neg_patients)

    def _partition(pids: list[str]) -> tuple[list[str], list[str], list[str]]:
        n = len(pids)
        n_test = max(1, int(round(n * test_fraction))) if n >= 3 else 0
        n_val = max(1, int(round(n * val_fraction))) if n >= 3 else 0
        if n_test + n_val >= n and n >= 3:
            n_test = 1
            n_val = 1
        test_p = pids[:n_test]
        val_p = pids[n_test : n_test + n_val]
        train_p = pids[n_test + n_val :]
        return train_p, val_p, test_p

    tr_pos, va_pos, te_pos = _partition(pos_patients)
    tr_neg, va_neg, te_neg = _partition(neg_patients)

    train_pids = set(tr_pos + tr_neg)
    val_pids = set(va_pos + va_neg)
    test_pids = set(te_pos + te_neg)

    train_recs = [r for r in records if r.patient_id in train_pids]
    val_recs = [r for r in records if r.patient_id in val_pids]
    test_recs = [r for r in records if r.patient_id in test_pids]

    return train_recs, val_recs, test_recs


def patient_stratified_kfold(
    records: list[NoduleManifestRecord],
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[list[NoduleManifestRecord], list[NoduleManifestRecord]]]:
    """Generate patient-level stratified k-fold (train, val) splits."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")

    rng = np.random.default_rng(seed)
    patient_to_records: dict[str, list[NoduleManifestRecord]] = {}
    for rec in records:
        patient_to_records.setdefault(rec.patient_id, []).append(rec)

    pos_patients = [
        pid for pid, recs in patient_to_records.items() if any(r.label == 1 for r in recs)
    ]
    neg_patients = [
        pid for pid, recs in patient_to_records.items() if all(r.label == 0 for r in recs)
    ]
    rng.shuffle(pos_patients)
    rng.shuffle(neg_patients)

    folds: list[set[str]] = [set() for _ in range(n_splits)]
    for idx, pid in enumerate(pos_patients + neg_patients):
        folds[idx % n_splits].add(pid)

    splits: list[tuple[list[NoduleManifestRecord], list[NoduleManifestRecord]]] = []
    for k in range(n_splits):
        val_pids = folds[k]
        train_recs = [r for r in records if r.patient_id not in val_pids]
        val_recs = [r for r in records if r.patient_id in val_pids]
        splits.append((train_recs, val_recs))
    return splits


class MissedNoduleDataset:
    """Dataset loader that prepares multi-scale 3D CT patches, online/local 3D masks, and 2.5D views."""

    def __init__(
        self,
        records: list[NoduleManifestRecord],
        in_memory_volumes: dict[str, np.ndarray] | None = None,
        in_memory_masks: dict[str, np.ndarray] | None = None,
        config: PreprocessConfig | None = None,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.records = list(records)
        self.in_memory_volumes = in_memory_volumes or {}
        self.in_memory_masks = in_memory_masks or {}
        self.config = config or PreprocessConfig()
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self._base_cache: dict[str, NoduleSampleCrops] = {}

    def __len__(self) -> int:
        return len(self.records)

    def _load_raw_volume(
        self, record: NoduleManifestRecord
    ) -> tuple[np.ndarray, tuple[float, float, float]]:
        if record.nodule_id in self.in_memory_volumes:
            return self.in_memory_volumes[record.nodule_id], record.spacing_zyx
        if record.volume_path and record.volume_path in self.in_memory_volumes:
            return self.in_memory_volumes[record.volume_path], record.spacing_zyx
        if record.volume_path:
            vol, file_spacing, _ = load_ct_volume(record.volume_path)
            spacing = record.spacing_zyx if record.spacing_zyx != (1.0, 1.0, 1.0) else file_spacing
            return vol, spacing
        raise ValueError(
            f"Record {record.nodule_id} has neither an in-memory volume nor a valid volume_path."
        )

    def _load_raw_mask(self, record: NoduleManifestRecord) -> np.ndarray | None:
        """Load 3D lung/nodule mask from memory, local path, or online URL if specified."""
        if record.nodule_id in self.in_memory_masks:
            return self.in_memory_masks[record.nodule_id]
        if record.mask_path and record.mask_path in self.in_memory_masks:
            return self.in_memory_masks[record.mask_path]
        if record.mask_path:
            mask_vol, _ = load_mask_volume(record.mask_path, cache_dir=self.config.mask_cache_dir)
            return mask_vol
        if record.mask_url:
            mask_vol, _ = load_mask_volume(record.mask_url, cache_dir=self.config.mask_cache_dir)
            return mask_vol
        return None

    def get_sample(self, idx: int) -> tuple[NoduleSampleCrops, int, NoduleManifestRecord]:
        """Return (prepared_crops, label, manifest_record) for index `idx`."""
        record = self.records[idx]

        if self.augment and self.config.max_jitter_voxels > 0:
            j = self.config.max_jitter_voxels
            offset = (
                int(self.rng.integers(-j, j + 1)),
                int(self.rng.integers(-j, j + 1)),
                int(self.rng.integers(-j, j + 1)),
            )
            vol, spacing = self._load_raw_volume(record)
            mask = self._load_raw_mask(record)
            crops = extract_multiscale_nodule_crops(
                vol,
                spacing_zyx=spacing,
                center_zyx=record.center_zyx,
                mask_zyx=mask,
                config=self.config,
                center_offset_zyx=offset,
            )
            crops = augment_3d_crops(
                crops,
                rng=self.rng,
                mip_slab_voxels=self.config.mip_slab_voxels,
            )
            return crops, int(record.label), record

        if record.nodule_id not in self._base_cache:
            vol, spacing = self._load_raw_volume(record)
            mask = self._load_raw_mask(record)
            self._base_cache[record.nodule_id] = extract_multiscale_nodule_crops(
                vol,
                spacing_zyx=spacing,
                center_zyx=record.center_zyx,
                mask_zyx=mask,
                config=self.config,
                center_offset_zyx=(0, 0, 0),
            )

        crops = self._base_cache[record.nodule_id]
        if self.augment:
            crops = augment_3d_crops(
                crops,
                rng=self.rng,
                mip_slab_voxels=self.config.mip_slab_voxels,
            )
        return crops, int(record.label), record

    def iter_batches(
        self,
        batch_size: int = 16,
        shuffle: bool = True,
        balanced_sampling: bool = False,
    ) -> Iterator[dict[str, np.ndarray | list[NoduleManifestRecord]]]:
        """Yield mini-batches of multi-scale 3D crops, 3D masks, 2.5D views, coordinates, and labels."""
        n = len(self.records)
        if n == 0:
            return

        indices = np.arange(n)
        if balanced_sampling:
            labels = np.array([r.label for r in self.records], dtype=np.int64)
            pos_idx = np.where(labels == 1)[0]
            neg_idx = np.where(labels == 0)[0]
            if len(pos_idx) > 0 and len(neg_idx) > 0:
                half = max(1, batch_size // 2)
                num_batches = int(np.ceil(n / batch_size))
                sampled_indices = []
                for _ in range(num_batches):
                    p_choice = self.rng.choice(pos_idx, size=half, replace=True)
                    n_choice = self.rng.choice(neg_idx, size=batch_size - half, replace=True)
                    batch_idx = np.concatenate([p_choice, n_choice])
                    self.rng.shuffle(batch_idx)
                    sampled_indices.append(batch_idx)
                indices = np.concatenate(sampled_indices)
        elif shuffle:
            self.rng.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch_ids = indices[start : start + batch_size]
            locals_list, contexts_list, lmask_list, cmask_list, views_list, coords_list, labels_list, recs_list = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            for idx in batch_ids:
                crops, label, rec = self.get_sample(int(idx))
                locals_list.append(crops.local_crop[np.newaxis, ...])  # (1, D, H, W)
                contexts_list.append(crops.context_crop[np.newaxis, ...])  # (1, D, H, W)
                lmask_list.append(crops.local_mask[np.newaxis, ...])  # (1, D, H, W)
                cmask_list.append(crops.context_mask[np.newaxis, ...])  # (1, D, H, W)
                views_list.append(crops.views_25d)  # (6, H, W)
                coords_list.append(crops.rel_coords_zyx)  # (3,)
                labels_list.append(label)
                recs_list.append(rec)

            yield {
                "local_crop": np.stack(locals_list, axis=0).astype(np.float32),
                "context_crop": np.stack(contexts_list, axis=0).astype(np.float32),
                "local_mask": np.stack(lmask_list, axis=0).astype(np.float32),
                "context_mask": np.stack(cmask_list, axis=0).astype(np.float32),
                "views_25d": np.stack(views_list, axis=0).astype(np.float32),
                "rel_coords": np.stack(coords_list, axis=0).astype(np.float32),
                "labels": np.array(labels_list, dtype=np.float32),
                "records": recs_list,
            }
