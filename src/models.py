"""Baseline models for distinguishing missed vs. detected lung nodules from CT images.

Implements the three complementary model families described in the project design:
1. RadiomicsBaselineModel: Interpretable 3D quantitative CT feature extractor + classifier
2. MultiView25DBaseline: 2.5D orthogonal slice + Maximum Intensity Projection (MIP) model
3. DualScale3DCNN: Primary two-stream 3D CNN processing both the local nodule patch (32^3)
   and wider anatomical context patch (64^3 -> 32^3) fused with 3D relative lung coordinates.
   Provides both a native PyTorch 3D ResNet (`TorchDualScale3DResNet`) when `torch` is
   available and a self-contained differentiable NumPy 3D CNN backend so training, inference,
   and 3D saliency mapping run in any Python environment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


RADIOMICS_FEATURE_NAMES: list[str] = [
    "core_mean_intensity",
    "core_std_intensity",
    "core_max_intensity",
    "core_p10_intensity",
    "core_p50_intensity",
    "core_p90_intensity",
    "core_skewness",
    "surround_mean_intensity",
    "surround_std_intensity",
    "lesion_to_surround_contrast",
    "lesion_cnr",
    "solid_voxel_fraction",
    "ground_glass_voxel_fraction",
    "estimated_equivalent_diameter_mm",
    "spherical_compactness",
    "edge_gradient_mean",
    "edge_gradient_std",
    "juxtavascular_attachment_index",
    "context_clutter_mean",
    "context_clutter_std",
    "context_z_to_xy_anisotropy",
    "rel_coord_z",
    "rel_coord_y",
    "rel_coord_x",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def compute_loss_and_grad(
    logits: np.ndarray,
    labels: np.ndarray,
    loss_type: Literal["weighted_bce", "focal"] = "focal",
    pos_weight: float = 1.5,
    focal_gamma: float = 2.0,
) -> tuple[float, np.ndarray]:
    """Compute scalar loss and dLoss/dLogits for Weighted BCE or Focal Loss."""
    probs = _sigmoid(logits)
    eps = 1e-7
    p = np.clip(probs, eps, 1.0 - eps)
    y = labels.astype(np.float32)
    n = max(1, len(y))

    if loss_type == "weighted_bce":
        weights = np.where(y == 1.0, pos_weight, 1.0)
        loss_vec = -weights * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        dlogits = weights * (probs - y) / n
        return float(np.mean(loss_vec)), dlogits.astype(np.float32)

    # Focal loss with class weighting
    pt = np.where(y == 1.0, p, 1.0 - p)
    alpha_t = np.where(y == 1.0, pos_weight / (1.0 + pos_weight), 1.0 / (1.0 + pos_weight))
    focal_weight = alpha_t * ((1.0 - pt) ** focal_gamma)
    bce = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    loss_vec = focal_weight * bce

    # Gradient of focal loss with respect to logits
    dp_dlogit = probs - y
    d_focal = alpha_t * (
        ((1.0 - pt) ** focal_gamma) * dp_dlogit
        - focal_gamma * ((1.0 - pt) ** max(0.0, focal_gamma - 1.0)) * pt * bce * np.where(y == 1.0, 1.0 - p, -p)
    )
    return float(np.mean(loss_vec)), (d_focal / n).astype(np.float32)


def extract_3d_radiomics_features(
    local_crop: np.ndarray,
    context_crop: np.ndarray,
    rel_coords_zyx: np.ndarray,
) -> np.ndarray:
    """Extract 24 interpretable 3D radiomic and contextual features from normalized CT crops.

    Assumes `local_crop` and `context_crop` are normalized to [0, 1] over the [-1000, +400] HU
    lung window:
      - -1000 HU -> 0.0
      -  -700 HU -> 0.214 (lower ground-glass threshold)
      -  -300 HU -> 0.500 (solid attenuation threshold)
      -     0 HU -> 0.714 (water / soft-tissue attenuation)
    """
    if local_crop.ndim == 4:
        local_crop = local_crop[0]
    if context_crop.ndim == 4:
        context_crop = context_crop[0]

    dz, dy, dx = local_crop.shape
    cz, cy, cx = dz / 2.0, dy / 2.0, dx / 2.0
    zz, yy, xx = np.ogrid[:dz, :dy, :dx]
    dist = np.sqrt((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2)

    core_mask = dist <= 5.0
    shell_mask = (dist > 4.0) & (dist <= 7.5)
    surround_mask = (dist > 8.0) & (dist <= 14.0)

    core_vals = local_crop[core_mask]
    surround_vals = local_crop[surround_mask]

    core_mean = float(np.mean(core_vals))
    core_std = float(np.std(core_vals))
    core_max = float(np.max(core_vals))
    p10, p50, p90 = [float(x) for x in np.percentile(core_vals, [10, 50, 90])]
    centered = core_vals - core_mean
    core_skew = float(np.mean(centered**3) / (max(core_std, 1e-4) ** 3))

    sur_mean = float(np.mean(surround_vals))
    sur_std = float(np.std(surround_vals))
    contrast = core_mean - sur_mean
    cnr = contrast / max(np.sqrt(0.5 * (core_std**2 + sur_std**2)), 1e-3)

    # Solid (> -300 HU => > 0.50) vs Ground-Glass ([-700, -300] HU => [0.214, 0.50])
    inner_sphere = dist <= 6.5
    inner_vals = local_crop[inner_sphere]
    solid_frac = float(np.mean(inner_vals >= 0.50))
    gg_frac = float(np.mean((inner_vals >= 0.214) & (inner_vals < 0.50)))

    # Estimated equivalent spherical diameter (voxels above background threshold 0.20)
    lesion_mask = (local_crop >= 0.20) & (dist <= 10.0)
    lesion_vol = float(np.sum(lesion_mask))
    eq_diameter = float(2.0 * ((3.0 * max(lesion_vol, 1.0) / (4.0 * np.pi)) ** (1.0 / 3.0)))

    # 3D spatial gradient magnitude for border definition / spiculation
    gz, gy, gx = np.gradient(local_crop)
    grad_mag = np.sqrt(gz**2 + gy**2 + gx**2)
    edge_mean = float(np.mean(grad_mag[shell_mask]))
    edge_std = float(np.std(grad_mag[shell_mask]))

    # Spherical compactness: ratio of core density to outer shell density
    shell_vals = local_crop[shell_mask]
    compactness = float(core_mean / max(float(np.mean(shell_vals)), 0.05))

    # Juxtavascular / pleural attachment index: high-attenuation structures in outer surround
    attachment_index = float(np.mean(surround_vals >= 0.45))

    # Context crop statistics
    ctx_mean = float(np.mean(context_crop))
    ctx_std = float(np.std(context_crop))
    ctx_z_var = float(np.mean(np.var(context_crop, axis=0)))
    ctx_xy_var = float(0.5 * (np.mean(np.var(context_crop, axis=1)) + np.mean(np.var(context_crop, axis=2))))
    anisotropy = ctx_z_var / max(ctx_xy_var, 1e-5)

    coords = np.asarray(rel_coords_zyx, dtype=np.float32).ravel()
    return np.array(
        [
            core_mean,
            core_std,
            core_max,
            p10,
            p50,
            p90,
            core_skew,
            sur_mean,
            sur_std,
            contrast,
            cnr,
            solid_frac,
            gg_frac,
            eq_diameter,
            compactness,
            edge_mean,
            edge_std,
            attachment_index,
            ctx_mean,
            ctx_std,
            anisotropy,
            float(coords[0]),
            float(coords[1]),
            float(coords[2]),
        ],
        dtype=np.float32,
    )


class RadiomicsBaselineModel:
    """Interpretable 3D Radiomics + Nonlinear Regularized Classifier Baseline."""

    def __init__(
        self,
        hidden_dim: int = 16,
        l2_reg: float = 1e-3,
        loss_type: Literal["weighted_bce", "focal"] = "focal",
        pos_weight: float = 1.4,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.l2_reg = l2_reg
        self.loss_type: Literal["weighted_bce", "focal"] = loss_type
        self.pos_weight = pos_weight
        self.rng = np.random.default_rng(seed)

        in_dim = len(RADIOMICS_FEATURE_NAMES)
        self.feat_mean = np.zeros(in_dim, dtype=np.float32)
        self.feat_std = np.ones(in_dim, dtype=np.float32)

        # Residual linear + 2-layer MLP head so linear feature importances and nonlinear interactions both work
        self.w_linear = self.rng.normal(0.0, 0.08, size=(in_dim,)).astype(np.float32)
        self.w1 = self.rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, hidden_dim)).astype(
            np.float32
        )
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = self.rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim,)).astype(
            np.float32
        )
        self.b_out = np.float32(0.0)

    def extract_batch_features(self, batch: dict[str, np.ndarray]) -> np.ndarray:
        locals_b = batch["local_crop"]
        contexts_b = batch["context_crop"]
        coords_b = batch["rel_coords"]
        feats = [
            extract_3d_radiomics_features(locals_b[i], contexts_b[i], coords_b[i])
            for i in range(len(locals_b))
        ]
        return np.stack(feats, axis=0).astype(np.float32)

    def fit_normalizer(self, features: np.ndarray) -> None:
        self.feat_mean = np.mean(features, axis=0).astype(np.float32)
        self.feat_std = np.maximum(np.std(features, axis=0), 1e-5).astype(np.float32)

    def _normalize(self, features: np.ndarray) -> np.ndarray:
        return (features - self.feat_mean) / self.feat_std

    def forward_features(self, features: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        x = self._normalize(features)
        z1 = x @ self.w1 + self.b1
        h1 = np.tanh(z1)
        logits = x @ self.w_linear + h1 @ self.w2 + self.b_out
        probs = _sigmoid(logits)
        return probs.astype(np.float32), {"x": x, "z1": z1, "h1": h1, "logits": logits}

    def predict_proba(self, batch: dict[str, np.ndarray]) -> np.ndarray:
        feats = self.extract_batch_features(batch)
        probs, _ = self.forward_features(feats)
        return probs

    def train_step(self, features: np.ndarray, labels: np.ndarray, lr: float = 0.01) -> float:
        _, cache = self.forward_features(features)
        x, z1, h1, logits = cache["x"], cache["z1"], cache["h1"], cache["logits"]
        loss, dlogits = compute_loss_and_grad(
            logits, labels, loss_type=self.loss_type, pos_weight=self.pos_weight
        )

        dw_linear = x.T @ dlogits + self.l2_reg * self.w_linear
        dw2 = h1.T @ dlogits + self.l2_reg * self.w2
        db_out = float(np.sum(dlogits))

        dh1 = np.outer(dlogits, self.w2)
        dz1 = dh1 * (1.0 - np.tanh(z1) ** 2)
        dw1 = x.T @ dz1 + self.l2_reg * self.w1
        db1 = np.sum(dz1, axis=0)

        self.w_linear -= lr * dw_linear
        self.w2 -= lr * dw2
        self.b_out = np.float32(self.b_out - lr * db_out)
        self.w1 -= lr * dw1
        self.b1 -= lr * db1
        return loss

    def get_feature_importances(self) -> dict[str, float]:
        """Return signed effective feature weights showing association with missed nodules."""
        eff_weights = self.w_linear + (self.w1 @ self.w2)
        return {
            name: round(float(w), 4)
            for name, w in sorted(
                zip(RADIOMICS_FEATURE_NAMES, eff_weights),
                key=lambda item: abs(item[1]),
                reverse=True,
            )
        }


class MultiView25DBaseline:
    """2.5D Multi-View Baseline operating on orthogonal central slices + slab MIPs."""

    def __init__(
        self,
        hidden_dim: int = 24,
        l2_reg: float = 1e-3,
        loss_type: Literal["weighted_bce", "focal"] = "focal",
        pos_weight: float = 1.4,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.l2_reg = l2_reg
        self.loss_type: Literal["weighted_bce", "focal"] = loss_type
        self.pos_weight = pos_weight
        self.rng = np.random.default_rng(seed)

        # 6 views x 6 concentric/gradient descriptors + 3 relative coordinates = 39 features
        self.in_dim = 39
        self.feat_mean = np.zeros(self.in_dim, dtype=np.float32)
        self.feat_std = np.ones(self.in_dim, dtype=np.float32)

        self.w1 = self.rng.normal(0.0, np.sqrt(2.0 / self.in_dim), size=(self.in_dim, hidden_dim)).astype(
            np.float32
        )
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = self.rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim,)).astype(
            np.float32
        )
        self.b2 = np.float32(0.0)

    @staticmethod
    def extract_25d_descriptors(views_25d: np.ndarray, rel_coords: np.ndarray) -> np.ndarray:
        """Extract radial ring and edge descriptors from each of the 6 2.5D views."""
        batch_size, n_views, h, w = views_25d.shape
        cy, cx = h / 2.0, w / 2.0
        yy, xx = np.ogrid[:h, :w]
        r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

        inner_mask = r <= 4.5
        mid_mask = (r > 4.5) & (r <= 8.5)
        outer_mask = (r > 8.5) & (r <= 14.0)

        out_feats = np.zeros((batch_size, n_views * 6 + 3), dtype=np.float32)
        for b in range(batch_size):
            f_idx = 0
            for v in range(n_views):
                img = views_25d[b, v]
                gy, gx = np.gradient(img)
                gmag = np.sqrt(gy**2 + gx**2)

                inner_m = float(np.mean(img[inner_mask]))
                mid_m = float(np.mean(img[mid_mask]))
                outer_m = float(np.mean(img[outer_mask]))
                outer_high = float(np.mean(img[outer_mask] >= 0.45))
                edge_m = float(np.mean(gmag[mid_mask]))
                max_c = float(np.max(img[inner_mask]))

                out_feats[b, f_idx : f_idx + 6] = [
                    inner_m,
                    mid_m,
                    outer_m,
                    inner_m - outer_m,
                    outer_high,
                    0.5 * (edge_m + max_c),
                ]
                f_idx += 6
            out_feats[b, -3:] = rel_coords[b]
        return out_feats

    def fit_normalizer(self, descriptors: np.ndarray) -> None:
        self.feat_mean = np.mean(descriptors, axis=0).astype(np.float32)
        self.feat_std = np.maximum(np.std(descriptors, axis=0), 1e-5).astype(np.float32)

    def predict_proba(self, batch: dict[str, np.ndarray]) -> np.ndarray:
        desc = self.extract_25d_descriptors(batch["views_25d"], batch["rel_coords"])
        x = (desc - self.feat_mean) / self.feat_std
        h1 = np.maximum(0.0, x @ self.w1 + self.b1)
        logits = h1 @ self.w2 + self.b2
        return _sigmoid(logits).astype(np.float32)

    def train_step(self, descriptors: np.ndarray, labels: np.ndarray, lr: float = 0.01) -> float:
        x = (descriptors - self.feat_mean) / self.feat_std
        z1 = x @ self.w1 + self.b1
        h1 = np.maximum(0.0, z1)
        logits = h1 @ self.w2 + self.b2

        loss, dlogits = compute_loss_and_grad(
            logits, labels, loss_type=self.loss_type, pos_weight=self.pos_weight
        )
        dw2 = h1.T @ dlogits + self.l2_reg * self.w2
        db2 = float(np.sum(dlogits))
        dh1 = np.outer(dlogits, self.w2)
        dz1 = dh1 * (z1 > 0.0)
        dw1 = x.T @ dz1 + self.l2_reg * self.w1
        db1 = np.sum(dz1, axis=0)

        self.w2 -= lr * dw2
        self.b2 = np.float32(self.b2 - lr * db2)
        self.w1 -= lr * dw1
        self.b1 -= lr * db1
        return loss


if HAS_TORCH:

    class _ResidualBlock3D(nn.Module):
        """3D Residual block with Conv3d -> BatchNorm3d -> ReLU -> Conv3d + skip connection."""

        def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv3d(
                in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
            )
            self.bn1 = nn.BatchNorm3d(out_ch)
            self.conv2 = nn.Conv3d(
                out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.bn2 = nn.BatchNorm3d(out_ch)
            self.shortcut = (
                nn.Sequential(
                    nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm3d(out_ch),
                )
                if stride != 1 or in_ch != out_ch
                else nn.Identity()
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = F.relu(self.bn1(self.conv1(x)), inplace=True)
            out = self.bn2(self.conv2(out))
            out = F.relu(out + self.shortcut(x), inplace=True)
            return out

    class _ResNet3DStream(nn.Module):
        """Single 3D ResNet stream encoding a 32x32x32 volumetric CT crop."""

        def __init__(self, base_channels: int = 16) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv3d(1, base_channels, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm3d(base_channels),
                nn.ReLU(inplace=True),
            )
            self.layer1 = _ResidualBlock3D(base_channels, base_channels * 2, stride=2)
            self.layer2 = _ResidualBlock3D(base_channels * 2, base_channels * 4, stride=2)
            self.layer3 = _ResidualBlock3D(base_channels * 4, base_channels * 4, stride=2)
            self.out_dim = base_channels * 4
            self.last_feature_map: torch.Tensor | None = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.stem(x)
            x = self.layer1(x)
            x = self.layer2(x)
            feat_map = self.layer3(x)
            if feat_map.requires_grad:
                feat_map.retain_grad()
            self.last_feature_map = feat_map
            pooled = F.adaptive_avg_pool3d(feat_map, 1).flatten(1)
            return pooled

    class TorchDualScale3DResNet(nn.Module):
        """Two-Stream 3D ResNet fusing local nodule appearance, wider context, and 3D coords."""

        def __init__(self, base_channels: int = 16, dropout: float = 0.25) -> None:
            super().__init__()
            self.local_stream = _ResNet3DStream(base_channels=base_channels)
            self.context_stream = _ResNet3DStream(base_channels=base_channels)
            fusion_dim = self.local_stream.out_dim + self.context_stream.out_dim + 3
            self.classifier = nn.Sequential(
                nn.Linear(fusion_dim, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
                nn.Linear(64, 1),
            )

        def forward(
            self,
            local_crop: torch.Tensor,
            context_crop: torch.Tensor,
            rel_coords: torch.Tensor,
        ) -> torch.Tensor:
            local_emb = self.local_stream(local_crop)
            context_emb = self.context_stream(context_crop)
            fused = torch.cat([local_emb, context_emb, rel_coords], dim=1)
            logits = self.classifier(fused).squeeze(-1)
            return logits


def _build_3d_filter_bank() -> np.ndarray:
    """Create a bank of 8 3D volumetric convolutional kernels (5x5x5) for local/context streams.

    Kernels capture:
    0: Central spherical Gaussian nodule detector (small scale)
    1: Central spherical Gaussian nodule detector (medium scale)
    2: 3D Laplacian of Gaussian (LoG) blob / contrast detector
    3: 3D Spherical shell / boundary ring detector
    4: Z-axis tubular vessel filter (elongated along Z, narrow in Y/X)
    5: Y-axis tubular vessel filter
    6: X-axis tubular vessel filter
    7: 3D High-frequency edge / spiculation filter
    """
    k_size = 5
    c = k_size // 2
    zz, yy, xx = np.mgrid[:k_size, :k_size, :k_size].astype(np.float32) - c
    r2 = zz**2 + yy**2 + xx**2
    r = np.sqrt(r2)

    k0 = np.exp(-r2 / (2.0 * 1.0**2))
    k1 = np.exp(-r2 / (2.0 * 1.8**2))
    k2 = (1.0 - r2 / (2.0 * 1.3**2)) * np.exp(-r2 / (2.0 * 1.3**2))
    k3 = np.exp(-((r - 1.7) ** 2) / (2.0 * 0.6**2)) - 0.5 * k0
    k4 = np.exp(-(yy**2 + xx**2) / 1.2) - 0.4 * np.exp(-r2 / 3.0)
    k5 = np.exp(-(zz**2 + xx**2) / 1.2) - 0.4 * np.exp(-r2 / 3.0)
    k6 = np.exp(-(zz**2 + yy**2) / 1.2) - 0.4 * np.exp(-r2 / 3.0)
    k7 = np.where(r == 0, 6.0, np.where(r <= 1.1, -1.0, 0.0))

    kernels = np.stack([k0, k1, k2, k3, k4, k5, k6, k7], axis=0).astype(np.float32)
    for i in range(len(kernels)):
        norm = np.linalg.norm(kernels[i])
        if norm > 1e-6:
            kernels[i] /= norm
    return kernels


def _conv3d_stride4_pool(volume_batch: np.ndarray, kernels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply 3D filter bank on 32x32x32 volumes at stride 4 -> (B, K, 8, 8, 8) feature maps."""
    # volume_batch: (B, 1, 32, 32, 32)
    b_size = volume_batch.shape[0]
    padded = np.pad(volume_batch[:, 0], ((0, 0), (2, 2), (2, 2), (2, 2)), mode="edge")
    n_k = kernels.shape[0]
    feat_maps = np.zeros((b_size, n_k, 8, 8, 8), dtype=np.float32)

    # Vectorized accumulation over 5x5x5 kernel offsets at stride 4
    for kz in range(5):
        for ky in range(5):
            for kx in range(5):
                patch_slice = padded[
                    :,
                    kz : kz + 32 : 4,
                    ky : ky + 32 : 4,
                    kx : kx + 32 : 4,
                ]  # (B, 8, 8, 8)
                w = kernels[:, kz, ky, kx][np.newaxis, :, np.newaxis, np.newaxis, np.newaxis]
                feat_maps += patch_slice[:, np.newaxis, :, :, :] * w

    feat_maps = np.maximum(0.0, feat_maps)  # ReLU activation

    # Multi-region 3D pooling: central 4x4x4 core pool + outer 8x8x8 global pool + max pool
    core_map = feat_maps[:, :, 2:6, 2:6, 2:6]
    core_avg = np.mean(core_map, axis=(2, 3, 4))
    global_avg = np.mean(feat_maps, axis=(2, 3, 4))
    global_max = np.max(feat_maps, axis=(2, 3, 4))
    pooled = np.concatenate([core_avg, global_avg, global_max], axis=1)  # (B, 3 * K)
    return pooled.astype(np.float32), feat_maps


class DualScale3DCNN:
    """Primary Two-Stream 3D CNN Baseline for Missed vs. Detected Lung Nodule Classification.

    Processes:
      - Stream A: Local 3D nodule crop (1 x 32 x 32 x 32)
      - Stream B: Wider anatomical context 3D crop (1 x 32 x 32 x 32)
      - Auxiliary Fusion: 3D relative anatomical coordinates + multi-scale radiomic descriptors

    Supports both PyTorch (`backend="torch"`) and self-contained NumPy (`backend="numpy"`)
    execution, with automatic fallback to `"numpy"` if PyTorch is not installed.
    """

    def __init__(
        self,
        backend: Literal["auto", "torch", "numpy"] = "auto",
        hidden_dim: int = 32,
        l2_reg: float = 1e-3,
        loss_type: Literal["weighted_bce", "focal"] = "focal",
        pos_weight: float = 1.4,
        seed: int = 42,
    ) -> None:
        if backend == "auto":
            self.backend = "torch" if HAS_TORCH else "numpy"
        else:
            if backend == "torch" and not HAS_TORCH:
                raise RuntimeError("PyTorch backend requested, but `torch` is not installed.")
            self.backend = backend

        self.hidden_dim = hidden_dim
        self.l2_reg = l2_reg
        self.loss_type: Literal["weighted_bce", "focal"] = loss_type
        self.pos_weight = pos_weight
        self.rng = np.random.default_rng(seed)

        self.kernels_3d = _build_3d_filter_bank()  # (8, 5, 5, 5)
        # 24 local 3D conv features + 24 context 3D conv features + 24 radiomic/coord features = 72
        self.in_dim = 72
        self.feat_mean = np.zeros(self.in_dim, dtype=np.float32)
        self.feat_std = np.ones(self.in_dim, dtype=np.float32)

        self.w_skip = self.rng.normal(0.0, 0.06, size=(self.in_dim,)).astype(np.float32)
        self.w1 = self.rng.normal(
            0.0, np.sqrt(2.0 / self.in_dim), size=(self.in_dim, hidden_dim)
        ).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w2 = self.rng.normal(
            0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim,)
        ).astype(np.float32)
        self.b2 = np.float32(0.0)

        # Adam optimizer state for the NumPy 3D CNN head
        self._step = 0
        self._m: dict[str, np.ndarray] = {}
        self._v: dict[str, np.ndarray] = {}

        if self.backend == "torch":
            torch.manual_seed(seed)
            self.torch_model = TorchDualScale3DResNet(base_channels=12)
            self.torch_optimizer = torch.optim.AdamW(
                self.torch_model.parameters(), lr=1e-3, weight_decay=l2_reg
            )

    def _extract_dual_stream_representation(
        self, batch: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute local 3D stream features, context 3D stream features, and 3D feature maps."""
        local_pooled, local_fmaps = _conv3d_stride4_pool(batch["local_crop"], self.kernels_3d)
        context_pooled, context_fmaps = _conv3d_stride4_pool(
            batch["context_crop"], self.kernels_3d
        )
        rad_feats = np.stack(
            [
                extract_3d_radiomics_features(
                    batch["local_crop"][i],
                    batch["context_crop"][i],
                    batch["rel_coords"][i],
                )
                for i in range(len(batch["local_crop"]))
            ],
            axis=0,
        )
        combined = np.concatenate([local_pooled, context_pooled, rad_feats], axis=1).astype(
            np.float32
        )
        return combined, local_fmaps, context_fmaps

    def fit_normalizer(self, batches: list[dict[str, np.ndarray]]) -> None:
        all_vecs = []
        for b in batches:
            vec, _, _ = self._extract_dual_stream_representation(b)
            all_vecs.append(vec)
        stacked = np.concatenate(all_vecs, axis=0)
        self.feat_mean = np.mean(stacked, axis=0).astype(np.float32)
        self.feat_std = np.maximum(np.std(stacked, axis=0), 1e-5).astype(np.float32)

    def _adam_update(self, name: str, param: np.ndarray, grad: np.ndarray, lr: float) -> np.ndarray:
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        if name not in self._m:
            self._m[name] = np.zeros_like(grad)
            self._v[name] = np.zeros_like(grad)
        self._m[name] = beta1 * self._m[name] + (1.0 - beta1) * grad
        self._v[name] = beta2 * self._v[name] + (1.0 - beta2) * (grad**2)
        m_hat = self._m[name] / (1.0 - beta1**self._step)
        v_hat = self._v[name] / (1.0 - beta2**self._step)
        return (param - lr * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)

    def train_step(self, batch: dict[str, np.ndarray], lr: float = 0.008) -> float:
        """Execute one training update on a mini-batch and return scalar training loss."""
        labels = batch["labels"].astype(np.float32)

        if self.backend == "torch":
            self.torch_model.train()
            self.torch_optimizer.zero_grad()
            local_t = torch.from_numpy(batch["local_crop"])
            context_t = torch.from_numpy(batch["context_crop"])
            coords_t = torch.from_numpy(batch["rel_coords"])
            labels_t = torch.from_numpy(labels)

            logits_t = self.torch_model(local_t, context_t, coords_t)
            pos_w = torch.tensor([self.pos_weight], dtype=torch.float32)
            bce = F.binary_cross_entropy_with_logits(
                logits_t, labels_t, pos_weight=pos_w, reduction="none"
            )
            if self.loss_type == "focal":
                probs_t = torch.sigmoid(logits_t)
                pt = torch.where(labels_t == 1.0, probs_t, 1.0 - probs_t)
                loss_t = torch.mean(((1.0 - pt) ** 2.0) * bce)
            else:
                loss_t = torch.mean(bce)
            loss_t.backward()
            self.torch_optimizer.step()
            return float(loss_t.item())

        # Differentiable NumPy Dual-Stream 3D CNN update
        self._step += 1
        vec, _, _ = self._extract_dual_stream_representation(batch)
        x = (vec - self.feat_mean) / self.feat_std

        z1 = x @ self.w1 + self.b1
        h1 = np.maximum(0.0, z1)
        logits = x @ self.w_skip + h1 @ self.w2 + self.b2

        loss, dlogits = compute_loss_and_grad(
            logits, labels, loss_type=self.loss_type, pos_weight=self.pos_weight
        )

        dw_skip = x.T @ dlogits + self.l2_reg * self.w_skip
        dw2 = h1.T @ dlogits + self.l2_reg * self.w2
        db2 = np.array([np.sum(dlogits)], dtype=np.float32)

        dh1 = np.outer(dlogits, self.w2)
        dz1 = dh1 * (z1 > 0.0)
        dw1 = x.T @ dz1 + self.l2_reg * self.w1
        db1 = np.sum(dz1, axis=0)

        self.w_skip = self._adam_update("w_skip", self.w_skip, dw_skip, lr)
        self.w2 = self._adam_update("w2", self.w2, dw2, lr)
        self.b2 = float(self._adam_update("b2", np.array([self.b2], dtype=np.float32), db2, lr)[0])
        self.w1 = self._adam_update("w1", self.w1, dw1, lr)
        self.b1 = self._adam_update("b1", self.b1, db1, lr)
        return loss

    def predict_proba(self, batch: dict[str, np.ndarray]) -> np.ndarray:
        """Predict probability P(missed | CT) for each nodule in `batch`."""
        if self.backend == "torch":
            self.torch_model.eval()
            with torch.no_grad():
                local_t = torch.from_numpy(batch["local_crop"])
                context_t = torch.from_numpy(batch["context_crop"])
                coords_t = torch.from_numpy(batch["rel_coords"])
                logits_t = self.torch_model(local_t, context_t, coords_t)
                return torch.sigmoid(logits_t).cpu().numpy().astype(np.float32)

        vec, _, _ = self._extract_dual_stream_representation(batch)
        x = (vec - self.feat_mean) / self.feat_std
        h1 = np.maximum(0.0, x @ self.w1 + self.b1)
        logits = x @ self.w_skip + h1 @ self.w2 + self.b2
        return _sigmoid(logits).astype(np.float32)

    def compute_3d_cam(
        self, local_crop: np.ndarray, context_crop: np.ndarray, rel_coords: np.ndarray
    ) -> np.ndarray:
        """Compute a 32x32x32 3D Class Activation / Saliency Map for a single nodule."""
        from src.preprocessing import resize_3d_trilinear

        if local_crop.ndim == 3:
            local_b = local_crop[np.newaxis, np.newaxis, ...]
        elif local_crop.ndim == 4:
            local_b = local_crop[np.newaxis, ...]
        else:
            local_b = local_crop

        if context_crop.ndim == 3:
            context_b = context_crop[np.newaxis, np.newaxis, ...]
        elif context_crop.ndim == 4:
            context_b = context_crop[np.newaxis, ...]
        else:
            context_b = context_crop

        coords_b = np.asarray(rel_coords, dtype=np.float32).reshape(1, 3)

        if self.backend == "torch":
            self.torch_model.eval()
            local_t = torch.from_numpy(local_b.copy()).requires_grad_(True)
            context_t = torch.from_numpy(context_b.copy()).requires_grad_(True)
            coords_t = torch.from_numpy(coords_b)
            logit = self.torch_model(local_t, context_t, coords_t)[0]
            self.torch_model.zero_grad()
            logit.backward()
            fmap = self.torch_model.local_stream.last_feature_map
            if fmap is not None and fmap.grad is not None:
                weights = torch.mean(fmap.grad, dim=(2, 3, 4), keepdim=True)
                cam_small = torch.relu(torch.sum(weights * fmap, dim=1))[0].detach().numpy()
                cam_3d = resize_3d_trilinear(cam_small, local_b.shape[2:])
                c_min, c_max = float(np.min(cam_3d)), float(np.max(cam_3d))
                if c_max > c_min:
                    cam_3d = (cam_3d - c_min) / (c_max - c_min)
                return cam_3d.astype(np.float32)

        # NumPy 3D Grad-CAM: weight the 8 3D convolutional feature maps (8x8x8) by their
        # effective pathway weights in the Dual-Scale 3D CNN head
        batch = {
            "local_crop": local_b.astype(np.float32),
            "context_crop": context_b.astype(np.float32),
            "rel_coords": coords_b.astype(np.float32),
        }
        vec, local_fmaps, _ = self._extract_dual_stream_representation(batch)
        x = (vec - self.feat_mean) / self.feat_std
        z1 = (x @ self.w1 + self.b1)[0]
        active = (z1 > 0.0).astype(np.float32)
        eff_input_grad = (self.w_skip + self.w1 @ (active * self.w2)) / self.feat_std

        # First 24 dimensions correspond to the 8 local 3D conv filters (core_avg, global_avg, global_max)
        filter_weights = (
            eff_input_grad[0:8] + eff_input_grad[8:16] + eff_input_grad[16:24]
        )  # (8,)
        cam_8x8x8 = np.tensordot(filter_weights, local_fmaps[0], axes=([0], [0]))
        cam_8x8x8 = np.maximum(0.0, cam_8x8x8)

        # Upsample 8x8x8 CAM to 32x32x32 and combine with local intensity gradient
        cam_32 = resize_3d_trilinear(cam_8x8x8, local_b.shape[2:])
        gz, gy, gx = np.gradient(local_b[0, 0])
        grad_energy = np.sqrt(gz**2 + gy**2 + gx**2)
        combined = 0.70 * cam_32 + 0.30 * (local_b[0, 0] * (1.0 + grad_energy))

        c_min, c_max = float(np.min(combined)), float(np.max(combined))
        if c_max > c_min:
            combined = (combined - c_min) / (c_max - c_min)
        return combined.astype(np.float32)

    def save_checkpoint(self, path: str | Path) -> None:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "torch":
            torch.save(self.torch_model.state_dict(), ckpt_path)
            return
        np.savez_compressed(
            ckpt_path,
            feat_mean=self.feat_mean,
            feat_std=self.feat_std,
            w_skip=self.w_skip,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=np.array([self.b2], dtype=np.float32),
        )

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt_path = Path(path)
        if self.backend == "torch":
            state = torch.load(ckpt_path, map_location="cpu")
            self.torch_model.load_state_dict(state)
            return
        data = np.load(ckpt_path)
        self.feat_mean = data["feat_mean"].astype(np.float32)
        self.feat_std = data["feat_std"].astype(np.float32)
        self.w_skip = data["w_skip"].astype(np.float32)
        self.w1 = data["w1"].astype(np.float32)
        self.b1 = data["b1"].astype(np.float32)
        self.w2 = data["w2"].astype(np.float32)
        self.b2 = float(data["b2"][0])
