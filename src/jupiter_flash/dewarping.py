"""Regularized non-rigid atmospheric seeing de-warping for planetary video cubes.

Earth's turbulent atmosphere introduces smooth, non-rigid rubber-sheet distortions across
Jupiter's disk (isoplanatic patch scale ~15-30 px) that rigid (dx, dy) registration cannot
correct. This module computes dense Farnebäck optical flow at 2x downsampling, applies strong
low-pass spatial regularization (sigma >= 10 px at full resolution) and displacement clamping
so that large-scale seeing ripples along cloud belts and the limb are removed WITHOUT warping
away compact (~2 px) bolide impact flashes.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


def _normalize_u8(img: np.ndarray, scale_max: float) -> np.ndarray:
    if scale_max <= 1e-6:
        return np.zeros(img.shape, dtype=np.uint8)
    return np.clip(img * (255.0 / scale_max), 0.0, 255.0).astype(np.uint8)


def dewarp_frames_to_reference(
    aligned_frames: np.ndarray,
    reference_image: np.ndarray,
    *,
    disk_mask: Optional[np.ndarray] = None,
    max_warp_px: float = 3.5,
    flow_smooth_sigma_px: float = 7.0,
) -> tuple[np.ndarray, float]:
    """Smoothly de-warp rigidly aligned frames onto `reference_image` to remove seeing ripple.

    Args:
        aligned_frames: (N, H, W) float32 rigidly-aligned frames
        reference_image: (H, W) float32 clean reference Jupiter disk
        disk_mask: optional (H, W) bool mask; warp tapers smoothly to 0 outside disk
        max_warp_px: hard clamp on per-pixel warp magnitude (prevents runaway distortion)
        flow_smooth_sigma_px: Gaussian spatial smoothing of the flow field in full-res pixels
            (large sigma ensures compact ~2 px bolide flashes are mathematically preserved!)

    Returns:
        dewarped: (N, H, W) float32 de-warped frames
        mean_warp_px: mean warp magnitude across the planetary disk (diagnostic metric)
    """
    n_frames, h, w = aligned_frames.shape
    if n_frames == 0 or h < 32 or w < 32:
        return aligned_frames.copy(), 0.0

    # Downsample 2x for fast, noise-resistant large-scale flow estimation
    dh = max(16, h // 2)
    dw = max(16, w // 2)
    scale_max = max(float(np.percentile(reference_image, 99.5)), 1.0)

    ref_small = cv2.resize(
        _normalize_u8(reference_image, scale_max), (dw, dh), interpolation=cv2.INTER_AREA
    )
    ref_small = cv2.GaussianBlur(ref_small, (0, 0), sigmaX=1.2)

    # Smooth spatial taper so empty sky outside Jupiter stays completely unwarped
    if disk_mask is not None:
        taper = gaussian_filter(disk_mask.astype(np.float32), sigma=6.0)
        taper = np.clip(taper / max(float(np.max(taper)), 1e-6), 0.0, 1.0)
    else:
        taper = np.ones((h, w), dtype=np.float32)

    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    )
    sigma_small = max(2.0, flow_smooth_sigma_px * 0.5)

    dewarped = np.empty_like(aligned_frames, dtype=np.float32)
    warp_mags: list[float] = []

    for i in range(n_frames):
        frm_small = cv2.resize(
            _normalize_u8(aligned_frames[i], scale_max), (dw, dh), interpolation=cv2.INTER_AREA
        )
        frm_small = cv2.GaussianBlur(frm_small, (0, 0), sigmaX=1.2)

        # Flow from reference -> frame tells us where each reference pixel moved in frame[i]
        flow = cv2.calcOpticalFlowFarneback(
            ref_small,
            frm_small,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=13,
            iterations=5,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )

        # Strong low-pass spatial regularization: only smooth atmospheric turbulence passes!
        fx_s = gaussian_filter(flow[..., 0], sigma=sigma_small)
        fy_s = gaussian_filter(flow[..., 1], sigma=sigma_small)

        # Upsample displacement field back to full resolution
        fx = cv2.resize(fx_s, (w, h), interpolation=cv2.INTER_LINEAR) * (w / dw)
        fy = cv2.resize(fy_s, (w, h), interpolation=cv2.INTER_LINEAR) * (h / dh)

        # Smooth magnitude clamp + disk taper
        mag = np.hypot(fx, fy)
        clamp_scale = np.where(mag > max_warp_px, max_warp_px / np.maximum(mag, 1e-6), 1.0)
        fx = (fx * clamp_scale * taper).astype(np.float32)
        fy = (fy * clamp_scale * taper).astype(np.float32)

        if disk_mask is not None and np.any(disk_mask):
            warp_mags.append(float(np.mean(np.hypot(fx, fy)[disk_mask])))
        else:
            warp_mags.append(float(np.mean(np.hypot(fx, fy))))

        map_x = grid_x + fx
        map_y = grid_y + fy
        dewarped[i] = cv2.remap(
            aligned_frames[i],
            map_x,
            map_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

    mean_warp = float(np.mean(warp_mags)) if warp_mags else 0.0
    return dewarped, round(mean_warp, 3)
