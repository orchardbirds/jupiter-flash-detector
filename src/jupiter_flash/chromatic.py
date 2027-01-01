"""Chromatic (R/G/B) bolide verification and Planck blackbody temperature estimation.

Most modern amateur planetary cameras use one-shot color Bayer sensors (RGGB/GRBG/GBRG/BGGR),
yet standard impact detectors collapse frames to grayscale. Measuring differential photometry
independently in R, G, and B channels enables:
  1. Single-channel defect rejection (cosmic rays / Bayer hot pixels concentrated in one channel).
  2. Atmospheric dispersion fringe detection (large spatial offset between R and B peaks).
  3. Plasma blackbody color temperature estimation (T_eff in Kelvin) calibrated against
     Jupiter's known solar-reflected disk color indices (B-V ≈ +0.83, V-R ≈ +0.50).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from scipy.ndimage import shift as scipy_shift

# Effective broadband CMOS R, G, B central wavelengths [meters]
LAMBDA_R_M = 620e-9
LAMBDA_G_M = 530e-9
LAMBDA_B_M = 460e-9

# Physical constants for Planck's law
_H_PLANCK = 6.62607015e-34
_C_LIGHT = 2.99792458e8
_K_BOLTZ = 1.380649e-23

# Jupiter integrated disk solar-reflected reference spectral flux ratios F_lambda relative to G (530 nm).
# Derived from Jupiter's color indices (B-V ≈ +0.83, V-R ≈ +0.50 -> redder than Vega/6000K Sun,
# approximating an effective ~4650 K reflected continuum across 460-620 nm).
JUPITER_REF_TEMP_K = 4650.0


@dataclass(frozen=True)
class ChromaticAnalysis:
    snr_r: float
    snr_g: float
    snr_b: float
    flux_r: float
    flux_g: float
    flux_b: float
    channels_active: int  # Number of RGB channels with SNR >= 2.5
    max_channel_fraction: float  # Largest single-channel share of positive RGB flux
    rb_dispersion_px: float  # Spatial offset between R and B peaks (px)
    blackbody_temp_k: Optional[float]  # Estimated plasma blackbody temperature [K]
    is_achromatic_broadband: bool


def _planck_b_lambda(wavelength_m: float, temp_k: float) -> float:
    """Relative Planck spectral radiance B_lambda(T) (arbitrary normalization)."""
    exponent = (_H_PLANCK * _C_LIGHT) / (wavelength_m * _K_BOLTZ * max(temp_k, 100.0))
    exponent = min(exponent, 500.0)
    return (wavelength_m**-5) / (math.exp(exponent) - 1.0)


def _planck_rgb_ratios(temp_k: float) -> tuple[float, float]:
    """Return theoretical (F_R / F_G, F_B / F_G) flux ratios for a blackbody at `temp_k`."""
    br = _planck_b_lambda(LAMBDA_R_M, temp_k)
    bg = _planck_b_lambda(LAMBDA_G_M, temp_k)
    bb = _planck_b_lambda(LAMBDA_B_M, temp_k)
    return br / max(bg, 1e-30), bb / max(bg, 1e-30)


def estimate_blackbody_temp_k(
    flux_r: float,
    flux_g: float,
    flux_b: float,
    disk_r: float,
    disk_g: float,
    disk_b: float,
) -> Optional[float]:
    """Estimate bolide blackbody temperature [K] calibrated against Jupiter's RGB disk flux.

    Using Jupiter's disk as an in-frame spectrophotometric calibrator cancels camera quantum
    efficiency, atmospheric extinction, and white-balance gain settings:
      (F_bolide / F_disk)_c * B_lambda(c, T_jupiter_ref)  ∝  B_lambda(c, T_bolide)
    """
    if min(flux_r, flux_g, flux_b, disk_r, disk_g, disk_b) <= 0.0:
        return None

    j_rg, j_bg = _planck_rgb_ratios(JUPITER_REF_TEMP_K)
    obs_rg = (flux_r / disk_r) / (flux_g / disk_g) * j_rg
    obs_bg = (flux_b / disk_b) / (flux_g / disk_g) * j_bg
    if obs_rg <= 0.0 or obs_bg <= 0.0:
        return None

    log_obs_rg = math.log(obs_rg)
    log_obs_bg = math.log(obs_bg)

    # Grid search + parabolic refinement over [2200 K, 18000 K]
    temps = np.geomspace(2200.0, 18000.0, 160)
    best_t = 6000.0
    best_err = float("inf")
    for t in temps:
        tr, tb = _planck_rgb_ratios(float(t))
        err = (math.log(tr) - log_obs_rg) ** 2 + (math.log(tb) - log_obs_bg) ** 2
        if err < best_err:
            best_err = err
            best_t = float(t)

    # Fine local refinement around best_t
    fine_temps = np.linspace(max(2000.0, best_t * 0.88), min(20000.0, best_t * 1.12), 60)
    for t in fine_temps:
        tr, tb = _planck_rgb_ratios(float(t))
        err = (math.log(tr) - log_obs_rg) ** 2 + (math.log(tb) - log_obs_bg) ** 2
        if err < best_err:
            best_err = err
            best_t = float(t)

    return round(best_t, -1)  # Round to nearest 10 K


def analyze_candidate_chromaticity(
    raw_rgb_window: np.ndarray,
    shifts_xy_window: np.ndarray,
    *,
    peak_local_idx: int,
    px: int,
    py: int,
    disk_mask: np.ndarray,
    aperture_radius_px: float = 3.0,
) -> Optional[ChromaticAnalysis]:
    """Perform aligned R/G/B differential photometry on a compact window around a candidate.

    Args:
        raw_rgb_window: (K, H, W, 3) float32 RGB frames around the candidate (including quiet baseline)
        shifts_xy_window: (K, 2) measured (dx, dy) planet displacement from alignment
        peak_local_idx: index of peak frame within the K-frame window
        px, py: candidate pixel coordinates in aligned reference frame
        disk_mask: (H, W) bool illuminated Jupiter mask
    """
    if raw_rgb_window is None or raw_rgb_window.ndim != 4 or raw_rgb_window.shape[-1] != 3:
        return None
    k_frames, h, w, _ = raw_rgb_window.shape
    if k_frames < 5 or not (0 <= peak_local_idx < k_frames):
        return None

    # Crop a local ROI around (px, py) with padding for shift so alignment is instant (<10 ms)
    roi_r = 20
    pad_shift = int(np.ceil(np.max(np.abs(shifts_xy_window)))) + 4
    crop_r = roi_r + pad_shift

    # Compute whole-disk RGB reference sums from a single quiet frame (away from peak)
    quiet_idx = 0 if peak_local_idx >= k_frames // 2 else k_frames - 1
    q_rgb = raw_rgb_window[quiet_idx]
    b = max(2, min(10, h // 8, w // 8))
    disk_fluxes = []
    for c in range(3):
        ring = np.concatenate(
            [q_rgb[:b, :, c].ravel(), q_rgb[-b:, :, c].ravel(), q_rgb[:, :b, c].ravel(), q_rgb[:, -b:, c].ravel()]
        )
        sky_c = float(np.percentile(ring, 10))
        sub_c = np.clip(q_rgb[:, :, c] - sky_c, 0.0, None)
        disk_fluxes.append(float(np.sum(sub_c)))
    disk_r, disk_g, disk_b = disk_fluxes

    # Align local RGB patches around (px, py) across all K frames
    patch_size = 2 * roi_r + 1
    aligned_rgb = np.zeros((k_frames, patch_size, patch_size, 3), dtype=np.float32)

    y0_src = max(0, py - crop_r)
    y1_src = min(h, py + crop_r + 1)
    x0_src = max(0, px - crop_r)
    x1_src = min(w, px + crop_r + 1)
    cy_in_src = py - y0_src
    cx_in_src = px - x0_src

    for i in range(k_frames):
        dy = -float(shifts_xy_window[i, 1])
        dx = -float(shifts_xy_window[i, 0])
        for c in range(3):
            sl = raw_rgb_window[i, y0_src:y1_src, x0_src:x1_src, c]
            shifted = scipy_shift(sl, shift=(dy, dx), order=1, mode="nearest")
            # Extract centered (2*roi_r+1) patch
            py0 = cy_in_src - roi_r
            py1 = cy_in_src + roi_r + 1
            px0 = cx_in_src - roi_r
            px1 = cx_in_src + roi_r + 1
            if py0 >= 0 and px0 >= 0 and py1 <= shifted.shape[0] and px1 <= shifted.shape[1]:
                aligned_rgb[i, :, :, c] = shifted[py0:py1, px0:px1]

    # Build clean background from frames >= 4 frames away from peak (or median if short)
    bg_mask = np.abs(np.arange(k_frames) - peak_local_idx) >= 5
    if int(np.sum(bg_mask)) < 4:
        bg_mask = np.ones(k_frames, dtype=bool)
        bg_mask[peak_local_idx] = False

    bg_rgb = np.median(aligned_rgb[bg_mask], axis=0)
    res_rgb = aligned_rgb - bg_rgb[None, :, :, :]

    yy, xx = np.mgrid[0:patch_size, 0:patch_size]
    dist_sq = (xx - roi_r) ** 2 + (yy - roi_r) ** 2
    ap_mask = dist_sq <= aperture_radius_px**2
    ann_mask = (dist_sq >= (aperture_radius_px + 2.0) ** 2) & (
        dist_sq <= (aperture_radius_px + 5.0) ** 2
    )

    snrs: list[float] = []
    fluxes: list[float] = []
    peak_centroids: list[tuple[float, float]] = []

    for c in range(3):
        ap = np.sum(res_rgb[:, ap_mask, c], axis=1)
        ann = np.median(res_rgb[:, ann_mask, c], axis=1) * int(np.sum(ap_mask))
        lc = ap - ann
        med_c = float(np.median(lc[bg_mask]))
        mad_c = max(1.4826 * float(np.median(np.abs(lc[bg_mask] - med_c))), 1e-4)
        peak_flux = float(lc[peak_local_idx] - med_c)
        peak_snr = peak_flux / mad_c
        snrs.append(peak_snr)
        fluxes.append(max(peak_flux, 0.0))

        # Locate peak centroid in central 9x9 box for R-vs-B atmospheric dispersion check
        r_box = 4
        box = np.clip(
            res_rgb[peak_local_idx, roi_r - r_box : roi_r + r_box + 1, roi_r - r_box : roi_r + r_box + 1, c],
            0.0,
            None,
        )
        s_sum = float(np.sum(box))
        if s_sum > 0:
            by, bx = np.mgrid[0 : box.shape[0], 0 : box.shape[1]]
            peak_centroids.append((float(np.sum(box * by) / s_sum), float(np.sum(box * bx) / s_sum)))
        else:
            peak_centroids.append((float(r_box), float(r_box)))

    snr_r, snr_g, snr_b = snrs
    flux_r, flux_g, flux_b = fluxes
    total_pos = flux_r + flux_g + flux_b
    max_frac = max(flux_r, flux_g, flux_b) / total_pos if total_pos > 0 else 1.0
    channels_active = sum(1 for s in snrs if s >= 2.5)
    rb_disp = float(
        math.hypot(peak_centroids[0][0] - peak_centroids[2][0], peak_centroids[0][1] - peak_centroids[2][1])
    )

    temp_k = None
    if channels_active >= 2 and min(flux_r, flux_g, flux_b) > 0.0:
        temp_k = estimate_blackbody_temp_k(flux_r, flux_g, flux_b, disk_r, disk_g, disk_b)

    # A genuine broadband plasma bolide appears across >= 2 channels without >85% flux in one channel
    is_broadband = (channels_active >= 2) and (max_frac <= 0.85)

    return ChromaticAnalysis(
        snr_r=round(snr_r, 2),
        snr_g=round(snr_g, 2),
        snr_b=round(snr_b, 2),
        flux_r=round(flux_r, 1),
        flux_g=round(flux_g, 1),
        flux_b=round(flux_b, 1),
        channels_active=channels_active,
        max_channel_fraction=round(max_frac, 3),
        rb_dispersion_px=round(rb_disp, 2),
        blackbody_temp_k=temp_k,
        is_achromatic_broadband=is_broadband,
    )
