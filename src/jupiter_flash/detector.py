"""Planet registration, differential photometry, and impact-flash classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
from scipy.ndimage import (
    binary_fill_holes,
    center_of_mass,
    distance_transform_edt,
    gaussian_filter,
    maximum_filter,
    median_filter,
    shift,
)

from jupiter_flash.ser import SerVideo


@dataclass
class DetectorConfig:
    candidate_snr_threshold: float = 5.5
    min_confirmed_snr: float = 6.0
    min_duration_sec: float = 0.12  # ~4 frames at 30 fps
    max_duration_fraction: float = 0.35
    min_psf_sigma_px: float = 0.85
    max_center_flux_fraction: float = 0.52
    min_limb_distance_px: float = 5.0
    max_sensor_defect_snr: float = 8.0
    max_raw_to_mf_snr_ratio: float = 1.8
    psf_match_sigma_px: float = 1.4
    temporal_match_sigma_frames: float = 1.5
    peak_separation_px: int = 11
    aperture_radius_px: float = 3.0


@dataclass
class FlashCandidate:
    candidate_id: int
    x: float
    y: float
    planet_dx: float
    planet_dy: float
    peak_frame: int
    peak_time_sec: float
    start_frame: int
    end_frame: int
    duration_frames: int
    duration_sec: float
    peak_mf_snr: float
    peak_raw_snr: float
    peak_residual_adu: float
    psf_sigma_px: float
    center_flux_fraction: float
    limb_distance_px: float
    is_bolide: bool
    rejection_reasons: list[str]
    lightcurve_adu: list[float]
    lightcurve_snr: list[float]

    def to_summary_dict(self) -> dict:
        d = asdict(self)
        # Keep JSON summary compact
        d.pop("lightcurve_adu", None)
        d.pop("lightcurve_snr", None)
        return d


@dataclass
class ScanResult:
    fps: float
    num_frames: int
    planet_center: tuple[float, float]
    shifts_xy: np.ndarray  # (N, 2) measured planet offset per frame
    median_image: np.ndarray  # (H, W) aligned median Jupiter
    max_minus_median: np.ndarray  # (H, W) classic DeTeCt differential map
    max_mf_snr_map: np.ndarray  # (H, W) max matched-filter SNR map
    disk_mask: np.ndarray  # (H, W) bool
    aligned_frames: np.ndarray  # (N, H, W) float32
    residual_cube: np.ndarray  # (N, H, W) float32
    timestamps_sec: np.ndarray  # (N,)
    candidates: list[FlashCandidate]

    @property
    def confirmed_bolides(self) -> list[FlashCandidate]:
        return [c for c in self.candidates if c.is_bolide]

    @property
    def rejected_candidates(self) -> list[FlashCandidate]:
        return [c for c in self.candidates if not c.is_bolide]


def _estimate_sky_background(frame: np.ndarray, border: int = 12) -> float:
    top = frame[:border, :].ravel()
    bottom = frame[-border:, :].ravel()
    left = frame[:, :border].ravel()
    right = frame[:, -border:].ravel()
    return float(np.median(np.concatenate([top, bottom, left, right])))


def _subpixel_fft_shift(reference: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Estimate (dy, dx) shift needed to align `target` onto `reference` via FFT cross-correlation."""
    ref_z = reference - np.mean(reference)
    tgt_z = target - np.mean(target)

    # Cosine window reduces edge wrap artifacts
    h, w = ref_z.shape
    wy = np.hanning(h)[:, None]
    wx = np.hanning(w)[None, :]
    win = wy * wx

    f_ref = np.fft.rfft2(ref_z * win)
    f_tgt = np.fft.rfft2(tgt_z * win)
    cross = f_ref * np.conj(f_tgt)
    corr = np.fft.irfft2(cross, s=(h, w))
    corr_shifted = np.fft.fftshift(corr)

    cy, cx = h // 2, w // 2
    # Restrict search to +/- 16 pixels around coarse alignment
    r = min(16, cy - 2, cx - 2)
    sub = corr_shifted[cy - r : cy + r + 1, cx - r : cx + r + 1]
    py, px = np.unravel_index(np.argmax(sub), sub.shape)
    gy, gx = cy - r + py, cx - r + px

    # 1D parabolic interpolation along y and x for sub-pixel accuracy
    dy_sub = 0.0
    dx_sub = 0.0
    if 1 <= gy < h - 1:
        v_m, v_0, v_p = corr_shifted[gy - 1, gx], corr_shifted[gy, gx], corr_shifted[gy + 1, gx]
        denom = 2.0 * (v_m - 2.0 * v_0 + v_p)
        if abs(denom) > 1e-12:
            dy_sub = float(np.clip((v_m - v_p) / denom, -0.5, 0.5))
    if 1 <= gx < w - 1:
        v_m, v_0, v_p = corr_shifted[gy, gx - 1], corr_shifted[gy, gx], corr_shifted[gy, gx + 1]
        denom = 2.0 * (v_m - 2.0 * v_0 + v_p)
        if abs(denom) > 1e-12:
            dx_sub = float(np.clip((v_m - v_p) / denom, -0.5, 0.5))

    return (gy - cy) + dy_sub, (gx - cx) + dx_sub


def align_planet_frames(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Register Jupiter to frame center with coarse centroid + sub-pixel FFT refinement.

    Returns:
        aligned: (N, H, W) float32 background-subtracted & aligned frames
        shifts_xy: (N, 2) measured (dx, dy) planet displacement from frame center in raw frames
    """
    n_frames, h, w = frames.shape
    target_cy = (h - 1) / 2.0
    target_cx = (w - 1) / 2.0

    # Pass 1: Background subtraction + coarse center-of-mass centering
    coarse = np.empty_like(frames, dtype=np.float32)
    coarse_shifts = np.zeros((n_frames, 2), dtype=np.float64)  # (dx, dy) applied to center

    for i in range(n_frames):
        bg = _estimate_sky_background(frames[i])
        sub = frames[i] - bg
        peak = float(np.percentile(sub, 99.5))
        mask = sub > max(peak * 0.2, 50.0)
        if np.any(mask):
            cy, cx = center_of_mass(np.where(mask, np.clip(sub, 0.0, None), 0.0))
        else:
            cy, cx = target_cy, target_cx
        dy = target_cy - cy
        dx = target_cx - cx
        coarse_shifts[i] = (dx, dy)
        coarse[i] = shift(sub, shift=(dy, dx), order=1, mode="constant", cval=0.0)

    # Clean reference template from median of coarsely aligned frames
    ref_template = np.median(coarse, axis=0).astype(np.float64)

    # Pass 2: Sub-pixel FFT refinement + flux normalization
    aligned = np.empty_like(frames, dtype=np.float32)
    total_applied = np.zeros((n_frames, 2), dtype=np.float64)

    for i in range(n_frames):
        r_dy, r_dx = _subpixel_fft_shift(ref_template, coarse[i].astype(np.float64))
        tot_dx = coarse_shifts[i, 0] + r_dx
        tot_dy = coarse_shifts[i, 1] + r_dy
        total_applied[i] = (tot_dx, tot_dy)

        bg = _estimate_sky_background(frames[i])
        sub = frames[i] - bg
        aligned[i] = shift(sub, shift=(tot_dy, tot_dx), order=3, mode="constant", cval=0.0)

    # Gentle global flux normalization across the illuminated disk to handle seeing/haze
    median_img = np.median(aligned, axis=0)
    bright_mask = median_img > (0.25 * float(np.percentile(median_img, 99.5)))
    ref_flux = float(np.sum(median_img[bright_mask]))
    if ref_flux > 0:
        for i in range(n_frames):
            f_flux = float(np.sum(aligned[i][bright_mask]))
            if f_flux > 0.5 * ref_flux:
                aligned[i] *= ref_flux / f_flux

    # Return raw planet displacement (opposite of shift applied to center it)
    shifts_xy = -total_applied
    return aligned, shifts_xy


def _measure_patch_psf(patch: np.ndarray) -> tuple[float, float]:
    """Measure second-moment PSF sigma (px) and central-pixel flux concentration on a residual patch."""
    pos = np.clip(patch, 0.0, None)
    ph, pw = pos.shape
    cy, cx = ph // 2, pw // 2

    # Central 3x3 concentration ratio
    box3 = pos[max(0, cy - 1) : cy + 2, max(0, cx - 1) : cx + 2]
    box3_sum = float(np.sum(box3))
    center_frac = float(pos[cy, cx] / box3_sum) if box3_sum > 0 else 1.0

    # Intensity-weighted second moment in central 7x7 above 20% of peak
    r = min(3, cy, cx)
    sub = pos[cy - r : cy + r + 1, cx - r : cx + r + 1]
    peak = float(np.max(sub))
    if peak <= 0:
        return 0.0, 1.0

    weights = np.where(sub >= 0.2 * peak, sub, 0.0)
    w_sum = float(np.sum(weights))
    if w_sum <= 0:
        return 0.0, 1.0

    yy, xx = np.mgrid[0 : sub.shape[0], 0 : sub.shape[1]].astype(np.float64)
    my = float(np.sum(weights * yy) / w_sum)
    mx = float(np.sum(weights * xx) / w_sum)
    var = float(np.sum(weights * ((xx - mx) ** 2 + (yy - my) ** 2)) / (2.0 * w_sum))
    sigma = float(np.sqrt(max(var, 0.0)))
    return sigma, center_frac


def _measure_duration(snr_curve: np.ndarray, peak_idx: int, thresh: float = 3.0) -> tuple[int, int]:
    """Find contiguous [start, end] frame interval around peak_idx where SNR >= thresh.

    Allows a single-frame dip (e.g., momentary seeing wobble) if the next frame recovers.
    """
    n = len(snr_curve)
    start = peak_idx
    while start > 0:
        if snr_curve[start - 1] >= thresh:
            start -= 1
        elif start > 1 and snr_curve[start - 2] >= thresh:
            start -= 2
        else:
            break

    end = peak_idx
    while end < n - 1:
        if snr_curve[end + 1] >= thresh:
            end += 1
        elif end < n - 2 and snr_curve[end + 2] >= thresh:
            end += 2
        else:
            break

    return start, end


def scan_video(video: SerVideo, config: Optional[DetectorConfig] = None) -> ScanResult:
    """Run full planet alignment, differential photometry, and bolide flash classification."""
    cfg = config or DetectorConfig()
    frames = video.frames
    n_frames, h, w = frames.shape

    # 1. Sensor-plane hot-pixel map (computed BEFORE planet alignment so fixed chip defects stand out)
    raw_median = np.median(frames, axis=0)
    raw_local_bg = median_filter(raw_median, size=3)
    sensor_defect_diff = raw_median - raw_local_bg
    defect_mad = max(1.4826 * float(np.median(np.abs(sensor_defect_diff))), 1.0)
    sensor_defect_snr_map = sensor_defect_diff / defect_mad

    # 2. Sub-pixel planet registration
    aligned, shifts_xy = align_planet_frames(frames)

    # 3. Reference Jupiter image and illuminated disk mask
    median_image = np.median(aligned, axis=0).astype(np.float32)
    disk_peak = float(np.percentile(median_image, 99.5))
    disk_mask = binary_fill_holes(median_image > (0.08 * disk_peak))
    limb_dist_map = distance_transform_edt(disk_mask)

    # 3. Differential residual cube (subtract per-pixel temporal median)
    residual_cube = aligned - median_image[None, :, :]

    # Robust per-pixel temporal noise (MAD -> Gaussian sigma)
    mad = np.median(np.abs(residual_cube), axis=0)
    sigma_raw = np.maximum(1.4826 * mad, float(np.percentile(1.4826 * mad[disk_mask], 10)) * 0.5)

    # 3D spatio-temporal matched filter (boosts multi-frame PSF bolides, suppresses single-frame noise)
    mf_cube = gaussian_filter(
        residual_cube,
        sigma=(cfg.temporal_match_sigma_frames, cfg.psf_match_sigma_px, cfg.psf_match_sigma_px),
    )
    mf_mad = np.median(np.abs(mf_cube), axis=0)
    sigma_mf = np.maximum(1.4826 * mf_mad, float(np.percentile(1.4826 * mf_mad[disk_mask], 10)) * 0.5)

    raw_snr_cube = residual_cube / sigma_raw[None, :, :]
    mf_snr_cube = mf_cube / sigma_mf[None, :, :]

    # Classic DeTeCt Max - Median map and peak SNR maps
    max_minus_median = np.max(residual_cube, axis=0) * disk_mask
    max_raw_snr_map = np.max(raw_snr_cube, axis=0) * disk_mask
    max_mf_snr_map = np.max(mf_snr_cube, axis=0) * disk_mask

    # Combined detection map so sharp false positives (cosmic rays/hot pixels) also get
    # surfaced and explicitly rejected by physics filters for full transparency.
    combined_snr_map = np.maximum(max_mf_snr_map, 0.55 * max_raw_snr_map)

    # 4. Extract local spatial maxima on Jupiter's disk
    local_max = maximum_filter(combined_snr_map, size=cfg.peak_separation_px)
    peak_mask = (
        (combined_snr_map == local_max)
        & (combined_snr_map >= cfg.candidate_snr_threshold)
        & disk_mask
    )
    peak_ys, peak_xs = np.nonzero(peak_mask)

    # Sort candidates by descending combined SNR
    order = np.argsort(-combined_snr_map[peak_ys, peak_xs])
    peak_ys = peak_ys[order]
    peak_xs = peak_xs[order]

    # Measure planet centroid in aligned reference frame
    p_cy, p_cx = center_of_mass(np.where(disk_mask, np.clip(median_image, 0.0, None), 0.0))

    yy, xx = np.mgrid[0:h, 0:w]
    min_frames = max(3, int(round(cfg.min_duration_sec * video.fps)))

    candidates: list[FlashCandidate] = []
    for idx, (py, px) in enumerate(zip(peak_ys, peak_xs), start=1):
        # Determine peak frame (prefer matched filter peak if strong, else raw peak)
        mf_peak_t = int(np.argmax(mf_snr_cube[:, py, px]))
        raw_peak_t = int(np.argmax(raw_snr_cube[:, py, px]))
        peak_mf_snr = float(mf_snr_cube[mf_peak_t, py, px])
        peak_raw_snr = float(raw_snr_cube[raw_peak_t, py, px])

        peak_t = mf_peak_t if peak_mf_snr >= 0.65 * peak_raw_snr else raw_peak_t

        # Extract circular aperture photometry light curve minus local annulus
        dist_sq = (xx - px) ** 2 + (yy - py) ** 2
        ap_mask = dist_sq <= cfg.aperture_radius_px**2
        ann_mask = (dist_sq >= (cfg.aperture_radius_px + 2.0) ** 2) & (
            dist_sq <= (cfg.aperture_radius_px + 5.0) ** 2
        ) & disk_mask

        ap_flux = np.sum(residual_cube[:, ap_mask], axis=1)
        if np.any(ann_mask):
            ann_bg = np.median(residual_cube[:, ann_mask], axis=1) * int(np.sum(ap_mask))
            lc_adu = ap_flux - ann_bg
        else:
            lc_adu = ap_flux

        lc_med = float(np.median(lc_adu))
        lc_sigma = max(1.4826 * float(np.median(np.abs(lc_adu - lc_med))), 1e-6)
        lc_snr = (lc_adu - lc_med) / lc_sigma

        # Measure temporal extent of the flash (use slightly gentler 2.5σ wing threshold
        # on the aperture light curve to accurately trace faint bolide decay tails)
        start_f, end_f = _measure_duration(lc_snr, peak_t, thresh=2.5)
        duration_frames = end_f - start_f + 1
        duration_sec = duration_frames / video.fps

        # Measure PSF shape on the single peak frame (prevents drifting hot pixels from smearing wider)
        patch_r = 5
        y0, y1 = max(0, py - patch_r), min(h, py + patch_r + 1)
        x0, x1 = max(0, px - patch_r), min(w, px + patch_r + 1)
        patch = residual_cube[peak_t, y0:y1, x0:x1]
        psf_sigma, center_frac = _measure_patch_psf(patch)

        # Map peak back to raw sensor coordinates to test for fixed camera hot pixels
        sx = int(round(px + shifts_xy[peak_t, 0]))
        sy = int(round(py + shifts_xy[peak_t, 1]))
        sy0, sy1 = max(0, sy - 1), min(h, sy + 2)
        sx0, sx1 = max(0, sx - 1), min(w, sx + 2)
        sensor_defect_snr = (
            float(np.max(sensor_defect_snr_map[sy0:sy1, sx0:sx1]))
            if sy0 < sy1 and sx0 < sx1
            else 0.0
        )

        limb_dist = float(limb_dist_map[py, px])
        peak_res_adu = float(residual_cube[peak_t, py, px])
        raw_to_mf_ratio = peak_raw_snr / max(peak_mf_snr, 1e-6)

        # Physics-based false-positive classification
        reasons: list[str] = []
        if peak_mf_snr < cfg.min_confirmed_snr:
            reasons.append(f"low_matched_filter_snr ({peak_mf_snr:.1f} < {cfg.min_confirmed_snr:.1f})")
        if duration_frames < min_frames:
            reasons.append(
                f"too_brief ({duration_frames} frames / {duration_sec:.2f}s < {min_frames} frames)"
            )
        if duration_frames > int(cfg.max_duration_fraction * n_frames):
            reasons.append(f"too_persistent ({duration_frames} frames)")
        if sensor_defect_snr > cfg.max_sensor_defect_snr:
            reasons.append(f"sensor_hot_pixel (chip_defect_snr={sensor_defect_snr:.1f}σ)")
        if (
            psf_sigma < cfg.min_psf_sigma_px
            or center_frac > cfg.max_center_flux_fraction
            or raw_to_mf_ratio > cfg.max_raw_to_mf_snr_ratio
        ):
            reasons.append(
                f"sub_psf_sharp (sigma={psf_sigma:.2f}px, center_frac={center_frac:.2f}, raw/mf={raw_to_mf_ratio:.2f})"
            )
        if limb_dist < cfg.min_limb_distance_px:
            reasons.append(f"near_limb ({limb_dist:.1f}px < {cfg.min_limb_distance_px:.1f}px)")

        # Check active fraction across entire video (catches smeared hot pixels that recur)
        active_total = int(np.sum(lc_snr >= 3.0))
        if active_total > int(cfg.max_duration_fraction * n_frames):
            reasons.append(f"recurring_defect ({active_total}/{n_frames} frames active)")

        candidates.append(
            FlashCandidate(
                candidate_id=idx,
                x=float(px),
                y=float(py),
                planet_dx=float(px - p_cx),
                planet_dy=float(py - p_cy),
                peak_frame=peak_t,
                peak_time_sec=float(video.timestamps_sec[peak_t]),
                start_frame=start_f,
                end_frame=end_f,
                duration_frames=duration_frames,
                duration_sec=duration_sec,
                peak_mf_snr=peak_mf_snr,
                peak_raw_snr=peak_raw_snr,
                peak_residual_adu=peak_res_adu,
                psf_sigma_px=psf_sigma,
                center_flux_fraction=center_frac,
                limb_distance_px=limb_dist,
                is_bolide=(len(reasons) == 0),
                rejection_reasons=reasons,
                lightcurve_adu=[float(v) for v in lc_adu],
                lightcurve_snr=[float(v) for v in lc_snr],
            )
        )

    return ScanResult(
        fps=video.fps,
        num_frames=n_frames,
        planet_center=(float(p_cx), float(p_cy)),
        shifts_xy=shifts_xy,
        median_image=median_image,
        max_minus_median=max_minus_median,
        max_mf_snr_map=max_mf_snr_map,
        disk_mask=disk_mask,
        aligned_frames=aligned,
        residual_cube=residual_cube,
        timestamps_sec=video.timestamps_sec,
        candidates=candidates,
    )
