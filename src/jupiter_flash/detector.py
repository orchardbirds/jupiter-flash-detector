"""Planet registration, rolling-background differential photometry, and impact-flash classification.

Supports:
- Constant-memory overlapping chunk streaming for multi-GB .ser and .avi recordings
- Rolling anchor-median temporal background subtraction to remove Jupiter's axial rotation
- Apple Silicon MLX Metal GPU acceleration with automatic CPU fallback
- Physics-based false-positive rejection (sensor hot pixels, cosmic rays, limb scintillation)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.ndimage import (
    binary_fill_holes,
    center_of_mass,
    distance_transform_edt,
    gaussian_filter,
    maximum_filter,
    median_filter,
)

from jupiter_flash.accel import (
    fft_subpixel_shifts_batch,
    gaussian_filter_3d,
    median_axis0,
    resolve_backend,
    shift_frames_batch,
    vectorized_planet_centroids,
)
from jupiter_flash.io import VideoStream, open_video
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
    max_sensor_defect_snr: float = 15.0
    max_raw_to_mf_snr_ratio: float = 1.8
    psf_match_sigma_px: float = 1.4
    temporal_match_sigma_frames: float = 1.5
    peak_separation_px: int = 11
    aperture_radius_px: float = 3.0
    # Rolling background settings (removes Jupiter's rotation over multi-minute captures)
    background_mode: str = "rolling"  # "rolling" | "global"
    rolling_window_sec: float = 5.0
    rolling_step_sec: float = 1.5
    # Streaming & hardware acceleration
    chunk_frames: int = 900
    overlap_frames: int = 60
    backend: str = "auto"  # "auto" | "mlx" | "cpu"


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
    lightcurve_time_sec: list[float]
    lightcurve_adu: list[float]
    lightcurve_snr: list[float]
    peak_patch: np.ndarray  # small (29, 29) residual cutout for plotting without keeping full cube

    def to_summary_dict(self) -> dict:
        d = asdict(self)
        d.pop("lightcurve_time_sec", None)
        d.pop("lightcurve_adu", None)
        d.pop("lightcurve_snr", None)
        d.pop("peak_patch", None)
        return d


@dataclass
class ScanResult:
    fps: float
    num_frames: int
    backend_used: str
    background_mode: str
    num_chunks: int
    planet_center: tuple[float, float]
    median_image: np.ndarray  # (H, W) aligned reference Jupiter
    max_minus_median: np.ndarray  # (H, W) classic DeTeCt differential map
    max_mf_snr_map: np.ndarray  # (H, W) max 3D matched-filter SNR map
    disk_mask: np.ndarray  # (H, W) bool
    candidates: list[FlashCandidate]

    @property
    def confirmed_bolides(self) -> list[FlashCandidate]:
        return [c for c in self.candidates if c.is_bolide]

    @property
    def rejected_candidates(self) -> list[FlashCandidate]:
        return [c for c in self.candidates if not c.is_bolide]


def _estimate_sky_backgrounds(frames: np.ndarray, border: int = 12) -> np.ndarray:
    """Vectorized per-frame sky background estimate from the outer image border."""
    b = min(border, frames.shape[1] // 6, frames.shape[2] // 6)
    b = max(b, 2)
    n = frames.shape[0]
    top = frames[:, :b, :].reshape(n, -1)
    bottom = frames[:, -b:, :].reshape(n, -1)
    left = frames[:, b:-b, :b].reshape(n, -1)
    right = frames[:, b:-b, -b:].reshape(n, -1)
    ring = np.concatenate([top, bottom, left, right], axis=1)
    return np.median(ring, axis=1).astype(np.float32)


def _compute_sensor_defect_snr_map(sample_frames: np.ndarray) -> np.ndarray:
    """Identify persistent camera hot pixels in raw unaligned sensor coordinates."""
    raw_median = np.median(sample_frames, axis=0)
    raw_local_bg = median_filter(raw_median, size=3)
    diff = raw_median - raw_local_bg

    # Scale by max(disk MAD, 1% of local brightness) so smooth cloud-belt curvature
    # stays <1σ while true single-pixel sensor defects still stand out at >25σ.
    sky = float(np.percentile(raw_median, 20))
    peak = float(np.percentile(raw_median, 99.5))
    disk = raw_median > (sky + 0.1 * max(peak - sky, 1.0))
    ref_diffs = diff[disk] if np.any(disk) else diff.ravel()
    mad = max(1.4826 * float(np.median(np.abs(ref_diffs))), 10.0)
    scale = np.maximum(mad, 0.01 * np.clip(raw_local_bg, 0.0, None))
    return (diff / scale).astype(np.float32)


def align_planet_frames(
    frames: np.ndarray,
    *,
    reference_template: Optional[np.ndarray] = None,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Register Jupiter to frame center with coarse centroid + sub-pixel FFT refinement.

    Returns:
        aligned: (N, H, W) float32 background-subtracted & aligned frames
        shifts_xy: (N, 2) measured (dx, dy) planet displacement from frame center in raw frames
        ref_template: (H, W) float32 reference image used for alignment
    """
    n_frames, h, w = frames.shape
    target_cy = (h - 1) / 2.0
    target_cx = (w - 1) / 2.0

    # Pass 1: Background subtraction + vectorized coarse centroiding
    bgs = _estimate_sky_backgrounds(frames)
    sub_frames = frames - bgs[:, None, None]
    centroids_yx = vectorized_planet_centroids(sub_frames, backend=backend)
    coarse_shifts_dy_dx = np.empty((n_frames, 2), dtype=np.float64)
    coarse_shifts_dy_dx[:, 0] = target_cy - centroids_yx[:, 0]
    coarse_shifts_dy_dx[:, 1] = target_cx - centroids_yx[:, 1]

    coarse = shift_frames_batch(sub_frames, coarse_shifts_dy_dx, order=1, backend=backend)

    # Use provided global reference template (for multi-chunk consistency) or build one
    ref_template = (
        reference_template.astype(np.float32)
        if reference_template is not None
        else median_axis0(coarse, backend=backend)
    )

    # Pass 2: Batched sub-pixel FFT refinement + bicubic shift
    fine_delta_dy_dx = fft_subpixel_shifts_batch(ref_template, coarse, backend=backend)
    total_dy_dx = coarse_shifts_dy_dx + fine_delta_dy_dx
    aligned = shift_frames_batch(sub_frames, total_dy_dx, order=3, backend=backend)

    # Global transparency/flux normalization across the illuminated disk
    sample_idx = np.unique(np.linspace(0, n_frames - 1, min(61, n_frames), dtype=int))
    median_img = median_axis0(aligned[sample_idx], backend=backend)
    bright_mask = median_img > (0.25 * float(np.percentile(median_img, 99.5)))
    ref_flux = float(np.sum(median_img[bright_mask]))
    if ref_flux > 0:
        frame_fluxes = np.sum(aligned[:, bright_mask], axis=1)
        valid = frame_fluxes > (0.5 * ref_flux)
        scales = np.ones(n_frames, dtype=np.float32)
        scales[valid] = (ref_flux / frame_fluxes[valid]).astype(np.float32)
        aligned *= scales[:, None, None]

    # Return raw planet displacement (dx, dy) = opposite of shift applied to center it
    shifts_xy = np.stack([-total_dy_dx[:, 1], -total_dy_dx[:, 0]], axis=1)
    return aligned, shifts_xy, ref_template


def compute_background_residuals(
    aligned: np.ndarray,
    *,
    fps: float,
    mode: str = "rolling",
    window_sec: float = 5.0,
    step_sec: float = 1.5,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract static or rolling temporal background to produce residual cube (N, H, W).

    Rolling mode uses strided local temporal medians (over `window_sec`) linearly interpolated
    between anchors spaced by `step_sec`. This removes Jupiter's smooth axial rotation across
    multi-minute captures while remaining immune to bolide flashes (<40% of window) and cosmic rays.

    Returns:
        residual_cube: (N, H, W) float32
        chunk_median: (H, W) float32 representative Jupiter disk image for this chunk
    """
    n_frames = aligned.shape[0]
    window_frames = max(15, int(round(window_sec * fps)))
    if mode != "rolling" or n_frames <= int(1.25 * window_frames):
        chunk_median = median_axis0(aligned, backend=backend)
        return (aligned - chunk_median[None, :, :]).astype(np.float32), chunk_median

    step_frames = max(10, int(round(step_sec * fps)))
    anchors = list(range(0, n_frames, step_frames))
    if anchors[-1] != n_frames - 1:
        anchors.append(n_frames - 1)

    half_w = window_frames // 2
    anchor_bgs = np.empty((len(anchors), aligned.shape[1], aligned.shape[2]), dtype=np.float32)
    anchor_times = np.empty(len(anchors), dtype=np.float32)
    for k, a in enumerate(anchors):
        # Clamp window length near boundaries so every anchor spans a full `window_frames`
        lo = max(0, min(a - half_w, n_frames - window_frames))
        hi = min(n_frames, lo + window_frames)
        anchor_bgs[k] = median_axis0(aligned[lo:hi], backend=backend)
        anchor_times[k] = 0.5 * (lo + hi - 1)

    chunk_median = np.median(anchor_bgs, axis=0).astype(np.float32)

    # Deduplicate any identical clamped edge anchors while preserving >=2 distinct midpoints
    uniq_idx = [0]
    for k in range(1, len(anchors)):
        if anchor_times[k] > anchor_times[uniq_idx[-1]] + 1e-3:
            uniq_idx.append(k)
    anchor_bgs = anchor_bgs[uniq_idx]
    anchor_times = anchor_times[uniq_idx]

    if len(anchor_times) == 1:
        return (aligned - anchor_bgs[0][None, :, :]).astype(np.float32), chunk_median

    # Piecewise linear interpolation between true window midpoints + linear edge extrapolation
    # so Jupiter's smooth axial rotation is tracked accurately even at frame 0 and frame N-1.
    residual = np.empty_like(aligned, dtype=np.float32)
    t_all = np.arange(n_frames, dtype=np.float32)
    seg_idx = np.clip(
        np.searchsorted(anchor_times, t_all, side="right") - 1,
        0,
        len(anchor_times) - 2,
    )
    for k in range(len(anchor_times) - 1):
        mask = seg_idx == k
        if not np.any(mask):
            continue
        t0, t1 = float(anchor_times[k]), float(anchor_times[k + 1])
        alpha = ((t_all[mask] - t0) / max(t1 - t0, 1e-6))[:, None, None]
        bg_interp = (1.0 - alpha) * anchor_bgs[k][None, :, :] + alpha * anchor_bgs[k + 1][None, :, :]
        residual[mask] = aligned[mask] - bg_interp

    return residual, chunk_median


def _measure_patch_psf(patch: np.ndarray) -> tuple[float, float]:
    """Measure second-moment PSF sigma (px) and central-pixel flux concentration."""
    pos = np.clip(patch, 0.0, None)
    ph, pw = pos.shape
    cy, cx = ph // 2, pw // 2

    box3 = pos[max(0, cy - 1) : cy + 2, max(0, cx - 1) : cx + 2]
    box3_sum = float(np.sum(box3))
    center_frac = float(pos[cy, cx] / box3_sum) if box3_sum > 0 else 1.0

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


def _measure_duration(snr_curve: np.ndarray, peak_idx: int, thresh: float = 2.5) -> tuple[int, int]:
    """Find contiguous [start, end] frame interval around peak_idx where SNR >= thresh."""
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


def _analyze_chunk(
    frames: np.ndarray,
    timestamps_sec: np.ndarray,
    *,
    frame_offset: int,
    fps: float,
    cfg: DetectorConfig,
    active_backend: str,
    sensor_defect_snr_map: np.ndarray,
    reference_template: Optional[np.ndarray] = None,
) -> tuple[list[FlashCandidate], np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    """Run registration, rolling background subtraction, 3D matched filter, and classification on one chunk."""
    n_frames, h, w = frames.shape

    aligned, shifts_xy, ref_template = align_planet_frames(
        frames, reference_template=reference_template, backend=active_backend
    )
    residual_cube, chunk_median = compute_background_residuals(
        aligned,
        fps=fps,
        mode=cfg.background_mode,
        window_sec=cfg.rolling_window_sec,
        step_sec=cfg.rolling_step_sec,
        backend=active_backend,
    )

    disk_peak = float(np.percentile(chunk_median, 99.5))
    disk_mask = binary_fill_holes(chunk_median > (0.08 * disk_peak))
    limb_dist_map = distance_transform_edt(disk_mask)

    mad = median_axis0(np.abs(residual_cube), backend=active_backend)
    sigma_raw = np.maximum(
        1.4826 * mad, float(np.percentile(1.4826 * mad[disk_mask], 10)) * 0.5
    )

    mf_cube = gaussian_filter_3d(
        residual_cube,
        sigma_t=cfg.temporal_match_sigma_frames,
        sigma_xy=cfg.psf_match_sigma_px,
        backend=active_backend,
    )
    mf_mad = median_axis0(np.abs(mf_cube), backend=active_backend)
    raw_sigma_mf = 1.4826 * mf_mad
    # Smooth local noise floor prevents short-chunk MAD underestimation on individual pixels
    smooth_sigma_mf = gaussian_filter(raw_sigma_mf, sigma=3.0)
    sigma_mf = np.maximum(
        np.maximum(raw_sigma_mf, 0.85 * smooth_sigma_mf),
        float(np.percentile(raw_sigma_mf[disk_mask], 10)) * 0.5,
    )

    raw_snr_cube = residual_cube / sigma_raw[None, :, :]
    mf_snr_cube = mf_cube / sigma_mf[None, :, :]

    max_minus_median = np.max(residual_cube, axis=0) * disk_mask
    max_raw_snr_map = np.max(raw_snr_cube, axis=0) * disk_mask
    max_mf_snr_map = np.max(mf_snr_cube, axis=0) * disk_mask

    combined_snr_map = np.maximum(max_mf_snr_map, 0.55 * max_raw_snr_map)

    local_max = maximum_filter(combined_snr_map, size=cfg.peak_separation_px)
    peak_mask = (
        (combined_snr_map == local_max)
        & (combined_snr_map >= cfg.candidate_snr_threshold)
        & disk_mask
    )
    peak_ys, peak_xs = np.nonzero(peak_mask)
    order = np.argsort(-combined_snr_map[peak_ys, peak_xs])
    peak_ys = peak_ys[order]
    peak_xs = peak_xs[order]

    p_cy, p_cx = center_of_mass(np.where(disk_mask, np.clip(chunk_median, 0.0, None), 0.0))
    yy, xx = np.mgrid[0:h, 0:w]
    min_frames = max(3, int(round(cfg.min_duration_sec * fps)))

    candidates: list[FlashCandidate] = []
    for idx, (py, px) in enumerate(zip(peak_ys, peak_xs), start=1):
        mf_peak_t = int(np.argmax(mf_snr_cube[:, py, px]))
        raw_peak_t = int(np.argmax(raw_snr_cube[:, py, px]))
        peak_mf_snr = float(mf_snr_cube[mf_peak_t, py, px])
        peak_raw_snr = float(raw_snr_cube[raw_peak_t, py, px])
        peak_t = mf_peak_t if peak_mf_snr >= 0.65 * peak_raw_snr else raw_peak_t

        dist_sq = (xx - px) ** 2 + (yy - py) ** 2
        ap_mask = dist_sq <= cfg.aperture_radius_px**2
        ann_mask = (
            (dist_sq >= (cfg.aperture_radius_px + 2.0) ** 2)
            & (dist_sq <= (cfg.aperture_radius_px + 5.0) ** 2)
            & disk_mask
        )

        ap_flux = np.sum(residual_cube[:, ap_mask], axis=1)
        if np.any(ann_mask):
            ann_bg = np.median(residual_cube[:, ann_mask], axis=1) * int(np.sum(ap_mask))
            lc_adu = ap_flux - ann_bg
        else:
            lc_adu = ap_flux

        lc_med = float(np.median(lc_adu))
        lc_sigma = max(1.4826 * float(np.median(np.abs(lc_adu - lc_med))), 1e-6)
        lc_snr = (lc_adu - lc_med) / lc_sigma

        start_local, end_local = _measure_duration(lc_snr, peak_t, thresh=2.0)
        duration_frames = end_local - start_local + 1
        duration_sec = duration_frames / fps

        # PSF cutout on single peak frame
        patch_r = 5
        y0, y1 = max(0, py - patch_r), min(h, py + patch_r + 1)
        x0, x1 = max(0, px - patch_r), min(w, px + patch_r + 1)
        psf_sigma, center_frac = _measure_patch_psf(residual_cube[peak_t, y0:y1, x0:x1])

        # Larger 29x29 display cutout saved on candidate (keeps memory constant across chunks)
        disp_r = 14
        dy0, dy1 = max(0, py - disp_r), min(h, py + disp_r + 1)
        dx0, dx1 = max(0, px - disp_r), min(w, px + disp_r + 1)
        peak_patch = residual_cube[peak_t, dy0:dy1, dx0:dx1].copy()

        # Sensor-plane hot pixel check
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
                peak_frame=frame_offset + peak_t,
                peak_time_sec=float(timestamps_sec[peak_t]),
                start_frame=frame_offset + start_local,
                end_frame=frame_offset + end_local,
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
                lightcurve_time_sec=[float(t) for t in timestamps_sec],
                lightcurve_adu=[float(v) for v in lc_adu],
                lightcurve_snr=[float(v) for v in lc_snr],
                peak_patch=peak_patch,
            )
        )

    return candidates, chunk_median, max_minus_median, max_mf_snr_map, disk_mask, (float(p_cx), float(p_cy))


def _deduplicate_candidates(candidates: list[FlashCandidate]) -> list[FlashCandidate]:
    """Merge duplicate detections of the same event from overlapping chunk borders."""
    if not candidates:
        return []

    # Sort confirmed bolides first, then descending matched-filter SNR
    sorted_cands = sorted(
        candidates, key=lambda c: (not c.is_bolide, -max(c.peak_mf_snr, 0.55 * c.peak_raw_snr))
    )
    kept: list[FlashCandidate] = []
    for cand in sorted_cands:
        is_dup = False
        for existing in kept:
            spatial_dist = float(np.hypot(cand.x - existing.x, cand.y - existing.y))
            time_dist = abs(cand.peak_frame - existing.peak_frame)
            if spatial_dist <= 8.0 and time_dist <= 20:
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)

    # Re-assign clean sequential IDs sorted by detection strength
    kept.sort(key=lambda c: -max(c.peak_mf_snr, 0.55 * c.peak_raw_snr))
    for i, c in enumerate(kept, start=1):
        c.candidate_id = i
    return kept


def scan_video(video: SerVideo, config: Optional[DetectorConfig] = None) -> ScanResult:
    """Scan an in-memory SerVideo (chunks automatically if longer than config.chunk_frames)."""
    cfg = config or DetectorConfig()
    active_backend = resolve_backend(cfg.backend)
    frames = video.frames
    ts = video.timestamps_sec
    total = len(frames)

    # Sample evenly for sensor-plane hot pixel map
    sample_idx = np.unique(np.linspace(0, total - 1, min(120, total), dtype=int))
    sensor_defect_snr_map = _compute_sensor_defect_snr_map(frames[sample_idx])

    step = max(1, cfg.chunk_frames - cfg.overlap_frames)
    all_candidates: list[FlashCandidate] = []
    global_median: Optional[np.ndarray] = None
    global_max_diff: Optional[np.ndarray] = None
    global_max_snr: Optional[np.ndarray] = None
    global_disk_mask: Optional[np.ndarray] = None
    planet_center = (frames.shape[2] / 2.0, frames.shape[1] / 2.0)
    num_chunks = 0

    start = 0
    while start < total:
        end = min(total, start + cfg.chunk_frames)
        cands, c_med, c_diff, c_snr, c_mask, p_center = _analyze_chunk(
            frames[start:end],
            ts[start:end],
            frame_offset=start,
            fps=video.fps,
            cfg=cfg,
            active_backend=active_backend,
            sensor_defect_snr_map=sensor_defect_snr_map,
            reference_template=global_median,
        )
        all_candidates.extend(cands)
        if global_median is None:
            global_median = c_med
            global_max_diff = c_diff
            global_max_snr = c_snr
            global_disk_mask = c_mask
            planet_center = p_center
        else:
            global_max_diff = np.maximum(global_max_diff, c_diff)
            global_max_snr = np.maximum(global_max_snr, c_snr)
        num_chunks += 1
        if end >= total:
            break
        start += step

    deduped = _deduplicate_candidates(all_candidates)
    return ScanResult(
        fps=video.fps,
        num_frames=total,
        backend_used=active_backend,
        background_mode=cfg.background_mode,
        num_chunks=num_chunks,
        planet_center=planet_center,
        median_image=global_median,
        max_minus_median=global_max_diff,
        max_mf_snr_map=global_max_snr,
        disk_mask=global_disk_mask,
        candidates=deduped,
    )


def scan_video_stream(
    stream: VideoStream,
    config: Optional[DetectorConfig] = None,
    *,
    max_frames: Optional[int] = None,
) -> ScanResult:
    """Scan a .ser or .avi/.mp4 VideoStream in constant-memory overlapping chunks."""
    cfg = config or DetectorConfig()
    active_backend = resolve_backend(cfg.backend)
    fps = stream.metadata.fps
    total = (
        min(stream.metadata.num_frames, max_frames)
        if max_frames is not None
        else stream.metadata.num_frames
    )

    sample_raw = stream.sample_frames(count=120)
    sensor_defect_snr_map = _compute_sensor_defect_snr_map(sample_raw)

    all_candidates: list[FlashCandidate] = []
    global_median: Optional[np.ndarray] = None
    global_max_diff: Optional[np.ndarray] = None
    global_max_snr: Optional[np.ndarray] = None
    global_disk_mask: Optional[np.ndarray] = None
    planet_center = (stream.metadata.width / 2.0, stream.metadata.height / 2.0)
    num_chunks = 0
    frames_seen = 0

    for start, end, chunk_frames, chunk_ts in stream.iter_chunks(
        chunk_frames=cfg.chunk_frames,
        overlap_frames=cfg.overlap_frames,
        max_frames=max_frames,
    ):
        if len(chunk_frames) == 0:
            break
        frames_seen = max(frames_seen, end)
        cands, c_med, c_diff, c_snr, c_mask, p_center = _analyze_chunk(
            chunk_frames,
            chunk_ts,
            frame_offset=start,
            fps=fps,
            cfg=cfg,
            active_backend=active_backend,
            sensor_defect_snr_map=sensor_defect_snr_map,
            reference_template=global_median,
        )
        all_candidates.extend(cands)
        if global_median is None:
            global_median = c_med
            global_max_diff = c_diff
            global_max_snr = c_snr
            global_disk_mask = c_mask
            planet_center = p_center
        else:
            global_max_diff = np.maximum(global_max_diff, c_diff)
            global_max_snr = np.maximum(global_max_snr, c_snr)
        num_chunks += 1

    deduped = _deduplicate_candidates(all_candidates)
    return ScanResult(
        fps=fps,
        num_frames=frames_seen or total,
        backend_used=active_backend,
        background_mode=cfg.background_mode,
        num_chunks=num_chunks,
        planet_center=planet_center,
        median_image=global_median,
        max_minus_median=global_max_diff,
        max_mf_snr_map=global_max_snr,
        disk_mask=global_disk_mask,
        candidates=deduped,
    )


def scan_file(
    path: str | Path,
    config: Optional[DetectorConfig] = None,
    *,
    default_fps: float = 30.0,
    max_frames: Optional[int] = None,
) -> ScanResult:
    """Convenience entry point to stream-scan any .ser, .avi, .mp4, or .mov recording."""
    with open_video(path, default_fps=default_fps) as stream:
        return scan_video_stream(stream, config=config, max_frames=max_frames)
