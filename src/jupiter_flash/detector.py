"""Planet registration, rolling-background differential photometry, and impact-flash classification.

Supports:
- Constant-memory overlapping chunk streaming for multi-GB .ser and .avi recordings
- Automatic bad-frame quality gate (drops cloud blackouts, dropped frames, severe seeing blowouts)
- Rolling anchor-median temporal background subtraction (handles Jupiter rotation & alt-az field rotation)
- Apple Silicon MLX Metal GPU acceleration with automatic CPU fallback
- Physics-based false-positive rejection (sensor hot pixels, cosmic rays, limb scintillation,
  and moving objects / satellite streaks)
- Compact blink-cutout capture for side-by-side animated verification GIFs
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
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
from jupiter_flash.chromatic import ChromaticAnalysis, analyze_candidate_chromaticity
from jupiter_flash.dewarping import dewarp_frames_to_reference
from jupiter_flash.io import VideoStream, open_video
from jupiter_flash.physics import (
    BolidePhysics,
    CaptureSensitivity,
    estimate_bolide_physics,
    estimate_capture_sensitivity,
    estimate_jupiter_limb_radii,
)
from jupiter_flash.ser import SerVideo


@dataclass
class DetectorConfig:
    candidate_snr_threshold: float = 5.5
    min_confirmed_snr: float = 6.0
    min_aperture_snr: float = 4.5
    min_duration_sec: float = 0.12  # ~4 frames at 30 fps
    max_duration_sec: float = 3.5  # Real Jovian bolides last ~0.2-3.0 s
    max_duration_fraction: float = 0.35
    min_psf_sigma_px: float = 0.85
    max_center_flux_fraction: float = 0.52
    min_limb_distance_px: float = 5.0
    max_sensor_defect_snr: float = 15.0
    max_raw_to_mf_snr_ratio: float = 1.8
    max_centroid_drift_px: float = 3.5  # Rejects streaking satellites / moving transits
    max_dipole_ratio: float = 0.72  # Rejects seeing-warp +/- edge dipoles (real bolides are monopoles)
    min_dipole_neg_snr: float = 4.0
    psf_match_sigma_px: float = 1.4
    temporal_match_sigma_frames: float = 1.5
    peak_separation_px: int = 11
    aperture_radius_px: float = 3.0
    # Bad-frame quality gate (clouds, dropped frames, severe seeing blowouts)
    enable_quality_gate: bool = True
    min_flux_fraction: float = 0.45
    min_sharpness_fraction: float = 0.65
    # Rolling background settings (removes Jupiter's rotation over multi-minute captures)
    background_mode: str = "rolling"  # "rolling" | "global"
    rolling_window_sec: float = 5.0
    rolling_step_sec: float = 1.5
    # Streaming & hardware acceleration
    chunk_frames: int = 900
    overlap_frames: int = 60
    backend: str = "auto"  # "auto" | "mlx" | "cpu"
    # Novel v0.6 features: chromatic RGB verification, self-calibrating limits, seeing de-warping
    enable_chromatic: bool = True
    enable_sensitivity: bool = True
    enable_dewarp: bool = False
    dewarp_max_px: float = 3.5
    dewarp_smooth_sigma_px: float = 10.0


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
    centroid_drift_px: float
    dipole_ratio: float
    is_bolide: bool
    rejection_reasons: list[str]
    physics: Optional[BolidePhysics]
    chromatic: Optional[ChromaticAnalysis]
    lightcurve_time_sec: list[float]
    lightcurve_adu: list[float]
    lightcurve_snr: list[float]
    peak_patch: np.ndarray  # (29, 29) peak residual cutout
    blink_aligned: np.ndarray  # (K, 29, 29) aligned Jupiter cutouts around flash
    blink_residual: np.ndarray  # (K, 29, 29) residual cutouts around flash
    blink_frames: list[int]  # original video frame indices for each blink frame
    blink_times_sec: list[float]  # timestamps for each blink frame

    def to_summary_dict(self) -> dict:
        d = asdict(self)
        for key in (
            "lightcurve_time_sec",
            "lightcurve_adu",
            "lightcurve_snr",
            "peak_patch",
            "blink_aligned",
            "blink_residual",
            "blink_frames",
            "blink_times_sec",
        ):
            d.pop(key, None)
        return d


@dataclass
class ScanResult:
    fps: float
    num_frames: int
    frames_analyzed: int
    frames_dropped_quality: int
    backend_used: str
    background_mode: str
    num_chunks: int
    planet_center: tuple[float, float]
    median_image: np.ndarray  # (H, W) aligned reference Jupiter
    max_minus_median: np.ndarray  # (H, W) classic DeTeCt differential map
    max_mf_snr_map: np.ndarray  # (H, W) max 3D matched-filter SNR map
    disk_mask: np.ndarray  # (H, W) bool
    candidates: list[FlashCandidate]
    sensitivity: Optional[CaptureSensitivity] = None
    mean_dewarp_px: float = 0.0
    start_time_utc: Optional[datetime] = None
    end_time_utc: Optional[datetime] = None
    observer: str = ""
    instrument: str = ""
    telescope: str = ""

    @property
    def confirmed_bolides(self) -> list[FlashCandidate]:
        return [c for c in self.candidates if c.is_bolide]

    @property
    def rejected_candidates(self) -> list[FlashCandidate]:
        return [c for c in self.candidates if not c.is_bolide]

    @property
    def monitored_duration_sec(self) -> float:
        return self.frames_analyzed / max(self.fps, 1e-6)


def _estimate_sky_backgrounds(frames: np.ndarray, border: int = 12) -> np.ndarray:
    """Vectorized per-frame sky background estimate robust to tight planetary ROIs.

    Uses the 10th percentile of the outer border (so dark sky corners are selected even when
    a large planet fills 80-90% of the ROI) and clamps to 0 when the entire frame is bright.
    """
    b = min(border, frames.shape[1] // 6, frames.shape[2] // 6)
    b = max(b, 2)
    n = frames.shape[0]
    top = frames[:, :b, :].reshape(n, -1)
    bottom = frames[:, -b:, :].reshape(n, -1)
    left = frames[:, b:-b, :b].reshape(n, -1)
    right = frames[:, b:-b, -b:].reshape(n, -1)
    ring = np.concatenate([top, bottom, left, right], axis=1)
    sky = np.percentile(ring, 10, axis=1).astype(np.float32)
    # If the frame has no dark sky at all (e.g. tight lunar/surface mosaic), avoid subtracting surface
    frame_hi = np.percentile(frames.reshape(n, -1), 99.0, axis=1).astype(np.float32)
    sky = np.where(sky > 0.25 * frame_hi, np.min(ring, axis=1).astype(np.float32), sky)
    return sky


def filter_bad_frames(
    frames: np.ndarray,
    *,
    min_flux_fraction: float = 0.45,
    min_sharpness_fraction: float = 0.45,
) -> np.ndarray:
    """Return boolean mask of valid frames, rejecting clouds, blank frames, and seeing blowouts."""
    n = len(frames)
    if n < 10:
        return np.ones(n, dtype=bool)

    bgs = _estimate_sky_backgrounds(frames)
    sub = np.clip(frames - bgs[:, None, None], 0.0, None)

    # 1. Total excess planetary flux (catches clouds and dropped/blank frames)
    flux = np.sum(sub, axis=(1, 2), dtype=np.float64)
    med_flux = float(np.median(flux))
    if med_flux <= 1.0:
        return np.ones(n, dtype=bool)
    flux_ok = flux >= (min_flux_fraction * med_flux)

    # 2. Flux-normalized Tenengrad (squared gradient) sharpness on 2x2 binned frames.
    # 2x2 binning cancels single-pixel shot/read noise so seeing blowouts stand out sharply.
    h2 = (sub.shape[1] // 2) * 2
    w2 = (sub.shape[2] // 2) * 2
    b2 = 0.25 * (
        sub[:, 0:h2:2, 0:w2:2]
        + sub[:, 0:h2:2, 1:w2:2]
        + sub[:, 1:h2:2, 0:w2:2]
        + sub[:, 1:h2:2, 1:w2:2]
    )
    gy = b2[:, 2:, 1:-1] - b2[:, :-2, 1:-1]
    gx = b2[:, 1:-1, 2:] - b2[:, 1:-1, :-2]
    grad_energy = np.sum(gy * gy + gx * gx, axis=(1, 2), dtype=np.float64)
    # Normalize by mean squared disk brightness (flux^2) -> pure spatial sharpness metric
    sharp_raw = grad_energy / np.maximum(flux * flux, 1.0)

    good_flux_sharp = sharp_raw[flux_ok]
    if len(good_flux_sharp) < 5:
        return flux_ok

    med_sharp = float(np.median(good_flux_sharp))
    sharp_ok = sharp_raw >= (min_sharpness_fraction * med_sharp)

    valid = flux_ok & sharp_ok
    # Safety valve: never drop more than 80% of frames if a video is uniformly soft
    if int(np.sum(valid)) < max(10, int(0.2 * n)):
        return flux_ok if int(np.sum(flux_ok)) >= 10 else np.ones(n, dtype=bool)
    return valid


def _compute_sensor_defect_snr_map(sample_frames: np.ndarray) -> np.ndarray:
    """Identify persistent camera hot pixels in raw unaligned sensor coordinates."""
    raw_median = np.median(sample_frames, axis=0)
    raw_local_bg = median_filter(raw_median, size=3)
    diff = raw_median - raw_local_bg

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
    """Register Jupiter to frame center with vectorized centroid + sub-pixel FFT refinement."""
    n_frames, h, w = frames.shape
    target_cy = (h - 1) / 2.0
    target_cx = (w - 1) / 2.0

    bgs = _estimate_sky_backgrounds(frames)
    sub_frames = frames - bgs[:, None, None]
    centroids_yx = vectorized_planet_centroids(sub_frames, backend=backend)
    coarse_shifts_dy_dx = np.empty((n_frames, 2), dtype=np.float64)
    coarse_shifts_dy_dx[:, 0] = target_cy - centroids_yx[:, 0]
    coarse_shifts_dy_dx[:, 1] = target_cx - centroids_yx[:, 1]

    coarse = shift_frames_batch(sub_frames, coarse_shifts_dy_dx, order=1, backend=backend)

    ref_template = (
        reference_template.astype(np.float32)
        if reference_template is not None
        else median_axis0(coarse, backend=backend)
    )

    fine_delta_dy_dx = fft_subpixel_shifts_batch(ref_template, coarse, backend=backend)
    total_dy_dx = coarse_shifts_dy_dx + fine_delta_dy_dx
    aligned = shift_frames_batch(sub_frames, total_dy_dx, order=3, backend=backend)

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
    """Subtract static or rolling temporal background to produce residual cube (N, H, W)."""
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
        lo = max(0, min(a - half_w, n_frames - window_frames))
        hi = min(n_frames, lo + window_frames)
        anchor_bgs[k] = median_axis0(aligned[lo:hi], backend=backend)
        anchor_times[k] = 0.5 * (lo + hi - 1)

    chunk_median = np.median(anchor_bgs, axis=0).astype(np.float32)

    uniq_idx = [0]
    for k in range(1, len(anchors)):
        if anchor_times[k] > anchor_times[uniq_idx[-1]] + 1e-3:
            uniq_idx.append(k)
    anchor_bgs = anchor_bgs[uniq_idx]
    anchor_times = anchor_times[uniq_idx]

    if len(anchor_times) == 1:
        return (aligned - anchor_bgs[0][None, :, :]).astype(np.float32), chunk_median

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


def _measure_duration(snr_curve: np.ndarray, peak_idx: int, thresh: float = 2.0) -> tuple[int, int]:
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


def _measure_centroid_drift(
    mf_snr_cube: np.ndarray,
    py: int,
    px: int,
    peak_t: int,
    start_t: int,
    end_t: int,
    *,
    search_radius: int = 8,
    max_step_px: float = 2.5,
) -> float:
    """Measure spatial drift (px) by tracking the source continuously outward from peak_t.

    Stationary atmospheric bolide flashes stay anchored near (px, py) with drift < 1.5 px,
    whereas satellites, aircraft, or fast moving transits sweep linearly across pixels.
    Continuous frame-to-frame step gating prevents jumping to distant noise peaks.
    """
    n, h, w = mf_snr_cube.shape
    y0, y1 = max(0, py - search_radius), min(h, py + search_radius + 1)
    x0, x1 = max(0, px - search_radius), min(w, px + search_radius + 1)

    peak_val = float(mf_snr_cube[peak_t, py, px])
    snr_floor = max(4.8, 0.55 * peak_val)

    def _local_peak(t: int, ref_y: float, ref_x: float) -> Optional[tuple[float, float]]:
        box = mf_snr_cube[t, y0:y1, x0:x1]
        # Only search within max_step_px of the previous tracked position
        yy_b, xx_b = np.mgrid[0 : box.shape[0], 0 : box.shape[1]]
        near = ((yy_b - ref_y) ** 2 + (xx_b - ref_x) ** 2) <= max_step_px**2
        masked = np.where(near, box, -np.inf)
        mval = float(np.max(masked))
        if mval < snr_floor:
            return None
        ly, lx = np.unravel_index(int(np.argmax(masked)), box.shape)
        sy0, sy1 = max(0, ly - 1), min(box.shape[0], ly + 2)
        sx0, sx1 = max(0, lx - 1), min(box.shape[1], lx + 2)
        sub = np.clip(box[sy0:sy1, sx0:sx1], 0.0, None)
        s_sum = float(np.sum(sub))
        if s_sum <= 0:
            return float(ly), float(lx)
        yy_s, xx_s = np.mgrid[sy0:sy1, sx0:sx1]
        return float(np.sum(sub * yy_s) / s_sum), float(np.sum(sub * xx_s) / s_sum)

    win_lo = max(0, min(start_t, peak_t - 5))
    win_hi = min(n - 1, max(end_t, peak_t + 5))

    center_y = float(py - y0)
    center_x = float(px - x0)
    p0 = _local_peak(peak_t, center_y, center_x)
    if p0 is None:
        return 0.0

    # Track backward from peak_t
    back: list[tuple[int, float, float]] = []
    cur_y, cur_x = p0
    for t in range(peak_t - 1, win_lo - 1, -1):
        nxt = _local_peak(t, cur_y, cur_x)
        if nxt is None:
            break
        cur_y, cur_x = nxt
        back.append((t, cur_y, cur_x))
    back.reverse()

    # Track forward from peak_t
    fwd: list[tuple[int, float, float]] = []
    cur_y, cur_x = p0
    for t in range(peak_t + 1, win_hi + 1):
        nxt = _local_peak(t, cur_y, cur_x)
        if nxt is None:
            break
        cur_y, cur_x = nxt
        fwd.append((t, cur_y, cur_x))

    positions = back + [(peak_t, p0[0], p0[1])] + fwd
    if len(positions) < 3:
        return 0.0

    k = max(1, len(positions) // 3)
    early_y = float(np.median([p[1] for p in positions[:k]]))
    early_x = float(np.median([p[2] for p in positions[:k]]))
    late_y = float(np.median([p[1] for p in positions[-k:]]))
    late_x = float(np.median([p[2] for p in positions[-k:]]))
    return float(np.hypot(late_x - early_x, late_y - early_y))


def _extract_padded_cutout(
    cube: np.ndarray, t0: int, t1: int, py: int, px: int, radius: int = 14
) -> np.ndarray:
    """Extract a guaranteed (T, 2*r+1, 2*r+1) cutout centered on (py, px) with zero padding."""
    _, h, w = cube.shape
    size = 2 * radius + 1
    out = np.zeros((t1 - t0, size, size), dtype=np.float32)

    src_y0 = max(0, py - radius)
    src_y1 = min(h, py + radius + 1)
    src_x0 = max(0, px - radius)
    src_x1 = min(w, px + radius + 1)

    dst_y0 = src_y0 - (py - radius)
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x0 = src_x0 - (px - radius)
    dst_x1 = dst_x0 + (src_x1 - src_x0)

    out[:, dst_y0:dst_y1, dst_x0:dst_x1] = cube[t0:t1, src_y0:src_y1, src_x0:src_x1]
    return out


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
    rgb_stream: Optional[VideoStream] = None,
    compute_sensitivity: bool = False,
) -> tuple[
    list[FlashCandidate],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[float, float],
    int,
    int,
    Optional[CaptureSensitivity],
    float,
]:
    """Run quality gate, alignment, optional de-warp, rolling background, 3D filter, and classification."""
    raw_n, h, w = frames.shape
    orig_indices = np.arange(frame_offset, frame_offset + raw_n, dtype=int)

    if cfg.enable_quality_gate:
        valid_mask = filter_bad_frames(
            frames,
            min_flux_fraction=cfg.min_flux_fraction,
            min_sharpness_fraction=cfg.min_sharpness_fraction,
        )
        dropped_count = int(raw_n - np.sum(valid_mask))
        frames = frames[valid_mask]
        timestamps_sec = timestamps_sec[valid_mask]
        orig_indices = orig_indices[valid_mask]
    else:
        dropped_count = 0

    n_frames = len(frames)
    if n_frames < 5:
        empty = np.zeros((h, w), dtype=np.float32)
        return (
            [],
            empty,
            empty,
            empty,
            np.zeros((h, w), dtype=bool),
            (w / 2.0, h / 2.0),
            n_frames,
            dropped_count,
            None,
            0.0,
        )

    aligned, shifts_xy, ref_template = align_planet_frames(
        frames, reference_template=reference_template, backend=active_backend
    )

    mean_dewarp_px = 0.0
    if cfg.enable_dewarp:
        pre_med = median_axis0(aligned, backend=active_backend)
        pre_mask = binary_fill_holes(pre_med > (0.08 * float(np.percentile(pre_med, 99.5))))
        aligned, mean_dewarp_px = dewarp_frames_to_reference(
            aligned,
            pre_med,
            disk_mask=pre_mask,
            max_warp_px=cfg.dewarp_max_px,
            flow_smooth_sigma_px=cfg.dewarp_smooth_sigma_px,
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

    # Mask out outer frame edges that experienced zero-padding during registration shifts
    max_pos_dy = int(np.ceil(max(0.0, float(np.max(-shifts_xy[:, 1])))))
    max_neg_dy = int(np.ceil(max(0.0, float(np.max(shifts_xy[:, 1])))))
    max_pos_dx = int(np.ceil(max(0.0, float(np.max(-shifts_xy[:, 0])))))
    max_neg_dx = int(np.ceil(max(0.0, float(np.max(shifts_xy[:, 0])))))
    valid_overlap = np.zeros((h, w), dtype=bool)
    vy0 = min(h - 1, max_pos_dy + 2)
    vy1 = max(vy0 + 1, h - max_neg_dy - 2)
    vx0 = min(w - 1, max_pos_dx + 2)
    vx1 = max(vx0 + 1, w - max_neg_dx - 2)
    valid_overlap[vy0:vy1, vx0:vx1] = True
    disk_mask = disk_mask & valid_overlap

    limb_dist_map = distance_transform_edt(disk_mask)
    jupiter_total_flux_adu = float(np.sum(np.clip(chunk_median[disk_mask], 0.0, None)))
    p_cy, p_cx = center_of_mass(np.where(disk_mask, np.clip(chunk_median, 0.0, None), 0.0))
    r_eq_px, r_pol_px = estimate_jupiter_limb_radii(disk_mask, (float(p_cx), float(p_cy)))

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

        # PSF shape + monopole/dipole check on peak frame
        patch_r = 5
        y0, y1 = max(0, py - patch_r), min(h, py + patch_r + 1)
        x0, x1 = max(0, px - patch_r), min(w, px + patch_r + 1)
        peak_small = residual_cube[peak_t, y0:y1, x0:x1]
        psf_sigma, center_frac = _measure_patch_psf(peak_small)

        # Seeing-warp dipole check: shifted surface features create equal +/- lobes; real bolides are monopoles
        mf_small = mf_snr_cube[peak_t, y0:y1, x0:x1]
        pos_max_mf = max(float(np.max(mf_small)), 1e-6)
        neg_min_mf = float(np.min(mf_small))
        neg_trough_snr = max(0.0, -neg_min_mf)
        dipole_ratio = neg_trough_snr / pos_max_mf

        # Motion drift check (catches streaking satellites / moving transits)
        centroid_drift = _measure_centroid_drift(
            mf_snr_cube, int(py), int(px), peak_t, start_local, end_local
        )

        # Compact blink cutouts (+/- 12 frames around event, capped at 48 frames)
        blink_lo = max(0, min(start_local - 10, peak_t - 15))
        blink_hi = min(n_frames, max(end_local + 11, peak_t + 16))
        if blink_hi - blink_lo > 48:
            blink_lo = max(0, peak_t - 20)
            blink_hi = min(n_frames, blink_lo + 48)
        blink_aligned = _extract_padded_cutout(aligned, blink_lo, blink_hi, int(py), int(px), radius=14)
        blink_residual = _extract_padded_cutout(
            residual_cube, blink_lo, blink_hi, int(py), int(px), radius=14
        )
        peak_patch = blink_residual[peak_t - blink_lo].copy()
        blink_frames = [int(orig_indices[k]) for k in range(blink_lo, blink_hi)]
        blink_times = [float(timestamps_sec[k]) for k in range(blink_lo, blink_hi)]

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

        peak_ap_snr = float(np.max(lc_snr[start_local : end_local + 1])) if end_local >= start_local else float(lc_snr[peak_t])
        max_allowed_frames = max(
            int(cfg.max_duration_fraction * n_frames),
            int(round(cfg.max_duration_sec * fps)),
        )

        reasons: list[str] = []
        if peak_mf_snr < cfg.min_confirmed_snr:
            reasons.append(f"low_matched_filter_snr ({peak_mf_snr:.1f} < {cfg.min_confirmed_snr:.1f})")
        if peak_ap_snr < cfg.min_aperture_snr:
            reasons.append(f"low_aperture_snr ({peak_ap_snr:.1f} < {cfg.min_aperture_snr:.1f})")
        if duration_frames < min_frames:
            reasons.append(
                f"too_brief ({duration_frames} frames / {duration_sec:.2f}s < {min_frames} frames)"
            )
        if duration_frames > max_allowed_frames:
            reasons.append(f"too_persistent ({duration_frames} frames / {duration_sec:.2f}s)")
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
        if centroid_drift > cfg.max_centroid_drift_px:
            reasons.append(
                f"moving_object (drift={centroid_drift:.1f}px > {cfg.max_centroid_drift_px:.1f}px)"
            )
        if dipole_ratio >= cfg.max_dipole_ratio and neg_trough_snr >= cfg.min_dipole_neg_snr:
            reasons.append(
                f"seeing_dipole (neg/pos={dipole_ratio:.2f}, trough=-{neg_trough_snr:.1f}σ)"
            )

        active_total = int(np.sum(lc_snr >= 3.0))
        if active_total > max_allowed_frames:
            reasons.append(f"recurring_defect ({active_total}/{n_frames} frames active)")

        physics = estimate_bolide_physics(
            lightcurve_adu=lc_adu,
            start_idx=start_local,
            end_idx=end_local,
            fps=fps,
            jupiter_total_flux_adu=jupiter_total_flux_adu,
            planet_dx=float(px - p_cx),
            planet_dy=float(py - p_cy),
            r_eq=r_eq_px,
            r_pol=r_pol_px,
        )

        # Feature 1: Chromatic RGB verification & blackbody temperature (for color streams)
        chromatic: Optional[ChromaticAnalysis] = None
        if (
            cfg.enable_chromatic
            and rgb_stream is not None
            and rgb_stream.metadata.is_color
            and (len(reasons) == 0 or idx <= 12)
        ):
            orig_lo = int(orig_indices[blink_lo])
            orig_hi = int(orig_indices[blink_hi - 1]) + 1
            raw_rgb_span = rgb_stream.read_chunk_rgb(orig_lo, orig_hi)
            if raw_rgb_span is not None and len(raw_rgb_span) > 0:
                # Map valid blink frames back into the contiguous raw_rgb_span
                rel_pick = [int(orig_indices[k]) - orig_lo for k in range(blink_lo, blink_hi)]
                if all(0 <= r_i < len(raw_rgb_span) for r_i in rel_pick):
                    rgb_win = raw_rgb_span[rel_pick]
                    chromatic = analyze_candidate_chromaticity(
                        rgb_win,
                        shifts_xy[blink_lo:blink_hi],
                        peak_local_idx=peak_t - blink_lo,
                        px=int(px),
                        py=int(py),
                        disk_mask=disk_mask,
                        aperture_radius_px=cfg.aperture_radius_px,
                    )
                    if chromatic is not None and not chromatic.is_achromatic_broadband:
                        reasons.append(
                            f"single_channel_color_artifact (ch={chromatic.channels_active}/3, max_frac={chromatic.max_channel_fraction:.2f})"
                        )

        candidates.append(
            FlashCandidate(
                candidate_id=idx,
                x=float(px),
                y=float(py),
                planet_dx=float(px - p_cx),
                planet_dy=float(py - p_cy),
                peak_frame=int(orig_indices[peak_t]),
                peak_time_sec=float(timestamps_sec[peak_t]),
                start_frame=int(orig_indices[start_local]),
                end_frame=int(orig_indices[end_local]),
                duration_frames=duration_frames,
                duration_sec=duration_sec,
                peak_mf_snr=peak_mf_snr,
                peak_raw_snr=peak_raw_snr,
                peak_residual_adu=peak_res_adu,
                psf_sigma_px=psf_sigma,
                center_flux_fraction=center_frac,
                limb_distance_px=limb_dist,
                centroid_drift_px=centroid_drift,
                dipole_ratio=dipole_ratio,
                is_bolide=(len(reasons) == 0),
                rejection_reasons=reasons,
                physics=physics,
                chromatic=chromatic,
                lightcurve_time_sec=[float(t) for t in timestamps_sec],
                lightcurve_adu=[float(v) for v in lc_adu],
                lightcurve_snr=[float(v) for v in lc_snr],
                peak_patch=peak_patch,
                blink_aligned=blink_aligned,
                blink_residual=blink_residual,
                blink_frames=blink_frames,
                blink_times_sec=blink_times,
            )
        )

    # Feature 2: Fast empirical per-capture sensitivity limit directly on this chunk's real noise
    sensitivity: Optional[CaptureSensitivity] = None
    if compute_sensitivity and cfg.enable_sensitivity:
        sensitivity = estimate_capture_sensitivity(
            residual_cube,
            sigma_mf,
            chunk_median,
            limb_dist_map,
            fps=fps,
            jupiter_total_flux_adu=jupiter_total_flux_adu,
            min_confirmed_snr=cfg.min_confirmed_snr,
            min_aperture_snr=cfg.min_aperture_snr,
            psf_match_sigma_px=cfg.psf_match_sigma_px,
            temporal_match_sigma_frames=cfg.temporal_match_sigma_frames,
            aperture_radius_px=cfg.aperture_radius_px,
            min_limb_distance_px=max(cfg.min_limb_distance_px + 1.0, 6.0),
        )

    return (
        candidates,
        chunk_median,
        max_minus_median,
        max_mf_snr_map,
        disk_mask,
        (float(p_cx), float(p_cy)),
        n_frames,
        dropped_count,
        sensitivity,
        mean_dewarp_px,
    )


def _deduplicate_candidates(candidates: list[FlashCandidate]) -> list[FlashCandidate]:
    """Merge duplicate detections of the same event from overlapping chunk borders."""
    if not candidates:
        return []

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
    total_dropped = 0
    capture_sensitivity: Optional[CaptureSensitivity] = None
    dewarp_vals: list[float] = []

    start = 0
    while start < total:
        end = min(total, start + cfg.chunk_frames)
        cands, c_med, c_diff, c_snr, c_mask, p_center, _, dropped, c_sens, c_warp = _analyze_chunk(
            frames[start:end],
            ts[start:end],
            frame_offset=start,
            fps=video.fps,
            cfg=cfg,
            active_backend=active_backend,
            sensor_defect_snr_map=sensor_defect_snr_map,
            reference_template=global_median,
            compute_sensitivity=(num_chunks == 0),
        )
        all_candidates.extend(cands)
        if c_sens is not None:
            capture_sensitivity = c_sens
        if c_warp > 0.0:
            dewarp_vals.append(c_warp)
        # Avoid double-counting dropped frames in overlap region
        if num_chunks == 0:
            total_dropped += dropped
        else:
            total_dropped += int(round(dropped * (end - start - cfg.overlap_frames) / max(end - start, 1)))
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
    total_dropped = min(total_dropped, total)
    end_utc = None
    if video.start_time_utc is not None and len(ts) > 0:
        from datetime import timedelta

        end_utc = video.start_time_utc + timedelta(seconds=float(ts[-1]))

    return ScanResult(
        fps=video.fps,
        num_frames=total,
        frames_analyzed=total - total_dropped,
        frames_dropped_quality=total_dropped,
        backend_used=active_backend,
        background_mode=cfg.background_mode,
        num_chunks=num_chunks,
        planet_center=planet_center,
        median_image=global_median,
        max_minus_median=global_max_diff,
        max_mf_snr_map=global_max_snr,
        disk_mask=global_disk_mask,
        candidates=deduped,
        sensitivity=capture_sensitivity,
        mean_dewarp_px=round(float(np.mean(dewarp_vals)), 3) if dewarp_vals else 0.0,
        start_time_utc=video.start_time_utc,
        end_time_utc=end_utc,
        observer=video.header.observer,
        instrument=video.header.instrument,
        telescope=video.header.telescope,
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
    total_dropped = 0
    capture_sensitivity: Optional[CaptureSensitivity] = None
    dewarp_vals: list[float] = []

    for start, end, chunk_frames, chunk_ts in stream.iter_chunks(
        chunk_frames=cfg.chunk_frames,
        overlap_frames=cfg.overlap_frames,
        max_frames=max_frames,
    ):
        if len(chunk_frames) == 0:
            break
        frames_seen = max(frames_seen, end)
        cands, c_med, c_diff, c_snr, c_mask, p_center, _, dropped, c_sens, c_warp = _analyze_chunk(
            chunk_frames,
            chunk_ts,
            frame_offset=start,
            fps=fps,
            cfg=cfg,
            active_backend=active_backend,
            sensor_defect_snr_map=sensor_defect_snr_map,
            reference_template=global_median,
            rgb_stream=stream,
            compute_sensitivity=(num_chunks == 0),
        )
        all_candidates.extend(cands)
        if c_sens is not None:
            capture_sensitivity = c_sens
        if c_warp > 0.0:
            dewarp_vals.append(c_warp)
        if num_chunks == 0:
            total_dropped += dropped
        else:
            unique_span = max(1, (end - start) - cfg.overlap_frames)
            total_dropped += int(round(dropped * unique_span / max(end - start, 1)))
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
    n_tot = frames_seen or total
    total_dropped = min(total_dropped, n_tot)
    return ScanResult(
        fps=fps,
        num_frames=n_tot,
        frames_analyzed=n_tot - total_dropped,
        frames_dropped_quality=total_dropped,
        backend_used=active_backend,
        background_mode=cfg.background_mode,
        num_chunks=num_chunks,
        planet_center=planet_center,
        median_image=global_median,
        max_minus_median=global_max_diff,
        max_mf_snr_map=global_max_snr,
        disk_mask=global_disk_mask,
        candidates=deduped,
        sensitivity=capture_sensitivity,
        mean_dewarp_px=round(float(np.mean(dewarp_vals)), 3) if dewarp_vals else 0.0,
        start_time_utc=stream.metadata.start_time_utc,
        end_time_utc=stream.metadata.end_time_utc,
        observer=stream.metadata.observer,
        instrument=stream.metadata.instrument,
        telescope=stream.metadata.telescope,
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
