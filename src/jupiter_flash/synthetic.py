"""Realistic synthetic Jupiter .ser / .avi video generator for testing flash detectors.

Simulates:
- Oblate banded Jupiter disk (flattening = 0.06487) with Minnaert limb darkening & GRS
- Realistic axial planetary rotation (System III longitude drift across frames)
- Optional alt-az mount field rotation, passing cloud blackouts, severe seeing blowouts,
  fast-moving satellite transits, and raw Bayer RGGB color camera patterns
- Mount tracking drift + atmospheric tip/tilt seeing jitter + variable seeing PSF
- Photon shot noise + camera read noise
- Ground-truth bolide impact flashes (PSF-shaped, fast-rise / exponential-decay light curve)
- Adversarial false positives: single-frame cosmic ray, persistent sensor hot pixel,
  brief limb seeing scintillation, and optional streaking satellite transit
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, shift

from jupiter_flash.chromatic import JUPITER_REF_TEMP_K, _planck_rgb_ratios
from jupiter_flash.io import write_avi
from jupiter_flash.ser import COLOR_BAYER_RGGB, COLOR_MONO, write_ser


@dataclass(frozen=True)
class InjectedEvent:
    name: str
    kind: str  # "bolide" | "cosmic_ray" | "hot_pixel" | "limb_scintillation" | "satellite_transit"
    expected_detected: bool
    planet_dx: float  # x offset from planet center (pixels)
    planet_dy: float  # y offset from planet center (pixels)
    start_frame: int
    peak_frame: int
    duration_frames: int
    peak_adu: float
    psf_sigma: float


def _make_jupiter_disk(
    size: int = 256,
    radius_eq: float = 72.0,
    tilt_deg: float = 12.0,
    central_meridian_deg: float = 0.0,
) -> np.ndarray:
    """Create a noiseless 2D Jupiter disk template at a given central meridian & roll angle."""
    cy = size / 2.0
    cx = size / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    dx = xx - cx
    dy = yy - cy

    theta = np.deg2rad(tilt_deg)
    rx = dx * np.cos(theta) + dy * np.sin(theta)
    ry = -dx * np.sin(theta) + dy * np.cos(theta)

    r_pol = radius_eq * (1.0 - 0.06487)
    r_norm_sq = (rx / radius_eq) ** 2 + (ry / r_pol) ** 2
    inside = r_norm_sq < 1.0

    img = np.zeros((size, size), dtype=np.float64)
    mu = np.zeros((size, size), dtype=np.float64)
    mu[inside] = np.sqrt(1.0 - r_norm_sq[inside])

    y_lat = ry / r_pol
    cos_lat = np.sqrt(np.clip(1.0 - y_lat**2, 1e-6, 1.0))
    sin_lon = np.clip((rx / radius_eq) / cos_lat, -1.0, 1.0)
    lon_rad = np.arcsin(sin_lon) + np.deg2rad(central_meridian_deg)

    albedo = np.full((size, size), 0.78, dtype=np.float64)
    albedo += 0.14 * np.exp(-((y_lat - 0.00) / 0.12) ** 2)
    albedo -= 0.24 * np.exp(-((y_lat - 0.20) / 0.09) ** 2)
    albedo -= 0.22 * np.exp(-((y_lat + 0.22) / 0.10) ** 2)
    albedo -= 0.12 * np.exp(-((y_lat - 0.45) / 0.07) ** 2)
    albedo -= 0.11 * np.exp(-((y_lat + 0.48) / 0.08) ** 2)
    albedo -= 0.18 * (np.abs(y_lat) ** 3)

    albedo += 0.045 * np.sin(8.0 * lon_rad + 5.0 * y_lat) * np.exp(-((y_lat - 0.14) / 0.11) ** 2)
    albedo += 0.035 * np.cos(6.0 * lon_rad - 4.0 * y_lat) * np.exp(-((y_lat + 0.16) / 0.11) ** 2)

    grs_lon = np.arctan2(np.sin(lon_rad + 0.25), np.cos(lon_rad + 0.25))
    grs = np.exp(-((grs_lon / 0.19) ** 2 + ((y_lat + 0.26) / 0.095) ** 2))
    albedo -= 0.20 * grs

    oval_lon = np.arctan2(np.sin(lon_rad - 0.35), np.cos(lon_rad - 0.35))
    oval_ba = np.exp(-((oval_lon / 0.10) ** 2 + ((y_lat + 0.42) / 0.06) ** 2))
    albedo += 0.14 * oval_ba

    limb = np.power(np.clip(mu, 0.0, 1.0), 0.85)
    disk_signal = 36000.0 * albedo * limb
    img[inside] = disk_signal[inside]

    img = gaussian_filter(img, sigma=0.7)
    return img


def _bolide_lightcurve(
    frame_idx: int, start_frame: int, rise_frames: float, decay_frames: float
) -> float:
    """Fast-rise, exponential-decay bolide light curve normalized to peak = 1.0."""
    dt = frame_idx - start_frame
    if dt < 0:
        return 0.0
    val = (1.0 - np.exp(-dt / rise_frames)) * np.exp(-dt / decay_frames)
    t_peak = rise_frames * np.log(1.0 + decay_frames / rise_frames)
    peak = (1.0 - np.exp(-t_peak / rise_frames)) * np.exp(-t_peak / decay_frames)
    return float(val / peak) if peak > 0 else 0.0


def _apply_bayer_rggb_mosaic(
    frames_r: np.ndarray, frames_g: np.ndarray, frames_b: np.ndarray
) -> np.ndarray:
    """Interleave R, G, B channels into a raw Bayer RGGB CFA mosaic."""
    n, h, w = frames_g.shape
    out = np.empty((n, h, w), dtype=np.float32)
    out[:, 0::2, 0::2] = frames_r[:, 0::2, 0::2]  # R
    out[:, 0::2, 1::2] = frames_g[:, 0::2, 1::2]  # G1
    out[:, 1::2, 0::2] = frames_g[:, 1::2, 0::2]  # G2
    out[:, 1::2, 1::2] = frames_b[:, 1::2, 1::2]  # B
    return np.clip(out, 0.0, 65535.0)


def generate_synthetic_jupiter(
    output_path: str | Path,
    *,
    num_frames: int = 450,
    fps: float = 30.0,
    size: int = 256,
    seed: int = 42,
    rotation_deg_per_min: float = 0.605,
    field_rotation_deg: float = 0.0,
    inject_bolides: bool = True,
    inject_cloud_dropout: bool = False,
    inject_satellite_transit: bool = False,
    inject_seeing_warp: bool = False,
    bayer_rggb: bool = False,
    bolide_temp_k: float = 6800.0,
    start_time_utc: Optional[datetime] = None,
    save_manifest: bool = True,
) -> tuple[Path, list[InjectedEvent]]:
    """Generate a synthetic Jupiter .ser or .avi video with known bolides and false positives."""
    rng = np.random.default_rng(seed)
    cx = size / 2.0
    cy = size / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)

    f1 = min(130, max(20, int(num_frames * 0.28)))
    f2 = min(max(f1 + 90, int(num_frames * 0.68)), num_frames - 40)
    f_cr = min(max(f1 + 45, int(num_frames * 0.45)), num_frames - 20)
    f_limb = min(max(f_cr + 30, int(num_frames * 0.56)), num_frames - 20)
    f_sat = min(max(40, int(num_frames * 0.14)), max(41, f1 - 25))

    events: list[InjectedEvent] = []
    if inject_bolides:
        events.extend(
            [
                InjectedEvent(
                    name="bolide_bright",
                    kind="bolide",
                    expected_detected=True,
                    planet_dx=26.0,
                    planet_dy=-14.0,
                    start_frame=f1,
                    peak_frame=f1 + 5,
                    duration_frames=28,
                    peak_adu=5200.0,
                    psf_sigma=1.9,
                ),
                InjectedEvent(
                    name="bolide_faint",
                    kind="bolide",
                    expected_detected=True,
                    planet_dx=-22.0,
                    planet_dy=26.0,
                    start_frame=f2,
                    peak_frame=f2 + 4,
                    duration_frames=16,
                    peak_adu=3800.0,
                    psf_sigma=1.8,
                ),
            ]
        )

    cr_event = InjectedEvent(
        name="cosmic_ray_single_frame",
        kind="cosmic_ray",
        expected_detected=False,
        planet_dx=-10.0,
        planet_dy=-25.0,
        start_frame=f_cr,
        peak_frame=f_cr,
        duration_frames=1,
        peak_adu=14000.0,
        psf_sigma=0.35,
    )
    hp_event = InjectedEvent(
        name="sensor_hot_pixel",
        kind="hot_pixel",
        expected_detected=False,
        planet_dx=15.0,
        planet_dy=10.0,
        start_frame=0,
        peak_frame=0,
        duration_frames=num_frames,
        peak_adu=9500.0,
        psf_sigma=0.1,
    )
    ls_event = InjectedEvent(
        name="limb_scintillation",
        kind="limb_scintillation",
        expected_detected=False,
        planet_dx=70.0,
        planet_dy=10.0,
        start_frame=f_limb,
        peak_frame=f_limb + 1,
        duration_frames=2,
        peak_adu=4800.0,
        psf_sigma=1.6,
    )
    events.extend([cr_event, hp_event, ls_event])

    sat_event: Optional[InjectedEvent] = None
    if inject_satellite_transit:
        sat_event = InjectedEvent(
            name="satellite_streak",
            kind="satellite_transit",
            expected_detected=False,
            planet_dx=-18.0,
            planet_dy=-4.0,
            start_frame=f_sat,
            peak_frame=f_sat + 6,
            duration_frames=12,
            peak_adu=6200.0,
            psf_sigma=1.7,
        )
        events.append(sat_event)

    t = np.arange(num_frames, dtype=np.float64)
    drift_x = np.clip(
        0.015 * (t - num_frames / 2.0) + 1.5 * np.sin(2 * np.pi * t / 220.0), -18.0, 18.0
    )
    drift_y = np.clip(
        -0.012 * (t - num_frames / 2.0) + 1.2 * np.cos(2 * np.pi * t / 180.0), -18.0, 18.0
    )
    shift_x = drift_x + rng.normal(0.0, 1.15, size=num_frames)
    shift_y = drift_y + rng.normal(0.0, 1.15, size=num_frames)

    seeing_sigma = 1.65 + 0.25 * np.sin(2 * np.pi * t / 90.0) + rng.normal(0.0, 0.06, size=num_frames)
    seeing_sigma = np.clip(seeing_sigma, 1.3, 2.3)

    # Optional passing clouds & severe seeing blowout bursts (away from bolide windows)
    cloud_trans = np.ones(num_frames, dtype=np.float64)
    if inject_cloud_dropout and num_frames >= 300:
        cloud_trans[30:45] = 0.08  # 15 frames of thick cloud blackout
        seeing_sigma[220:230] = 6.5  # 10 frames of severe seeing blowout

    total_rot_deg = rotation_deg_per_min * (num_frames / fps / 60.0)
    if abs(total_rot_deg) < 0.05 and abs(field_rotation_deg) < 0.05:
        key_frames = np.array([0.0])
        key_disks = [_make_jupiter_disk(size=size, radius_eq=72.0, tilt_deg=12.0, central_meridian_deg=0.0)]
    else:
        max_angle = max(abs(total_rot_deg), abs(field_rotation_deg))
        n_keys = max(3, int(np.ceil(max_angle / 0.25)) + 1)
        key_frames = np.linspace(0, num_frames - 1, n_keys)
        key_disks = [
            _make_jupiter_disk(
                size=size,
                radius_eq=72.0,
                tilt_deg=12.0 + field_rotation_deg * (kf / max(num_frames - 1, 1)),
                central_meridian_deg=total_rot_deg * (kf / max(num_frames - 1, 1)),
            )
            for kf in key_frames
        ]

    frames = np.empty((num_frames, size, size), dtype=np.float32)
    sky_bg = 650.0
    hot_x = int(round(cx + 15))
    hot_y = int(round(cy + 10))

    # For physically realistic Bayer RGGB simulations, compute Planck R/G and B/G scales
    # relative to Jupiter's 4650 K solar-reflected continuum so chromatic T_eff recovery is exact.
    j_rg, j_bg = _planck_rgb_ratios(JUPITER_REF_TEMP_K)
    b_rg, b_bg = _planck_rgb_ratios(bolide_temp_k)
    bolide_rel_r = b_rg / j_rg
    bolide_rel_b = b_bg / j_bg
    grid_x_f32, grid_y_f32 = np.meshgrid(
        np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32)
    )

    bolide_events = [e for e in events if e.kind == "bolide"]

    for i in range(num_frames):
        if len(key_disks) == 1:
            planet_base = key_disks[0].copy()
        else:
            idx_hi = int(np.searchsorted(key_frames, i, side="right"))
            idx_hi = min(max(idx_hi, 1), len(key_frames) - 1)
            idx_lo = idx_hi - 1
            alpha = (i - key_frames[idx_lo]) / max(key_frames[idx_hi] - key_frames[idx_lo], 1e-6)
            planet_base = (1.0 - alpha) * key_disks[idx_lo] + alpha * key_disks[idx_hi]

        bolide_layer = np.zeros_like(planet_base)
        if len(bolide_events) >= 1:
            b1 = bolide_events[0]
            if b1.start_frame <= i < b1.start_frame + b1.duration_frames + 10:
                amp = b1.peak_adu * _bolide_lightcurve(i, b1.start_frame, rise_frames=2.5, decay_frames=8.5)
                if amp > 5.0:
                    fx, fy = cx + b1.planet_dx, cy + b1.planet_dy
                    bolide_layer += amp * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2.0 * 0.9**2))

        if len(bolide_events) >= 2:
            b2 = bolide_events[1]
            if b2.start_frame <= i < b2.start_frame + b2.duration_frames + 8:
                amp = b2.peak_adu * _bolide_lightcurve(i, b2.start_frame, rise_frames=2.0, decay_frames=5.5)
                if amp > 5.0:
                    fx, fy = cx + b2.planet_dx, cy + b2.planet_dy
                    bolide_layer += amp * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2.0 * 1.0**2))

        extra_layer = np.zeros_like(planet_base)
        if ls_event.start_frame <= i < ls_event.start_frame + ls_event.duration_frames:
            fx, fy = cx + ls_event.planet_dx, cy + ls_event.planet_dy
            extra_layer += ls_event.peak_adu * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2.0 * 1.1**2))

        if sat_event is not None and sat_event.start_frame <= i < sat_event.start_frame + sat_event.duration_frames:
            dt = i - sat_event.peak_frame
            sx_sat = cx + sat_event.planet_dx + 1.4 * dt
            sy_sat = cy + sat_event.planet_dy + 0.7 * dt
            extra_layer += sat_event.peak_adu * np.exp(
                -((xx - sx_sat) ** 2 + (yy - sy_sat) ** 2) / (2.0 * 0.95**2)
            )

        planet_scene = planet_base + bolide_layer + extra_layer

        # Optional non-rigid smooth wind-blown atmospheric seeing ripple (~0.9 px amplitude)
        if inject_seeing_warp:
            ph1 = 0.18 * i + 0.4 * np.sin(0.07 * i)
            ph2 = 0.14 * i + 0.5 * np.cos(0.09 * i)
            wx = (0.85 * np.sin(2.0 * np.pi * grid_y_f32 / 140.0 + ph1)).astype(np.float32)
            wy = (0.95 * np.sin(2.0 * np.pi * grid_x_f32 / 140.0 + ph2)).astype(np.float32)
            planet_scene = cv2.remap(
                planet_scene.astype(np.float32),
                grid_x_f32 + wx,
                grid_y_f32 + wy,
                interpolation=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            ).astype(np.float64)

        if bayer_rggb:
            # Render physically distinct R, G, B channels (Jupiter ~4650K, bolide ~bolide_temp_k)
            ch_scenes = [
                (planet_base + extra_layer) * 1.08 + bolide_layer * (1.08 * bolide_rel_r),
                (planet_base + extra_layer) * 1.00 + bolide_layer * 1.00,
                (planet_base + extra_layer) * 0.88 + bolide_layer * (0.88 * bolide_rel_b),
            ]
            ch_out = []
            for ch_s in ch_scenes:
                b_s = gaussian_filter(ch_s * cloud_trans[i], sigma=float(seeing_sigma[i]))
                sh_s = shift(b_s, shift=(shift_y[i], shift_x[i]), order=3, mode="constant", cval=0.0)
                ch_out.append(sky_bg + np.clip(sh_s, 0.0, None))
            frame = _apply_bayer_rggb_mosaic(
                ch_out[0][None, :, :], ch_out[1][None, :, :], ch_out[2][None, :, :]
            )[0].astype(np.float64)
        else:
            blurred = gaussian_filter(planet_scene * cloud_trans[i], sigma=float(seeing_sigma[i]))
            shifted = shift(blurred, shift=(shift_y[i], shift_x[i]), order=3, mode="constant", cval=0.0)
            frame = sky_bg + np.clip(shifted, 0.0, None)

        if i == cr_event.start_frame:
            cr_x = int(round(cx + cr_event.planet_dx + shift_x[i]))
            cr_y = int(round(cy + cr_event.planet_dy + shift_y[i]))
            if 0 <= cr_y < size and 0 <= cr_x < size - 1:
                frame[cr_y, cr_x] += cr_event.peak_adu
                frame[cr_y, cr_x + 1] += cr_event.peak_adu * 0.25

        frame[hot_y, hot_x] += hp_event.peak_adu

        gain = 0.4
        electrons = np.clip(frame * gain, 1.0, None)
        noisy = rng.poisson(electrons).astype(np.float64) / gain
        noisy += rng.normal(0.0, 160.0, size=frame.shape)
        frames[i] = np.clip(noisy, 0.0, 65535.0).astype(np.float32)

    out_path = Path(output_path)
    if out_path.suffix.lower() == ".avi":
        out = write_avi(out_path, frames, fps=fps)
    else:
        out = write_ser(
            out_path,
            frames,
            fps=fps,
            pixel_depth=16,
            color_id=COLOR_BAYER_RGGB if bayer_rggb else COLOR_MONO,
            start_time_utc=start_time_utc or datetime.now(timezone.utc),
        )

    if save_manifest:
        manifest_path = out.with_suffix(".truth.json")
        manifest = {
            "video_file": str(out),
            "num_frames": num_frames,
            "fps": fps,
            "size": size,
            "seed": seed,
            "rotation_deg_per_min": rotation_deg_per_min,
            "field_rotation_deg": field_rotation_deg,
            "bayer_rggb": bayer_rggb,
            "inject_cloud_dropout": inject_cloud_dropout,
            "inject_satellite_transit": inject_satellite_transit,
            "events": [asdict(e) for e in events],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2))

    return out, events
