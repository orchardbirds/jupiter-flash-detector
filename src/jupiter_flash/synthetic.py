"""Realistic synthetic Jupiter .ser / .avi video generator for testing flash detectors.

Simulates:
- Oblate banded Jupiter disk (flattening = 0.06487) with Minnaert limb darkening & GRS
- Optional realistic axial planetary rotation (System II/III longitude drift across frames)
- Mount tracking drift + atmospheric tip/tilt seeing jitter + variable seeing PSF
- Photon shot noise + camera read noise
- Ground-truth bolide impact flashes (PSF-shaped, fast-rise / exponential-decay light curve)
- Adversarial false positives: single-frame cosmic ray, persistent sensor hot pixel,
  and brief limb seeing scintillation
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, shift

from jupiter_flash.io import write_avi
from jupiter_flash.ser import write_ser


@dataclass(frozen=True)
class InjectedEvent:
    name: str
    kind: str  # "bolide" | "cosmic_ray" | "hot_pixel" | "limb_scintillation"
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
    """Create a noiseless 2D Jupiter disk template at a given central meridian longitude."""
    cy = size / 2.0
    cx = size / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    dx = xx - cx
    dy = yy - cy

    # Rotate into planet frame
    theta = np.deg2rad(tilt_deg)
    rx = dx * np.cos(theta) + dy * np.sin(theta)
    ry = -dx * np.sin(theta) + dy * np.cos(theta)

    # Jupiter true oblateness f = 0.06487 -> r_polar = r_eq * (1 - f)
    r_pol = radius_eq * (1.0 - 0.06487)
    r_norm_sq = (rx / radius_eq) ** 2 + (ry / r_pol) ** 2
    inside = r_norm_sq < 1.0

    img = np.zeros((size, size), dtype=np.float64)
    mu = np.zeros((size, size), dtype=np.float64)
    mu[inside] = np.sqrt(1.0 - r_norm_sq[inside])

    # Spherical planetographic coordinates so rotation wraps realistically across the globe
    y_lat = ry / r_pol
    cos_lat = np.sqrt(np.clip(1.0 - y_lat**2, 1e-6, 1.0))
    sin_lon = np.clip((rx / radius_eq) / cos_lat, -1.0, 1.0)
    lon_rad = np.arcsin(sin_lon) + np.deg2rad(central_meridian_deg)

    # Cloud bands: bright Equatorial Zone + dark NEB/SEB + temperate belts
    albedo = np.full((size, size), 0.78, dtype=np.float64)
    albedo += 0.14 * np.exp(-((y_lat - 0.00) / 0.12) ** 2)   # Equatorial Zone (EZ)
    albedo -= 0.24 * np.exp(-((y_lat - 0.20) / 0.09) ** 2)   # North Equatorial Belt (NEB)
    albedo -= 0.22 * np.exp(-((y_lat + 0.22) / 0.10) ** 2)   # South Equatorial Belt (SEB)
    albedo -= 0.12 * np.exp(-((y_lat - 0.45) / 0.07) ** 2)   # North Temperate Belt
    albedo -= 0.11 * np.exp(-((y_lat + 0.48) / 0.08) ** 2)   # South Temperate Belt
    albedo -= 0.18 * (np.abs(y_lat) ** 3)                    # Darker polar hoods

    # Longitude-locked festoons & white ovals that rotate with the planet
    albedo += 0.045 * np.sin(8.0 * lon_rad + 5.0 * y_lat) * np.exp(-((y_lat - 0.14) / 0.11) ** 2)
    albedo += 0.035 * np.cos(6.0 * lon_rad - 4.0 * y_lat) * np.exp(-((y_lat + 0.16) / 0.11) ** 2)

    # Great Red Spot + Oval BA (high-contrast rotating features!)
    grs_lon = np.arctan2(np.sin(lon_rad + 0.25), np.cos(lon_rad + 0.25))
    grs = np.exp(-((grs_lon / 0.19) ** 2 + ((y_lat + 0.26) / 0.095) ** 2))
    albedo -= 0.20 * grs

    oval_lon = np.arctan2(np.sin(lon_rad - 0.35), np.cos(lon_rad - 0.35))
    oval_ba = np.exp(-((oval_lon / 0.10) ** 2 + ((y_lat + 0.42) / 0.06) ** 2))
    albedo += 0.14 * oval_ba

    # Minnaert limb darkening (k ~ 0.85 for Jupiter visible/near-IR)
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


def generate_synthetic_jupiter(
    output_path: str | Path,
    *,
    num_frames: int = 450,
    fps: float = 30.0,
    size: int = 256,
    seed: int = 42,
    rotation_deg_per_min: float = 0.605,  # True Jupiter System III rotation rate (~360° / 9h55m)
    save_manifest: bool = True,
) -> tuple[Path, list[InjectedEvent]]:
    """Generate a synthetic Jupiter .ser or .avi video with known bolides and false positives."""
    rng = np.random.default_rng(seed)
    cx = size / 2.0
    cy = size / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)

    # Scale event timings cleanly for both short (450f) and long (1800f+) clips
    f1 = min(130, max(20, int(num_frames * 0.28)))
    f2 = min(max(f1 + 90, int(num_frames * 0.68)), num_frames - 40)
    f_cr = min(max(f1 + 45, int(num_frames * 0.45)), num_frames - 20)
    f_limb = min(max(f_cr + 30, int(num_frames * 0.56)), num_frames - 20)

    events = [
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
        InjectedEvent(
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
        ),
        InjectedEvent(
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
        ),
        InjectedEvent(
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
        ),
    ]

    # Telescope mount drift + atmospheric tip/tilt jitter
    t = np.arange(num_frames, dtype=np.float64)
    drift_x = 0.015 * (t - num_frames / 2.0) + 1.5 * np.sin(2 * np.pi * t / 220.0)
    drift_y = -0.012 * (t - num_frames / 2.0) + 1.2 * np.cos(2 * np.pi * t / 180.0)
    # Clamp total drift so planet always stays comfortably inside canvas
    drift_x = np.clip(drift_x, -18.0, 18.0)
    drift_y = np.clip(drift_y, -18.0, 18.0)
    shift_x = drift_x + rng.normal(0.0, 1.15, size=num_frames)
    shift_y = drift_y + rng.normal(0.0, 1.15, size=num_frames)

    seeing_sigma = 1.65 + 0.25 * np.sin(2 * np.pi * t / 90.0) + rng.normal(0.0, 0.06, size=num_frames)
    seeing_sigma = np.clip(seeing_sigma, 1.3, 2.3)

    # Pre-render Jupiter disk at keyframes along rotation and interpolate for speed
    total_rot_deg = rotation_deg_per_min * (num_frames / fps / 60.0)
    if abs(total_rot_deg) < 0.05:
        key_frames = [0]
        key_disks = [_make_jupiter_disk(size=size, radius_eq=72.0, tilt_deg=12.0, central_meridian_deg=0.0)]
    else:
        n_keys = max(3, int(np.ceil(abs(total_rot_deg) / 0.25)) + 1)
        key_frames = np.linspace(0, num_frames - 1, n_keys)
        key_disks = [
            _make_jupiter_disk(
                size=size,
                radius_eq=72.0,
                tilt_deg=12.0,
                central_meridian_deg=total_rot_deg * (kf / max(num_frames - 1, 1)),
            )
            for kf in key_frames
        ]

    frames = np.empty((num_frames, size, size), dtype=np.float32)
    sky_bg = 650.0
    hot_x = int(round(cx + 15))
    hot_y = int(round(cy + 10))

    b1, b2, cr, hp, ls = events

    for i in range(num_frames):
        if len(key_disks) == 1:
            planet_scene = key_disks[0].copy()
        else:
            idx_hi = int(np.searchsorted(key_frames, i, side="right"))
            idx_hi = min(max(idx_hi, 1), len(key_frames) - 1)
            idx_lo = idx_hi - 1
            alpha = (i - key_frames[idx_lo]) / max(key_frames[idx_hi] - key_frames[idx_lo], 1e-6)
            planet_scene = (1.0 - alpha) * key_disks[idx_lo] + alpha * key_disks[idx_hi]

        # Inject planet-locked events BEFORE seeing & shift
        if b1.start_frame <= i < b1.start_frame + b1.duration_frames + 10:
            amp = b1.peak_adu * _bolide_lightcurve(i, b1.start_frame, rise_frames=2.5, decay_frames=8.5)
            if amp > 5.0:
                fx, fy = cx + b1.planet_dx, cy + b1.planet_dy
                planet_scene += amp * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2.0 * 0.9**2))

        if b2.start_frame <= i < b2.start_frame + b2.duration_frames + 8:
            amp = b2.peak_adu * _bolide_lightcurve(i, b2.start_frame, rise_frames=2.0, decay_frames=5.5)
            if amp > 5.0:
                fx, fy = cx + b2.planet_dx, cy + b2.planet_dy
                planet_scene += amp * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2.0 * 1.0**2))

        if ls.start_frame <= i < ls.start_frame + ls.duration_frames:
            fx, fy = cx + ls.planet_dx, cy + ls.planet_dy
            planet_scene += ls.peak_adu * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2.0 * 1.1**2))

        blurred = gaussian_filter(planet_scene, sigma=float(seeing_sigma[i]))
        shifted = shift(blurred, shift=(shift_y[i], shift_x[i]), order=3, mode="constant", cval=0.0)
        frame = sky_bg + np.clip(shifted, 0.0, None)

        # Sensor-plane artifacts
        if i == cr.start_frame:
            cr_x = int(round(cx + cr.planet_dx + shift_x[i]))
            cr_y = int(round(cy + cr.planet_dy + shift_y[i]))
            if 0 <= cr_y < size and 0 <= cr_x < size - 1:
                frame[cr_y, cr_x] += cr.peak_adu
                frame[cr_y, cr_x + 1] += cr.peak_adu * 0.25

        frame[hot_y, hot_x] += hp.peak_adu

        # Photon shot noise + camera read noise
        gain = 0.4
        electrons = np.clip(frame * gain, 1.0, None)
        noisy = rng.poisson(electrons).astype(np.float64) / gain
        noisy += rng.normal(0.0, 160.0, size=frame.shape)
        frames[i] = np.clip(noisy, 0.0, 65535.0).astype(np.float32)

    out_path = Path(output_path)
    if out_path.suffix.lower() == ".avi":
        out = write_avi(out_path, frames, fps=fps)
    else:
        out = write_ser(out_path, frames, fps=fps, pixel_depth=16)

    if save_manifest:
        manifest_path = out.with_suffix(".truth.json")
        manifest = {
            "video_file": str(out),
            "num_frames": num_frames,
            "fps": fps,
            "size": size,
            "seed": seed,
            "rotation_deg_per_min": rotation_deg_per_min,
            "events": [asdict(e) for e in events],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2))

    return out, events
