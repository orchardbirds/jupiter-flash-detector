"""Realistic synthetic Jupiter .ser video generator for testing flash detectors.

Simulates:
- Oblate banded Jupiter disk (flattening = 0.06487) with Minnaert limb darkening & GRS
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


def _make_jupiter_base(size: int = 256, radius_eq: float = 72.0, tilt_deg: float = 12.0) -> np.ndarray:
    """Create a noiseless 2D Jupiter disk template centered in a (size, size) canvas."""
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

    # Normalized planetographic latitude y_lat in [-1, 1]
    y_lat = ry / r_pol
    x_lon = rx / radius_eq

    # Cloud bands: bright Equatorial Zone + dark NEB/SEB + temperate belts
    albedo = np.full((size, size), 0.78, dtype=np.float64)
    albedo += 0.14 * np.exp(-((y_lat - 0.00) / 0.12) ** 2)   # Equatorial Zone (EZ)
    albedo -= 0.24 * np.exp(-((y_lat - 0.20) / 0.09) ** 2)   # North Equatorial Belt (NEB)
    albedo -= 0.22 * np.exp(-((y_lat + 0.22) / 0.10) ** 2)   # South Equatorial Belt (SEB)
    albedo -= 0.12 * np.exp(-((y_lat - 0.45) / 0.07) ** 2)   # North Temperate Belt
    albedo -= 0.11 * np.exp(-((y_lat + 0.48) / 0.08) ** 2)   # South Temperate Belt
    albedo -= 0.18 * (np.abs(y_lat) ** 3)                    # Darker polar hoods

    # Subtle wave festoons along belts
    albedo += 0.025 * np.sin(10.0 * x_lon + 6.0 * y_lat) * np.exp(-((y_lat - 0.14) / 0.12) ** 2)
    albedo += 0.020 * np.cos(8.0 * x_lon - 5.0 * y_lat) * np.exp(-((y_lat + 0.16) / 0.12) ** 2)

    # Great Red Spot in southern hemisphere
    grs = np.exp(-(((x_lon + 0.22) / 0.16) ** 2 + ((y_lat + 0.26) / 0.09) ** 2))
    albedo -= 0.16 * grs

    # Minnaert limb darkening (k ~ 0.85 for Jupiter visible/near-IR)
    limb = np.power(np.clip(mu, 0.0, 1.0), 0.85)
    disk_signal = 36000.0 * albedo * limb
    img[inside] = disk_signal[inside]

    # Soften sub-pixel disk edge slightly before seeing PSF
    img = gaussian_filter(img, sigma=0.7)
    return img


def _bolide_lightcurve(
    frame_idx: int, start_frame: int, rise_frames: float, decay_frames: float
) -> float:
    """Fast-rise, exponential-decay bolide light curve normalized to peak = 1.0."""
    dt = frame_idx - start_frame
    if dt < 0:
        return 0.0
    # Smooth rise + exponential decay
    val = (1.0 - np.exp(-dt / rise_frames)) * np.exp(-dt / decay_frames)
    # Analytical peak normalization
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
    save_manifest: bool = True,
) -> tuple[Path, list[InjectedEvent]]:
    """Generate a synthetic Jupiter .ser video with known bolides and false positives."""
    rng = np.random.default_rng(seed)
    base_disk = _make_jupiter_base(size=size, radius_eq=72.0, tilt_deg=12.0)
    cx = size / 2.0
    cy = size / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)

    # Pre-define ground truth events
    events = [
        InjectedEvent(
            name="bolide_bright",
            kind="bolide",
            expected_detected=True,
            planet_dx=26.0,
            planet_dy=-14.0,
            start_frame=130,
            peak_frame=135,
            duration_frames=28,
            peak_adu=5200.0,  # ~18-22% local contrast
            psf_sigma=1.9,
        ),
        InjectedEvent(
            name="bolide_faint",
            kind="bolide",
            expected_detected=True,
            planet_dx=-22.0,
            planet_dy=26.0,
            start_frame=310,
            peak_frame=314,
            duration_frames=16,
            peak_adu=3800.0,  # ~3.5-4% post-seeing contrast on the cloud deck
            psf_sigma=1.8,
        ),
        InjectedEvent(
            name="cosmic_ray_single_frame",
            kind="cosmic_ray",
            expected_detected=False,
            planet_dx=-10.0,
            planet_dy=-25.0,
            start_frame=205,
            peak_frame=205,
            duration_frames=1,
            peak_adu=14000.0,
            psf_sigma=0.35,  # sharp single-pixel hit
        ),
        InjectedEvent(
            name="sensor_hot_pixel",
            kind="hot_pixel",
            expected_detected=False,
            planet_dx=15.0,  # actually fixed in sensor coordinates around (cx+15, cy+10)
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
            start_frame=255,
            peak_frame=256,
            duration_frames=2,
            peak_adu=4800.0,
            psf_sigma=1.6,
        ),
    ]

    # Generate realistic telescope mount drift + atmospheric tip/tilt jitter
    t = np.arange(num_frames, dtype=np.float64)
    drift_x = 0.018 * (t - num_frames / 2.0) + 1.5 * np.sin(2 * np.pi * t / 220.0)
    drift_y = -0.014 * (t - num_frames / 2.0) + 1.2 * np.cos(2 * np.pi * t / 180.0)
    jitter_x = rng.normal(0.0, 1.15, size=num_frames)
    jitter_y = rng.normal(0.0, 1.15, size=num_frames)
    shift_x = drift_x + jitter_x
    shift_y = drift_y + jitter_y

    # Slowly varying atmospheric seeing PSF width
    seeing_sigma = 1.65 + 0.25 * np.sin(2 * np.pi * t / 90.0) + rng.normal(0.0, 0.06, size=num_frames)
    seeing_sigma = np.clip(seeing_sigma, 1.3, 2.3)

    frames = np.empty((num_frames, size, size), dtype=np.float32)
    sky_bg = 650.0
    hot_x = int(round(cx + 15))
    hot_y = int(round(cy + 10))

    for i in range(num_frames):
        # Start from noiseless planet disk in planet-centered coordinates
        planet_scene = base_disk.copy()

        # Inject planet-locked events BEFORE atmospheric seeing & telescope shift
        # 1) Bright bolide
        b1 = events[0]
        if b1.start_frame <= i < b1.start_frame + b1.duration_frames + 10:
            amp = b1.peak_adu * _bolide_lightcurve(i, b1.start_frame, rise_frames=2.5, decay_frames=8.5)
            if amp > 5.0:
                fx, fy = cx + b1.planet_dx, cy + b1.planet_dy
                planet_scene += amp * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2.0 * 0.9**2))

        # 2) Faint bolide
        b2 = events[1]
        if b2.start_frame <= i < b2.start_frame + b2.duration_frames + 8:
            amp = b2.peak_adu * _bolide_lightcurve(i, b2.start_frame, rise_frames=2.0, decay_frames=5.5)
            if amp > 5.0:
                fx, fy = cx + b2.planet_dx, cy + b2.planet_dy
                planet_scene += amp * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2.0 * 1.0**2))

        # 3) Limb seeing scintillation (2 frames right on the outer limb)
        ls = events[4]
        if ls.start_frame <= i < ls.start_frame + ls.duration_frames:
            fx, fy = cx + ls.planet_dx, cy + ls.planet_dy
            planet_scene += ls.peak_adu * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2.0 * 1.1**2))

        # Apply atmospheric seeing PSF and telescope shift (sub-pixel spline)
        blurred = gaussian_filter(planet_scene, sigma=float(seeing_sigma[i]))
        shifted = shift(blurred, shift=(shift_y[i], shift_x[i]), order=3, mode="constant", cval=0.0)
        frame = sky_bg + np.clip(shifted, 0.0, None)

        # Apply sensor-plane artifacts AFTER atmosphere & telescope shift:
        # 4) Single-frame cosmic ray hit on the camera sensor
        cr = events[2]
        if i == cr.start_frame:
            cr_x = int(round(cx + cr.planet_dx + shift_x[i]))
            cr_y = int(round(cy + cr.planet_dy + shift_y[i]))
            frame[cr_y, cr_x] += cr.peak_adu
            frame[cr_y, cr_x + 1] += cr.peak_adu * 0.25

        # 5) Persistent sensor hot pixel (fixed on detector, moves relative to planet!)
        frame[hot_y, hot_x] += events[3].peak_adu

        # Add photon shot noise (gain ~ 0.4 e-/ADU) + camera read noise (~160 ADU)
        gain = 0.4
        electrons = np.clip(frame * gain, 1.0, None)
        noisy = rng.poisson(electrons).astype(np.float64) / gain
        noisy += rng.normal(0.0, 160.0, size=frame.shape)

        frames[i] = np.clip(noisy, 0.0, 65535.0).astype(np.float32)

    out = write_ser(output_path, frames, fps=fps, pixel_depth=16)

    if save_manifest:
        manifest_path = out.with_suffix(".truth.json")
        manifest = {
            "ser_file": str(out),
            "num_frames": num_frames,
            "fps": fps,
            "size": size,
            "seed": seed,
            "events": [asdict(e) for e in events],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2))

    return out, events
