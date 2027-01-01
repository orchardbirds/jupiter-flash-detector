"""Injection-recovery sensitivity & completeness calibration for Jupiter flash detection.

Evaluates detection completeness, SNR scaling, and false-positive rate across a range
of bolide contrasts (and corresponding apparent magnitudes / impactor diameters) to
characterize the pipeline's detection limit — essential for converting null-detection
monitoring hours into quantitative Jovian impact rates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, shift

from jupiter_flash.detector import DetectorConfig, scan_file
from jupiter_flash.ser import write_ser
from jupiter_flash.synthetic import _bolide_lightcurve, _make_jupiter_disk


@dataclass(frozen=True)
class CalibrationPoint:
    pre_seeing_adu: float
    approx_post_seeing_contrast_pct: float
    trials: int
    detected: int
    completeness: float
    false_positives: int
    mean_mf_snr: Optional[float]
    mean_peak_mag: Optional[float]
    mean_kinetic_kt: Optional[float]
    mean_diameter_m: Optional[float]


def run_injection_recovery_calibration(
    out_dir: str | Path,
    *,
    amplitudes_adu: tuple[float, ...] = (1500.0, 2400.0, 3400.0, 4600.0, 6500.0),
    trials_per_level: int = 2,
    num_frames: int = 240,
    fps: float = 30.0,
    size: int = 256,
    backend: str = "auto",
    seed: int = 123,
) -> list[CalibrationPoint]:
    """Run controlled synthetic bolide injection-recovery across amplitude levels."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    base_disk = _make_jupiter_disk(size=size, radius_eq=72.0, tilt_deg=12.0)
    cx = size / 2.0
    cy = size / 2.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    local_disk_ref = float(base_disk[int(cy - 14), int(cx + 22)])

    cfg = DetectorConfig(backend=backend, background_mode="rolling")
    points: list[CalibrationPoint] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        for amp_adu in amplitudes_adu:
            # Post-seeing peak dilution for sigma_src=0.95 convolved with sigma_seeing=1.70
            post_peak = amp_adu * (0.95**2) / (0.95**2 + 1.70**2)
            contrast_pct = 100.0 * post_peak / max(local_disk_ref, 1.0)

            detected_count = 0
            fp_total = 0
            snrs: list[float] = []
            mags: list[float] = []
            kts: list[float] = []
            diams: list[float] = []

            for trial in range(trials_per_level):
                t_arr = np.arange(num_frames, dtype=np.float64)
                shift_x = 0.01 * (t_arr - num_frames / 2.0) + rng.normal(0.0, 1.0, size=num_frames)
                shift_y = -0.01 * (t_arr - num_frames / 2.0) + rng.normal(0.0, 1.0, size=num_frames)
                seeing = np.clip(1.65 + rng.normal(0.0, 0.08, size=num_frames), 1.4, 2.0)

                # Randomize bolide location safely inside disk interior
                dx_true = float(rng.uniform(-30.0, 30.0))
                dy_true = float(rng.uniform(-24.0, 24.0))
                start_f = int(rng.integers(55, num_frames - 60))
                peak_f = start_f + 4

                frames = np.empty((num_frames, size, size), dtype=np.float32)
                for i in range(num_frames):
                    scene = base_disk.copy()
                    if start_f <= i < start_f + 26:
                        a = amp_adu * _bolide_lightcurve(i, start_f, rise_frames=2.2, decay_frames=7.0)
                        if a > 5.0:
                            scene += a * np.exp(
                                -((xx - (cx + dx_true)) ** 2 + (yy - (cy + dy_true)) ** 2)
                                / (2.0 * 0.95**2)
                            )
                    blurred = gaussian_filter(scene, sigma=float(seeing[i]))
                    shifted = shift(blurred, shift=(shift_y[i], shift_x[i]), order=3, mode="constant", cval=0.0)
                    frame = 650.0 + np.clip(shifted, 0.0, None)
                    electrons = np.clip(frame * 0.4, 1.0, None)
                    noisy = rng.poisson(electrons).astype(np.float64) / 0.4
                    noisy += rng.normal(0.0, 160.0, size=frame.shape)
                    frames[i] = np.clip(noisy, 0.0, 65535.0).astype(np.float32)

                ser_path = tmp_dir / f"cal_{int(amp_adu)}_{trial}.ser"
                write_ser(ser_path, frames, fps=fps, pixel_depth=16)
                res = scan_file(ser_path, config=cfg)

                matched = [
                    c
                    for c in res.confirmed_bolides
                    if np.hypot(c.planet_dx - dx_true, c.planet_dy - dy_true) < 5.0
                    and abs(c.peak_frame - peak_f) <= 7
                ]
                if matched:
                    detected_count += 1
                    best = max(matched, key=lambda c: c.peak_mf_snr)
                    snrs.append(best.peak_mf_snr)
                    if best.physics is not None:
                        if best.physics.peak_apparent_mag is not None:
                            mags.append(best.physics.peak_apparent_mag)
                        if best.physics.kinetic_energy_kt_tnt is not None:
                            kts.append(best.physics.kinetic_energy_kt_tnt)
                        if best.physics.impactor_diameter_m is not None:
                            diams.append(best.physics.impactor_diameter_m)
                    fp_total += max(0, len(res.confirmed_bolides) - len(matched))
                else:
                    fp_total += len(res.confirmed_bolides)

            points.append(
                CalibrationPoint(
                    pre_seeing_adu=amp_adu,
                    approx_post_seeing_contrast_pct=round(contrast_pct, 2),
                    trials=trials_per_level,
                    detected=detected_count,
                    completeness=round(detected_count / max(trials_per_level, 1), 3),
                    false_positives=fp_total,
                    mean_mf_snr=round(float(np.mean(snrs)), 2) if snrs else None,
                    mean_peak_mag=round(float(np.mean(mags)), 2) if mags else None,
                    mean_kinetic_kt=round(float(np.mean(kts)), 3) if kts else None,
                    mean_diameter_m=round(float(np.mean(diams)), 2) if diams else None,
                )
            )

    # Save JSON report
    report_path = out_path / "calibration_report.json"
    report_path.write_text(
        json.dumps([asdict(p) for p in points], indent=2), encoding="utf-8"
    )

    # Save publication-style sensitivity curve PNG
    contrasts = [p.approx_post_seeing_contrast_pct for p in points]
    comp_pct = [100.0 * p.completeness for p in points]
    mean_snrs = [p.mean_mf_snr if p.mean_mf_snr is not None else 0.0 for p in points]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    fig.suptitle("Jupiter Impact-Flash Injection-Recovery Sensitivity Calibration", fontweight="bold")

    ax1.plot(contrasts, comp_pct, marker="o", lw=2.2, color="#16a34a")
    ax1.axhline(50.0, color="#999999", ls=":", lw=1.0, label="50% completeness limit")
    ax1.set_xlabel("Post-Seeing Peak Contrast (% of local cloud brightness)")
    ax1.set_ylabel("Detection Completeness (%)")
    ax1.set_ylim(-5, 108)
    ax1.grid(alpha=0.25)
    ax1.legend()
    ax1.set_title("Recovery Completeness vs. Flash Contrast")

    ax2.plot(contrasts, mean_snrs, marker="s", lw=2.2, color="#2563eb")
    ax2.axhline(6.0, color="#dc2626", ls="--", lw=1.2, label="6σ confirmation threshold")
    ax2.set_xlabel("Post-Seeing Peak Contrast (% of local cloud brightness)")
    ax2.set_ylabel("Mean 3D Matched-Filter SNR (σ)")
    ax2.grid(alpha=0.25)
    ax2.legend()
    ax2.set_title("Recovered 3D Matched-Filter SNR")

    fig.savefig(out_path / "sensitivity_curve.png", dpi=150)
    plt.close(fig)

    return points
