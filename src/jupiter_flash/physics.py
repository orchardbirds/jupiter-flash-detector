"""Physical characterization of Jovian impact flashes (energy, impactor size, and lat/lon).

Calibrates each detected flash's photometry against Jupiter's integrated illuminated disk
brightness (V ≈ -2.7 at typical opposition distance d ≈ 4.2 AU) following the methodology
of Hueso et al. (2013, 2018) and Brown et al. (2002) for hypervelocity (~60 km/s) Jovian
bolides.

Also estimates planetographic latitude and offset longitude relative to Jupiter's Central
Meridian (CM) by fitting the oblate Jovian limb (flattening f = 0.06487) from the aligned
disk mask.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from scipy.ndimage import gaussian_filter

# Physical & astronomical constants
JUPITER_FLATTENING = 0.06487
JUPITER_OPPOSITION_MAG_V = -2.70
JUPITER_OPPOSITION_DIST_M = 4.20 * 1.495978707e11  # 4.2 AU in meters
# Broadband optical (400-700 nm, ~300 nm effective width) zero-magnitude flux [W m^-2]
OPTICAL_ZERO_MAG_FLUX_W_M2 = 1.09e-8
JOULES_PER_GIGAJOULE = 1.0e9
JOULES_PER_KILOTON_TNT = 4.184e12


@dataclass(frozen=True)
class BolidePhysics:
    """Estimated physical properties of a candidate Jovian bolide impact."""

    peak_apparent_mag: Optional[float]
    optical_energy_gj: Optional[float]
    kinetic_energy_gj: Optional[float]
    kinetic_energy_kt_tnt: Optional[float]
    impactor_diameter_m: Optional[float]
    impactor_mass_kg: Optional[float]
    planetographic_lat_deg: Optional[float]
    cm_offset_lon_deg: Optional[float]
    luminous_efficiency: float
    assumed_velocity_km_s: float
    assumed_density_kg_m3: float


def estimate_jupiter_limb_radii(
    disk_mask: np.ndarray, planet_center: tuple[float, float]
) -> tuple[float, float]:
    """Estimate Jupiter's equatorial and polar radii (px) from the illuminated disk mask.

    Uses the area of the illuminated oblate ellipse A = pi * R_eq * R_pol with Jupiter's
    known flattening f = 0.06487 (robust to minor limb noise and arbitrary roll tilt).
    """
    area_px = float(np.sum(disk_mask))
    if area_px < 100.0:
        return 0.0, 0.0
    r_eq = math.sqrt(area_px / (math.pi * (1.0 - JUPITER_FLATTENING)))
    r_pol = r_eq * (1.0 - JUPITER_FLATTENING)
    return r_eq, r_pol


def pixel_to_jupiter_latlon(
    planet_dx: float,
    planet_dy: float,
    r_eq: float,
    r_pol: float,
    *,
    north_up_tilt_deg: float = 0.0,
) -> tuple[Optional[float], Optional[float]]:
    """Map planet-centered (dx, dy) pixel offset to (planetographic_lat_deg, cm_offset_lon_deg).

    Assumes standard orthographic projection of an oblate spheroid with zero sub-Earth
    latitude approximation (accurate to ~2-3 deg without ephemeris; can be refined with SPICE).
    """
    if r_eq <= 1.0 or r_pol <= 1.0:
        return None, None

    theta = math.radians(north_up_tilt_deg)
    rx = planet_dx * math.cos(theta) + planet_dy * math.sin(theta)
    ry = -planet_dx * math.sin(theta) + planet_dy * math.cos(theta)

    xn = rx / r_eq
    yn = ry / r_pol
    r2 = xn * xn + yn * yn
    if r2 >= 1.0:
        # Clamp points very close to limb slightly inside unit sphere
        scale = 0.999 / math.sqrt(r2)
        xn *= scale
        yn *= scale

    # Planetocentric latitude -> planetographic latitude for oblate spheroid
    # tan(phi_pg) = tan(phi_pc) / (1 - f)^2
    sin_phi_pc = max(-0.9999, min(0.9999, yn))
    phi_pc = math.asin(sin_phi_pc)
    cos_phi_pc = max(math.cos(phi_pc), 1e-6)
    phi_pg = math.atan(math.tan(phi_pc) / ((1.0 - JUPITER_FLATTENING) ** 2))

    # Offset longitude from Central Meridian (CM) in [-90, +90] deg
    sin_dlon = max(-1.0, min(1.0, xn / cos_phi_pc))
    dlon_deg = math.degrees(math.asin(sin_dlon))

    return round(math.degrees(phi_pg), 2), round(dlon_deg, 2)


def estimate_bolide_physics(
    *,
    lightcurve_adu: np.ndarray,
    start_idx: int,
    end_idx: int,
    fps: float,
    jupiter_total_flux_adu: float,
    planet_dx: float,
    planet_dy: float,
    r_eq: float,
    r_pol: float,
    jupiter_mag_v: float = JUPITER_OPPOSITION_MAG_V,
    jupiter_dist_m: float = JUPITER_OPPOSITION_DIST_M,
    impact_velocity_km_s: float = 60.0,
    impactor_density_kg_m3: float = 1000.0,
) -> BolidePhysics:
    """Estimate flash apparent magnitude, optical/kinetic energy, impactor size, and lat/lon.

    Uses Jupiter's total disk flux as an in-frame photometric reference star:
      F_flash(t) / F_J = LC_adu(t) / F_J_adu
      E_opt = 4 * pi * d^2 * F_J * integral(F_flash(t) / F_J dt)

    Applies Brown et al. (2002) empirical bolide luminous efficiency relation:
      eta = 0.12 * (E_opt_kt)^0.115  (clamped to physical Jovian range [0.02, 0.20])
    """
    lat_deg, lon_deg = pixel_to_jupiter_latlon(planet_dx, planet_dy, r_eq, r_pol)

    if jupiter_total_flux_adu <= 1.0 or fps <= 0.0 or len(lightcurve_adu) == 0:
        return BolidePhysics(
            peak_apparent_mag=None,
            optical_energy_gj=None,
            kinetic_energy_gj=None,
            kinetic_energy_kt_tnt=None,
            impactor_diameter_m=None,
            impactor_mass_kg=None,
            planetographic_lat_deg=lat_deg,
            cm_offset_lon_deg=lon_deg,
            luminous_efficiency=0.05,
            assumed_velocity_km_s=impact_velocity_km_s,
            assumed_density_kg_m3=impactor_density_kg_m3,
        )

    lo = max(0, start_idx)
    hi = min(len(lightcurve_adu) - 1, end_idx)
    seg = np.clip(lightcurve_adu[lo : hi + 1], 0.0, None)
    peak_adu = float(np.max(seg)) if len(seg) > 0 else 0.0
    if peak_adu <= 0.0:
        return BolidePhysics(
            peak_apparent_mag=None,
            optical_energy_gj=None,
            kinetic_energy_gj=None,
            kinetic_energy_kt_tnt=None,
            impactor_diameter_m=None,
            impactor_mass_kg=None,
            planetographic_lat_deg=lat_deg,
            cm_offset_lon_deg=lon_deg,
            luminous_efficiency=0.05,
            assumed_velocity_km_s=impact_velocity_km_s,
            assumed_density_kg_m3=impactor_density_kg_m3,
        )

    # Peak flux ratio relative to whole Jupiter disk -> apparent magnitude
    peak_ratio = peak_adu / jupiter_total_flux_adu
    peak_mag = jupiter_mag_v - 2.5 * math.log10(peak_ratio)

    # Integrated relative flux over flash duration [seconds]
    integrated_rel_sec = float(np.sum(seg)) / (jupiter_total_flux_adu * fps)

    # Jupiter broadband optical irradiance at Earth [W m^-2] and isotropic equivalent power [W]
    f_jupiter_w_m2 = OPTICAL_ZERO_MAG_FLUX_W_M2 * (10.0 ** (-0.4 * jupiter_mag_v))
    l_jupiter_iso_w = 4.0 * math.pi * (jupiter_dist_m**2) * f_jupiter_w_m2

    # Radiated optical energy [J]
    e_opt_j = l_jupiter_iso_w * integrated_rel_sec
    e_opt_gj = e_opt_j / JOULES_PER_GIGAJOULE
    e_opt_kt = max(e_opt_j / JOULES_PER_KILOTON_TNT, 1e-6)

    # Brown et al. (2002) empirical luminous efficiency (clamped to realistic range)
    eta = max(0.02, min(0.20, 0.12 * (e_opt_kt**0.115)))

    e_kin_j = e_opt_j / eta
    e_kin_gj = e_kin_j / JOULES_PER_GIGAJOULE
    e_kin_kt = e_kin_j / JOULES_PER_KILOTON_TNT

    v_m_s = impact_velocity_km_s * 1000.0
    mass_kg = (2.0 * e_kin_j) / (v_m_s**2)
    diameter_m = ((6.0 * mass_kg) / (math.pi * impactor_density_kg_m3)) ** (1.0 / 3.0)

    return BolidePhysics(
        peak_apparent_mag=round(peak_mag, 2),
        optical_energy_gj=round(e_opt_gj, 2),
        kinetic_energy_gj=round(e_kin_gj, 1),
        kinetic_energy_kt_tnt=round(e_kin_kt, 3),
        impactor_diameter_m=round(diameter_m, 2),
        impactor_mass_kg=round(mass_kg, 1),
        planetographic_lat_deg=lat_deg,
        cm_offset_lon_deg=lon_deg,
        luminous_efficiency=round(eta, 4),
        assumed_velocity_km_s=impact_velocity_km_s,
        assumed_density_kg_m3=impactor_density_kg_m3,
    )


@dataclass(frozen=True)
class CaptureSensitivity:
    """Empirical per-capture detection limit derived directly from this video's real noise."""

    mag_limit_50: Optional[float]  # 50% completeness apparent magnitude limit (m_V)
    mag_limit_90: Optional[float]  # 90% completeness apparent magnitude limit (m_V)
    contrast_limit_50_pct: Optional[float]  # 50% completeness peak contrast vs local cloud (%)
    min_kinetic_energy_kt_50: Optional[float]  # Minimum detectable kinetic energy (kt TNT)
    min_impactor_diameter_m_50: Optional[float]  # Minimum detectable impactor diameter (m)
    trials_evaluated: int


def _interp_threshold(amps: np.ndarray, rates: np.ndarray, target_rate: float) -> Optional[float]:
    """Interpolate amplitude where recovery rate crosses target_rate (e.g. 0.5 or 0.9)."""
    if len(amps) == 0 or float(np.max(rates)) < target_rate:
        return None
    if float(rates[0]) >= target_rate:
        return float(amps[0])
    for i in range(1, len(amps)):
        if rates[i] >= target_rate:
            r0, r1 = float(rates[i - 1]), float(rates[i])
            if r1 <= r0:
                return float(amps[i])
            frac = (target_rate - r0) / (r1 - r0)
            return float(amps[i - 1] + frac * (amps[i] - amps[i - 1]))
    return None


def estimate_capture_sensitivity(
    residual_cube: np.ndarray,
    sigma_mf_map: np.ndarray,
    chunk_median: np.ndarray,
    limb_dist_map: np.ndarray,
    *,
    fps: float,
    jupiter_total_flux_adu: float,
    min_confirmed_snr: float = 6.0,
    min_aperture_snr: float = 4.5,
    psf_match_sigma_px: float = 1.4,
    temporal_match_sigma_frames: float = 1.5,
    aperture_radius_px: float = 3.0,
    min_limb_distance_px: float = 6.0,
    n_trials: int = 16,
    seed: int = 7,
) -> CaptureSensitivity:
    """Self-calibrate a capture's 50%/90% bolide detection limit directly on its real noise cube.

    Extracts small local spatio-temporal sub-cubes from interior positions of `residual_cube`
    (preserving real correlated atmospheric seeing noise & quantization), injects canonical
    0.55s PSF bolide templates across an amplitude ladder, and measures exact empirical recovery.
    """
    n_frames, h, w = residual_cube.shape
    interior = limb_dist_map >= min_limb_distance_px
    ys, xs = np.nonzero(interior)
    if len(ys) < 10 or n_frames < 21 or jupiter_total_flux_adu <= 1.0:
        return CaptureSensitivity(None, None, None, None, None, 0)

    rng = np.random.default_rng(seed)
    patch_r = 6  # 13x13 spatial sub-cube
    patch_sz = 2 * patch_r + 1
    t_len = min(25, n_frames)
    if t_len % 2 == 0:
        t_len -= 1
    t_half = t_len // 2

    # Build unit-peak canonical 0.55s seeing-blurred bolide template (T, 13, 13)
    yy, xx = np.mgrid[0:patch_sz, 0:patch_sz].astype(np.float32)
    psf_2d = np.exp(-((xx - patch_r) ** 2 + (yy - patch_r) ** 2) / (2.0 * 1.7**2)).astype(np.float32)
    t_rel = np.arange(t_len, dtype=np.float32) - (t_half - 3)
    rise = max(1.5, 0.08 * fps)
    decay = max(4.0, 0.25 * fps)
    lc_1d = np.where(t_rel >= 0, (1.0 - np.exp(-t_rel / rise)) * np.exp(-t_rel / decay), 0.0)
    if float(np.max(lc_1d)) > 0:
        lc_1d /= float(np.max(lc_1d))
    template_3d = lc_1d[:, None, None] * psf_2d[None, :, :]
    template_mf = gaussian_filter(
        template_3d, sigma=(temporal_match_sigma_frames, psf_match_sigma_px, psf_match_sigma_px)
    ).astype(np.float32)

    dist_sq = (xx - patch_r) ** 2 + (yy - patch_r) ** 2
    ap_mask = dist_sq <= aperture_radius_px**2
    ap_template_flux = float(np.sum(psf_2d[ap_mask]))  # peak aperture flux for unit peak amplitude

    # Sample `n_trials` real noise sub-cubes inside Jupiter's interior
    valid_pts = [
        idx
        for idx in range(len(ys))
        if patch_r <= ys[idx] < h - patch_r and patch_r <= xs[idx] < w - patch_r
    ]
    if not valid_pts:
        return CaptureSensitivity(None, None, None, None, None, 0)

    chosen = rng.choice(valid_pts, size=min(n_trials, len(valid_pts)), replace=False)
    real_mf_peaks = np.empty(len(chosen), dtype=np.float32)
    real_ap_sigmas = np.empty(len(chosen), dtype=np.float32)
    real_ap_bg = np.empty(len(chosen), dtype=np.float32)
    local_sigmas = np.empty(len(chosen), dtype=np.float32)
    local_disk_vals = np.empty(len(chosen), dtype=np.float32)

    t_peak_in_tpl = int(np.argmax(template_mf[:, patch_r, patch_r]))
    tpl_mf_peak_val = max(float(template_mf[t_peak_in_tpl, patch_r, patch_r]), 1e-6)

    for k, pt_i in enumerate(chosen):
        py, px = int(ys[pt_i]), int(xs[pt_i])
        tc = int(rng.integers(t_half, max(t_half + 1, n_frames - t_half)))
        sub = residual_cube[
            tc - t_half : tc + t_half + 1,
            py - patch_r : py + patch_r + 1,
            px - patch_r : px + patch_r + 1,
        ]
        # Linearity of Gaussian filter: mf(noise + A*tpl) == mf(noise) + A*mf(tpl)!
        sub_mf = gaussian_filter(
            sub, sigma=(temporal_match_sigma_frames, psf_match_sigma_px, psf_match_sigma_px)
        )
        real_mf_peaks[k] = float(sub_mf[t_peak_in_tpl, patch_r, patch_r])
        ap_series = np.sum(sub[:, ap_mask], axis=1)
        med_ap = float(np.median(ap_series))
        real_ap_bg[k] = float(ap_series[t_peak_in_tpl] - med_ap)
        real_ap_sigmas[k] = max(1.4826 * float(np.median(np.abs(ap_series - med_ap))), 1e-4)
        local_sigmas[k] = max(float(sigma_mf_map[py, px]), 1e-4)
        local_disk_vals[k] = max(float(chunk_median[py, px]), 1.0)

    med_sigma = float(np.median(local_sigmas))
    amps = np.geomspace(
        max(1.5 * med_sigma / tpl_mf_peak_val, 1e-3),
        max(35.0 * med_sigma / tpl_mf_peak_val, 1.0),
        20,
    )

    rates = np.empty(len(amps), dtype=np.float64)
    for ai, a in enumerate(amps):
        mf_snrs = (real_mf_peaks + a * tpl_mf_peak_val) / local_sigmas
        ap_snrs = (real_ap_bg + a * ap_template_flux) / real_ap_sigmas
        detected = (mf_snrs >= min_confirmed_snr) & (ap_snrs >= min_aperture_snr)
        rates[ai] = float(np.mean(detected))

    amp_50 = _interp_threshold(amps, rates, 0.50)
    amp_90 = _interp_threshold(amps, rates, 0.90)
    if amp_50 is None:
        return CaptureSensitivity(None, None, None, None, None, len(chosen))

    # Convert 50% and 90% peak amplitudes into physical magnitude, energy, and diameter
    lc_50 = (amp_50 * ap_template_flux) * lc_1d
    phys_50 = estimate_bolide_physics(
        lightcurve_adu=lc_50,
        start_idx=0,
        end_idx=len(lc_50) - 1,
        fps=fps,
        jupiter_total_flux_adu=jupiter_total_flux_adu,
        planet_dx=0.0,
        planet_dy=0.0,
        r_eq=1.0,
        r_pol=1.0,
    )
    mag_90 = None
    if amp_90 is not None:
        lc_90 = (amp_90 * ap_template_flux) * lc_1d
        phys_90 = estimate_bolide_physics(
            lightcurve_adu=lc_90,
            start_idx=0,
            end_idx=len(lc_90) - 1,
            fps=fps,
            jupiter_total_flux_adu=jupiter_total_flux_adu,
            planet_dx=0.0,
            planet_dy=0.0,
            r_eq=1.0,
            r_pol=1.0,
        )
        mag_90 = phys_90.peak_apparent_mag

    contrast_50 = round(100.0 * amp_50 / float(np.median(local_disk_vals)), 2)
    return CaptureSensitivity(
        mag_limit_50=phys_50.peak_apparent_mag,
        mag_limit_90=mag_90,
        contrast_limit_50_pct=contrast_50,
        min_kinetic_energy_kt_50=phys_50.kinetic_energy_kt_tnt,
        min_impactor_diameter_m_50=phys_50.impactor_diameter_m,
        trials_evaluated=len(chosen),
    )
