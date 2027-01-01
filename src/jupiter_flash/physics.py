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
