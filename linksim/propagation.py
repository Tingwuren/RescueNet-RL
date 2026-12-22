"""Propagation models.

Units: metres, GHz, dB, unless the name says otherwise.  Every function accepts
scalars or NumPy arrays.  Formulas follow the cited recommendation without
tuning; anything fitted to measurements is passed in by the caller.
"""

from __future__ import annotations

import numpy as np

C = 299_792_458.0

__all__ = [
    "fspl", "uma_path_loss", "umi_path_loss", "rma_path_loss", "uma_los_probability",
    "umi_los_probability", "rma_los_probability", "aerial_ue_path_loss", "aerial_ue_los_probability",
    "air_to_ground_los_probability", "air_to_ground_path_loss", "log_distance_path_loss",
    "sector_antenna_gain", "rain_specific_attenuation", "rain_attenuation", "slant_range",
    "skywave_loss", "skywave_absorption", "skywave_noise_dbm", "solar_zenith_deg", "thermal_noise_dbm",
]


def _a(value):
    return np.asarray(value, dtype=float)


def fspl(distance_m, fc_ghz):
    """Free-space path loss."""
    return 32.45 + 20 * np.log10(np.maximum(_a(distance_m), 1.0)) + 20 * np.log10(_a(fc_ghz))


def thermal_noise_dbm(bandwidth_hz, noise_figure_db=0.0):
    return -174.0 + 10 * np.log10(_a(bandwidth_hz)) + noise_figure_db


# --------------------------------------------------------------------------
# Terrestrial cellular, 3GPP TR 38.901 Table 7.4.1-1 / 7.4.2-1 (0.5-100 GHz)
# --------------------------------------------------------------------------

def _dual_slope(d2d, d3d, fc, h_bs, h_ut, a, b, c, breakpoint_gain, h_e=1.0):
    d_bp = 4 * np.maximum(h_bs - h_e, 0.5) * np.maximum(h_ut - h_e, 0.5) * fc * 1e9 / C
    near = a + b * np.log10(d3d) + 20 * np.log10(fc)
    far = a + 40 * np.log10(d3d) + 20 * np.log10(fc) - breakpoint_gain * np.log10(d_bp**2 + (h_bs - h_ut) ** 2)
    return np.where(d2d <= d_bp, near, far)


def uma_path_loss(d2d, fc, h_bs=25.0, h_ut=1.5):
    """Urban macro.  Returns ``(los_db, nlos_db)``; shadowing sigma is 4 / 6 dB."""
    d2d, fc, h_bs, h_ut = _a(d2d), _a(fc), _a(h_bs), _a(h_ut)
    d3d = np.maximum(np.hypot(d2d, h_bs - h_ut), 1.0)
    los = _dual_slope(d2d, d3d, fc, h_bs, h_ut, 28.0, 22.0, None, 9.0)
    nlos = 13.54 + 39.08 * np.log10(d3d) + 20 * np.log10(fc) - 0.6 * (h_ut - 1.5)
    return los, np.maximum(los, nlos)


def umi_path_loss(d2d, fc, h_bs=10.0, h_ut=1.5):
    """Urban micro street canyon.  Shadowing sigma is 4 / 7.82 dB."""
    d2d, fc, h_bs, h_ut = _a(d2d), _a(fc), _a(h_bs), _a(h_ut)
    d3d = np.maximum(np.hypot(d2d, h_bs - h_ut), 1.0)
    los = _dual_slope(d2d, d3d, fc, h_bs, h_ut, 32.4, 21.0, None, 9.5)
    nlos = 35.3 * np.log10(d3d) + 22.4 + 21.3 * np.log10(fc) - 0.3 * (h_ut - 1.5)
    return los, np.maximum(los, nlos)


def rma_path_loss(d2d, fc, h_bs=35.0, h_ut=1.5, building_h=5.0, street_w=20.0):
    """Rural macro.  Shadowing sigma is 4-6 / 8 dB."""
    d2d, fc, h_bs, h_ut = _a(d2d), _a(fc), _a(h_bs), _a(h_ut)
    d3d = np.maximum(np.hypot(d2d, h_bs - h_ut), 1.0)
    d_bp = np.maximum(2 * np.pi * h_bs * h_ut * fc * 1e9 / C, 10.0)

    def pl1(d):
        return (20 * np.log10(40 * np.pi * d * fc / 3) + min(0.03 * building_h**1.72, 10) * np.log10(d)
                - min(0.044 * building_h**1.72, 14.77) + 0.002 * np.log10(building_h) * d)

    los = np.where(d2d <= d_bp, pl1(d3d), pl1(d_bp) + 40 * np.log10(np.maximum(d3d / d_bp, 1e-6)))
    nlos = (161.04 - 7.1 * np.log10(street_w) + 7.5 * np.log10(building_h)
            - (24.37 - 3.7 * (building_h / h_bs) ** 2) * np.log10(h_bs)
            + (43.42 - 3.1 * np.log10(h_bs)) * (np.log10(d3d) - 3) + 20 * np.log10(fc)
            - (3.2 * np.log10(11.75 * np.maximum(h_ut, 0.5)) ** 2 - 4.97))
    return los, np.maximum(los, nlos)


def uma_los_probability(d2d, h_ut=1.5):
    d = np.maximum(_a(d2d), 1e-3)
    c = np.where(_a(h_ut) <= 13, 0.0, (np.clip(_a(h_ut) - 13, 0, 10) / 10) ** 1.5)
    p = (18 / d + np.exp(-d / 63) * (1 - 18 / d)) * (1 + c * 1.25 * (d / 100) ** 3 * np.exp(-d / 150))
    return np.where(d <= 18, 1.0, np.clip(p, 0, 1))


def umi_los_probability(d2d):
    d = np.maximum(_a(d2d), 1e-3)
    return np.where(d <= 18, 1.0, np.clip(18 / d + np.exp(-d / 36) * (1 - 18 / d), 0, 1))


def rma_los_probability(d2d):
    d = _a(d2d)
    return np.where(d <= 10, 1.0, np.exp(-(d - 10) / 1000))


# --------------------------------------------------------------------------
# Aerial terminals under a ground macro cell, 3GPP TR 36.777 Table B-1/B-2
# --------------------------------------------------------------------------

def aerial_ue_los_probability(d2d, h_ut):
    d, h = np.maximum(_a(d2d), 1e-3), np.maximum(_a(h_ut), 1.0)
    log_h = np.log10(np.clip(h, 22.5, 300))
    p1 = 4300 * log_h - 3800
    d1 = np.maximum(460 * log_h - 700, 18)
    mid = np.where(d <= d1, 1.0, d1 / d + np.exp(-d / p1) * (1 - d1 / d))
    return np.where(h > 100, 1.0, np.where(h > 22.5, np.clip(mid, 0, 1), uma_los_probability(d, h)))


def aerial_ue_path_loss(d2d, fc, h_bs, h_ut):
    """UMa-AV for terminals above 22.5 m, plain UMa below."""
    d2d, fc, h_bs, h_ut = np.broadcast_arrays(_a(d2d), _a(fc), _a(h_bs), _a(h_ut))
    d3d = np.maximum(np.hypot(d2d, h_bs - h_ut), 1.0)
    los_g, nlos_g = uma_path_loss(d2d, fc, h_bs, h_ut)
    los_a = 28.0 + 22 * np.log10(d3d) + 20 * np.log10(fc)
    h = np.clip(h_ut, 22.5, 100)
    nlos_a = -17.5 + (46 - 7 * np.log10(h)) * np.log10(d3d) + 20 * np.log10(40 * np.pi * fc / 3)
    high = h_ut > 22.5
    return np.where(high, los_a, los_g), np.where(high, np.maximum(los_a, nlos_a), nlos_g)


# --------------------------------------------------------------------------
# Aerial base station to ground, Al-Hourani et al., IEEE WCL 2014
# --------------------------------------------------------------------------

A2G = {"suburban": (4.88, 0.43, 0.1, 21.0), "urban": (9.61, 0.16, 1.0, 20.0), "dense": (12.08, 0.11, 1.6, 23.0)}


def air_to_ground_los_probability(d2d, height, environment="urban"):
    a, b, _, _ = A2G[environment]
    theta = np.degrees(np.arctan2(_a(height), np.maximum(_a(d2d), 0.1)))
    return 1 / (1 + a * np.exp(-b * (theta - a)))


def air_to_ground_path_loss(d2d, height, fc, environment="urban"):
    _, _, eta_los, eta_nlos = A2G[environment]
    base = fspl(np.hypot(_a(d2d), _a(height)), fc)
    return base + eta_los, base + eta_nlos


def log_distance_path_loss(distance_m, fc, exponent, reference_m=1.0):
    d = np.maximum(_a(distance_m), reference_m)
    return fspl(reference_m, fc) + 10 * exponent * np.log10(d / reference_m)


def sector_antenna_gain(azimuth_off_deg, zenith_off_deg, max_gain_dbi, hpbw_h=65.0, hpbw_v=65.0, floor_db=30.0):
    """Sector pattern from TR 38.901 Table 7.3-1 with configurable beamwidths."""
    az = (_a(azimuth_off_deg) + 180) % 360 - 180
    horizontal = np.minimum(12 * (az / hpbw_h) ** 2, floor_db)
    vertical = np.minimum(12 * (_a(zenith_off_deg) / hpbw_v) ** 2, floor_db)
    return max_gain_dbi - np.minimum(horizontal + vertical, floor_db)


# --------------------------------------------------------------------------
# Satellite: ITU-R P.838-3 rain coefficients, P.618 style effective path
# --------------------------------------------------------------------------

def _circular(rows):
    """Combine the horizontal and vertical P.838-3 coefficients for circular polarisation."""
    out = []
    for fc, kh, kv, ah, av in rows:
        k = (kh + kv) / 2
        out.append((fc, k, (kh * ah + kv * av) / (2 * k)))
    return np.array(out)


_RAIN = _circular([  # GHz, k_H, k_V, alpha_H, alpha_V
    (10, 0.01217, 0.01129, 1.2571, 1.2156), (12, 0.02386, 0.02455, 1.1825, 1.1216),
    (14, 0.03738, 0.04126, 1.1396, 1.0646), (18, 0.07078, 0.07708, 1.0818, 1.0025),
    (20, 0.09164, 0.09611, 1.0568, 0.9847), (25, 0.1571, 0.1533, 0.9991, 0.9491),
    (30, 0.2403, 0.2291, 0.9485, 0.9129), (40, 0.4431, 0.4274, 0.8673, 0.8421)])


def rain_specific_attenuation(rain_mm_h, fc_ghz):
    k = np.exp(np.interp(np.log(fc_ghz), np.log(_RAIN[:, 0]), np.log(_RAIN[:, 1])))
    alpha = np.interp(np.log(fc_ghz), np.log(_RAIN[:, 0]), _RAIN[:, 2])
    return k * np.power(np.maximum(_a(rain_mm_h), 0.0), alpha)


def rain_attenuation(rain_mm_h, fc_ghz, elevation_deg, rain_height_km=4.0):
    """Slant-path rain attenuation with the P.618 horizontal reduction factor."""
    rate = _a(rain_mm_h)
    elevation = np.radians(np.clip(_a(elevation_deg), 5, 90))
    slant = rain_height_km / np.sin(elevation)
    ground = slant * np.cos(elevation)
    gamma = rain_specific_attenuation(rate, fc_ghz)
    reduction = 1 / (1 + 0.78 * np.sqrt(np.maximum(ground * gamma, 0) / fc_ghz) - 0.38 * (1 - np.exp(-2 * ground)))
    return gamma * slant * np.clip(reduction, 0.05, 2.5)


def slant_range(altitude_km, elevation_deg):
    """Ground-to-satellite distance in km."""
    re = 6371.0
    s = np.sin(np.radians(_a(elevation_deg)))
    return np.sqrt((re * s) ** 2 + altitude_km**2 + 2 * re * altitude_km) - re * s


# --------------------------------------------------------------------------
# HF skywave, structure of ITU-R P.533 with P.372 noise
# --------------------------------------------------------------------------

def solar_zenith_deg(lat_deg, lon_deg, day_of_year, utc_hour):
    decl = np.radians(-23.44 * np.cos(2 * np.pi * (_a(day_of_year) + 10) / 365.25))
    hour_angle = np.radians(15 * (_a(utc_hour) - 12) + _a(lon_deg))
    lat = np.radians(_a(lat_deg))
    cos_z = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    return np.degrees(np.arccos(np.clip(cos_z, -1, 1)))


def _hop_geometry(distance_km, virtual_height_km):
    half = np.maximum(_a(distance_km), 1.0) / 2
    path = 2 * np.hypot(half, virtual_height_km)
    # incidence angle at 100 km, where most of the absorption happens
    incidence = np.arctan2(half, virtual_height_km)
    return path, incidence


def skywave_absorption(freq_mhz, distance_km, zenith_deg, sunspot=80.0, virtual_height_km=300.0, gyro_mhz=1.2):
    """Non-deviative D-region absorption (Lucas and Haydon form)."""
    _, incidence = _hop_geometry(distance_km, virtual_height_km)
    chi = np.radians(np.minimum(0.881 * _a(zenith_deg), 90.0))
    daytime = np.maximum(np.cos(chi), 0.0) ** 1.3
    return 677.2 / np.cos(incidence) * (1 + 0.0037 * sunspot) * daytime / ((_a(freq_mhz) + gyro_mhz) ** 1.98 + 10.2)


def skywave_loss(freq_mhz, distance_km, zenith_deg, sunspot=80.0, virtual_height_km=300.0):
    path, _ = _hop_geometry(distance_km, virtual_height_km)
    spreading = 32.45 + 20 * np.log10(_a(freq_mhz)) + 20 * np.log10(path)
    return spreading + skywave_absorption(freq_mhz, distance_km, zenith_deg, sunspot, virtual_height_km)


def skywave_noise_dbm(freq_mhz, bandwidth_hz=2500.0, environment="residential"):
    """Median man-made noise, ITU-R P.372 Table 1."""
    c, d = {"city": (76.8, 27.7), "residential": (72.5, 27.7), "rural": (67.2, 27.7), "quiet": (53.6, 28.6)}[environment]
    return c - d * np.log10(_a(freq_mhz)) - 174.0 + 10 * np.log10(bandwidth_hz)
