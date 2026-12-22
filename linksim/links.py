"""Calibrated link predictors.

These are the functions the twin engine calls at run time *and* the functions
``fidelity/validate.py`` scores against held-out measurements, so a passing test
says something about the running system rather than about a separate script.
Constants come from ``calibration.json``; the defaults below are the uncalibrated
values from the cited standards.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import propagation as pr

CALIBRATION_PATH = Path(__file__).with_name("calibration.json")

DEFAULTS = {
    # correction to the 3GPP LOS formula: offset + slope * log10(d3d / 300 m)
    "cellular": {"offset_db": 0.0, "slope_db": 0.0, "sigma_db": 4.0},
    # SE = alpha * log2(1 + 10^((SINR + gain)/10)), 3GPP TR 36.942 Annex A
    "adaptation": {"alpha": 0.6, "gain_db": 0.0, "sigma_se": 0.5},
    # RTT = base + U(0, sr_period) + HARQ
    "cellular_rtt": {"base_ms": 8.0, "sr_period_ms": 20.0, "harq_probability": 0.1, "harq_ms": 8.0},
    "wifi": {"p1m_dbm": -20.0, "exponent": 2.0, "sigma_db": 4.0},
    # RTT = propagation + fixed + queueing, plus a detour when the gateway is remote (inter-satellite links)
    "leo_rtt": {"fixed_ms": 6.0, "queue_ms": 6.0, "remote_fraction": 0.1, "remote_ms": 30.0},
    "hf": {"constant_db": -20.0, "fof2_scale": 12.0, "tau_day_h": 0.5, "tau_night_h": 5.0, "fof2_floor": 4.0,
           "scatter_db": -57.0, "absorption_scale": 0.5, "sigma_db": 8.0},
}

SE_TABLE = np.array([0.1523, 0.3770, 0.8770, 1.4766, 1.9141, 2.4063, 2.7305, 3.3223, 3.9023, 4.5234, 5.1152,
                     5.5547, 6.2266, 6.9141, 7.4063])  # TS 38.214 Table 5.2.2.1-3 (256QAM)
SE_MAX = float(SE_TABLE[-1])


@lru_cache(maxsize=1)
def calibration() -> dict:
    merged = {k: dict(v) for k, v in DEFAULTS.items()}
    if CALIBRATION_PATH.exists():
        for key, values in json.loads(CALIBRATION_PATH.read_text(encoding="utf-8")).get("parameters", {}).items():
            merged.setdefault(key, {}).update(values)
    return merged


def _params(group, override):
    return {**calibration()[group], **(override or {})}


# -- cellular ---------------------------------------------------------------

def cellular_path_loss(d2d, fc, h_bs, h_ut, los=True, params=None):
    """3GPP path loss (ground or aerial terminal) with the measured correction."""
    p = _params("cellular", params)
    d2d, h_bs, h_ut = np.broadcast_arrays(np.asarray(d2d, float), np.asarray(h_bs, float), np.asarray(h_ut, float))
    loss_los, loss_nlos = pr.aerial_ue_path_loss(d2d, fc, h_bs, h_ut)
    d3d = np.maximum(np.hypot(d2d, h_bs - h_ut), 10.0)
    correction = p["offset_db"] + p["slope_db"] * np.log10(d3d / 300.0)
    return np.where(los, loss_los, loss_nlos) - correction


def cellular_rsrp(d2d, fc, h_bs, h_ut, re_power_dbm, los=True, params=None):
    return re_power_dbm - cellular_path_loss(d2d, fc, h_bs, h_ut, los, params)


def spectral_efficiency(sinr_db, params=None):
    """Achievable downlink spectral efficiency per layer in bit/s/Hz."""
    p = _params("adaptation", params)
    se = p["alpha"] * np.log2(1 + 10 ** ((np.asarray(sinr_db, float) + p["gain_db"]) / 10))
    return np.where(np.asarray(sinr_db, float) < -8.0, 0.0, np.minimum(se, SE_MAX))


def cellular_rtt(rng, size, params=None):
    p = _params("cellular_rtt", params)
    retransmissions = rng.geometric(1 - min(p["harq_probability"], 0.9), size) - 1
    return p["base_ms"] + rng.uniform(0, p["sr_period_ms"], size) + retransmissions * p["harq_ms"]


# -- Wi-Fi ------------------------------------------------------------------

def wifi_rssi(distance_m, params=None):
    p = _params("wifi", params)
    return p["p1m_dbm"] - 10 * p["exponent"] * np.log10(np.maximum(np.asarray(distance_m, float), 1.0))


def wifi_path_loss(distance_m, fc, los=True, params=None):
    """Measured exponent close in, 3GPP street-canyon loss beyond the surveyed 20 m."""
    p = _params("wifi", params)
    d = np.maximum(np.asarray(distance_m, float), 1.0)
    near = pr.fspl(1.0, fc) + 10 * p["exponent"] * np.log10(np.minimum(d, 20.0))
    far_los, far_nlos = pr.umi_path_loss(d, fc, 6.0, 1.5)
    ref_los, _ = pr.umi_path_loss(20.0, fc, 6.0, 1.5)
    return np.where(np.asarray(los), near + np.maximum(far_los - ref_los, 0), np.maximum(near, far_nlos))


# -- LEO satellite ----------------------------------------------------------

def leo_rtt(rng, size, params=None, altitude_km=550.0, min_elevation=25.0):
    p = _params("leo_rtt", params)
    # satellites are uniform over the visible cap, so low elevations are more likely
    up, down = (np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(min_elevation)), 1.0, size))) for _ in range(2))
    propagation = 2 * (pr.slant_range(altitude_km, up) + pr.slant_range(altitude_km, down)) / 299.792458
    detour = (rng.random(size) < p["remote_fraction"]) * p["remote_ms"] * rng.uniform(0.6, 1.4, size)
    return propagation + p["fixed_ms"] + rng.exponential(p["queue_ms"], size) + detour


# -- HF skywave -------------------------------------------------------------

_STEP_H = 1 / 6


def critical_frequency(utc_hour, lat, lon, day_of_year, params=None):
    """foF2 from a production/recombination balance driven by the solar zenith angle."""
    p = _params("hf", params)
    t = np.arange(0, 72, _STEP_H)
    production = np.sqrt(np.maximum(np.cos(np.radians(pr.solar_zenith_deg(lat, lon, day_of_year, t % 24))), 0))
    density = np.zeros_like(t)
    for i in range(1, len(t)):
        gap = production[i] - density[i - 1]
        density[i] = density[i - 1] + gap * _STEP_H / (p["tau_day_h"] if gap > 0 else p["tau_night_h"])
    last_day = np.sqrt(p["fof2_floor"] ** 2 + p["fof2_scale"] ** 2 * density[-144:])
    return np.interp(np.asarray(utc_hour, float) % 24, np.arange(144) * _STEP_H, last_day, period=24)


def hf_snr(freq_mhz, distance_km, utc_hour, lat, lon, day_of_year, params=None, virtual_height_km=300.0):
    """Median SNR in 2.5 kHz for 0 dBm transmit power."""
    p = _params("hf", params)
    f, d = np.asarray(freq_mhz, float), np.asarray(distance_km, float)
    zenith = pr.solar_zenith_deg(lat, lon, day_of_year, utc_hour)
    muf = critical_frequency(utc_hour, lat, lon, day_of_year, params) * np.sqrt(1 + (d / 2 / virtual_height_km) ** 2)
    above_muf = np.where(f > muf, np.minimum(36 * np.sqrt(np.maximum(f / muf - 1, 0)), 62), 0)  # P.533 eq. for F2
    absorption = pr.skywave_absorption(f, d, zenith, virtual_height_km=virtual_height_km)
    spreading = 32.45 + 20 * np.log10(f) + 20 * np.log10(2 * np.hypot(d / 2, virtual_height_km))
    sky = p["constant_db"] - spreading - p["absorption_scale"] * absorption - above_muf - pr.skywave_noise_dbm(f)
    return 10 * np.log10(10 ** (sky / 10) + 10 ** (p["scatter_db"] / 10))


# STANAG 4539 / MIL-STD-188-110 single-tone modes in a 3 kHz channel: required SNR (3 kHz, BER 1e-5, ITU poor) and kbit/s
HF_MODES = [(-1.0, 0.075), (3.0, 0.15), (5.0, 0.3), (7.0, 0.6), (10.0, 1.2), (14.0, 2.4), (19.0, 3.2), (23.0, 4.8), (27.0, 6.4), (31.0, 8.0), (33.0, 9.6)]


def hf_rate_kbps(snr_db):
    snr = np.asarray(snr_db, float)
    rate = np.zeros_like(snr)
    for threshold, kbps in HF_MODES:
        rate = np.where(snr >= threshold, kbps, rate)
    return rate
