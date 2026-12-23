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
    # RTT = base + U(0, sr_period) + HARQ; during a stall packets wait in the buffer until the link returns
    "cellular_rtt": {"base_ms": 8.0, "sr_period_ms": 20.0, "harq_probability": 0.1, "harq_ms": 8.0, "stall_share": 0.0, "stall_ms": 500.0},
    "wifi": {"p1m_dbm": -20.0, "exponent": 2.0, "sigma_db": 4.0},
    # RTT = propagation + fixed + queueing, plus a detour when the gateway is remote (inter-satellite links)
    "leo_rtt": {"fixed_ms": 6.0, "queue_ms": 6.0, "remote_fraction": 0.1, "remote_ms": 30.0},
    # rate = median * (SE / SE at 20 dB)^sensitivity * Weibull spread, zero during outages
    "cellular_rate": {"median_mbps": 60.0, "sensitivity": 1.0, "shape": 2.5, "outage_share": 0.0},
    "leo_rate": {"median_mbps": 150.0, "sensitivity": 0.0, "shape": 3.0, "outage_share": 0.0},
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


def _ordered(values, weights):
    """Support points and cumulative probability of a weighted mixture: the exact distribution, no random draws."""
    order = np.argsort(values, kind="stable")
    total = np.cumsum(weights[order])
    return values[order], (total - weights[order] / 2) / total[-1]


_EVEN = (np.arange(240) + 0.5) / 240


def cellular_rtt_law(params=None):
    """Distribution of the round trip.  Smooth in every parameter, so it can be fitted by gradient steps."""
    p = _params("cellular_rtt", params)
    again, stall = min(p["harq_probability"], 0.9), p["stall_share"]
    chance = again ** np.arange(8) * (1 - again)
    chance[-1] = again**7
    served = p["base_ms"] + p["sr_period_ms"] * _EVEN[None] + p["harq_ms"] * np.arange(8)[:, None]
    stalled = p["base_ms"] - p["stall_ms"] * np.log(1 - _EVEN)
    return _ordered(np.r_[served.ravel(), stalled], np.r_[np.repeat((1 - stall) * chance, len(_EVEN)), np.full(len(_EVEN), stall)] / len(_EVEN))


def _draw(law, rng, size):
    return np.interp(rng.random(size), law[1], law[0])


def cellular_rtt(rng, size, params=None):
    return _draw(cellular_rtt_law(params), rng, size)


# -- throughput of one saturated terminal in a shared network --------------------

def _rate(group, uniform, sinr_db, params):
    """Mbit/s.  ``uniform`` in (0, 1) picks the luck of the moment, so the same call gives medians and random draws."""
    p = _params(group, params)
    quality = 1.0 if sinr_db is None else np.maximum(spectral_efficiency(sinr_db), 0.05) / spectral_efficiency(20.0)
    spread = np.maximum((np.asarray(uniform, float) - p["outage_share"]) / max(1 - p["outage_share"], 1e-6), 0.0)
    return p["median_mbps"] * quality ** p["sensitivity"] * (-np.log(np.maximum(1 - spread, 1e-9)) / np.log(2)) ** (1 / p["shape"])


def cellular_rate(uniform, sinr_db, params=None):
    return _rate("cellular_rate", uniform, sinr_db, params)


def leo_rate(uniform, params=None):
    return _rate("leo_rate", uniform, None, params)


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

@lru_cache(maxsize=4)
def _leo_paths(altitude_km, min_elevation, n=3000):
    """Even cover of the four independent influences: both slant ranges, the queue, the length of a detour."""
    grid = (np.outer(np.arange(1, n + 1), 1 / np.array([1.16730398, 1.36257992, 1.59053627, 1.85662980])) + 0.5) % 1  # additive recurrence
    low = np.sin(np.radians(min_elevation))
    # satellites are uniform over the visible cap, so low elevations are more likely
    up, down = (np.degrees(np.arcsin(low + (1 - low) * grid[:, k])) for k in (0, 1))
    propagation = 2 * (pr.slant_range(altitude_km, up) + pr.slant_range(altitude_km, down)) / 299.792458
    return propagation, -np.log(1 - grid[:, 2]), 0.6 + 0.8 * grid[:, 3]


def leo_rtt_law(params=None, altitude_km=550.0, min_elevation=25.0):
    p = _params("leo_rtt", params)
    propagation, queue, stretch = _leo_paths(altitude_km, min_elevation)
    direct = propagation + p["fixed_ms"] + p["queue_ms"] * queue
    n, remote = len(direct), p["remote_fraction"]
    return _ordered(np.r_[direct, direct + p["remote_ms"] * stretch], np.r_[np.full(n, (1 - remote) / n), np.full(n, remote / n)])


def leo_rtt(rng, size, params=None, altitude_km=550.0, min_elevation=25.0):
    return _draw(leo_rtt_law(params, altitude_km, min_elevation), rng, size)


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
