"""Fit the engine constants on the calibration split and write linksim/calibration.json.

    python -m fidelity.calibrate

This module never touches the held-out split.
"""

from __future__ import annotations

import json
import time

import numpy as np

from linksim import links

from .common import fit, hf_predict, rmse, split

Q = np.arange(2, 99, 4)


def cellular():
    d, _ = split("cellular_coverage")
    height = np.maximum(d["ue_agl_m"], 1.5)
    base = links.cellular_rsrp(d["d2d_m"], 3.55, 25.0, height, d["re_power_dbm"], params={"offset_db": 0.0, "slope_db": 0.0})
    d3d = np.maximum(np.hypot(d["d2d_m"], 25.0 - height), 10.0)
    design = np.c_[np.ones(len(base)), np.log10(d3d / 300.0)]
    (offset, slope), *_ = np.linalg.lstsq(design, d["rsrp_dbm"] - base, rcond=None)
    residual = base + design @ [offset, slope] - d["rsrp_dbm"]
    return {"offset_db": offset, "slope_db": slope, "sigma_db": residual.std()}, {"n": len(base), "rmse_db": rmse(residual)}


def adaptation():
    d, _ = split("cellular_adaptation")
    measured = links.SE_TABLE[np.clip(d["cqi"].astype(int), 1, 15) - 1]

    def residual(p):
        return links.spectral_efficiency(d["sinr_db"], {"alpha": p[0], "gain_db": p[1]}) - measured

    x, _ = fit(residual, [0.5, 3.0], [0.3, 0.0], [0.85, 10.0])
    r = residual(x)
    return {"alpha": x[0], "gain_db": x[1], "sigma_se": r.std()}, {"n": len(r), "rmse_se": rmse(r)}


def _match_quantiles(simulate, measured, start, lower, upper):
    target = np.percentile(measured, Q)
    return fit(lambda p: (np.percentile(simulate(p), Q) - target) / np.median(measured) * 10, start, lower, upper)[0]


def cellular_rtt():
    d, _ = split("cellular_latency")
    keys = ("base_ms", "sr_period_ms", "harq_probability")
    x = _match_quantiles(lambda p: links.cellular_rtt(np.random.default_rng(1), 6000, dict(zip(keys, p))), d["rtt_ms"],
                         [9.0, 40.0, 0.1], [2.0, 5.0, 0.0], [30.0, 80.0, 0.5])
    return dict(zip(keys, x)), {"n": len(d["rtt_ms"])}


def wifi():
    d, _ = split("wifi_signal")
    design = np.c_[np.ones(len(d["dist_m"])), -10 * np.log10(np.maximum(d["dist_m"], 1.0))]
    (p1m, exponent), *_ = np.linalg.lstsq(design, d["rssi_dbm"], rcond=None)
    residual = design @ [p1m, exponent] - d["rssi_dbm"]
    return {"p1m_dbm": p1m, "exponent": exponent, "sigma_db": residual.std()}, {"n": len(residual), "rmse_db": rmse(residual)}


def leo_rtt():
    d, _ = split("satellite_latency")
    keys = ("fixed_ms", "queue_ms", "remote_fraction", "remote_ms")
    x = _match_quantiles(lambda p: links.leo_rtt(np.random.default_rng(1), 6000, dict(zip(keys, p))), d["rtt_ms"],
                         [5.0, 6.0, 0.12, 30.0], [0.0, 0.5, 0.0, 10.0], [15.0, 20.0, 0.4, 60.0])
    return dict(zip(keys, x)), {"n": len(d["rtt_ms"]), "probes": len(np.unique(d["probe"]))}


def hf():
    d, _ = split("shortwave_snr")
    keys = ("constant_db", "fof2_scale", "tau_day_h", "tau_night_h", "fof2_floor", "scatter_db", "absorption_scale")
    lower, upper = [-60, 2, 0.1, 0.3, 0, -80, 0], [20, 40, 4, 40, 9, -40, 2]
    fits = [fit(lambda p: hf_predict(d, dict(zip(keys, p))) - d["p50"], [-19, 12, 0.6, tau, floor, -55, 0.5], lower, upper, 40)
            for tau, floor in ((5, 3), (3, 4), (9, 2))]
    x, _ = min(fits, key=lambda item: item[1])
    params = dict(zip(keys, x))
    residual = hf_predict(d, params) - d["p50"]
    spread = float(np.median((d["p90"] - d["p10"]) / 2.563))
    return {**params, "sigma_db": spread}, {"n": len(residual), "spots": int(d["n"].sum()), "rmse_db": rmse(residual)}


def main():
    parameters, fits = {}, {}
    for name, routine in {"cellular": cellular, "adaptation": adaptation, "cellular_rtt": cellular_rtt,
                          "wifi": wifi, "leo_rtt": leo_rtt, "hf": hf}.items():
        values, info = routine()
        parameters[name] = {k: round(float(v), 4) for k, v in values.items()}
        fits[name] = {k: round(v, 4) if isinstance(v, float) else v for k, v in info.items()}
        print(name, parameters[name], fits[name])
    payload = {"generated": time.strftime("%Y-%m-%d"), "by": "python -m fidelity.calibrate", "split": "calibration only",
               "parameters": parameters, "calibration_fit": fits}
    links.CALIBRATION_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    links.calibration.cache_clear()


if __name__ == "__main__":
    main()
