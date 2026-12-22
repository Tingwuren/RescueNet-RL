"""Score the calibrated models on the held-out measurements.

    python -m fidelity.validate          # writes fidelity/results/field.json

Every test reports the simulation error next to the *measurement ceiling*: how well
the calibration measurements themselves predict the held-out ones.  A model cannot
be expected to beat that, so the ratio of the two is the fair reading of "how close".
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from linksim import ENGINE_VERSION, links

from .common import PROTOCOL, bootstrap, hf_predict, ks_distance, rmse, split

OUT = Path(__file__).with_name("results") / "field.json"
QUANTILES = (10, 50, 90)


def r3(value):
    return round(float(value), 3)


def binned(x, edges, *series, minimum=8):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() >= minimum:
            rows.append({"x": r3((lo + hi) / 2), "n": int(m.sum()),
                         **{name: [r3(v) for v in np.percentile(values[m], QUANTILES)] for name, values in series}})
    return rows


def quantile_curve(measured, simulated):
    q = np.arange(1, 100, 2)
    return {"q": q.tolist(), "measured": [r3(v) for v in np.percentile(measured, q)],
            "simulated": [r3(v) for v in np.percentile(simulated, q)]}


def judge(key, metrics, **extra):
    spec = PROTOCOL["tests"][key]
    checks = [{"metric": name, "value": metrics[name], "limit": limit, "passed": bool(abs(metrics[name]) <= limit)}
              for name, limit in spec["criteria"].items()]
    return {"key": key, "label": spec["label"], "mode": spec["mode"], "unit": spec["unit"], "calibration": spec["calibration"],
            "test": spec["test"], "basis": spec["basis"], "metrics": metrics, "checks": checks,
            "passed": all(c["passed"] for c in checks), **extra}


def cellular_coverage():
    cal, test = split("cellular_coverage")

    def predict(d):
        return links.cellular_rsrp(d["d2d_m"], 3.55, 25.0, np.maximum(d["ue_agl_m"], 1.5), d["re_power_dbm"])

    measured, predicted = test["rsrp_dbm"], predict(test)
    error = predicted - measured
    simulated = predicted + np.random.default_rng(11).normal(0, links.calibration()["cellular"]["sigma_db"], len(predicted))
    edges = np.geomspace(10, 1500, 13)
    centres = np.log(edges[:-1] * edges[1:]) / 2
    medians = [np.median(cal["rsrp_dbm"][(cal["d2d_m"] >= a) & (cal["d2d_m"] < b)]) if ((cal["d2d_m"] >= a) & (cal["d2d_m"] < b)).any()
               else np.nan for a, b in zip(edges[:-1], edges[1:])]
    known = np.isfinite(medians)
    ceiling = rmse(np.interp(np.log(test["d2d_m"]), centres[known], np.array(medians)[known]) - measured)
    dq = [float(a - b) for a, b in zip(np.percentile(simulated, QUANTILES), np.percentile(measured, QUANTILES))]
    raw = links.cellular_rsrp(test["d2d_m"], 3.55, 25.0, np.maximum(test["ue_agl_m"], 1.5), test["re_power_dbm"],
                              params={"offset_db": 0.0, "slope_db": 0.0}) - measured
    metrics = {"bias_db": r3(error.mean()), "rmse_db": r3(rmse(error)), "quantile_error_db": r3(max(dq, key=abs)),
               "ceiling_ratio": r3(rmse(error) / ceiling)}
    return judge("cellular_coverage", metrics, n=len(error), groups=int(len(np.unique(test["block"]))), ceiling=r3(ceiling),
                 interval={"rmse_db": bootstrap(test["block"], lambda i: rmse(error[i])), "bias_db": bootstrap(test["block"], lambda i: error[i].mean())},
                 uncalibrated={"bias_db": r3(raw.mean()), "rmse_db": r3(rmse(raw))}, ks=r3(ks_distance(simulated, measured)),
                 chart={"kind": "band", "x": "水平距离 / m", "y": "RSRP / dBm", "log": True,
                        "rows": binned(test["d2d_m"], edges, ("measured", measured), ("simulated", simulated))},
                 quantiles=quantile_curve(measured, simulated))


def cellular_adaptation():
    cal, test = split("cellular_adaptation")
    levels = np.arange(1, 16)
    se_measured = links.SE_TABLE[np.clip(test["cqi"].astype(int), 1, 15) - 1]
    se_predicted = links.spectral_efficiency(test["sinr_db"])
    cqi_predicted = np.interp(se_predicted, links.SE_TABLE, levels)
    edges = np.arange(3, 31, 3.0)
    centres = (edges[:-1] + edges[1:]) / 2
    means = np.array([cal["cqi"][(cal["sinr_db"] >= a) & (cal["sinr_db"] < b)].mean() if ((cal["sinr_db"] >= a) & (cal["sinr_db"] < b)).sum() > 5
                      else np.nan for a, b in zip(edges[:-1], edges[1:])])
    known = np.isfinite(means)
    mae = float(np.abs(cqi_predicted - test["cqi"]).mean())
    ceiling = float(np.abs(np.interp(test["sinr_db"], centres[known], means[known]) - test["cqi"]).mean())
    metrics = {"bias_percent": r3(100 * (se_predicted.mean() / se_measured.mean() - 1)), "mae_cqi": r3(mae), "ceiling_ratio": r3(mae / ceiling)}
    return judge("cellular_adaptation", metrics, n=len(se_measured), groups=3, ceiling=r3(ceiling),
                 interval={"mae_cqi": bootstrap(test["test"] * 10 + (test["device"] == "S25"), lambda i: np.abs(cqi_predicted[i] - test["cqi"][i]).mean())},
                 chart={"kind": "band", "x": "SINR / dB", "y": "CQI", "rows": binned(test["sinr_db"], edges, ("measured", test["cqi"]), ("simulated", cqi_predicted))},
                 quantiles=quantile_curve(test["cqi"], cqi_predicted))


def _latency(key, column, simulate, groups):
    cal, test = split(key)
    measured, simulated = test[column], simulate(np.random.default_rng(23), 20000)
    p = {q: 100 * (np.percentile(simulated, q) / np.percentile(measured, q) - 1) for q in (50, 90)}
    distance = ks_distance(simulated, measured)
    metrics = {"p50_percent": r3(p[50]), "p90_percent": r3(p[90]), "ks": r3(distance)}
    group = test[groups]
    group = np.unique(group, return_inverse=True)[1]
    return judge(key, metrics, n=len(measured), groups=int(len(np.unique(group))), ceiling=r3(ks_distance(cal[column], measured)),
                 interval={"ks": bootstrap(group, lambda i: ks_distance(simulated, measured[i]), rounds=200)},
                 values={"measured": [r3(v) for v in np.percentile(measured, (50, 90))], "simulated": [r3(v) for v in np.percentile(simulated, (50, 90))]},
                 chart={"kind": "cdf", "x": "往返时延 / ms", "y": "累计概率"}, quantiles=quantile_curve(measured, simulated))


def cellular_latency():
    return _latency("cellular_latency", "rtt_ms", links.cellular_rtt, "scene")


def satellite_latency():
    return _latency("satellite_latency", "rtt_ms", links.leo_rtt, "probe")


def wifi_signal():
    cal, test = split("wifi_signal")
    predicted, measured = links.wifi_rssi(test["dist_m"]), test["rssi_dbm"]
    error = predicted - measured
    simulated = predicted + np.random.default_rng(13).normal(0, links.calibration()["wifi"]["sigma_db"], len(error))
    edges = np.arange(0.5, 21.6, 1.5)
    centres = (edges[:-1] + edges[1:]) / 2
    medians = np.array([np.median(cal["rssi_dbm"][(cal["dist_m"] >= a) & (cal["dist_m"] < b)]) if ((cal["dist_m"] >= a) & (cal["dist_m"] < b)).any()
                        else np.nan for a, b in zip(edges[:-1], edges[1:])])
    known = np.isfinite(medians)
    ceiling = rmse(np.interp(test["dist_m"], centres[known], medians[known]) - measured)
    metrics = {"bias_db": r3(error.mean()), "rmse_db": r3(rmse(error)), "ceiling_ratio": r3(rmse(error) / ceiling)}
    return judge("wifi_signal", metrics, n=len(error), groups=int(len(np.unique(np.round(test["dist_m"])))), ceiling=r3(ceiling),
                 interval={"rmse_db": bootstrap(np.round(test["dist_m"]), lambda i: rmse(error[i]))},
                 chart={"kind": "band", "x": "距离 / m", "y": "RSSI / dBm", "rows": binned(test["dist_m"], edges, ("measured", measured), ("simulated", simulated))},
                 quantiles=quantile_curve(measured, simulated))


def shortwave_snr():
    cal, test = split("shortwave_snr")
    predicted, measured = hf_predict(test), test["p50"]
    error = predicted - measured
    region = np.where(test["region"] == "europe", "欧洲 12 月", np.where(test["window"] == "cal", "日本 11 月", "日本 12 月"))
    seen = {(b, h, d): v for b, h, d, v in zip(cal["band_mhz"], cal["utc_hour"], cal["dist_km"], cal["p50"])}
    europe = np.flatnonzero(test["region"] == "europe")
    persisted = np.array([seen.get((test["band_mhz"][i], test["utc_hour"][i], test["dist_km"][i]), np.nan) for i in europe])
    ok = np.isfinite(persisted)
    cells = test["utc_hour"] * 10 + test["band_mhz"] + 1000 * (test["region"] == "japan")
    hours = []
    for band in (3, 7):
        for name in np.unique(region):
            for hour in range(24):
                m = (test["band_mhz"] == band) & (region == name) & (test["utc_hour"] == hour)
                if m.sum() >= 3:
                    hours.append({"band": int(band), "region": str(name), "x": hour, "measured": r3(np.median(measured[m])), "simulated": r3(np.median(predicted[m]))})
    return judge("shortwave_snr", {"bias_db": r3(error.mean()), "rmse_db": r3(rmse(error))}, n=len(error), groups=int(test["n"].sum()),
                 ceiling=r3(rmse(persisted[ok] - measured[europe][ok])), interval={"rmse_db": bootstrap(cells, lambda i: rmse(error[i]))},
                 by_region={str(name): {"n": int((region == name).sum()), "bias_db": r3(error[region == name].mean()), "rmse_db": r3(rmse(error[region == name]))}
                            for name in np.unique(region)},
                 chart={"kind": "hours", "x": "协调世界时 / h", "y": "归一化信噪比 / dB", "rows": hours}, quantiles=quantile_curve(measured, predicted))


TESTS = (cellular_coverage, cellular_adaptation, cellular_latency, wifi_signal, satellite_latency, shortwave_snr)


def main():
    results = [test() for test in TESTS]
    payload = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "engine": ENGINE_VERSION, "protocol_version": PROTOCOL["version"], "tests": results}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for r in results:
        print(("PASS" if r["passed"] else "FAIL"), r["key"], f"n={r['n']}", r["metrics"], "ceiling", r["ceiling"], r["interval"], r.get("by_region", ""))
    return payload


if __name__ == "__main__":
    main()
