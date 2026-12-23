"""Score the calibrated models on the held-out measurements.

    python -m fidelity.validate          # writes fidelity/results/field.json
    python -m fidelity.validate 3        # one round only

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

from . import site
from .common import PROTOCOL, bootstrap, fit, hf_predict, ks_distance, load, rmse, split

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
    spec = next(group[key] for group in (PROTOCOL["tests"], PROTOCOL["second_round"]["tests"], PROTOCOL["third_round"]["tests"]) if key in group)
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


# -- round two: on-site calibration, data not read in round one ----------------

SITE_CELL = ("base_ms", "sr_period_ms", "harq_probability", "harq_ms")
SITE_LEO = ("fixed_ms", "queue_ms", "remote_fraction", "remote_ms")


def _site_fit(simulate, keys, sample, start, lower, upper):
    """Fit one network from its own short calibration window."""
    q = np.arange(2, 99, 4)
    target, scale = np.percentile(sample, q), 10 / np.median(sample)
    x, _ = fit(lambda p: (np.percentile(simulate(np.random.default_rng(1), 4000, dict(zip(keys, p))), q) - target) * scale,
               start, lower, upper, 40)
    return dict(zip(keys, x))


def _fit_cell(sample):
    base = float(np.percentile(sample, 1))
    return _site_fit(links.cellular_rtt, SITE_CELL, sample, [base, 20.0, 0.15, 15.0], [1.0, 1.0, 0.0, 2.0], [80.0, 120.0, 0.7, 80.0])


def _fit_leo(sample):
    return _site_fit(links.leo_rtt, SITE_LEO, sample, [6.0, 8.0, 0.1, 30.0], [0.0, 0.5, 0.0, 5.0], [80.0, 60.0, 0.6, 120.0])


def _compare(simulated, measured):
    p50, p90 = (100 * (np.percentile(simulated, q) / np.percentile(measured, q) - 1) for q in (50, 90))
    return {"p50_percent": r3(p50), "p90_percent": r3(p90), "ks": r3(ks_distance(simulated, measured))}


def _rural(link, fitter, simulate):
    d = load("rtt_rural")
    m = d["link"] == link
    values = d["rtt_ms"][m][np.argsort(d["order"][m])]
    cut = len(values) // 5
    params = fitter(values[:cut])
    simulated, measured = simulate(np.random.default_rng(29), 20000, params), values[cut:]
    return {"name": link, "n": len(measured), "calibration_n": cut, "params": {k: r3(v) for k, v in params.items()},
            "metrics": _compare(simulated, measured), "ceiling": r3(ks_distance(values[:cut], measured)),
            "measured": [r3(v) for v in np.percentile(measured, (50, 90))], "simulated": [r3(v) for v in np.percentile(simulated, (50, 90))],
            "quantiles": quantile_curve(measured, simulated)}


def _worst(parts):
    return {k: max((p["metrics"][k] for p in parts), key=abs) for k in ("p50_percent", "p90_percent", "ks")}


def cellular_latency_site():
    parts = [_rural(link, _fit_cell, links.cellular_rtt) for link in ("operator_a", "operator_b")]
    return judge("cellular_latency_site", _worst(parts), n=sum(p["n"] for p in parts), groups=2, ceiling=max(p["ceiling"] for p in parts),
                 parts=parts, chart={"kind": "cdf", "x": "往返时延 / ms", "y": "累计概率"}, quantiles=parts[0]["quantiles"])


def satellite_latency_site():
    part = _rural("satellite", _fit_leo, links.leo_rtt)
    return judge("satellite_latency_site", part["metrics"], n=part["n"], groups=1, ceiling=part["ceiling"], parts=[part],
                 chart={"kind": "cdf", "x": "往返时延 / ms", "y": "累计概率"}, quantiles=part["quantiles"])


def satellite_latency_fleet():
    d = load("leo_atlas_v2")
    rows, pooled = [], ([], [])
    for probe in np.unique(d["probe"]):
        cal, test = (d["rtt_ms"][(d["probe"] == probe) & (d["window"] == w)] for w in ("cal", "test"))
        if len(cal) < 30 or len(test) < 30:
            continue
        simulated = links.leo_rtt(np.random.default_rng(int(probe)), 4000, _fit_leo(cal))
        rows.append({**_compare(simulated, test), "ceiling": ks_distance(cal, test)})
        pooled[0].append(test)
        pooled[1].append(simulated[: len(test)])
    metrics = {k: r3(np.median([abs(r[k]) for r in rows])) for k in ("p50_percent", "p90_percent", "ks")}
    limits = PROTOCOL["second_round"]["tests"]["satellite_latency_fleet"]["criteria"]
    share = float(np.mean([all(abs(r[k]) <= v for k, v in limits.items()) for r in rows]))
    measured, simulated = np.concatenate(pooled[0]), np.concatenate(pooled[1])
    return judge("satellite_latency_fleet", metrics, n=len(measured), groups=len(rows), ceiling=r3(np.median([r["ceiling"] for r in rows])),
                 share_within_limits=r3(share), chart={"kind": "cdf", "x": "往返时延 / ms", "y": "累计概率"}, quantiles=quantile_curve(measured, simulated))


# -- round three: calibration sampled along the way, data never read before registration --------

PLACES = {"drive": "高速行车", "static": "静止"}
DIRECTIONS = {"rtt": "", "down": "下行", "up": "上行"}


def _stretch(d, kind, link, place, rng):
    """Calibrate on the first minute of every five, predict the other four."""
    m = (d["kind"] == kind) & (d["link"] == link) & (d["place"] == place)
    t, value, snr = d["t"][m], d["value"][m], d["snr_db"][m]
    cal = (t % 300) < 60
    if kind == "rtt":
        fitter, law = (site.fit_cellular_rtt, links.cellular_rtt_law) if link == "cellular" else (site.fit_leo_rtt, links.leo_rtt_law)
        params = fitter(value[cal])
        x, c = law(params)
        simulated = np.interp(rng.random(20000), c, x)
    elif link == "cellular":
        known = np.isfinite(snr)
        params = site.fit_cellular_rate(value[cal & known], snr[cal & known])
        simulated = links.cellular_rate(rng.random(int((~cal & known).sum()) * 8), np.tile(snr[~cal & known], 8), params)
    else:
        params = site.fit_leo_rate(value[cal])
        simulated = links.leo_rate(rng.random(20000), params)
    measured = value[~cal]
    metrics = _compare(simulated, measured)
    return {"name": f"{PLACES[place]}{DIRECTIONS[kind]}", "n": len(measured), "calibration_n": int(cal.sum()), "params": {k: r3(v) for k, v in params.items()}, "metrics": metrics,
            "ceiling": r3(ks_distance(value[cal], measured)), "measured": [r3(v) for v in np.percentile(measured, (50, 90))], "simulated": [r3(v) for v in np.percentile(simulated, (50, 90))], "quantiles": quantile_curve(measured, simulated)}


def _jutland(key, kinds, link, data=None):
    d, rng = load("jutland") if data is None else data, np.random.default_rng(31)
    parts = [_stretch(d, kind, link, place, rng) for kind in kinds for place in PLACES]
    limits = PROTOCOL["third_round"]["tests"][key]["criteria"]
    for p in parts:
        p["passed"] = all(abs(p["metrics"][k]) <= v for k, v in limits.items())
    unit = "往返时延 / ms" if kinds == ("rtt",) else "吞吐 / Mbps"
    return judge(key, _worst(parts), n=sum(p["n"] for p in parts), groups=len(parts), ceiling=max(p["ceiling"] for p in parts), parts=parts, chart={"kind": "cdf", "x": unit, "y": "累计概率"}, quantiles=parts[0]["quantiles"])


def cellular_latency_jutland(data=None):
    return _jutland("cellular_latency_jutland", ("rtt",), "cellular", data)


def satellite_latency_jutland(data=None):
    return _jutland("satellite_latency_jutland", ("rtt",), "satellite", data)


def cellular_rate_jutland(data=None):
    return _jutland("cellular_rate_jutland", ("down", "up"), "cellular", data)


def satellite_rate_jutland(data=None):
    return _jutland("satellite_rate_jutland", ("down", "up"), "satellite", data)


def correction(key):
    """Round two scored again after the data cleaning and the fitter were repaired.  The data had been seen, so this explains
    the failure and proves nothing; the recorded verdict stays."""
    d, parts = load("rtt_rural_clean"), []
    for link in (("satellite",) if key == "satellite_latency_site" else ("operator_a", "operator_b")):
        value = d["rtt_ms"][d["link"] == link]
        cut = len(value) // 5
        law, fitter = (links.leo_rtt_law, site.fit_leo_rtt) if link == "satellite" else (links.cellular_rtt_law, site.fit_cellular_rtt)
        x, c = law(fitter(value[:cut]))
        simulated = np.interp(np.random.default_rng(29).random(20000), c, x)
        parts.append({"name": link, "n": len(value) - cut, "metrics": _compare(simulated, value[cut:]), "ceiling": r3(ks_distance(value[:cut], value[cut:]))})
    worst, limits = _worst(parts), PROTOCOL["second_round"]["tests"][key]["criteria"]
    return {"reason": PROTOCOL["third_round"]["reason"], "metrics": worst, "parts": parts, "passed": all(abs(worst[k]) <= v for k, v in limits.items())}


ROUND_THREE = (cellular_latency_jutland, satellite_latency_jutland, cellular_rate_jutland, satellite_rate_jutland)
ROUND_TWO = (cellular_latency_site, satellite_latency_site, satellite_latency_fleet)
TESTS = (cellular_coverage, cellular_adaptation, cellular_latency, wifi_signal, satellite_latency, shortwave_snr)


def main(rounds=(1, 2, 3)):
    """Each round is scored once; earlier rounds are kept from the stored file unless asked for again."""
    kept = json.loads(OUT.read_text(encoding="utf-8"))["tests"] if OUT.exists() else []
    results = [t for t in kept if t["round"] not in rounds]
    for number, tests in ((1, TESTS), (2, ROUND_TWO), (3, ROUND_THREE)):
        results += [{**test(), "round": number, "scored": time.strftime("%Y-%m-%d %H:%M:%S")} for test in tests] if number in rounds else []
    for r in results:
        if r["key"] in ("cellular_latency_site", "satellite_latency_site"):
            r["correction"] = correction(r["key"])
    results.sort(key=lambda r: r["round"])
    payload = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "engine": ENGINE_VERSION, "protocol_version": PROTOCOL["version"], "tests": results}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for r in results:
        if r["round"] in rounds:
            print(("PASS" if r["passed"] else "FAIL"), r["key"], f"n={r['n']}", r["metrics"], "ceiling", r["ceiling"], r.get("interval", ""), r.get("by_region", ""), r.get("share_within_limits", ""))
        if "correction" in r:
            print("corrected", r["key"], r["correction"]["passed"], [(p["name"], p["metrics"], p["ceiling"]) for p in r["correction"]["parts"]])
        if r["round"] in rounds:
            for p in r.get("parts", []):
                print("    ", "" if "passed" not in p else "ok  " if p["passed"] else "MISS", p["name"], p["n"], p["metrics"], "ceiling", p["ceiling"], p["measured"], p["simulated"], p["params"])
    return payload


if __name__ == "__main__":
    import sys

    main(tuple(int(v) for v in sys.argv[1:] if v != "0") if sys.argv[1:] else (1, 2, 3))
