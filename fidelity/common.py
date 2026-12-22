"""Data access, the registered splits, and the statistics used by every test."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
HF_BANDS = {3: 3.57, 7: 7.04}
HF_SITES = {"europe": (50.0, 10.0), "japan": (36.5, 138.0)}
HF_DAY = {"cal": 308, "test": 345}


def load(name: str) -> dict[str, np.ndarray]:
    with gzip.open(HERE / "data" / f"{name}.csv.gz", "rt", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    columns = {}
    for key in rows[0]:
        values = [r[key] for r in rows]
        try:
            columns[key] = np.array([float(v) if v != "" else np.nan for v in values])
        except ValueError:
            columns[key] = np.array(values)
    return columns


def take(data, mask):
    return {k: v[mask] for k, v in data.items()}


def split(name: str) -> tuple[dict, dict]:
    """Return ``(calibration, test)`` exactly as registered in protocol.json."""
    if name == "cellular_coverage":
        d = load("cellular_chongqing")
        d["block"] = (d["row"] // 10) * 1000 + d["col"] // 10
        usable = ((d["d2d_m"] >= 10) & (d["d2d_m"] <= 1500) & (d["re_power_dbm"] == 24)
                  & np.isfinite(d["rsrp_dbm"]) & np.isfinite(d["ue_agl_m"]))
        even = (d["row"] // 10 + d["col"] // 10) % 2 == 0
        return take(d, usable & even), take(d, usable & ~even)
    if name == "cellular_adaptation":
        d = load("cqi_valencia")
        return take(d, np.isin(d["test"], (1, 2))), take(d, np.isin(d["test"], (3, 4, 6)))
    if name == "cellular_latency":
        d = load("rtt_malaga")
        small = np.isin(d["size_bytes"], (20, 100))
        return take(d, small & (d["scene"] == "indoor_random")), take(d, small & (d["scene"] != "indoor_random"))
    if name == "wifi_signal":
        d = load("wifi_esp32")
        return take(d, d["run"] == "outdoor20"), take(d, d["run"] == "outdoor40")
    if name == "satellite_latency":
        d = load("leo_atlas")
        even = d["probe"] % 2 == 0
        return take(d, even & (d["window"] == "cal")), take(d, ~even & (d["window"] == "test"))
    if name == "shortwave_snr":
        d = load("hf_wspr")
        enough = d["n"] >= 50
        cal = (d["window"] == "cal") & (d["region"] == "europe")
        return take(d, enough & cal), take(d, enough & ~cal)
    raise KeyError(name)


def hf_inputs(d):
    freq = np.array([HF_BANDS[int(b)] for b in d["band_mhz"]])
    lat = np.array([HF_SITES[r][0] for r in d["region"]])
    lon = np.array([HF_SITES[r][1] for r in d["region"]])
    day = np.array([HF_DAY[w] for w in d["window"]])
    return freq, d["dist_km"] + 50.0, d["utc_hour"] + 0.5, lat, lon, day


def hf_predict(d, params=None):
    from linksim.links import hf_snr

    freq, dist, hour, lat, lon, day = hf_inputs(d)
    out = np.zeros(len(freq))
    for key in {(a, b, c) for a, b, c in zip(lat, lon, day)}:  # one ionosphere per place and day
        m = (lat == key[0]) & (lon == key[1]) & (day == key[2])
        out[m] = hf_snr(freq[m], dist[m], hour[m], *key, params=params)
    return out


# -- statistics -------------------------------------------------------------

def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def ks_distance(a, b):
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b))))


def bootstrap(groups, statistic, rounds=400, seed=7):
    """95 % interval of ``statistic(index)``, resampling whole groups because samples inside one are correlated."""
    rng = np.random.default_rng(seed)
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    values = [statistic(np.concatenate([members[i] for i in rng.integers(0, len(unique), len(unique))])) for _ in range(rounds)]
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def fit(residual, start, lower, upper, iterations=80):
    """Bounded Levenberg-Marquardt with a soft-L1 loss; small enough not to need SciPy."""
    x, lower, upper = (np.asarray(v, float) for v in (start, lower, upper))
    damping = 1e-2

    def weighted(p):
        r = residual(p)
        return r * np.sqrt(2 * (np.sqrt(1 + r**2) - 1)) / np.maximum(np.abs(r), 1e-12)

    r = weighted(x)
    cost = r @ r
    for _ in range(iterations):
        step = np.maximum(np.abs(x), 1e-2) * 1e-4
        jac = np.stack([(weighted(np.clip(x + step * e, lower, upper)) - r) / s for e, s in zip(np.eye(len(x)), step)], axis=1)
        gram, gradient = jac.T @ jac, jac.T @ r
        for _ in range(8):
            trial = np.clip(x - np.linalg.solve(gram + damping * np.diag(np.diag(gram) + 1e-9), gradient), lower, upper)
            r_trial = weighted(trial)
            if r_trial @ r_trial < cost:
                break
            damping *= 4
        else:
            break
        gain = cost - r_trial @ r_trial
        x, r, cost, damping = trial, r_trial, r_trial @ r_trial, damping / 3
        if gain < 1e-9 * cost:
            break
    return x, float(cost)
