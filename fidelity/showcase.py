"""Measured points next to what the engine predicts for them, for the picture on the validation page.

Everything here is recomputed from the committed extracts with the calibrated parameters; nothing is smoothed or picked."""

from __future__ import annotations

import base64
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from linksim import links

from .common import load, split

FIELD = Path(__file__).with_name("results") / "field.json"


def _pack(a, kind="<f4"):
    return base64.b64encode(np.asarray(a).astype(kind).tobytes()).decode()


def coverage() -> dict:
    """Signal strength on the 30 m survey grid in Chongqing; ``test`` marks cells the calibration never saw."""
    cal, test = split("cellular_coverage")
    d = {k: np.r_[cal[k], test[k]] for k in ("row", "col", "dem_m", "d2d_m", "ue_agl_m", "re_power_dbm", "rsrp_dbm")}
    held = np.r_[np.zeros(len(cal["row"])), np.ones(len(test["row"]))]
    predicted = links.cellular_rsrp(d["d2d_m"], 3.55, 25.0, np.maximum(d["ue_agl_m"], 1.5), d["re_power_dbm"])
    error = (predicted - d["rsrp_dbm"])[held > 0]
    return {"count": len(held), "cell": 30, "cells": _pack(np.c_[d["col"], d["row"], d["dem_m"] - d["dem_m"].min(), d["rsrp_dbm"], predicted, held]),
            "rmse": round(float(np.sqrt(np.mean(error**2))), 2), "bias": round(float(error.mean()), 2), "held": int(held.sum())}


def drives() -> list[dict]:
    """Round trips measured on the motorway, against the band the engine expects after calibration."""
    data, tests = load("jutland"), {t["key"]: t for t in json.loads(FIELD.read_text(encoding="utf-8"))["tests"]}
    out = []
    for link, key, label, law in (("cellular", "cellular_latency_jutland", "5G", links.cellular_rtt_law), ("satellite", "satellite_latency_jutland", "低轨卫星", links.leo_rtt_law)):
        part = tests[key]["parts"][0]
        m = (data["kind"] == "rtt") & (data["link"] == link) & (data["place"] == "drive")
        t, value = data["t"][m], data["value"][m]
        judged = (t % 300) >= 60  # the other minutes were used for calibration
        t, value = t[judged], value[judged]
        x, c = law({k: v for k, v in part["params"].items()})
        low, middle, high = (float(np.interp(q, c, x)) for q in (0.05, 0.5, 0.95))
        top = float(np.interp(0.97, c, x)) * 1.25
        edges = np.linspace(max(low * 0.8, 0), top, 49)
        keep = slice(None, None, 3)
        out.append({"link": link, "label": label, "samples": int(len(value)), "band": [round(v, 2) for v in (low, middle, high)], "median": round(float(np.median(value)), 2),
                    "inside": round(float(((value >= low) & (value <= high)).mean()), 4), "range": [round(float(edges[0]), 2), round(top, 2)],
                    "law": np.round(np.diff(np.interp(edges, x, c)), 5).tolist(), "seen": np.round(np.histogram(value, edges)[0] / len(value), 5).tolist(),
                    "minutes": round(float(np.ptp(t) / 60)), "t": _pack(t[keep]), "value": _pack(value[keep])})
    return out


@lru_cache(maxsize=1)
def payload() -> dict:
    return {"coverage": coverage(), "drives": drives()}
