"""Derive the per-mode resources of the strategy environment from the calibrated engine on the real sites.

    python -m linksim.resources        # about 20 s, writes data/measured_profiles.json

The strategy environment works on a coarse grid with one radius, one capacity and one seat limit per mode.
Here those numbers are measured inside the physical model instead of being assumed: stations are dropped at
random spots of the real 3 km area and the people they can actually serve are counted.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import ENGINE_VERSION, links, radio
from .engine import KINDS, standard_world
from .scene import DISASTERS, shared_scene

OUT = Path(__file__).resolve().parents[1] / "data" / "measured_profiles.json"
MODES = {"5G_600MHz": ("macro", "macro600"), "5G_700MHz": ("macro", "macro700"), "Mesh_UAV": ("uav", "uav700"), "WiFi6": ("wifi", "wifi6"),
         "Satellite_Ka": ("sat", "wifi6"), "Satellite_Ku": ("leo", "wifi6"), "5G_mmWave": ("micro", "micro26")}
MIN_SERVICE_MBPS = 0.064  # one voice call or steady messaging; below this a person is not counted as connected
SPOTS, PEOPLE = 26, 900


def sample(disaster: str) -> dict:
    scene, rng = shared_scene(disaster), np.random.default_rng([7, list(DISASTERS).index(disaster)])
    homes = scene.buildings
    pick = homes[rng.choice(len(homes), PEOPLE, p=homes[:, 2] * homes[:, 3] / (homes[:, 2] * homes[:, 3]).sum())]
    people = np.c_[pick[:, 0] + rng.normal(0, 25, PEOPLE), pick[:, 1] + rng.normal(0, 25, PEOPLE)]
    people = np.clip(people, 5, scene.size - 5)
    people = np.c_[people, scene.ground(people[:, 0], people[:, 1]) + 1.5]
    spots = people[rng.choice(PEOPLE, SPOTS, replace=False), :2]
    relay = float(radio.mesh_rate(25.0)) * 0.92  # a relief station is fed over the relay network
    sky = {k: radio.satellite(k, float(np.median(scene.event["rain"])), rng, radio.geo_elevation(scene.info["lat"], scene.info["lon"])) for k in ("geo", "leo")}
    out = {}
    for mode, (kind, name) in MODES.items():
        cell, agl = radio.CELLS[name], KINDS[kind][3]
        reach, rate = [], []
        for x, y in spots:
            foot = scene.ground(x, y) if kind == "uav" else scene.surface(x, y)
            power, _ = radio.cell_rsrp(scene, np.array([x, y, float(foot) + agl]), people, cell, kind == "uav")
            snr = power - (-174 + 10 * np.log10(15e3) + radio.UE_NOISE_FIGURE)
            usable = (power > radio.ATTACH_RSRP) & (snr > radio.ATTACH_SINR)
            distance = np.hypot(people[:, 0] - x, people[:, 1] - y)
            # radius of the disc that would hold as many people as are really served
            reach.append(np.sort(distance)[max(int(usable.sum()) - 1, 0)])
            if usable.any():
                rate.append(float(np.mean(links.spectral_efficiency(snr[usable]))))
        access = cell.bandwidth * 0.95 * cell.downlink * cell.layers * float(np.median(rate)) / 1e6
        feed = {"sat": sky["geo"]["down"], "leo": sky["leo"]["down"]}.get(kind, relay)
        out[mode] = {"radius_m": round(float(np.median(reach)), 0), "capacity_mbps": round(min(access, feed), 1), "access_mbps": round(access, 1), "max_users": cell.max_users}
    out["Shortwave_HF"] = {"radius_m": scene.size, "capacity_mbps": links.HF_MODES[-1][1] / 1000, "access_mbps": links.HF_MODES[-1][1] / 1000, "max_users": 220}
    return out


def survivors(disaster: str) -> list:
    """Public base stations still on air after the real event, as shares of the area; the rest failed."""
    world = standard_world(disaster)
    return [{"x": round(d.x / world.scene.size, 4), "y": round(d.y / world.scene.size, 4), "max_users": d.max_users} for d in world.devices.values() if d.kind == "macro" and d.working]


def main():
    payload = {"generated": time.strftime("%Y-%m-%d"), "engine": ENGINE_VERSION, "by": "python -m linksim.resources", "area_m": 3000, "min_service_mbps": MIN_SERVICE_MBPS,
               "note": "半径为等效服务半径；容量取接入与回传的较小值；短波按 3 kHz 单音数传最高档 9.6 kbps。", "sites": {d: sample(d) for d in DISASTERS}, "residual": {d: survivors(d) for d in DISASTERS}}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for d, modes in payload["sites"].items():
        print(d, {m: (v["radius_m"], v["capacity_mbps"], v["max_users"]) for m, v in modes.items()})


if __name__ == "__main__":
    main()
