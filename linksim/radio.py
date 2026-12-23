"""Radio profiles and vectorised link budgets between devices and users.

``CELLS`` give an *equivalent* per-resource-element power: total power spread over the
carrier, plus antenna gain relative to the 18 dBi panels behind the field calibration.
That keeps the measured correction in ``links.cellular_path_loss`` valid for smaller stations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import links, propagation as pr

REFERENCE_GAIN = 18.0


@dataclass(frozen=True)
class Cell:
    label: str
    fc: float            # GHz
    bandwidth: float     # Hz
    power_dbm: float     # total
    gain_dbi: float
    layers: float
    downlink: float      # share of time used for downlink, after overhead
    max_users: int
    band: str            # stations on the same band interfere

    @property
    def re_power(self):
        elements = self.bandwidth * 0.95 / 15e3
        return self.power_dbm - 10 * np.log10(elements) + self.gain_dbi - REFERENCE_GAIN


CELLS = {
    "macro700": Cell("5G 700 MHz 宏站", 0.763, 30e6, 53.8, 15, 2.0, 0.80, 400, "n28"),
    "macro600": Cell("5G 600 MHz 宏站", 0.634, 20e6, 53.0, 14, 2.0, 0.80, 360, "n71"),
    "vehicle700": Cell("5G 700 MHz 车载站", 0.763, 20e6, 46.0, 11, 2.0, 0.80, 260, "n28"),
    "uav700": Cell("5G 700 MHz 机载站", 0.763, 20e6, 43.0, 6, 2.0, 0.80, 220, "n28"),
    "manpack700": Cell("5G 700 MHz 背负站", 0.763, 10e6, 40.0, 5, 1.6, 0.80, 120, "n28"),
    "micro26": Cell("5G 26 GHz 微站", 26.0, 200e6, 36.0, 24, 2.0, 0.62, 90, "n258"),
    "wifi6": Cell("WiFi 6 热点", 5.5, 80e6, 27.0, 8, 2.0, 0.55, 90, "wifi"),
}
UE_NOISE_FIGURE = 7.0
ATTACH_RSRP, ATTACH_SINR, BROADCAST_RSRP = -118.0, -5.0, -124.0

MESH = {"fc": 1.43, "bandwidth": 20e6, "power_dbm": 37.0, "gain_dbi": 6.0, "noise_figure": 6.0, "layers": 2, "mac": 0.55, "label": "Mesh 1.4 GHz"}
GEO = {"label": "Ka 静止轨道", "downlink_ghz": 20.0, "elevation": 48.0, "down_mbps": 60.0, "up_mbps": 20.0, "clear_snr": 14.0, "processing_ms": 30.0}
LEO = {"label": "Ku 低轨", "downlink_ghz": 11.7, "elevation": 55.0, "down_mbps": 160.0, "up_mbps": 18.0, "clear_snr": 12.0}
ACM = [(-2.0, 0.10), (0.0, 0.18), (3.0, 0.32), (6.0, 0.52), (9.0, 0.74), (12.0, 1.0)]  # share of nominal rate, DVB-S2X like


def knife_edge(intrusion, t, length, fc):
    """ITU-R P.526 single-edge diffraction loss for the worst obstruction on each path."""
    d1 = np.maximum(t * length, 1.0)
    d2 = np.maximum((1 - t) * length, 1.0)
    nu = intrusion * np.sqrt(2 * (d1 + d2) * fc * 1e9 / pr.C / (d1 * d2))
    loss = 6.9 + 20 * np.log10(np.sqrt((nu - 0.1) ** 2 + 1) + nu - 0.1)
    return np.where(nu > -0.78, np.maximum(loss, 0.0), 0.0)


def cell_rsrp(scene, station_xyz, users_xyz, cell: Cell, airborne: bool):
    """RSRP (dBm) from one station to many users, using the scene geometry for blockage."""
    d2d = np.maximum(np.hypot(users_xyz[:, 0] - station_xyz[0], users_xyz[:, 1] - station_xyz[1]), 1.0)
    intrusion, t = scene.obstruction(station_xyz[None, :], users_xyz, samples=40)
    los = intrusion <= 0
    height = station_xyz[2] - scene.ground(station_xyz[0], station_xyz[1])
    if cell.band == "wifi":
        loss = links.wifi_path_loss(np.hypot(d2d, height), cell.fc, los)
        clear = links.wifi_path_loss(np.hypot(d2d, height), cell.fc, True)
    else:
        rise = np.maximum(users_xyz[:, 2] - scene.ground(users_xyz[:, 0], users_xyz[:, 1]), 1.5)
        loss = links.cellular_path_loss(d2d, cell.fc, height, rise, los)
        clear = links.cellular_path_loss(d2d, cell.fc, height, rise, True)
    if not np.all(los):
        # statistical NLOS already contains reflections; diffraction over the actual obstacle may be milder
        diffracted = clear + knife_edge(np.maximum(intrusion, 0), t, d2d, cell.fc)
        loss = np.where(los, loss, np.minimum(np.maximum(loss, clear + 6.0), np.maximum(diffracted, clear + 6.0)))
    return cell.re_power - loss, los


def mesh_budget(scene, a, b, air_a, air_b, shadow=0.0):
    """Received power, SNR, LOS for arrays of device pairs on the relay band."""
    distance = np.maximum(np.linalg.norm(a - b, axis=-1), 5.0)
    d2d = np.maximum(np.hypot(a[..., 0] - b[..., 0], a[..., 1] - b[..., 1]), 1.0)
    intrusion, t = scene.obstruction(a, b)
    los = intrusion <= 0
    fc = MESH["fc"]
    free = pr.fspl(distance, fc)
    both, one = air_a & air_b, air_a ^ air_b
    low = np.minimum(a[..., 2] - scene.ground(a[..., 0], a[..., 1]), b[..., 2] - scene.ground(b[..., 0], b[..., 1]))
    high = np.maximum(a[..., 2] - scene.ground(a[..., 0], a[..., 1]), b[..., 2] - scene.ground(b[..., 0], b[..., 1]))
    street_los, street_nlos = pr.uma_path_loss(d2d, fc, np.maximum(high, 5.0), np.maximum(low, 1.5))
    clear = np.where(both, free, np.where(one, free + 1.0, np.maximum(street_los, free)))
    blocked = np.where(both | one, free + 20.0, np.maximum(street_nlos, free + 10.0))
    diffracted = clear + knife_edge(np.maximum(intrusion, 0), t, d2d, fc)
    loss = np.where(los, clear, np.minimum(blocked, np.maximum(diffracted, clear + 6.0))) + shadow
    received = MESH["power_dbm"] + 2 * MESH["gain_dbi"] - loss
    noise = pr.thermal_noise_dbm(MESH["bandwidth"], MESH["noise_figure"])
    return received, received - noise, los, distance


def mesh_rate(snr):
    """Mbit/s after MAC overhead; truncated Shannon from TR 36.942."""
    se = np.where(snr < 0.0, 0.0, np.minimum(0.6 * np.log2(1 + 10 ** (np.minimum(snr, 40) / 10)), 4.8))
    return MESH["bandwidth"] * se * MESH["layers"] * MESH["mac"] / 1e6


def packet_error(snr, required=2.0, slope=1.25):
    """Residual packet error after one link-layer retransmission."""
    first = 1 / (1 + np.exp(np.clip((np.asarray(snr, float) - required) / slope, -40, 40)))
    return np.clip(first**2 + 5e-4 * (first + 0.4), 0, 1)


def geo_elevation(lat: float, lon: float, satellite_lon: float = 110.5) -> float:
    """Elevation of a geostationary satellite; the default slot is ChinaSat 16, a Ka-band high-throughput satellite."""
    c = np.cos(np.radians(lat)) * np.cos(np.radians(lon - satellite_lon))
    return float(np.degrees(np.arctan2(c - 6378.137 / 42164.0, np.sqrt(1 - c * c))))


def satellite(kind: str, rain_mm_h: float, rng, elevation: float | None = None) -> dict:
    """State of one satellite hop between a terminal and the gateway of the command centre."""
    spec = GEO if kind == "geo" else LEO
    if kind == "geo" and elevation:
        spec = {**spec, "elevation": elevation}
    fade = float(pr.rain_attenuation(rain_mm_h, spec["downlink_ghz"], spec["elevation"])) if rain_mm_h > 0.05 else 0.0
    snr = spec["clear_snr"] - fade
    share = 0.0
    for threshold, value in ACM:
        if snr >= threshold:
            share = value
    if kind == "geo":
        one_way = 2 * float(pr.slant_range(35786.0, spec["elevation"])) / 299.792458 + spec["processing_ms"]
        distance = 2 * float(pr.slant_range(35786.0, spec["elevation"]))
    else:
        one_way = float(np.median(links.leo_rtt(rng, 9, {"remote_fraction": 0.0}))) / 2
        distance = 2 * float(pr.slant_range(550.0, spec["elevation"]))
    return {"label": spec["label"], "snr": snr, "fade": fade, "down": spec["down_mbps"] * share, "up": spec["up_mbps"] * share,
            "latency": one_way, "distance_km": distance, "error": float(packet_error(snr, -1.0))}
