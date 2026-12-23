"""Time-stepped twin of an emergency network: devices, users, routing, incidents.

One :class:`World` holds one disaster area.  ``step(dt)`` advances it, ``command()``
applies an operator action, and the ``*_payload`` methods return JSON-ready state.
Every radio number comes from :mod:`linksim.radio`; nothing here is scripted except
the order in which the plan deploys its equipment.
"""

from __future__ import annotations

import base64
import heapq
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import links, radio
from .hazard import FLIGHT_WIND, FORD, PEOPLE_LIMIT, SITE_LIMIT, Hazard, pack_depth
from .scene import shared_scene
from .transport import tcp_goodput

KINDS = {  # label, cell, extra radios, antenna height, cruise speed (m/s)
    "core": ("应急指挥中心", None, ("fiber", "mesh", "geo", "leo", "hf"), 134.0, 0.0),
    "macro": ("宏基站", "macro700", ("fiber", "mesh"), 32.0, 0.0),
    "uav": ("无人机基站", "uav700", ("mesh",), 120.0, 17.0),
    "vehicle": ("应急通信车", "vehicle700", ("mesh", "geo"), 15.0, 13.0),
    "manpack": ("背负式基站", "manpack700", ("mesh",), 5.0, 5.0),
    "wifi": ("WiFi 6 热点", "wifi6", ("mesh",), 8.0, 9.0),
    "sat": ("便携卫星站", "wifi6", ("geo", "mesh"), 5.0, 9.0),
    "leo": ("低轨卫星站", "wifi6", ("leo", "mesh"), 5.0, 9.0),
    "hf": ("短波电台", None, ("hf",), 9.0, 9.0),
    "micro": ("毫米波微站", "micro26", ("mesh",), 10.0, 9.0),
}
PREFIX = {"core": "CMD", "macro": "MBS", "uav": "UAV", "vehicle": "VEH", "manpack": "MPK", "wifi": "WIFI", "sat": "SAT", "leo": "LEO", "hf": "HF", "micro": "MIC"}
# Call signs shown to operators: the wild goose carries letters, the beacon fire warns, the courier car relays.
CALLSIGN = {"core": "指挥中心", "macro": "铁塔", "uav": "鸿雁", "vehicle": "驿车", "manpack": "行囊", "wifi": "萤火", "sat": "天枢", "leo": "天梭", "hf": "烽火", "micro": "毫光"}
RADIO_LABEL = {"fiber": "光缆", "mesh": "Mesh", "geo": "Ka 卫星", "leo": "Ku 低轨", "hf": "短波"}
VIDEO = [(8.0, "1080p", 1920, 1080, 30), (4.0, "720p", 1280, 720, 30), (1.5, "480p", 854, 480, 25), (0.5, "240p", 426, 240, 15), (0.12, "关键帧", 426, 240, 1)]
MAX_DEVICES = 48
HUB_SECTORS = 3.0


# median round trips of the access hop: fitted 5G SA value, and a lightly loaded Wi-Fi cell
CELL_RTT = float(np.median(links.cellular_rtt(np.random.default_rng(3), 20000)))
WIFI_RTT = 6.0


@dataclass
class Device:
    id: str
    kind: str
    x: float
    y: float
    agl: float
    label: str = ""
    name: str = ""
    origin: str = "deployed"  # residual | deployed | added
    status: str = "active"  # standby | transit | active | returning | landed | offline
    fiber: bool = False
    powered: bool = True
    heading: float = 0.0
    battery: float = 100.0
    target: tuple | None = None
    home: tuple | None = None
    cell: str | None = None
    max_users: int | None = None
    manual: tuple | None = None
    manual_until: float = 0.0
    speed: float = 0.5
    note: str = ""
    loiter: float = 0.0
    velocity: tuple = (0.0, 0.0, 0.0)
    way: list = field(default_factory=list)

    @property
    def spec(self):
        return KINDS[self.kind]

    @property
    def airborne(self):
        return self.kind == "uav" and self.agl > 3

    @property
    def working(self):
        return self.powered and self.status in ("active", "transit", "returning") and (self.kind == "uav" or self.status == "active")

    @property
    def radios(self):
        return tuple(r for r in self.spec[2] if r != "fiber" or self.fiber)


@dataclass
class World:
    scene: object
    title: str
    source: dict
    devices: dict = field(default_factory=dict)
    seed: int = 1

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.time = 0.0
        self.rate = 1.0
        self.paused = False
        self.elevation = radio.geo_elevation(self.scene.info["lat"], self.scene.info["lon"])
        self.hazard = Hazard(self.scene)
        self.fate = {}  # base station -> (event second, cause) of its failure
        self._gauges, self._gauge_key, self.trapped = {}, None, 0
        self.responded = 0.0  # when the clock of the event became the clock of the vehicles
        self.phase = "recovery"
        self.log = deque(maxlen=240)
        self.log_seq = 0
        self.history = deque(maxlen=1800)
        self.links, self.routes, self.flows = [], {}, {}
        self.schedule = []
        self.shadow = {}
        self.counter = {}
        self.plan = []
        self.recovery = {}
        self.kpi = {}
        self._user_clock = self._history_clock = self._route_clock = -1e9
        self._last_route = {}
        self._memo, self._field = {}, {}
        self.lanes, self.field_version = {}, 0

    # -- construction ---------------------------------------------------------
    def set_users(self, x, y, demand, priority=None, kind=None):
        x, y = np.asarray(x, float).copy(), np.asarray(y, float).copy()
        for k in np.flatnonzero(self.scene.is_water(x, y)):  # nobody lives in the river
            x[k], y[k] = self.scene.dry(x[k], y[k])
        limit = self.scene.size - 1
        self.ux, self.uy = np.clip(x, 1, limit), np.clip(y, 1, limit)
        self.house = self.scene.house(self.ux, self.uy)
        self.demand = np.asarray(demand, float)
        n = len(self.ux)
        self.rescuer = np.zeros(n, bool) if kind is None else np.asarray(kind, bool)
        self.priority = np.where(self.rescuer, 3.0, 1.0) if priority is None else np.asarray(priority, float)
        self.receiver = self.rng.random(n) < 0.6  # assumed share of people with a battery radio
        self.serving = np.full(n, -1)
        self.rsrp = np.full(n, -140.0)
        self.sinr = np.full(n, -20.0)
        self.rate_mbps = np.zeros(n)
        self.broadcast = np.zeros(n, bool)
        self.level = np.zeros(n, np.uint8)
        self.walk = self.rng.uniform(0, 2 * np.pi, n)

    def add(self, kind, x, y, **options):
        if kind not in KINDS:
            raise ValueError(f"unknown device kind: {kind}")
        if len(self.devices) >= MAX_DEVICES:
            raise ValueError("设备数量已达上限")
        self.counter[kind] = self.counter.get(kind, 0) + 1
        name = PREFIX[kind] if kind == "core" else f"{PREFIX[kind]}-{self.counter[kind]:02d}"
        spec = KINDS[kind]
        options.setdefault("agl", spec[3])
        options.setdefault("cell", spec[1])
        device = Device(id=name, kind=kind, x=float(x), y=float(y), **options)
        device.label = device.label or spec[0]
        device.name = CALLSIGN[kind] if kind == "core" else f"{CALLSIGN[kind]}-{self.counter[kind]}"
        device.home = device.home or (device.x, device.y)
        self.devices[name] = device
        return device

    # -- helpers ----------------------------------------------------------------
    @property
    def rain(self):
        return self.hazard.rain

    def closed(self, x, y):
        """Streets no vehicle uses: too deep, or buried."""
        return self.hazard.at(x, y) > FORD

    def dry(self, x, y):
        """Nearest spot where ground equipment can stand once the disaster has run its course."""
        final, scene = self.hazard.final_depth, self.scene
        for r in range(0, 2600, 20):
            a = np.linspace(0, 2 * np.pi, 1 if r == 0 else 28, endpoint=False)
            px, py = np.clip(x + r * np.cos(a), 15, scene.size - 15), np.clip(y + r * np.sin(a), 15, scene.size - 15)
            ok = ~scene.is_water(px, py) & (self.hazard.at(px, py, final) < 0.3) & (scene.house(px, py) < 0)
            if ok.any():
                return float(px[ok][0]), float(py[ok][0])
        return scene.dry(x, y)

    def say(self, text, level="info", device=None):
        self.log_seq += 1
        self.log.append({"seq": self.log_seq, "t": round(self.time, 1), "level": level, "text": text, "device": device})

    def position(self, d: Device):
        """Antenna position.  Portable stations placed on a building stand on its roof."""
        base = self.scene.ground(d.x, d.y) if d.kind in ("uav", "core", "vehicle") else self.scene.surface(d.x, d.y)
        return np.array([d.x, d.y, float(base) + d.agl])

    def send(self, d: Device, x, y, agl):
        """Fly straight, or drive along the streets."""
        if d.kind == "uav":
            d.way, d.target = [], (x, y, agl)
            return
        d.way = [(px, py, d.agl) for px, py in self.scene.drive((d.x, d.y), (x, y), self.closed)]
        d.target = d.way.pop(0)

    @property
    def core(self):
        return self.devices["CMD"]

    # -- stepping -----------------------------------------------------------------
    def step(self, dt):
        if self.paused:
            return
        dt *= self.rate
        self.time += dt
        while self.schedule and self.schedule[0][0] <= self.time:
            _, _, action = heapq.heappop(self.schedule)
            action()
        if self.phase == "damaged" or self.hazard.live:
            self._unfold(dt)
        for d in list(self.devices.values()):
            self._move(d, dt)
        self._walk(dt)
        self._update_links(dt)
        if self.time - self._user_clock >= 1.0 or self._user_clock > self.time:
            self._user_clock = self.time
            self._update_users()
        self._route()
        self._measure()
        self._record()

    def _unfold(self, dt):
        """The disaster moves on, much faster than the clock of the vehicles; stations fail as it reaches them."""
        self.hazard.advance(dt * self.hazard.pace)
        for name, (moment, cause) in self.fate.items():
            d = self.devices.get(name)
            if d and d.powered and self.hazard.clock >= moment:
                self._lose(d, cause)
        if self.hazard.live:  # nobody knows in advance what an operator's rain will flood
            for d in self.devices.values():
                if d.kind == "macro" and d.powered and self.hazard.beside(d.x, d.y) > SITE_LIMIT:
                    self._lose(d, "机房进水")
        elif self.phase == "damaged" and self.hazard.over:
            self._respond()

    def _lose(self, d, cause):
        d.powered, d.status, d.fiber = False, "offline", False
        self._user_clock = -1e9
        self.say(f"{d.name} {cause}，退服", "bad", d.id)

    def lane_state(self, d: Device) -> str:
        if not d.powered or d.status in ("offline", "landed"):
            return "off"
        if d.status == "standby":
            return "standby"
        if d.status in ("transit", "returning"):
            return "moving"
        return "serving" if d.kind == "core" or self.routes.get(d.id) else "isolated"

    def _record(self):
        """Keep [start, state] marks per device, so a client that joins late still sees the whole event."""
        for d in self.devices.values():
            marks, now = self.lanes.setdefault(d.id, []), self.lane_state(d)
            if not marks or marks[-1][1] != now:
                marks.append([round(self.time, 1), now])
                del marks[:-120]

    def _move(self, d: Device, dt):
        vx = vy = vz = 0.0
        if d.kind == "uav" and d.powered:
            d.battery = max(d.battery - dt * (100 / 2400.0) * (d.agl > 1), 0.0)
            if d.battery < 14 and d.status in ("active", "transit"):
                d.status, d.target = "returning", (*d.home, 60.0)
                self.say(f"{d.name} 电量 {d.battery:.0f}%，自动返航换电", "warn", d.id)
        if d.manual and self.time < d.manual_until and d.status in ("active", "transit"):
            forward, right, up, yaw = d.manual
            limit = d.spec[4] * (0.15 + 0.85 * d.speed)
            d.heading = (d.heading + yaw * 45 * dt) % 360
            rad = math.radians(d.heading)
            vx = (forward * math.sin(rad) + right * math.cos(rad)) * limit
            vy = (forward * math.cos(rad) - right * math.sin(rad)) * limit
            vz = up * 5.0
            d.target, d.way, d.status = None, [], "active"
        elif d.target is not None:
            tx, ty, tz = d.target
            gap = math.hypot(tx - d.x, ty - d.y)
            cruise = d.spec[4] or 1.0
            if d.kind == "uav" and d.agl < min(tz, 40.0) and gap > 30:
                vz = 5.0
            else:
                go = min(cruise, max(gap * 0.6, 0.6)) if gap > 1.0 else 0.0
                if gap > 1.0:
                    vx, vy = (tx - d.x) / gap * go, (ty - d.y) / gap * go
                    want = math.degrees(math.atan2(tx - d.x, ty - d.y)) % 360
                    d.heading = (d.heading + ((want - d.heading + 180) % 360 - 180) * min(1, 2.2 * dt)) % 360
                if d.kind == "uav":
                    vz = float(np.clip((tz - d.agl) * 0.8, -4.0, 5.0))
                if gap <= max(1.0, go * dt) and (d.kind != "uav" or abs(tz - d.agl) < 1.0):
                    self._arrive(d)
        elif d.kind == "uav" and d.status == "active" and d.agl > 3:
            d.loiter += dt * 0.12  # slow station-keeping circle
            vx, vy = 1.6 * math.cos(d.loiter), 1.6 * math.sin(d.loiter)
        limit = self.scene.size
        d.x, d.y = float(np.clip(d.x + vx * dt, 0, limit)), float(np.clip(d.y + vy * dt, 0, limit))
        if d.kind == "uav":
            d.agl = float(np.clip(d.agl + vz * dt, 0.5, 300.0))
        d.velocity = (vx, vy, vz)

    def _arrive(self, d: Device):
        target, d.target = d.target, None
        if d.way:
            d.target = d.way.pop(0)
            return
        if d.status == "returning":
            if target[2] > 1:
                d.target = (d.x, d.y, 0.5)
                return
            d.status = "landed"
            self.say(f"{d.name} 已降落", "info", d.id)
            if d.battery < 30:
                heapq.heappush(self.schedule, (self.time + 30, id(d), lambda: self._relaunch(d)))
            return
        if d.status == "transit":
            d.status = "active"
            self.say(f"{d.name} 到位并开通", "good", d.id)
            if d.note == "station":
                d.note = ""

    def _relaunch(self, d: Device):
        if d.status == "landed" and d.powered:
            d.battery, d.status = 100.0, "transit"
            spot = next((p for p in self.plan if p["id"] == d.id), None)
            d.target = (spot["x"], spot["y"], spot["agl"]) if spot else (d.x, d.y, 120.0)
            self.say(f"{d.name} 换电完成，重新升空", "info", d.id)

    def _walk(self, dt):
        r = np.flatnonzero(self.rescuer)
        if len(r):
            self.walk[r] += self.rng.normal(0, 0.25 * math.sqrt(dt), len(r))
            x, y = self.ux[r] + 1.2 * dt * np.cos(self.walk[r]), self.uy[r] + 1.2 * dt * np.sin(self.walk[r])
            bad = self.scene.is_water(x, y) | (x < 10) | (y < 10) | (x > self.scene.size - 10) | (y > self.scene.size - 10)
            self.walk[r[bad]] += np.pi
            self.ux[r[~bad]], self.uy[r[~bad]] = x[~bad], y[~bad]
            self.house[r] = self.scene.house(self.ux[r], self.uy[r])

    # -- device-to-device links -----------------------------------------------------
    def _update_links(self, dt):
        live = [d for d in self.devices.values() if d.working]
        out, core = [], self.core
        mesh = [d for d in live if "mesh" in d.radios]
        if len(mesh) > 1:
            i, j = np.triu_indices(len(mesh), 1)
            points = np.array([self.position(d) for d in mesh])
            air = np.array([d.airborne for d in mesh])
            shadow = np.array([self._shadow(mesh[p].id, mesh[q].id, dt) for p, q in zip(i, j)])
            received, snr, los, distance = radio.mesh_budget(self.scene, points[i], points[j], air[i], air[j], shadow)
            rate, error = radio.mesh_rate(snr), radio.packet_error(snr)
            for k in range(len(i)):
                a, b = mesh[i[k]], mesh[j[k]]
                tilt = 0.6 * math.sin(self.time / 7 + i[k] * 1.7 + j[k])  # receivers never read identically
                out.append({"a": a.id, "b": b.id, "type": "mesh", "distance": float(distance[k]), "los": bool(los[k]), "rx_ab": float(received[k]),
                            "rx_ba": float(received[k] + tilt), "snr": float(snr[k]), "rate": float(rate[k]), "error": float(error[k]),
                            "latency": 3.0 + 12.0 / max(float(rate[k]), 0.05), "up": bool(rate[k] > 0.5)})
        for d in live:
            if d is core:
                continue
            gap = float(np.linalg.norm(self.position(d) - self.position(core)))
            if d.fiber:
                out.append({"a": d.id, "b": "CMD", "type": "fiber", "distance": gap * 1.4, "los": True, "rx_ab": -8.0, "rx_ba": -8.0, "snr": 30.0,
                            "rate": 10000.0, "error": 1e-7, "latency": 0.6, "up": True})
            for kind in ("geo", "leo"):
                if kind in d.radios:
                    s = radio.satellite(kind, self.rain, self.rng, self.elevation)
                    noise = -96.0
                    out.append({"a": d.id, "b": "CMD", "type": kind, "distance": s["distance_km"] * 1000, "los": True, "rx_ab": noise + s["snr"], "rx_ba": noise + s["snr"] - 1.5,
                                "snr": s["snr"], "rate": s["up"], "rate_down": s["down"], "error": s["error"], "latency": s["latency"], "fade": s["fade"], "up": s["up"] > 0})
            if "hf" in d.radios:
                km = max(gap / 1000, 0.5)
                # ground wave over poor soil at 3.6 MHz falls about 40 dB per decade beyond a few km
                snr = 62.0 - 20 * math.log10(km) - 20 * max(0.0, math.log10(km / 5.0)) + self._shadow(d.id, "HF", dt) * 0.3
                kbps = float(links.hf_rate_kbps(snr))
                out.append({"a": d.id, "b": "CMD", "type": "hf", "distance": gap, "los": True, "rx_ab": -102.0 + snr, "rx_ba": -102.0 + snr, "snr": snr, "rate": kbps / 1000,
                            "error": float(radio.packet_error(snr, 12.0, 3.0)), "latency": 420.0, "up": kbps > 0})
        self.links = out

    def _shadow(self, a, b, dt):
        key = (a, b) if a < b else (b, a)
        base, state = self.shadow.get(key) or (float(self.rng.normal(0, 2.0)), 0.0)
        keep = math.exp(-dt / 20.0)
        state = state * keep + math.sqrt(max(1 - keep**2, 0)) * float(self.rng.normal(0, 1.4))
        self.shadow[key] = (base, state)
        return base + state

    # -- users ----------------------------------------------------------------------
    def _stations(self):
        return [d for d in self.devices.values() if d.working and d.cell]

    def coverage_matrix(self, stations):
        """RSRP of every station at every user.

        Rows of stations that have not moved are reused; only the walking rescuers are refreshed in them.
        """
        users = np.c_[self.ux, self.uy, self.scene.ground(self.ux, self.uy) + 1.5]
        walkers, rows = np.flatnonzero(self.rescuer), []
        for d in stations:
            place, cell = self.position(d), radio.CELLS[d.cell]
            kept = self._memo.get(d.id)
            if kept is None or kept[1] != d.cell or len(kept[2]) != len(users) or np.abs(kept[0] - place).max() > 3.0:
                self._memo[d.id] = kept = (place, d.cell, radio.cell_rsrp(self.scene, place, users, cell, d.airborne)[0])
            elif len(walkers):
                kept[2][walkers] = radio.cell_rsrp(self.scene, place, users[walkers], cell, d.airborne)[0]
            rows.append(kept[2])
        return np.stack(rows)

    def _associate(self, stations, power, routed):
        """Who is served by whom: strongest usable cell first, rescuers before residents, limited seats per station.

        Shared by the live world and every what-if question, so both always agree.
        """
        noise = 10 ** ((-174 + 10 * np.log10(15e3) + radio.UE_NOISE_FIGURE) / 10)
        serving = np.full(power.shape[1], -1)
        linear, bands, sinr = 10 ** (power / 10), np.array([radio.CELLS[d.cell].band for d in stations]), np.empty_like(power)
        for band in np.unique(bands):
            m = bands == band
            total = linear[m].sum(0)
            load = 0.45 if band != "wifi" else 0.12  # Wi-Fi hotspots pick separate channels
            sinr[m] = 10 * np.log10(linear[m] / (noise + load * (total - linear[m])))
        usable = (power > radio.ATTACH_RSRP) & (sinr > radio.ATTACH_SINR)
        rate_one = np.stack([radio.CELLS[d.cell].bandwidth * 0.95 * radio.CELLS[d.cell].downlink * radio.CELLS[d.cell].layers
                             * links.spectral_efficiency(sinr[k]) / 1e6 for k, d in enumerate(stations)])
        score = np.where(usable, np.log2(1 + rate_one) + 4.0 * np.asarray(routed)[:, None] + 0.02 * power, -np.inf)
        free = np.array([d.max_users or radio.CELLS[d.cell].max_users for d in stations])
        waiting = np.argsort(-(self.priority * 1000 + score.max(0)), kind="stable")
        for _ in range(3):  # overflow users try their next best station
            choice = score[:, waiting].argmax(0)
            ok = np.isfinite(score[choice, waiting])
            left = []
            for k in range(len(stations)):
                mine = waiting[ok & (choice == k)]
                serving[mine[: free[k]]] = k
                left.append(mine[free[k]:])
                if len(mine) >= free[k]:
                    score[k, :] = -np.inf
                free[k] -= min(len(mine), free[k])
            waiting = np.concatenate(left) if left else waiting[:0]
            if not len(waiting):
                break
        return serving, sinr, rate_one, bands

    def _update_users(self):
        stations = self._stations()
        n = len(self.ux)
        self.serving, self.rate_mbps = np.full(n, -1), np.zeros(n)
        self.rsrp, self.sinr = np.full(n, -140.0), np.full(n, -20.0)
        self.stations = [d.id for d in stations]
        self.broadcast = np.zeros(n, bool)
        if stations:
            power = self.coverage_matrix(stations)
            routed = [self._last_route.get(d.id) is not None or d.fiber for d in stations]
            self.serving, sinr, rate_one, bands = self._associate(stations, power, routed)
            index = np.flatnonzero(self.serving >= 0)
            self.rsrp, self.sinr = power.max(0), sinr.max(0)
            self.rsrp[index], self.sinr[index] = power[self.serving[index], index], sinr[self.serving[index], index]
            for k in range(len(stations)):  # equal airtime, unused share handed on
                mine = np.flatnonzero(self.serving == k)
                if len(mine):
                    peak, want, share, granted = rate_one[k, mine], self.demand[mine], 1.0, np.zeros(len(mine))
                    pending = np.ones(len(mine), bool)
                    for _ in range(6):
                        slot = share / pending.sum()
                        done = pending & ((want - granted) <= peak * slot)
                        spent = np.where(done, (want - granted) / np.maximum(peak, 1e-6), np.where(pending, slot, 0))
                        granted += spent * peak
                        share -= spent.sum()
                        pending &= ~done
                        if share < 1e-3 or not pending.any():
                            break
                    self.rate_mbps[mine] = granted
            cellular = bands != "wifi"
            if cellular.any():
                self.broadcast = (power[cellular] > radio.BROADCAST_RSRP).any(0)
        if any(d.kind == "hf" and d.working for d in self.devices.values()):
            self.broadcast |= self.receiver

    # -- routing --------------------------------------------------------------------
    def _route(self):
        graph = {}
        for index, l in enumerate(self.links):
            if l["up"]:
                cost = l["latency"] + 12.0 / max(l["rate"], 1e-3) + 60.0 * l["error"] + (0 if l["type"] != "hf" else 4000.0)
                graph.setdefault(l["a"], []).append((l["b"], cost, index))
                graph.setdefault(l["b"], []).append((l["a"], cost, index))
        best, via, queue = {"CMD": 0.0}, {}, [(0.0, "CMD")]
        while queue:
            cost, node = heapq.heappop(queue)
            if cost > best.get(node, 1e18):
                continue
            for other, weight, index in graph.get(node, []):
                stick = 0.8 if (self._last_route.get(other) or (None,))[0] == node else 1.0  # hysteresis against flapping
                total = cost + weight * stick
                if total < best.get(other, 1e18):
                    best[other], via[other] = total, (node, index)
                    heapq.heappush(queue, (total, other))
        routes = {}
        for d in self.devices.values():
            if d.kind == "core":
                continue
            path, hops, node = [d.id], [], d.id
            while node in via and node != "CMD" and len(path) < 20:
                node, index = via[node]
                path.append(node)
                hops.append(index)
            routes[d.id] = {"path": path, "hops": hops} if node == "CMD" and hops else None
        settled = self.time > 3
        for name, route in routes.items():
            d, now = self.devices[name], None
            alias = lambda key: self.devices[key].name if key in self.devices else key
            if route:
                now = (route["path"][1], self.links[route["hops"][0]]["type"])
            before = self._last_route.get(name)
            if settled and d.working and now != before:
                if now and before:
                    text = f"{d.name} 改道：{alias(before[0])}（{RADIO_LABEL[before[1]]}）→ {alias(now[0])}（{RADIO_LABEL[now[1]]}）"
                    self.say(text, "warn", name)
                elif now:
                    self.say(f"{d.name} 接通：{' → '.join(alias(k) for k in route['path'])}", "good", name)
                elif before:
                    self.say(f"{d.name} 失去回传，仅能本地互通", "bad", name)
            self._last_route[name] = now
        self.routes = routes
        self._share()

    def _share(self):
        """Max-min fair sharing of the relay graph between the access stations."""
        wanted, index = {}, {name: k for k, name in enumerate(getattr(self, "stations", []))}
        for name, route in self.routes.items():
            if route and name in index:
                load = float(self.rate_mbps[self.serving == index[name]].sum())
                if load > 0:
                    wanted[name] = load
        # A relay radio is half duplex on one channel, so what runs out is airtime at each node, not
        # the rate of a single link.  The command centre has a three-sector, three-channel hub.
        def demands(hop):
            l = self.links[hop]
            if l["type"] == "mesh":
                return [((n,), 1.0 / l["rate"]) for n in (l["a"], l["b"])]
            return [((hop,), 1.0 / l["rate"])]

        budget = lambda key: 0.92 * (HUB_SECTORS if key == ("CMD",) else 1.0)
        spent, granted, active = {}, dict.fromkeys(wanted, 0.0), set(wanted)
        cost = {}
        for name in wanted:
            for hop in self.routes[name]["hops"]:
                for key, share in demands(hop):
                    cost.setdefault(name, {})[key] = cost.setdefault(name, {}).get(key, 0.0) + share
        for _ in range(len(wanted) + 1):
            if not active:
                break
            pull = {}
            for name in active:
                for key, share in cost[name].items():
                    pull[key] = pull.get(key, 0.0) + share
            step = max(min([(budget(k) - spent.get(k, 0.0)) / v for k, v in pull.items()] + [wanted[n] - granted[n] for n in active]), 0.0)
            for name in active:
                granted[name] += step
            for key, share in pull.items():
                spent[key] = spent.get(key, 0.0) + step * share
            full = {k for k in pull if budget(k) - spent[k] < 1e-6}
            active = {n for n in active if wanted[n] - granted[n] > 1e-6 and not full.intersection(cost[n])}
        used = [0.0] * len(self.links)
        for name, mbps in granted.items():
            for hop in self.routes[name]["hops"]:
                used[hop] += mbps
        for k, l in enumerate(self.links):
            l["load"] = used[k]
            keys = [(l["a"],), (l["b"],)] if l["type"] == "mesh" else [(k,)]
            l["utilisation"] = min(max(spent.get(key, 0.0) / budget(key) for key in keys), 1.0)
        self.flows = {n: {"wanted": wanted[n], "granted": granted[n]} for n in wanted}

    def _hop_latency(self, link):
        u = min(link.get("utilisation", 0.0), 0.97)
        return link["latency"] + (12.0 / max(link["rate"], 1e-3)) * u / (1 - u) * 0.5

    def path_metrics(self, name):
        route = self.routes.get(name)
        if not route:
            return None
        hops = [self.links[h] for h in route["hops"]]
        ok = math.prod(1 - l["error"] for l in hops)
        # mission video is admitted ahead of public traffic, so at least a tenth of every hop stays reachable
        spare = min(l["rate"] * max(1 - l.get("utilisation", 0.0), 0.1) for l in hops)
        latency = sum(self._hop_latency(l) for l in hops)
        return {"path": route["path"], "types": [l["type"] for l in hops], "latency": latency, "error": 1 - ok,
                "capacity": min(l["rate"] for l in hops), "spare": spare, "tcp": tcp_goodput(spare, 2 * latency, 1 - ok)}

    # -- indicators -------------------------------------------------------------------
    def _measure(self):
        names = getattr(self, "stations", [])
        n = max(len(self.ux), 1)
        backhauled = np.array([self.routes.get(s) is not None for s in names] + [False])
        served = self.serving >= 0
        outside = served & backhauled[self.serving]
        scale = np.array([self.flows[s]["granted"] / self.flows[s]["wanted"] if s in self.flows else 0.0 for s in names] + [0.0])
        delivered = self.rate_mbps * scale[self.serving] * served
        hf_only = np.array([self.routes.get(s) is not None and self.links[self.routes[s]["hops"][0]]["type"] == "hf" for s in names] + [False])
        broad = outside & ~hf_only[self.serving]
        self.level = np.where(broad, 3, np.where(served, 2, np.where(self.broadcast, 1, 0))).astype(np.uint8)
        rescuers = self.rescuer
        paths = [self.path_metrics(s) for s in names]
        access = [WIFI_RTT if self.devices[s].cell == "wifi6" else CELL_RTT for s in names]
        weight = np.bincount(self.serving[broad], minlength=max(len(names), 1)) if broad.any() else np.zeros(max(len(names), 1), int)
        latency = np.repeat([a + 2 * m["latency"] if m else np.nan for a, m in zip(access, paths)] or [np.nan], weight[: max(len(names), 1)])
        radio_links = [l for l in self.links if l["type"] == "mesh" and l["up"]]
        busy = [l["utilisation"] for l in self.links if l["type"] != "fiber" and l.get("load", 0) > 0]
        self.kpi = {
            "coverage": float(broad.mean()), "served": int(broad.sum()), "local_only": int((served & ~broad).sum()), "users": int(n),
            "broadcast": float((self.broadcast | served).mean()), "rescuer": float(broad[rescuers].mean()) if rescuers.any() else None,
            "throughput": float(delivered.sum()), "demand": float(self.demand.sum()), "satisfied": float(np.minimum(delivered / self.demand, 1)[broad].mean()) if broad.any() else 0.0,
            "latency": float(np.median(latency)) if len(latency) else None, "utilisation": float(np.mean(busy)) if busy else 0.0,
            "stations": len(names), "isolated": int(sum(self.routes.get(s) is None for s in names)), "links": len(radio_links), "phase": self.phase,
            "recovery_seconds": self.recovery.get("seconds"),
        }
        self.delivered = delivered
        if self.recovery.get("struck") is not None and self.recovery.get("seconds") is None and self.phase in ("deploying", "recovery"):
            if self.kpi["coverage"] >= self.recovery["goal"]:
                self.recovery["seconds"] = round(self.time - self.recovery["struck"], 1)
                self.phase = "recovery"
                self.say(f"覆盖率恢复到 {self.kpi['coverage']:.0%}，用时 {self.recovery['seconds']:.0f} 秒（仿真时间）", "good")
        if self.time - self._history_clock >= 1.0 or self._history_clock > self.time:
            self._history_clock = self.time
            self.history.append([round(self.time, 1), round(self.kpi["coverage"], 4), round(self.kpi["broadcast"], 4), round(self.kpi["throughput"], 2),
                                 round(self.kpi["latency"] or 0, 1), {"normal": 0, "damaged": 1, "deploying": 2, "recovery": 3}[self.phase],
                                 *np.bincount(self.level, minlength=4).tolist(), *self._severity()])

    def _severity(self):
        """What drives the disaster and what it does, for the time line: rain, wind or shaking; depth or collapsed houses."""
        g, kind = self.hazard_state(), self.hazard.kind
        driver = {"typhoon": g["wind"], "earthquake": 100 * g["shaking"]}.get(kind, g["rain"])
        return round(driver, 1), g["collapsed"] if kind == "earthquake" else g["depth"]

    # -- operator actions ----------------------------------------------------------------
    def command(self, message: dict) -> str:
        action = str(message.get("cmd", ""))
        handler = getattr(self, f"_cmd_{action}", None)
        if handler is None:
            raise ValueError(f"未知指令：{action}")
        return handler(message) or "ok"

    def _device(self, message, kinds=None) -> Device:
        d = self.devices.get(str(message.get("id", "")))
        if d is None:
            raise ValueError("设备不存在")
        if kinds and d.kind not in kinds:
            raise ValueError(f"{d.name} 不支持该操作")
        return d

    @staticmethod
    def _number(message, key, low, high):
        try:
            value = float(message[key])
        except (TypeError, ValueError):
            value = math.nan
        if not math.isfinite(value):
            raise ValueError(f"参数 {key} 必须是数字")
        return min(max(value, low), high)

    def _cmd_pause(self, m):
        self.paused = bool(m.get("on", True))

    def _cmd_rate(self, m):
        self.rate = self._number(m, "value", 0.25, 16)

    def _cmd_rain(self, m):
        value = self._number(m, "value", 0, 210)
        if not self.hazard.set_rain(value):
            raise ValueError("只有暴雨和台风场景可以改变降雨")
        self.say(f"降雨强度改为 {value:.0f} mm/h，积水按新雨强续算", "warn")

    def _cmd_move(self, m):
        d = self._device(m, ("uav", "vehicle", "manpack", "wifi", "sat", "leo", "hf", "micro"))
        if d.status not in ("active", "transit"):
            raise ValueError(f"{d.name} 当前不可操控")
        axes = [float(np.clip(float(m.get(k, 0)), -1, 1)) for k in ("forward", "right", "up", "yaw")]
        d.manual, d.manual_until, d.speed = axes, self.time + 0.45 * max(self.rate, 1), float(np.clip(float(m.get("speed", 0.5)), 0, 1))

    def _cmd_goto(self, m):
        d = self._device(m, tuple(k for k in KINDS if k not in ("core", "macro")))
        x, y = (self._number(m, k, 5, self.scene.size - 5) for k in ("x", "y"))
        if d.kind != "uav" and (self.scene.is_water(x, y) or self.closed(x, y)):
            raise ValueError("目标点被水淹没，地面设备无法到达")
        if not d.powered or d.status == "offline":
            raise ValueError(f"{d.name} 已离线")
        z = self._number(m, "agl", 20, 300) if m.get("agl") is not None else max(d.agl, 60.0) if d.kind == "uav" else d.agl
        d.status, d.manual = "transit" if d.kind != "uav" or d.agl < 20 else "active", None
        self.send(d, x, y, z)
        self.say(f"{d.name} 前往 ({x:.0f}, {y:.0f})", device=d.id)

    def _cmd_altitude(self, m):
        d = self._device(m, ("uav",))
        d.target = (d.x, d.y, self._number(m, "value", 20, 300))

    def _cmd_takeoff(self, m):
        d = self._device(m, ("uav",))
        if d.agl > 10:
            raise ValueError(f"{d.name} 已在空中")
        d.powered, d.battery, d.status, d.target = True, max(d.battery, 60.0), "transit", (d.x, d.y, 120.0)
        self.say(f"{d.name} 起飞", device=d.id)

    def _cmd_land(self, m):
        d = self._device(m, ("uav",))
        d.status, d.target, d.manual = "returning", (d.x, d.y, 0.5), None
        self.say(f"{d.name} 就地降落", device=d.id)

    def _cmd_home(self, m):
        d = self._device(m, ("uav",))
        d.status, d.target, d.manual = "returning", (*d.home, 60.0), None
        self.say(f"{d.name} 返航", device=d.id)

    def _cmd_hover(self, m):
        d = self._device(m, ("uav",))
        d.target, d.manual, d.status = None, None, "active"

    def _cmd_power(self, m):
        d = self._device(m)
        if d.kind == "core":
            raise ValueError("指挥中心不能断电")
        d.powered = bool(m.get("on"))
        d.status = "active" if d.powered else "offline"
        self._user_clock = -1e9
        self.say(f"{d.name} {'恢复供电' if d.powered else '断电离线'}", "good" if d.powered else "bad", d.id)

    def _cmd_fiber(self, m):
        d = self._device(m, ("macro",))
        d.fiber = bool(m.get("on"))
        self.say(f"{d.name} 光缆{'恢复' if d.fiber else '中断'}", "good" if d.fiber else "bad", d.id)

    def _cmd_add(self, m):
        kind = str(m.get("kind", ""))
        if kind in ("core",) or kind not in KINDS:
            raise ValueError("不支持的设备类型")
        x, y = (self._number(m, k, 5, self.scene.size - 5) for k in ("x", "y"))
        if kind != "uav" and (self.scene.is_water(x, y) or self.closed(x, y)):
            raise ValueError("该处被水淹没，地面设备无法展开")
        start = (self.core.x + self.rng.uniform(-40, 40), self.core.y - 70)
        d = self.add(kind, *start, origin="added", status="transit")
        if kind == "uav":
            d.agl = 1.0
        d.home = start
        self.send(d, x, y, KINDS[kind][3])
        self.plan.append({"id": d.id, "x": x, "y": y, "agl": KINDS[kind][3]})
        self.say(f"增派 {d.name}，前往 ({x:.0f}, {y:.0f})", "info", d.id)
        return d.id

    def _cmd_remove(self, m):
        d = self._device(m)
        if d.origin != "added":
            raise ValueError("只能撤收增派的设备")
        del self.devices[d.id]
        self._user_clock = -1e9
        self.say(f"{d.name} 已撤收")

    def _cmd_rehearse(self, m):
        """Play the whole event: normal service, strike, staged deployment, recovery."""
        self.schedule.clear()
        self.history.clear()
        self.time, self.phase, self.recovery = 0.0, "normal", {}
        self.lanes.clear()
        self._user_clock = self._history_clock = -1e9
        self.shadow.clear()
        for name in [d.id for d in self.devices.values() if d.origin == "added"]:
            del self.devices[name]
        for d in self.devices.values():
            d.battery, d.target, d.manual, d.way = 100.0, None, None, []
            if d.origin == "residual" or d.kind == "macro":
                d.powered, d.status = True, "active"
                if d.kind == "macro":
                    d.fiber = True
            elif d.kind != "core":
                d.status, d.x, d.y = "standby", self.core.x + self.rng.uniform(-60, 60), self.core.y - 75 + self.rng.uniform(-10, 10)
                d.home = (d.x, d.y)
                if d.kind == "uav":
                    d.agl = 1.0
        self.hazard.rewind()
        self.say("推演开始：灾前网络正常运行")
        heapq.heappush(self.schedule, (8.0, 0, self._strike))
        return "rehearse"

    def _strike(self):
        before = self.kpi.get("coverage", 0.0)
        self.phase = "damaged"
        self.recovery = {"struck": self.time, "seconds": None, "goal": max(0.9 * before, 0.5), "before": before}
        self.say({"typhoon": "台风逼近，海水开始上涨", "flood": "堤防告急", "earthquake": "地震发生", "rainstorm": "特大暴雨开始", "debris_flow": "山洪泥石流暴发"}[self.scene.disaster], "bad")
        self._user_clock = -1e9

    def _respond(self):
        """The worst is over: equipment leaves the depot in the planned order."""
        self.phase, self.responded = "deploying", self.time
        self.say("灾情趋稳，应急通信力量出动", "good")
        for order, spot in enumerate(self.plan):
            heapq.heappush(self.schedule, (self.time + 3 + 6 * order, order + 1, lambda s=spot: self._dispatch(s)))

    def _dispatch(self, spot):
        d = self.devices.get(spot["id"])
        if d is None:
            return
        if d.kind == "uav" and self.hazard.wind > FLIGHT_WIND:
            self.say(f"风速 {self.hazard.wind:.0f} m/s，{d.name} 暂缓升空", "warn", d.id)
            heapq.heappush(self.schedule, (self.time + 12, id(d), lambda: self._dispatch(spot)))
            return
        d.status = "transit"
        self.send(d, spot["x"], spot["y"], spot["agl"])
        self.say(f"{d.name} 出动", "info", d.id)

    def optimise(self):
        """Hill-climb the hover points of airborne stations for people served, seats included.  Returns moves, applies none."""
        flying = [d for d in self.devices.values() if d.kind == "uav" and d.working and d.agl > 20]
        if not flying:
            raise ValueError("没有在空的无人机基站")
        stations = [d for d in self._stations() if d not in flying] + flying
        first = len(stations) - len(flying)
        users = np.c_[self.ux, self.uy, self.scene.ground(self.ux, self.uy) + 1.5]
        power = self.coverage_matrix(stations).copy()
        routed = np.array([self.routes.get(d.id) is not None for d in stations])
        relays = [d for d in self.devices.values() if d.working and "mesh" in d.radios and d not in flying]
        places, air = np.array([self.position(d) for d in relays]).reshape(-1, 3), np.zeros(len(relays), bool)

        def linked(point):
            if not len(relays):
                return True
            _, snr, _, _ = radio.mesh_budget(self.scene, np.repeat(point[None], len(relays), 0), places, ~air, air)
            return bool((snr > 9).any())

        def value(levels):
            serving = self._associate(stations, levels, routed)[0]
            online = (serving >= 0) & np.append(routed, False)[serving]
            return float((self.priority * online).sum() + 0.02 * np.clip(levels.max(0) + 118, 0, 40).sum() / 40), int(online.sum())

        spots = [self.position(d) for d in flying]
        (current, before), after = value(power), None
        for reach in (420.0, 210.0, 100.0):
            for _ in range(2):
                moved = False
                for k in range(len(flying)):
                    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                        option = spots[k] + [reach * math.cos(a), reach * math.sin(a), 0]
                        if not (30 < option[0] < self.scene.size - 30 and 30 < option[1] < self.scene.size - 30):
                            continue
                        option[2] = float(self.scene.ground(option[0], option[1])) + 120.0
                        trial = power.copy()
                        trial[first + k] = radio.cell_rsrp(self.scene, option, users, radio.CELLS[flying[k].cell], True)[0]
                        score, online = value(trial)
                        if score > current + 0.5 and linked(option):
                            current, after, power, spots[k], moved = score, online, trial, option, True
                if not moved:
                    break
        return [{"id": d.id, "x": float(p[0]), "y": float(p[1]), "agl": 120.0} for d, p in zip(flying, spots)], before, before if after is None else after

    def apply_moves(self, moves, start, end):
        for m in moves:
            d = self.devices.get(m["id"])
            if d and d.working:
                d.target, d.manual = (m["x"], m["y"], m["agl"]), None
                for p in self.plan:
                    if p["id"] == d.id:
                        p.update(x=m["x"], y=m["y"], agl=m["agl"])
        self.say(f"机位寻优完成：预计在线 {start} → {end} 人，{len(moves)} 架无人机正在调整" if end > start else "机位寻优完成：当前机位已接近最优", "good")

    # -- analysis: nothing below changes the situation --------------------------------------
    def signal_field(self, n=96):
        """Street-level RSRP of stations with and without a way out, 0 = -125 dBm, 255 = -61 dBm.

        Only stations that moved are recomputed.  ``field_version`` tells the server when to resend.
        """
        axis = (np.arange(n) + 0.5) * self.scene.size / n
        x, y = (v.ravel() for v in np.meshgrid(axis, axis))
        points, live, changed = None, {}, False
        for d in self._stations():
            place, kept = self.position(d), self._field.get(d.id)
            if kept is None or kept[1] != d.cell or np.abs(kept[0] - place).max() > 22.0:
                if points is None:
                    points = np.c_[x, y, self.scene.ground(x, y) + 1.5]
                row = radio.cell_rsrp(self.scene, place, points, radio.CELLS[d.cell], d.airborne)[0]
                self._field[d.id] = kept = (place, d.cell, row)
                changed = True
            live[d.id] = (kept[2], self.routes.get(d.id) is not None)
        key = tuple(sorted((k, v[1]) for k, v in live.items()))
        if changed or key != getattr(self, "_field_key", None):
            self._field_key = key
            out, local = np.full(n * n, -200.0), np.full(n * n, -200.0)
            for row, routed in live.values():
                np.maximum(out if routed else local, row, out=out if routed else local)
            level = np.stack([np.clip((v + 125) * 4, 0, 255).astype(np.uint8) for v in (out, local)], axis=1)
            self._field_data = {"type": "field", "n": n, "data": base64.b64encode(level.tobytes()).decode(), "area": round(float((out > radio.ATTACH_RSRP).mean()), 4)}
            self.field_version += 1
        return self._field_data

    def probe(self, x, y):
        """What a phone at this spot would receive."""
        point = np.array([[x, y, float(self.scene.ground(x, y)) + 1.5]])
        heard = []
        for d in self._stations():
            power, los = radio.cell_rsrp(self.scene, self.position(d), point, radio.CELLS[d.cell], d.airborne)
            heard.append({"id": d.id, "name": d.name, "rsrp": round(float(power[0]), 1), "los": bool(los[0]), "routed": self.routes.get(d.id) is not None,
                          "distance": round(math.hypot(d.x - x, d.y - y))})
        heard.sort(key=lambda h: -h["rsrp"])
        return {"x": round(x), "y": round(y), "ground": round(float(self.scene.ground(x, y)), 1), "surface": round(float(self.scene.surface(x, y)), 1), "water": bool(self.scene.is_water(x, y)),
                "heard": heard[:5], "usable": bool(heard and heard[0]["rsrp"] > radio.ATTACH_RSRP), "limit": radio.ATTACH_RSRP}

    def _online(self, stations, power, routed):
        """Mask of people with broadband that reaches the command centre."""
        if not stations:
            return np.zeros(len(self.ux), bool)
        serving = self._associate(stations, np.asarray(power), routed)[0]
        return (serving >= 0) & np.append(np.asarray(routed, bool), False)[serving]

    def preview(self, name, x, y, agl=None):
        """People gained and lost if one device stood somewhere else, before anybody moves it."""
        d = self.devices[name]
        x, y = float(np.clip(x, 5, self.scene.size - 5)), float(np.clip(y, 5, self.scene.size - 5))
        blocked = d.kind != "uav" and bool(self.scene.is_water(x, y) or self.closed(x, y))
        ghost = Device(id=d.id, kind=d.kind, x=x, y=y, agl=float(agl) if agl is not None else d.agl, cell=d.cell, max_users=d.max_users)
        place = self.position(ghost)
        links = [(o, radio.mesh_budget(self.scene, place, self.position(o), ghost.airborne, o.airborne)) for o in self.devices.values() if o.id != name and o.working and "mesh" in o.radios] if "mesh" in d.radios else []
        best = max(links, key=lambda item: float(item[1][1]), default=None)
        connected = any(r in d.radios for r in ("fiber", "geo", "leo")) or (best is not None and float(best[1][1]) > 2.0)
        result = {"id": name, "x": round(x), "y": round(y), "blocked": blocked, "connected": bool(connected), "uplink": self.devices[best[0].id].name if best else None,
                  "uplink_snr": round(float(best[1][1]), 1) if best else None, "gain": 0, "loss": 0, "total": None}
        if d.cell:
            stations = self._stations()
            power, routed = self.coverage_matrix(stations), [self.routes.get(s.id) is not None for s in stations]
            before = self._online(stations, power, routed)
            users = np.c_[self.ux, self.uy, self.scene.ground(self.ux, self.uy) + 1.5]
            mine = radio.cell_rsrp(self.scene, place, users, radio.CELLS[d.cell], ghost.airborne)[0]
            others = [k for k, s in enumerate(stations) if s.id != name]
            after = self._online([stations[k] for k in others] + [ghost], np.vstack([power[others], mine[None]]), [routed[k] for k in others] + [bool(connected and not blocked)])
            result.update(gain=int((after & ~before).sum()), loss=int((before & ~after).sum()), total=int(after.sum()), users=len(self.ux))
        return result

    def profile(self, a, b, n=110):
        """Terrain and buildings between two devices, with the ray, its first Fresnel zone and the losses."""
        da, db = self.devices[a], self.devices[b]
        link = next((l for l in self.links if {l["a"], l["b"]} == {a, b} and l["type"] in ("mesh", "fiber", "hf")), None)
        pa, pb = self.position(da), self.position(db)
        t = np.linspace(0, 1, n)
        x, y = pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t
        length = max(float(math.hypot(pb[0] - pa[0], pb[1] - pa[1])), 1.0)
        ray = pa[2] + (pb[2] - pa[2]) * t
        surface, wave = self.scene.surface(x, y), 0.299792458 / radio.MESH["fc"]
        zone = np.sqrt(np.maximum(wave * t * (1 - t) * length, 0))
        clear = (t * length > 12) & ((1 - t) * length > 12)
        margin = np.where(clear, ray - surface, 1e6)
        k = int(margin.argmin())
        intrusion = max(-float(margin[k]), 0.0)
        # the 0.6 rule: a path counts as open when 60 % of the first Fresnel zone is free
        openness = float(np.min(np.where(clear, (ray - surface) / np.maximum(zone, 0.5), 9.0)))
        return {"a": a, "b": b, "names": [da.name, db.name], "length": round(length, 1), "ground": self.scene.ground(x, y).round(1).tolist(), "surface": surface.round(1).tolist(), "ray": ray.round(1).tolist(),
                "zone": zone.round(2).tolist(), "worst": {"at": round(float(t[k]) * length, 1), "margin": round(float(margin[k]), 1)}, "open": openness >= 0.6, "clear": openness >= 0,
                "diffraction": round(float(radio.knife_edge(np.array(intrusion), t[k], length, radio.MESH["fc"])), 1) if intrusion > 0 else 0.0,
                "raise": round(self._raise_needed(ray, surface, zone, t, clear), 1), "fc": radio.MESH["fc"], "type": link["type"] if link else None}

    @staticmethod
    def _raise_needed(ray, surface, zone, t, clear):
        """Metres the first end must climb for 60 % Fresnel clearance; the far end stays where it is."""
        short = np.where(clear & (t < 0.97), (surface + 0.6 * zone - ray) / np.maximum(1 - t, 0.03), 0.0)
        return max(float(short.max()), 0.0)

    def resilience(self):
        """Remove every device in turn and count who would lose broadband.  Relays take their dependants down too."""
        stations = self._stations()
        if not stations:
            return {"base": 0, "users": len(self.ux), "items": []}
        power = self.coverage_matrix(stations)
        base = self._online(stations, power, [self.routes.get(s.id) is not None for s in stations])
        items = []
        for d in self.devices.values():
            if d.kind == "core" or not d.working:
                continue
            graph = {}
            for l in self.links:
                if l["up"] and l["type"] != "hf" and d.id not in (l["a"], l["b"]):
                    graph.setdefault(l["a"], []).append(l["b"])
                    graph.setdefault(l["b"], []).append(l["a"])
            reached, stack = {"CMD"}, ["CMD"]
            while stack:
                for other in graph.get(stack.pop(), []):
                    if other not in reached:
                        reached.add(other)
                        stack.append(other)
            keep = [k for k, s in enumerate(stations) if s.id != d.id]
            left = self._online([stations[k] for k in keep], power[keep], [stations[k].id in reached for k in keep])
            stranded = [s.name for s in stations if s.id != d.id and s.id not in reached and self.routes.get(s.id) is not None]
            items.append({"id": d.id, "name": d.name, "kind": d.kind, "lost": int((base & ~left).sum()), "rescuers": int((base & ~left & self.rescuer).sum()), "stranded": stranded})
        items.sort(key=lambda item: (-item["lost"], item["id"]))
        return {"base": int(base.sum()), "users": len(self.ux), "items": items}

    # -- payloads -----------------------------------------------------------------------
    def hazard_state(self):
        key = (self.hazard.version, int(self.time))
        if key != self._gauge_key:
            self._gauge_key = key
            self.trapped = int((self.hazard.at(self.ux, self.uy) > PEOPLE_LIMIT).sum()) if self.hazard.kind != "earthquake" else int(np.isin(self.house, np.flatnonzero(self.hazard.collapse >= 4)).sum())
            since = self.time - self.responded if self.phase in ("deploying", "recovery") else 0.0
            self._gauges = {**self.hazard.gauges(), "trapped": self.trapped, "live": self.hazard.live is not None, "event": round(self.hazard.clock + since)}
        return self._gauges

    def depth_payload(self):
        return {"type": "hazard", "clock": round(self.hazard.clock), "depth": base64.b64encode(pack_depth(self.hazard.depth).tobytes()).decode()}

    @staticmethod
    def _video(metrics):
        """The best mission video a path still carries: bit rate, profile, picture size, frames per second, loss."""
        if metrics is None:
            return None
        available = metrics["spare"]
        pick = next((v for v in VIDEO if v[0] <= available), None)
        return {"available": round(available, 3), "bitrate": pick[0] if pick else 0.0, "profile": pick[1] if pick else "无法承载", "width": pick[2] if pick else 0, "height": pick[3] if pick else 0,
                "fps": round(pick[4] * (1 - metrics["error"]) ** 6, 1) if pick else 0.0, "loss": round(metrics["error"], 5)}

    def state_payload(self, focus=None, since=0):
        devices = []
        load = {name: int((self.serving == k).sum()) for k, name in enumerate(getattr(self, "stations", []))}
        for d in self.devices.values():
            p = self.position(d)
            route = self.path_metrics(d.id) if d.kind != "core" else None
            devices.append({"id": d.id, "name": d.name, "kind": d.kind, "label": d.label, "origin": d.origin, "x": round(d.x, 1), "y": round(d.y, 1), "z": round(float(p[2]), 1), "agl": round(d.agl, 1),
                            "heading": round(d.heading, 1), "status": d.status, "working": d.working, "powered": d.powered, "fiber": d.fiber, "battery": round(d.battery, 1), "users": load.get(d.id, 0),
                            "max_users": (d.max_users or radio.CELLS[d.cell].max_users) if d.cell else 0, "cell": radio.CELLS[d.cell].label if d.cell else None, "radios": list(d.radios),
                            "routed": route is not None or d.kind == "core", "rtt": round(2 * route["latency"], 1) if route else None, "video": self._video(route) if d.working and d.kind in ("uav", "vehicle", "macro") else None, "rate": round(self.flows.get(d.id, {}).get("granted", 0.0), 2), "speed": round(math.hypot(*d.velocity), 1), "target": [round(v, 1) for v in d.target] if d.target else None})
        routed = {h for r in self.routes.values() if r for h in r["hops"]}
        shown = [{"a": l["a"], "b": l["b"], "type": l["type"], "used": k in routed, "los": l["los"], "rate": round(l["rate"], 3), "load": round(l.get("load", 0), 2), "snr": round(l["snr"], 1)}
                 for k, l in enumerate(self.links) if l["up"] and (k in routed or l["type"] != "mesh" or l["snr"] > 6)]
        return {"type": "state", "t": round(self.time, 2), "rate": self.rate, "paused": self.paused, "rain": self.rain, "hazard": self.hazard_state(), "phase": self.phase, "kpi": self.kpi, "devices": devices, "links": shown,
                "log": [e for e in self.log if e["seq"] > since], "focus": self.focus_payload(focus) if focus in self.devices else None}

    def focus_payload(self, name):
        d, rows = self.devices[name], []
        for l in self.links:
            if name in (l["a"], l["b"]):
                mine = l["a"] == name
                rows.append({"peer": l["b"] if mine else l["a"], "type": l["type"], "distance": round(l["distance"], 1), "peer_rx": round(l["rx_ab"] if mine else l["rx_ba"], 1),
                             "own_rx": round(l["rx_ba"] if mine else l["rx_ab"], 1), "snr": round(l["snr"], 1), "los": l["los"], "rate": round(l["rate"], 4), "error": round(l["error"], 5),
                             "latency": round(self._hop_latency(l), 2), "up": l["up"], "utilisation": round(l.get("utilisation", 0), 3), "fade": round(l["fade"], 1) if "fade" in l else None})
        on_path = set()
        route = self.routes.get(name)
        if route:
            on_path = {route["path"][1]}
        for r in rows:
            r["on_path"] = r["peer"] in on_path and r["type"] == self.links[route["hops"][0]]["type"]
        rows.sort(key=lambda r: (not r["on_path"], not r["up"], -r["snr"]))
        metrics = self.path_metrics(name) if name != "CMD" else None
        video = self._video(metrics)
        access = None
        names = getattr(self, "stations", [])
        if name in names:
            m = self.serving == names.index(name)
            flow = self.flows.get(name, {"wanted": 0, "granted": 0})
            access = {"users": int(m.sum()), "rsrp": round(float(np.median(self.rsrp[m])), 1) if m.any() else None, "sinr": round(float(np.median(self.sinr[m])), 1) if m.any() else None,
                      "wanted": round(flow["wanted"], 2), "granted": round(flow["granted"], 2), "rescuers": int((m & self.rescuer).sum())}
        return {"id": name, "links": rows, "route": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in metrics.items()} if metrics else None, "video": video, "access": access}

    def users_payload(self):
        extent = self.scene.size
        packed = np.empty((len(self.ux), 2), "<u2")
        packed[:, 0], packed[:, 1] = np.round(self.ux / extent * 65535), np.round(self.uy / extent * 65535)
        return {"type": "users", "n": len(self.ux), "xy": base64.b64encode(packed.tobytes()).decode(), "level": base64.b64encode(self.level.tobytes()).decode(),
                "serving": base64.b64encode(np.where(self.serving < 0, 255, self.serving).astype(np.uint8).tobytes()).decode(), "stations": getattr(self, "stations", []), "house": base64.b64encode(self.house.astype("<i2").tobytes()).decode(),
                "rescuer": np.flatnonzero(self.rescuer).tolist()}


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

def _site(world, kind, x, y):
    """Nearest sensible spot: vehicles park at the kerb, everything else stays off the carriageway, nothing in the water."""
    scene = world.scene
    if kind == "uav":
        return float(np.clip(x, 20, scene.size - 20)), float(np.clip(y, 20, scene.size - 20))
    x, y = scene.dry(x, y) if kind == "macro" else world.dry(x, y)
    street = scene.nearest_street(x, y)
    if street is None:
        return x, y
    (sx, sy), a, b = street
    want = 5.0 if kind == "vehicle" else 16.0
    gap, along = math.hypot(x - sx, y - sy), math.dist(a, b) or 1.0
    if kind != "vehicle" and gap >= want or gap > 60:
        return x, y
    nx, ny = -(b[1] - a[1]) / along, (b[0] - a[0]) / along
    side = 1.0 if (x - sx) * nx + (y - sy) * ny >= 0 else -1.0
    return (scene.dry if kind == "macro" else world.dry)(sx + side * want * nx, sy + side * want * ny)


def _command_centre(world):
    home = next(m for m in world.scene.landmarks if m["use"] == "command")
    if world.scene.info.get("dike"):  # the farmland drowns; the post stands on the dike, well away from the breach
        bx, by = world.scene.info["breach"]
        spots = [(x, y) for x, y in _densify(world.scene.info["dike"]) if 60 < x < world.scene.size - 60 and 60 < y < world.scene.size - 60 and math.hypot(x - bx, y - by) > 700]
        x, y = max(spots, key=lambda p: -abs(math.hypot(p[0] - bx, p[1] - by) - 900))
        home = {**home, "x": x, "y": y}
    roof = float(world.scene.surface(home["x"], home["y"]) - world.scene.ground(home["x"], home["y"]))
    world.add("core", home["x"], home["y"], origin="residual", agl=max(roof, 0) + 12.0)
    return home


def _densify(line, step=30.0):
    for (ax, ay), (bx, by) in zip(line[:-1], line[1:]):
        for t in np.arange(0, 1, step / max(math.dist((ax, ay), (bx, by)), step)):
            yield ax + (bx - ax) * t, ay + (by - ay) * t


def _public_network(world):
    """Base stations that stood before the event, on high roofs near the people.

    Positions are ours.  The share that fails is the reported one; which ones fail, when and why is decided by the hazard."""
    scene, event, hazard = world.scene, world.scene.event, world.hazard
    count, houses = event["sites"], scene.buildings
    for cx, cy in _demand_centres(world, count):
        taken = [(d.x, d.y) for d in world.devices.values()]
        clear = np.min([np.hypot(houses[:, 0] - tx, houses[:, 1] - ty) for tx, ty in taken], axis=0) > 120
        near = np.flatnonzero((np.hypot(houses[:, 0] - cx, houses[:, 1] - cy) < 190) & (houses[:, 4] > 9) & (houses[:, 6] < 4) & clear)
        if len(near):
            best = near[houses[near, 4].argmax()]
            x, y, agl = float(houses[best, 0]), float(houses[best, 1]), 12.0
        else:
            (x, y), agl = _site(world, "macro", cx, cy), 32.0
        world.add("macro", x, y, origin="deployed", fiber=True, agl=agl, label="宏基站", max_users=max(260, round(1.25 * len(world.ux) / count)))
    stations = [d for d in world.devices.values() if d.kind == "macro"]
    end, danger = hazard.plan["response_h"] * 3600.0, []
    for k, d in enumerate(stations):
        moment, cause, score = hazard.reaches(d.x, d.y, SITE_LIMIT)
        danger.append((score + 1e-3 * ((k * 7) % 5), moment, cause, d))
    danger.sort(key=lambda item: -item[0])
    failing = danger[: round(count * event["lost_share"])]
    grid = [item for item in failing if item[1] is None]  # not hit itself, but the feeder that supplies it is
    for order, (_, moment, cause, d) in enumerate(failing):
        if moment is None:
            moment, cause = end * (0.45 + 0.4 * grid.index(failing[order]) / max(len(grid), 1)) if hazard.kind != "earthquake" else 4.0 + 2.5 * order, "供电和光缆中断"
        world.fate[d.id] = (min(moment, end * 0.98), cause)
    for d in stations:
        if d.id in world.fate:
            d.powered, d.status, d.fiber, d.note = False, "offline", False, world.fate[d.id][1]
        else:
            d.origin = "residual"


def standard_world(disaster="typhoon", users=1500, seed=20) -> World:
    """A real place on the day it was hit: its terrain, buildings and streets, 1500 residents and 20 rescuers."""
    scene = shared_scene(disaster, seed)
    world = World(scene, f"{scene.event['title']} · {scene.info['place']}", {"kind": "standard", "id": disaster}, seed=seed)
    home = _command_centre(world)
    rng = np.random.default_rng([seed, 5])
    houses = scene.buildings
    # people follow floor space; homes count fully, shops and offices less
    share = np.select([np.isin(houses[:, 5], (0, 2)), houses[:, 5] == 1, houses[:, 5] == 4], [1.0, 0.35, 0.25], 0.12)
    cells = np.flatnonzero(scene.footprint.ravel())
    owner = scene.footprint.ravel()[cells].astype(int) - 1
    weight = share[owner] * np.maximum(houses[owner, 4], 3.0) * (houses[owner, 6] < 4)
    side = scene.footprint.shape[0]
    shelters = [m for m in scene.landmarks if m["use"] in ("school", "stadium", "hospital")] or [home]
    people = users - 20
    sheltered = int(people * 0.25)
    pick = rng.choice(cells, people - sheltered + 20, p=weight / weight.sum())
    x, y = (pick % side + rng.random(len(pick))) * scene.dsm_step, (pick // side + rng.random(len(pick))) * scene.dsm_step
    camp = [shelters[k % len(shelters)] for k in range(sheltered)]
    x = np.r_[x[: people - sheltered], [m["x"] for m in camp] + rng.normal(0, 38, sheltered), x[people - sheltered:]]
    y = np.r_[y[: people - sheltered], [m["y"] for m in camp] + rng.normal(0, 38, sheltered), y[people - sheltered:]]
    # assumed traffic: residents mostly text, voice and low-rate video (mean about 0.2 Mbit/s); every rescuer streams 720p
    demand = np.r_[np.clip(rng.lognormal(-1.95, 0.8, people), 0.03, 4.0), np.full(20, 4.0)]
    world.set_users(x, y, demand, kind=np.r_[np.zeros(people, bool), np.ones(20, bool)])
    _public_network(world)

    clusters = _demand_centres(world, 9)
    far = sorted(clusters, key=lambda c: -math.hypot(c[0] - home["x"], c[1] - home["y"]))
    camps = [m for m in shelters if m is not home] or [{"x": clusters[-1][0], "y": clusters[-1][1]}]
    clinic = next((m for m in scene.landmarks if m["use"] == "hospital"), camps[0])
    plan = [("uav", clusters[0]), ("uav", clusters[1]), ("vehicle", (clinic["x"], clinic["y"])), ("uav", clusters[2]), ("wifi", (camps[0]["x"], camps[0]["y"])), ("manpack", far[2]), ("uav", clusters[3]),
            ("wifi", (camps[-1]["x"] + 30, camps[-1]["y"])), ("sat", far[0]), ("leo", far[1]), ("hf", far[3])]
    for kind, spot in plan:
        _place(world, kind, *_site(world, kind, *spot))
    _settle(world)
    return world


def _demand_centres(world, count):
    """Weighted k-means over people not served by the surviving station."""
    points, rng = np.c_[world.ux, world.uy], np.random.default_rng(world.seed)
    centres = points[rng.choice(len(points), count, replace=False)]
    for _ in range(25):
        owner = np.hypot(points[:, None, 0] - centres[None, :, 0], points[:, None, 1] - centres[None, :, 1]).argmin(1)
        centres = np.array([points[owner == k].mean(0) if (owner == k).any() else centres[k] for k in range(count)])
    size = np.bincount(owner, minlength=count)
    return [tuple(centres[k]) for k in np.argsort(-size)]


def _place(world, kind, x, y, **options):
    device = world.add(kind, x, y, **options)
    device.home = (world.core.x + 10 * len(world.plan) - 60, world.core.y - 75)
    world.plan.append({"id": device.id, "x": device.x, "y": device.y, "agl": device.agl})
    return device


def _settle(world):
    """Reach a consistent steady state before the first client connects."""
    for _ in range(3):
        world.step(1.0)
    world.log.clear()
    world.time = 0.0
    world._user_clock = world._history_clock = -1e9
    world.history.clear()
    world.lanes.clear()
    world.say(f"孪生场景就绪：{world.title}", "good")


MODE_KIND = {"5G_600MHz": ("macro", "macro600"), "5G_700MHz": ("macro", "macro700"), "Satellite_Ka": ("sat", None), "Satellite_Ku": ("leo", None),
             "WiFi6": ("wifi", None), "Shortwave_HF": ("hf", None), "Mesh_UAV": ("uav", None), "5G_mmWave": ("micro", None)}


def replay_world(meta: dict, frame: dict, seed=20) -> World:
    """Rebuild a strategy result with physical radios: same places, same modes, same people."""
    disaster = {"typhoon": "typhoon", "flood": "flood", "earthquake": "earthquake", "rainstorm": "rainstorm", "debris_flow": "debris_flow"}
    raw = f"{(meta.get('scenario') or {}).get('disaster_type', '')} {meta.get('scenario_name', '')}".lower()
    kind = next((v for k, v in disaster.items() if k in raw), "earthquake")
    size = float(frame.get("map_width") or 5000)
    scene = shared_scene(kind, seed)
    k = scene.size / size  # the strategy grid is laid over the real work area
    algorithm = str(meta.get("algorithm") or "").upper()
    world = World(scene, f"策略方案推演 · {algorithm} · {meta.get('replay_id', '')[-6:]}", {"kind": "replay", "id": meta.get("replay_id"), "algorithm": algorithm,
                  "strategy_coverage": frame.get("coverage_ratio"), "scenario": meta.get("scenario_name")}, seed=seed)
    _command_centre(world)
    people = [n for n in frame["nodes"] if n.get("type") == "USER"]
    world.set_users([n["x"] * k for n in people], [n["y"] * k for n in people], [max(float(n.get("demand") or 2.0), 0.2) for n in people])
    stations = sorted((n for n in frame["nodes"] if n.get("type") != "USER"), key=lambda n: (n.get("node_role") != "residual_base_station", n.get("time_step") or 0))
    for n in stations[: MAX_DEVICES - 6]:
        if n.get("node_role") == "deployment_mode_marker":
            continue
        device_kind, cell = MODE_KIND.get(n.get("mode"), ("macro", None))
        x, y = _site(world, device_kind, float(n["x"]) * k, float(n["y"]) * k)
        options = {"label": n.get("device_label") or n.get("label") or KINDS[device_kind][0]}
        if cell:
            options["cell"] = cell
        if n.get("max_users") and KINDS[device_kind][1]:
            options["max_users"] = int(n["max_users"])
        if n.get("node_role") == "residual_base_station":
            world.add(device_kind, x, y, origin="residual", fiber=device_kind == "macro", **options)
        else:
            _place(world, device_kind, x, y, **options)
    _settle(world)
    return world
