"""The disaster itself, computed on the real terrain, streets and buildings of a site.

Water and mud: depth-averaged local inertial equations (Bates, Horritt & Fewtrell 2010, the scheme of LISFLOOD-FP)
on a 20 m grid with sub-grid storage: buildings take away room and block the flow, streets lie a kerb lower than
their surroundings, mapped rivers get a bed.  The browser cuts the computed water surface with the fine terrain.
Debris flow uses the same solver with Voellmy friction.  Earthquake: ground motion with soil and ridge
amplification, lognormal building fragility, and Newmark sliding blocks for the slopes.

What the hazard does decides what the network loses: flooded or destroyed sites go down, flooded streets close.
Event facts come from ``sites/events.json``; whatever is an assumption is marked there as one.

    python -m linksim.hazard [typhoon flood ...]     # solve the registered events, write sites/*_event.npz

The running system plays the solved event back and only solves live once an operator changes the rain.
"""

from __future__ import annotations

import heapq
import json
import math
import sys
import time

import numpy as np

G = 9.81
CELL = 20.0
SINK = 3.0         # deepest closed hollow kept in the public elevation data, m
FORD = 0.40        # water depth at which a street is closed (Zhengzhou tunnel flood plan), m
SITE_LIMIT = 0.6   # water depth at which the power room of a base station floods, m
FLIGHT_WIND = 15.0  # largest mean wind the relay drones accept, m/s
PEOPLE_LIMIT = 0.5  # depth at which people on the ground floor need rescue, m
DEEPEST = 12.0      # top of the depth scale used for storage and transmission, m
FRAMES = 72         # stored states per event


class ShallowFlow:
    """Explicit local inertial solver with prescribed levels, sources and either Manning or Voellmy friction."""

    def __init__(self, ground, room, roughness, held=None, voellmy=None, dx=CELL):
        f = np.float32
        self.z, self.room, self.dx = ground.astype(f), room.astype(f), dx
        self.held, self.voellmy = held, voellmy
        self.h = np.zeros_like(self.z)
        self.q = [np.zeros((self.z.shape[0], self.z.shape[1] - 1), f), np.zeros((self.z.shape[0] - 1, self.z.shape[1]), f)]
        pairs = [(np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])]
        self.pairs = pairs
        self.sill = [np.maximum(self.z[a], self.z[b]) for a, b in pairs]
        self.gate = [np.minimum(self.room[a], self.room[b]) for a, b in pairs]
        self.drag = [(G * ((roughness[a] + roughness[b]) / 2) ** 2).astype(f) for a, b in pairs]
        self.level = None  # one value, or one per held cell
        self.on_step = None  # called with the volume that reached each held cell since the last step, m3

    def advance(self, seconds, source=None, drain=None):
        done = 0.0
        while done < seconds - 1e-6:
            deepest = max(float(self.h.max()), 0.3)
            dt = min(seconds - done, 0.55 * self.dx / math.sqrt(G * deepest), 10.0)
            self._step(dt, source, drain)
            done += dt

    def _step(self, dt, source, drain):
        h, q = self.h, self.q
        if source is not None:
            h += source * np.float32(dt)
        if drain is not None:
            np.maximum(h - drain * np.float32(dt), 0, out=h)
        if self.held is not None:
            still = np.maximum(self.level - self.z[self.held], 0)
            if self.on_step:
                self.on_step((h[self.held] - still) * self.room[self.held] * self.dx**2)
            h[self.held] = still
        level = self.z + h
        for k, (a, b) in enumerate(self.pairs):
            deep = np.maximum(level[a], level[b]) - self.sill[k]
            np.maximum(deep, 0, out=deep)
            flow = 0.7 * q[k]  # neighbours along the flow damp the checkerboard mode of deep, slow water (de Almeida et al. 2012)
            wide = np.pad(q[k], ((0, 0), (1, 1)) if k == 0 else ((1, 1), (0, 0)), mode="edge")
            flow += 0.15 * (wide[:, 2:] + wide[:, :-2] if k == 0 else wide[2:] + wide[:-2])
            flow -= (G * dt / self.dx) * deep * (level[b] - level[a])
            safe = np.maximum(deep, 1e-3)
            if self.voellmy:
                dry, turbulent = self.voellmy
                flow = np.sign(flow) * np.maximum(np.abs(flow) - G * dt * dry * deep, 0) / (1 + dt * G * np.abs(q[k]) / (turbulent * safe * safe))
            else:
                flow /= 1 + dt * self.drag[k] * np.abs(q[k]) / (safe * safe * np.cbrt(safe))
            limit = deep * np.sqrt(G * deep)  # never faster than critical
            np.clip(flow, -limit, limit, out=flow)
            flow[deep < 0.004] = 0
            q[k] = flow
        rate = dt / self.dx
        east, north = q[0] * self.gate[0], q[1] * self.gate[1]
        out = np.zeros_like(h)
        out[:, :-1] += np.maximum(east, 0)
        out[:, 1:] -= np.minimum(east, 0)
        out[:-1] += np.maximum(north, 0)
        out[1:] -= np.minimum(north, 0)
        keep = np.minimum(1.0, h * self.room / np.maximum(out * rate, 1e-9))  # a cell cannot give more than it holds
        for flow, thin, (a, b), k in ((east, keep, self.pairs[0], 0), (north, keep, self.pairs[1], 1)):
            share = np.where(flow > 0, thin[a], thin[b])
            flow *= share
            q[k] *= share
        h[:, :-1] -= east * rate / self.room[:, :-1]
        h[:, 1:] += east * rate / self.room[:, 1:]
        h[:-1] -= north * rate / self.room[:-1]
        h[1:] += north * rate / self.room[1:]
        np.maximum(h, 0, out=h)
        if self.held is None:
            h[0], h[-1], h[:, 0], h[:, -1] = 0, 0, 0, 0  # open edge: what arrives leaves the area
        else:
            edge = np.zeros_like(h, bool)
            edge[0], edge[-1], edge[:, 0], edge[:, -1] = True, True, True, True
            h[edge & ~self.held] = 0

    def speed(self):
        """Flow speed at the cell centres, m/s."""
        u, v = np.zeros_like(self.h), np.zeros_like(self.h)
        u[:, 1:-1] = (self.q[0][:, 1:] + self.q[0][:, :-1]) / 2
        v[1:-1] = (self.q[1][1:] + self.q[1][:-1]) / 2
        return np.where(self.h > 0.03, np.hypot(u, v) / np.maximum(self.h, 0.03), 0)


def _grid(scene):
    """Cell centres and mean ground height of each cell."""
    n, k = int(scene.size / CELL), 4
    fine = (np.arange(n * k) + 0.5) * CELL / k
    x, y = np.meshgrid(fine, fine)
    axis = (np.arange(n) + 0.5) * CELL
    return n, *np.meshgrid(axis, axis), _blocks(scene.ground(x, y), k).astype(np.float32)


def fill_sinks(z, limit):
    """Raise the floor of closed hollows deeper than ``limit`` (a number or a map): at 30 m resolution those are errors of the data."""
    n, m = z.shape
    filled, seen = z.astype(float).copy(), np.zeros(z.shape, bool)
    queue = [(float(z[j, i]), j, i) for j in range(n) for i in range(m) if j in (0, n - 1) or i in (0, m - 1)]
    for _, j, i in queue:
        seen[j, i] = True
    heapq.heapify(queue)
    while queue:
        level, j, i = heapq.heappop(queue)
        for a, b in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
            if 0 <= a < n and 0 <= b < m and not seen[a, b]:
                seen[a, b] = True
                filled[a, b] = max(level, float(z[a, b]))
                heapq.heappush(queue, (filled[a, b], a, b))
    return np.maximum(z, filled - limit).astype(np.float32)


def _blocks(mask, k):
    n = mask.shape[0] // k
    return mask[: n * k, : n * k].reshape(n, k, n, k).mean((1, 3))


def street_mask(scene, n):
    """Share of each cell that is carriageway, from the mapped street widths."""
    parts = int(CELL / 5)
    fine, k = n * parts, 5.0
    mask = np.zeros((fine, fine), bool)
    for road in scene.info["roads"]:
        if road["b"]:
            continue  # bridges stand above the water
        line, half = np.array(road["p"], float), max(road["w"] / 2, k * 0.6)
        r = int(math.ceil(half / k))
        for a, b in zip(line[:-1], line[1:]):
            steps = max(int(math.dist(a, b) / k), 1)
            for x, y in (a + (b - a) * t for t in np.linspace(0, 1, steps + 1)):
                i, j = int(x / k), int(y / k)
                mask[max(j - r, 0):j + r + 1, max(i - r, 0):i + r + 1] = True
    return _blocks(mask.astype(np.float32), parts)


def _curve(points, t):
    x, y = zip(*points)
    return float(np.interp(t, x, y))


class Solver:
    """One disaster, solved from its first minute."""

    def __init__(self, scene):
        self.scene, self.kind, self.plan = scene, scene.disaster, scene.event["hazard"]
        self.window = self.plan["hours"] * 3600.0
        self.n, self.x, self.y, z = _grid(scene)
        built = _blocks((scene.footprint > 0).astype(np.float32), int(CELL / scene.dsm_step))
        self.street = street_mask(scene, self.n)
        self.extra_rain = None  # set by the operator
        room = np.clip(1 - 0.94 * built, 0.08, 1.0)
        rough = np.where(self.street > 0.3, 0.02, 0.05) + 0.05 * built
        river = _blocks(scene.stream.astype(np.float32), int(CELL / scene.dsm_step))
        gy, gx = np.gradient(z, CELL)
        bed = z if scene.info["stats"]["relief_m"] > 400 or self.kind == "flood" else fill_sinks(z, np.where(_smooth(np.hypot(gx, gy), 5) > 0.06, 0.2, SINK))
        bed = bed - 0.18 * self.street - 2.0 * np.minimum(river * 1.5, 1)
        self.sea = scene.is_open_water(self.x, self.y) if scene.water_level is not None else None
        held, self.rest = None if self.sea is None else self.sea.copy(), None
        if self.sea is not None:
            bed = np.where(self.sea, np.minimum(bed, scene.water_level - 4.0), bed)
        if self.plan.get("polder_km2"):
            self._polder(bed, held)
        self.flow = None if self.kind == "earthquake" else ShallowFlow(bed, room, rough, held, voellmy=(0.05, 450.0) if self.kind == "debris_flow" else None)
        if self.rest is not None:
            self.flow.on_step = self._fill_rest
        self.runoff = np.float32((0.92 - 0.4 * (built + self.street < 0.05)) / 3.6e6)  # mm/h to m/s
        self.sewer = (np.clip(self.street * 3, 0.15, 1.0) * self.plan.get("sewer_mm_h", 0) / 3.6e6).astype(np.float32)
        self.spring = self._spring() if self.kind == "debris_flow" else None
        self.slides, self.front = np.zeros((self.n, self.n), np.float32), 0.0
        self.collapse = np.zeros(len(scene.buildings), np.uint8)
        self.shaking, self.clock, self._final = 0.0, 0.0, None
        self._levels()
        if self.sea is not None:
            self.flow.h[self.flow.held] = np.maximum(self.flow.level - self.flow.z[self.flow.held], 0)

    # -- drivers ---------------------------------------------------------------
    def rain(self):
        return self.extra_rain if self.extra_rain is not None else _curve(self.plan["rain"], self.clock / 3600)

    def wind(self):
        return _curve(self.plan["wind"], self.clock / 3600)

    def sea_level(self):
        """Metres above the site datum, where still water lies at ``scene.water_level``."""
        return self.scene.water_level + _curve(self.plan["level"], self.clock / 3600)

    def _levels(self):
        if self.sea is None:
            return
        held = self.flow.held
        level = np.full(held.shape, np.float32(self.sea_level()))
        if self.rest is not None:
            level[self.rest["edge"]] = self.rest["level"]
        self.flow.level = level[held].astype(np.float32)

    # -- a polder larger than the picture ----------------------------------------------
    def _polder(self, bed, held):
        """The site is one corner of the polder.  The rest is a basin whose level rises with what flows in."""
        edge = np.zeros_like(held)
        edge[0], edge[-1], edge[:, 0], edge[:, -1] = True, True, True, True
        edge &= ~held & (bed < self.scene.water_level - 2)
        held |= edge
        x, y = self.scene.info["breach"]
        self.gap = np.hypot(self.x - x, self.y - y)
        self.crest = bed.copy()
        inside = ~self.sea & (bed < self.scene.water_level - 2)
        floor = float(np.median(bed[inside]))
        area = self.plan["polder_km2"] * 1e6 * self.plan["polder_wet_share"] - inside.sum() * CELL**2
        self.rest = {"edge": edge, "level": floor - 0.2, "floor": floor - 0.2, "area": area, "volume": 0.0, "mask": edge[held]}

    def _fill_rest(self, arrived):
        rest = self.rest
        rest["volume"] += float(arrived[rest["mask"]].sum())
        rest["level"] = rest["floor"] + rest["volume"] / rest["area"]
        self.flow.level[rest["mask"]] = rest["level"]

    def _open_breach(self):
        """The gap widens as reported; its bed is scoured below the farmland."""
        wide = _curve(self.plan["breach"], self.clock / 3600)
        flow, x, y = self.flow, *self.scene.info["breach"]
        if wide <= 0:
            return
        along = np.abs((self.y - y) * 0.97 - (self.x - x) * 0.24)  # the dike runs almost north-south here
        cut = (along < wide / 2) & (self.gap < wide / 2 + 60) & ~self.sea & (self.crest > self.rest["floor"] + 0.6)
        flow.z[cut] = np.minimum(flow.z[cut], np.float32(self.rest["floor"] - 1.0))
        flow.sill = [np.maximum(flow.z[a], flow.z[b]) for a, b in flow.pairs]

    def _spring(self):
        x, y, _ = self.scene.mud[2]
        mask = np.hypot(self.x - x, self.y - y) < 34
        return mask.astype(np.float32) / (mask.sum() * CELL * CELL)

    # -- time ---------------------------------------------------------------------
    def advance(self, seconds):
        """Move the event forward.  Forcing is refreshed every two minutes of event time."""
        while seconds > 1e-6:
            dt = min(seconds, 120.0 if self.kind != "earthquake" else 2.0)
            self.clock += dt
            seconds -= dt
            if self.kind == "earthquake":
                self._quake()
                continue
            self._levels()
            if self.rest is not None:
                self._open_breach()
            source = self.runoff * np.float32(self.rain())
            if self.spring is not None:
                source = source * 0 + self.spring * np.float32(_curve(self.plan["discharge"], self.clock / 60))
                self._hit_by_mud()
            self.flow.advance(dt, source, self.sewer if self.plan.get("sewer_mm_h") else None)

    @property
    def depth(self):
        """Water or mud above the ground, m; zero over the permanent sea or lake."""
        if self.flow is None:
            return self.slides
        return np.where(self.sea, 0, self.flow.h) if self.sea is not None else self.flow.h

    def _hit_by_mud(self):
        """Mud deeper than a man, or fast and hip-high, brings masonry houses down."""
        b = self.scene.buildings
        reach = lambda f: _dilate(f)[np.clip((b[:, 1] / CELL).astype(int), 0, self.n - 1), np.clip((b[:, 0] / CELL).astype(int), 0, self.n - 1)]
        deep, fast = reach(self.flow.h), reach(self.flow.speed())
        weak = b[:, 5] == 2
        state = np.where(deep > 0.4, 2, 0)
        state = np.where((deep > 1.0) & weak | (deep > 2.5), 3, state)
        state = np.where((deep > 2.2) & weak | (deep > 1.2) & (fast > 3.5) & weak | (deep > 4.5) & (b[:, 4] < 14), 4, state)
        self.collapse = np.maximum(self.collapse, state).astype(np.uint8)

    # -- earthquake -----------------------------------------------------------------
    def _quake(self):
        if self._final is None:
            self._final = self._damage_states()
        states, slides = self._final
        t = self.clock
        order = np.random.default_rng(self.scene.seed + 1).random(len(states))
        self.collapse = np.where(order < np.clip((t - 2) / 14, 0, 1), states, 0).astype(np.uint8)
        front = float(np.clip((t - 4) / 26, 0, 1))
        if front != self.front:
            self.front, self.slides = front, np.zeros((self.n, self.n), np.float32)
            for path in slides:
                for x, y, w in path[: int(math.ceil(front * len(path)))]:
                    self.slides[np.hypot(self.x - x, self.y - y) < max(w / 2, CELL * 0.6)] = 2.5

    def _damage_states(self):
        """Damage state 0-4 per building and the depth of landslide debris per cell."""
        scene, plan = self.scene, self.plan
        rng = np.random.default_rng(scene.seed)
        z = self.scene.ground(self.x, self.y)
        gy, gx = np.gradient(z, CELL)
        slope = np.hypot(gx, gy)
        broad = _smooth(z, 9)
        ridge = np.clip((z - broad) / 25, -0.3, 0.6)  # crests shake harder, hollows less
        soft = 0.25 * np.exp(-slope / 0.05)            # level valley fill amplifies
        noise = _smooth(rng.normal(0, 1, z.shape), 7)
        pga = plan["pga_g"] * (1 + ridge + soft) * np.exp(0.25 * noise / max(noise.std(), 1e-6))
        self.pga = pga.astype(np.float32)
        b = scene.buildings
        i, j = np.clip((b[:, 0] / CELL).astype(int), 0, self.n - 1), np.clip((b[:, 1] / CELL).astype(int), 0, self.n - 1)
        here = pga[j, i]
        low = b[:, 5] == 2  # self-built masonry houses; the rest is framed
        medians = np.where(low[:, None], plan["fragility"]["masonry"], plan["fragility"]["frame"])
        score = rng.normal(0, 1, len(b))
        chance = np.log(here[:, None] / medians) / plan["fragility"]["beta"]
        states = (chance > score[:, None]).sum(1).astype(np.uint8)
        # Newmark displacement (Jibson 2007) turned into failure probability (Jibson et al. 2000)
        angle = np.arctan(slope)
        safety = plan["slope"]["cohesion"] / np.maximum(np.sin(angle), 0.05) + plan["slope"]["friction"] / np.maximum(slope, 0.02)
        critical = np.maximum(safety - 1, 0.01) * np.sin(angle)
        ratio = np.clip(critical / pga, 0.01, 0.999)
        slip = 10 ** (0.215 + np.log10((1 - ratio) ** 2.341 * ratio**-1.438))  # cm
        chance = np.where(slope > 0.45, 0.335 * (1 - np.exp(-0.048 * slip**1.565)), 0)
        return states, self._slide_paths(np.where(scene.stream[::4, ::4], 0, chance), z, rng)

    def _slide_paths(self, chance, z, rng):
        """Single landslides: crowns drawn by failure probability, each running down the fall line until it flattens."""
        smooth = _smooth(z, 3)
        gy, gx = np.gradient(smooth, CELL)
        weight = (chance**1.5).ravel()
        if weight.sum() <= 0:
            return []
        paths, taken = [], np.zeros((0, 2))
        for cell in rng.choice(chance.size, 900, p=weight / weight.sum()):
            if len(paths) >= self.plan["slope"]["count"]:
                break
            x, y = self.x.ravel()[cell] + rng.uniform(-8, 8), self.y.ravel()[cell] + rng.uniform(-8, 8)
            if len(taken) and np.hypot(taken[:, 0] - x, taken[:, 1] - y).min() < 130:
                continue
            line, wide, drift = [(x, y)], rng.uniform(16, 46), np.zeros(2)
            for _ in range(70):
                i, j = int(np.clip(x / CELL, 0, self.n - 1)), int(np.clip(y / CELL, 0, self.n - 1))
                fall = np.array([-gx[j, i], -gy[j, i]])
                steep = float(np.hypot(*fall))
                drift = 0.55 * drift + 0.45 * fall / max(steep, 1e-6)
                x, y = x + 12 * drift[0] / max(np.hypot(*drift), 1e-6), y + 12 * drift[1] / max(np.hypot(*drift), 1e-6)
                if steep < 0.34 or not (30 < x < self.scene.size - 30 and 30 < y < self.scene.size - 30):
                    break
                line.append((x, y))
            if len(line) < 6:
                continue
            t = np.linspace(0, 1, len(line))
            width = wide * (0.35 + 0.9 * np.sin(np.pi * np.clip(t * 0.85 + 0.08, 0, 1)) ** 0.7)
            paths.append(np.c_[np.array(line), width])
            taken = np.vstack([taken, paths[-1][:, :2]])
        return paths


class Hazard:
    """The solved event of a site: a clock to move, and what the disaster looks like at that moment."""

    def __init__(self, scene):
        self.scene, self.kind, self.plan = scene, scene.disaster, scene.event["hazard"]
        self.window, self.pace = self.plan["hours"] * 3600.0, self.plan["pace"]
        with np.load(scene.SITES / f"{scene.disaster}_event.npz") as f:
            self.times, self.frames, self.onset, self.states = f["times"], f["depth"], f["onset"], f["states"]
            self.record = json.loads(f["record"].tobytes().decode())
        self.n = self.frames.shape[1]
        self.sea = None
        if scene.water_level is not None:
            axis = (np.arange(self.n) + 0.5) * CELL
            self.sea = scene.is_open_water(*np.meshgrid(axis, axis))
        self.street = street_mask(scene, self.n)
        self.live, self.version = None, 0
        self.clock = self.plan["response_h"] * 3600.0
        self._key = self._final = None

    # -- time -----------------------------------------------------------------------
    @property
    def over(self):
        return self.clock >= self.plan["response_h"] * 3600.0

    def rewind(self):
        self.clock, self.live = 0.0, None
        self.version += 1

    def advance(self, seconds):
        if self.live:
            self.live.advance(seconds)
            self.live.clock = self.clock  # an operator's what-if stands outside the registered event
        else:
            self.clock = min(self.clock + seconds, self.window)
        self.version += 1

    def set_rain(self, value):
        """Leave the registered event and solve on from the present water with another rain intensity."""
        if self.kind not in ("rainstorm", "typhoon"):
            return False
        if self.live is None:
            solver = Solver(self.scene)
            solver.clock = self.clock
            solver._levels()
            land = ~solver.sea if solver.sea is not None else np.ones_like(solver.flow.h, bool)
            solver.flow.h[land] = self.depth[land]
            self.live = solver
        self.live.extra_rain = float(value)
        return True

    # -- state -------------------------------------------------------------------------
    def _now(self):
        t = np.clip(self.clock, self.times[0], self.times[-1])
        k = int(np.clip(np.searchsorted(self.times, t) - 1, 0, len(self.times) - 2))
        return k, float((t - self.times[k]) / (self.times[k + 1] - self.times[k]))

    @property
    def depth(self):
        """Water or mud above the ground on a 20 m grid, m; zero over the permanent sea or lake."""
        if self.live:
            return self.live.depth
        if self._key != self.clock:
            k, part = self._now()
            self._key, self._depth = self.clock, unpack_depth(self.frames[k]) * (1 - part) + unpack_depth(self.frames[k + 1]) * part
        return self._depth

    @property
    def collapse(self):
        """Damage state per building, 0 intact to 4 collapsed."""
        return np.where(self.onset <= self.clock, self.states, 0).astype(np.uint8)

    @property
    def rain(self):
        return self.live.rain() if self.live else _curve(self.plan["rain"], self.clock / 3600)

    @property
    def wind(self):
        return _curve(self.plan["wind"], self.clock / 3600)

    @property
    def surge(self):
        """Sea or lake level above its normal height, m."""
        return _curve(self.plan["level"], self.clock / 3600) if self.sea is not None and "level" in self.plan else 0.0

    @property
    def shaking(self):
        return _shaking(self.clock) if self.kind == "earthquake" else 0.0

    @property
    def flying(self):
        return self.wind <= FLIGHT_WIND

    def at(self, x, y, field=None):
        field = self.depth if field is None else field
        i, j = (np.clip((np.asarray(v, float) / CELL).astype(int), 0, self.n - 1) for v in (x, y))
        return field[j, i]

    def beside(self, x, y):
        """Deepest water next to a building, whose own cells are mostly wall."""
        return self.at(x, y, _dilate(self.depth))

    @property
    def final_depth(self):
        """Depth when the response begins; plans are made for that moment."""
        if self._final is None:
            k = int(np.argmin(np.abs(self.times - self.plan["response_h"] * 3600.0)))
            self._final = unpack_depth(self.frames[k])
        return self._final

    def reaches(self, x, y, limit):
        """When and how the hazard puts a site out of action: (event second or None, cause, how badly it is exposed)."""
        i, j = int(np.clip(x / CELL, 0, self.n - 1)), int(np.clip(y / CELL, 0, self.n - 1))
        here = self.frames[:, max(j - 1, 0):j + 2, max(i - 1, 0):i + 2].reshape(len(self.times), -1).max(1)
        depth = unpack_depth(here)
        b = self.scene.buildings
        near = np.hypot(b[:, 0] - x, b[:, 1] - y)
        k = int(near.argmin())
        if self.states[k] >= 3 and near[k] < 25:
            return float(self.onset[k]), "所在楼体损毁", 10.0 + float(self.states[k])
        over = np.flatnonzero(depth > limit)
        if self.kind != "earthquake" and len(over):
            return float(self.times[over[0]]), "泥石流冲毁" if self.kind == "debris_flow" else "机房进水", 5.0 + float(depth.max())
        return None, "", float(depth.max())

    def gauges(self):
        k, part = self._now()
        now = {} if self.live else {key: round(a + (b - a) * part, 2) for (key, a), b in zip(self.record["gauges"][k].items(), self.record["gauges"][k + 1].values())}
        if self.live:
            now = gauges(self.scene, self.depth, self.sea, self.street, self.collapse)
        return {**now, "rain": round(self.rain, 1), "wind": round(self.wind, 1), "surge": round(self.surge, 2), "shaking": round(self.shaking, 2), "clock": round(self.clock), "flying": self.flying}

    def payload(self):
        return {"kind": self.kind, "n": self.n, "cell": CELL, "deepest": DEEPEST, "hours": self.plan["hours"], "pace": self.pace, "start": self.plan["start"], "response_h": self.plan["response_h"], "basis": self.plan["basis"], "observed": self.plan["observed"],
                "slides": self.record["slides"], "filling": self.record["filling"],
                "curve": [{"t": round(float(t)), **g} for t, g in zip(self.times, self.record["gauges"])]}


def _shaking(t):
    return float(np.interp(t, [0, 2, 9, 24, 40], [0, 1, 0.8, 0.15, 0]))


def pack_depth(depth):
    return np.round(np.sqrt(np.clip(depth, 0, DEEPEST) / DEEPEST) * 255).astype(np.uint8)


def unpack_depth(packed):
    return (packed.astype(np.float32) / 255) ** 2 * DEEPEST


def gauges(scene, depth, sea, street, collapse):
    """The few numbers an operator asks for."""
    land = ~sea if sea is not None else np.ones_like(depth, bool)
    b, quake = scene.buildings, scene.disaster == "earthquake"
    i, j = (np.clip((b[:, k] / CELL).astype(int), 0, depth.shape[0] - 1) for k in (0, 1))
    wet = _dilate(depth)[j, i]
    roads = land & (street > 0.15)
    return {"depth": round(float(np.sort(depth[roads])[-max(int(roads.sum() * 0.001), 1)]) if roads.any() and not quake else 0.0, 2), "area": round(float((depth[land] > 0.15).mean()), 4),
            "streets_km": round(float(street[land & (depth > FORD)].sum() / max(street[land].sum(), 1e-6)) * scene.info["stats"]["roads_km"], 1),
            "buildings": int((wet > 0.3).sum()) if not quake else int((collapse >= 3).sum()), "collapsed": int((collapse >= 4).sum())}


def _smooth(a, size):
    k = size // 2
    b = np.cumsum(np.cumsum(np.pad(np.asarray(a, float), ((k + 1, k), (k + 1, k)), mode="edge"), 0), 1)
    return (b[size:, size:] - b[:-size, size:] - b[size:, :-size] + b[:-size, :-size]) / size**2


def _patches(mask):
    """Connected areas of a mask: label per cell (-1 outside) and size per label."""
    label, sizes = np.full(mask.shape, -1), []
    for start in np.argwhere(mask):
        if label[tuple(start)] >= 0:
            continue
        stack, count = [tuple(start)], 0
        label[tuple(start)] = len(sizes)
        while stack:
            j, i = stack.pop()
            count += 1
            for a, b in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
                if 0 <= a < mask.shape[0] and 0 <= b < mask.shape[1] and mask[a, b] and label[a, b] < 0:
                    label[a, b] = len(sizes)
                    stack.append((a, b))
        sizes.append(count)
    return label, np.array(sizes, float)


def _dilate(a):
    b = np.pad(a, 1, mode="edge")
    return np.max([b[1 + dj:b.shape[0] - 1 + dj, 1 + di:b.shape[1] - 1 + di] for dj in (-1, 0, 1) for di in (-1, 0, 1)], axis=0)


def solve(name):
    """Run one registered event and store what the running system needs."""
    from .scene import Scene

    scene = Scene(name, solved=False)
    run, began = Solver(scene), time.time()
    times, frames, marks = [0.0], [pack_depth(run.depth)], [gauges(scene, run.depth, run.sea, run.street, run.collapse)]
    onset = np.full(len(scene.buildings), 1e9)
    extra = []
    for t in np.linspace(0, run.window, FRAMES + 1)[1:]:
        run.advance(t - run.clock)
        onset = np.where((run.collapse > 0) & (onset > 1e8), t if run.kind != "earthquake" else onset, onset)
        times.append(run.clock)
        frames.append(pack_depth(run.depth))
        marks.append(gauges(scene, run.depth, run.sea, run.street, run.collapse))
        if run.rest is not None:
            inside = ~run.sea & (run.crest < scene.water_level - 2)
            extra.append([round(float(run.clock) / 3600, 2), round(float(run.sea_level() - np.median((run.flow.z + run.flow.h)[inside])), 3), round((run.rest["volume"] + float((run.flow.h * run.flow.room)[inside].sum()) * CELL**2) / 1e6, 1)])
    states = run.collapse
    slides = []
    if run.kind == "earthquake":
        states, slides = run._final
        order = np.random.default_rng(scene.seed + 1).random(len(states))
        onset = np.where(states > 0, 2 + 14 * order, 1e9)
    record = {"gauges": marks, "slides": [np.round(p, 1).tolist() for p in slides], "filling": extra}
    np.savez_compressed(scene.SITES / f"{name}_event.npz", times=np.array(times, np.float32), depth=np.stack(frames), onset=onset.astype(np.float32), states=states.astype(np.uint8), record=np.frombuffer(json.dumps(record).encode(), np.uint8))
    best = max(marks, key=lambda g: g["depth"])
    print(name, f"{time.time() - began:.1f}s", "deepest", best, "last", marks[-1], "damage", np.bincount(states, minlength=5).tolist(), (scene.SITES / f"{name}_event.npz").stat().st_size // 1024, "KB", flush=True)
    if extra:
        print("  hours, level gap m, inflow Mm3:", extra[::6], flush=True)


if __name__ == "__main__":
    from .scene import DISASTERS

    for key in sys.argv[1:] or DISASTERS:
        solve(key)
