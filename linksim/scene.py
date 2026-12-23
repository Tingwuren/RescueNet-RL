"""A real 3 km x 3 km disaster area shared by the 3D view and the link engine.

Terrain, building footprints with heights, streets and place names come from public geodata
(see ``linksim/sites/build.py``).  The browser draws exactly this geometry and the engine
ray-marches the same surface, so a link that looks blocked is blocked in the numbers.
Axes: x east, y north, z up, metres; water or the valley floor lies at 1 m.
"""

from __future__ import annotations

import base64
import heapq
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

SITES = Path(__file__).with_name("sites")
DISASTERS = {"typhoon": "台风", "flood": "洪水", "earthquake": "地震", "rainstorm": "暴雨", "debris_flow": "泥石流"}
RESIDENTIAL, OFFICE, HOUSE, INDUSTRIAL, PUBLIC, PODIUM, LANDMARK = range(7)
DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service", "road"}


@lru_cache(maxsize=1)
def events() -> dict:
    return json.loads((SITES / "events.json").read_text(encoding="utf-8"))


class Scene:
    """``solved=False`` gives the untouched place, as the hazard solver needs it."""

    SITES = SITES

    def __init__(self, disaster: str, seed: int = 20, solved: bool = True):
        if disaster not in DISASTERS:
            raise ValueError(f"unknown disaster: {disaster}")
        with np.load(SITES / f"{disaster}.npz") as f:
            self.heightmap = f["terrain"].astype(np.float32) / 10
            self.footprint = f["footprint"]
            self.rings, self.offsets = f["rings"], f["offsets"]
            raw, self.trees = f["buildings"], f["trees"]
            self.info = json.loads(f["info"].tobytes().decode())
            side = self.heightmap.shape[0]
            self.lake = np.unpackbits(f["lake"])[: side * side].reshape(side, side).astype(bool)  # permanent open water
        self.disaster, self.seed, self.size = disaster, seed, float(self.info["size"])
        self.origin, self.step = -0.7 * self.size, 2.4 * self.size / (self.heightmap.shape[0] - 1)
        self.water_level = self.info["water_level"]
        self.landmarks, self.mud = self.info["landmarks"], self.info["mud"]
        self.event = events()[disaster]
        self.dsm_step = self.size / self.footprint.shape[0]
        states = np.zeros(len(raw), np.uint8)
        if solved:
            with np.load(SITES / f"{disaster}_event.npz") as f:
                states = f["states"]
        #: columns: x, y, length, depth, height, style, damage state 0-4, base; ``intact`` keeps the height before the event
        self.intact = raw[:, 4].astype(np.float32)
        height = np.where(states == 4, np.minimum(raw[:, 4] * 0.32, 7.0), raw[:, 4])
        self.buildings = np.c_[raw[:, :4], height, raw[:, 5], states, raw[:, 6]].astype(np.float32)
        axis = (np.arange(self.footprint.shape[0]) + 0.5) * self.dsm_step
        terrain = self.ground(*np.meshgrid(axis, axis)).astype(np.float32)
        tops = np.concatenate([[-1e3], self.buildings[:, 7] + self.buildings[:, 4]]).astype(np.float32)
        self.dsm = np.maximum(terrain, tops[self.footprint])
        self.stream = self._streams()
        self._graph = None

    def _streams(self):
        """Raster of mapped rivers, which have no open sheet of water in the terrain."""
        n, mask = self.footprint.shape[0], np.zeros(self.footprint.shape, bool)
        for river in self.info["rivers"]:
            line, half = np.array(river["p"], float), max(river["w"] / 2, self.dsm_step * 0.7)
            for a, b in zip(line[:-1], line[1:]):
                steps = max(int(math.dist(a, b) / self.dsm_step), 1)
                for t in np.linspace(0, 1, steps + 1):
                    x, y = a + (b - a) * t
                    r = int(math.ceil(half / self.dsm_step))
                    i, j = int(x / self.dsm_step), int(y / self.dsm_step)
                    mask[max(j - r, 0):min(j + r + 1, n), max(i - r, 0):min(i + r + 1, n)] = True
        return mask & (self.footprint == 0)

    # -- queries --------------------------------------------------------------
    def ground(self, x, y):
        """Bilinear terrain height."""
        h, n = self.heightmap, self.heightmap.shape[0]
        u = np.clip((np.asarray(x, float) - self.origin) / self.step, 0, n - 1.001)
        v = np.clip((np.asarray(y, float) - self.origin) / self.step, 0, n - 1.001)
        i, j = u.astype(int), v.astype(int)
        fu, fv = u - i, v - j
        return (h[j, i] * (1 - fu) + h[j, i + 1] * fu) * (1 - fv) + (h[j + 1, i] * (1 - fu) + h[j + 1, i + 1] * fu) * fv

    def _cell(self, x, y):
        n = self.footprint.shape[0]
        return (np.clip((np.asarray(y, float) / self.dsm_step).astype(int), 0, n - 1), np.clip((np.asarray(x, float) / self.dsm_step).astype(int), 0, n - 1))

    def surface(self, x, y):
        """Terrain plus buildings."""
        return self.dsm[self._cell(x, y)]

    def house(self, x, y):
        """Index of the building at a point, -1 outside."""
        return self.footprint[self._cell(x, y)].astype(int) - 1

    def is_open_water(self, x, y):
        """Permanent sea or lake."""
        n = self.lake.shape[0]
        i, j = (np.clip(np.round((np.asarray(v, float) - self.origin) / self.step).astype(int), 0, n - 1) for v in (x, y))
        return self.lake[j, i]

    def is_water(self, x, y):
        return self.is_open_water(x, y) | self.stream[self._cell(x, y)]

    def dry(self, x, y):
        """The point itself, or the nearest dry one."""
        limit = self.size - 15
        x, y = float(np.clip(x, 15, limit)), float(np.clip(y, 15, limit))
        for r in range(0, 1500, 15):
            a = np.linspace(0, 2 * np.pi, 1 if r == 0 else 24, endpoint=False)
            px, py = np.clip(x + r * np.cos(a), 15, limit), np.clip(y + r * np.sin(a), 15, limit)
            ok = ~self.is_water(px, py)
            if ok.any():
                return float(px[ok][0]), float(py[ok][0])
        return x, y

    def obstruction(self, a, b, samples=48, clear=12.0):
        """Largest intrusion (m) of the surface above each straight link, and where it occurs.

        ``a`` and ``b`` broadcast to ``(..., 3)``.  Points within ``clear`` metres of an end are
        ignored: antennas stand on the very roofs that would otherwise block them.
        """
        a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
        length = np.maximum(np.linalg.norm((b - a)[..., :2], axis=-1), 1.0)
        t = (np.arange(samples) + 0.5) / samples
        x, y, z = (a[..., k, None] + (b - a)[..., k, None] * t for k in range(3))
        along = t * length[..., None]
        intrusion = np.where((along < clear) | (along > length[..., None] - clear), -1e3, self.surface(x, y) - z)
        k = intrusion.argmax(-1)
        return np.take_along_axis(intrusion, k[..., None], -1)[..., 0], t[k]

    # -- street network ---------------------------------------------------------
    def _streets(self):
        if self._graph is None:
            graph, edges = {}, []
            for road in self.info["roads"]:
                if road["c"] not in DRIVABLE:
                    continue
                nodes = [(round(x, 1), round(y, 1)) for x, y in road["p"]]
                for p, q in zip(nodes[:-1], nodes[1:]):
                    length = math.dist(p, q)
                    if length > 0.1:
                        graph.setdefault(p, []).append((q, length))
                        graph.setdefault(q, []).append((p, length))
                        edges.append((p, q))
            self._edges = np.array(edges, float).reshape(-1, 2, 2)
            self._graph = graph
        return self._graph, self._edges

    def nearest_street(self, x, y):
        """Closest point on a street, with the segment it lies on."""
        _, edges = self._streets()
        if not len(edges):
            return None
        a, d = edges[:, 0], edges[:, 1] - edges[:, 0]
        t = np.clip(((np.array([x, y]) - a) * d).sum(1) / np.maximum((d**2).sum(1), 1e-9), 0, 1)
        points = a + d * t[:, None]
        k = int(np.hypot(points[:, 0] - x, points[:, 1] - y).argmin())
        return (float(points[k, 0]), float(points[k, 1])), tuple(edges[k, 0].tolist()), tuple(edges[k, 1].tolist())

    def drive(self, start, goal, closed=None):
        """Way points along the real streets; a straight line where the map has none.

        ``closed`` maps points to True where a street cannot be used, for instance because it is under water."""
        graph, edges = self._streets()
        shut = set()
        if closed is not None and len(edges):
            middle = edges.mean(1)
            for (a, b), bad in zip(edges, closed(middle[:, 0], middle[:, 1])):
                if bad:
                    shut |= {(tuple(a), tuple(b)), (tuple(b), tuple(a))}
        first, last = self.nearest_street(*start), self.nearest_street(*goal)
        if first is None or last is None or math.dist(start, goal) < 60:
            return [tuple(goal)]
        goals = {n: math.dist(n, last[0]) for n in last[1:]}
        count = 0  # breaks ties, so that nodes are never compared with None
        queue = []
        for n in first[1:]:
            count += 1
            queue.append((math.dist(n, first[0]), count, n, None))
        heapq.heapify(queue)
        came = {}
        found = None
        while queue:
            cost, _, node, parent = heapq.heappop(queue)
            if node in came:
                continue
            came[node] = parent
            if node in goals:
                found = node
                break
            for other, length in graph.get(node, []):
                if other not in came:
                    count += 1
                    heapq.heappush(queue, (cost + length * (40.0 if (node, other) in shut else 1.0), count, other, node))
        if found is None:
            return [tuple(goal)]
        way = []
        while found is not None:
            way.append(found)
            found = came[found]
        return [first[0], *reversed(way), last[0], tuple(goal)]

    def payload(self) -> dict:
        def pack(values, scale, kind="<i2"):
            return base64.b64encode(np.round(np.asarray(values) * scale).astype(kind).tobytes()).decode()

        def shapes(items):
            """Polylines or outlines as one flat array of decimetres plus offsets."""
            points = np.vstack([np.array(i["p"], float) for i in items]) if items else np.zeros((0, 2))
            return {"points": pack(np.clip(points, 0, 3276), 10), "offsets": np.cumsum([0] + [len(i["p"]) for i in items]).tolist()}

        i, b = self.info, self.buildings
        with np.load(SITES / f"{self.disaster}_event.npz") as f:
            onset = f["onset"]
        return {
            "disaster": self.disaster, "disaster_label": DISASTERS[self.disaster], "size": self.size, "seed": self.seed, "place": i["place"], "lat": i["lat"], "lon": i["lon"], "datum": i["datum"], "stats": i["stats"], "sources": i["sources"],
            "event": {k: v for k, v in self.event.items() if k != "hazard"}, "water_level": self.water_level, "landmarks": self.landmarks, "dike": i.get("dike"), "breach": i.get("breach"),
            "lake": base64.b64encode(np.packbits(self.lake).tobytes()).decode() if self.water_level is not None else None,
            "terrain": {"n": int(self.heightmap.shape[0]), "origin": self.origin, "step": self.step, "scale": 10, "data": pack(self.heightmap, 10)},
            "buildings": {"count": len(b), "points": base64.b64encode(self.rings.astype("<i2").tobytes()).decode(), "offsets": base64.b64encode(self.offsets.astype("<i4").tobytes()).decode(),
                          "attributes": pack(np.c_[b[:, :2], self.intact, b[:, 7]], 10), "style": b[:, 5].astype(int).tolist(), "state": b[:, 6].astype(int).tolist(), "onset": np.where(b[:, 6] > 0, np.minimum(onset, 9e8), -1).round(1).tolist()},
            "roads": {**shapes(i["roads"]), "width": [r["w"] for r in i["roads"]], "class": [r["c"] for r in i["roads"]], "bridge": [r["b"] for r in i["roads"]]},
            "areas": {**shapes(i["areas"]), "kind": [a["k"] for a in i["areas"]]}, "rivers": {**shapes(i["rivers"]), "width": [r["w"] for r in i["rivers"]]},
            "trees": {"count": len(self.trees), "scale": 5, "data": pack(self.trees, 5)},
        }


@lru_cache(maxsize=2)
def surroundings(disaster: str) -> dict:
    """Terrain, open water and skyline of the 24 km around a site.  Only the picture uses them."""
    if disaster not in DISASTERS:
        raise ValueError(f"unknown disaster: {disaster}")
    encode = lambda a: base64.b64encode(a.tobytes()).decode()
    with np.load(SITES / f"{disaster}_around.npz") as f:
        return {"span": float(f["span"]), "terrain": {"n": int(f["terrain"].shape[0]), "data": encode(f["terrain"].astype("<i2"))}, "water": {"n": int(f["water_n"]), "data": encode(f["water"])},
                "skyline": {"n": int(f["skyline"].shape[0]), "block": float(f["block"]), "data": encode(f["skyline"])}}


@lru_cache(maxsize=5)
def shared_scene(disaster: str, seed: int = 20) -> Scene:
    """A scene never changes after construction, so every world on the same site can share it."""
    return Scene(disaster, seed)
