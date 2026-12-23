"""Turn public geodata into the work areas used by the twin.  Run once; the results are committed.

    python -m linksim.sites.build CACHE_DIR [typhoon flood ...]

Sources: OpenStreetMap (ODbL), CBMF building functions and heights (CC BY 4.0), CNBH-10m building heights (CC BY 4.0),
Mapzen terrain tiles (SRTM and others).  Needs pillow, shapely, pyogrio and rasterio, which the running system does not.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIZE, N, CELL, Z = 3000.0, 361, 5.0, 13
EARTH = 6378137.0
RES, OFFICE, HOUSE, INDUSTRIAL, PUBLIC, PODIUM, LANDMARK = range(7)
SITES = {
    "typhoon": {"place": "珠海市香洲区", "lat": 22.2700, "lon": 113.5720, "tile": "X113Y23", "sheet": "sea"},
    # the real breach of 5 July 2024; the dike was traced from the Sentinel-2 passes of 5, 10 and 30 July
    "flood": {"place": "岳阳市华容县团洲垸", "lat": 29.4006, "lon": 112.8224, "tile": "X113Y29", "cbmf": "Hunan.gdb", "sheet": "polder", "lake_m": 34.3, "ground_m": 29.2, "breach": [2501, 2020],
              "dike": [[-433, 4323], [1727, 5163], [1894, 4433], [1961, 3933], [2094, 3266], [2294, 2866], [2394, 2433], [2528, 1933], [2628, 1566], [2714, 1233], [2828, 833], [2914, 400], [2828, 33], [2728, -367], [2661, -767], [2561, -1233], [2508, -1567], [2400, -2100]]},
    "earthquake": {"place": "雅安市宝兴县城", "lat": 30.3680, "lon": 102.8150, "tile": "X103Y31", "cbmf": "Sichuan.gdb"},
    "rainstorm": {"place": "郑州市二七广场一带", "lat": 34.7520, "lon": 113.6650, "tile": "X113Y35"},
    "debris_flow": {"place": "雅安市芦山县城", "lat": 30.1450, "lon": 102.9290, "tile": "X103Y31", "cbmf": "Sichuan.gdb"},
}
WIDTH = {"motorway": 26, "trunk": 24, "primary": 20, "secondary": 16, "tertiary": 12, "unclassified": 8, "residential": 7.5, "living_street": 6, "service": 4.5, "pedestrian": 6,
         "motorway_link": 9, "trunk_link": 9, "primary_link": 8, "secondary_link": 8, "tertiary_link": 7, "road": 7}
AREAS = [("leisure", {"park", "garden", "golf_course", "nature_reserve"}, "park"), ("landuse", {"grass", "forest", "recreation_ground", "village_green", "cemetery", "meadow"}, "park"), ("natural", {"wood", "scrub", "grassland"}, "park"),
         ("leisure", {"pitch", "track", "stadium", "sports_centre"}, "pitch"), ("landuse", {"farmland", "orchard", "farmyard", "allotments"}, "field"), ("amenity", {"school", "university", "college", "kindergarten"}, "school"),
         ("amenity", {"hospital", "clinic"}, "hospital"), ("place", {"square"}, "plaza"), ("landuse", {"industrial", "port", "railway"}, "industrial"), ("landuse", {"commercial", "retail"}, "commercial"),
         ("landuse", {"residential"}, "residential"), ("natural", {"water"}, "water"), ("natural", {"sand", "beach"}, "sand"), ("landuse", {"construction", "brownfield"}, "industrial")]


def fetch(url, path: Path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0"}), timeout=90) as reply:
            path.write_bytes(reply.read())
        time.sleep(1)
    return path


class Frame:
    """Local metres, x east and y north, origin in the south-west corner."""

    def __init__(self, lat, lon):
        self.lat, self.lon, self.k = lat, lon, math.cos(math.radians(lat))

    def xy(self, lat, lon):
        return (np.radians(np.asarray(lon) - self.lon) * EARTH * self.k + SIZE / 2, np.radians(np.asarray(lat) - self.lat) * EARTH + SIZE / 2)

    def geo(self, x, y):
        return self.lat + np.degrees((np.asarray(y) - SIZE / 2) / EARTH), self.lon + np.degrees((np.asarray(x) - SIZE / 2) / (EARTH * self.k))


def elevation(frame, cache):
    """Bare ground on the wide grid: buildings that SRTM caught are opened away, hills are kept."""
    from PIL import Image

    axis = -0.7 * SIZE + np.arange(N) * 2.4 * SIZE / (N - 1)
    x, y = np.meshgrid(axis, axis)
    lat, lon = frame.geo(x, y)
    u = (lon + 180) / 360 * 2**Z
    v = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * 2**Z
    x0, y0, x1, y1 = int(u.min()), int(v.min()), int(u.max()), int(v.max())
    mosaic = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256))
    for tx in range(x0, x1 + 1):
        for ty in range(y0, y1 + 1):
            tile = fetch(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{tx}/{ty}.png", cache / "dem" / f"{Z}_{tx}_{ty}.png")
            rgb = np.asarray(Image.open(tile).convert("RGB"), float)
            mosaic[(ty - y0) * 256:(ty - y0 + 1) * 256, (tx - x0) * 256:(tx - x0 + 1) * 256] = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768
    px, py = (u - x0) * 256 - 0.5, (v - y0) * 256 - 0.5
    i, j = np.clip(px.astype(int), 0, mosaic.shape[1] - 2), np.clip(py.astype(int), 0, mosaic.shape[0] - 2)
    a, b = np.clip(px - i, 0, 1), np.clip(py - j, 0, 1)
    raw = (mosaic[j, i] * (1 - a) + mosaic[j, i + 1] * a) * (1 - b) + (mosaic[j + 1, i] * (1 - a) + mosaic[j + 1, i + 1] * a) * b
    opened = _slide(_slide(raw, 5, np.min), 5, np.max)
    relief = _slide(raw, 25, np.max) - _slide(raw, 25, np.min)
    flat = np.clip((90 - relief) / 45, 0, 1)  # only level ground can have buildings mistaken for terrain
    return _smooth(_smooth(raw * (1 - flat) + opened * flat))


def _slide(a, size, how):
    pad = size // 2
    b = np.pad(a, pad, mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(b, size, axis=0)
    c = how(view, axis=-1)
    return how(np.lib.stride_tricks.sliding_window_view(c, size, axis=1), axis=-1)


def _smooth(a):
    b = np.pad(a, 1, mode="edge")
    b = (b[:-2] + 2 * b[1:-1] + b[2:]) / 4
    return (b[:, :-2] + 2 * b[:, 1:-1] + b[:, 2:]) / 4


def osm(frame, name, cache):
    """Nodes, ways and relations of the area with a small margin."""
    la0, lo0 = frame.geo(-60, -60)
    la1, lo1 = frame.geo(SIZE + 60, SIZE + 60)
    path = fetch(f"https://api.openstreetmap.org/api/0.6/map?bbox={lo0:.5f},{la0:.5f},{lo1:.5f},{la1:.5f}", cache / f"{name}.osm")
    nodes, points, ways, relations = {}, [], {}, []
    for e in ET.parse(path).getroot():
        tags = {t.get("k"): t.get("v") for t in e.findall("tag")}
        if e.tag == "node":
            nodes[e.get("id")] = tuple(float(v) for v in frame.xy(float(e.get("lat")), float(e.get("lon"))))
            if tags:
                points.append((nodes[e.get("id")], tags))
        elif e.tag == "way":
            ways[e.get("id")] = ([n.get("ref") for n in e.findall("nd")], tags)
        elif e.tag == "relation":
            relations.append(([(m.get("ref"), m.get("role")) for m in e.findall("member") if m.get("type") == "way"], tags))
    return nodes, points, ways, relations


def polygons(nodes, ways, relations):
    """All closed shapes with their tags, multipolygons assembled as far as the extract allows."""
    from shapely.geometry import LineString, Polygon
    from shapely.ops import polygonize, unary_union

    for refs, tags in ways.values():
        if len(refs) > 3 and refs[0] == refs[-1] and tags:
            yield Polygon([nodes[r] for r in refs if r in nodes]).buffer(0), tags
    for members, tags in relations:
        if tags.get("type") != "multipolygon":
            continue
        lines = {role: [LineString([nodes[r] for r in ways[ref][0] if r in nodes]) for ref, rr in members if rr == role and ref in ways and len(ways[ref][0]) > 1] for role in ("outer", "inner")}
        outer = unary_union(list(polygonize(unary_union(lines["outer"])))) if lines["outer"] else None
        if outer is not None and not outer.is_empty:
            yield (outer.difference(unary_union(list(polygonize(unary_union(lines["inner"]))))) if lines["inner"] else outer), tags


def roof_heights(site, cache):
    """CNBH-10m sampler: height above ground at local coordinates, NaN where nothing is built."""
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import from_bounds

    path = cache / f"h_{site['tile']}_{site['lat']}.npz"
    if not path.exists():
        with rasterio.open(f"/vsicurl/https://zenodo.org/api/records/7923866/files/CNBH10m_{site['tile']}.tif/content") as d:
            (x,), (y,) = transform("EPSG:4326", d.crs, [site["lon"]], [site["lat"]])
            window = from_bounds(x - 1650, y - 1650, x + 1650, y + 1650, d.transform).round_offsets().round_lengths()
            np.savez_compressed(path, h=d.read(1, window=window), t=np.array(d.window_transform(window))[:6], epsg=d.crs.to_epsg())
    with np.load(path) as f:
        h, t, epsg = f["h"], f["t"], int(f["epsg"])

    def sample(lat, lon):
        x, y = (np.asarray(v) for v in transform("EPSG:4326", f"EPSG:{epsg}", np.atleast_1d(lon).tolist(), np.atleast_1d(lat).tolist()))
        i, j = ((x - t[2]) / t[0]).astype(int), ((y - t[5]) / t[4]).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < h.shape[1]) & (j < h.shape[0])
        out = np.full(len(x), np.nan)
        out[ok] = h[j[ok], i[ok]]
        return np.where(out > 2, out, np.nan)

    return sample


def style_of(tags, area, height):
    kind, amenity = tags.get("building", "yes"), tags.get("amenity", "")
    if kind in ("industrial", "warehouse", "factory", "hangar") or tags.get("landuse") == "industrial":
        return INDUSTRIAL
    if amenity or kind in ("school", "university", "hospital", "public", "civic", "government", "college", "kindergarten", "train_station", "church", "temple", "museum", "sports_centre", "stadium") or tags.get("office") == "government":
        return PUBLIC
    if kind in ("commercial", "office", "retail", "hotel", "supermarket", "mall") or tags.get("shop") or tags.get("tourism") == "hotel" or tags.get("office"):
        return PODIUM if area > 2600 and height < 32 else OFFICE
    if kind in ("house", "detached", "hut", "farm", "terrace", "semidetached_house", "bungalow") or area < 150 and height < 15:
        return HOUSE
    if kind in ("apartments", "residential", "dormitory"):
        return RES
    return PODIUM if area > 3600 and height < 26 else OFFICE if height > 48 and area < 2600 else RES


CLASSES = {"residential": RES, "commercial": OFFICE, "industrial": INDUSTRIAL, "education": PUBLIC, "government": PUBLIC, "medical": PUBLIC, "public": PUBLIC, "sport": PUBLIC, "cultur": PUBLIC}


def build(name, cache: Path):
    from PIL import Image, ImageDraw
    from shapely.geometry import LineString, Point, Polygon, box
    from shapely.ops import unary_union

    site = SITES[name]
    frame, area = Frame(site["lat"], site["lon"]), box(0, 0, SIZE, SIZE)
    nodes, points, ways, relations = osm(frame, name, cache)
    shapes = [(g, t) for g, t in polygons(nodes, ways, relations) if not g.is_empty and g.intersects(area)]
    height = elevation(frame, cache)
    axis = -0.7 * SIZE + np.arange(N) * 2.4 * SIZE / (N - 1)
    gx, gy = np.meshgrid(axis, axis)

    # -- buildings -------------------------------------------------------------
    sample = roof_heights(site, cache)
    raw = []
    if site.get("cbmf"):
        import pyogrio

        (la0, lo0), (la1, lo1) = frame.geo(0, 0), frame.geo(SIZE, SIZE)
        meta, _, geometry, fields = pyogrio.raw.read(cache / site["cbmf"], bbox=(float(lo0), float(la0), float(lo1), float(la1)))
        columns = dict(zip(meta["fields"], fields))
        import shapely

        for blob, h, kind in zip(geometry, columns["Height"], columns["class_pred"]):
            for part in getattr(shapely.from_wkb(blob), "geoms", []):
                raw.append((Polygon(np.c_[frame.xy(np.array(part.exterior.coords)[:, 1], np.array(part.exterior.coords)[:, 0])]).buffer(0), {"function": str(kind).lower()}, float(h)))
    else:
        raw = [(p, t, None) for g, t in shapes if t.get("building") and t["building"] != "no" for p in getattr(g, "geoms", [g])]
    outlines = []
    for shape, tags, given in raw:
        shape = shape.simplify(0.8)
        if shape.geom_type != "Polygon" or shape.area < 28 or not area.contains(shape.centroid):
            continue
        shape = shape.intersection(area)
        if shape.geom_type != "Polygon" or shape.is_empty:
            continue
        ring = np.array(Polygon(shape.exterior).exterior.coords)[:-1]
        if not Polygon(ring).exterior.is_ccw:
            ring = ring[::-1]
        if 3 <= len(ring) <= 90:
            outlines.append((shape, ring, np.array(shape.representative_point().coords[0]), tags, given))
    # one coordinate transform for all sample points: corners pulled halfway in, plus an interior point
    spots = np.vstack([np.vstack([ring * 0.5 + inner * 0.5, inner]) for _, ring, inner, _, _ in outlines])
    seen = np.split(sample(*frame.geo(spots[:, 0], spots[:, 1])), np.cumsum([len(o[1]) + 1 for o in outlines])[:-1])
    rings, rows = [], []
    for (shape, ring, inner, tags, given), values in zip(outlines, seen):
        try:
            h = float(tags["height"].split()[0]) if tags.get("height") else float(tags["building:levels"]) * 3.1 + 1 if tags.get("building:levels") else None
        except ValueError:
            h = None
        measured = float(np.nanmedian(values)) if np.isfinite(values).any() else None
        h = h or (given if given and given > 2 else None) or measured or 6.0 + min(shape.area, 600) / 100
        if shape.area < 110 and not tags.get("height") and not tags.get("building:levels"):
            h = min(h, 9.5)  # a 10 m pixel cannot resolve a cottage next to a tower
        rect = np.array(shape.minimum_rotated_rectangle.exterior.coords)
        sides = sorted(np.hypot(*(rect[1:3] - rect[:2]).T))
        if tags.get("function") is not None:
            style = next((v for k, v in CLASSES.items() if k in tags["function"]), RES)
            style = HOUSE if style == RES and shape.area < 190 and h < 14 else style
        else:
            style = style_of(tags, shape.area, h)
        rows.append([inner[0], inner[1], sides[1], sides[0], min(max(h, 3.2), 180), style, shape.area])
        rings.append(ring)
    if not site.get("cbmf"):
        extra = _missing(sample, frame, rings, [r for r in ways.values() if r[1].get("highway") in WIDTH], nodes, [g for g, t in shapes if any(t.get(key) in values and kind in ("park", "pitch", "water", "sand") for key, values, kind in AREAS)])
        rings += [e[0] for e in extra]
        rows += [e[1] for e in extra]
    rows = np.array(rows)

    # -- water ---------------------------------------------------------------------
    level, sheet = None, site.get("sheet")
    wet = np.zeros_like(height, bool)
    if sheet == "polder":  # low farmland behind a dike; the lake outside stands several metres above it
        sheet, dike = None, LineString(site["dike"])
        gap = np.array([[dike.distance(Point(px, py)) for px in axis] for py in axis])
        lake = Polygon([*site["dike"], (6000, -2100), (6000, 6000), (-433, 6000)])
        wet = np.array([[lake.contains(Point(px, py)) for px in axis] for py in axis])
        relief = _smooth(_smooth(_smooth(height)))
        relief = np.clip((relief - np.median(relief[~wet])) * 0.35, -0.8, 0.8)  # crops and trees make the public elevation noisy here
        level = site["lake_m"]
        height = np.where(wet, level - 5.0, site["ground_m"] + relief)
        height = np.maximum(height, level + 1.8 - np.maximum(gap - 12, 0) / 3)
        wet &= gap > 18
    lines = [LineString([nodes[r] for r in refs if r in nodes]) for refs, t in ways.values() if t.get("natural") == "coastline" and sum(r in nodes for r in refs) > 1]
    big = [LineString([nodes[r] for r in ways[ref][0] if r in nodes]) for members, t in relations if t.get("natural") == "water" for ref, role in members if role != "inner" and ref in ways and sum(r in nodes for r in ways[ref][0]) > 1]
    if sheet:
        level = 0.0 if sheet == "sea" else float(np.percentile(height, 1.5)) + 0.4
        seed = height <= level + (0.8 if sheet == "sea" else 1.0)
        # shoreline from the map, open water beyond it from the terrain
        fine = 10.0
        n = int(2.4 * SIZE / fine)
        canvas = Image.new("L", (n, n), 0)
        draw = ImageDraw.Draw(canvas)
        for line in lines + big:
            draw.line([((x + 0.7 * SIZE) / fine, (y + 0.7 * SIZE) / fine) for x, y in line.coords], fill=255, width=2)
        low = np.asarray(Image.fromarray(seed.astype(np.uint8) * 255).resize((n, n), Image.BILINEAR)) > 127
        built = Image.new("L", (n, n), 0)
        for ring in rings:
            ImageDraw.Draw(built).polygon([((x + 0.7 * SIZE) / fine, (y + 0.7 * SIZE) / fine) for x, y in ring], fill=255)
        barrier = np.asarray(canvas) > 0
        for refs, t in ways.values():
            if t.get("highway") in WIDTH and not t.get("bridge"):
                draw.line([((nodes[r][0] + 0.7 * SIZE) / fine, (nodes[r][1] + 0.7 * SIZE) / fine) for r in refs if r in nodes], fill=255, width=1)
        blocked = barrier | (np.asarray(built) > 0) | (np.asarray(canvas) > 0)
        water = _flood(low & ~blocked)
        wet = np.asarray(Image.fromarray(water.astype(np.uint8) * 255).resize((N, N), Image.BILINEAR)) > 118

    # -- terrain datum: water (or the valley floor) becomes 1 m ------------------------------
    inside = (gx >= 0) & (gx <= SIZE) & (gy >= 0) & (gy <= SIZE)
    datum = (level if level is not None else float(np.percentile(height[inside], 0.5)) - 2.0) - 1.0
    z = height - datum
    if sheet:
        z = np.where(wet, -4.0, np.maximum(z, 3.2))
        z = np.where(wet, z, np.maximum(_smooth(np.where(wet, 3.2, z)), 3.0))
    ground = _sampler(z)

    # -- roads, land use, landmarks ---------------------------------------------------------
    roads = []
    for refs, t in ways.values():
        if t.get("highway") in WIDTH and t.get("area") != "yes" and t.get("tunnel") != "yes":
            line = [nodes[r] for r in refs if r in nodes]
            if len(line) > 1:
                cut = LineString(line).intersection(area)
                for part in getattr(cut, "geoms", [cut]):
                    if part.geom_type == "LineString" and part.length > 8:
                        lanes = t.get("lanes", "")
                        width = max(WIDTH[t["highway"]], float(lanes) * 3.4) if lanes.replace(".", "").isdigit() else WIDTH[t["highway"]]
                        roads.append({"p": np.round(np.array(part.simplify(0.6).coords), 1).tolist(), "w": min(width, 34), "c": t["highway"].replace("_link", ""), "b": int(bool(t.get("bridge")))})
    areas = []
    for shape, t in shapes:
        kind = next((k for key, values, k in AREAS if t.get(key) in values), None)
        if kind is None or t.get("building"):
            continue
        for part in getattr(shape.intersection(area), "geoms", [shape.intersection(area)]):
            if part.geom_type == "Polygon" and part.area > 120:
                areas.append({"k": kind, "p": np.round(np.array(Polygon(part.exterior).simplify(1.2).exterior.coords)[:-1], 1).tolist(), "n": t.get("name", ""), "s": part.area})
    rivers = []
    for refs, t in ways.values():
        if t.get("waterway") in ("river", "stream", "canal") and t.get("tunnel") is None:
            line = [nodes[r] for r in refs if r in nodes]
            if len(line) > 1:
                try:
                    width = float(t.get("width", ""))
                except ValueError:
                    width = {"river": 34, "canal": 16, "stream": 6}[t["waterway"]]
                cut = LineString(line).intersection(area)
                rivers += [{"p": np.round(np.array(part.simplify(1.0).coords), 1).tolist(), "w": width, "n": t.get("name", "")} for part in getattr(cut, "geoms", [cut]) if part.geom_type == "LineString" and part.length > 15]

    named = [(Point(p), t) for p, t in points if t.get("name")] + [(g.representative_point(), t) for g, t in shapes if t.get("name")]
    # public places only: no authorities, police or military on the map
    private = re.compile(r"政府|委|局|公安|派出所|检察|法院|监察|监狱|军|武警|部队|塑像|石棺")
    named = [(p, t) for p, t in named if not private.search(t["name"]) or t["name"] == "红军广场"]
    picks = []
    rules = [("hospital", lambda t: t.get("amenity") in ("hospital",) or t["name"].endswith("医院"), 2), ("school", lambda t: t.get("amenity") in ("school", "university", "college") or t["name"].endswith(("中学", "小学", "学校")), 3),
             ("stadium", lambda t: t.get("leisure") in ("stadium", "sports_centre") or "体育" in t["name"], 1), ("park", lambda t: t.get("leisure") == "park" or t["name"].endswith("公园"), 2),
             ("place", lambda t: t.get("railway") == "station" or t.get("tourism") in ("attraction", "museum") or t.get("place") == "square" or t["name"].endswith(("广场", "车站")), 3)]
    centre = Point(SIZE / 2, SIZE / 2)
    for use, test, count in rules:
        found = sorted(((p.distance(centre), p, t["name"]) for p, t in named if test(t) and area.contains(p) and len(t["name"]) <= 14), key=lambda q: q[0])
        for _, p, label in found:
            if sum(k["use"] == use for k in picks) >= count:
                break
            if all(math.hypot(k["x"] - p.x, k["y"] - p.y) > 150 for k in picks) and (float(ground(p.x, p.y)) > 1.5 or site.get("sheet") == "polder"):
                picks.append({"name": label, "use": use, "x": round(p.x, 1), "y": round(p.y, 1), "z": round(float(ground(p.x, p.y)), 1)})
    # the command centre is our own choice of site, not a statement about any real institution
    far = np.hypot(rows[:, 0] - SIZE / 2, rows[:, 1] - SIZE / 2)
    k = int(np.argmax(np.where((rows[:, 6] > 250) & (rows[:, 4] > 12), rows[:, 4] * np.exp(-((far / 420) ** 2)), 0)))
    picks.insert(0, {"name": "指挥中心（选址）", "use": "command", "x": round(float(rows[k, 0]), 1), "y": round(float(rows[k, 1]), 1), "z": round(float(ground(*rows[k, :2])), 1)})

    # -- footprint raster, ground under every building, trees ----------------------------------------
    n = int(SIZE / CELL)
    canvas = Image.new("I", (n, n), 0)
    pen = ImageDraw.Draw(canvas)
    for k in np.argsort(rows[:, 4]) if len(rows) else []:
        pen.polygon([(x / CELL - 0.5, y / CELL - 0.5) for x, y in rings[k]], fill=int(k) + 1)
    footprint = np.asarray(canvas).astype(np.uint16)
    bases = np.array([min(float(np.min(ground(r[:, 0], r[:, 1]))), float(ground(c[0], c[1]))) for r, c in zip(rings, rows)]) if len(rows) else np.zeros(0)
    keep = bases > (1.5 if site.get("sheet") != "polder" else -90)
    rng = np.random.default_rng(11)
    trees = []
    for a in areas:
        if a["k"] == "park":
            shape = Polygon(a["p"]).buffer(0)
            x0, y0, x1, y1 = shape.bounds
            want = min(int(shape.area / 210), 500)
            tries = rng.uniform((x0, y0), (x1, y1), (want * 3, 2))
            trees += [p for p in tries if shape.contains(Point(p))][:want]
    slope = np.hypot(*np.gradient(z, 2.4 * SIZE / (N - 1)))
    tilt = _sampler(slope)
    wild = rng.uniform(-0.5 * SIZE, 1.5 * SIZE, (26000, 2))
    wild = wild[(tilt(wild[:, 0], wild[:, 1]) > 0.13) & (ground(wild[:, 0], wild[:, 1]) > 4)][:3600]
    spots = np.vstack([np.array(trees).reshape(-1, 2), wild])
    ij = (spots / CELL).astype(int)
    inner = ((ij >= 0) & (ij < n)).all(1)
    free = np.ones(len(spots), bool)
    free[inner] = footprint[ij[inner, 1], ij[inner, 0]] == 0
    spots = spots[free & (ground(spots[:, 0], spots[:, 1]) > (1.8 if site.get("sheet") != "polder" else -90))]
    trees = np.c_[spots, rng.uniform(0.8, 1.7, len(spots))]

    mud = _gully(ground, rows, rivers) if name == "debris_flow" else []

    offsets = np.cumsum([0] + [len(r) for r in rings]).astype(np.int32)
    # drop drowned buildings while keeping raster ids in step
    remap = np.zeros(len(rows) + 1, np.uint16)
    remap[1:][keep] = np.arange(1, keep.sum() + 1)
    footprint = remap[footprint]
    kept = [rings[k] for k in np.flatnonzero(keep)]
    offsets = np.cumsum([0] + [len(r) for r in kept]).astype(np.int32)
    info = {**{k: site[k] for k in ("place", "lat", "lon")}, "disaster": name, "size": SIZE, "datum": round(datum, 1), "water_level": 1.0 if site.get("sheet") else None, "roads": roads,
            "areas": sorted(areas, key=lambda a: -a.pop("s")), "rivers": rivers, "landmarks": picks, "mud": mud, "dike": site.get("dike"), "breach": site.get("breach"), "stats": {"buildings": int(keep.sum()), "roads_km": round(sum(LineString(r["p"]).length for r in roads) / 1000, 1),
            "relief_m": round(float(np.ptp(z[inside & ~wet])), 0)}, "sources": ["OpenStreetMap contributors (ODbL)", "CBMF (CC BY 4.0)" if site.get("cbmf") else "CNBH-10m heights (CC BY 4.0)", "Mapzen / SRTM elevation"]}
    np.savez_compressed(HERE / f"{name}.npz", terrain=np.round(z * 10).astype(np.int16), footprint=footprint, rings=np.round(np.vstack(kept) * 10).astype(np.int16), offsets=offsets,
                        buildings=np.c_[rows[keep][:, :6], bases[keep]].astype(np.float32), trees=trees.astype(np.float32), lake=np.packbits(wet), info=np.frombuffer(json.dumps(info, ensure_ascii=False).encode(), np.uint8))
    print(name, info["place"], info["stats"], "water", round(float((wet & inside).sum() / inside.sum()), 2), "landmarks", [f"{k['use']}:{k['name']}" for k in picks][:9], (HERE / f"{name}.npz").stat().st_size // 1024, "KB", flush=True)


def _missing(sample, frame, rings, streets, nodes, open_land):
    """Blocks the height map shows as built although nobody has mapped their outlines.

    Their height is measured; the outline is a plain slab laid out along the neighbouring streets."""
    from shapely.geometry import LineString, Polygon, box
    from shapely.ops import unary_union
    from shapely.prepared import prep

    lines, bins = [], np.zeros(45)
    for refs, t in streets:
        line = [nodes[r] for r in refs if r in nodes]
        if len(line) > 1:
            width = WIDTH[t["highway"]]
            lines.append(LineString(line).buffer(width / 2 + 5))
            for (ax, ay), (bx, by) in zip(line[:-1], line[1:]):
                bins[int(math.degrees(math.atan2(by - ay, bx - ax)) % 90 / 2)] += math.hypot(bx - ax, by - ay)
    lay = math.radians(float(np.argmax(bins)) * 2 + 1)
    taken = unary_union([Polygon(r).buffer(7) for r in rings] + lines + list(open_land))
    blocked, rng, out = prep(taken), np.random.default_rng(17), []
    step = 27.0
    centre = np.array([SIZE / 2, SIZE / 2])
    along, across = np.array([math.cos(lay), math.sin(lay)]), np.array([-math.sin(lay), math.cos(lay)])
    count = int(SIZE * 0.75 / step)
    spots = np.array([centre + along * (a * 52.0) + across * (b * step) for a in range(-count // 2 - 6, count // 2 + 7) for b in range(-count, count + 1)])
    spots = spots[((spots > 25) & (spots < SIZE - 25)).all(1)]
    tests = np.vstack([spots + along * d for d in (-14, 0, 14)])
    seen = sample(*frame.geo(tests[:, 0], tests[:, 1])).reshape(3, -1)
    for (x, y), h in zip(spots, seen.T):
        if np.isfinite(h).sum() < 2 or np.nanmedian(h) < 7:
            continue
        height = float(np.nanmedian(h))
        length, depth = (rng.uniform(30, 44), rng.uniform(11, 14)) if height < 34 else (rng.uniform(24, 34), rng.uniform(15, 20))
        a, b = along * length / 2, across * depth / 2
        ring = np.array([np.array([x, y]) + s * a + t * b for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        shape = Polygon(ring)
        if blocked.intersects(shape) or not box(0, 0, SIZE, SIZE).contains(shape):
            continue
        out.append((ring, [x, y, length, depth, min(height, 120), RES if height < 60 else OFFICE, shape.area]))
    return out


def _sampler(grid):
    step, origin = 2.4 * SIZE / (N - 1), -0.7 * SIZE

    def at(x, y):
        u, v = np.clip((np.asarray(x, float) - origin) / step, 0, N - 1.001), np.clip((np.asarray(y, float) - origin) / step, 0, N - 1.001)
        i, j = u.astype(int), v.astype(int)
        a, b = u - i, v - j
        return (grid[j, i] * (1 - a) + grid[j, i + 1] * a) * (1 - b) + (grid[j + 1, i] * (1 - a) + grid[j + 1, i + 1] * a) * b
    return at


def _flood(low):
    """Connected open water, grown from its largest patch."""
    label = np.zeros(low.shape, np.int32)
    best, count = 0, 0
    sizes = {}
    for start in zip(*np.nonzero(low[::12, ::12])):
        s = (start[0] * 12, start[1] * 12)
        if label[s]:
            continue
        count += 1
        stack, label[s], total = [s], count, 0
        while stack:
            j, i = stack.pop()
            total += 1
            for a, b in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
                if 0 <= a < low.shape[0] and 0 <= b < low.shape[1] and low[a, b] and not label[a, b]:
                    label[a, b] = count
                    stack.append((a, b))
        sizes[count] = total
    if not sizes:
        return np.zeros(low.shape, bool)
    best = max(sizes, key=sizes.get)
    return np.isin(label, [k for k, v in sizes.items() if v > 0.05 * sizes[best] and v > 400])


def _gully(ground, rows, rivers):
    """Follow the steepest descent from the hillside above the town; that is where a debris flow would run."""
    town = np.average(rows[:, :2], axis=0, weights=rows[:, 6])
    best = None
    for angle in np.linspace(0, 2 * np.pi, 48, endpoint=False):
        x, y = town + 1150 * np.array([np.cos(angle), np.sin(angle)])
        if not (60 < x < SIZE - 60 and 60 < y < SIZE - 60):
            continue
        path = [(x, y)]
        for _ in range(130):
            ring = [(x + 16 * np.cos(a), y + 16 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 20, endpoint=False)]
            low = min(ring, key=lambda p: float(ground(*p)))
            if float(ground(*low)) >= float(ground(x, y)) - 0.02 or not (30 < low[0] < SIZE - 30 and 30 < low[1] < SIZE - 30):
                break
            x, y = low
            path.append(low)
        p = np.array(path)
        drop = float(ground(*path[0]) - ground(*path[-1]))
        hit = sum(np.hypot(p[:, 0] - r[0], p[:, 1] - r[1]).min() < 40 for r in rows)
        score = min(hit, 40) * 4 + drop
        if len(path) > 25 and (best is None or score > best[0]):
            best = (score, path)
    if best is None:
        return []
    n = len(best[1])
    return [[round(float(x), 1), round(float(y), 1), round(14 + 46 * (k / n) ** 1.4, 1)] for k, (x, y) in enumerate(best[1])]


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    for key in sys.argv[2:] or SITES:
        build(key, cache)
