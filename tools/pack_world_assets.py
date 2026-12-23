"""Turn the downloaded material into the few packed files the browser loads.

    python tools/pack_world_assets.py CACHE_DIR [surfaces|facades|skies ...]

Every file holds square layers in two columns, row by row: colour, and a second file with normal x, normal y and either
roughness (surfaces) or the glass mask (facades).  Office facades are photographic CC0 material; the flats, village
houses, schools and shop fronts common in Chinese towns are drawn here, storey by storey.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parents[1] / "frontend" / "src" / "assets" / "world"
SIDE = 1024
SURFACES = ["asphalt_02", "concrete_pavement", "aerial_grass_rock", "forrest_ground_01", "dirt_aerial_02", "aerial_rocks_02", "brown_mud_03", "rubble", "concrete_debris", "clay_roof_tiles", "grey_roof_01", "gravel_concrete_03",
            "aerial_beach_01", "CorrugatedSteel005"]
OFFICES = ["Facade018A", "Facade019A", "Facade020A", "Facade021A", "Facade022A", "Facade023A", "Facade024A", "Facade006"]
SKIES = ["overcast_soil_puresky", "kloofendal_overcast_puresky", "mud_road_puresky", "drackenstein_quarry_puresky", "kloppenheim_07_puresky"]


def load(path, mode="RGB"):
    return np.asarray(Image.open(path).convert(mode).resize((SIDE, SIDE), Image.LANCZOS), np.float32) / 255


def save(name, layers, quality):
    layers = [np.clip(a, 0, 1) for a in layers] + [np.zeros_like(layers[0])] * (len(layers) % 2)
    strip = np.concatenate([np.concatenate(layers[k:k + 2], 1) for k in range(0, len(layers), 2)])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.webp"
    Image.fromarray(np.round(strip * 255).astype(np.uint8)).save(path, quality=quality, method=6)
    print(name, strip.shape, path.stat().st_size // 1024, "KB", flush=True)


def surfaces(cache):
    colour, detail = [], []
    for name in SURFACES:
        if name.startswith("Corrugated"):
            stem = cache / "facades" / f"{name}_1K-JPG"
            c, n, r = load(f"{stem}_Color.jpg"), load(f"{stem}_NormalGL.jpg"), load(f"{stem}_Roughness.jpg", "L")
            c = np.repeat(c.mean(-1, keepdims=True), 3, -1) * 1.1  # tinted per roof in the shader
        else:
            stem = cache / "textures" / name
            c, n, r = load(f"{stem}_diff.jpg"), load(f"{stem}_nor.jpg"), load(f"{stem}_rough.jpg", "L")
            hidden = Path(f"{stem}_ao.jpg")
            if hidden.exists():
                c = c * (0.55 + 0.45 * load(hidden, "L"))[..., None]
        if name == "aerial_grass_rock":  # wet summer grass instead of dry moss
            c = c * np.array([0.72, 0.95, 0.62], np.float32)
        colour.append(c)
        detail.append(np.dstack([n[..., 0], n[..., 1], r]))
    c, d = canopy()
    colour.append(c)
    detail.append(d)
    save("surface_colour", colour, 82)
    save("surface_detail", detail, 80)


# -- drawn facades ------------------------------------------------------------------------

BIG = 2048


class Wall:
    """A wall section in metres, painted into colour, relief and glass."""

    def __init__(self, width, height, seed, paint):
        self.kx, self.ky, self.h = BIG / width, BIG / height, height
        self.random, self.noise = random.Random(seed), np.random.default_rng(seed)
        self.colour = Image.new("RGB", (BIG, BIG), paint)
        self.relief = Image.new("L", (BIG, BIG), 120)
        self.glass = Image.new("L", (BIG, BIG), 0)
        self.shade = Image.new("L", (BIG, BIG), 0)
        self.pens = [ImageDraw.Draw(i) for i in (self.colour, self.relief, self.glass, self.shade)]

    def box(self, x, y, w, h):
        return [round(x * self.kx), round((self.h - y - h) * self.ky), round((x + w) * self.kx) - 1, round((self.h - y) * self.ky) - 1]

    def rect(self, x, y, w, h, colour, level=None, glass=0):
        b = self.box(x, y, w, h)
        if b[2] <= b[0] or b[3] <= b[1]:
            return
        self.pens[0].rectangle(b, fill=colour)
        if level is not None:
            self.pens[1].rectangle(b, fill=level)
        self.pens[2].rectangle(b, fill=glass)

    def shadow(self, x, y, w, h, strength=90):
        self.pens[3].rectangle(self.box(x, y, w, h), fill=strength)

    def pick(self, *options):
        return self.random.choice(options)

    def pane(self, x, y, w, h):
        """Glass with whatever hangs behind it."""
        r = self.random
        dark = r.choice([(38, 46, 52), (30, 38, 44), (48, 58, 62), (42, 50, 50), (26, 32, 38)])
        self.rect(x, y, w, h, dark, 70, 230)
        kind = r.random()
        if kind < 0.42:
            cloth = r.choice([(168, 160, 146), (150, 152, 150), (138, 122, 104), (120, 132, 138), (176, 168, 158), (142, 116, 108)])
            part = r.uniform(0.25, 0.95)
            side = r.random() < 0.5
            self.rect(x + (0 if side else w * (1 - part)), y, w * part, h, cloth, 74, 140)
            for f in np.arange(0.05, part * w, 0.13):
                self.rect(x + (f if side else w - f - 0.03), y, 0.03, h, tuple(int(c * 0.82) for c in cloth), 72, 140)
        elif kind < 0.55:
            self.rect(x, y + h * r.uniform(0.3, 0.7), w, h, r.choice([(172, 172, 166), (150, 146, 136)]), 74, 150) if False else self.rect(x, y + h * 0.55, w, h * 0.45, (158, 156, 148), 74, 150)

    def window(self, x, y, w, h, leaves=2, frame=(196, 198, 196), sill=True):
        self.shadow(x - 0.03, y + h - 0.02, w + 0.06, 0.14, 120)
        self.rect(x - 0.05, y - 0.05, w + 0.1, h + 0.1, frame, 96)
        part = w / leaves
        for k in range(leaves):
            self.pane(x + k * part + 0.035, y + 0.035, part - 0.07, h - 0.07)
        if h > 1.3:
            self.rect(x, y + h * 0.72, w, 0.05, frame, 98)
        if sill:
            self.rect(x - 0.1, y - 0.14, w + 0.2, 0.09, (150, 148, 142), 170)
            self.shadow(x - 0.1, y - 0.32, w + 0.2, 0.18, 70)

    def grille(self, x, y, w, h, steel=(150, 154, 154)):
        for k in np.arange(0, w + 0.01, 0.12):
            self.pens[0].rectangle(self.box(x + k, y, 0.022, h), fill=steel)
        for k in np.arange(0, h + 0.01, 0.4):
            self.pens[0].rectangle(self.box(x, y + k, w, 0.03), fill=steel)
        self.pens[1].rectangle(self.box(x, y + h, w, 0.05), fill=190)
        self.rect(x - 0.05, y + h, w + 0.1, 0.06, tuple(int(c * 0.9) for c in steel), 190)

    def cooler(self, x, y):
        self.shadow(x + 0.05, y - 0.5, 0.85, 0.52, 95)
        self.rect(x, y, 0.85, 0.58, self.pick((206, 206, 200), (190, 190, 182), (214, 212, 204)), 210)
        cx, cy = x + 0.52, y + 0.29
        b = self.box(cx - 0.23, cy - 0.23, 0.46, 0.46)
        self.pens[0].ellipse(b, fill=(92, 94, 94))
        self.pens[0].ellipse([b[0] + 14, b[1] + 14, b[2] - 14, b[3] - 14], fill=(120, 122, 122))
        self.rect(x - 0.03, y - 0.06, 0.92, 0.05, (96, 82, 70), 200)

    def balcony(self, x, y, w, storey, open_air=False, rail=(178, 172, 160)):
        """Slab, parapet and glazing of a projecting balcony."""
        self.shadow(x - 0.05, y - 0.55, w + 0.1, 0.5, 120)
        if open_air:
            self.rect(x, y + 0.1, w, storey - 0.35, (62, 62, 60), 46)
            self.rect(x + 0.2, y + 0.1, w * 0.4, 2.1, (74, 80, 82), 48, 120)
            self.rect(x, y + 0.1, w, 0.95, rail, 215)
            for k in np.arange(0.1, w, 0.16):
                self.rect(x + k, y + 0.2, 0.05, 0.75, tuple(int(c * 0.7) for c in rail), 200)
            if self.random.random() < 0.6:
                for k in range(self.random.randint(2, 6)):
                    self.rect(x + 0.25 + k * 0.42, y + 1.25, 0.32, self.random.uniform(0.5, 0.9), self.pick((160, 70, 64), (74, 98, 138), (198, 192, 182), (92, 118, 96), (190, 160, 84), (60, 62, 70)), 190)
        else:
            self.rect(x, y + 0.05, w, storey - 0.2, (188, 190, 188), 205)
            leaves = max(int(round(w / 0.8)), 2)
            part = w / leaves
            for k in range(leaves):
                self.pane(x + k * part + 0.03, y + 1.02, part - 0.06, storey - 1.5)
            self.rect(x, y + 0.05, w, 0.92, rail, 215)
            self.rect(x, y + storey - 0.45, w, 0.08, (188, 190, 188), 208)
        self.rect(x - 0.06, y - 0.08, w + 0.12, 0.15, (158, 154, 146), 235)

    def pipe(self, x, tint=(176, 172, 162)):
        self.rect(x, 0, 0.09, self.h, tint, 165)
        self.shadow(x + 0.09, 0, 0.07, self.h, 60)

    def tiles(self, w, h, joint, strength):
        """Joint pattern of ceramic tiles, only on the wall."""
        wall = np.asarray(self.glass) == 0
        y, x = np.mgrid[0:BIG, 0:BIG]
        lines = ((x / self.kx) % w < joint) | ((y / self.ky) % h < joint)
        self.pattern = np.where(lines & wall, 1 - strength, 1.0).astype(np.float32)

    def finish(self, dirt=0.35):
        c = np.asarray(self.colour, np.float32) / 255
        shade = np.asarray(self.shade.filter(ImageFilter.GaussianBlur(9)), np.float32) / 255
        glass = np.asarray(self.glass, np.float32) / 255
        wall = 1 - np.clip(glass * 1.5, 0, 1)
        if hasattr(self, "pattern"):
            c = c * self.pattern[..., None]
        small = self.noise.random((64, 64))
        cloud = np.asarray(Image.fromarray((np.pad(small, 0) * 255).astype(np.uint8)).resize((BIG, BIG), Image.BICUBIC), np.float32) / 255
        streak = self.noise.random((6, 400))
        run = np.asarray(Image.fromarray((streak * 255).astype(np.uint8)).resize((BIG, BIG), Image.BICUBIC), np.float32) / 255
        stain = np.clip((run - 0.55) * 2.2, 0, 1) * 0.6 + np.clip((cloud - 0.5) * 1.4, 0, 1) * 0.5
        c = c * (1 - (dirt * stain * wall)[..., None] * np.array([0.42, 0.46, 0.55])) * (1 - 0.72 * shade)[..., None]
        c = c * (0.97 + 0.06 * self.noise.random((BIG, BIG, 1), np.float32))
        half = lambda a: np.asarray(Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((SIDE, SIDE), Image.LANCZOS), np.float32) / 255
        height = np.asarray(self.relief.filter(ImageFilter.GaussianBlur(1.4)).resize((SIDE, SIDE), Image.LANCZOS), np.float32) / 255
        dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 3.2
        dy = (np.roll(height, 1, 0) - np.roll(height, -1, 0)) * 3.2
        k = 1 / np.sqrt(dx**2 + dy**2 + 1)
        return half(c), np.dstack([0.5 - 0.5 * dx * k, 0.5 - 0.5 * dy * k, half(glass)])


def slab_block(seed, paint, rail, open_balconies, brick=False):
    """Six-storey walk-up flats: 14.4 m by 12 m, columns of kitchens, balconies and bedrooms."""
    w = Wall(14.4, 12.0, seed, paint)
    if brick:
        for f in range(4):
            w.rect(0, f * 3 - 0.18, 14.4, 0.36, (150, 146, 138), 150)
    for f in range(4):
        y = f * 3.0
        for bay in range(4):
            x = bay * 3.6
            if bay in (1, 2):
                w.balcony(x + 0.25, y + 0.1, 3.1, 3.0, open_air=open_balconies and w.random.random() < 0.6, rail=rail)
            else:
                left = bay == 0
                w.window(x + (0.5 if left else 1.5), y + 0.95, 1.6, 1.45, 2)
                if w.random.random() < 0.55:
                    w.grille(x + (0.42 if left else 1.42), y + 0.85, 1.76, 1.65)
                if w.random.random() < 0.8:
                    w.cooler(x + (2.35 if left else 0.4), y + 0.55)
                w.window(x + (2.45 if left else 0.45), y + 1.55, 0.6, 0.8, 1)
    w.pipe(3.5)
    w.pipe(10.72)
    w.tiles(0.24, 0.07, 0.012, 0.10 if not brick else 0.22)
    return w.finish(0.55 if brick else 0.42)


def tower_block(seed, paint, panel):
    """High-rise flats: bay windows, louvred cooler niches, coloured spandrels, 14.4 m by 12 m."""
    w = Wall(14.4, 12.0, seed, paint)
    for f in range(4):
        y = f * 3.0
        for bay in range(4):
            x = bay * 3.6
            if bay == 1:
                w.balcony(x + 0.15, y + 0.05, 3.3, 3.0, rail=(120, 128, 132))
                continue
            w.rect(x + 0.5, y - 0.02, 2.0, 0.72, panel, 150)
            w.window(x + 0.5, y + 0.72, 2.0, 1.85, 3, frame=(86, 90, 92), sill=False)
            w.rect(x + 2.62, y + 0.15, 0.78, 2.4, (166, 166, 160), 90)
            for k in np.arange(0.2, 2.45, 0.11):
                w.rect(x + 2.64, y + k, 0.74, 0.05, (128, 130, 128), 60)
    w.rect(7.1, 0, 0.18, 12, panel, 175)
    return w.finish(0.25)


def village_house(seed):
    """Village houses: white strip tiles, blue glass, railings, a roller door below.  12 m by 10.2 m."""
    w = Wall(12.0, 10.2, seed, (206, 204, 198))
    for f in range(3):
        y = f * 3.4
        w.rect(0, y - 0.12, 12, 0.3, (166, 92, 74) if f else (150, 146, 138), 175)
        for bay in range(3):
            x = bay * 4.0
            if f == 0 and bay == 1:
                w.rect(x + 0.4, 0.05, 3.2, 2.9, (142, 146, 150), 80)
                for k in np.arange(0.1, 2.9, 0.12):
                    w.rect(x + 0.4, k, 3.2, 0.03, (112, 116, 120), 66)
            elif bay == 1:
                w.balcony(x + 0.2, y + 0.15, 3.6, 3.3, open_air=True, rail=(196, 194, 188))
            else:
                w.window(x + 1.0, y + 1.0, 2.0, 1.6, 2, frame=(204, 206, 204))
                if w.random.random() < 0.5:
                    w.grille(x + 0.95, y + 0.95, 2.1, 1.75, (176, 180, 180))
        w.pens[0].rectangle(w.box(3.9, y, 0.22, 3.4), fill=(166, 92, 74))
        w.pens[0].rectangle(w.box(7.9, y, 0.22, 3.4), fill=(166, 92, 74))
    w.tiles(0.20, 0.06, 0.010, 0.13)
    return w.finish(0.5)


def school(seed):
    """Schools, clinics, stations: open corridors or long window bands, 21.6 m by 14.4 m."""
    w = Wall(21.6, 14.4, seed, (204, 200, 190))
    for f in range(4):
        y = f * 3.6
        w.rect(0, y - 0.1, 21.6, 0.42, (158, 78, 62), 190)
        for bay in range(6):
            x = bay * 3.6
            w.window(x + 0.35, y + 1.05, 2.9, 1.85, 4, frame=(210, 212, 210))
        for bay in range(7):
            w.rect(bay * 3.6 - 0.2, y, 0.4, 3.6, (212, 208, 198), 200)
    w.tiles(0.30, 0.15, 0.012, 0.08)
    return w.finish(0.35)


SHOPS = ["便利店", "五金建材", "药 店", "牛肉面馆", "水果蔬菜", "理 发", "超 市", "烟酒茶", "打印复印", "早 餐", "手机维修", "家 电", "洗 衣", "快餐盒饭", "母婴用品", "眼 镜"]


def shop_front(seed, font):
    """Ground-floor shops, 28.8 m by 4.2 m, stacked four times with different tenants."""
    w = Wall(28.8, 16.8, seed, (150, 146, 140))
    names = SHOPS[:]
    w.random.shuffle(names)
    for row in range(4):
        y = row * 4.2
        w.rect(0, y + 4.0, 28.8, 0.2, (160, 156, 148), 200)
        for k in range(7):
            x = k * 4.11
            sign = w.pick((150, 34, 30), (24, 84, 120), (30, 104, 72), (206, 150, 36), (222, 222, 216), (120, 42, 86), (44, 48, 54), (190, 78, 30))
            w.shadow(x, y + 2.6, 4.1, 0.35, 150)
            w.rect(x + 0.04, y + 2.95, 4.02, 1.02, sign, 235)
            label = names[(row * 7 + k) % len(names)]
            light = sum(sign) > 480
            size = 88 if len(label) < 4 else 74
            pen = ImageDraw.Draw(w.colour)
            face = ImageFont.truetype(font, size)
            box = w.box(x, y + 2.95, 4.1, 1.02)
            pen.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), label, font=face, anchor="mm", fill=(160, 30, 26) if light else w.pick((244, 240, 226), (250, 220, 120), (236, 238, 240)))
            state = w.random.random()
            if state < 0.55:  # shuttered, as during any storm
                w.rect(x + 0.2, y, 3.7, 2.9, w.pick((132, 136, 138), (120, 124, 130), (146, 142, 132)), 90)
                for s in np.arange(0.06, 2.9, 0.1):
                    w.rect(x + 0.2, y + s, 3.7, 0.028, (98, 101, 104), 70)
            else:
                w.rect(x + 0.2, y, 3.7, 2.9, (176, 178, 176), 100)
                for s in range(4):
                    w.pane(x + 0.26 + s * 0.91, y + 0.1, 0.83, 2.7)
            w.rect(x - 0.08, y, 0.24, 2.95, (168, 164, 156), 180)
    return w.finish(0.4)


def facades(cache):
    colour, detail = [], []
    for name in OFFICES:
        stem = cache / "facades" / f"{name}_1K-JPG"
        c, n = load(f"{stem}_Color.jpg"), load(f"{stem}_NormalGL.jpg")
        glass = np.clip((0.55 - load(f"{stem}_Roughness.jpg", "L")) * 3, 0, 1)
        colour.append(c)
        detail.append(np.dstack([n[..., 0], n[..., 1], glass]))
    import subprocess

    font = subprocess.run(["fc-match", "-f", "%{file}", "sans:lang=zh-cn:bold"], capture_output=True, text=True).stdout
    drawn = [slab_block(1, (196, 184, 160), (188, 178, 158), True), slab_block(2, (188, 186, 180), (170, 168, 162), False), slab_block(3, (142, 88, 70), (150, 142, 130), True, brick=True), tower_block(4, (198, 194, 184), (126, 88, 66)),
             tower_block(5, (176, 176, 172), (88, 98, 106)), village_house(6), school(7), shop_front(8, font)]
    for c, d in drawn:
        colour.append(c)
        detail.append(d)
    save("facade_colour", colour, 84)
    save("facade_detail", detail, 82)
    sheet = np.concatenate([np.concatenate([c for c, _ in drawn[:4]], 1), np.concatenate([c for c, _ in drawn[4:]], 1)])
    Image.fromarray((np.clip(sheet, 0, 1) * 255).astype(np.uint8)).resize((2048, 1024), Image.LANCZOS).save("/tmp/rn/shots/s_drawn.png")


def radiance(path):
    """Decode a Radiance .hdr file (new run-length format)."""
    data = path.read_bytes()
    head = data.index(b"\n\n") + 2
    line = data.index(b"\n", head)
    _, height, _, width = data[head:line].split()
    height, width, at = int(height), int(width), line + 1
    raw = np.frombuffer(data, np.uint8)
    out = np.zeros((height, 4, width), np.uint8)
    for j in range(height):
        at += 4
        for channel in range(4):
            i = 0
            while i < width:
                n = int(raw[at])
                if n > 128:
                    out[j, channel, i:i + n - 128] = raw[at + 1]
                    i, at = i + n - 128, at + 2
                else:
                    out[j, channel, i:i + n] = raw[at + 1:at + 1 + n]
                    i, at = i + n, at + 1 + n
    scale = np.ldexp(1.0, out[:, 3].astype(int) - 136)
    return (out[:, :3] * scale[:, None]).transpose(0, 2, 1).astype(np.float32)


def skies(cache, names=SKIES):
    """Lighting keeps the untouched 1K file.  The visible dome is the upper part of the 4K sky, squeezed into eight bits
    as (L / (1 + L)) ** (1 / 2.2), which the shader undoes."""
    (OUT / "sky").mkdir(parents=True, exist_ok=True)
    for name in names:
        (OUT / "sky" / f"{name}.hdr").write_bytes((cache / "skies" / f"{name}_1k.hdr").read_bytes())
        light = radiance(cache / "skies" / f"{name}_4k.hdr")
        rows = int(light.shape[0] * (0.5 + 4 / 180))  # down to four degrees below the horizon
        light = light[:rows] / np.percentile(light[:rows].mean(-1), 60) * 0.55
        packed = (light / (1 + light)) ** (1 / 2.2)
        path = OUT / "sky" / f"{name}.webp"
        Image.fromarray(np.round(np.clip(packed, 0, 1) * 255).astype(np.uint8)).save(path, quality=86, method=5)
        print(name, light.shape, path.stat().st_size // 1024, "KB", flush=True)


def canopy(seed=3):
    """Closed summer forest from above: overlapping crowns, 64 m across, seamless."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32)
    height, tone = np.zeros((SIDE, SIDE), np.float32), np.zeros((SIDE, SIDE, 3), np.float32)
    greens = np.array([[0.105, 0.165, 0.065], [0.13, 0.20, 0.075], [0.085, 0.145, 0.06], [0.16, 0.215, 0.09], [0.12, 0.175, 0.085]], np.float32)
    for _ in range(620):
        cx, cy, r = rng.random() * SIDE, rng.random() * SIDE, rng.uniform(26, 64)
        dx, dy = np.abs(x - cx), np.abs(y - cy)
        dx, dy = np.minimum(dx, SIDE - dx), np.minimum(dy, SIDE - dy)
        a = np.arctan2(dy, dx)
        d2 = (dx * dx + dy * dy) / (r * (1 + 0.12 * np.sin(a * 5 + cx))) ** 2
        dome = np.where(d2 < 1, np.sqrt(np.maximum(1 - d2, 0)) * r * 0.9 + rng.uniform(0, 26), 0)
        over = dome > height
        height = np.where(over, dome, height)
        tone[over] = greens[rng.integers(len(greens))] * rng.uniform(0.8, 1.25)
    leaf = rng.random((SIDE // 4, SIDE // 4)).astype(np.float32)
    leaf = np.asarray(Image.fromarray((leaf * 255).astype(np.uint8)).resize((SIDE, SIDE), Image.BICUBIC), np.float32) / 255
    fine = rng.random((SIDE, SIDE)).astype(np.float32)
    height = height + leaf * 9 + fine * 3
    low = height / height.max()
    colour = tone * (0.35 + 0.95 * low)[..., None] * (0.75 + 0.5 * leaf)[..., None] * (0.85 + 0.3 * fine)[..., None]
    dx, dy = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.17, (np.roll(height, 1, 0) - np.roll(height, -1, 0)) * 0.17
    k = 1 / np.sqrt(dx**2 + dy**2 + 1)
    # stored in sRGB like the photographs
    return np.clip(colour, 0, 1) ** (1 / 2.2), np.dstack([0.5 - 0.5 * dx * k, 0.5 - 0.5 * dy * k, np.full_like(height, 0.93)])


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    for kind in sys.argv[2:] or ["surfaces", "facades", "skies"]:
        if kind in SKIES:
            skies(cache, [kind])
        else:
            {"surfaces": surfaces, "facades": facades, "skies": skies}[kind](cache)
