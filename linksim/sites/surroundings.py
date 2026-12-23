"""What lies around each work area: 24 km of terrain, satellite colour, open water and the skyline.  Run once.

    python -m linksim.sites.surroundings CACHE_DIR [typhoon flood ...]

Sources: Copernicus Sentinel-2 L2A (free and open, credit required), Mapzen terrain tiles, CNBH-10m building heights (CC BY 4.0).
Only the picture uses this data; the link engine works on the surveyed 3 km area.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import math
import sys
from pathlib import Path

import numpy as np

from .build import EARTH, SITES, SIZE, Frame, fetch

HERE = Path(__file__).resolve().parent
ART = HERE.parents[1] / "frontend" / "src" / "assets" / "sites"
SPAN, FAR_N, PIXELS, BLOCK, SKYLINE = 24000.0, 321, 2048, 40.0, 13000.0
COGS = "/vsicurl/https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/"
SCENES = {
    "typhoon": ["49/Q/GE/2024/10/S2B_49QGE_20241010_0_L2A"],
    "flood": ["49/R/FN/2021/9/S2A_49RFN_20210924_1_L2A"],
    "earthquake": ["48/R/TU/2021/8/S2B_48RTU_20210802_1_L2A"],
    "rainstorm": ["49/S/GU/2022/9/S2A_49SGU_20220929_0_L2A"],
    "debris_flow": ["48/R/UU/2021/8/S2B_48RUU_20210802_1_L2A", "48/R/TU/2021/8/S2B_48RTU_20210802_1_L2A"],
}


def _local(site, scale):
    """Target grid in the metres of :class:`Frame`, row 0 in the north."""
    from rasterio.transform import from_origin

    crs = f"+proj=eqc +lat_ts={site['lat']} +lat_0={site['lat']} +lon_0={site['lon']} +R={EARTH} +units=m +no_defs"
    return crs, from_origin(-SPAN / 2, SPAN / 2, scale, scale)


def imagery(name, site):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    def read(band, count, pixels, how):
        crs, transform = _local(site, SPAN / pixels)
        out = np.zeros((count, pixels, pixels), np.uint8)
        for scene in SCENES[name]:
            with rasterio.open(f"{COGS}{scene}/{band}.tif") as source, WarpedVRT(source, crs=crs, transform=transform, width=pixels, height=pixels, resampling=how, nodata=0) as view:
                part = view.read(list(range(1, count + 1)))
            empty = out.max(0) == 0
            out[:, empty] = part[:, empty]
            if out.max(0).min() > 0:
                break
        return out

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_TIMEOUT="60"), cf.ThreadPoolExecutor(2) as pool:
        colour = pool.submit(read, "TCI", 3, PIXELS, Resampling.bilinear)
        classes = pool.submit(read, "SCL", 1, PIXELS // 2, Resampling.nearest)
        return np.moveaxis(colour.result(), 0, -1), classes.result()[0]


def far_terrain(frame, cache):
    from PIL import Image

    zoom = 11
    axis = SIZE / 2 - SPAN / 2 + np.arange(FAR_N) * SPAN / (FAR_N - 1)
    x, y = np.meshgrid(axis, axis)
    lat, lon = frame.geo(x, y)
    u = (lon + 180) / 360 * 2**zoom
    v = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * 2**zoom
    x0, y0, x1, y1 = int(u.min()), int(v.min()), int(u.max()), int(v.max())
    mosaic = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256))
    for tx in range(x0, x1 + 1):
        for ty in range(y0, y1 + 1):
            tile = fetch(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{zoom}/{tx}/{ty}.png", cache / "dem" / f"{zoom}_{tx}_{ty}.png")
            rgb = np.asarray(Image.open(tile).convert("RGB"), float)
            mosaic[(ty - y0) * 256:(ty - y0 + 1) * 256, (tx - x0) * 256:(tx - x0 + 1) * 256] = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768
    px, py = np.clip((u - x0) * 256 - 0.5, 0, mosaic.shape[1] - 1.001), np.clip((v - y0) * 256 - 0.5, 0, mosaic.shape[0] - 1.001)
    i, j = px.astype(int), py.astype(int)
    a, b = px - i, py - j
    return (mosaic[j, i] * (1 - a) + mosaic[j, i + 1] * a) * (1 - b) + (mosaic[j + 1, i] * (1 - a) + mosaic[j + 1, i + 1] * a) * b


def skyline(site, cache):
    """Built share and roof height per 40 m block, 13 km across, from the 10 m height map.  Row 0 in the south."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    local = cache / f"CNBH_{site['tile']}.tif"
    source = str(local) if local.exists() else f"/vsicurl/https://zenodo.org/api/records/7923866/files/CNBH10m_{site['tile']}.tif/content"
    pixels = int(SKYLINE / 10)
    from rasterio.transform import from_origin

    crs = _local(site, 10)[0]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="60"), rasterio.open(source) as d, WarpedVRT(d, crs=crs, transform=from_origin(-SKYLINE / 2, SKYLINE / 2, 10, 10), width=pixels, height=pixels, resampling=Resampling.nearest) as view:
        h = view.read(1).astype(np.float32)[::-1]
    h = np.where(np.isfinite(h) & (h > 2.5) & (h < 400), h, 0)
    k = int(BLOCK / 10)
    n = pixels // k
    cells = h[: n * k, : n * k].reshape(n, k, n, k).swapaxes(1, 2).reshape(n, n, k * k)
    built = (cells > 0).mean(-1)
    tall = np.where(built > 0, np.sort(cells, -1)[..., -3], 0)
    return np.stack([np.round(built * 255), np.clip(np.round(tall), 0, 255)], -1).astype(np.uint8)


def build(name, cache: Path):
    from PIL import Image

    site, frame = SITES[name], Frame(SITES[name]["lat"], SITES[name]["lon"])
    with np.load(HERE / f"{name}.npz") as f:
        info = json.loads(f["info"].tobytes().decode())
    with cf.ThreadPoolExecutor(3) as pool:
        picture, sky, relief = pool.submit(imagery, name, site), pool.submit(skyline, site, cache), pool.submit(far_terrain, frame, cache)
        (colour, classes), blocks, z = picture.result(), sky.result(), relief.result() - info["datum"]
    water = classes[::-1] == 6  # south first, like every other grid here
    ART.mkdir(parents=True, exist_ok=True)
    Image.fromarray(colour).save(ART / f"{name}.webp", quality=84, method=6)
    np.savez_compressed(HERE / f"{name}_around.npz", terrain=np.round(np.clip(z, -3000, 3200) * 10).astype(np.int16), water=np.packbits(water), water_n=water.shape[0], skyline=blocks, span=SPAN, block=BLOCK)
    print(name, "colour", colour.mean((0, 1)).round(), "water %.2f" % water.mean(), "relief", z.min().round(), z.max().round(), "blocks", int((blocks[..., 0] > 60).sum()), (ART / f"{name}.webp").stat().st_size // 1024, (HERE / f"{name}_around.npz").stat().st_size // 1024, "KB", flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:] or SITES:
        build(key, Path(sys.argv[1]))
