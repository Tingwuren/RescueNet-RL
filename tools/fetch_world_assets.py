"""Download the free photographic material behind the 3D view into a cache folder.

    python tools/fetch_world_assets.py CACHE_DIR [textures|facades|skies ...]

Poly Haven and ambientCG publish under CC0.  ``tools/pack_world_assets.py`` turns the cache into the committed files.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

AGENT = {"User-Agent": "asset-fetch/1.0"}
TEXTURES = ["aerial_asphalt_01", "asphalt_02", "concrete_pavement", "aerial_grass_rock", "forrest_ground_01", "dirt_aerial_02", "aerial_rocks_02", "brown_mud_03", "rubble", "concrete_debris",
            "clay_roof_tiles", "grey_roof_01", "gravel_concrete_03", "aerial_beach_01", "brown_mud_leaves_01"]
FACADES = ["Facade018A", "Facade019A", "Facade020A", "Facade021A", "Facade022A", "Facade023A", "Facade024A", "Facade006", "CorrugatedSteel005"]
SKIES = ["overcast_soil_puresky", "kloofendal_overcast_puresky", "mud_road_puresky", "drackenstein_quarry_puresky", "kloppenheim_07_puresky"]


def get(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=90) as reply, open(part, "wb") as out:
            while block := reply.read(1 << 18):
                out.write(block)
        part.rename(path)
    return path


def listing(name: str, cache: Path) -> dict:
    return json.loads(get(f"https://api.polyhaven.com/files/{name}", cache / "index" / f"{name}.json").read_text())


def texture(name: str, cache: Path):
    files = listing(name, cache)
    for key, label in (("Diffuse", "diff"), ("nor_gl", "nor"), ("Rough", "rough"), ("AO", "ao")):
        if key in files:
            get(files[key]["1k"]["jpg"]["url"], cache / "textures" / f"{name}_{label}.jpg")


def facade(name: str, cache: Path):
    archive = get(f"https://ambientcg.com/get?file={name}_1K-JPG.zip", cache / "facades" / f"{name}.zip")
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if member.endswith(".jpg") and "/" not in member and ".." not in member:
                target = cache / "facades" / member
                if not target.exists():
                    target.write_bytes(z.read(member))


def sky(name: str, cache: Path):
    files = listing(name, cache)
    get(files["hdri"]["1k"]["hdr"]["url"], cache / "skies" / f"{name}_1k.hdr")
    get(files["hdri"]["4k"]["hdr"]["url"], cache / "skies" / f"{name}_4k.hdr")


if __name__ == "__main__":
    cache, kinds = Path(sys.argv[1]), sys.argv[2:] or ["textures", "facades", "skies"]
    jobs = [(texture, n) for n in TEXTURES if "textures" in kinds] + [(facade, n) for n in FACADES if "facades" in kinds] + [(sky, n) for n in SKIES if "skies" in kinds]
    with cf.ThreadPoolExecutor(8) as pool:
        for (_, name), future in [(job, pool.submit(job[0], job[1], cache)) for job in jobs]:
            try:
                future.result()
            except Exception as exc:  # one missing file must not stop the others
                print("FAILED", name, type(exc).__name__, exc)
