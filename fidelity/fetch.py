"""Download public field measurements and reduce them to small, committed extracts.

    python -m fidelity.fetch            # every source, in parallel
    python -m fidelity.fetch hf_wspr    # one source

Raw files go to ``fidelity/.cache`` (git-ignored).  The extracts in
``fidelity/data`` keep only the columns the tests need, together with the
source, licence and SHA-256 of the raw file in ``fidelity/data/sources.json``.
"""

from __future__ import annotations

import concurrent.futures as cf
import csv
import gzip
import hashlib
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE, DATA = HERE / ".cache", HERE / "data"
ZENODO = "https://zenodo.org/api/records"
WSPR = "https://db1.wspr.live/"
ATLAS = "https://atlas.ripe.net/api/v2"


def download(url: str, name: str, *, timeout: int = 180) -> Path:
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0"})
        with urllib.request.urlopen(request, timeout=timeout) as response, open(tmp, "wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        tmp.rename(path)
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def write_rows(name: str, header: list[str], rows) -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    count = 0
    # mtime=0 keeps the archive byte-identical between runs
    with open(DATA / f"{name}.csv.gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as packed:
        text = io.TextIOWrapper(packed, encoding="utf-8", newline="")
        writer = csv.writer(text)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)
            count += 1
        text.flush()
    return count


def _num(value, digits=3):
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return ""


def cellular_chongqing():
    path = download(f"{ZENODO}/20798431/files/fishnet_30x30_processed_feature_engineered.csv/content", "chongqing/fishnet.csv")

    def rows():
        with open(path, encoding="utf-8-sig") as handle:
            for r in csv.DictReader(handle):
                if r["is_observed"] != "1" or r["NR_BAND"] != "N78":
                    continue
                yield [r["Grid_Row"], r["Grid_Col"], _num(r["Match_Dist"], 1), _num(r["True_3D_Dist"], 1),
                       _num(r["UE_AGL_MEAN"], 1), _num(r["DEM_center"], 0), _num(r["ALT_M_"], 1), _num(r["Match_Angle"], 1),
                       _num(r["Base_Direction_angle"], 1), _num(r["Base_Electronic_downtilt"], 1),
                       _num(r["Base_Mechanical_downtilt"], 1), _num(r["Base_Power"], 1), _num(r["Building_Coverage_5x5"], 3),
                       _num(r["SS_RSRP"], 2), _num(r["SS_RSRQ"], 2), _num(r["SS_SINR"], 2), r["n_raw_measurements"]]

    n = write_rows("cellular_chongqing", ["row", "col", "d2d_m", "d3d_m", "ue_agl_m", "dem_m", "ue_alt_m", "match_angle",
                                          "sector_azimuth", "etilt", "mtilt", "re_power_dbm", "building_ratio",
                                          "rsrp_dbm", "rsrq_db", "sinr_db", "n_raw"], rows())
    return {"records": n, "sha256": sha256(path), "title": "Chongqing 9 km² complex-terrain 5G macrocell survey (UAV + ground), 2025",
            "url": "https://doi.org/10.5281/zenodo.20798431", "licence": "CC BY 4.0", "authors": "Xu N. et al., CQUPT"}


def _member_rows(zf, name):
    text = io.TextIOWrapper(zf.open(name), encoding="utf-8-sig", errors="replace")
    header = text.readline().rstrip("\n")
    sep = ";" if header.count(";") > header.count(",") else ","
    columns = [c.strip().strip('"') for c in header.split(sep)]
    return columns, csv.reader(text, delimiter=sep)


def cqi_valencia():
    """Wideband CQI reported by two commercial handsets against measured SINR."""
    name = "Remote Driving Dataset in UPV's 5G Private network (n40).zip"
    path = download(f"{ZENODO}/18410980/files/{urllib.parse.quote(name)}/content", "valencia/upv.zip")
    rows = []
    with zipfile.ZipFile(path) as zf:
        for member in sorted(zf.namelist()):
            found = re.search(r"/Test_(\d+)_(ASUS|Asus|S25)\.csv$", member)
            if not found:
                continue
            columns, reader = _member_rows(zf, member)
            i_sinr, i_cqi, i_rsrp = (columns.index(c) for c in ("SINR (NR SpCell)", "WB CQI (NR)", "RSRP (NR SpCell)"))
            latest, age = {}, 0  # the logger writes one event per row, so carry the last SINR forward
            for r in reader:
                age += 1
                for key, i in (("sinr", i_sinr), ("rsrp", i_rsrp)):
                    if i < len(r) and _num(r[i], 1) != "":
                        latest[key], age = _num(r[i], 1), 0
                if i_cqi < len(r) and _num(r[i_cqi]) != "" and "sinr" in latest and age <= 40:
                    rows.append([int(found[1]), found[2].upper(), latest["sinr"], _num(r[i_cqi], 0), latest.get("rsrp", "")])
    n = write_rows("cqi_valencia", ["test", "device", "sinr_db", "cqi", "rsrp_dbm"], rows)
    return {"records": n, "sha256": sha256(path), "title": "Drive test in a private 5G n40 network, UPV Valencia, two handsets",
            "url": "https://doi.org/10.5281/zenodo.18410980", "licence": "CC BY 4.0", "authors": "IMAGINE-B5G / UPV"}


def rtt_malaga():
    """ICMP round-trip times over a 5G SA micro cell, small packets."""
    path = download(f"{ZENODO}/14635635/files/6G-MOBKPI_dataset.zip/content", "malaga/mobkpi.zip")
    rows, skipped = [], []
    with zipfile.ZipFile(path) as zf:
        for member in sorted(zf.namelist()):
            if not member.endswith("_ping.csv"):
                continue
            scene = "outdoor" if "Outdoor" in member else "indoor_random" if "Random" in member else "indoor_rect"
            size = int(re.search(r"/PING/(\d+)B/", member)[1])
            columns, reader = _member_rows(zf, member)
            column = next((i for i, c in enumerate(columns) if re.search(r"rtt|latency|time.*ms|ping", c, re.I) and "stamp" not in c.lower()), None)
            if column is None:
                skipped.append([member, columns])
                continue
            rows += [[scene, size, _num(r[column])] for r in reader if len(r) > column and _num(r[column]) != ""]
    n = write_rows("rtt_malaga", ["scene", "size_bytes", "rtt_ms"], rows)
    return {"records": n, "sha256": sha256(path), "skipped": skipped, "title": "6G-MOBKPI: ICMP RTT over a 5G SA micro cell, Málaga",
            "url": "https://doi.org/10.5281/zenodo.14635635", "licence": "CC BY 4.0", "authors": "6G-SANDBOX / 6G-MOBKPI"}


HF_WINDOWS = {"cal": ("2026-11-01", "2026-11-08"), "test": ("2026-12-08", "2026-12-15")}
HF_REGIONS = {"europe": (44, 56, -2, 22), "japan": (30, 45, 128, 146)}


def hf_wspr():
    """Hourly medians per 100 km bin, aggregated by the database so only statistics are transferred."""
    rows, hashes = [], {}
    for window, (start, stop) in HF_WINDOWS.items():
        for region, (la0, la1, lo0, lo1) in HF_REGIONS.items():
            query = (
                "SELECT band, toHour(time) AS hour, intDiv(distance,100)*100 AS dist, count() AS n, "
                "quantile(0.1)(snr-power) AS p10, quantile(0.5)(snr-power) AS p50, quantile(0.9)(snr-power) AS p90, avg(power) AS pw "
                f"FROM wspr.rx WHERE time >= '{start}' AND time < '{stop}' AND distance BETWEEN 50 AND 999 AND band IN (3,7) "
                f"AND rx_lat BETWEEN {la0} AND {la1} AND rx_lon BETWEEN {lo0} AND {lo1} "
                f"AND tx_lat BETWEEN {la0} AND {la1} AND tx_lon BETWEEN {lo0} AND {lo1} AND power BETWEEN 10 AND 43 "
                "GROUP BY band, hour, dist ORDER BY band, hour, dist FORMAT CSV")
            path = download(f"{WSPR}?{urllib.parse.urlencode({'query': query})}", f"wspr/{window}_{region}.csv")
            hashes[path.name] = sha256(path)
            with open(path) as handle:
                rows += [[window, region, *r] for r in csv.reader(handle)]
    n = write_rows("hf_wspr", ["window", "region", "band_mhz", "utc_hour", "dist_km", "n", "p10", "p50", "p90", "mean_power_dbm"], rows)
    return {"records": n, "spots": sum(int(r[5]) for r in rows), "sha256": hashes, "windows": HF_WINDOWS, "regions": HF_REGIONS,
            "title": "WSPRnet spots via wspr.live, 80 m and 40 m bands", "url": "https://wspr.live", "licence": "open community data",
            "authors": "WSPRnet contributors"}


LEO_WINDOWS = {"cal": 1797811200, "test": 1797897600}  # two 6 h windows, 24 h apart, December 2026


def leo_atlas(name="leo_atlas", spans=None, thin=1):
    """RTT to the first carrier-grade NAT hop (100.64.0.1), i.e. the satellite segment only."""
    spans = spans or LEO_WINDOWS
    probes_path = download(f"{ATLAS}/probes/?asn_v4=14593&status=1&page_size=200", "atlas/probes.json")
    probes = {p["id"]: p for p in json.loads(probes_path.read_text())["results"] if p.get("geometry")}
    ids, hashes, jobs = sorted(probes), {probes_path.name: sha256(probes_path)}, []
    for window, start in spans.items():
        for i in range(0, len(ids), 25):
            url = (f"{ATLAS}/measurements/5051/results/?probe_ids={','.join(map(str, ids[i:i + 25]))}"
                   f"&start={start}&stop={start + 6 * 3600}&format=json")
            jobs.append((window, url, f"atlas/{name}_{window}_{i}.json" if name != "leo_atlas" else f"atlas/{window}_{i}.json"))
    rows = []
    with cf.ThreadPoolExecutor(6) as pool:
        for (window, _, _), path in zip(jobs, pool.map(lambda j: download(j[1], j[2]), jobs)):
            hashes[path.name] = sha256(path)
            for item in json.loads(path.read_text()):
                for hop in item.get("result", []):
                    values = [r["rtt"] for r in hop.get("result", []) if r.get("from") == "100.64.0.1" and "rtt" in r]
                    if values:
                        lon, lat = probes[item["prb_id"]]["geometry"]["coordinates"][:2]
                        # coordinates rounded to one degree: enough for geometry, not enough to locate a household
                        rows += [[window, item["prb_id"], round(lat), round(lon), item["timestamp"], round(v, 3)] for v in values]
                        break
    rows = rows[::thin]
    n = write_rows(name, ["window", "probe", "lat", "lon", "timestamp", "rtt_ms"], rows)
    return {"records": n, "probes": len({r[1] for r in rows}), "sha256": hashes, "windows": spans,
            "title": "RIPE Atlas built-in traceroute from Starlink-connected probes", "url": "https://atlas.ripe.net",
            "licence": "RIPE Atlas terms (public built-in measurements)", "authors": "RIPE NCC"}


def leo_atlas_v2():
    """Second-round windows: 10 and 17 December 2026, 00:00-06:00 UTC."""
    day = 86400
    return leo_atlas("leo_atlas_v2", {"cal": 1796860800, "test": 1796860800 + 7 * day})


def rtt_rural():
    """Two 5G operators and one LEO terminal carried on the same rural drive, every third sample."""
    path = download(f"{ZENODO}/14620779/files/Mutli-connectivity_KPIs_Latency.zip/content", "rural/rural.zip")
    rows = []
    with zipfile.ZipFile(path) as zf:
        for link, stem in (("operator_a", "Operator_A_RTT"), ("operator_b", "Operator_B_RTT"), ("satellite", "Satellite_RTT")):
            columns, reader = _member_rows(zf, next(n for n in zf.namelist() if n.endswith(f"{stem}.csv")))
            column = columns.index("Latency (ms)")
            for order, r in enumerate(reader):
                if order % 3 == 0 and len(r) > column and _num(r[column]) != "":
                    rows.append([link, order, _num(r[column], 1)])
    n = write_rows("rtt_rural", ["link", "order", "rtt_ms"], rows)
    return {"records": n, "sha256": sha256(path), "title": "Cellular and LEO latency on a rural drive test, Denmark, 2023",
            "url": "https://doi.org/10.5281/zenodo.14620779", "licence": "CC BY-SA 4.0", "authors": "Aalborg University, COMMECT"}


def rtt_rural_clean():
    """The rural drive again without its fill-ins.  Used for the correction of round two, which is not blind evidence."""
    from .site import clean

    path = download(f"{ZENODO}/14620779/files/Mutli-connectivity_KPIs_Latency.zip/content", "rural/rural.zip")
    rows = []
    with zipfile.ZipFile(path) as zf:
        for link, stem in (("operator_a", "Operator_A_RTT"), ("operator_b", "Operator_B_RTT"), ("satellite", "Satellite_RTT")):
            columns, reader = _member_rows(zf, next(n for n in zf.namelist() if n.endswith(f"{stem}.csv")))
            stamp, column = columns.index("Time"), columns.index("Latency (ms)")
            kept = [(time.mktime(time.strptime(r[stamp].strip("'").split(".")[0], "%d-%b-%Y %H:%M:%S")) + float("0." + r[stamp].strip("'").split(".")[1]), float(r[column])) for r in reader if len(r) > column and _num(r[column]) != ""]
            t, value = clean(*np.array(kept).T)
            rows += [[link, round(a, 1), _num(b, 1)] for a, b in zip((t - t[0])[::3], value[::3])]
    n = write_rows("rtt_rural_clean", ["link", "t", "rtt_ms"], rows)
    return {"records": n, "sha256": sha256(path), "title": "Rural drive test, Denmark, 2023, fill-ins removed", "url": "https://doi.org/10.5281/zenodo.14620779", "licence": "CC BY-SA 4.0", "authors": "Aalborg University, COMMECT"}


def _matlab_tables(blob):
    """Columns of every MATLAB table in a .mat file, in stored order.  Tables sit in the object section of the file."""
    import scipy.io

    main = scipy.io.loadmat(io.BytesIO(blob))["__function_workspace__"].tobytes()
    end = 16 + int.from_bytes(main[12:16], "little")
    inner = scipy.io.loadmat(io.BytesIO(b"MATLAB 5.0 MAT-file".ljust(124, b" ") + main[:4] + main[8:end]))["__function_workspace__"]
    clock = None
    for cell in inner["MCOS"][0, 0]["arr"][0].ravel():
        if cell.dtype == float and cell.size > 100:
            clock = cell.ravel()
        elif cell.dtype == object and cell.size >= 4 and cell.ravel()[0].dtype.kind == "u" and clock is not None:
            yield clock / 1000.0, [c.ravel().astype(float) for c in cell.ravel()[1:]]


def jutland():
    """5G and LEO round trips and throughput on a Danish motorway and at a fixed point.  Positions are dropped."""
    from .site import clean

    path = download(f"{ZENODO}/16919305/files/dataset.zip/content", "mobility/mobility.zip")
    rows = []
    with zipfile.ZipFile(path) as zf:
        for member, kind in (("latency_data.mat", "rtt"), ("downlink_data.mat", "down"), ("uplink_data.mat", "up")):
            order = [("cellular", "drive"), ("cellular", "static"), ("satellite", "drive"), ("satellite", "static")]
            for (link, place), (t, columns) in zip(order, _matlab_tables(zf.read(member)), strict=True):
                value = columns[2]
                snr = columns[6] if link == "cellular" else np.full(len(t), np.nan)
                t, value, snr = clean(t, value, snr)
                value = value * (1000.0 if np.median(value) < 1 else 1.0) if kind == "rtt" else value / 1e6
                step = 4 if kind == "rtt" else 1
                rows += [[kind, link, place, _num(a, 1), _num(b, 2), _num(c, 1) if np.isfinite(c) else ""] for a, b, c in zip((t - t[0])[::step], value[::step], snr[::step])]
    n = write_rows("jutland", ["kind", "link", "place", "t", "value", "snr_db"], rows)
    return {"records": n, "sha256": sha256(path), "title": "5G and LEO latency and throughput on a motorway across Jutland, 2025",
            "url": "https://doi.org/10.5281/zenodo.16919305", "licence": "CC BY-SA 4.0", "authors": "Aalborg University, COMMECT"}


def wifi_esp32():
    """Mean RSSI against surveyed distance, outdoor 20 MHz and 40 MHz runs."""
    import scipy.io  # only needed to rebuild the extract, not to run the tests

    archive = download(f"{ZENODO}/25380410/files/ESP32S2FTM.zip/content", "esp32/esp32.zip")
    with zipfile.ZipFile(archive) as zf:
        blob = zf.read(next(n for n in zf.namelist() if n.endswith(".mat")))
    mat = scipy.io.loadmat(io.BytesIO(blob), squeeze_me=True, struct_as_record=False)
    rows = [[run, _num(d, 2), _num(r, 2)] for run in ("outdoor20", "outdoor40")
            for d, r in zip(mat[run].actualDist, mat[run].meanRss)]
    n = write_rows("wifi_esp32", ["run", "dist_m", "rssi_dbm"], rows)
    return {"records": n, "sha256": sha256(archive), "title": "ESP32-S2 802.11mc outdoor ranging, RSSI against surveyed distance",
            "url": "https://doi.org/10.5281/zenodo.25380410", "licence": "CC BY 4.0", "authors": "Barral V. et al."}


SOURCES = {"cellular_chongqing": cellular_chongqing, "cqi_valencia": cqi_valencia, "rtt_malaga": rtt_malaga, "hf_wspr": hf_wspr,
           "leo_atlas": leo_atlas, "leo_atlas_v2": leo_atlas_v2, "rtt_rural": rtt_rural, "wifi_esp32": wifi_esp32, "jutland": jutland, "rtt_rural_clean": rtt_rural_clean}


def main(names):
    index_path = DATA / "sources.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    with cf.ThreadPoolExecutor(len(names)) as pool:
        futures = {pool.submit(SOURCES[n]): n for n in names}
        for future in cf.as_completed(futures):
            name = futures[future]
            try:
                index[name] = {**future.result(), "retrieved": time.strftime("%Y-%m-%d")}
                print(f"{name}: {index[name]['records']} records", flush=True)
            except Exception as exc:  # one unreachable source must not block the others
                print(f"{name}: FAILED {type(exc).__name__}: {exc}", flush=True)
    DATA.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:] or list(SOURCES))
