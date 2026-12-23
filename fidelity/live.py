"""Real Internet path against its emulated twin, measured from this host.

    python -m fidelity.live        # about 50 s, writes fidelity/results/live.json

1. Window one: ping and a short download from public mirrors, straight from this machine.
2. The numbers configure a shaped namespace link, the *twin*.
3. Window two repeats the real measurement while the same traffic runs through the twin.
4. The twin is scored against window two, which it has never seen.

Run it on a laptop behind a 5G, Wi-Fi or satellite terminal and it checks that network instead.
"""

from __future__ import annotations

import concurrent.futures as cf
import http.client
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from linksim import ENGINE_VERSION
from linksim.transport import FRAME, SEGMENT

from .common import PROTOCOL
from .testbed import Testbed, available

OUT = Path(__file__).with_name("results") / "live.json"
TARGETS = [("ustc", "mirrors.ustc.edu.cn", "合肥，教育网镜像"), ("tuna", "mirrors.tuna.tsinghua.edu.cn", "北京，教育网镜像")]
OBJECT, SECONDS, MAX_BYTES = "/debian/ls-lR.gz", 4.0, 20_000_000
PINGS, GAP = 140, 0.05


def ping(host):
    out = subprocess.run(["ping", "-n", "-i", str(GAP), "-c", str(PINGS), "-W", "2", host], capture_output=True, text=True, timeout=60).stdout
    values = [float(v) for v in re.findall(r"time=([\d.]+)", out)]
    if len(values) < PINGS // 2:
        raise RuntimeError(f"{host} 无法测量：{PINGS} 次探测仅 {len(values)} 次应答")
    return values


def download(host):
    """Bytes over time of one HTTP transfer, capped in time and volume to stay polite."""
    link = http.client.HTTPConnection(host, timeout=10)
    link.request("GET", OBJECT, headers={"User-Agent": "path-check/1.0", "Accept-Encoding": "identity"})
    reply = link.getresponse()
    if reply.status != 200:
        raise RuntimeError(f"{host} HTTP {reply.status}")
    start, total, marks = time.monotonic(), 0, []
    while total < MAX_BYTES and (now := time.monotonic() - start) < SECONDS:
        chunk = reply.read(1 << 16)
        if not chunk:
            break
        total += len(chunk)
        marks.append((time.monotonic() - start, total))
    link.close()
    t, n = np.array(marks).T
    step = min(0.25, t[-1] / 12)  # a fast path reaches the volume cap within a second or two
    grid = np.arange(min(1.0, t[-1] / 3), t[-1], step)
    return (np.diff(np.interp(grid, t, n)) * 8 / step / 1e6).tolist()


def window():
    with cf.ThreadPoolExecutor(len(TARGETS)) as pool:
        rtts = list(pool.map(lambda t: ping(t[1]), TARGETS))
    return [{"rtt": r, "rate": download(t[1])} for t, r in zip(TARGETS, rtts)]


def twin(tag, seen):
    rtt, rate = np.array(seen["rtt"]), float(np.median(seen["rate"]))
    centre = float(np.median(rtt))
    jitter = float(np.median(np.abs(rtt - centre)) * 1.4826)
    with Testbed(tag, rate_mbps=rate * FRAME / SEGMENT, rtt_ms=centre, loss=1 - len(rtt) / PINGS, jitter_ms=min(jitter, centre / 4)) as bed:
        echoes = bed.ping(PINGS, GAP)
        flow = bed.tcp(6, 2)
    return {"rtt": echoes, "rate": flow["slices"], "configured": {"rate_mbps": rate, "rtt_ms": centre, "jitter_ms": jitter}}


def brief(sample):
    return {"rtt_p50": round(float(np.percentile(sample["rtt"], 50)), 3), "rtt_p95": round(float(np.percentile(sample["rtt"], 95)), 3),
            "goodput": round(float(np.median(sample["rate"])), 2), "pings": len(sample["rtt"])}


def main():
    if not available():
        raise RuntimeError("需要 root 或 CAP_NET_ADMIN 权限以创建孪生链路")
    limits = PROTOCOL["tests"]["live_path"]["criteria"]
    first = window()
    with cf.ThreadPoolExecutor(len(TARGETS) + 1) as pool:
        again = pool.submit(window)
        twins = list(pool.map(lambda pair: twin(*pair), [(t[0], f) for t, f in zip(TARGETS, first)]))
        second = again.result()
    rows, quantiles = [], np.arange(1, 100, 2)
    for (key, host, label), one, copy, two in zip(TARGETS, first, twins, second):
        a, b, c = brief(one), brief(copy), brief(two)
        metrics = {"rtt_p50_percent": round(100 * (b["rtt_p50"] / c["rtt_p50"] - 1), 2), "rtt_p95_percent": round(100 * (b["rtt_p95"] / c["rtt_p95"] - 1), 2),
                   "goodput_percent": round(100 * (b["goodput"] / c["goodput"] - 1), 2)}
        ceiling = {"rtt_p50_percent": round(100 * (a["rtt_p50"] / c["rtt_p50"] - 1), 2), "rtt_p95_percent": round(100 * (a["rtt_p95"] / c["rtt_p95"] - 1), 2),
                   "goodput_percent": round(100 * (a["goodput"] / c["goodput"] - 1), 2)}
        checks = [{"metric": k, "value": metrics[k], "limit": v, "passed": abs(metrics[k]) <= v} for k, v in limits.items()]
        rows.append({"key": key, "host": host, "label": label, "calibration": a, "twin": b, "real": c, "configured": copy["configured"], "metrics": metrics, "ceiling": ceiling,
                     "checks": checks, "passed": all(x["passed"] for x in checks),
                     "quantiles": {"q": quantiles.tolist(), "measured": np.percentile(two["rtt"], quantiles).round(3).tolist(), "simulated": np.percentile(copy["rtt"], quantiles).round(3).tolist()}})
        print(("PASS" if rows[-1]["passed"] else "FAIL"), host, "real", c, "twin", b, metrics, "window-to-window", ceiling)
    payload = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "finished": time.time(), "engine": ENGINE_VERSION, "rows": rows, "passed": all(r["passed"] for r in rows)}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    main()
