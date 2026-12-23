"""Protocol stack in the loop: engine prediction, ns-3, and the real Linux kernel on the same four links.

    python -m fidelity.stack       # about 90 s, writes fidelity/results/stack.json

The engine's numbers are computed and stored before any packet is sent.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from linksim import ENGINE_VERSION, radio
from linksim.engine import CELL_RTT
from linksim.transport import idle_rtt, tcp_goodput, udp_goodput

from .common import PROTOCOL
from .testbed import Testbed, available

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "stack.json"


def conditions():
    """Representative links taken from the engine's own radio functions."""
    rng = np.random.default_rng(5)
    far = 6.0  # dB, a stretched relay hop
    leo, geo = radio.satellite("leo", 5.0, rng), radio.satellite("geo", 10.0, rng)
    return [
        {"key": "cell", "label": "5G 接入（单用户份额）", "rate": 12.0, "rtt": CELL_RTT, "loss": float(radio.packet_error(8.0))},
        {"key": "mesh", "label": "Mesh 远距离一跳", "rate": float(radio.mesh_rate(far)), "rtt": 2 * 3.5, "loss": float(radio.packet_error(far))},
        {"key": "leo", "label": "Ku 低轨卫星（小雨）", "rate": leo["up"], "rtt": 2 * leo["latency"], "loss": leo["error"]},
        {"key": "geo", "label": "Ka 静止轨道卫星（中雨）", "rate": geo["up"], "rtt": 2 * geo["latency"], "loss": geo["error"]},
        {"key": "hf", "label": "短波数传 9.6 kbps", "rate": 0.0096, "rtt": 840.0, "loss": 0.02},
    ]


def predict(c):
    slow = c["key"] == "hf"
    return {"goodput": udp_goodput(c["rate"], c["loss"], 200) if slow else tcp_goodput(c["rate"], c["rtt"], c["loss"]), "rtt": idle_rtt(c["rtt"], c["rate"]), "loss": c["loss"]}


def measure(c):
    slow = c["key"] == "hf"
    with Testbed(c["key"], rate_mbps=c["rate"], rtt_ms=c["rtt"], loss=c["loss"]) as bed:
        rtts = bed.ping(12, 1.6) if slow else bed.ping(150, 0.02 if c["rtt"] < 100 else 0.05)
        if slow:
            flow = bed.udp(20, c["rate"], 200)
            loss, extra = flow["loss"], {"goodput": flow["goodput"], "transport": "UDP 200 B"}
        else:
            # a long fat pipe sees only a few losses per minute, so a short run would not show its steady state
            seconds, warmup = (70, 10) if c["rtt"] > 200 else (12, 3)
            flow = bed.tcp(seconds, warmup)
            loss = bed.udp(5, c["rate"] * 0.5)["loss"]
            extra = {"goodput": flow["goodput"], "loaded_rtt": flow["loaded_rtt"], "transport": f"TCP {flow['congestion']}"}
    return {**extra, "rtt": float(np.median(rtts)), "rtt_p95": float(np.percentile(rtts, 95)), "loss": loss, "pings": len(rtts)}


def ns3(c):
    """The same link in ns-3, if the helper has been built with fidelity/ns3/build.sh."""
    program = HERE / ".cache" / "ns3-stack"
    if not program.exists():
        return None
    done = subprocess.run([program, f"--rate={c['rate'] * 1e6:.0f}", f"--delay={c['rtt'] / 2:.3f}", f"--loss={c['loss']:.6f}", f"--udp={int(c['key'] == 'hf')}"], capture_output=True, text=True, timeout=90)
    return json.loads(done.stdout) if done.returncode == 0 else {"error": done.stderr[-300:]}


def main():
    if not available():
        raise RuntimeError("需要 root 或 CAP_NET_ADMIN 权限以创建网络命名空间")
    limits = PROTOCOL["tests"]["stack_in_loop"]["criteria"]
    links = conditions()
    predictions = [predict(c) for c in links]
    with cf.ThreadPoolExecutor(2 * len(links)) as pool:
        real, simulated = pool.map(measure, links), pool.map(ns3, links)
        real, simulated = list(real), list(simulated)
    rows = []
    for c, p, m, s in zip(links, predictions, real, simulated):
        metrics = {"goodput_percent": round(100 * (p["goodput"] / m["goodput"] - 1), 2), "rtt_p50_percent": round(100 * (p["rtt"] / m["rtt"] - 1), 2),
                   "loss_points": round(100 * (p["loss"] - m["loss"]), 3)}
        checks = [{"metric": k, "value": metrics[k], "limit": v, "passed": abs(metrics[k]) <= v} for k, v in limits.items()]
        rows.append({**c, "engine": p, "kernel": m, "ns3": s, "metrics": metrics, "checks": checks, "passed": all(x["passed"] for x in checks)})
        print(("PASS" if rows[-1]["passed"] else "FAIL"), c["key"], {k: round(c[k], 4) for k in ("rate", "rtt", "loss")}, "engine", {k: round(v, 4) for k, v in p.items()},
              "kernel", {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items() if k != "slices"}, "ns3", s, metrics)
    payload = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "engine": ENGINE_VERSION, "kernel": Path("/proc/sys/kernel/osrelease").read_text().strip(), "rows": rows, "passed": all(r["passed"] for r in rows)}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    main()
