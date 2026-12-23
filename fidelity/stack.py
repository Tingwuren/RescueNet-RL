"""Protocol stack in the loop: engine prediction, ns-3, and the real Linux kernel on the same four links.

    python -m fidelity.stack       # about 100 s, writes fidelity/results/stack.json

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


def fresh_conditions():
    """Links for the registered retest; none of them had been measured when the engine was corrected."""
    rng = np.random.default_rng(97)
    edge, relay = 4.0, 7.5  # dB
    leo, heavy, storm = radio.satellite("leo", 45.0, rng), radio.satellite("geo", 22.0, rng, 46.0), radio.satellite("geo", 27.0, rng, 46.0)
    return [
        {"key": "edge", "label": "5G 小区边缘", "rate": 3.0, "rtt": CELL_RTT, "loss": float(radio.packet_error(edge))},
        {"key": "hops", "label": "Mesh 两跳", "rate": float(radio.mesh_rate(relay)) / 2, "rtt": 4 * 3.5, "loss": 1 - (1 - float(radio.packet_error(relay))) ** 2},
        {"key": "leor", "label": "Ku 低轨卫星（大雨）", "rate": leo["up"], "rtt": 2 * leo["latency"], "loss": leo["error"]},
        {"key": "geoh", "label": "Ka 静止轨道卫星（大雨）", "rate": heavy["up"], "rtt": 2 * heavy["latency"], "loss": heavy["error"]},
        {"key": "geos", "label": "Ka 静止轨道卫星（暴雨前沿）", "rate": storm["up"], "rtt": 2 * storm["latency"], "loss": storm["error"]},
    ]


def blind_conditions():
    """Eight links for the law calibrated on the kernel; none lies on the calibration grid."""
    table = [("b1", "近距离接入，弱信号", 10.0, 12.0, 0.022), ("b2", "5G 边缘", 6.0, 35.0, 0.015), ("b3", "低轨卫星，遮挡", 25.0, 35.0, 0.0012), ("b4", "多跳中继", 12.0, 95.0, 0.006),
             ("b5", "跨区域专线", 15.0, 290.0, 0.0015), ("b6", "静止卫星，中雨", 10.0, 540.0, 0.0012), ("b7", "静止卫星，大雨", 4.0, 540.0, 0.007), ("b8", "静止卫星，暴雨", 2.0, 620.0, 0.018)]
    return [{"key": k, "label": label, "rate": rate, "rtt": rtt, "loss": loss} for k, label, rate, rtt, loss in table]


def predict(c):
    slow = c["key"] == "hf"
    return {"goodput": udp_goodput(c["rate"], c["loss"], 200) if slow else tcp_goodput(c["rate"], c["rtt"], c["loss"]), "rtt": idle_rtt(c["rtt"], c["rate"]), "loss": c["loss"]}


def repeats(c):
    """A long fat pipe meets one random loss every few seconds and keeps the memory of slow start for several of
    them, so one flow is an anecdote: run independent copies side by side and average."""
    return 8 if (c["rtt"] > 200 or c["key"].startswith("b")) and c["key"] != "hf" else 1


def measure(c, copy=0):
    slow = c["key"] == "hf"
    with Testbed(f"{c['key']}{copy}", rate_mbps=c["rate"], rtt_ms=c["rtt"], loss=c["loss"]) as bed:
        rtts = bed.ping(12, 1.6) if slow else bed.ping(150, 0.02 if c["rtt"] < 100 else 0.05)
        if slow:
            flow = bed.udp(20, c["rate"], 200)
            loss, extra = flow["loss"], {"goodput": flow["goodput"], "transport": "UDP 200 B"}
        else:
            seconds, warmup = (80, 25) if c["rtt"] > 200 else (30, 6) if c["key"].startswith("b") else (12, 3)
            flow = bed.tcp(seconds, warmup)
            loss = bed.udp(5, c["rate"] * 0.5)["loss"]
            extra = {"goodput": flow["goodput"], "loaded_rtt": flow["loaded_rtt"], "transport": f"TCP {flow['congestion']}"}
    return {**extra, "rtt": float(np.median(rtts)), "rtt_p95": float(np.percentile(rtts, 95)), "loss": loss, "pings": len(rtts)}


def pooled(runs):
    """Average of the copies; the spread of single flows is kept so the reader can see how much one run may stray."""
    if len(runs) == 1:
        return runs[0]
    goodputs = np.array([r["goodput"] for r in runs])
    return {**runs[0], **{k: float(np.mean([r[k] for r in runs])) for k in ("goodput", "loaded_rtt", "rtt", "rtt_p95", "loss")}, "runs": len(runs),
            "goodput_runs": [round(float(v), 3) for v in goodputs], "standard_error": round(float(goodputs.std(ddof=1) / len(runs) ** 0.5), 3)}


def ns3(c, copy=0):
    """The same link in ns-3, if the helper has been built with fidelity/ns3/build.sh."""
    program = HERE / ".cache" / "ns3-stack"
    if not program.exists():
        return None
    done = subprocess.run([program, f"--rate={c['rate'] * 1e6:.0f}", f"--delay={c['rtt'] / 2:.3f}", f"--loss={c['loss']:.6f}", f"--udp={int(c['key'] == 'hf')}", f"--RngRun={copy + 1}"], capture_output=True, text=True, timeout=90)
    return json.loads(done.stdout) if done.returncode == 0 else {"error": done.stderr[-300:]}


def main(retest=False, blind=False):
    if not available():
        raise RuntimeError("需要 root 或 CAP_NET_ADMIN 权限以创建网络命名空间")
    limits = PROTOCOL["stack_blind"]["criteria"] if blind else PROTOCOL["tests"]["stack_in_loop"]["criteria"]
    links = blind_conditions() if blind else fresh_conditions() if retest else conditions()
    predictions = [predict(c) for c in links]
    with cf.ThreadPoolExecutor(64) as pool:
        real = [[pool.submit(measure, c, i) for i in range(repeats(c))] for c in links]
        real = [pooled([job.result() for job in jobs]) for jobs in real]
        # ns-3 is pure computation: run it after the clocks of the real stack have stopped
        simulated = [[pool.submit(ns3, c, i) for i in range(repeats(c))] for c in links]
        simulated = [[job.result() for job in jobs] for jobs in simulated]
        simulated = [None if s[0] is None else s[0] if "goodput" not in s[0] else {"goodput": round(float(np.mean([r["goodput"] for r in s])), 4), "runs": len(s)} for s in simulated]
    rows = []
    for c, p, m, s in zip(links, predictions, real, simulated):
        metrics = {"goodput_percent": round(100 * (p["goodput"] / m["goodput"] - 1), 2), "rtt_p50_percent": round(100 * (p["rtt"] / m["rtt"] - 1), 2),
                   "loss_points": round(100 * (p["loss"] - m["loss"]), 3)}
        checks = [{"metric": k, "value": metrics[k], "limit": v, "passed": abs(metrics[k]) <= v} for k, v in limits.items()]
        rows.append({**c, "engine": p, "kernel": m, "ns3": s, "metrics": metrics, "checks": checks, "passed": all(x["passed"] for x in checks)})
        print(("PASS" if rows[-1]["passed"] else "FAIL"), c["key"], {k: round(c[k], 4) for k in ("rate", "rtt", "loss")}, "engine", {k: round(v, 4) for k, v in p.items()},
              "kernel", {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items() if k != "slices"}, "ns3", s, metrics)
    stored = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    payload = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "engine": ENGINE_VERSION, "kernel": Path("/proc/sys/kernel/osrelease").read_text().strip(), "rows": rows, "passed": all(r["passed"] for r in rows)}
    if retest or blind:
        payload = {**stored, "blind" if blind else "retest": payload}
    else:
        payload = {**payload, **{k: stored[k] for k in ("retest", "blind") if k in stored}}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    import sys

    main("retest" in sys.argv[1:], "blind" in sys.argv[1:])
