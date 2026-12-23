"""Calibrate the TCP law on the real Linux kernel: a grid of shaped links, then four constants.

    python -m fidelity.transport_fit          # about 110 s, writes linksim/transport.json
    python -m fidelity.transport_fit refit    # fit again to the stored measurements

The grid shares no link with the tests in ``stack.py``.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import time

import numpy as np

from linksim import transport

from .common import fit
from .testbed import Testbed, available

RATE = 8.0
LOSSES = (5e-4, 3e-3, 1e-2, 3e-2)


def run(job):
    rtt, loss, copy = job
    with Testbed(f"tf{int(rtt)}{int(loss * 1e4)}{copy}", rate_mbps=RATE, rtt_ms=rtt, loss=loss) as bed:
        long = rtt >= 200
        return bed.tcp(62 if long else 28, 22 if long else 6)["goodput"]


def measure():
    if not available():
        raise RuntimeError("需要 root 或 CAP_NET_ADMIN 权限以创建网络命名空间")
    rows = []
    for delays in ((20.0, 60.0), (200.0, 560.0)):  # one batch at a time keeps the processor out of the measurement
        jobs = [(d, p, c) for d in delays for p in LOSSES for c in range(3)]
        with cf.ThreadPoolExecutor(len(jobs)) as pool:
            values = list(pool.map(run, jobs))
        for k in range(0, len(jobs), 3):
            rows.append({"rtt": jobs[k][0], "loss": jobs[k][1], "rate": RATE, "goodput": round(float(np.mean(values[k:k + 3])), 4), "runs": [round(v, 3) for v in values[k:k + 3]]})
    return rows


def main(refit=False):
    rows = json.loads(transport.PATH.read_text(encoding="utf-8"))["grid"] if refit else measure()
    measured = np.array([r["goodput"] for r in rows])

    def predicted(p):
        return np.array([transport.tcp_goodput(r["rate"], r["rtt"], r["loss"], dict(zip(transport.KEYS, p))) for r in rows])

    x, _ = fit(lambda p: np.log(predicted(p) / measured), [1.0, 1.3, 4.0, 4.0], [0.3, 0.3, 0.0, 1.0], [4.0, 4.0, 40.0, 12.0], 60)
    error = predicted(x) / measured - 1
    for r, e in zip(rows, error):
        print(r, f"{100 * e:+.1f}%")
    out = {"generated": time.strftime("%Y-%m-%d"), "by": "python -m fidelity.transport_fit", "parameters": {k: round(float(v), 4) for k, v in zip(transport.KEYS, x)}, "median_error_percent": round(float(100 * np.median(np.abs(error))), 1), "grid": rows}
    transport.PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(out["parameters"], "median error", out["median_error_percent"], "%")


if __name__ == "__main__":
    import sys

    main("refit" in sys.argv[1:])
