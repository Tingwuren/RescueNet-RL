"""What a flow experiences on a link the engine has described: closed form, constants fitted to the Linux kernel."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

FRAME, SEGMENT = 1514, 1448  # Ethernet frame and TCP payload with time stamps, bytes
PATH = Path(__file__).with_name("transport.json")
KEYS = ("reno", "cubic", "timeout", "knee")
# CUBIC follows Reno on short paths, window = sqrt(1.5 / loss), and its cubic law on long ones, window = (rtt / loss)^0.75
# (RFC 8312).  Both factors, the cost of retransmission timeouts at high loss, and the rounding between "limited by the
# window" and "limited by the line rate" are fitted to the kernel; these are the textbook values.
RFC = {"reno": 1.0, "cubic": 1.054, "timeout": 0.0, "knee": 12.0}


@lru_cache(maxsize=1)
def constants() -> dict:
    return {**RFC, **(json.loads(PATH.read_text(encoding="utf-8"))["parameters"] if PATH.exists() else {})}


def tcp_goodput(rate_mbps: float, rtt_ms: float, loss: float, params: dict | None = None) -> float:
    """Steady CUBIC goodput (Mbit/s) of one flow under independent random loss."""
    ceiling = rate_mbps * SEGMENT / FRAME
    if loss <= 0 or rate_mbps <= 0:
        return ceiling
    p, rtt = params or constants(), rtt_ms / 1000
    window = math.hypot(p["reno"] * math.sqrt(1.5 / loss), p["cubic"] * (rtt / loss) ** 0.75) / (1 + p["timeout"] * loss)
    free = window * SEGMENT * 8 / rtt / 1e6
    return ceiling * (1 + (ceiling / free) ** p["knee"]) ** (-1 / p["knee"])


def udp_goodput(rate_mbps: float, loss: float, payload: int = 1400) -> float:
    return rate_mbps * payload / (payload + 42) * (1 - loss)


def idle_rtt(rtt_ms: float, rate_mbps: float, size: int = 98) -> float:
    """Round trip of a small packet on an empty link, both serialisations included."""
    return rtt_ms + 2 * size * 8 / (rate_mbps * 1e3)
