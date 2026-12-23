"""What a flow experiences on a link the engine has described: closed-form, no measurement input."""

from __future__ import annotations

import math

FRAME, SEGMENT = 1514, 1448  # Ethernet frame and TCP payload with time stamps, bytes


def tcp_goodput(rate_mbps: float, rtt_ms: float, loss: float) -> float:
    """Steady CUBIC goodput (Mbit/s) under independent loss, RFC 8312 section 5."""
    ceiling = rate_mbps * SEGMENT / FRAME
    if loss <= 0:
        return ceiling
    rtt = rtt_ms / 1000
    window = max(1.054 * rtt**0.75 / loss**0.75, math.sqrt(1.5 / loss))
    return min(ceiling, window * SEGMENT * 8 / rtt / 1e6)


def udp_goodput(rate_mbps: float, loss: float, payload: int = 1400) -> float:
    return rate_mbps * payload / (payload + 42) * (1 - loss)


def idle_rtt(rtt_ms: float, rate_mbps: float, size: int = 98) -> float:
    """Round trip of a small packet on an empty link, both serialisations included."""
    return rtt_ms + 2 * size * 8 / (rate_mbps * 1e3)
