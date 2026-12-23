"""What a flow experiences on a link the engine has described: closed-form, no measurement input."""

from __future__ import annotations

import math

FRAME, SEGMENT = 1514, 1448  # Ethernet frame and TCP payload with time stamps, bytes


# RFC 8312 section 5 gives 1.054 for losses at regular intervals.  Radio losses come at random, which leaves longer gaps
# for the window to grow in; a Monte Carlo of the CUBIC window with fast convergence, the kernel default, gives 1.18.
CUBIC_RANDOM = 1.18


def tcp_goodput(rate_mbps: float, rtt_ms: float, loss: float) -> float:
    """Steady CUBIC goodput (Mbit/s) under independent random loss."""
    ceiling = rate_mbps * SEGMENT / FRAME
    if loss <= 0:
        return ceiling
    rtt = rtt_ms / 1000
    window = max(CUBIC_RANDOM * rtt**0.75 / loss**0.75, math.sqrt(1.5 / loss))
    return min(ceiling, window * SEGMENT * 8 / rtt / 1e6)


def udp_goodput(rate_mbps: float, loss: float, payload: int = 1400) -> float:
    return rate_mbps * payload / (payload + 42) * (1 - loss)


def idle_rtt(rtt_ms: float, rate_mbps: float, size: int = 98) -> float:
    """Round trip of a small packet on an empty link, both serialisations included."""
    return rtt_ms + 2 * size * 8 / (rate_mbps * 1e3)
