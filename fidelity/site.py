"""On-site calibration: fit the link models to a short stretch of field measurements.

Used by the validation rounds and by the calibration service, so what is tested is what operators get.
"""

from __future__ import annotations

import numpy as np

from linksim import links

from .common import fit

Q = np.linspace(0.02, 0.98, 33)
CELL_KEYS = ("base_ms", "sr_period_ms", "harq_probability", "harq_ms", "stall_share", "stall_ms")
LEO_KEYS = ("fixed_ms", "queue_ms", "remote_fraction", "remote_ms")


def _fit_law(law, keys, sample, starts, lower, upper):
    """Match quantiles and cumulative probabilities at once; best of several starts."""
    target = np.quantile(sample, Q)

    def residual(p):
        x, c = law(dict(zip(keys, p)))
        return np.r_[5 * (np.interp(Q, c, x) / target - 1), 5 * (np.interp(target, x, c) - Q)]

    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    x, _ = min((fit(residual, np.clip(s, lower, upper), lower, upper, 40) for s in starts), key=lambda r: r[1])
    return dict(zip(keys, (float(v) for v in x)))


def fit_cellular_rtt(sample):
    base, middle = np.percentile(sample, 1), np.median(sample)
    wide = max(np.percentile(sample, 75) - base, 2.0)
    slow = sample[sample > max(5 * middle, 200.0)]
    share, stall = len(slow) / len(sample), float(np.mean(slow)) if len(slow) > 5 else 500.0
    starts = [[base, wide * a, h, wide * b, share, stall] for a, h, b in ((1.2, 0.1, 1.0), (0.6, 0.3, 0.6), (0.8, 0.15, 3.0))]
    return _fit_law(links.cellular_rtt_law, CELL_KEYS, sample, starts, [0.5, 0.5, 0.0, 1.0, 0.0, 100.0], [500.0, 300.0, 0.7, 300.0, 0.4, 20000.0])


def fit_leo_rtt(sample):
    base, middle = np.percentile(sample, 1), np.median(sample)
    fixed, queue = max(base - 9.0, 0.5), max((middle - base) * 1.2, 1.0)
    starts = [[fixed, queue, r, m] for r, m in ((0.05, 60.0), (0.3, 25.0), (0.12, 40.0))]
    return _fit_law(links.leo_rtt_law, LEO_KEYS, sample, starts, [0.0, 0.3, 0.0, 5.0], [400.0, 100.0, 0.6, 300.0])


def _fit_rate(rate, quality):
    """``quality`` is the spectral efficiency relative to 20 dB, or None when no radio reading exists."""
    middle = np.median(rate)
    alive = rate > 0.02 * middle
    slope = 0.0
    if quality is not None and np.ptp(np.log(quality[alive])) > 0.1:
        x, y = np.log(quality[alive]), np.log(rate[alive])
        weight = np.ones(len(x))
        for _ in range(30):  # least absolute deviations by reweighting: one bad minute must not tilt the line
            mx, my = np.average(x, weights=weight), np.average(y, weights=weight)
            slope = np.sum(weight * (x - mx) * (y - my)) / max(np.sum(weight * (x - mx) ** 2), 1e-9)
            weight = 1 / np.maximum(np.abs(y - my - slope * (x - mx)), 0.05)
        slope = float(np.clip(slope, 0.0, 1.5))
    level = rate[alive] / (quality[alive] ** slope if quality is not None else 1.0)
    target, spread = np.quantile(level, Q), (-np.log(1 - Q) / np.log(2))

    def residual(p):
        x = p[0] * spread ** (1 / p[1])
        return np.r_[5 * (x / target - 1), 5 * (1 - 0.5 ** ((target / p[0]) ** p[1]) - Q)]

    centre = float(np.median(level))
    (median, shape), _ = min((fit(residual, [centre, k], [centre * 0.3, 0.4], [centre * 3, 20.0], 40) for k in (1.2, 3.0)), key=lambda r: r[1])
    return {"median_mbps": float(median), "sensitivity": slope, "shape": float(shape), "outage_share": float(1 - alive.mean())}


def fit_cellular_rate(rate, sinr_db):
    return _fit_rate(rate, np.maximum(links.spectral_efficiency(sinr_db), 0.05) / links.spectral_efficiency(20.0))


def fit_leo_rate(rate):
    return _fit_rate(rate, None)


def clean(t, value, *others):
    """Drop fill-ins.  Merged logs repeat the last reading while a link is silent: the same time stamp again, or
    three and more identical readings in a row, of which only the first is a measurement."""
    same = np.r_[False, value[1:] == value[:-1]]
    run = np.zeros(len(value), int)
    start = np.flatnonzero(~same)
    length = np.diff(np.r_[start, len(value)])
    run[start] = 1
    repeated = np.repeat(length >= 3, length) & same
    keep = np.isfinite(value) & np.r_[True, np.diff(t) != 0] & ~repeated
    return (t[keep], value[keep], *(o[keep] for o in others))
