"""Physical link engine used by the command twin and the fidelity tests.

``propagation``  path loss, LOS probability, antenna, rain, skywave
``radio``        radio profiles, SINR -> rate / BLER, link-layer latency
``scene``        procedural terrain and buildings, ray-marched line of sight
``engine``       time-stepped world: devices, users, routing, events

Only NumPy is required.  Fitted constants live in ``calibration.json`` and are
produced by ``fidelity/calibrate.py`` from the *training* part of public field
measurements; the engine never reads the held-out part.
"""

from .propagation import *  # noqa: F401,F403

ENGINE_VERSION = "linksim/1.0"
