"""Two network namespaces joined by a shaped veth pair: real Linux TCP, UDP and ICMP over an emulated link.

Needs CAP_NET_ADMIN.  Interfaces live in private namespaces, so host traffic is never touched.
"""

from __future__ import annotations

import ctypes
import fcntl
import json
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np

PORT = 5201


def sh(*args, check=True, timeout=20):
    done = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=timeout)
    if check and done.returncode:
        raise RuntimeError(f"{' '.join(map(str, args))}: {done.stderr.strip()}")
    return done.stdout


def available() -> bool:
    try:
        sh("ip", "netns", "add", "rnf-check")
        return True
    except (RuntimeError, OSError, subprocess.TimeoutExpired):
        return False
    finally:
        subprocess.run(["ip", "netns", "del", "rnf-check"], capture_output=True)


def _no_offload(name):
    """Segmentation offload would hand 64 kB super-packets to the shaper and turn 1 % loss into bursts."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        for command in (0x1F, 0x24, 0x2C):  # TSO, GSO, GRO
            value = bytearray(struct.pack("II", command, 0))
            address = (ctypes.c_char * len(value)).from_buffer(value)
            fcntl.ioctl(s, 0x8946, struct.pack("16sP", name.encode(), ctypes.addressof(address)))



class Testbed:
    def __init__(self, tag: str, *, rate_mbps: float, rtt_ms: float, loss: float, jitter_ms: float = 0.0, queue: int | None = None):
        self.a, self.b = f"rnf-{tag}-a", f"rnf-{tag}-b"
        self.link = dict(rate=rate_mbps, rtt=rtt_ms, loss=loss, jitter=jitter_ms)
        # one bandwidth-delay product of queue on top of the packets in flight
        bdp = rate_mbps * 1e6 * rtt_ms / 1000 / 8 / 1514
        self.queue = queue or int(max(2 * bdp, 30)) + 10

    def __enter__(self):
        self.__exit__()
        for ns in (self.a, self.b):
            sh("ip", "netns", "add", ns)
        sh("ip", "link", "add", "va", "netns", self.a, "type", "veth", "peer", "name", "vb", "netns", self.b)
        for ns, dev, address in ((self.a, "va", "10.99.0.1/30"), (self.b, "vb", "10.99.0.2/30")):
            sh("ip", "-n", ns, "addr", "add", address, "dev", dev)
            sh("ip", "-n", ns, "link", "set", dev, "up", "txqueuelen", 1000)
            sh("ip", "-n", ns, "link", "set", "lo", "up")
            sh("ip", "netns", "exec", ns, sys.executable, "-m", "fidelity.testbed", "offload", dev)
            jitter = [f"{self.link['jitter'] / 2:.3f}ms", "distribution", "normal"] if self.link["jitter"] else []
            sh("tc", "-n", ns, "qdisc", "add", "dev", dev, "root", "netem", "limit", self.queue, "delay", f"{self.link['rtt'] / 2:.3f}ms", *jitter,
               *(["loss", "random", f"{self.link['loss'] * 100:.4f}%"] if self.link["loss"] and ns == self.a else []), "rate", f"{self.link['rate'] * 1000:.1f}kbit")
        return self

    def __exit__(self, *_):
        for ns in (self.a, self.b):
            subprocess.run(["ip", "netns", "del", ns], capture_output=True)

    def _pair(self, kind, seconds, **options):
        text = json.dumps({"seconds": seconds, **options})
        server = subprocess.Popen(["ip", "netns", "exec", self.b, sys.executable, "-m", "fidelity.testbed", f"{kind}-server", text], stdout=subprocess.PIPE, text=True)
        assert server.stdout.readline().strip() == "ready"
        client = subprocess.run(["ip", "netns", "exec", self.a, sys.executable, "-m", "fidelity.testbed", f"{kind}-client", text], capture_output=True, text=True, timeout=seconds + 30)
        out, _ = server.communicate(timeout=seconds + 30)
        return json.loads(out.strip().splitlines()[-1]), json.loads(client.stdout.strip().splitlines()[-1])

    def tcp(self, seconds, warmup):
        received, sent = self._pair("tcp", seconds, warmup=warmup)
        return {**received, **sent}

    def udp(self, seconds, rate_mbps, payload=1400):
        received, sent = self._pair("udp", seconds, rate=rate_mbps, payload=payload)
        return {"goodput": received["goodput"], "loss": 1 - received["packets"] / max(sent["packets"], 1), "packets": sent["packets"]}

    def ping(self, count, interval):
        out = sh("ip", "netns", "exec", self.a, "ping", "-n", "-i", interval, "-c", count, "-W", 5, "10.99.0.2", check=False, timeout=count * interval + 30)
        return [float(v) for v in re.findall(r"time=([\d.]+)", out)]


# -- workers, executed inside a namespace ----------------------------------------------

def _tcp_server(o):
    listener = socket.create_server(("10.99.0.2", PORT))
    print("ready", flush=True)
    connection, _ = listener.accept()
    marks, total, start = [], 0, time.monotonic()
    try:
        while data := connection.recv(1 << 18):
            total += len(data)
            marks.append((time.monotonic() - start, total))
    except ConnectionResetError:  # the sender resets at the end instead of draining a long queue
        pass
    t, n = np.array(marks).T
    keep = (t > o["warmup"]) & (t < o["seconds"])
    t, n = t[keep], n[keep]
    slices = np.interp(np.arange(o["warmup"], t[-1], 0.5), t, n)
    print(json.dumps({"goodput": (n[-1] - n[0]) * 8 / (t[-1] - t[0]) / 1e6, "slices": (np.diff(slices) * 16 / 1e6).round(3).tolist()}))


def _tcp_client(o):
    s = socket.create_connection(("10.99.0.2", PORT), timeout=20)
    s.settimeout(None)
    rtts, stop = [], time.monotonic() + o["seconds"]

    def watch():
        while time.monotonic() < stop:
            info = s.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 104)
            rtts.append(struct.unpack_from("I", info, 68)[0] / 1000)
            time.sleep(0.05)
    threading.Thread(target=watch, daemon=True).start()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", 1, 0))
    block = os.urandom(1 << 16)
    while time.monotonic() < stop:
        try:
            s.send(block)
        except BlockingIOError:
            pass
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    print(json.dumps({"loaded_rtt": float(np.median(rtts[len(rtts) // 3:])), "congestion": s.getsockopt(socket.IPPROTO_TCP, socket.TCP_CONGESTION, 16).split(b"\0")[0].decode()}))
    s.shutdown(socket.SHUT_WR)
    s.close()


def _udp_server(o):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
    s.bind(("10.99.0.2", PORT))
    print("ready", flush=True)
    s.settimeout(8)
    times, size = [], 0
    try:
        while True:
            data = s.recv(2048)
            times.append(time.monotonic())
            size = len(data)
            s.settimeout(3)
    except TimeoutError:
        pass
    span = max(times[-1] - times[0], 1e-6) if len(times) > 1 else 1
    print(json.dumps({"packets": len(times), "goodput": (len(times) - 1) * size * 8 / span / 1e6}))


def _udp_client(o):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.connect(("10.99.0.2", PORT))
    gap, data, count = (o["payload"] + 42) * 8 / (o["rate"] * 1e6), os.urandom(o["payload"]), 0
    start = time.monotonic()
    while (now := time.monotonic() - start) < o["seconds"]:
        while count * gap <= now:
            s.send(data)
            count += 1
        time.sleep(min(gap, 0.002))
    print(json.dumps({"packets": count}))


if __name__ == "__main__":
    if sys.argv[1] == "offload":
        _no_offload(sys.argv[2])
    else:
        {"tcp-server": _tcp_server, "tcp-client": _tcp_client, "udp-server": _udp_server, "udp-client": _udp_client}[sys.argv[1]](json.loads(sys.argv[2]))
