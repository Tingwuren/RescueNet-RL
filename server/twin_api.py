"""Live command twin and fidelity results.

One shared :class:`linksim.engine.World` exists per scenario key, so every screen in
the room sees the same situation.  A world only advances while somebody is watching.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from fidelity.hazards import compare as compare_hazards
from fidelity.showcase import payload as showcase_payload
from linksim import ENGINE_VERSION
from linksim.engine import KINDS, World, replay_world, standard_world
from linksim.links import calibration
from linksim.scene import DISASTERS, events, surroundings

LOGGER = logging.getLogger("twin")
TICK = 0.2
MAX_WORLDS = 4
MAX_CLIENTS = 24
RESULTS = Path(__file__).resolve().parents[1] / "fidelity" / "results"
KEY = re.compile(r"^(standard:[a-z_]{3,20}|replay:[A-Za-z0-9_\-]{4,64})$")


class CommandRequest(BaseModel):
    cmd: str = Field(min_length=1, max_length=20)
    args: Dict[str, Any] = Field(default_factory=dict)


class LiveWorld:
    def __init__(self, key: str, world: World) -> None:
        self.key, self.world = key, world
        self.lock = threading.Lock()
        self.clients: Dict[WebSocket, Dict[str, Any]] = {}
        self.task: Optional[asyncio.Task] = None
        self.touched = time.monotonic()
        self.optimising = False
        self.sent_field = self.sent_depth = -1

    def scene(self) -> Dict[str, Any]:
        w = self.world
        with self.lock:
            return {"type": "scene", "key": self.key, "title": w.title, "source": w.source, "engine": ENGINE_VERSION, "scene": w.scene.payload(),
                    "history": list(w.history), "lanes": w.lanes, "log": list(w.log), "field": w.signal_field(), "kinds": {k: {"label": v[0], "agl": v[3]} for k, v in KINDS.items() if k != "core"}, "users": w.users_payload(), "hazard": w.hazard.payload(), "depth": w.depth_payload()}

    def run(self, message: Dict[str, Any]) -> Any:
        """Analysis requests only read the world; everything else is an operator action."""
        with self.lock:
            w, name = self.world, str(message.get("cmd", ""))
            if name == "probe":
                return w.probe(w._number(message, "x", 0, w.scene.size - 1), w._number(message, "y", 0, w.scene.size - 1))
            if name == "preview":
                w._device(message)
                agl = w._number(message, "agl", 1, 300) if message.get("agl") is not None else None
                return w.preview(str(message["id"]), w._number(message, "x", 0, w.scene.size), w._number(message, "y", 0, w.scene.size), agl)
            if name == "profile":
                w._device(message), w._device({"id": message.get("peer")})
                return w.profile(str(message["id"]), str(message["peer"]))
            if name == "resilience":
                return w.resilience()
            return w.command(message)

    async def optimise(self) -> str:
        if self.optimising:
            raise ValueError("正在寻优，请稍候")
        self.optimising = True
        try:
            def work():
                with self.lock:
                    moves, start, end = self.world.optimise()
                    self.world.apply_moves(moves, start, end)
            await asyncio.to_thread(work)
        finally:
            self.optimising = False
        return "ok"

    def _advance(self, focus: Dict[int, tuple], refresh: bool):
        with self.lock:
            self.world.step(TICK)
            states = {k: json.dumps(self.world.state_payload(name, since), ensure_ascii=False, separators=(",", ":")) for k, (name, since) in focus.items()}
            seq = self.world.log_seq
            users = json.dumps(self.world.users_payload(), separators=(",", ":"))
            sample = self.world.history[-1] if self.world.history else None
            field = self.world.signal_field() if refresh else None
            field = json.dumps(field, separators=(",", ":")) if field and self.world.field_version != self.sent_field else None
            self.sent_field = self.world.field_version if field else self.sent_field
            depth = json.dumps(self.world.depth_payload(), separators=(",", ":")) if self.world.hazard.version != self.sent_depth else None
            self.sent_depth = self.world.hazard.version
        return states, seq, users, sample, [m for m in (field, depth) if m]

    async def loop(self) -> None:
        count, sent = 0, None
        try:
            while self.clients:
                began = time.monotonic()
                clients = list(self.clients.items())
                try:
                    states, seq, users, sample, extra = await asyncio.to_thread(self._advance, {id(ws): (c["focus"], c["seq"]) for ws, c in clients}, count % 6 == 0)
                except Exception:  # a broken step must be visible, not a silent freeze
                    LOGGER.exception("twin step failed for %s", self.key)
                    states, seq, users, sample, extra = {}, 0, "", None, []
                    await asyncio.sleep(1.0)
                for ws, info in clients:
                    if id(ws) not in states:
                        continue
                    try:
                        await asyncio.wait_for(ws.send_text(states[id(ws)]), 2.0)
                        info["seq"] = seq
                        if count % 5 == 0:
                            await asyncio.wait_for(ws.send_text(users), 2.0)
                        for message in extra:
                            await asyncio.wait_for(ws.send_text(message), 2.0)
                        if sample is not None and sample is not sent:
                            await asyncio.wait_for(ws.send_text(json.dumps({"type": "sample", "row": sample})), 2.0)
                    except Exception:
                        self.clients.pop(ws, None)
                sent = sample
                count += 1
                self.touched = time.monotonic()
                await asyncio.sleep(max(0.01, TICK - (time.monotonic() - began)))
        finally:
            self.task = None

    def attach(self, ws: WebSocket) -> None:
        self.clients[ws] = {"focus": "UAV-01", "seq": self.world.log_seq}
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self.loop())


class TwinHub:
    def __init__(self, load_replay: Callable[[str], tuple]) -> None:
        self.load_replay = load_replay
        self.worlds: "OrderedDict[str, LiveWorld]" = OrderedDict()
        self.guard = asyncio.Lock()

    def _build(self, key: str) -> World:
        kind, name = key.split(":", 1)
        if kind == "standard":
            if name not in DISASTERS:
                raise FileNotFoundError(key)
            return standard_world(name)
        meta, frame = self.load_replay(name)
        return replay_world(meta, frame)

    async def get(self, key: str, *, fresh: bool = False) -> LiveWorld:
        if not KEY.match(key):
            raise HTTPException(status_code=400, detail="场景标识无效")
        async with self.guard:
            live = self.worlds.get(key)
            if live is None or (fresh and not live.clients):
                try:
                    world = await asyncio.to_thread(self._build, key)
                except FileNotFoundError as exc:
                    raise HTTPException(status_code=404, detail="场景不存在") from exc
                live = self.worlds[key] = LiveWorld(key, world)
            self.worlds.move_to_end(key)
            for old in [k for k, v in self.worlds.items() if not v.clients and k != key][: max(len(self.worlds) - MAX_WORLDS, 0)]:
                del self.worlds[old]
        live.touched = time.monotonic()
        return live


@lru_cache(maxsize=8)
def packed_surroundings(disaster: str) -> bytes:
    return gzip.compress(json.dumps(surroundings(disaster), separators=(",", ":")).encode(), 5)


def read_results() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name in ("field", "stack", "live", "strategy"):
        path = RESULTS / f"{name}.json"
        try:
            out[name] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            out[name] = None
    return out


def create_router(replays) -> APIRouter:
    router = APIRouter()

    def load_replay(replay_id: str):
        meta = replays.get_session(replay_id)
        frame = replays.get_frame(replay_id, max(int(meta.get("frame_count") or 1) - 1, 0), sample_ratio=1, include_links=False)
        return meta, frame

    hub = TwinHub(load_replay)
    router.hub = hub

    @router.get("/api/twin/catalog")
    def catalog() -> Dict[str, Any]:
        items: List[Dict[str, Any]] = [{"key": f"standard:{k}", "group": "真实灾例", "label": f"{e['title']}，{e['place']}"} for k, e in events().items()]
        for s in replays.list_sessions(limit=24)["sessions"]:
            label = f"{s.get('created_at_iso', '')[5:16].replace('T', ' ')} · {s.get('scenario_name')} · {str(s.get('algorithm') or '').upper()}"
            items.append({"key": f"replay:{s['replay_id']}", "group": "策略方案", "label": label})
        return {"items": items, "engine": ENGINE_VERSION}

    @lru_cache(maxsize=256)
    def frame_metrics(replay_id: str, index: int) -> Dict[str, Any]:
        meta = replays.get_session(replay_id)
        frame = replays.get_frame(replay_id, index, sample_ratio=1, include_links=False)
        kpi = replay_world(meta, frame).kpi
        return {"replay_id": replay_id, "frame_index": index, "engine": ENGINE_VERSION, "strategy_coverage": frame.get("coverage_ratio"),
                **{k: kpi[k] for k in ("coverage", "broadcast", "throughput", "latency", "utilisation", "served", "users", "stations")}}

    @router.get("/api/twin/replays/{replay_id}/frames/{index}")
    def replay_frame_metrics(replay_id: str, index: int) -> Dict[str, Any]:
        """Physical coverage, throughput and round trip of one stored strategy frame."""
        if not KEY.match(f"replay:{replay_id}") or index < 0:
            raise HTTPException(status_code=400, detail="回放标识无效")
        try:
            return frame_metrics(replay_id, index)
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(status_code=404, detail="回放帧不存在") from exc

    @router.get("/api/twin/sites/{disaster}/around")
    def site_around(disaster: str) -> Response:
        """Terrain, water and skyline of the 24 km around a site.  Never changes, so browsers may keep it."""
        if disaster not in DISASTERS:
            raise HTTPException(status_code=404, detail="场景不存在")
        return Response(packed_surroundings(disaster), media_type="application/json", headers={"Cache-Control": "public, max-age=86400", "Content-Encoding": "gzip"})

    @router.get("/api/twin/worlds/{key}")
    async def world_state(key: str, focus: str = "UAV-01") -> Dict[str, Any]:
        """Polling fallback for networks that drop WebSockets; advances the world when nobody streams it."""
        live = await hub.get(key)

        def work():
            with live.lock:
                if not live.clients:
                    live.world.step(TICK)
                return {"state": live.world.state_payload(focus), "users": live.world.users_payload(), "field": live.world.signal_field(), "depth": live.world.depth_payload(), "history": list(live.world.history)[-5:]}
        return await asyncio.to_thread(work)

    @router.get("/api/twin/worlds/{key}/scene")
    async def world_scene(key: str) -> Dict[str, Any]:
        live = await hub.get(key)
        return await asyncio.to_thread(live.scene)

    @router.post("/api/twin/worlds/{key}/command")
    async def world_command(key: str, request: CommandRequest) -> Dict[str, Any]:
        live = await hub.get(key)
        try:
            result = await live.optimise() if request.cmd == "optimise" else await asyncio.to_thread(live.run, {**request.args, "cmd": request.cmd})
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=f"缺少参数 {exc}" if isinstance(exc, KeyError) else str(exc)) from exc
        return {"ok": True, "result": result}

    @router.websocket("/api/twin/ws/{key}")
    async def stream(ws: WebSocket, key: str) -> None:
        await ws.accept()
        try:
            live = await hub.get(key)
        except HTTPException as exc:
            await ws.send_json({"type": "error", "text": exc.detail})
            await ws.close(code=4404)
            return
        if len(live.clients) >= MAX_CLIENTS:
            await ws.send_json({"type": "error", "text": "连接数已满"})
            await ws.close(code=4429)
            return
        await ws.send_text(json.dumps(await asyncio.to_thread(live.scene), ensure_ascii=False, separators=(",", ":")))
        live.attach(ws)
        try:
            while True:
                message = json.loads(await ws.receive_text())
                if not isinstance(message, dict):
                    continue
                if message.get("cmd") == "focus":
                    if ws in live.clients and str(message.get("id")) in live.world.devices:
                        live.clients[ws]["focus"] = str(message["id"])
                    continue
                try:
                    result = await live.optimise() if message.get("cmd") == "optimise" else await asyncio.to_thread(live.run, message)
                    if message.get("ref"):
                        await ws.send_json({"type": "ack", "ref": message["ref"], "result": result})
                except (ValueError, KeyError, TypeError) as exc:
                    await ws.send_json({"type": "ack", "ref": message.get("ref"), "error": f"缺少参数 {exc}" if isinstance(exc, KeyError) else str(exc)})
        except (WebSocketDisconnect, ValueError, RuntimeError):
            pass
        finally:
            live.clients.pop(ws, None)

    # -- fidelity -----------------------------------------------------------------
    @router.get("/api/fidelity/showcase")
    def fidelity_showcase() -> Dict[str, Any]:
        """Measured samples and the engine's prediction for each of them."""
        return showcase_payload()

    @router.get("/api/fidelity/summary")
    def fidelity_summary() -> Dict[str, Any]:
        protocol = json.loads((RESULTS.parent / "protocol.json").read_text(encoding="utf-8"))
        sources = json.loads((RESULTS.parent / "data" / "sources.json").read_text(encoding="utf-8"))
        return {"engine": ENGINE_VERSION, "protocol": protocol, "results": read_results(), "calibration": calibration(), "hazards": compare_hazards(),
                "sources": {k: {f: v.get(f) for f in ("title", "url", "licence", "authors", "records", "spots", "probes", "retrieved")} for k, v in sources.items()}}

    probe = {"running": False, "error": None}

    @router.post("/api/fidelity/live")
    async def start_live() -> Dict[str, Any]:
        """Measure this host's real Internet path for about a minute.  Targets are fixed; one run at a time."""
        from fidelity import live as live_probe

        if probe["running"]:
            raise HTTPException(status_code=409, detail="实测正在进行")
        previous = read_results()["live"]
        if previous and time.time() - float(previous.get("finished", 0)) < 60:
            raise HTTPException(status_code=429, detail="刚完成一次实测，请稍后再试")
        probe.update(running=True, error=None)

        async def work():
            try:
                await asyncio.to_thread(live_probe.main)
            except Exception as exc:
                LOGGER.exception("live probe failed")
                probe["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                probe["running"] = False
        router.probe_task = asyncio.create_task(work())
        return {"running": True}

    @router.get("/api/fidelity/live")
    def live_status() -> Dict[str, Any]:
        return {**probe, "result": read_results()["live"]}

    return router
