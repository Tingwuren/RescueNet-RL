"""Real sites, simulated disasters, the twin engine and its interface."""

import unittest

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from linksim import links, transport
from linksim.engine import standard_world
from linksim.hazard import DEEPEST, Hazard, ShallowFlow, pack_depth, unpack_depth
from linksim.scene import DISASTERS, shared_scene


class NoReplays:
    def get_session(self, _):
        raise FileNotFoundError

    get_frame = get_session

    def list_sessions(self, limit):
        return {"sessions": []}


class HazardTest(unittest.TestCase):
    def test_water_is_neither_made_nor_lost(self):
        y, x = np.mgrid[0:40, 0:40] - 19.5
        ground = (0.004 * (x**2 + y**2)).astype(np.float32)  # a smooth bowl
        ground[[0, -1]] = ground[:, [0, -1]] = 50  # closed rim
        flow = ShallowFlow(ground, np.ones_like(ground), np.full_like(ground, 0.03))
        flow.h[5:15, 5:15] = 3.0
        before = float(flow.h.sum())
        flow.advance(3600)
        self.assertAlmostEqual(float(flow.h.sum()) / before, 1.0, places=3)
        level = (flow.z + flow.h)[flow.h > 0.1]
        self.assertLess(float(np.ptp(level)), 0.25)  # it comes to rest nearly level

    def test_depth_survives_packing(self):
        depth = np.linspace(0, DEEPEST, 200)
        self.assertLess(float(np.abs(unpack_depth(pack_depth(depth)) - depth).max()), 0.06)

    def test_breach_fills_the_polder_like_the_real_one(self):
        filling = np.array(Hazard(shared_scene("flood")).record["filling"])
        gap_at_noon = float(np.interp(19.0, filling[:, 0], filling[:, 1]))
        self.assertLess(gap_at_noon, 0.4)  # officially 0.10 m at 12:00 on 6 July
        self.assertTrue(1.5 < filling[-1, 2] / 100 < 3.0)  # officially 2.0 to 2.4 hundred million m3

    def test_every_site_has_a_disaster(self):
        for name in DISASTERS:
            hazard = Hazard(shared_scene(name))
            hazard.clock = hazard.window
            self.assertGreater(hazard.gauges()["area"], 0.005, name)


class EngineTest(unittest.TestCase):
    def test_event_takes_stations_down_and_deployment_restores_service(self):
        world = standard_world("rainstorm")
        world.command({"cmd": "rehearse"})
        world.step(1.0)
        self.assertEqual(world.phase, "normal")
        self.assertTrue(all(d.powered for d in world.devices.values()))
        full, low = world.kpi["coverage"], 1.0
        while world.time < 300 and world.recovery.get("seconds") is None:
            world.step(1.0)
            low = min(low, world.kpi["coverage"])
        self.assertLess(low, full - 0.05)
        self.assertGreater(world.kpi["coverage"], low)
        self.assertIsNotNone(world.recovery["seconds"])
        share = sum(not d.powered for d in world.devices.values() if d.kind == "macro") / world.scene.event["sites"]
        self.assertAlmostEqual(share, world.scene.event["lost_share"], delta=0.06)

    def test_ground_equipment_keeps_out_of_the_water(self):
        for name in ("rainstorm", "flood", "typhoon"):
            world = standard_world(name)
            for d in world.devices.values():
                if d.kind not in ("uav", "macro", "core"):
                    self.assertLess(float(world.hazard.at(d.x, d.y)), 0.45, f"{name} {d.id}")
        i, j = np.unravel_index(world.hazard.depth.argmax(), world.hazard.depth.shape)
        with self.assertRaises(ValueError):
            world.command({"cmd": "add", "kind": "vehicle", "x": j * 20 + 10, "y": i * 20 + 10})

    def test_grounded_by_wind(self):
        world = standard_world("typhoon")
        world.hazard.clock = 3.83 * 3600
        self.assertFalse(world.hazard.flying)
        spot = next(p for p in world.plan if p["id"].startswith("UAV"))
        world.devices[spot["id"]].status = "standby"
        world._dispatch(spot)
        self.assertEqual(world.devices[spot["id"]].status, "standby")

    def test_optimiser_never_makes_things_worse(self):
        world = standard_world("earthquake")
        moves, before, after = world.optimise()
        self.assertGreaterEqual(after, before)
        self.assertTrue(moves)


class LawTest(unittest.TestCase):
    def test_goodput_falls_with_loss_and_never_beats_the_line(self):
        rates = [transport.tcp_goodput(10, 100, p) for p in (0, 1e-4, 1e-3, 1e-2)]
        self.assertEqual(rates, sorted(rates, reverse=True))
        self.assertLessEqual(rates[0], 10)

    def test_latency_law_matches_its_samples(self):
        x, c = links.cellular_rtt_law()
        sample = links.cellular_rtt(np.random.default_rng(1), 40000)
        self.assertAlmostEqual(float(np.interp(0.5, c, x)), float(np.median(sample)), delta=0.5)


class InterfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from server.twin_api import create_router

        app = FastAPI()
        app.include_router(create_router(NoReplays()))
        cls.client = TestClient(app)

    def test_stream_starts_with_the_scene_and_accepts_commands(self):
        with self.client.websocket_connect("/api/twin/ws/standard:earthquake") as ws:
            first = ws.receive_json()
            self.assertEqual(first["type"], "scene")
            self.assertEqual(first["hazard"]["kind"], "earthquake")
            ws.send_json({"cmd": "probe", "x": 1500, "y": 1500, "ref": 7})
            for _ in range(40):
                message = ws.receive_json()
                if message["type"] == "ack":
                    break
            self.assertEqual(message["ref"], 7)
            self.assertIn("heard", message["result"])

    def test_bad_requests_are_refused(self):
        self.assertEqual(self.client.get("/api/twin/worlds/standard:nowhere").status_code, 404)
        self.assertEqual(self.client.get("/api/twin/worlds/..%2Fetc").status_code in (400, 404), True)
        self.assertEqual(self.client.get("/api/twin/sites/nowhere/around").status_code, 404)
        reply = self.client.post("/api/twin/worlds/standard:earthquake/command", json={"cmd": "goto", "args": {"id": "UAV-01", "x": "abc", "y": 3}})
        self.assertEqual(reply.status_code, 400)

    def test_showcase_is_the_recorded_result(self):
        """The big picture may not say anything the scored tests do not say."""
        show = self.client.get("/api/fidelity/showcase").json()
        field = {t["key"]: t for t in self.client.get("/api/fidelity/summary").json()["results"]["field"]["tests"]}
        self.assertAlmostEqual(show["coverage"]["rmse"], field["cellular_coverage"]["metrics"]["rmse_db"], delta=0.02)
        self.assertEqual(show["coverage"]["held"], field["cellular_coverage"]["n"])
        self.assertEqual(show["drives"][0]["samples"], field["cellular_latency_jutland"]["parts"][0]["n"])

    def test_validation_summary_keeps_failures(self):
        body = self.client.get("/api/fidelity/summary").json()
        tests = body["results"]["field"]["tests"]
        self.assertTrue(any(not t["passed"] for t in tests))
        self.assertEqual({t["round"] for t in tests}, {1, 2, 3})
        self.assertTrue(body["hazards"])


if __name__ == "__main__":
    unittest.main()
