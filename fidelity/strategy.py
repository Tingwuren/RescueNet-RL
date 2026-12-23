"""Does the strategy environment promise what the physical model can deliver?

    python -m fidelity.strategy      # about a minute, writes fidelity/results/strategy.json

Each disaster is solved by the two learning-free controllers, once with the resource numbers used before
calibration (``legacy``) and once with the derived ones (``measured``).  Every plan is then rebuilt station by
station in the twin, and the coverage the environment reported is compared with the coverage that is left.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(__file__).with_name("results") / "strategy.json"
SCENARIOS = {"typhoon_residual": "台风", "flood_no_residual": "洪水", "earthquake_residual": "地震", "rainstorm_urban_waterlogging": "暴雨", "debris_flow_mountain": "泥石流"}
LOGICS = {"policy_scheduling": "策略调度", "random_optimization": "随机优化"}
LIMIT = 10.0  # percentage points between promise and delivery, on average
USEFUL = 0.80  # and the plans must really connect people, otherwise agreeing on zero would count as a success


def worker(profile: str, logic: str) -> None:
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        from linksim.engine import replay_world
        from server import api
        from server.schemas import SimulationRequest
    for scenario in SCENARIOS:
        with contextlib.redirect_stdout(io.StringIO()):
            reply = api.simulate_strategy(SimulationRequest(scenario_name=scenario, env_type="multimodal", algorithm="ppo", checkpoint_path="none", logic_type=logic, episodes=1, eval_seed=11))
            meta = api.replay_session_manager.get_session(reply.replay_session_id)
            frame = api.replay_session_manager.get_frame(reply.replay_session_id, int(meta["frame_count"]) - 1, sample_ratio=1, include_links=False)
            world = replay_world(meta, frame)
        kinds = {}
        for node in frame["nodes"]:
            if node.get("type") != "USER":
                kinds[node.get("mode")] = kinds.get(node.get("mode"), 0) + 1
        print(json.dumps({"profile": profile, "logic": logic, "scenario": scenario, "claimed": round(float(frame["coverage_ratio"]), 4), "physical": round(world.kpi["coverage"], 4), "stations": kinds}), flush=True)


def main(profiles=("legacy", "measured")):
    root = Path(__file__).resolve().parents[1]
    jobs = [(p, l, subprocess.Popen([sys.executable, "-m", "fidelity.strategy", p, l], cwd=root, env={**os.environ, "RESOURCE_PROFILE": p, "OMP_NUM_THREADS": "1"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            for p in profiles for l in LOGICS]
    rows = []
    for profile, logic, job in jobs:
        out, err = job.communicate(timeout=300)
        if job.returncode:
            raise RuntimeError(f"{profile} {logic}: {err[-400:]}")
        rows += [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    for r in rows:
        r.update(label=SCENARIOS[r["scenario"]], logic_label=LOGICS[r["logic"]], gap_points=round(100 * (r["claimed"] - r["physical"]), 1))
        print(r["profile"], r["label"], r["logic_label"], f"claimed {r['claimed']:.3f} physical {r['physical']:.3f} gap {r['gap_points']:+.1f}", r["stations"])
    summary = {}
    for profile in ("legacy", "measured"):
        gaps = [abs(r["gap_points"]) for r in rows if r["profile"] == profile]
        reach = [r["physical"] for r in rows if r["profile"] == profile]
        summary[profile] = {"mean_gap_points": round(sum(gaps) / len(gaps), 1), "worst_gap_points": max(gaps), "mean_physical": round(sum(reach) / len(reach), 3), "runs": len(gaps)}
    payload = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "limit_points": LIMIT, "summary": summary, "useful_coverage": USEFUL, "passed": summary["measured"]["mean_gap_points"] <= LIMIT and summary["measured"]["mean_physical"] >= USEFUL, "rows": rows}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    worker(*sys.argv[1:3]) if len(sys.argv) > 2 else main()
