"""Independent resource allocation controllers and auditable execution metrics."""
from __future__ import annotations
from typing import Any
import numpy as np

LOGIC_LABELS = {"reinforcement_learning": "强化学习", "random_optimization": "随机优化控制", "policy_scheduling": "策略调度"}
TRANSPORT_LABELS = {"direct": "用户直连", "relay": "中继转发"}
DELIVERY_LABELS = {"unicast": "单播", "multicast": "组播", "broadcast": "广播播发"}
ACCEPTANCE_SCENARIOS = ["typhoon_residual", "flood_no_residual", "earthquake_residual", "rainstorm_urban_waterlogging", "debris_flow_mountain"]


class ResourceController:
    """Random search optimizes a sampled action set; scheduling ranks all sites.

    Both use current unmet demand and actual available link capacity. Neither
    invokes a neural policy or silently falls back to a different logic.
    """
    def __init__(self, logic_type: str):
        if logic_type not in {"random_optimization", "policy_scheduling"}:
            raise ValueError(f"Unknown controller: {logic_type}")
        self.logic_type = logic_type

    def select_action(self, env, obs):
        del obs
        actions = np.flatnonzero(env.get_action_mask())
        mode = getattr(env, "execution_options", {}).get("communication_mode")
        if mode:
            mode_index = env.communication_modes.index(mode)
            actions = actions[(actions % env.num_comm_modes) == mode_index]
        if not len(actions):
            raise ValueError("当前通信方式没有可部署动作")
        if self.logic_type == "random_optimization":
            # A new seeded candidate population is searched on every decision.
            actions = env.np_random.choice(actions, min(48, len(actions)), replace=False)
        snapshots, broadcast_snapshots = env._get_time_snapshot()
        score_by_pair = {}
        distance_by_site = {}
        audience_by_pair = {}
        best_action, best_score = int(actions[0]), -float("inf")
        for action in actions:
            site, comm, broadcast = env._decode_action(int(action))
            pair = (site, comm)
            if pair not in score_by_pair:
                name = env.communication_modes[comm]
                profile = env.scenario.mode_profiles[name]
                hardware = env.scenario.get_base_station_for_mode(name)
                if site not in distance_by_site:
                    distance_by_site[site] = np.linalg.norm(env.user_positions - env.candidate_locations[site], axis=1)
                distances = distance_by_site[site]
                radius = float(profile.get("coverage_radius", 3.)) * env.coverage_radius_multiplier
                ids = np.flatnonzero((distances <= radius) & ~env.user_connected)
                demand = float(env.user_demands[ids].sum())
                bw, available = snapshots[name]
                capacity = min(bw * available, hardware.max_throughput if hardware else bw)
                cost = hardware.device_cost if hardware else 1.
                # Seats end where the usable rate does, exactly as the environment admits people.
                floor = float(profile.get("min_service_mbps", 0.))
                seats = hardware.max_users if hardware else len(ids)
                if floor > 0:
                    seats = min(seats, int(capacity / floor))
                # Demand first scheduling; sampled optimization uses stochastic population.
                utilization = min(1., demand / capacity) if capacity > 0 else 0.
                score_by_pair[pair] = (min(capacity, demand) + min(len(ids), seats)) / max(.1, cost) * utilization ** 2 if seats else 0.
            score = score_by_pair[pair]
            # Broadcast recovery remains an independent part of the decision.
            if (site, broadcast) not in audience_by_pair:
                coverage = broadcast_snapshots[env.broadcast_modes[broadcast]][1]
                reach = coverage * max(env.grid_rows, env.grid_cols) / 2.
                audience_by_pair[(site, broadcast)] = np.count_nonzero((distance_by_site[site] <= reach) & ~env.broadcast_served)
            score += audience_by_pair[(site, broadcast)] * .2
            if score > best_score:
                best_action, best_score = int(action), score
        return best_action


def configure_execution(env, options: dict[str, Any] | None = None):
    options = dict(options or {})
    mode = options.get("communication_mode")
    if mode and mode not in getattr(env, "communication_modes", []):
        raise ValueError(f"场景不支持通信方式 {mode}")
    env.execution_options = options


def execution_evidence(env) -> dict[str, Any]:
    options = getattr(env, "execution_options", {})
    allocations = list(getattr(env, "allocation_records", []))
    capacity = sum(row["capacity_mbps"] for row in allocations)
    allocated = sum(row["allocated_mbps"] for row in allocations)
    profiles = getattr(getattr(env, "scenario", None), "mode_profiles", {})
    maximum = max((min(float(p.get("max_bandwidth", 0)), float(env.scenario.get_base_station_for_mode(mode).max_throughput) if env.scenario.get_base_station_for_mode(mode) else float(p.get("max_bandwidth", 0))) for mode, p in profiles.items()), default=0.)
    counts = getattr(env, "execution_counts", {})
    residual = getattr(env, "residual_base_summary", [])
    return {
        "logic_type": options.get("logic_type", "reinforcement_learning"),
        "logic_label": LOGIC_LABELS.get(options.get("logic_type", "reinforcement_learning")),
        "transport_mode": options.get("transport_mode", "direct"),
        "delivery_mode": options.get("delivery_mode", "broadcast"),
        "communication_mode": options.get("communication_mode"),
        "mode_records": [{"mode": key, "label": label, "selected": key in (options.get("transport_mode", "direct"), options.get("delivery_mode", "broadcast")), "recipient_count": int(counts.get(key, 0))} for key, label in {**TRANSPORT_LABELS, **DELIVERY_LABELS}.items()],
        "communication_usage": [{"mode": mode, "deployments": sum(row["mode"] == mode for row in allocations), "residual_stations": sum(row.get("mode") == mode for row in residual), "residual_connected_users": sum(int(row.get("connected_users", 0)) for row in residual if row.get("mode") == mode), "connected_users": sum(row["connected_users"] for row in allocations if row["mode"] == mode), "allocated_mbps": sum(row["allocated_mbps"] for row in allocations if row["mode"] == mode)} for mode in getattr(env, "communication_modes", [])],
        "theoretical_max_bandwidth_mbps": maximum,
        "theoretical_bandwidth_utilization": allocated / capacity if capacity > 0 else None,
        "allocated_bandwidth_mbps": allocated,
        "available_bandwidth_mbps": capacity,
        "bandwidth_basis": "单用户理论峰值=min(制式峰值,设备吞吐上限)的最大值；利用率=本次部署实际分配带宽之和/本次部署可用带宽之和。均为仿真理论值。",
        "bandwidth_pass": maximum >= 40,
        "utilization_pass": allocated / capacity >= .95 if capacity > 0 else False,
        "allocations": allocations,
    }
