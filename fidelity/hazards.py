"""The simulated disasters against what was officially reported.  A comparison, not a pass or fail test.

    python -m fidelity.hazards
"""

from __future__ import annotations

import json

import numpy as np

from linksim.scene import SITES, events


def _record(name):
    with np.load(SITES / f"{name}_event.npz") as f:
        return json.loads(f["record"].tobytes().decode()), f["times"], f["depth"]


def compare() -> list[dict]:
    facts, out = events(), []
    seen = facts["flood"]["hazard"]["observed"]
    record, _, _ = _record("flood")
    hours, gap, inflow = np.array(record["filling"]).T
    source = {"title": "湖南日报、澎湃新闻", "url": "https://m.voc.com.cn/xhn/news/202407/20237822.html"}
    out.append({"site": "团洲垸溃堤", "item": "7 月 6 日 12 时内外水位差", "unit": "m", "observed": seen["level_gap_m"], "simulated": round(float(np.interp(seen["level_gap_h"], hours, gap)), 2), "source": source})
    level = hours[np.flatnonzero(gap < 0.05)[0]] if (gap < 0.05).any() else None
    out.append({"site": "团洲垸溃堤", "item": "决口到内外持平用时", "unit": "h", "observed": [round(v - 0.8, 1) for v in seen["equal_h"]], "simulated": None if level is None else round(float(level) - 0.8, 1), "source": source})
    out.append({"site": "团洲垸溃堤", "item": "总进水量", "unit": "亿 m³", "observed": seen["volume_mm3"] / 100, "simulated": round(float(inflow[-1]) / 100, 2), "source": {"title": "新浪财经", "url": "https://finance.sina.com.cn/jjxw/2024-07-09/doc-inccnwht7584433.shtml"},
                "note": f"通报的淹没面积乘平均水深为 {seen['area_km2'] * seen['depth_m'] / 100:.1f} 亿 m³，两个官方口径本身相差两成"})
    record, _, _ = _record("rainstorm")
    out.append({"site": "郑州特大暴雨", "item": "路面最大水深", "unit": "m", "observed": facts["rainstorm"]["hazard"]["observed"]["depth_m"], "simulated": max(g["depth"] for g in record["gauges"]),
                "source": {"title": "国务院调查报告", "url": "https://www.mem.gov.cn/gk/sgcc/tbzdsgdcbg/202201/P020220121639049697767.pdf"}, "note": "实况为全市主城区最大值，仿真为二七广场周边 9 平方公里最大值"})
    return out


if __name__ == "__main__":
    for row in compare():
        print(row["site"], row["item"], "observed", row["observed"], "simulated", row["simulated"], row["unit"])
