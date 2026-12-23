<template>
  <header class="strip" aria-label="灾情与网络指标">
    <div class="event">
      <label><b>{{ source?.kind === "replay" ? "策略方案推演" : event?.title }}</b><svg viewBox="0 0 12 8" aria-hidden="true"><path d="M1 1.500 6 6.500 11 1.500" /></svg><select :value="current" aria-label="选择场景" @change="$emit('open', $event.target.value)"><optgroup v-for="(items, group) in catalog" :key="group" :label="group"><option v-for="i in items" :key="i.key" :value="i.key">{{ i.label }}</option></optgroup></select></label>
      <p>{{ place }}<span class="num">{{ stamp }}</span><b :class="state?.phase">{{ PHASES[state?.phase] }}<template v-if="state?.phase === 'damaged'"> <em class="num">{{ hazard?.pace }}×</em></template></b><a v-for="(s, k) in event?.sources || []" :key="s.url" :href="s.url" target="_blank" rel="noopener" :title="s.title" :aria-label="`来源 ${k + 1}：${s.title}`">{{ k + 1 }}</a></p>
    </div>
    <dl class="hazard"><div v-for="g in left" :key="g.label" :class="g.tone"><dt>{{ g.label }}</dt><dd class="num">{{ g.value }}<small>{{ g.unit }}</small></dd></div></dl>
    <dl class="net"><div v-for="g in right" :key="g.label" :class="g.tone"><dt>{{ g.label }}</dt><dd class="num">{{ g.value }}<small>{{ g.unit }}</small></dd></div></dl>
  </header>
</template>

<script setup>
import { computed } from "vue";
import { PHASES, fixed } from "../store.js";

const props = defineProps({ state: { type: Object, default: null }, event: { type: Object, default: null }, place: { type: String, default: "" }, source: { type: Object, default: null }, hazard: { type: Object, default: null }, catalog: { type: Object, default: () => ({}) }, current: { type: String, default: "" } });
defineEmits(["open"]);
const h = computed(() => props.state?.hazard || {});
const k = computed(() => props.state?.kpi || {});
const stamp = computed(() => {
  if (!props.hazard) return "";
  const [day, hour] = props.hazard.start.split(" ");
  const at = new Date(`${day}T${hour}:00Z`);
  at.setUTCSeconds(at.getUTCSeconds() + (h.value.event || 0));
  return at.toISOString().slice(0, 19).replace("T", " ");
});
const n = (v, d = 0) => (v === undefined || v === null ? "—" : Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }));
const left = computed(() => {
  const g = h.value;
  const depth = { label: "最大水深", value: n(g.depth, 1), unit: "m", tone: g.depth > 1 ? "hot" : "" };
  const streets = { label: "阻断道路", value: n(g.streets_km, 1), unit: "km", tone: g.streets_km > 1 ? "hot" : "" };
  const people = { label: "受困", value: n(g.trapped), unit: "人", tone: g.trapped > 0 ? "hot" : "" };
  const houses = { label: "进水楼栋", value: n(g.buildings), unit: "栋" };
  return {
    rainstorm: [{ label: "雨强", value: n(g.rain, 1), unit: "mm/h", tone: g.rain > 50 ? "hot" : "" }, depth, streets, houses, people],
    typhoon: [{ label: "风速", value: n(g.wind, 1), unit: "m/s", tone: g.wind > 24 ? "hot" : "" }, { label: "增水", value: n(g.surge, 2), unit: "m", tone: g.surge > 1.5 ? "hot" : "" }, { label: "雨强", value: n(g.rain, 1), unit: "mm/h" }, streets, houses],
    flood: [{ label: "淹没面积", value: n((g.area || 0) * 100), unit: "%", tone: g.area > 0.3 ? "hot" : "" }, depth, streets, houses, people],
    earthquake: [{ label: "震动", value: n((g.shaking || 0) * 100), unit: "%", tone: g.shaking > 0.2 ? "hot" : "" }, { label: "严重损毁", value: n(g.buildings), unit: "栋", tone: g.buildings ? "hot" : "" }, { label: "倒塌", value: n(g.collapsed), unit: "栋", tone: g.collapsed ? "hot" : "" }, streets, people],
    debris_flow: [{ label: "最大泥深", value: n(g.depth, 1), unit: "m", tone: g.depth > 1 ? "hot" : "" }, { label: "冲毁", value: n(g.collapsed), unit: "栋", tone: g.collapsed ? "hot" : "" }, streets, { label: "雨强", value: n(g.rain, 1), unit: "mm/h" }, people],
  }[props.hazard?.kind] || [];
});
const right = computed(() => {
  const down = (props.state?.devices || []).filter((d) => d.kind === "macro" && !d.powered).length;
  const all = (props.state?.devices || []).filter((d) => d.kind === "macro").length;
  return [
    { label: "宽带在线", value: fixed((k.value.coverage ?? 0) * 100, 1), unit: "%", tone: `lead ${k.value.coverage < 0.8 ? "bad" : "ok"}` },
    { label: "在线人数", value: n(k.value.served), unit: `/ ${n(k.value.users)}` },
    { label: "送达速率", value: n(k.value.throughput), unit: "Mbps" },
    { label: "往返时延", value: k.value.latency ? n(k.value.latency) : "—", unit: "ms" },
    { label: "基站退服", value: n(down), unit: `/ ${all}`, tone: down ? "hot" : "" },
  ];
});
</script>

<style scoped>
.strip { display: flex; align-items: center; gap: 26px; height: 66px; padding: 0 20px; background: linear-gradient(rgba(7, 11, 13, .8), rgba(7, 11, 13, .5) 70%, transparent); text-shadow: 0 1px 6px rgba(0, 0, 0, .55); }
.event { flex: none; } label { position: relative; display: inline-flex; align-items: center; gap: 9px; border-radius: 3px; } label b { font-size: 19px; font-weight: 700; line-height: 1.3; white-space: nowrap; } label svg { width: 12px; fill: none; stroke: var(--ink-2); stroke-width: 1.800; } label:hover svg { stroke: var(--ink-1); } label:focus-within { outline: 2px solid var(--azurite); outline-offset: 3px; } select { position: absolute; inset: 0; width: 100%; opacity: 0; cursor: pointer; }
p { display: flex; align-items: center; gap: 9px; margin: 2px 0 0; color: var(--ink-2); font-size: 13px; line-height: 1.3; } p > .num { min-width: 142px; margin-left: 4px; color: var(--ink-1); font-size: 16px; letter-spacing: .02em; }
p b { padding: 1px 8px 2px; border-radius: 3px; background: rgba(255, 255, 255, .12); color: var(--ink-1); font-size: 12px; } p b em { font-style: normal; } p b.damaged { background: #c23d29; color: #fff; } p b.deploying { background: #b07a24; color: #fff; } p b.recovery { background: #1f8a65; color: #fff; }
a { padding: 0 4px; color: var(--azurite); font-family: var(--figures); font-size: 13px; text-decoration: none; } a:hover { text-decoration: underline; }
dl { display: flex; gap: 22px; margin: 0; } .net { margin-left: auto; } dl div { min-width: 52px; }
dt { color: var(--ink-2); font-size: 12px; line-height: 1.25; } dd { margin: 0; font-size: 23px; font-weight: 600; line-height: 1.12; white-space: nowrap; } small { margin-left: 3px; color: var(--ink-2); font-size: 13px; font-weight: 500; }
.hot dd { color: #ffb48f; } .lead dd { font-size: 30px; line-height: .98; } .lead.ok dd { color: var(--malachite); } .lead.bad dd { color: var(--cinnabar); } .net div { text-align: right; }
@media (max-width: 1640px) { .strip { gap: 18px; } dl { gap: 15px; } dd { font-size: 20px; } .lead dd { font-size: 26px; } label b { font-size: 17px; } }
@media (max-width: 1360px) { .hazard div:nth-child(n + 4), .net div:nth-child(3) { display: none; } }
@media (max-width: 1000px) { .strip { height: auto; flex-wrap: wrap; gap: 8px 16px; padding: 8px 14px; } .net { margin-left: 0; } }
</style>
