<template>
  <figure class="rose">
    <svg viewBox="-176 -128 352 256" role="group" :aria-label="`${name} 的链路玫瑰图，方位和距离按实际绘制`">
      <circle v-for="r in rings" :key="r.r" :r="r.r" class="ring" /><text v-for="r in rings" :key="`t${r.r}`" class="ring-text num" :x="r.r * 0.71 + 2" :y="r.r * 0.71 + 12">{{ r.label }}</text>
      <path v-for="p in petals" :key="p.key" :d="p.d" class="petal"><title>{{ p.title }}</title></path>
      <text v-for="c in COMPASS" :key="c.text" class="compass" :x="c.x" :y="c.y">{{ c.text }}</text>
      <path v-if="heading !== null" class="nose" d="M0-13 5 4 0 1-5 4z" :transform="`rotate(${heading})`" />
      <circle v-else r="5" class="nose" />
      <g v-for="s in spokes" :key="s.key" class="spoke" :class="{ on: s.key === active, way: s.way, lost: !s.up }" tabindex="0" role="button" :aria-label="`${s.name}，${s.note}`" :aria-pressed="s.key === active" @click="$emit('pick', s.key)" @keydown.enter="$emit('pick', s.key)" @keydown.space.prevent="$emit('pick', s.key)">
        <line x1="0" y1="0" :x2="s.x" :y2="s.y" class="hit" /><line :x1="s.sx" :y1="s.sy" :x2="s.x" :y2="s.y" class="line" :stroke-width="s.width" :stroke-dasharray="s.los ? undefined : '5 4'" />
        <path v-if="Math.abs(s.ty - s.y - 4.5) > 9" class="lead" :d="`M${s.x} ${s.y}L${s.tx + (s.anchor === 'start' ? -4 : 4)} ${s.ty - 4}`" /><circle :cx="s.x" :cy="s.y" :r="s.key === active ? 7 : 5" class="end" /><text :x="s.tx" :y="s.ty" :text-anchor="s.anchor">{{ s.name }}</text><title>{{ s.name }}，{{ s.note }}</title>
      </g>
    </svg>
    <figcaption><span><i class="petal-key"></i>各方向接入人数</span><span><i class="solid"></i>通视</span><span><i class="dash"></i>遮挡</span></figcaption>
  </figure>
</template>

<script setup>
import { computed } from "vue";
import { distanceText } from "../store.js";

const props = defineProps({ name: { type: String, default: "" }, device: { type: Object, required: true }, links: { type: Array, default: () => [] }, devices: { type: Array, default: () => [] }, crowd: { type: Object, default: null }, size: { type: Number, default: 3000 }, active: { type: String, default: "" }, nameOf: { type: Function, required: true } });
defineEmits(["pick"]);
const R = 100;
const COMPASS = [{ text: "北", x: 0, y: -R - 9 }, { text: "东", x: R + 14, y: 6 }, { text: "南", x: 0, y: R + 21 }, { text: "西", x: -R - 14, y: 6 }];
const heading = computed(() => (props.device.kind === "uav" || props.device.kind === "vehicle" ? props.device.heading : null));
const reach = computed(() => {
  const far = Math.max(400, ...props.links.filter((l) => !["geo", "leo"].includes(l.type)).map((l) => l.distance));
  return [500, 1000, 1500, 2000, 3000, 4000, 6000, 8000].find((v) => v >= far) || far;
});
const rings = computed(() => [0.5, 1].map((s) => ({ r: R * s, label: distanceText(reach.value * s) })));

const spokes = computed(() => {
  const at = Object.fromEntries(props.devices.map((d) => [d.id, d]));
  // the hub hears everybody: show what it actually uses, plus whatever is being inspected
  const busy = props.links.filter((l) => l.on_path || l.utilisation > 0 || `${l.peer}|${l.type}` === props.active);
  const chosen = props.links.length > 9 && busy.length ? busy.slice(0, 8) : props.links.slice(0, 8);
  const rows = chosen.map((l) => {
    const p = at[l.peer];
    if (!p) return null;
    const sky = l.type === "geo" || l.type === "leo";
    const angle = Math.atan2(p.x - props.device.x, p.y - props.device.y) + (sky ? 0.16 : 0);
    const r = sky ? R + 2 : Math.max(24, Math.min(1, l.distance / reach.value) * R);
    const [x, y] = [Math.sin(angle) * r, -Math.cos(angle) * r];
    const right = x >= 0;
    return { key: `${l.peer}|${l.type}`, name: sky ? (l.type === "geo" ? "静止卫星" : "低轨卫星") : props.nameOf(l.peer), x, y, sx: Math.sin(angle) * 13, sy: -Math.cos(angle) * 13, tx: x + (right ? 10 : -10), ty: y + 4.5, anchor: right ? "start" : "end",
      width: l.up ? Math.min(Math.max(l.snr / 11, 1.2), 5) : 1, los: l.los, way: l.on_path, up: l.up, note: `${distanceText(l.distance)}，信噪比 ${l.snr} dB${l.los ? "" : "，被遮挡"}` };
  }).filter(Boolean);
  // names on each side are stacked by height with a fixed gap, so none covers another
  for (const side of ["start", "end"]) {
    const column = rows.filter((r) => r.anchor === side).sort((a, b) => a.ty - b.ty);
    column.forEach((r, k) => { if (k) r.ty = Math.max(r.ty, column[k - 1].ty + 18); });
    const over = column.length ? column.at(-1).ty - 122 : 0;
    if (over > 0) for (let k = column.length - 1; k >= 0; k -= 1) column[k].ty = Math.min(column[k].ty, 122 - (column.length - 1 - k) * 18);
    column.forEach((r) => { if (Math.abs(r.ty - r.y - 4.5) > 9) r.tx = side === "start" ? Math.max(r.tx, 72) : Math.min(r.tx, -72); });
  }
  return rows;
});

const petals = computed(() => {
  const c = props.crowd;
  const index = c?.stations.indexOf(props.device.id) ?? -1;
  if (index < 0) return [];
  const bins = new Array(24).fill(0);
  for (let k = 0; k < c.n; k += 1) {
    if (c.serving[k] !== index) continue;
    const a = Math.atan2((c.xy[k * 2] / 65535) * props.size - props.device.x, (c.xy[k * 2 + 1] / 65535) * props.size - props.device.y);
    bins[Math.floor(((a + Math.PI * 2) % (Math.PI * 2)) / (Math.PI / 12)) % 24] += 1;
  }
  const top = Math.max(...bins, 6);
  return bins.map((n, k) => {
    if (!n) return null;
    const r = 14 + Math.sqrt(n / top) * (R - 26);
    const [a, b] = [(k * Math.PI) / 12 + 0.03, ((k + 1) * Math.PI) / 12 - 0.03];
    const p = (t, q) => `${(Math.sin(t) * q).toFixed(1)} ${(-Math.cos(t) * q).toFixed(1)}`;
    return { key: k, d: `M${p(a, 13)} L${p(a, r)} A${r.toFixed(1)} ${r.toFixed(1)} 0 0 1 ${p(b, r)} L${p(b, 13)}Z`, title: `${n} 人` };
  }).filter(Boolean);
});
</script>

<style scoped>
.rose { display: grid; grid-template-rows: minmax(0, 1fr) auto; min-height: 0; margin: 0; } svg { display: block; width: 100%; height: 100%; min-height: 0; overflow: visible; }
.ring { fill: none; stroke: var(--line); } .ring-text { fill: var(--ink-3); font-size: 13px; }
.compass { fill: var(--ink-2); font-size: 15px; font-weight: 700; text-anchor: middle; }
.petal { fill: var(--malachite-fill); fill-opacity: .3; }
.nose { fill: var(--cinnabar); }
.spoke { cursor: pointer; outline: none; } .spoke .hit { stroke: transparent; stroke-width: 14; } .spoke .line { stroke: var(--azurite); stroke-linecap: round; } .spoke .end { fill: var(--paper-1); stroke: var(--azurite); stroke-width: 2.500; }
.spoke text { fill: var(--ink-1); font-size: 15px; font-weight: 600; paint-order: stroke; stroke: var(--paper-1); stroke-width: 3.500px; stroke-linejoin: round; }
.lead { fill: none; stroke: var(--ink-3); stroke-width: .8; } .spoke.way .line { stroke: var(--malachite); } .spoke.way .end { stroke: var(--malachite); fill: var(--malachite); } .spoke.lost { opacity: .45; }
.spoke:hover .end, .spoke:focus-visible .end { fill: var(--accent-soft); } .spoke.on .line { stroke: var(--cinnabar); } .spoke.on .end { stroke: var(--cinnabar); fill: var(--cinnabar); } .spoke.on text { fill: var(--cinnabar); }
figcaption { display: flex; justify-content: center; gap: 14px; padding: 2px 0 8px; white-space: nowrap; color: var(--ink-2); font-size: 12px; } figcaption span { display: inline-flex; align-items: center; gap: 6px; }
.petal-key { width: 11px; height: 11px; border-radius: 2px; background: var(--malachite-fill); opacity: .45; } .solid, .dash { width: 20px; border-top: 2px solid var(--azurite); } .dash { border-top-style: dashed; }
</style>
