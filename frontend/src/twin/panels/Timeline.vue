<template>
  <section class="line" aria-label="时间线">
    <div class="line__bar">
      <button type="button" class="main" @click="$emit('command', 'rehearse', {})">{{ rehearsing ? "从头推演" : "推演灾害" }}</button>
      <button type="button" :aria-pressed="paused" @click="$emit('command', 'pause', { on: !paused })">{{ paused ? "继续" : "暂停" }}</button>
      <div class="speed" role="group" aria-label="倍速"><button v-for="r in [1, 2, 4, 8]" :key="r" type="button" class="num" :class="{ on: rate === r }" :aria-pressed="rate === r" @click="$emit('command', 'rate', { value: r })">{{ r }}×</button></div>
      <p class="time"><b class="num">{{ clock(cursor ?? now) }}</b><button v-if="cursor !== null" type="button" @click="$emit('seek', null)">回到实时</button></p>
      <span class="gap"></span>
      <button type="button" :disabled="busy" @click="$emit('optimise')">{{ busy ? "寻优中" : "机位寻优" }}</button>
      <button type="button" :aria-expanded="tool === 'resilience'" @click="$emit('tool', 'resilience')">韧性体检</button>
      <label v-if="wettable">降雨<input type="range" min="0" max="202" :value="rain" @change="$emit('command', 'rain', { value: Number($event.target.value) })" /><output class="num">{{ Math.round(rain) }}</output></label>
    </div>
    <div class="line__plot">
      <canvas ref="canvas" :style="{ height: `${height}px` }" tabindex="0" role="slider" aria-label="拖动以回看" :aria-valuemin="Math.round(range[0])" :aria-valuemax="Math.round(now)" :aria-valuenow="Math.round(cursor ?? now)" :aria-valuetext="clock(cursor ?? now)" @pointerdown="grab" @pointermove="move" @pointerup="drop" @pointerleave="hint = null" @keydown="step"></canvas>
      <div v-if="hint" class="hint" :style="{ left: `${hint.x}px` }"><b class="num">{{ clock(hint.t) }}</b><template v-if="hint.text">{{ hint.text }}</template><template v-else-if="hint.row"><span v-for="l in [...LEVELS].reverse()" :key="l.key"><i :style="{ background: l.color }"></i>{{ l.label }} <span class="num">{{ hint.row[6 + l.key] }}</span></span></template></div>
    </div>
  </section>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { LEVELS } from "../scene3d.js";
import { PHASES, clock } from "../store.js";

const props = defineProps({ series: { type: Array, default: () => [] }, lanes: { type: Object, default: () => ({}) }, log: { type: Array, default: () => [] }, devices: { type: Array, default: () => [] }, now: { type: Number, default: 0 }, cursor: { type: Number, default: null }, paused: Boolean, rate: { type: Number, default: 1 }, rain: { type: Number, default: 0 }, kind: { type: String, default: "" }, phase: { type: String, default: "recovery" }, selected: { type: String, default: null }, busy: Boolean, tool: { type: String, default: null } });
const emit = defineEmits(["command", "seek", "optimise", "tool", "select"]);
const GUTTER = 62;
const TOP = 20;
const FLOW = 54;
const LANE = 14;
const IMPACT = { rainstorm: ["水深", "m"], typhoon: ["水深", "m"], flood: ["水深", "m"], earthquake: ["倒塌", "栋"], debris_flow: ["泥深", "m"] };
const canvas = ref(null);
const hint = ref(null);
const width = ref(1000);
const rehearsing = computed(() => props.phase !== "recovery");
const wettable = computed(() => ["rainstorm", "typhoon"].includes(props.kind));
const rows = computed(() => props.devices.filter((d) => d.kind !== "core"));
const height = computed(() => TOP + FLOW + 20 + rows.value.length * LANE + 6);
const range = computed(() => {
  const start = Math.max(props.series[0]?.[0] ?? 0, props.now - 900, 0);
  return [start, Math.max(props.now, start + 90)];
});
const xOf = (t) => GUTTER + ((t - range.value[0]) / (range.value[1] - range.value[0])) * (width.value - GUTTER - 18);
const tOf = (x) => range.value[0] + ((x - GUTTER) / (width.value - GUTTER - 18)) * (range.value[1] - range.value[0]);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const LOOK = { serving: ["#2fae82", 6], moving: ["#d0953c", 6], isolated: ["#ff705a", 6], off: ["#8c3a2f", 2], standby: ["#4a585e", 2] };

const draw = () => {
  const node = canvas.value;
  if (!node?.clientWidth) return;
  width.value = node.clientWidth;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const [w, h] = [node.clientWidth, height.value];
  if (node.width !== Math.round(w * ratio) || node.height !== Math.round(h * ratio)) Object.assign(node, { width: Math.round(w * ratio), height: Math.round(h * ratio) });
  const c = node.getContext("2d");
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  c.clearRect(0, 0, w, h);
  const [ink, soft] = [css("--ink-1"), css("--ink-2")];
  const font = '"Noto Sans SC","Microsoft YaHei",sans-serif';
  const figures = '"Barlow Semi Condensed","Noto Sans SC",sans-serif';
  const data = props.series.filter((r) => r[0] >= range.value[0] - 2 && r.length > 9);
  const base = TOP + FLOW;
  if (data.length > 1) {
    const total = data[0][6] + data[0][7] + data[0][8] + data[0][9] || 1;
    let floor = data.map(() => 0);
    [3, 2, 1, 0].forEach((level) => {
      const next = data.map((r, k) => floor[k] + r[6 + level] / total);
      c.beginPath();
      data.forEach((r, k) => c.lineTo(xOf(r[0]), base - next[k] * FLOW));
      for (let k = data.length - 1; k >= 0; k -= 1) c.lineTo(xOf(data[k][0]), base - floor[k] * FLOW);
      c.closePath();
      c.fillStyle = LEVELS[level].color;
      c.globalAlpha = level === 3 ? 0.42 : level === 0 ? 0.5 : 0.36;
      c.fill();
      c.globalAlpha = 1;
      floor = next;
    });
    // what the disaster does, on its own scale
    const impact = data.map((r) => r[11] || 0);
    const most = Math.max(...impact);
    if (most > 0.2) {
      const y = (v) => base - (v / most) * (FLOW - 8);
      c.beginPath();
      data.forEach((r, k) => c.lineTo(xOf(r[0]), y(impact[k])));
      c.strokeStyle = "#7fc8ff";
      c.lineWidth = 2;
      c.stroke();
      const [name, unit] = IMPACT[props.kind] || IMPACT.flood;
      c.fillStyle = "#9bd4ff";
      c.font = `600 12.5px ${figures}`;
      c.textAlign = "right";
      c.fillText(`${name} ${impact.at(-1).toFixed(unit === "m" ? 1 : 0)} ${unit}`, Math.min(xOf(data.at(-1)[0]) - 8, w - 24), Math.max(y(impact.at(-1)) - 6, TOP + 10));
    }
    // phases, written above the flow
    let from = 0;
    data.forEach((r, k) => {
      if (k && r[5] === data[k - 1][5] && k < data.length - 1) return;
      if (k) {
        const [a, b] = [xOf(data[from][0]), xOf(r[0])];
        c.strokeStyle = "rgba(214,232,232,.3)";
        c.lineWidth = 1;
        c.beginPath();
        c.moveTo(a + 0.5, 4);
        c.lineTo(a + 0.5, base);
        c.stroke();
        if (b - a > 34) {
          c.fillStyle = ink;
          c.font = `600 12px ${font}`;
          c.textAlign = "left";
          c.fillText(Object.values(PHASES)[data[from][5]], a + 6, 14);
        }
        from = k;
      }
    });
  } else {
    c.fillStyle = soft;
    c.font = `13px ${font}`;
    c.fillText("正在积累数据", GUTTER, TOP + 38);
  }
  for (const e of props.log) {
    if (!["bad", "good"].includes(e.level) || e.t < range.value[0]) continue;
    const x = xOf(e.t);
    c.fillStyle = e.level === "bad" ? css("--cinnabar") : css("--malachite");
    c.beginPath();
    c.moveTo(x, TOP - 9);
    c.lineTo(x + 3.5, TOP - 5);
    c.lineTo(x, TOP - 1);
    c.lineTo(x - 3.5, TOP - 5);
    c.fill();
  }
  c.textAlign = "right";
  c.fillStyle = soft;
  c.font = `12px ${font}`;
  c.fillText("在线", GUTTER - 10, TOP + 14);
  c.font = `500 13px ${figures}`;
  c.textAlign = "center";
  const span = range.value[1] - range.value[0];
  const tick = [10, 20, 30, 60, 120, 180, 300].find((s) => span / s <= w / 95) || 300;
  for (let t = Math.ceil(range.value[0] / tick) * tick; t <= range.value[1]; t += tick) {
    const x = xOf(t);
    c.fillStyle = "rgba(214,232,232,.3)";
    c.fillRect(x, base, 1, 4);
    c.fillStyle = soft;
    if (x > GUTTER + 6 && x < w - 24) c.fillText(clock(t), x, base + 16);
  }
  rows.value.forEach((d, k) => {
    const y = base + 22 + k * LANE + LANE / 2;
    const mine = d.id === props.selected;
    c.textAlign = "right";
    c.fillStyle = mine ? css("--azurite") : ink;
    c.font = `${mine ? 700 : 400} 11.5px ${font}`;
    c.fillText(d.name, GUTTER - 10, y + 4);
    const marks = props.lanes[d.id] || [];
    marks.forEach(([t, kind], i) => {
      const a = Math.max(xOf(t), GUTTER);
      const b = Math.min(xOf(marks[i + 1]?.[0] ?? props.now), w - 18);
      if (b <= GUTTER) return;
      const [tint, thick] = LOOK[kind] || LOOK.standby;
      c.fillStyle = tint;
      c.fillRect(a, y - thick / 2, Math.max(b - a, 1), thick);
    });
  });
  const at = xOf(props.cursor ?? props.now);
  c.fillStyle = props.cursor === null ? ink : css("--cinnabar");
  c.fillRect(at - 0.75, 6, 1.5, h - 24);
  c.beginPath();
  c.arc(at, 6, 4.5, 0, Math.PI * 2);
  c.fill();
};

let held = false;
const seek = (x) => emit("seek", Math.min(Math.max(tOf(x), range.value[0]), props.now));
const grab = (e) => {
  const y = e.offsetY - (TOP + FLOW + 22);
  if (y > 0 && e.offsetX < GUTTER) {
    const d = rows.value[Math.floor(y / LANE)];
    if (d) emit("select", d.id);
    return;
  }
  held = true;
  e.target.setPointerCapture(e.pointerId);
  seek(e.offsetX);
};
const move = (e) => {
  if (held) seek(e.offsetX);
  const t = tOf(e.offsetX);
  if (e.offsetX < GUTTER || t > props.now) { hint.value = null; return; }
  const event = e.offsetY < TOP + 4 ? props.log.filter((l) => ["bad", "good"].includes(l.level) && Math.abs(xOf(l.t) - e.offsetX) < 7).at(-1) : null;
  const row = props.series.length ? props.series.reduce((best, r) => (Math.abs(r[0] - t) < Math.abs(best[0] - t) ? r : best)) : null;
  hint.value = { x: Math.min(Math.max(e.offsetX, 150), width.value - 170), t: event ? event.t : t, text: event?.text, row: row?.length > 9 ? row : null };
};
const drop = () => { held = false; };
const step = (e) => {
  const jump = { ArrowLeft: -5, ArrowRight: 5, PageDown: -30, PageUp: 30 }[e.key];
  if (jump) emit("seek", (props.cursor ?? props.now) + jump);
  else if (e.key === "End" || e.key === "Escape") emit("seek", null);
  else if (e.key === "Home") emit("seek", range.value[0]);
  else return;
  e.preventDefault();
};
let observer = null;
let timer = 0;
watch(() => [props.cursor, props.selected], () => requestAnimationFrame(draw));
onMounted(() => { observer = new ResizeObserver(draw); observer.observe(canvas.value); timer = setInterval(draw, 250); document.fonts?.ready.then(draw); });
onBeforeUnmount(() => { observer?.disconnect(); clearInterval(timer); });
</script>

<style scoped>
.line { display: grid; grid-template-rows: auto minmax(0, 1fr); min-width: 0; min-height: 0; padding: 9px 14px 0; background: var(--glass); backdrop-filter: blur(14px) saturate(1.15); border: 1px solid var(--line-soft); border-radius: 4px; }
.line__bar { display: flex; align-items: center; gap: 6px; min-height: 30px; }
button { padding: 4px 11px; border: 1px solid var(--line); border-radius: 4px; background: rgba(255, 255, 255, .04); font-size: 13px; white-space: nowrap; } button:hover:not(:disabled) { border-color: var(--azurite); color: var(--azurite); } button:disabled { opacity: .5; } button[aria-expanded="true"], button[aria-pressed="true"] { border-color: var(--azurite); color: var(--azurite); }
.main { border-color: transparent; background: #c23d29; color: #fff; font-weight: 700; } .main:hover:not(:disabled) { background: #d84f39; border-color: transparent; color: #fff; }
.speed { display: flex; } .speed button { margin-left: -1px; padding: 4px 8px; border-radius: 0; font-size: 14px; } .speed button:first-child { border-radius: 4px 0 0 4px; } .speed button:last-child { border-radius: 0 4px 4px 0; } .speed .on { position: relative; border-color: var(--azurite); background: var(--accent-soft); color: var(--azurite); }
p { margin: 0; } .time { display: flex; align-items: center; gap: 8px; margin-left: 6px; } .time b { min-width: 48px; font-size: 20px; font-weight: 600; line-height: 1; } .time button { border-color: var(--cinnabar); color: var(--cinnabar); }
.gap { flex: 1; }
label { display: flex; align-items: center; gap: 7px; margin-left: 6px; font-size: 13px; white-space: nowrap; } input { width: 92px; accent-color: var(--azurite); } output { min-width: 26px; font-size: 15px; }
.line__plot { position: relative; min-height: 0; margin-top: 4px; overflow: hidden auto; } canvas { display: block; width: 100%; cursor: ew-resize; touch-action: none; }
.hint { position: absolute; top: 26px; z-index: 2; display: flex; gap: 10px; padding: 4px 10px; transform: translateX(-50%); background: #05090b; border: 1px solid var(--line); border-radius: 4px; font-size: 12.500px; white-space: nowrap; pointer-events: none; } .hint i { display: inline-block; width: 7px; height: 7px; margin-right: 4px; border-radius: 50%; }
@media (max-width: 1700px) { .line__bar { gap: 4px; } button { padding: 4px 8px; font-size: 12.500px; } input { width: 60px; } }
</style>
