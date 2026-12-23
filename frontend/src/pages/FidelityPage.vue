<template>
  <FidelityRecord v-if="record" @close="record = false" />
  <section v-else class="show" aria-label="仿真验证">
    <canvas ref="stage" class="show__stage" aria-label="重庆 9 平方公里 5G 信号强度的三维地形，可拖动切面对比实测与仿真"></canvas>
    <div v-show="!error" class="sides" aria-hidden="true"><b ref="left" class="real">实测</b><b ref="right" class="sim">仿真</b></div>

    <header class="top">
      <div><h1>虚实对照</h1><p>{{ count }} 条外场实测</p></div>
      <dl v-if="summary">
        <div><dt>5G 覆盖误差</dt><dd class="num">{{ scene?.coverage.rmse.toFixed(1) }}<small>dB</small></dd></div>
        <div><dt>5G 时延中位误差</dt><dd class="num">{{ gap("cellular_latency_jutland") }}<small>%</small></dd></div>
        <div><dt>卫星时延中位误差</dt><dd class="num">{{ gap("satellite_latency_jutland") }}<small>%</small></dd></div>
        <div><dt>真实协议栈吻合</dt><dd class="num">{{ blind.filter((r) => r.passed).length }}<small>/ {{ blind.length }} 条链路</small></dd></div>
      </dl>
      <button type="button" class="all" @click="record = true">全部 {{ tests.length }} 项比对<span class="num">{{ tests.filter((t) => t.passed).length }} 项合格</span></button>
    </header>

    <div class="field"><b>重庆山城 5G 实地勘测</b><span class="num">{{ scene?.coverage.count.toLocaleString("en-US") }}</span> 个网格，每格 30 米
      <div role="group" aria-label="显示方式"><button type="button" :class="{ on: !error }" @click="mode(false)">虚实切面</button><button type="button" :class="{ on: error }" @click="mode(true)">逐格误差</button></div>
      <i class="scale" :class="{ error }"></i><p class="num"><span>{{ error ? "0 dB" : "−125" }}</span><span>{{ error ? "16 dB" : "−53 dBm" }}</span></p>
    </div>

    <aside class="right">
      <section><h2>真实 Linux 内核对跑</h2>
        <ul v-if="blind.length" class="race"><li v-for="(r, k) in blind" :key="r.key"><span>{{ r.label }}</span><em class="num">{{ rateText(r.kernel.goodput) }}</em><div :style="{ '--d': `${k * 0.18}s` }"><i class="real" :style="{ width: `${share(r.kernel.goodput)}%` }"></i><i class="sim" :style="{ width: `${share(r.engine.goodput)}%` }"></i></div></li></ul>
        <p class="key"><i class="real"></i>内核实际收发<i class="sim"></i>引擎预测</p></section>
      <section><h2>现场连真网</h2>
        <div class="live"><svg viewBox="0 0 120 120" aria-hidden="true"><circle cx="60" cy="60" r="52" /><circle cx="60" cy="60" r="52" class="arc" :class="{ busy }" :stroke-dasharray="`${busy ? 90 : match * 3.267} 327`" /><text x="60" y="58" text-anchor="middle">{{ busy ? "…" : match.toFixed(0) }}</text><text x="60" y="78" text-anchor="middle" class="unit">{{ busy ? "测量中" : "时延吻合 %" }}</text></svg>
          <div><p v-for="r in live?.rows || []" :key="r.key"><b>{{ r.label.split("，")[0] }}</b><span class="num">真 {{ r.real.rtt_p50 }} ms</span><span class="num">仿 {{ r.twin.rtt_p50 }} ms</span></p><button type="button" :disabled="busy" @click="measure">{{ busy ? "约一分钟" : "现在实测" }}</button></div></div>
        <p v-if="trouble" class="bad">{{ trouble }}</p></section>
    </aside>

    <footer class="drive">
      <div v-for="(d, k) in scene?.drives || []" :key="d.link"><h2>{{ d.label }}<span>丹麦高速行车 {{ d.minutes }} 分钟</span><em class="num">{{ (d.inside * 100).toFixed(1) }}%</em><small>实测落在仿真 90% 区间内</small></h2><canvas :ref="(n) => { scopes[k] = n; }" role="img" :aria-label="`${d.label} 往返时延：${(d.inside * 100).toFixed(1)}% 的实测落在仿真 90% 区间内`"></canvas></div>
    </footer>
    <p v-if="failure" class="fail" role="alert">{{ failure }}</p>
  </section>
</template>

<script setup>
import { computed, nextTick, onActivated, onBeforeUnmount, onDeactivated, onMounted, ref, shallowRef, watch } from "vue";
import { decodeUint8 } from "../twin/geo.js";
import { rateText } from "../twin/store.js";
import { Survey } from "../twin/render/survey.js";
import { rescueApiBase } from "../utils/runtimeEndpoints";
import FidelityRecord from "./FidelityRecord.vue";

const stage = ref(null);
const left = ref(null);
const right = ref(null);
const scopes = [];
const record = ref(false);
const error = ref(false);
const summary = shallowRef(null);
const scene = shallowRef(null);
const live = shallowRef(null);
const busy = ref(false);
const trouble = ref("");
const failure = ref("");
let view = null;
let observer = null;
let timer = 0;
let loop = 0;
let feeds = [];

const tests = computed(() => summary.value?.results.field?.tests || []);
const count = computed(() => tests.value.reduce((sum, t) => sum + t.n, 0).toLocaleString("en-US"));
const blind = computed(() => summary.value?.results.stack?.blind?.rows || []);
const gap = (key) => Math.abs(tests.value.find((t) => t.key === key)?.metrics.p50_percent ?? 0).toFixed(1);
const most = computed(() => Math.max(...blind.value.map((r) => Math.max(r.kernel.goodput, r.engine.goodput)), 1));
const share = (v) => Math.sqrt(v / most.value) * 100;
const match = computed(() => { const rows = live.value?.rows || []; return rows.length ? 100 - rows.reduce((s, r) => s + Math.abs(r.metrics.rtt_p50_percent), 0) / rows.length : 0; });
const floats = (text) => new Float32Array(decodeUint8(text).buffer);
const mode = (on) => { error.value = on; view?.setMode(on); };

// -- the drive, played back at 40 times its speed ------------------------------------
const [REAL, SIM] = ["#ff9d4d", "#46b4ee"];
const draw = (now) => {
  loop = requestAnimationFrame(draw);
  feeds.forEach((f, k) => {
    const node = scopes[k];
    if (!node?.clientWidth) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const [w, h] = [node.clientWidth, node.clientHeight];
    if (node.width !== Math.round(w * ratio)) Object.assign(node, { width: Math.round(w * ratio), height: Math.round(h * ratio) });
    const c = node.getContext("2d");
    c.setTransform(ratio, 0, 0, ratio, 0, 0);
    c.clearRect(0, 0, w, h);
    const { d, t, value } = f;
    const side = 92;
    const plot = w - side - 12;
    const span = 240;
    const y = (v) => h - 5 - ((Math.min(v, d.range[1]) - d.range[0]) / (d.range[1] - d.range[0])) * (h - 10);
    const head = (((now / 1000) * 40) % (t.at(-1) - t[0])) + t[0];
    const [low, mid, high] = d.band.map(y);
    c.fillStyle = "rgba(70,180,238,.16)";
    c.fillRect(0, high, plot, low - high);
    c.strokeStyle = SIM;
    c.lineWidth = 1.5;
    c.beginPath(); c.moveTo(0, mid); c.lineTo(plot, mid); c.stroke();
    let from = 0;
    let to = t.length;
    while (from < to) { const m = (from + to) >> 1; if (t[m] < head - span) from = m + 1; else to = m; }
    for (let i = from; i < t.length && t[i] <= head; i += 1) {
      const x = ((t[i] - head + span) / span) * plot;
      const fresh = Math.max(0, 1 - (head - t[i]) / 10);
      c.globalAlpha = Math.min(1, 0.6 + 0.4 * fresh + 0.2 * (x / plot));
      c.fillStyle = fresh > 0.3 ? "#ffe3c4" : REAL;
      const r = 1.6 + fresh * 1.8;
      c.fillRect(x - r, y(value[i]) - r, r * 2, r * 2);
    }
    c.globalAlpha = 1;
    // both distributions back to back
    const peak = Math.max(...d.law, ...d.seen);
    const axis = plot + 12 + side / 2;
    const step = (h - 10) / d.law.length;
    d.law.forEach((v, i) => {
      const top = h - 5 - (i + 1) * step;
      c.fillStyle = REAL;
      c.fillRect(axis - 1 - (d.seen[i] / peak) * (side / 2 - 2), top, (d.seen[i] / peak) * (side / 2 - 2), Math.max(step - 0.6, 1));
      c.fillStyle = SIM;
      c.fillRect(axis + 1, top, (v / peak) * (side / 2 - 2), Math.max(step - 0.6, 1));
    });
    c.fillStyle = "rgba(237,243,241,.75)";
    c.font = '13px "Barlow Semi Condensed", sans-serif';
    c.fillText(`${d.band[1].toFixed(0)} ms`, 5, mid - 5);
  });
};

const fit = () => { if (view && stage.value) view.resize(stage.value.clientWidth, stage.value.clientHeight, stage.value.clientWidth > 1200 ? 190 : 0); };
const build = async () => {
  await nextTick();
  if (view || record.value || !scene.value || !stage.value) return;
  view = new Survey(stage.value, { count: scene.value.coverage.count, cells: floats(scene.value.coverage.cells) }, (a, b) => {
    [[left.value, a], [right.value, b]].forEach(([n, p]) => { if (n) n.style.transform = `translate(${p.x.toFixed(1)}px, ${p.y.toFixed(1)}px) translate(-50%, -100%)`; });
  });
  fit();
  view.setMode(error.value);
  view.start();
  observer = new ResizeObserver(fit);
  observer.observe(stage.value);
  cancelAnimationFrame(loop);
  loop = requestAnimationFrame(draw);
};
const rest = () => { cancelAnimationFrame(loop); observer?.disconnect(); view?.dispose(); view = null; };
watch(record, (on) => { if (on) rest(); else build(); }, { flush: "pre" });

const poll = async () => {
  const status = await (await fetch(`${rescueApiBase}/fidelity/live`)).json();
  busy.value = status.running;
  live.value = status.result;
  if (status.error) trouble.value = `实测未完成：${status.error}`;
  if (status.running) timer = setTimeout(poll, 3000);
};
const measure = async () => {
  trouble.value = "";
  busy.value = true;
  const reply = await fetch(`${rescueApiBase}/fidelity/live`, { method: "POST" });
  if (!reply.ok) { trouble.value = (await reply.json()).detail || "实测启动失败"; busy.value = false; return; }
  timer = setTimeout(poll, 3000);
};
onMounted(async () => {
  try {
    const [a, b] = await Promise.all(["summary", "showcase"].map(async (n) => { const r = await fetch(`${rescueApiBase}/fidelity/${n}`); if (!r.ok) throw new Error(String(r.status)); return r.json(); }));
    summary.value = a;
    scene.value = b;
    feeds = b.drives.map((d) => ({ d, t: floats(d.t), value: floats(d.value) }));
    live.value = a.results.live;
    await build();
    poll();
  } catch (e) {
    failure.value = `验证数据读取失败（${e.message}），请确认后端已启动`;
  }
});
onActivated(build);
onDeactivated(rest);
onBeforeUnmount(() => { rest(); clearTimeout(timer); });
</script>

<style scoped>
.show { --real: #ff9d4d; --sim: #46b4ee; position: absolute; inset: 0; overflow: hidden; background: #04080b; }
.show::after { content: ""; position: absolute; inset: 0 0 0 auto; width: 560px; background: linear-gradient(90deg, transparent, rgba(4, 8, 11, .9) 42%); pointer-events: none; } .right, .top, .drive, .field { z-index: 1; }
.show__stage { position: absolute; inset: 0; width: 100%; height: 100%; touch-action: none; }
.sides b { position: absolute; left: 0; top: 0; padding: 3px 14px 4px; background: rgba(4, 8, 11, .72); font-size: 17px; letter-spacing: .1em; pointer-events: none; } .sides .real { border-bottom: 2px solid var(--real); } .sides .sim { border-bottom: 2px solid var(--sim); }
.top { position: absolute; inset: 0 0 auto; display: flex; align-items: flex-start; gap: 54px; padding: 24px 32px 60px; background: linear-gradient(rgba(4, 8, 11, .92), transparent); pointer-events: none; } .top button { pointer-events: auto; }
h1 { margin: 0; font-size: 34px; font-weight: 700; line-height: 1.1; letter-spacing: .06em; } .top p { margin: 6px 0 0; color: var(--ink-2); font-size: 15px; }
dl { display: flex; gap: 46px; margin: 0; } dt { color: var(--ink-2); font-size: 14px; } dd { margin: 0; font-size: 46px; font-weight: 600; line-height: 1; white-space: nowrap; } small { margin-left: 5px; color: var(--ink-2); font-size: 17px; font-weight: 500; }
.all { margin-left: auto; padding: 9px 18px; border: 1px solid var(--line); border-radius: 4px; background: rgba(4, 8, 11, .6); font-size: 15px; } .all span { margin-left: 12px; color: var(--ink-2); font-size: 15px; } .all:hover { border-color: var(--sim); color: var(--sim); }
.field { position: absolute; left: 32px; top: 150px; color: var(--ink-2); font-size: 14px; } .field > b { display: block; color: var(--ink-1); font-size: 17px; } .field > .num { color: var(--ink-1); font-size: 17px; } .field div { display: flex; margin: 14px 0; } .field button { margin-right: -1px; padding: 6px 15px; border: 1px solid var(--line); background: rgba(4, 8, 11, .6); color: var(--ink-2); font-size: 14px; } .field .on { background: rgba(70, 180, 238, .2); color: var(--ink-1); }
.scale { display: block; width: 210px; height: 5px; background: linear-gradient(90deg, #0a1c44, #0c5f9c, #17b3b8, #b4f08c, #ffd27a); } .scale.error { background: linear-gradient(90deg, #12826f 18%, #ff5a2c); } .field p { display: flex; justify-content: space-between; width: 210px; margin: 3px 0 0; font-size: 14px; }
.right { position: absolute; right: 0; top: 118px; bottom: 236px; display: flex; flex-direction: column; gap: 26px; width: 372px; padding: 0 32px 0 0; overflow: hidden auto; scrollbar-width: none; } h2 { margin: 0 0 12px; font-size: 17px; }
.race { display: grid; gap: 9px; margin: 0; padding: 0; list-style: none; } .race li { display: grid; grid-template-columns: 1fr auto; font-size: 14px; } em { font-style: normal; } .race em { font-size: 15px; } .race div { grid-column: 1 / -1; margin-top: 4px; } .race i { display: block; height: 4px; margin-bottom: 2px; animation: run 1.400s cubic-bezier(.2, .7, .2, 1) var(--d) backwards; } i.real { background: var(--real); } i.sim { background: var(--sim); } @keyframes run { from { width: 0; } }
.key { display: flex; align-items: center; gap: 7px; margin: 12px 0 0; color: var(--ink-2); font-size: 13px; } .key i { width: 16px; height: 4px; } .key .sim { margin-left: 14px; }
.live { display: flex; align-items: center; gap: 22px; } .live svg { flex: none; width: 128px; } .live circle { fill: none; stroke: rgba(214, 232, 232, .12); stroke-width: 6; } .live .arc { stroke: var(--malachite); transform: rotate(-90deg); transform-origin: 60px 60px; transition: stroke-dasharray 1s; } .live .busy { stroke: var(--sim); animation: spin 1.200s linear infinite; } @keyframes spin { to { transform: rotate(270deg); } } .live text { fill: var(--ink-1); font: 600 34px var(--figures); } .live .unit { fill: var(--ink-2); font: 500 12px var(--figures); }
.live p { display: flex; gap: 12px; margin: 0 0 6px; font-size: 14px; white-space: nowrap; } .live p b { width: 30px; } .live button { margin-top: 6px; padding: 8px 20px; border: 0; border-radius: 4px; background: var(--sim); color: #04202f; font-size: 15px; font-weight: 700; } .live button:disabled { background: var(--paper-3); color: var(--ink-2); } .bad { color: var(--cinnabar); font-size: 13px; }
.drive { position: absolute; inset: auto 0 0; display: grid; grid-template-columns: 1fr 1fr; gap: 40px; padding: 60px 32px 22px; background: linear-gradient(transparent, rgba(4, 8, 11, .94) 34%); pointer-events: none; } .drive h2 { display: flex; align-items: baseline; gap: 12px; margin-bottom: 8px; } .drive h2 span { color: var(--ink-2); font-size: 14px; font-weight: 400; } .drive em { margin-left: auto; color: var(--malachite); font-size: 28px; line-height: 1; } .drive small { font-size: 14px; font-weight: 400; } .drive canvas { display: block; width: 100%; height: 118px; }
.fail { position: absolute; inset: 0; display: grid; place-content: center; font-size: 16px; }
@media (max-width: 1500px) { .top { gap: 30px; } dl { gap: 26px; } dd { font-size: 34px; } .right { width: 310px; } }
@media (max-width: 1100px) { .show { overflow: auto; } .right, .drive { position: relative; inset: auto; top: 640px; width: auto; padding: 20px; } .top { flex-wrap: wrap; } }
</style>
