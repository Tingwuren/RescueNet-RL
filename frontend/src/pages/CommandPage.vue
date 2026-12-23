<template>
  <section class="command" :class="{ boarded, looking: cursor !== null }" aria-label="指挥态势">
    <canvas ref="canvas" tabindex="0" aria-label="灾区三维场景。拖动旋转，滚轮缩放，点击设备查看，按住可移动的设备拖动调整位置，点击地面探测信号"></canvas>
    <div ref="labels" class="labels" aria-hidden="true">
      <span v-for="mark in landmarks" :key="mark.name" class="place" :data-place="mark.name">{{ mark.name }}</span>
      <span v-for="d in tags" :key="d.id" class="tag" :class="[d.tone, { on: d.id === selected }]" :data-device="d.id">{{ d.name }}<em v-if="d.note" class="num">{{ d.note }}</em></span>
    </div>

    <template v-if="!boarded && scene">
      <Gauges class="command__top" :state="state" :event="scene.scene.event" :place="scene.scene.place" :source="scene.source" :hazard="scene.hazard" :catalog="catalog" :current="current" @open="open" />
      <aside class="side">
        <Fleet :devices="state?.devices" :selected="selected" @select="pick" />
        <Inspector v-if="shown" :device="shown" :focus="focus" :link="link" :profile="profile" :name-of="nameOf" @command="run" @board="board" @pick="(key) => { link = key; }" />
      </aside>
      <footer class="deck">
        <Feeds ref="feeds" :devices="state?.devices" :selected="selected" :count="feedCount" @board="enter" />
        <Timeline class="deck__line" :series="series" :lanes="lanes" :log="log" :devices="state?.devices" :now="now" :cursor="cursor" :paused="state?.paused" :rate="state?.rate" :rain="state?.rain" :kind="scene.hazard.kind" :phase="state?.phase" :selected="selected" :busy="busy" :tool="tool" @command="run" @seek="seek" @optimise="optimise" @tool="examine" @select="pick" />
      </footer>
      <ol class="news" aria-live="polite"><li v-for="e in log.slice(-3)" :key="e.seq" :class="e.level"><span class="num">{{ clock(e.t) }}</span>{{ e.text }}</li></ol>
      <div class="views" role="group" aria-label="视图">
        <button type="button" @click="world?.home(true)">全景</button><button type="button" @click="world?.top()">俯视</button>
        <button v-for="l in LAYERS" :key="l.key" type="button" :class="{ on: layers[l.key] }" :aria-pressed="layers[l.key]" @click="toggle(l.key)">{{ l.label }}</button>
        <p v-if="layers.people" class="legend"><span v-for="l in LEVELS" :key="l.key"><i :style="{ background: l.color }"></i>{{ l.label }}</span></p>
      </div>
    </template>

    <!-- drag preview -->
    <div v-if="drag" class="float drag" :class="{ bad: drag.answer?.blocked || drag.answer?.connected === false }" :style="floatAt(drag)">
      <template v-if="drag.answer"><p v-if="drag.answer.blocked">被水淹没，地面设备到不了</p><template v-else><p class="delta num"><b class="up">+{{ drag.answer.gain }}</b><b class="down">−{{ drag.answer.loss }}</b><span>人</span></p><p>{{ drag.answer.connected ? `经 ${drag.answer.uplink || "卫星"} 回传` : "够不到任何中继，会失去回传" }}</p></template></template><p v-else>正在估算</p>
    </div>

    <!-- signal probe -->
    <div v-if="probe" class="float probe" :style="floatAt(probe)" role="dialog" aria-label="此处信号">
      <header><b :class="probe.usable ? 'good' : 'bad'">{{ probe.usable ? "此处能上网" : probe.water ? "水面" : "此处没有可用信号" }}</b><button type="button" aria-label="关闭" @click="closeProbe">×</button></header>
      <ul v-if="probe.heard?.length"><li v-for="h in probe.heard.slice(0, 3)" :key="h.id"><span>{{ h.name }}</span><s><u :style="{ width: `${Math.min(100, Math.max(3, (h.rsrp + 130) * 1.5))}%` }" :class="{ weak: h.rsrp <= probe.limit }"></u></s><em class="num">{{ h.rsrp }} dBm</em></li></ul>
      <p>在此增派</p><div><button v-for="(kind, id) in kinds" :key="id" type="button" :title="kind.label" @click="deploy(id)">{{ CALL[id] }}</button></div>
    </div>

    <!-- N-1 check -->
    <div v-if="tool === 'resilience'" class="float check" role="dialog" aria-label="韧性体检">
      <header><b>任意一台失效会怎样</b><button type="button" aria-label="关闭" @click="tool = null">×</button></header>
      <p v-if="!report">正在逐台推演</p>
      <template v-else><p>{{ verdict }}</p>
        <ol><li v-for="item in report.items.slice(0, 8)" :key="item.id"><button type="button" @click="pick(item.id)"><b>{{ item.name }}</b><s><u :style="{ width: `${(item.lost / Math.max(report.items[0].lost, 1)) * 100}%` }"></u></s><em class="num">−{{ item.lost }} 人</em><span v-if="item.rescuers">含救援 {{ item.rescuers }} 人</span><span v-else-if="item.stranded.length">连带 {{ item.stranded.join("、") }}</span></button></li></ol></template>
    </div>

    <!-- on board -->
    <div v-if="boarded" class="hud">
      <div class="hud__tape" aria-hidden="true"><span v-for="t in tape" :key="t.deg" class="num" :style="{ left: `${50 + t.off}%` }" :class="{ major: t.name }">{{ t.name || t.deg }}</span></div>
      <p class="hud__name"><b>{{ device?.name }}</b>{{ device?.label }}</p>
      <dl class="hud__left"><div><dt>离地</dt><dd class="num">{{ Math.round(device?.agl || 0) }}<small>m</small></dd></div><div><dt>速度</dt><dd class="num">{{ fixed(device?.speed, 0) }}<small>m/s</small></dd></div><div v-if="device?.kind === 'uav'"><dt>电量</dt><dd class="num">{{ Math.round(device?.battery || 0) }}<small>%</small></dd></div></dl>
      <dl class="hud__right"><div><dt>接入</dt><dd class="num">{{ device?.users ?? 0 }}<small>人</small></dd></div><div><dt>回传余量</dt><dd class="num">{{ rateText(video?.available) }}</dd></div><div><dt>往返</dt><dd class="num">{{ fixed(device?.rtt, 0) }}<small>ms</small></dd></div></dl>
      <svg class="hud__sight" viewBox="0 0 120 120" aria-hidden="true"><path d="M60 38v14M60 68v14M38 60h14M68 60h14" /><circle cx="60" cy="60" r="2" /></svg>
      <p class="hud__feed" :class="{ bad: !video?.fps }">{{ video?.fps ? `图传 ${video.profile}　${fixed(video.fps, 0)} fps　丢包 ${percent(video.loss, 2)}` : "回传带宽不足，图传中断" }}</p>
      <p class="hud__keys"><template v-if="device?.kind === 'uav'"><kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd>平移<kbd>Q</kbd><kbd>E</kbd>转向<kbd>R</kbd><kbd>F</kbd>升降</template><button type="button" @click="board(null)">退出视角</button></p>
    </div>

    <p v-if="toast" class="toast" :class="notice.tone" role="status">{{ notice.text }}</p>
    <div v-if="!ready || failure" class="wait" role="status"><img :src="mark" alt="" width="58" height="58" /><p>{{ failure || (status === "failed" ? notice.text : status === "retry" ? "正在重新连接仿真引擎" : `正在载入${stage}`) }}</p><button v-if="failure" type="button" @click="open(current)">重新加载</button></div>
  </section>
</template>

<script setup>
import { computed, markRaw, nextTick, onActivated, onBeforeUnmount, onDeactivated, onMounted, reactive, ref, shallowRef, watch } from "vue";
import { LEVELS, TwinScene } from "../twin/scene3d.js";
import { clock, fixed, percent, rateText, useTwin } from "../twin/store.js";
import { rescueApiBase } from "../utils/runtimeEndpoints";
import { preload } from "../twin/render/assets.js";
import mark from "../assets/icon.svg";
import Gauges from "../twin/panels/Gauges.vue";
import Fleet from "../twin/panels/Fleet.vue";
import Inspector from "../twin/panels/Inspector.vue";
import Feeds from "../twin/panels/Feeds.vue";
import Timeline from "../twin/panels/Timeline.vue";

preload().catch(() => {}); // the scene reports the error when it needs them
const twin = useTwin();
const { scene, state, series, lanes, log, now, cursor, status, selected, notice, device, focus, nameOf, seek, select, command, ask, drive, say } = twin;
const CALL = { macro: "铁塔", uav: "鸿雁", vehicle: "驿车", manpack: "行囊", wifi: "萤火", sat: "天枢", leo: "天梭", hf: "烽火", micro: "毫光" };
const LAYERS = [{ key: "people", label: "人员" }, { key: "signal", label: "信号" }, { key: "spokes", label: "接入" }, { key: "neighbours", label: "备选链路" }];
const layers = reactive({ people: true, signal: false, spokes: true, neighbours: false });
const canvas = ref(null);
const labels = ref(null);
const world = shallowRef(null);
const feeds = ref(null);
const ready = ref(false);
const stage = ref("灾区场景");
const feedCount = ref(3);
const catalog = ref({});
const current = ref("standard:rainstorm");
const link = ref("");
const profile = shallowRef(null);
const drag = ref(null);
const probe = ref(null);
const tool = ref(null);
const report = shallowRef(null);
const boarded = ref(false);
const busy = ref(false);
const failure = ref("");
const toast = ref(false);
const live = ref(true);
let observer = null;
let toastTimer = 0;
let profileTimer = 0;
let previewAt = 0;

const kinds = computed(() => Object.fromEntries(Object.entries(scene.value?.kinds || {}).filter(([k]) => !["macro", "micro"].includes(k))));
const shown = computed(() => device.value || state.value?.devices.find((d) => d.kind === "core") || null);
const landmarks = computed(() => (scene.value?.scene.landmarks || []).filter((m, k, all) => m.use !== "command" && all.findIndex((o) => o.name === m.name) === k));
const video = computed(() => focus.value?.video);
const verdict = computed(() => {
  const worst = report.value.items[0];
  if (!worst?.lost) return "任何单台设备失效都不影响宽带覆盖。";
  return `最脆弱的是 ${worst.name}：它一坏，${worst.lost} 人立刻断网，占在线人数的 ${((worst.lost / Math.max(report.value.base, 1)) * 100).toFixed(0)}%。`;
});
// Label text changes rarely; positions are written straight to the DOM every frame.
const tags = shallowRef([]);
twin.on("state", (message) => {
  const lost = tool.value === "resilience" && report.value ? Object.fromEntries(report.value.items.map((i) => [i.id, i.lost])) : null;
  const next = message.devices.map((d) => ({ id: d.id, name: d.name, tone: !d.working && d.status !== "standby" ? "off" : d.working && !d.routed ? "lost" : "", note: lost ? (lost[d.id] ? `−${lost[d.id]}` : "") : d.working && d.users ? String(d.users) : "" }));
  if (JSON.stringify(next) !== JSON.stringify(tags.value)) tags.value = next;
  world.value?.setState(message);
});
twin.on("users", (message) => world.value?.setUsers(message));
twin.on("depth", (message, instant) => world.value?.setHazard(message, instant));
twin.on("field", (message, instant) => world.value?.setField(message.n, message.data, instant));
let turn = 0;
twin.on("scene", async (message) => {
  const mine = (turn += 1); // a newer choice wins over a scene that is still loading
  world.value?.dispose();
  world.value = null;
  ready.value = false;
  failure.value = "";
  try {
    const built = markRaw(await TwinScene.create(canvas.value, message, { onSelect: pick, onProbe: inspect, onDrag: preview, onDrop: relocate, canDrag: () => cursor.value === null, onFrame: paint }, (text) => { stage.value = text; }));
    if (mine !== turn) { built.dispose(); return; }
    if (import.meta.env.DEV) window.__twin = built;
    world.value = built;
    fit();
    twin.replay();
    Object.entries(layers).forEach(([k, v]) => built.setLayer(k, v));
    built.focus(selected.value || "CMD", false);
    built.home();
    if (live.value) built.start();
    ready.value = true;
  } catch (error) {
    if (mine === turn) failure.value = `三维场景无法显示：${error.message}。请确认浏览器已启用硬件加速。`;
  }
});

const open = (key) => {
  current.value = key;
  board(null);
  closeProbe();
  tool.value = report.value = null;
  select("CMD");
  twin.connect(key);
  const hash = `#/command?world=${encodeURIComponent(key)}`;
  if (live.value && window.location.hash !== hash) window.history.replaceState(null, "", hash);
};
const pick = (id) => {
  closeProbe();
  link.value = "";
  select(id || "CMD");
  world.value?.focus(id || "CMD", Boolean(id));
};
const run = async (cmd, args) => {
  const result = await command(cmd, args);
  if (cmd === "rehearse" && result) {
    tool.value = report.value = null;
    command("rate", { value: 2 });
    world.value?.home(true);
  }
};
const toggle = (key) => {
  layers[key] = !layers[key];
  world.value?.setLayer(key, layers[key]);
};
const optimise = async () => {
  busy.value = true;
  await command("optimise");
  busy.value = false;
};
const examine = async (name) => {
  if (tool.value === name) { tool.value = null; return; }
  closeProbe();
  tool.value = name;
  report.value = null;
  report.value = await ask("resilience");
  if (!report.value) { tool.value = null; say("体检未完成，请稍后再试", "bad"); }
};

// -- link under inspection ------------------------------------------------------
watch(() => focus.value?.links, (rows) => {
  if (!rows?.length) return;
  if (rows.some((l) => `${l.peer}|${l.type}` === link.value)) return;
  // start with the hop in use; the hub starts with its busiest radio link of some length
  const first = rows.find((l) => l.on_path) || rows.filter((l) => l.type === "mesh" && l.up && l.distance > 200).sort((a, b) => b.utilisation - a.utilisation || b.distance - a.distance)[0] || rows[0];
  link.value = `${first.peer}|${first.type}`;
});
const measure = async () => {
  const [peer, type] = link.value.split("|");
  if (!selected.value || !peer || !["mesh", "fiber"].includes(type) || cursor.value !== null) return;
  const id = selected.value;
  const answer = await ask("profile", { id, peer });
  if (answer && selected.value === id && link.value === `${peer}|${type}`) profile.value = answer;
};
watch([link, selected], () => {
  profile.value = null;
  if (world.value) world.value.peer = link.value.split("|")[0] || null;
  measure();
});

// -- drag, probe, deploy -----------------------------------------------------------
const floatAt = ({ px, py }) => {
  const { width = 1200, height = 700 } = world.value || {};
  return { left: `${Math.min(Math.max(px + 18, 12), width - 270)}px`, top: `${Math.min(Math.max(py - 20, 12), height - 230)}px` };
};
const preview = async (hit) => {
  if (!hit) { drag.value = null; return; }
  drag.value = { ...hit, answer: drag.value?.answer };
  if (performance.now() - previewAt < 130) return;
  previewAt = performance.now();
  const answer = await ask("preview", { id: hit.id, x: hit.x, y: hit.y });
  if (drag.value) drag.value = { ...drag.value, answer };
};
const relocate = async ({ id, x, y }) => {
  drag.value = null;
  await command("goto", { id, x, y });
};
const inspect = async (hit) => {
  if (cursor.value !== null) return;
  world.value.mark(hit);
  const answer = await ask("probe", { x: hit.x, y: hit.y });
  if (answer) probe.value = { ...answer, px: hit.px, py: hit.py };
};
const closeProbe = () => {
  probe.value = null;
  world.value?.mark(null);
};
const deploy = async (kind) => {
  const { x, y } = probe.value;
  closeProbe();
  const id = await command("add", { kind, x, y });
  if (id) select(id);
};

// -- on board: fly with the keyboard, sharpness follows the link -------------------------
const KEYS = { KeyW: { forward: 1 }, KeyS: { forward: -1 }, KeyA: { right: -1 }, KeyD: { right: 1 }, KeyQ: { yaw: -1 }, KeyE: { yaw: 1 }, KeyR: { up: 1 }, KeyF: { up: -1 } };
const held = new Set();
let pulse = 0;
const enter = (id) => { pick(id); board(id); };
const tape = computed(() => {
  const heading = device.value?.heading || 0;
  return Array.from({ length: 25 }, (_, k) => Math.round(heading / 10) * 10 + (k - 12) * 10).map((deg) => ({ deg: ((deg % 360) + 360) % 360, off: (deg - heading) * 0.42 })).filter((t) => Math.abs(t.off) < 47).map((t) => ({ ...t, name: { 0: "北", 90: "东", 180: "南", 270: "西" }[t.deg] }));
});
const board = (id) => {
  boarded.value = Boolean(id);
  held.clear();
  clearInterval(pulse);
  world.value?.board(id);
  if (id) {
    nextTick(() => canvas.value?.focus());
    pulse = setInterval(() => {
      if (!held.size) return;
      const sum = { forward: 0, right: 0, up: 0, yaw: 0 };
      held.forEach((code) => Object.entries(KEYS[code]).forEach(([k, v]) => { sum[k] += v; }));
      drive({ id: selected.value, speed: 0.8, ...sum }); // expires on the server, so a lost connection cannot leave it flying
    }, 180);
  }
};
watch(device, (d) => { if (boarded.value && !d?.working) board(null); });
const onKey = (e) => {
  if (!live.value || e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.("input, select, textarea")) return;
  if (e.key === "Escape" && e.type === "keydown") {
    if (boarded.value) board(null);
    else if (drag.value) { world.value.cancelDrag(); drag.value = null; }
    else if (probe.value) closeProbe();
    else if (tool.value) tool.value = null;
    else if (cursor.value !== null) seek(null);
    else if (selected.value !== "CMD") pick(null);
  }
  if (!boarded.value || !KEYS[e.code]) return;
  if (e.type === "keydown") held.add(e.code);
  else held.delete(e.code);
  e.preventDefault();
};

const fit = () => {
  const { clientWidth, clientHeight } = canvas.value.parentElement;
  feedCount.value = clientWidth > 2200 ? 4 : clientWidth > 1420 ? 3 : 2;
  world.value?.resize(clientWidth, clientHeight);
  world.value?.setMargins(clientWidth > 1000 ? { top: 118, right: 348, bottom: 190, left: 0 } : { top: 118, right: 0, bottom: 0, left: 0 });
};
/** Tells the picture where the page left holes for the on-board cameras. */
const frameFeeds = () => {
  const list = boarded.value ? [] : feeds.value?.list || [];
  const origin = canvas.value.getBoundingClientRect();
  const kept = Object.fromEntries((world.value.windows || []).map((w) => [w.id, w.last]));
  world.value.setFeeds(list.flatMap((f) => {
    const box = canvas.value.parentElement.querySelector(`[data-feed="${f.id}"]`)?.getBoundingClientRect();
    if (!box?.width) return [];
    const height = f.video?.height || 0;
    return [{ id: f.id, x: box.left - origin.left + 1, y: box.top - origin.top + 1, width: box.width - 2, height: box.height - 2, lost: f.lost, fps: Math.min(f.video?.fps || 0, 14), blocks: height >= 720 ? 0 : height >= 480 ? 2 : height >= 240 && f.video.fps > 5 ? 4 : 7, noise: Math.min((f.video?.loss || 0) * 6, 0.8), last: kept[f.id] }];
  }));
};
// Runs once per rendered frame: device names first, then places, each only where there is room.
let tick = 0;
let blocked = [];
const paint = () => {
  const view = world.value;
  if (!view || !labels.value) return;
  if ((tick += 1) % 24 === 1) {
    const origin = canvas.value.getBoundingClientRect();
    frameFeeds();
    blocked = [...canvas.value.parentElement.querySelectorAll(".command__top, .side, .deck, .views, .news, .check, .probe")].map((n) => n.getBoundingClientRect()).map((r) => [r.left - origin.left - 6, r.top - origin.top - 4, r.right - origin.left + 6, r.bottom - origin.top + 4]);
  }
  const taken = [];
  const free = (x, y, w, h) => !blocked.some((r) => x + w / 2 > r[0] && x - w / 2 < r[2] && y > r[1] && y - h < r[3]) && !taken.some((r) => Math.abs(r[0] - x) < (r[2] + w) / 2 + 5 && y - h < r[1] && r[1] - r[3] < y);
  const put = (node, at, lift) => {
    const text = node.textContent; // measuring forces a layout, so only do it when the words change
    if (node.known !== text) { node.known = text; node.box = [node.offsetWidth, node.offsetHeight]; }
    const [w, h] = node.box;
    if (at) for (let k = 0; k < 3; k += 1) {
      const y = at.y - lift - k * 24;
      if (at.x > w / 2 + 6 && at.x < view.width - w / 2 - 6 && y > 20 && y < view.height && free(at.x, y, w, h)) {
        taken.push([at.x, y, w, h]);
        node.style.opacity = 1;
        node.style.transform = `translate(${at.x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -100%)`;
        return;
      }
    }
    node.style.opacity = 0;
  };
  const nodes = [...labels.value.querySelectorAll(".tag")];
  const rank = (n) => (n.dataset.device === selected.value ? 0 : n.dataset.device === "CMD" ? 1 : n.dataset.device.startsWith("UAV") ? 2 : 3);
  nodes.sort((a, b) => rank(a) - rank(b));
  for (const node of nodes) {
    const entry = view.devices.get(node.dataset.device);
    const hidden = boarded.value ? node.dataset.device === selected.value : entry?.data.status === "standby";
    put(node, hidden ? null : view.project(view.anchor(node.dataset.device)), 20);
  }
  for (const node of labels.value.querySelectorAll(".place")) {
    const m = landmarks.value.find((l) => l.name === node.dataset.place);
    put(node, m && !boarded.value ? view.project(view.camera.position.clone().set(...view.ground.toScene(m.x, m.y, m.z + 52))) : null, 0);
  }
};
watch(() => notice.stamp, () => {
  toast.value = true;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toast.value = false; }, 4200);
});

const rest = () => {
  live.value = false;
  board(null);
  world.value?.stop();
  twin.close();
};
onMounted(async () => {
  observer = new ResizeObserver(() => world.value && fit());
  observer.observe(canvas.value.parentElement);
  ["keydown", "keyup"].forEach((n) => window.addEventListener(n, onKey));
  profileTimer = setInterval(measure, 1200);
  open(new URLSearchParams(window.location.hash.split("?")[1] || "").get("world") || current.value);
  try {
    const { items } = await (await fetch(`${rescueApiBase}/twin/catalog`)).json();
    catalog.value = items.reduce((all, item) => ({ ...all, [item.group]: [...(all[item.group] || []), item] }), {});
  } catch {
    say("场景目录获取失败，请确认后端已启动", "bad");
  }
});
onActivated(() => { if (!live.value) { live.value = true; open(current.value); } });
onDeactivated(rest);
onBeforeUnmount(() => {
  rest();
  observer?.disconnect();
  ["keydown", "keyup"].forEach((n) => window.removeEventListener(n, onKey));
  clearInterval(profileTimer);
  clearTimeout(toastTimer);
  world.value?.dispose();
});
</script>
<style scoped>
.command { position: absolute; inset: 0; overflow: hidden; background: #0a0e10; }
canvas { position: absolute; inset: 0; display: block; width: 100%; height: 100%; outline-offset: -3px; touch-action: none; }
.command::after { content: ""; position: absolute; inset: auto 0 0; z-index: 2; height: 300px; background: linear-gradient(transparent, rgba(5, 8, 10, .2) 40%, rgba(5, 8, 10, .4)); pointer-events: none; } .boarded::after { height: 90px; }
.labels { position: absolute; inset: 0; overflow: hidden; pointer-events: none; }
.command__top { position: absolute; inset: var(--nav) 0 auto; z-index: 3; }
.side { position: absolute; right: 0; top: calc(var(--nav) + 66px); bottom: 0; z-index: 4; display: grid; grid-template-rows: minmax(150px, 41%) minmax(0, 1fr); width: 336px; background: var(--glass); backdrop-filter: blur(16px) saturate(1.15); border-left: 1px solid var(--line-soft); }
.deck { position: absolute; left: 16px; right: 352px; bottom: 14px; z-index: 3; display: flex; align-items: flex-end; gap: 12px; } .deck__line { flex: 1; height: 166px; }
.news { position: absolute; left: 18px; bottom: 192px; z-index: 3; display: grid; gap: 3px; max-width: 560px; margin: 0; padding: 0; list-style: none; pointer-events: none; } .news li { overflow: hidden; color: var(--ink-2); font-size: 13.500px; line-height: 1.45; text-overflow: ellipsis; text-shadow: 0 1px 4px #000, 0 0 12px rgba(0, 0, 0, .7); white-space: nowrap; } .news li:last-child { color: var(--ink-1); font-size: 15px; } .news span { margin-right: 9px; color: var(--ink-3); } .news .bad:last-child { color: #ff9b8a; } .news .good:last-child { color: #8ff0c8; } .news .warn:last-child { color: #ffd08a; }
.views { position: absolute; right: 352px; bottom: 192px; z-index: 3; display: flex; align-items: center; } .views button { margin-left: -1px; padding: 5px 12px; border: 1px solid var(--line); background: var(--glass); color: var(--ink-2); font-size: 13px; backdrop-filter: blur(10px); } .views button:first-of-type { border-radius: 4px 0 0 4px; } .views button:last-of-type { border-radius: 0 4px 4px 0; } .views button:hover { color: var(--ink-1); } .views .on { color: var(--azurite); }
.legend { order: -1; display: flex; gap: 12px; margin: 0 14px 0 0; color: var(--ink-1); font-size: 12.500px; text-shadow: 0 1px 4px #000; } .legend span { display: inline-flex; align-items: center; gap: 5px; } .legend i { width: 8px; height: 8px; border-radius: 50%; }
.tag, .place { position: absolute; left: 0; top: 0; opacity: 0; white-space: nowrap; will-change: transform; }
.tag { padding: 2px 7px 3px; border-left: 2px solid var(--malachite); background: rgba(8, 13, 16, .74); color: var(--ink-1); font-size: 12.500px; font-weight: 600; line-height: 1.3; } .tag::after { content: ""; position: absolute; left: 50%; top: 100%; width: 1px; height: 14px; background: rgba(237, 243, 241, .55); } .tag em { margin-left: 6px; color: var(--ink-2); font-size: 13px; font-style: normal; }
.tag.on { border-color: var(--azurite); background: var(--azurite); color: var(--accent-ink); } .tag.on em { color: #0b3a50; } .tag.off { border-color: #8c3a2f; color: var(--ink-3); } .tag.lost { border-color: var(--cinnabar); color: #ffc3b8; }
.place { color: rgba(237, 243, 241, .82); font-size: 12px; letter-spacing: .06em; text-shadow: 0 1px 3px #000, 0 0 8px rgba(0, 0, 0, .8); }
.float { position: absolute; z-index: 6; border: 1px solid var(--line); border-radius: 5px; background: rgba(9, 14, 17, .9); backdrop-filter: blur(14px); font-size: 13.500px; } .float p { margin: 0; }
.drag { padding: 9px 14px; pointer-events: none; } .delta { display: flex; align-items: baseline; gap: 10px; font-size: 25px; line-height: 1.15; } .delta b { font-weight: 600; } .delta .up { color: var(--malachite); } .delta .down { color: var(--cinnabar); } .delta span { font-size: 14px; } .drag.bad { border-color: var(--cinnabar); }
.probe { width: 256px; padding: 11px 14px 13px; } .check { left: 18px; bottom: 270px; width: 384px; padding: 13px 16px 10px; } .float header { display: flex; align-items: center; justify-content: space-between; } .float header b { font-size: 15px; } .float header button { width: 28px; height: 28px; margin: -4px -8px -4px 0; border: 0; border-radius: 4px; background: none; font-size: 20px; line-height: 1; } .float header button:hover { background: rgba(255, 255, 255, .1); } .good { color: var(--malachite); } .bad { color: var(--cinnabar); }
.probe ul, .check ol { display: grid; gap: 6px; margin: 9px 0 10px; padding: 0; list-style: none; } .probe li { display: grid; grid-template-columns: 58px 1fr 74px; align-items: center; gap: 8px; } em { font-style: normal; text-align: right; } s { display: block; height: 5px; border-radius: 3px; background: var(--paper-3); text-decoration: none; } u { display: block; height: 100%; border-radius: 3px; background: var(--malachite-fill); } u.weak { background: var(--ink-3); }
.probe p { color: var(--ink-2); font-size: 13px; } .probe div { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; } .probe div button { padding: 4px 9px; border: 1px solid var(--line); border-radius: 4px; background: rgba(255, 255, 255, .04); font-size: 13px; } .probe div button:hover { border-color: var(--azurite); color: var(--azurite); }
.check p { margin: 6px 0 0; line-height: 1.6; } .check ol { gap: 0; margin: 8px -8px 0; } .check li button { display: grid; grid-template-columns: 62px 1fr 74px; align-items: center; gap: 2px 10px; width: 100%; padding: 6px 8px; border: 0; border-radius: 4px; background: none; text-align: left; } .check li button:hover { background: rgba(255, 255, 255, .06); } .check li em { font-size: 15px; font-weight: 600; } .check li span { grid-column: 1 / -1; color: var(--ink-2); font-size: 12.500px; } .check u { background: var(--cinnabar); }
.hud { position: absolute; inset: var(--nav) 0 0; z-index: 5; color: #f3fbf8; text-shadow: 0 1px 3px rgba(0, 0, 0, .8); pointer-events: none; } .hud p { margin: 0; }
.hud__tape { position: absolute; left: 50%; top: 22px; width: min(720px, 60vw); height: 34px; transform: translateX(-50%); border-bottom: 1px solid rgba(243, 251, 248, .55); mask-image: linear-gradient(90deg, transparent, #000 18% 82%, transparent); } .hud__tape span { position: absolute; bottom: 7px; transform: translateX(-50%); font-size: 14px; opacity: .75; } .hud__tape span::after { content: ""; position: absolute; left: 50%; bottom: -7px; width: 1px; height: 5px; background: currentColor; } .hud__tape .major { font-size: 17px; font-weight: 700; opacity: 1; } .hud__tape::after { content: ""; position: absolute; left: 50%; bottom: -1px; border: 6px solid transparent; border-top: 0; border-bottom-color: var(--azurite); transform: translateX(-50%); }
.hud__name { position: absolute; left: 28px; top: 24px; font-size: 14px; } .hud__name b { margin-right: 10px; font-size: 20px; } .hud dl { position: absolute; top: 50%; display: grid; gap: 18px; margin: 0; transform: translateY(-50%); } .hud__left { left: 28px; } .hud__right { right: 28px; text-align: right; } .hud dt { font-size: 12.500px; opacity: .8; } .hud dd { margin: 0; font-size: 30px; font-weight: 600; line-height: 1.05; } .hud small { margin-left: 3px; font-size: 15px; }
.hud__sight { position: absolute; left: 50%; top: 50%; width: 120px; transform: translate(-50%, -50%); fill: none; stroke: rgba(243, 251, 248, .85); stroke-width: 1.500; } .hud__feed { position: absolute; left: 28px; bottom: 26px; font-size: 14px; } .hud__feed.bad { color: #ff9b8a; font-weight: 700; } .hud__keys { position: absolute; right: 28px; bottom: 22px; display: flex; align-items: center; gap: 5px; font-size: 13px; } kbd { min-width: 24px; padding: 2px 6px; border: 1px solid rgba(243, 251, 248, .45); border-radius: 3px; background: rgba(0, 0, 0, .35); font: 600 13px var(--figures); text-align: center; } .hud button { margin-left: 14px; padding: 6px 16px; border: 0; border-radius: 4px; background: var(--azurite); color: var(--accent-ink); font-weight: 700; text-shadow: none; pointer-events: auto; }
.toast { position: absolute; left: 50%; top: calc(var(--nav) + 84px); z-index: 8; margin: 0; padding: 9px 20px; transform: translateX(-50%); border-left: 3px solid var(--azurite); border-radius: 3px; background: rgba(9, 14, 17, .92); font-size: 14.500px; } .toast.bad { border-color: var(--cinnabar); } .toast.good { border-color: var(--malachite); }
.wait { position: absolute; inset: 0; z-index: 7; display: grid; place-content: center; justify-items: center; gap: 16px; background: #0a0e10; text-align: center; } .wait p { max-width: 460px; margin: 0; color: var(--ink-2); font-size: 15px; } .wait img { animation: breathe 2.200s ease-in-out infinite; } .wait button { padding: 7px 20px; border: 0; border-radius: 4px; background: var(--azurite); color: var(--accent-ink); font-weight: 700; }
@keyframes breathe { 50% { opacity: .4; } }
@media (max-width: 1500px) { .legend { display: none; } .news { max-width: 480px; } }
@media (max-width: 1000px) { .side { position: static; } .command { overflow: auto; } canvas, .labels { height: 68vh; } .side { width: 100%; margin-top: 68vh; } .deck, .views, .news { display: none; } }
</style>
