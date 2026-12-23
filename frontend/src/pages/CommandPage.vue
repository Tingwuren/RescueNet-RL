<template>
  <section class="command" :class="{ boarded, looking: cursor !== null }" aria-label="指挥态势">
    <div class="command__stage">
      <canvas ref="canvas" tabindex="0" aria-label="灾区三维场景。拖动旋转，滚轮缩放，点击设备查看，按住可移动的设备拖动调整位置，点击地面探测信号"></canvas>
      <div ref="labels" class="labels" aria-hidden="true">
        <span v-for="mark in landmarks" :key="mark.name" class="place" :data-place="mark.name">{{ mark.name }}</span>
        <span v-for="d in tags" :key="d.id" class="tag" :class="[d.tone, { on: d.id === selected }]" :data-device="d.id">{{ d.name }}<em v-if="d.note" class="num">{{ d.note }}</em></span>
      </div>

      <Situation v-if="!boarded" class="command__sit" :state="state" :source="scene?.source" :event="scene?.scene.event" :catalog="catalog" :current="current" @open="open" @select="pick" />

      <div v-if="!boarded" class="views" role="group" aria-label="视图">
        <button type="button" @click="world?.home(true)">全景</button><button type="button" @click="world?.top()">俯视</button>
        <button v-for="l in LAYERS" :key="l.key" type="button" :class="{ on: layers[l.key] }" :aria-pressed="layers[l.key]" @click="toggle(l.key)">{{ l.label }}</button>
      </div>
      <p v-if="!boarded && log.length" class="news" :class="log.at(-1).level" aria-live="polite"><span class="num">{{ clock(log.at(-1).t) }}</span>{{ log.at(-1).text }}</p>
      <p v-if="!boarded" class="legend"><span v-for="l in LEVELS" :key="l.key"><i :style="{ background: l.color }"></i>{{ l.label }}</span><span><i class="team"></i>救援队</span><span class="wash">水墨为无信号，设色为已恢复</span></p>

      <!-- drag preview -->
      <div v-if="drag" class="float drag" :class="{ bad: drag.answer?.blocked || drag.answer?.connected === false }" :style="floatAt(drag)">
        <template v-if="drag.answer"><p v-if="drag.answer.blocked">水面，地面设备到不了</p><template v-else><p class="delta num"><b class="up">+{{ drag.answer.gain }}</b><b class="down">−{{ drag.answer.loss }}</b><span>人</span></p><p>{{ drag.answer.connected ? `经 ${drag.answer.uplink || "卫星"} 回传` : "够不到任何中继，会失去回传" }}</p></template></template><p v-else>正在估算</p>
      </div>

      <!-- signal probe -->
      <div v-if="probe" class="float probe" :style="floatAt(probe)" role="dialog" aria-label="此处信号">
        <header><b :class="probe.usable ? 'good' : 'bad'">{{ probe.usable ? "此处能上网" : probe.water ? "水面" : "此处没有可用信号" }}</b><button type="button" aria-label="关闭" @click="closeProbe">×</button></header>
        <ul v-if="probe.heard?.length"><li v-for="h in probe.heard.slice(0, 3)" :key="h.id"><span>{{ h.name }}</span><s><u :style="{ width: `${Math.min(100, Math.max(3, (h.rsrp + 130) * 1.5))}%` }" :class="{ weak: h.rsrp <= probe.limit }"></u></s><em class="num">{{ h.rsrp }} dBm</em></li></ul>
        <template v-if="!probe.water"><p>在此增派</p><div><button v-for="(kind, id) in kinds" :key="id" type="button" :title="kind.label" @click="deploy(id)">{{ CALL[id] }}</button></div></template>
      </div>

      <!-- N-1 check -->
      <div v-if="tool === 'resilience'" class="check" role="dialog" aria-label="韧性体检">
        <header><b>任意一台失效会怎样</b><button type="button" aria-label="关闭" @click="tool = null">×</button></header>
        <p v-if="!report">正在逐台推演</p>
        <template v-else><p>{{ verdict }}</p>
          <ol><li v-for="item in report.items.slice(0, 8)" :key="item.id"><button type="button" @click="pick(item.id)"><b>{{ item.name }}</b><s><u :style="{ width: `${(item.lost / Math.max(report.items[0].lost, 1)) * 100}%` }"></u></s><em class="num">−{{ item.lost }} 人</em><span v-if="item.rescuers">含救援 {{ item.rescuers }} 人</span><span v-else-if="item.stranded.length">连带 {{ item.stranded.join("、") }}</span></button></li></ol></template>
      </div>

      <!-- on board -->
      <div v-if="boarded" class="hud">
        <p class="hud__top"><b>{{ device?.name }}</b><span class="num">航向 {{ Math.round(device?.heading || 0) }}°</span><span class="num">离地 {{ Math.round(device?.agl || 0) }} m</span><span class="num">{{ fixed(device?.speed, 0) }} m/s</span></p>
        <p class="hud__feed" :class="{ bad: !video?.fps }">{{ video?.fps ? `画面 ${video.profile}，${fixed(video.fps, 0)} 帧，链路还能承载 ${rateText(video.available)}` : "回传带宽不足，画面中断" }}</p>
        <p class="hud__keys"><template v-if="device?.kind === 'uav'"><kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> 平移 <kbd>Q</kbd><kbd>E</kbd> 转向 <kbd>R</kbd><kbd>F</kbd> 升降 </template><button type="button" @click="board(null)">离开视角</button></p>
        <div v-if="!video?.fps" class="hud__lost" aria-hidden="true"></div>
      </div>

      <p v-if="toast" class="toast" :class="notice.tone" role="status">{{ notice.text }}</p>
      <div v-if="!scene || failure" class="wait" role="status"><img :src="mark" alt="" width="66" height="66" /><p>{{ failure || (status === "failed" ? notice.text : status === "retry" ? "正在重新连接仿真引擎" : "正在铺开灾区图卷") }}</p><button v-if="failure" type="button" @click="open(current)">重新加载</button></div>
    </div>
    <footer v-if="!boarded" class="colophon">
      <LinkRose v-if="shown" class="colophon__rose" :name="shown.name" :device="shown" :links="focus?.links || []" :devices="state?.devices" :crowd="crowd" :size="scene?.scene.size" :active="link" :name-of="nameOf" @pick="(key) => { link = key; }" />
      <DeviceNote v-if="shown" class="colophon__note" :device="shown" :focus="focus" :link="link" :profile="profile" :name-of="nameOf" @command="run" @board="board" />
      <Timeline class="colophon__line" :series="series" :lanes="lanes" :log="log" :devices="state?.devices" :now="now" :cursor="cursor" :paused="state?.paused" :rate="state?.rate" :rain="state?.rain" :phase="state?.phase" :selected="selected" :busy="busy" :tool="tool" @command="run" @seek="seek" @optimise="optimise" @tool="examine" @select="pick" />
    </footer>
  </section>
</template>

<script setup>
import { computed, markRaw, nextTick, onActivated, onBeforeUnmount, onDeactivated, onMounted, reactive, ref, shallowRef, watch } from "vue";
import { LEVELS, TwinScene } from "../twin/scene3d.js";
import { clock, fixed, rateText, useTwin } from "../twin/store.js";
import { rescueApiBase } from "../utils/runtimeEndpoints";
import mark from "../assets/icon.svg";
import Situation from "../twin/panels/Situation.vue";
import LinkRose from "../twin/panels/LinkRose.vue";
import DeviceNote from "../twin/panels/DeviceNote.vue";
import Timeline from "../twin/panels/Timeline.vue";

const twin = useTwin();
const { scene, state, series, lanes, log, now, cursor, status, selected, notice, device, focus, nameOf, seek, select, command, ask, drive, say } = twin;
const CALL = { macro: "铁塔", uav: "鸿雁", vehicle: "驿车", manpack: "行囊", wifi: "萤火", sat: "天枢", leo: "天梭", hf: "烽火", micro: "毫光" };
const LAYERS = [{ key: "people", label: "人员" }, { key: "spokes", label: "接入" }, { key: "neighbours", label: "备选链路" }];
const layers = reactive({ people: true, spokes: true, neighbours: false });
const canvas = ref(null);
const labels = ref(null);
const world = shallowRef(null);
const crowd = shallowRef(null);
const catalog = ref({});
const current = ref("standard:typhoon");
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
const landmarks = computed(() => scene.value?.scene.landmarks.filter((m) => m.use !== "command") || []);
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
twin.on("users", (message) => {
  crowd.value = markRaw(message);
  world.value?.setUsers(message);
});
twin.on("field", (message, instant) => world.value?.setField(message.n, message.data, instant));
twin.on("scene", (message) => {
  world.value?.dispose();
  world.value = null;
  failure.value = "";
  try {
    const built = markRaw(new TwinScene(canvas.value, message, { onSelect: pick, onProbe: inspect, onDrag: preview, onDrop: relocate, canDrag: () => cursor.value === null, onFrame: paint }));
    if (import.meta.env.DEV) window.__twin = built;
    world.value = built;
    fit();
    Object.entries(layers).forEach(([k, v]) => built.setLayer(k, v));
    if (live.value) built.start();
  } catch (error) {
    failure.value = `三维场景无法显示：${error.message}。请确认浏览器已启用硬件加速。`;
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
    command("rate", { value: 4 });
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
watch(video, (v) => { if (boarded.value) world.value?.setSharpness(v?.fps ? Math.min(v.height, 1080) : 120); });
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
  world.value?.resize(clientWidth, clientHeight);
};
// Runs once per rendered frame: device names first, then places, each only where there is room.
let tick = 0;
let blocked = [];
const paint = () => {
  const view = world.value;
  if (!view || !labels.value) return;
  if ((tick += 1) % 24 === 1) {
    const origin = canvas.value.getBoundingClientRect();
    blocked = [...canvas.value.parentElement.querySelectorAll(".sit, .views, .check, .probe, .legend")].map((n) => n.getBoundingClientRect()).map((r) => [r.left - origin.left - 6, r.top - origin.top - 4, r.right - origin.left + 6, r.bottom - origin.top + 4]);
  }
  const taken = [];
  const free = (x, y, w, h) => !blocked.some((r) => x + w / 2 > r[0] && x - w / 2 < r[2] && y > r[1] && y - h < r[3]) && !taken.some((r) => Math.abs(r[0] - x) < (r[2] + w) / 2 + 5 && y - h < r[1] && r[1] - r[3] < y);
  const put = (node, at, lift) => {
    const [w, h] = [node.offsetWidth, node.offsetHeight];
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
    put(node, hidden ? null : view.project(view.anchor(node.dataset.device)), 18);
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
/* one wide picture, and its inscription underneath */
.command { display: grid; grid-template-rows: minmax(0, 1fr) auto; width: 100%; height: 100%; background: var(--paper-0); }
.command__stage { position: relative; min-width: 0; min-height: 0; overflow: hidden; }
.colophon { display: grid; grid-template: minmax(0, 1fr) / 300px 452px minmax(0, 1fr); height: 312px; background: var(--paper-1); border-top: 1px solid var(--line); } .colophon > * { min-height: 0; overflow: hidden; } .colophon__rose { padding: 6px 10px 0 14px; } .colophon__note, .colophon__line { border-left: 1px solid var(--line-soft); }
canvas { position: absolute; inset: 0; display: block; width: 100%; height: 100%; outline-offset: -3px; touch-action: none; }
.command__sit { position: absolute; left: 26px; top: 20px; pointer-events: none; } .command__sit :deep(select), .command__sit :deep(.link), .command__sit :deep(dl div) { pointer-events: auto; }
.command__stage::before { content: ""; position: absolute; z-index: 1; left: 0; top: 0; width: 600px; height: 100%; background: linear-gradient(90deg, rgba(244, 247, 242, .93) 34%, rgba(244, 247, 242, .55) 68%, transparent); pointer-events: none; } .boarded .command__stage::before { display: none; }
.command__sit, .views, .legend, .news, .labels, .float, .check, .hud, .toast { z-index: 2; }
.labels { position: absolute; inset: 0; overflow: hidden; pointer-events: none; }
.tag, .place { position: absolute; left: 0; top: 0; opacity: 0; white-space: nowrap; will-change: transform; }
.tag { padding: 2px 8px 3px; border-radius: 4px; background: rgba(252, 253, 250, .93); box-shadow: 0 0 0 1px rgba(20, 36, 42, .2); font-size: 13.500px; font-weight: 700; line-height: 1.35; } .tag em { margin-left: 6px; color: var(--malachite); font-size: 14px; font-style: normal; font-weight: 600; }
.tag.on { background: var(--azurite); color: #fff; box-shadow: none; } .tag.on em { color: #cdeadf; } .tag.off { color: var(--ink-3); text-decoration: line-through; } .tag.lost { background: var(--cinnabar); color: #fff; box-shadow: none; }
.place { padding: 5px 3px; border-left: 2px solid var(--ink-1); background: rgba(252, 253, 250, .74); color: var(--ink-1); font-size: 12px; font-weight: 500; letter-spacing: .1em; line-height: 1.25; writing-mode: vertical-rl; }
.views { position: absolute; right: 16px; top: 16px; display: flex; } .views button { margin-left: -1px; padding: 5px 12px; border: 1px solid var(--line); background: var(--sheet); color: var(--ink-2); font-size: 13.500px; } .views button:first-child { border-radius: 6px 0 0 6px; } .views button:last-child { border-radius: 0 6px 6px 0; } .views button:hover { color: var(--azurite); } .views .on { color: var(--azurite); font-weight: 700; }
.legend { position: absolute; right: 16px; bottom: 12px; display: flex; gap: 14px; margin: 0; padding: 4px 12px; border-radius: 6px; background: rgba(251, 252, 250, .82); color: var(--ink-2); font-size: 12.500px; } .legend span { display: inline-flex; align-items: center; gap: 6px; } .legend i { width: 9px; height: 9px; border-radius: 50%; } .legend .team { border-radius: 1px; background: #fff; box-shadow: inset 0 0 0 2.500px #2f9a7c; transform: rotate(45deg); } .wash { color: var(--ink-1); }
.news { position: absolute; left: 26px; bottom: 14px; max-width: 520px; margin: 0; overflow: hidden; font-size: 14px; text-overflow: ellipsis; white-space: nowrap; } .news span { margin-right: 8px; color: var(--ink-2); } .news.bad { color: var(--cinnabar); } .news.good { color: var(--malachite); } .news.warn { color: var(--ochre); }
.float, .check { position: absolute; background: var(--paper-1); border-radius: 8px; box-shadow: 0 8px 28px rgba(20, 36, 42, .2), 0 0 0 1px var(--line-soft); font-size: 14px; } .float p, .check p { margin: 0; }
.drag { padding: 9px 14px; pointer-events: none; } .delta { display: flex; align-items: baseline; gap: 10px; font-size: 25px; line-height: 1.15; } .delta b { font-weight: 600; } .delta .up { color: var(--malachite); } .delta .down { color: var(--cinnabar); } .delta span { font-size: 14px; } .drag.bad { box-shadow: 0 8px 28px rgba(20, 36, 42, .2), 0 0 0 2px var(--cinnabar); }
.probe { width: 252px; padding: 11px 14px 13px; } .check { left: 26px; bottom: 44px; width: 372px; padding: 14px 16px 10px; } header { display: flex; align-items: center; justify-content: space-between; } header b { font-size: 15.500px; } header button { width: 28px; height: 28px; margin: -4px -8px -4px 0; border: 0; border-radius: 50%; background: none; font-size: 20px; line-height: 1; } header button:hover { background: var(--paper-3); } .good { color: var(--malachite); } .bad { color: var(--cinnabar); }
.probe ul, .check ol { display: grid; gap: 6px; margin: 9px 0 10px; padding: 0; list-style: none; } .probe li { display: grid; grid-template-columns: 58px 1fr 74px; align-items: center; gap: 8px; font-size: 13.500px; } em { font-style: normal; text-align: right; } s { display: block; height: 6px; border-radius: 3px; background: var(--paper-3); text-decoration: none; } u { display: block; height: 100%; border-radius: 3px; background: var(--malachite-fill); text-decoration: none; } u.weak { background: var(--ochre-fill); } .check u { background: var(--cinnabar); }
.probe p { color: var(--ink-2); font-size: 13px; } .probe div { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; } .probe div button { padding: 4px 9px; border: 1px solid var(--line); border-radius: 5px; background: none; font-size: 13.500px; } .probe div button:hover { border-color: var(--azurite); color: var(--azurite); }
.check p { margin: 6px 0 0; line-height: 1.6; } .check ol { gap: 0; margin: 8px -8px 0; } .check li button { display: grid; grid-template-columns: 62px 1fr 74px; align-items: center; gap: 2px 10px; width: 100%; padding: 6px 8px; border: 0; border-radius: 6px; background: none; text-align: left; } .check li button:hover { background: var(--paper-2); } .check li em { font-size: 15px; font-weight: 600; } .check li span { grid-column: 2 / -1; color: var(--ink-2); font-size: 12.500px; }
.hud { position: absolute; inset: 0; pointer-events: none; } .hud p { position: absolute; left: 50%; margin: 0; padding: 7px 18px; transform: translateX(-50%); border-radius: 8px; background: rgba(251, 252, 250, .9); font-size: 14px; white-space: nowrap; } .hud__top { top: 18px; display: flex; gap: 22px; font-size: 17px !important; } .hud__feed { bottom: 66px; } .hud__feed.bad { color: var(--cinnabar); font-weight: 700; } .hud__keys { bottom: 16px; pointer-events: auto; } kbd { display: inline-block; min-width: 23px; margin-right: 3px; padding: 0 5px; border: 1px solid var(--line); border-radius: 4px; background: var(--paper-2); font: 600 13px/21px var(--figures); text-align: center; } .hud__keys button { margin-left: 14px; padding: 4px 14px; border: 0; border-radius: 5px; background: var(--azurite); color: #fff; } .hud__lost { position: absolute; inset: 0; z-index: -1; background: repeating-linear-gradient(0deg, rgba(233, 238, 234, .9) 0 5px, rgba(214, 223, 217, .92) 5px 10px); }
.toast { position: absolute; left: 50%; bottom: 58px; margin: 0; padding: 9px 20px; transform: translateX(-50%); border-radius: 8px; background: var(--ink-1); color: #f6f8f5; font-size: 14.500px; } .toast.bad { background: var(--cinnabar); } .toast.good { background: var(--malachite); }
.wait { position: absolute; inset: 0; z-index: 4; display: grid; place-content: center; justify-items: center; gap: 14px; background: var(--paper-0); text-align: center; } .wait p { max-width: 440px; margin: 0; font-size: 16px; } .wait img { animation: breathe 2.200s ease-in-out infinite; } .wait button { padding: 7px 20px; border: 0; border-radius: 6px; background: var(--azurite); color: #fff; }
@keyframes breathe { 50% { opacity: .45; } }
@media (max-width: 1500px) { .colophon { grid-template-columns: 250px 400px minmax(0, 1fr); } }
@media (max-width: 1360px) { .command__sit { transform: scale(.86); transform-origin: 0 0; } .legend .wash { display: none; } }
@media (max-width: 1100px) { .command { display: block; overflow: auto; } .command__stage { height: 62vh; } .colophon { grid-template-columns: 1fr; height: auto; } }
@media (max-width: 900px) { .command__stage { height: 74vh; } .command__sit { transform: scale(.7); } .legend, .views { display: none; } }
</style>
