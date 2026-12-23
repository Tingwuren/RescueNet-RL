import { computed, reactive, ref, shallowRef } from "vue";
import { TwinClient } from "./client.js";
import { unpackDepth, unpackField, unpackUsers } from "./scene3d.js";

export const LINK_LABEL = { mesh: "Mesh", fiber: "光缆", geo: "静止卫星", leo: "低轨卫星", hf: "短波" };
export const PHASES = { normal: "灾前", damaged: "灾害演进", deploying: "应急部署", recovery: "恢复" };
export const STATUS_LABEL = { standby: "待命", transit: "机动中", active: "工作中", returning: "返航中", landed: "已降落", offline: "离线" };

export const clock = (seconds) => {
  const s = Math.max(0, Math.floor(seconds || 0));
  const parts = [Math.floor(s / 60) % 60, s % 60].map((v) => String(v).padStart(2, "0"));
  return s >= 3600 ? [Math.floor(s / 3600), ...parts].join(":") : parts.join(":");
};
export const fixed = (value, digits = 1, blank = "—") => (value === null || value === undefined || !Number.isFinite(value) ? blank : value.toFixed(digits));
export const rateText = (mbps) => (mbps === null || mbps === undefined ? "—" : mbps >= 1000 ? `${fixed(mbps / 1000, 1)} Gbps` : mbps >= 0.1 ? `${fixed(mbps, mbps < 10 ? 1 : 0)} Mbps` : `${fixed(mbps * 1000, 1)} kbps`);
export const percent = (value, digits = 1) => (value === null || value === undefined ? "—" : `${(value * 100).toFixed(digits)}%`);
export const distanceText = (metres) => (metres >= 1e5 ? `${Math.round(metres / 1000).toLocaleString("en-US")} km` : metres >= 1000 ? `${(metres / 1000).toFixed(2)} km` : `${Math.round(metres)} m`);

const KEEP = 1500; // seconds of simulation that can be looked back on

export function useTwin() {
  const scene = shallowRef(null);
  const state = shallowRef(null); // what the screen shows: the live state, or a recorded one while looking back
  const series = shallowRef([]);
  const lanes = shallowRef({});
  const log = shallowRef([]);
  const now = ref(0);
  const cursor = ref(null);
  const status = ref("connecting");
  const selected = ref(null);
  const notice = reactive({ text: "", tone: "info", stamp: 0 });
  const listeners = { scene: [], state: [], users: [], field: [], depth: [] };
  let client = null;
  let frames = [];
  let latest = {};

  const say = (text, tone = "info") => Object.assign(notice, { text, tone, stamp: Date.now() });
  const on = (name, handler) => listeners[name].push(handler);
  const tell = (name, value, extra) => listeners[name].forEach((run) => run(value, extra));

  const track = (message) => {
    const marks = { ...lanes.value };
    let changed = false;
    for (const d of message.devices) {
      const kind = !d.powered || ["offline", "landed"].includes(d.status) ? "off" : d.status === "standby" ? "standby" : ["transit", "returning"].includes(d.status) ? "moving" : d.routed ? "serving" : "isolated";
      const list = marks[d.id] || [];
      if (!list.length || list.at(-1)[1] !== kind) {
        marks[d.id] = [...list, [message.t, kind]];
        changed = true;
      }
    }
    if (changed) lanes.value = marks;
  };

  const connect = (key) => {
    client?.close();
    scene.value = state.value = null;
    series.value = [];
    log.value = [];
    lanes.value = {};
    cursor.value = null;
    frames = [];
    latest = {};
    client = new TwinClient(key, {
      status: (value) => { status.value = value; },
      error: (error) => say(error.message, "bad"),
      scene: (message) => {
        scene.value = message;
        series.value = message.history;
        lanes.value = message.lanes;
        log.value = message.log;
        latest = { users: unpackUsers(message.users), field: unpackField(message.field), depth: unpackDepth(message.depth) };
        tell("scene", message);
      },
      state: (message) => {
        if (message.t < now.value - 1) { // the rehearsal started over
          log.value = message.log.length ? [] : log.value.slice(-1);
          series.value = [];
          lanes.value = {};
          frames = [];
          cursor.value = null;
        }
        now.value = message.t;
        track(message);
        if (message.log.length) {
          const last = log.value.at(-1)?.seq || 0;
          const fresh = message.log.filter((entry) => entry.seq > last);
          if (fresh.length) log.value = [...log.value, ...fresh].slice(-200);
        }
        if (!frames.length || message.t - frames.at(-1).t >= 1) {
          frames.push({ t: message.t, state: message, ...latest });
          if (frames.length > KEEP) frames.shift();
        }
        if (cursor.value === null) {
          state.value = message;
          tell("state", message);
        }
        if (selected.value && !message.devices.some((d) => d.id === selected.value)) select("CMD");
      },
      users: (message) => {
        latest = { ...latest, users: unpackUsers(message) };
        if (cursor.value === null) tell("users", latest.users);
      },
      field: (message) => {
        latest = { ...latest, field: unpackField(message) };
        if (cursor.value === null) tell("field", latest.field, false);
      },
      hazard: (message) => {
        latest = { ...latest, depth: unpackDepth(message) };
        if (cursor.value === null) tell("depth", latest.depth, false);
      },
      sample: ({ row }) => { series.value = [...series.value, row].slice(-1800); },
    });
    if (selected.value) client.setFocus(selected.value);
  };

  /** Look back at a recorded moment; `null` returns to the live picture. */
  const seek = (t) => {
    if (t === null || !frames.length || t >= now.value - 0.6) {
      cursor.value = null;
      if (latest.users) tell("users", latest.users);
      if (latest.field) tell("field", latest.field, true);
      if (latest.depth) tell("depth", latest.depth, true);
      return;
    }
    let k = frames.length - 1;
    while (k > 0 && frames[k].t > t) k -= 1;
    const frame = frames[k];
    cursor.value = Math.max(t, frames[0].t);
    state.value = frame.state;
    tell("state", frame.state);
    if (frame.users) tell("users", frame.users);
    if (frame.field) tell("field", frame.field, true);
    if (frame.depth) tell("depth", frame.depth, true);
  };
  /** Everything the engine last said, for a picture that has just been built. */
  const replay = () => {
    if (latest.depth) tell("depth", latest.depth, true);
    if (latest.field) tell("field", latest.field, true);
    if (latest.users) tell("users", latest.users);
    if (state.value) tell("state", state.value);
  };

  const select = (id) => {
    selected.value = id;
    if (id) client?.setFocus(id);
  };
  const command = async (cmd, args = {}, done) => {
    if (cursor.value !== null) seek(null);
    try {
      const result = await client.command(cmd, args);
      if (done) say(done, "good");
      return result;
    } catch (error) {
      say(error.message, "bad");
      return null;
    }
  };
  /** Questions to the engine that change nothing; failures stay quiet because they repeat while dragging. */
  const ask = (cmd, args) => client.command(cmd, args).catch(() => null);
  const drive = (args) => client?.send({ ...args, cmd: "move" });

  const device = computed(() => state.value?.devices.find((d) => d.id === selected.value) || null);
  const focus = computed(() => (state.value?.focus?.id === selected.value ? state.value.focus : null));
  const names = computed(() => Object.fromEntries((state.value?.devices || []).map((d) => [d.id, d.name])));
  const nameOf = (id) => names.value[id] || id;
  const oldest = () => frames[0]?.t ?? now.value;
  const close = () => client?.close();
  return { scene, state, series, lanes, log, now, cursor, status, selected, notice, device, focus, nameOf, connect, seek, select, replay, command, ask, drive, say, on, close, oldest };
}
