// The disaster area as a place: assembled from surveyed geometry, lit by the sky of the hour, driven by the engine.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { Ground, decodeInt16, decodeRaw16, decodeUint16, decodeUint8 } from "./geo.js";
import { createDevice, forgetPaint } from "./devices.js";
import { loadMaterials, loadSatellite, loadSky } from "./render/assets.js";
import { Atmosphere, moodOf } from "./render/atmosphere.js";
import { buildCity, buildSkyline } from "./render/city.js";
import { buildBoulders, buildLamps, buildRoofKit, buildRubble } from "./render/clutter.js";
import { buildTrees } from "./render/flora.js";
import { Surroundings, bakeShade, buildLand, buildStreets, scarTexture } from "./render/land.js";
import { Picture } from "./render/post.js";
import { SignalMap } from "./render/signal.js";
import { Crowd, Traffic } from "./render/traffic.js";
import { FloodSheet, Mirror, buildRivers, buildSea } from "./render/water.js";
import { buildPlumes, buildRain } from "./render/weather.js";
import { rescueApiBase } from "../utils/runtimeEndpoints";

export const LEVELS = [
  { key: 0, label: "断网", color: "#ff5a45" },
  { key: 1, label: "仅收广播", color: "#f2b04b" },
  { key: 2, label: "窄带或本地", color: "#6fa8ff" },
  { key: 3, label: "宽带在线", color: "#3fd6a0" },
];
export const LINK_COLORS = { mesh: "#7fd4ff", fiber: "#dfe9ee", geo: "#ffc978", leo: "#ffc978", hf: "#d59bff" };
const WAY = "#54f0b4";
const LENS = 40;

/** Fat lines that can be rebuilt every frame without reallocating GPU objects. */
class LineSet {
  constructor(parent, { order = 4, gain = 1, ...options }) {
    this.material = new LineMaterial({ vertexColors: true, transparent: true, worldUnits: false, depthWrite: false, fog: false, blending: THREE.AdditiveBlending, ...options });
    this.gain = gain;
    this.mesh = new LineSegments2(new LineSegmentsGeometry(), this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = order;
    this.dashed = Boolean(options.dashed);
    parent.add(this.mesh);
  }

  set(points, colors) {
    this.mesh.visible = points.length > 0;
    if (!points.length) return;
    this.mesh.geometry.dispose();
    const geometry = new LineSegmentsGeometry();
    geometry.setPositions(points);
    geometry.setColors(this.gain === 1 ? colors : colors.map((c) => c * this.gain));
    this.mesh.geometry = geometry;
    if (this.dashed) this.mesh.computeLineDistances();
  }
}

const place = (hex) => new THREE.Color(hex);
const quiet = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const breathe = () => new Promise((resolve) => { requestAnimationFrame(() => setTimeout(resolve)); });

/** One renderer per canvas for the life of the page, so switching places keeps textures and shaders on the card. */
const renderers = new WeakMap();
function rendererOf(canvas) {
  let renderer = renderers.get(canvas);
  if (renderer) return renderer;
  renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: "high-performance", stencil: false });
  renderer.debug.checkShaderErrors = Boolean(import.meta.env.DEV); // asking for the log would wait for every single shader
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace; // the last pass of Picture encodes
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;
  renderer.info.autoReset = false;
  renderers.set(canvas, renderer);
  return renderer;
}

/** Steps down when the viewer's graphics card cannot hold the frame rate. */
const LEVELS_OF_DETAIL = [
  { ratio: 1.5, samples: 4, occlusion: true, feeds: 12 },
  { ratio: 1, samples: 4, occlusion: true, feeds: 8 },
  { ratio: 1, samples: 2, occlusion: false, feeds: 5 },
  { ratio: 0.8, samples: 2, occlusion: false, feeds: 3 },
  { ratio: 0.65, samples: 0, occlusion: false, feeds: 2 },
];

export class TwinScene {
  /** Loads what has to be fetched, then assembles the scene. */
  static async create(canvas, message, callbacks = {}, onStep = () => {}) {
    const payload = { ...message.scene, hazard: message.hazard };
    onStep("地表与建筑材质");
    const renderer = rendererOf(canvas);
    const mood = moodOf(payload.disaster);
    const [materials, satellite, around, sky] = await Promise.all([loadMaterials(renderer), loadSatellite(payload.disaster),
      fetch(`${rescueApiBase}/twin/sites/${payload.disaster}/around`).then((r) => { if (!r.ok) throw new Error(`周边地形加载失败（${r.status}）`); return r.json(); }), loadSky(mood.sky)]);
    const view = new TwinScene(canvas, payload, { materials, satellite, around }, callbacks);
    onStep("天空与街区");
    await breathe();
    view.sky.load(sky);
    view.#assemble();
    onStep("光影");
    await breathe();
    await renderer.compileAsync(view.scene, view.camera); // the driver works on all shaders side by side
    return view;
  }

  constructor(canvas, payload, parts, callbacks) {
    Object.assign(this, { canvas, callbacks, payload, parts, devices: new Map(), selected: null, peer: null, layers: { people: true, spokes: true, neighbours: false, signal: false }, beads: [], running: false, margins: { top: 0, right: 0, bottom: 0, left: 0 }, eventClock: 1e12, now: 0 });
    if (payload.lake) {
      const packed = decodeUint8(payload.lake);
      payload.lakeMask = new Uint8Array(payload.terrain.n ** 2);
      for (let k = 0; k < payload.lakeMask.length; k += 1) payload.lakeMask[k] = (packed[k >> 3] >> (7 - (k & 7))) & 1 ? 255 : 0;
    }
    this.ground = new Ground(payload);
    this.mood = moodOf(payload.disaster);
    this.clock = new THREE.Clock();
    const renderer = rendererOf(canvas);
    this.renderer = renderer;
    this.picture = new Picture(renderer, this.mood.exposure);
    this.scene = new THREE.Scene();
    this.sky = new Atmosphere(renderer, this.scene, payload.disaster, payload.size);
    this.camera = new THREE.PerspectiveCamera(LENS, 1, 3, 26000);
    this.eye = new THREE.PerspectiveCamera(58, 16 / 9, 0.6, 16000);
  }

  #assemble() {
    const { payload, ground, scene, parts } = this;
    const { surface, surfaceNormal, facade, facadeNormal } = parts.materials;
    this.around = new Surroundings(parts.around, ground);
    this.uniforms = { uSurface: { value: surface }, uSurfaceDetail: { value: surfaceNormal }, uFacade: { value: facade }, uFacadeDetail: { value: facadeNormal }, uSatellite: { value: parts.satellite }, uTime: { value: 0 }, uWind: { value: 4 }, uRain: { value: 0 }, uWet: { value: this.mood.wet }, uDusk: { value: this.mood.dusk }, uSlide: { value: 1 }, uShade: { value: null }, uScar: { value: scarTexture(payload, payload.hazard.slides) } };
    this.signal = new SignalMap(payload, ground, this.uniforms);
    this.city = buildCity(payload, ground, this.uniforms);
    this.shade = bakeShade(this.renderer, payload, ground, this.city);
    this.uniforms.uShade.value = this.shade.texture;
    this.land = buildLand(payload, ground, this.around, this.uniforms);
    const { records, state, kit, toStreet } = this.city.userData;
    this.traffic = new Traffic(payload, ground, this.uniforms, this.city.userData);
    this.streets = { points: decodeInt16(payload.roads.points, 10), offsets: payload.roads.offsets, width: payload.roads.width };
    scene.add(this.land, this.city, buildStreets(payload, ground, this.uniforms), buildSkyline(payload, this.around, this.around, this.uniforms), buildRoofKit(kit, ground, state, this.uniforms), buildLamps(payload, ground, this.uniforms), buildRubble(records, ground, state, this.uniforms, payload.seed + 5), this.traffic.group, this.signal.mesh);
    const core = payload.landmarks.find((m) => m.use === "command");
    this.trees = buildTrees(payload, ground, this.around, this.uniforms, toStreet, [core.x, core.y]);
    scene.add(this.trees);
    if (payload.disaster !== "earthquake" && payload.disaster !== "debris_flow") this.mirror = new Mirror(this.uniforms);
    this.sea = buildSea(payload, this.around, this.uniforms);
    if (this.sea) scene.add(this.sea);
    const rivers = buildRivers(payload, ground, this.uniforms);
    if (rivers) scene.add(rivers);
    if (payload.disaster !== "earthquake") {
      this.flood = new FloodSheet(payload, ground, this.uniforms);
      this.traffic.flood = this.flood;
      scene.add(this.flood.mesh);
    }
    scene.add(buildBoulders(this.#stones(), ground, this.uniforms, payload.seed + 8));
    this.rain = buildRain(this.uniforms);
    scene.add(this.rain);
    this.plumes = buildPlumes(this.#fires(records), this.uniforms);
    scene.add(this.plumes);
    this.crowdFigures = new Crowd(ground, this.uniforms, 420);
    scene.add(this.crowdFigures.mesh);

    this.controls = new OrbitControls(this.camera, this.canvas);
    Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.07, maxPolarAngle: 1.53, minDistance: 25, maxDistance: payload.size * 1.9, zoomSpeed: 0.9, zoomToCursor: true });
    this.controls.addEventListener("start", () => { this.flight = null; this.following = false; });
    this.lines = {
      neighbour: new LineSet(scene, { linewidth: 1, opacity: 0.16, order: 5 }),
      spokes: new LineSet(scene, { linewidth: 1, opacity: 0.20, order: 5 }),
      stems: new LineSet(scene, { linewidth: 1, opacity: 0.35, order: 5 }),
      halo: new LineSet(scene, { linewidth: 1.4, opacity: 0.22, order: 5, depthTest: false }), // the part behind buildings, faint
      used: new LineSet(scene, { linewidth: 1.6, opacity: 0.75, order: 6, gain: 1.3 }),
      way: new LineSet(scene, { linewidth: 3, opacity: 0.95, order: 7, gain: 1.8 }),
      peer: new LineSet(scene, { linewidth: 2.4, opacity: 1, order: 8, dashed: true, dashSize: 16, gapSize: 10 }),
      ghost: new LineSet(scene, { linewidth: 2.2, opacity: 0.9, order: 8, dashed: true, dashSize: 12, gapSize: 9 }),
    };
    this.#people();
    this.#beads();
    this.#markers();
    this.#pointer();
  }

  /** Rocks at the toe of each slide, or riding on the debris flow. */
  #stones() {
    const spots = [];
    let s = 1;
    const random = () => { s = (s * 16807) % 2147483647; return s / 2147483647; };
    for (const path of this.payload.hazard.slides) for (let k = 0; k < Math.min(path.length * 1.4, 60); k += 1) {
      const t = 0.35 + 0.65 * Math.sqrt(random());
      const [x, y, w] = path[Math.min(Math.floor(t * path.length), path.length - 1)];
      spots.push({ x: x + (random() - 0.5) * w * 0.9, y: y + (random() - 0.5) * w * 0.9, size: 0.6 + random() ** 3 * 4.5, when: t });
    }
    return spots;
  }

  /** Where smoke or dust rises.  Positions follow the damage the engine computed. */
  #fires(records) {
    const { half } = this.ground;
    const at = (b, more) => ({ x: b.x - half, y: b.base + 2, z: half - b.y, id: b.id, ...more });
    const fallen = records.map((b, id) => ({ ...b, id })).filter((b) => b.state === 4).sort((a, b) => b.h - a.h);
    if (this.payload.disaster === "earthquake") return [...fallen.slice(0, 2).map((b) => at(b, { rise: 150, size: 24, strength: 0.42, tint: "#2a2624", spread: 8 })), ...fallen.slice(2, 12).map((b) => at(b, { rise: 34, size: 20, strength: 0.16, tint: "#8d8069", spread: 22 }))];
    const pickBy = (test, count) => records.filter(test).filter((_, k, all) => k % Math.max(Math.floor(all.length / count), 1) === 0).slice(0, count);
    if (this.payload.disaster === "rainstorm") return pickBy((b) => b.style === 1 && b.h > 20 && b.h < 60, 1).map((b) => at(b, { y: b.top, rise: 190, size: 26, strength: 0.34, tint: "#25272a", spread: 8 }));
    if (this.payload.disaster === "flood" && this.payload.breach) { const [x, y] = this.payload.breach; return [0, 1, 2].map((k) => ({ x: x - half - 14, y: 0, z: half - y + (k - 1) * 60, rise: 7, size: 13, strength: 0.22, tint: "#b9b7ab", spread: 46 })); }
    return pickBy((b) => b.h > 12, 1).map((b) => at(b, { y: b.top, rise: 120, size: 20, strength: 0.18, tint: "#3b3d3e", spread: 8 }));
  }

  #dots(vertex, fragment, extra = {}) {
    const points = new THREE.Points(new THREE.BufferGeometry(), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, vertexShader: vertex, fragmentShader: fragment, uniforms: { uTime: this.uniforms.uTime, uScale: { value: 1 } }, ...extra }));
    points.frustumCulled = false;
    this.scene.add(points);
    return points;
  }

  /** Everybody as a small light: red where somebody is cut off, green where the network is back. */
  #people() {
    this.people = this.#dots(
      `attribute vec3 tint; attribute float team; uniform float uTime, uScale; varying vec3 vTint; varying float vTeam, vAlone;
       void main(){ vTint = tint; vTeam = team; vAlone = step(0.8, tint.r) * step(tint.g, 0.2); vec4 p = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * p;
         float beat = 1.0 + 0.35 * vAlone * sin(uTime * 3.2 + position.x); gl_PointSize = uScale * beat * (team > 0.5 ? clamp(9000.0 / -p.z, 8.0, 22.0) : clamp(5200.0 / -p.z, 3.5, 15.0)); }`,
      `varying vec3 vTint; varying float vTeam, vAlone;
       void main(){ vec2 q = gl_PointCoord - 0.5; float r = length(q) * 2.0; if (r > 1.0) discard; float core = smoothstep(0.42, 0.18, r), glow = pow(1.0 - r, 2.6);
         float ring = vTeam * smoothstep(0.16, 0.05, abs(r - 0.72)); gl_FragColor = vec4(vTint * (core * (1.6 + vAlone) + glow * 0.5 + ring * 1.4) + core * 0.35, core + glow * 0.5 + ring); }`);
    this.people.renderOrder = 6;
  }

  #beads() {
    this.pulses = this.#dots(
      "attribute vec3 tint; uniform float uScale; varying vec3 vTint; void main(){ vTint = tint; vec4 p = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * p; gl_PointSize = uScale * clamp(7000.0 / -p.z, 3.0, 11.0); }",
      "varying vec3 vTint; void main(){ float r = length(gl_PointCoord - 0.5) * 2.0; if (r > 1.0) discard; gl_FragColor = vec4(vTint * 2.4 * pow(1.0 - r, 1.6) + smoothstep(0.35, 0.0, r), 1.0 - r); }");
    this.pulses.renderOrder = 9;
  }

  #markers() {
    const ring = (hex, inner) => {
      const mesh = new THREE.Mesh(new THREE.RingGeometry(inner, 1, 72).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: place(hex).multiplyScalar(1.6), transparent: true, opacity: 0.9, depthTest: false, depthWrite: false, fog: false }));
      mesh.renderOrder = 7;
      mesh.visible = false;
      this.scene.add(mesh);
      return mesh;
    };
    this.halo = ring(WAY, 0.94);
    this.spot = ring("#ff5a45", 0.78);
    this.ghost = ring("#7fd4ff", 0.9);
  }

  // -- live state -------------------------------------------------------------
  setField(n, data, instant) {
    this.signal.set(n, data, instant);
    this.#lightCity();
  }

  /** Water depth of every cell, and the event second it belongs to. */
  setHazard({ clock, depth }, instant) {
    const rewound = clock < this.eventClock - 1;
    this.eventClock = clock;
    if (this.flood) { this.flood.set(depth, instant || rewound); this.flood.fresh = true; }
    const { records, bytes, state } = this.city.userData;
    const crest = this.flood && this.payload.disaster !== "debris_flow";
    records.forEach((b, k) => {
      const hit = b.state > 0 && b.onset >= 0 && b.onset <= clock;
      if (!hit) { b.fall = 0; bytes[k * 4] = 0; bytes[k * 4 + 2] = 0; }
      else { bytes[k * 4] = Math.round((b.state / 4) * 255); if (instant || rewound) b.fall = b.state === 4 ? 1 : 0; }
      b.hit = hit;
      if (crest) { let deep = 0; for (const [a, c] of [[0, 0], [20, 0], [-20, 0], [0, 20], [0, -20]]) { const w = this.flood.at(b.x + a, b.y + c); if (w.depth > 0.25) deep = Math.max(deep, w.level - b.base); } b.mark = rewound ? deep : Math.max(b.mark || 0, deep); bytes[k * 4 + 3] = Math.min(Math.round(b.mark * 10), 255); }
    });
    state.needsUpdate = true;
    this.falling = true;
    if (this.payload.disaster === "earthquake") this.uniforms.uSlide.value = Math.min(Math.max((clock - 4) / 26, 0), 1);
    this.renderer.shadowMap.needsUpdate = true;
  }

  setUsers({ n, xy, level, serving, stations, rescuers, house }) {
    const size = this.payload.size;
    const { records } = this.city.userData;
    const position = new Float32Array(n * 3);
    const tint = new Float32Array(n * 3);
    const team = new Float32Array(n);
    const palette = LEVELS.map((l) => place(l.color));
    const out = [];
    for (let k = 0; k < n; k += 1) {
      const [x, y] = [(xy[k * 2] / 65535) * size, (xy[k * 2 + 1] / 65535) * size];
      const walking = rescuers.has(k);
      const inside = records[house[k]];
      const water = this.flood ? this.flood.at(x, y) : { depth: 0, level: 0 };
      const floor = Math.max(this.ground.at(x, y), water.depth > 0.3 ? water.level - 0.4 : -1e3);
      const high = inside ? (inside.fall ? inside.base + 4 : inside.top) + 2.2 : floor + 2.6;
      const at = this.ground.toScene(x, y, high);
      position.set(at, k * 3);
      const c = palette[level[k]] || palette[0];
      tint.set([c.r, c.g, c.b], k * 3);
      team[k] = walking ? 1 : 0;
      if (!inside && out.length < 420) out.push({ at: [at[0], floor, at[2]], turn: k * 1.7, team: walking });
    }
    const { geometry } = this.people;
    geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
    geometry.setAttribute("tint", new THREE.BufferAttribute(tint, 3));
    geometry.setAttribute("team", new THREE.BufferAttribute(team, 1));
    this.crowd = { n, level, serving, stations, position, house };
    this.crowdFigures.set(out);
    this.#lightCity();
    this.#spokes();
  }

  // Windows light up with the share of a building's people who are online; empty buildings follow the signal in the street.
  #lightCity() {
    const { records, goal } = this.city.userData;
    const total = new Uint16Array(records.length);
    const online = new Uint16Array(records.length);
    if (this.crowd) for (let k = 0; k < this.crowd.n; k += 1) {
      const house = this.crowd.house[k];
      if (house >= 0) { total[house] += 1; if (this.crowd.level[k] >= 3) online[house] += 1; }
    }
    records.forEach((b, k) => { goal[k] = b.fall ? 0 : total[k] ? online[k] / total[k] : this.signal.at(b.x / this.payload.size, b.y / this.payload.size) > 0.35 ? 0.62 : 0; });
    this.falling = true;
  }

  /** Eases lights and collapses; the state texture is only sent when something changed. */
  #settle(dt) {
    if (!this.falling) return;
    const { records, goal, bytes, state } = this.city.userData;
    let busy = false;
    records.forEach((b, k) => {
      const want = goal[k] * 255;
      const gap = want - bytes[k * 4 + 1];
      if (Math.abs(gap) >= 1) { bytes[k * 4 + 1] += Math.sign(gap) * Math.min(Math.abs(gap), Math.max(1, Math.round(dt * 260 * (0.5 + ((k * 7919) % 97) / 97)))); busy = true; }
      if (b.hit && b.state === 4 && b.fall < 1) { b.fall = Math.min(1, b.fall + dt * 0.55); bytes[k * 4 + 2] = Math.round(b.fall * b.fall * 255); busy = true; } else if (b.fall === 1) bytes[k * 4 + 2] = 255;
    });
    state.needsUpdate = true;
    this.falling = busy;
  }

  setState(state) {
    this.state = state;
    const seen = new Set();
    for (const d of state.devices) {
      seen.add(d.id);
      let entry = this.devices.get(d.id);
      const goal = new THREE.Vector3(...this.ground.toScene(d.x, d.y, this.#base(d)));
      if (!entry) {
        entry = { group: createDevice(d.kind, d.agl, this.uniforms), at: goal.clone(), goal, heading: (d.heading * Math.PI) / 180 };
        this.scene.add(entry.group);
        this.devices.set(d.id, entry);
      }
      entry.data = d;
      entry.goal = goal;
      if (entry.at.distanceTo(goal) > 500) entry.at.copy(goal);
    }
    for (const [id, entry] of this.devices) if (!seen.has(id)) { this.scene.remove(entry.group); this.devices.delete(id); }
    this.#network();
  }

  #base(d) {
    if (d.kind === "uav") return d.z;
    if (d.kind === "vehicle") return this.ground.at(d.x, d.y) + 0.25;
    return d.z - d.agl;
  }

  /** Where links attach: the antenna, not the foot of the mast. */
  anchor(id) {
    const entry = this.devices.get(id);
    if (!entry) return null;
    const { kind, agl } = entry.data;
    const lift = { uav: 0, core: 12, vehicle: 14, sat: 2.4, leo: 2.4, hf: 9 }[kind] ?? agl;
    return new THREE.Vector3(entry.at.x, entry.at.y + lift, entry.at.z);
  }

  /** Terminals point at the true azimuth and elevation of their satellite. */
  #skyward(type) {
    const lat = (this.payload.lat * Math.PI) / 180;
    const east = ((110.5 - this.payload.lon) * Math.PI) / 180;
    if (type === "geo") {
      const c = Math.cos(lat) * Math.cos(east);
      const up = Math.atan2(c - 6378.137 / 42164, Math.sqrt(1 - c * c));
      const bearing = Math.atan2(Math.sin(east), -Math.sin(lat) * Math.cos(east)) ;
      return new THREE.Vector3(Math.sin(bearing) * Math.cos(up), Math.sin(up), -Math.cos(bearing) * Math.cos(up));
    }
    const pass = this.now / 40; // a low satellite crosses in a few minutes
    const up = 0.75 + 0.5 * Math.sin(pass);
    return new THREE.Vector3(Math.sin(pass * 0.7) * Math.cos(up), Math.sin(up), -Math.cos(pass * 0.7) * Math.cos(up));
  }

  #route(link, a, b) {
    if (link.type === "geo" || link.type === "leo") return [a, a.clone().addScaledVector(this.#skyward(link.type), 1500)];
    if (link.type === "hf") {
      const top = a.clone().lerp(b, 0.5);
      top.y = Math.max(a.y, b.y) + 170;
      return new THREE.QuadraticBezierCurve3(a, top, b).getPoints(18);
    }
    return [a, b];
  }

  #network() {
    const sets = Object.fromEntries(["neighbour", "used", "way", "halo", "peer", "stems"].map((k) => [k, [[], []]]));
    const push = (key, path, hex, fade = false) => {
      const c = place(hex);
      for (let k = 0; k < path.length - 1; k += 1) {
        sets[key][0].push(...path[k].toArray(), ...path[k + 1].toArray());
        sets[key][1].push(c.r, c.g, c.b, ...(fade ? [0, 0, 0] : [c.r, c.g, c.b]));
      }
    };
    const { focus } = this.state;
    const way = focus?.route?.path || [];
    const types = focus?.route?.types || [];
    this.beads = [];
    for (const link of this.state.links) {
      const [a, b] = [this.anchor(link.a), this.anchor(link.b)];
      if (!a || !b) continue;
      const hop = way.findIndex((id, k) => k < way.length - 1 && types[k] === link.type && ((id === link.a && way[k + 1] === link.b) || (id === link.b && way[k + 1] === link.a)));
      const up = link.type === "geo" || link.type === "leo";
      const path = this.#route(link, a, b);
      if (link.used) {
        const tint = hop >= 0 ? WAY : LINK_COLORS[link.type];
        push(hop >= 0 ? "way" : "used", path, tint, up);
        push("halo", path, tint, up);
        const length = path.slice(1).reduce((sum, p, k) => sum + p.distanceTo(path[k]), 0);
        this.beads.push({ path, length, load: link.load, color: place(tint) });
      } else if (this.layers.neighbours && link.type === "mesh") push("neighbour", path, "#9fc4d6");
      if (this.peer && this.selected && [link.a, link.b].includes(this.selected) && [link.a, link.b].includes(this.peer) && hop < 0) push("peer", path, "#ffd27a");
    }
    for (const entry of this.devices.values()) {
      if (entry.data.kind !== "uav" || entry.data.agl < 6) continue;
      push("stems", [entry.at, entry.at.clone().setY(entry.at.y - entry.data.agl)], "#8fb0bd");
    }
    Object.entries(sets).forEach(([key, [points, colors]]) => this.lines[key].set(points, colors));
  }

  #spokes() {
    const points = [];
    const colors = [];
    const index = this.crowd?.stations.indexOf(this.selected) ?? -1;
    const from = this.anchor(this.selected);
    if (this.layers.spokes && index >= 0 && from) {
      const [near, far] = [place("#2b6f58"), place("#5fe0b0")];
      for (let k = 0; k < this.crowd.n; k += 1) {
        if (this.crowd.serving[k] !== index) continue;
        points.push(...from.toArray(), ...this.crowd.position.subarray(k * 3, k * 3 + 3));
        colors.push(near.r, near.g, near.b, far.r, far.g, far.b);
      }
    }
    this.lines.spokes.set(points, colors);
  }

  setLayer(name, on) {
    this.layers[name] = on;
    if (name === "people") this.people.visible = on;
    if (name === "signal") this.signal.mesh.visible = on;
    if (name === "spokes") this.#spokes();
    if (this.state) this.#network();
  }

  // -- camera -------------------------------------------------------------------
  /** What the overview has to show: the command post, the base stations, and whatever is on its way or at work. */
  #cast() {
    const core = this.devices.get("CMD");
    const near = [...this.devices.values()].filter((e) => e !== core && (e.data.kind === "macro" || (e.data.status !== "standby" && e.data.kind !== "core")))
      .map((e) => ({ at: this.anchor(e.data.id), gap: Math.hypot(e.goal.x - core.goal.x, e.goal.z - core.goal.z) })).sort((a, b) => a.gap - b.gap);
    // a station far out would push the camera away from everybody else
    return near.filter((e, k) => k < 3 || e.gap < 1900).map((e) => e.at);
  }

  /** The command post stands in the middle of the free part of the screen, the stations around it fit into it. */
  #overview() {
    const target = this.anchor("CMD");
    const cast = this.#cast();
    const { records } = this.city.userData;
    const { top, right, bottom, left } = this.margins;
    const focal = this.height / 2 / Math.tan((LENS * Math.PI) / 360);
    const [wide, high] = [Math.max(this.width - left - right, 200) * 0.45, Math.max(this.height - top - bottom, 200) * 0.41];
    const mountains = this.payload.disaster === "earthquake" || this.payload.disaster === "debris_flow";
    const pitch = mountains ? 0.56 : 0.44;
    let best = null;
    for (let k = 0; k < 24; k += 1) {
      const a = (k / 24) * Math.PI * 2;
      const back = new THREE.Vector3(Math.sin(a) * Math.cos(pitch), Math.sin(pitch), Math.cos(a) * Math.cos(pitch));
      const side = new THREE.Vector3(Math.cos(a), 0, -Math.sin(a));
      const up = new THREE.Vector3().crossVectors(back, side);
      let far = 420;
      for (const p of cast) { // smallest distance that brings this station inside the frame
        const d = p.clone().sub(target);
        const depth = d.dot(back);
        far = Math.max(far, depth + (Math.abs(d.dot(side)) * focal) / wide, depth + (Math.abs(d.dot(up)) * focal) / high);
      }
      far = Math.min(far, 2600);
      let clear = 1e9;
      for (let t = 0.06; t <= 1; t += 0.04) { const p = target.clone().addScaledVector(back, far * t); const g = this.ground.toWorld(p); clear = Math.min(clear, p.y - this.ground.at(g.x, g.y)); }
      let hidden = 0;
      const ground = this.ground.toWorld(target);
      const [ux, uy] = [back.x / Math.cos(pitch), -back.z / Math.cos(pitch)];
      for (const b of records) { const [dx, dy] = [b.x - ground.x, b.y - ground.y]; const along = dx * ux + dy * uy; if (along > 25 && along < 700 && Math.abs(dx * uy - dy * ux) < 22 && b.top > target.y + along * Math.tan(pitch) - 6) hidden += 1; }
      const sun = this.sky.toSun ? this.sky.toSun.x * back.x + this.sky.toSun.z * back.z : 0; // light from the side or from behind the viewer
      let blank = 0; // ground beyond the surveyed area carries no flood and no streets
      for (const r of [250, 600, 1000]) for (const w of [-0.55, -0.25, 0.25, 0.55]) for (const way of [-1, 0.5]) { const p = this.ground.toWorld(target.clone().addScaledVector(back, way * r).addScaledVector(side, w * r)); if (p.x < 0 || p.y < 0 || p.x > this.payload.size || p.y > this.payload.size) blank += way < 0 ? 1 : 1.6; }
      const score = -far - blank * (this.payload.disaster === "flood" ? 160 : 34) - Math.max(0, 40 - clear) * 40 - hidden * 260 + sun * 90;
      if (!best || score > best.score) best = { score, eye: target.clone().addScaledVector(back, far) };
    }
    const g = this.ground.toWorld(best.eye);
    best.eye.y = Math.max(best.eye.y, this.ground.at(g.x, g.y) + 45);
    return [best.eye, target];
  }

  /** Back to the overview.  From here on the picture follows the operation until somebody takes the camera. */
  home(animate = false) {
    if (!this.devices.has("CMD")) return;
    const [eye, target] = this.#overview();
    this.following = true;
    if (animate) this.fly(eye, target, 2.2);
    else { this.flight = null; this.camera.position.copy(eye); this.controls.target.copy(target); this.controls.update(); }
  }

  /** Re-frames when the command post has left the middle or a working device has left the picture. */
  #follow() {
    if (!this.following || this.boarded || this.flight || !this.devices.has("CMD")) return;
    const { top, right, bottom, left } = this.margins;
    const inside = (p, slack) => p && p.x > left + slack && p.x < this.width - right - slack && p.y > top + slack && p.y < this.height - bottom - slack;
    const middle = this.project(this.anchor("CMD"));
    const off = !middle || Math.hypot(middle.x - (left + this.width - right) / 2, middle.y - (top + this.height - bottom) / 2) > 90;
    const lost = this.#cast().filter((p) => !inside(this.project(p), 6)).length;
    const count = this.#cast().length;
    if (off || (lost && (lost !== this.lost || count !== this.castSize))) { const [eye, target] = this.#overview(); this.fly(eye, target, 2.6); }
    [this.lost, this.castSize] = [lost, count];
  }

  top() {
    this.following = false;
    const level = this.ground.at(this.ground.half, this.ground.half);
    this.fly(new THREE.Vector3(0, level + this.payload.size * 1.35, 1), new THREE.Vector3(0, level, 0));
  }

  focus(id, move = true) {
    this.selected = id;
    this.#spokes();
    if (this.state) this.#network();
    const target = this.anchor(id);
    if (!target || !move) return;
    this.following = false;
    const offset = this.camera.position.clone().sub(this.controls.target);
    const distance = THREE.MathUtils.clamp(offset.length(), 260, 620);
    offset.setLength(distance);
    offset.y = THREE.MathUtils.clamp(offset.y, distance * 0.3, distance * 0.62);
    this.fly(target.clone().add(offset), target);
  }

  fly(eye, target, seconds = 1.6) {
    this.flight = { seconds, from: [this.camera.position.clone(), this.controls.target.clone()], to: [eye, target], t: quiet() ? 1 : 0 };
  }

  heading() {
    const d = this.controls.target.clone().sub(this.camera.position);
    return ((Math.atan2(d.x, -d.z) * 180) / Math.PI + 360) % 360;
  }

  /** Look through the selected device. */
  board(id) {
    this.boarded = id;
    this.controls.enabled = !id;
    this.camera.fov = id ? 62 : LENS;
    this.#lens();
    if (!id) this.focus(this.selected);
  }

  /** Parts of the page that cover the picture; the subject stays in the middle of what is left. */
  setMargins(margins) {
    this.margins = margins;
    this.#lens();
  }

  #lens() {
    if (!this.width) return;
    const { top, right, bottom, left } = this.boarded ? { top: 0, right: 0, bottom: 0, left: 0 } : this.margins;
    this.camera.aspect = this.width / this.height;
    this.camera.setViewOffset(this.width, this.height, (right - left) / 2, (bottom - top) / 2, this.width, this.height);
    this.camera.updateProjectionMatrix();
  }

  /** On-board pictures: `windows` are the empty frames in the page, with the quality their link allows. */
  setFeeds(windows) {
    this.windows = windows;
    this.picture.windows = windows;
    this.picture.forget(new Set(windows.map((w) => w.id)));
  }

  #aim(camera, id, seconds) {
    const entry = this.devices.get(id);
    if (!entry) return false;
    const eye = this.anchor(id);
    const { kind } = entry.data;
    const sweep = kind === "uav" ? Math.sin(seconds * 0.11 + id.length) * 0.35 : Math.sin(seconds * 0.07 + id.charCodeAt(0)) * 0.9;
    const turn = kind === "uav" ? entry.heading + sweep : sweep + (id.charCodeAt(id.length - 1) % 6);
    const down = kind === "uav" ? 0.42 : kind === "vehicle" ? 0.12 : 0.3;
    if (kind === "uav") eye.y -= 1.4; else eye.y += 1.5;
    camera.position.copy(eye);
    camera.lookAt(eye.x + Math.sin(turn) * 100, eye.y - Math.tan(down) * 100, eye.z - Math.cos(turn) * 100);
    camera.updateMatrixWorld();
    return true;
  }

  // -- pointer: select, probe, drag ----------------------------------------------------
  groundHit(px, py) {
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2((px / this.width) * 2 - 1, 1 - (py / this.height) * 2), this.camera);
    const { origin, direction } = ray.ray;
    let from = 0;
    for (let t = 4; t < 9000; t += Math.max(3, t * 0.012)) { // march to the first point below the terrain
      const p = this.ground.toWorld(origin.clone().addScaledVector(direction, t));
      if (p.x < 0 || p.y < 0 || p.x > this.payload.size || p.y > this.payload.size) { from = t; continue; }
      if (p.z <= this.ground.at(p.x, p.y)) {
        let [a, b] = [from, t];
        for (let k = 0; k < 12; k += 1) { const m = (a + b) / 2; const q = this.ground.toWorld(origin.clone().addScaledVector(direction, m)); if (q.z <= this.ground.at(q.x, q.y)) b = m; else a = m; }
        const q = this.ground.toWorld(origin.clone().addScaledVector(direction, b));
        return { x: q.x, y: q.y, z: this.ground.at(q.x, q.y) };
      }
      from = t;
    }
    return null;
  }

  #nearest(px, py, reach = 26) {
    let best = null;
    for (const id of this.devices.keys()) {
      const p = this.project(this.anchor(id));
      const gap = p ? Math.hypot(p.x - px, p.y - py) : Infinity;
      if (gap < reach && (!best || gap < best.gap)) best = { id, gap };
    }
    return best?.id || null;
  }

  #pointer() {
    const spot = (e) => { const r = this.canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    let press = null;
    const handlers = {
      pointerdown: (e) => {
        if (e.button !== 0 || this.boarded) return;
        const [px, py] = spot(e);
        const id = this.#nearest(px, py);
        const movable = id && !["core", "macro"].includes(this.devices.get(id).data.kind) && this.devices.get(id).data.working;
        press = { px, py, id, movable, dragging: false };
        if (movable && this.callbacks.canDrag?.()) this.controls.enabled = false;
      },
      pointermove: (e) => {
        const [px, py] = spot(e);
        if (!press) {
          if (!this.boarded && e.pointerType === "mouse") this.canvas.style.cursor = this.#nearest(px, py) ? "pointer" : "grab";
          return;
        }
        if (!press.dragging && Math.hypot(px - press.px, py - press.py) > 6) press.dragging = true;
        if (!press.dragging || !press.movable || !this.callbacks.canDrag?.()) return;
        const hit = this.groundHit(px, py);
        if (!hit) return;
        press.hit = hit;
        this.#showGhost(press.id, hit);
        this.callbacks.onDrag?.({ id: press.id, ...hit, px, py });
      },
      pointerup: (e) => {
        if (!press) return;
        const [px, py] = spot(e);
        const done = press;
        press = null;
        this.controls.enabled = !this.boarded;
        if (done.dragging) {
          this.#showGhost(null);
          if (done.movable && done.hit) this.callbacks.onDrop?.({ id: done.id, ...done.hit });
          return;
        }
        if (done.id) this.callbacks.onSelect?.(done.id);
        else {
          const hit = this.groundHit(px, py);
          if (hit) this.callbacks.onProbe?.({ ...hit, px, py });
        }
      },
      pointercancel: () => this.cancelDrag(),
    };
    this.cancelDrag = () => {
      if (press?.dragging) this.callbacks.onDrag?.(null);
      press = null;
      this.controls.enabled = !this.boarded;
      this.#showGhost(null);
    };
    // Capture phase: a grabbed device must win over the camera controls.
    Object.entries(handlers).forEach(([name, run]) => this.canvas.addEventListener(name, run, { capture: true }));
    this.unbind = () => Object.entries(handlers).forEach(([name, run]) => this.canvas.removeEventListener(name, run, { capture: true }));
  }

  #showGhost(id, hit) {
    this.ghost.visible = Boolean(id);
    if (!id) { this.lines.ghost.set([], []); return; }
    const from = this.anchor(id);
    const d = this.devices.get(id).data;
    const foot = new THREE.Vector3(...this.ground.toScene(hit.x, hit.y, hit.z + 2));
    const head = foot.clone().setY(foot.y + (d.kind === "uav" ? d.agl : 14));
    this.ghost.position.copy(foot);
    const c = place("#7fd4ff");
    const pairs = [[from, head], [head, foot]];
    this.lines.ghost.set(pairs.flatMap(([a, b]) => [...a.toArray(), ...b.toArray()]), pairs.flatMap(() => [c.r, c.g, c.b, c.r, c.g, c.b]));
  }

  mark(point) {
    this.spot.visible = Boolean(point);
    if (point) this.spot.position.set(...this.ground.toScene(point.x, point.y, this.ground.at(point.x, point.y) + 2));
  }

  project(point) {
    if (!point) return null;
    const v = point.clone().project(this.camera);
    if (v.z > 1 || v.z < -1) return null;
    return { x: ((v.x + 1) / 2) * this.width, y: ((1 - v.y) / 2) * this.height };
  }

  // -- frame loop -----------------------------------------------------------------------
  resize(width, height) {
    if (!width || !height) return;
    Object.assign(this, { width, height });
    this.detail ??= 0;
    const level = LEVELS_OF_DETAIL[this.detail];
    const ratio = Math.min((window.devicePixelRatio || 1) * Math.min(level.ratio, 1), level.ratio);
    this.renderer.setPixelRatio(ratio);
    this.renderer.setSize(width, height, false);
    this.picture.resize(width, height, ratio, level.occlusion, level.samples);
    [this.people, this.pulses].forEach((p) => { p.material.uniforms.uScale.value = ratio; });
    this.#lens();
    Object.values(this.lines).forEach((l) => l.material.resolution.set(width, height));
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.clock.start();
    const frame = () => {
      if (!this.running) return;
      this.handle = requestAnimationFrame(frame);
      this.#frame(Math.min(this.clock.getDelta(), 0.1));
    };
    frame();
  }

  stop() {
    this.running = false;
    cancelAnimationFrame(this.handle);
  }

  #govern(dt) {
    if (dt >= 0.1) return; // a hidden tab or a hiccup says nothing about the card
    this.slow = (this.slow ?? 0.016) * 0.96 + dt * 0.04;
    this.frames = (this.frames || 0) + 1;
    if (this.frames < 60 || this.slow < 0.0215 || this.detail >= LEVELS_OF_DETAIL.length - 1) return;
    this.detail += 1;
    this.frames = 0;
    this.slow = 0.016;
    this.resize(this.width, this.height);
  }

  #frame(dt) {
    const now = (this.now = this.clock.elapsedTime);
    this.#govern(dt);
    const ease = 1 - Math.exp(-dt * 6);
    const u = this.uniforms;
    const { hazard, rain = 0, phase } = this.state || {};
    u.uTime.value = now % 3600;
    u.uWind.value += ((hazard?.wind ?? 4) - u.uWind.value) * ease * 0.3;
    u.uRain.value += (rain - u.uRain.value) * ease * 0.4;
    const pixel = (point) => (2 * Math.tan((this.camera.fov * Math.PI) / 360) * this.camera.position.distanceTo(point)) / Math.max(this.height, 1);
    for (const [id, entry] of this.devices) {
      const { group, data, at, goal } = entry;
      at.lerp(goal, ease);
      const wanted = (data.heading * Math.PI) / 180;
      entry.heading += Math.atan2(Math.sin(wanted - entry.heading), Math.cos(wanted - entry.heading)) * ease;
      const { model, spec } = group.userData;
      group.position.copy(at);
      model.scale.setScalar(Math.max(spec.scale, Math.min((9 * pixel(at)) / spec.reach, spec.scale * 5))); // stays findable from far away
      model.rotation.y = -entry.heading + Math.PI;
      if (data.kind === "uav") model.rotation.x = Math.min(data.speed * 0.012, 0.22);
      model.visible = id !== this.boarded && (data.kind === "core" || data.status !== "standby");
    }
    const chosen = this.devices.get(this.selected);
    this.halo.visible = Boolean(chosen) && !this.boarded;
    if (chosen) {
      const foot = chosen.data.kind === "uav" ? chosen.at.y - chosen.data.agl + 1.5 : chosen.at.y + 1.5;
      this.halo.position.set(chosen.at.x, foot, chosen.at.z);
      this.halo.scale.setScalar(Math.max(24 * pixel(this.halo.position), 9) * (1 + 0.05 * Math.sin(now * 3)));
    }
    [this.spot, this.ghost].forEach((m) => m.visible && m.scale.setScalar(Math.max(12 * pixel(m.position), 5)));
    this.count = (this.count || 0) + 1;
    if (this.state && this.count % 2 === 0) this.#network();
    if (this.count % 14 === 0) this.#spokes();
    if (this.count % 120 === 0) this.#follow();
    this.#flow(now);
    if (this.boarded) this.#aim(this.camera, this.boarded, 0);
    else {
      if (this.flight) {
        const f = this.flight;
        f.t = Math.min(f.t + dt / f.seconds, 1);
        const s = f.t * f.t * f.t * (f.t * (f.t * 6 - 15) + 10);
        this.camera.position.lerpVectors(f.from[0], f.to[0], s);
        this.controls.target.lerpVectors(f.from[1], f.to[1], s);
        if (f.t >= 1) this.flight = null;
      }
      this.controls.update();
      const { x, y } = this.ground.toWorld(this.camera.position);
      const inside = x > this.ground.origin && y > this.ground.origin;
      this.camera.position.y = Math.max(this.camera.position.y, (inside ? this.ground.at(x, y) : 0) + 6);
      const shake = this.payload.disaster === "earthquake" && !quiet() ? hazard?.shaking || 0 : 0;
      if (shake > 0.02) { this.camera.position.x += Math.sin(now * 47) * shake * 0.9; this.camera.position.y += Math.sin(now * 61 + 1) * shake * 0.6; }
    }
    // keep the near plane as far out as the view allows: distant streets need the depth precision
    const above = Math.max(this.camera.position.y - this.ground.at(...Object.values(this.ground.toWorld(this.camera.position)).slice(0, 2)), 2);
    const near = THREE.MathUtils.clamp(above * 0.12, 0.8, 30);
    if (Math.abs(this.camera.near / near - 1) > 0.15) { this.camera.near = near; this.camera.updateProjectionMatrix(); }
    this.camera.updateMatrixWorld();
    this.signal.tick(dt);
    this.#settle(dt);
    this.flood?.tick(dt);
    this.surge = (this.surge ?? hazard?.surge ?? 0) + ((hazard?.surge ?? 0) - (this.surge ?? 0)) * ease * 0.3;
    this.sea?.userData.tick(this.camera.position, this.surge);
    this.traffic.tick(dt, phase === "normal" ? 1 : phase === "recovery" ? 0.25 : 0);
    this.rain.userData.tick(rain);
    this.sky.tick(dt, rain);
    const distance = this.boarded ? 420 : this.camera.position.distanceTo(this.controls.target);
    if (this.sky.follow(this.boarded ? this.camera.position : this.controls.target, distance)) this.renderer.shadowMap.needsUpdate = true;
    if (this.count % (this.falling ? 6 : 90) === 0) this.renderer.shadowMap.needsUpdate = true;
    if (this.count % 12 === 0 && this.trees.userData.sort(this.camera.position)) this.renderer.shadowMap.needsUpdate = true;
    this.#film(now);
    this.#reflect();
    this.renderer.info.reset();
    this.picture.render(this.scene, this.camera, now);
    this.callbacks.onFrame?.(now);
  }

  /** Reflections are refreshed while the view moves, and now and then when it rests. */
  #reflect() {
    if (!this.mirror || (this.detail > 1 && this.count % 2)) return;
    const key = this.camera.matrixWorld.elements.map((v) => v.toFixed(2)).join();
    if (key === this.seen && this.count % 4) return;
    this.seen = key;
    let level = (this.payload.water_level ?? 0) + (this.surge || 0);
    if (this.payload.disaster === "rainstorm") { // the pond nearest to the middle of the picture
      const at = this.ground.toWorld(this.boarded ? this.camera.position : this.controls.target);
      let best = null;
      for (let r = 0; r <= 400 && !best; r += 40) for (let a = 0; a < 6.28; a += 0.7) { const w = this.flood.at(at.x + Math.cos(a) * r, at.y + Math.sin(a) * r); if (w.depth > 0.4 && (!best || w.depth > best.depth)) best = w; }
      level = best?.level ?? this.ground.at(at.x, at.y);
    }
    this.mirror.render(this.renderer, this.scene, this.camera, level, [this.flood?.mesh, this.sea, this.rain, this.people, this.pulses, this.halo, this.spot, this.ghost, this.signal.mesh, ...Object.values(this.lines).map((l) => l.mesh)].filter(Boolean));
  }

  /** One on-board camera per frame at most, each at the frame rate its link can deliver. */
  #film(now) {
    if (!this.windows?.length) return;
    const due = this.windows.filter((w) => !w.lost && now - (w.last || 0) > 1 / Math.max(Math.min(w.fps || 8, LEVELS_OF_DETAIL[this.detail].feeds), 0.5)).sort((a, b) => (a.last || 0) - (b.last || 0))[0];
    if (!due) return;
    due.last = now;
    const hidden = [this.rain, this.signal.mesh, this.halo, this.spot, this.ghost, this.people, this.pulses, ...Object.values(this.lines).map((l) => l.mesh)].map((m) => [m, m.visible]);
    const own = this.devices.get(due.id)?.group;
    hidden.slice(1).forEach(([m]) => { m.visible = false; });
    if (own) own.visible = false;
    if (this.#aim(this.eye, due.id, now)) this.picture.shoot(due.id, this.scene, this.eye, 400, 225);
    hidden.forEach(([m, v]) => { m.visible = v; });
    if (own) own.visible = true;
  }

  // Pulses travel both ways; how many there are tells how much traffic the link carries.
  #flow(now) {
    const position = [];
    const tint = [];
    const point = new THREE.Vector3();
    for (const { path, length, load, color } of this.beads) {
      const count = Math.min(Math.max(Math.round((Math.log2(1 + load) / 7) * (length / 60)), 1), 14);
      for (let k = 0; k < count * 2; k += 1) {
        const back = k % 2 === 1;
        let s = (((Math.floor(k / 2) + (back ? 0.5 : 0)) / count + (now * 190) / length) % 1) * length;
        if (back) s = length - s;
        let leg = 0;
        while (leg < path.length - 2 && s > path[leg].distanceTo(path[leg + 1])) { s -= path[leg].distanceTo(path[leg + 1]); leg += 1; }
        point.lerpVectors(path[leg], path[leg + 1], Math.min(s / Math.max(path[leg].distanceTo(path[leg + 1]), 1), 1));
        position.push(point.x, point.y, point.z);
        tint.push(color.r, color.g, color.b);
      }
    }
    const { geometry } = this.pulses;
    this.pulses.visible = position.length > 0;
    if (!position.length) return;
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
    geometry.setAttribute("tint", new THREE.Float32BufferAttribute(tint, 3));
  }

  dispose() {
    this.stop();
    this.unbind?.();
    this.controls?.dispose();
    this.signal?.dispose();
    this.flood?.dispose();
    this.mirror?.dispose();
    this.sea?.userData.dispose();
    this.trees?.userData.dispose();
    this.shade?.dispose();
    this.sky.dispose();
    this.picture.dispose();
    this.city?.userData.state.dispose();
    ["uPlanA", "uPlanB", "uScar", "uSatellite"].forEach((k) => this.uniforms?.[k]?.value?.dispose());
    const shared = new Set(Object.values(this.parts.materials));
    this.scene.traverse((o) => {
      o.geometry?.dispose();
      (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => m && !shared.has(m) && m.dispose?.());
    });
    forgetPaint();
    this.renderer.renderLists.dispose();
  }
}

export const unpackField = (message) => ({ n: message.n, data: decodeUint8(message.data), area: message.area });
export const unpackDepth = (message) => ({ clock: message.clock, depth: decodeUint8(message.depth) });
export const unpackUsers = (message) => ({ n: message.n, xy: decodeUint16(message.xy), level: decodeUint8(message.level), serving: decodeUint8(message.serving), stations: message.stations, rescuers: new Set(message.rescuer), house: decodeRaw16(message.house) });
