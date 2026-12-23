import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { Ground, decodeRaw16, decodeUint16, decodeUint8 } from "./geo.js";
import { SignalField } from "./ink.js";
import { buildBuildings, buildRain, buildTerrain, buildTrees, buildWater, moodOf } from "./builders.js";
import { createDevice, createSatellite } from "./devices.js";

export const LEVELS = [
  { key: 0, label: "断网", color: "#bb3728" },
  { key: 1, label: "仅广播", color: "#cf8a3c" },
  { key: 2, label: "窄带或本地", color: "#5a86b4" },
  { key: 3, label: "宽带在线", color: "#2f9a7c" },
];
export const LINK_COLORS = { mesh: "#1b6280", fiber: "#33474f", geo: "#a8742a", leo: "#a8742a", hf: "#85507f" };
const WAY = "#20795f";
const SPAN = 44; // metres between beads on the brightest link

/** Fat lines that can be rebuilt every frame without reallocating GPU objects. */
class LineSet {
  constructor(parent, { order = 4, ...options }) {
    this.material = new LineMaterial({ vertexColors: true, transparent: true, worldUnits: false, depthWrite: false, fog: false, ...options });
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
    geometry.setColors(colors);
    this.mesh.geometry = geometry;
    if (this.dashed) this.mesh.computeLineDistances();
  }
}

export class TwinScene {
  constructor(canvas, payload, callbacks = {}) {
    Object.assign(this, { canvas, callbacks, payload: payload.scene, devices: new Map(), selected: null, peer: null, rainRate: 0, layers: { people: true, spokes: true, neighbours: false }, beads: [], running: false });
    this.ground = new Ground(this.payload);
    this.mood = moodOf(this.payload.disaster);
    this.clock = new THREE.Clock();
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.shadowMap.autoUpdate = false;
    this.renderer = renderer;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(this.mood.horizon);
    this.scene.fog = new THREE.FogExp2(this.mood.horizon, 0.00011 * (3000 / this.payload.size));
    this.field = new SignalField(this.payload.size, this.mood.horizon);
    this.#light();
    this.city = buildBuildings(this.payload, this.ground, this.field);
    this.terrain = buildTerrain(this.payload, this.ground, this.field, renderer.capabilities.maxTextureSize);
    this.scene.add(this.terrain, this.city, buildTrees(this.payload, this.ground, this.field), buildWater(this.payload, this.ground, this.field));
    this.rain = buildRain();
    this.scene.add(this.rain);

    this.camera = new THREE.PerspectiveCamera(32, 1, 4, this.payload.size * 8);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.08, maxPolarAngle: 1.5, minDistance: 60, maxDistance: this.payload.size * 2.3, zoomSpeed: 0.9 });
    this.controls.addEventListener("start", () => { this.flight = null; });
    this.home();
    this.lines = {
      neighbour: new LineSet(this.scene, { linewidth: 1, opacity: 0.22, order: 3 }),
      spokes: new LineSet(this.scene, { linewidth: 1, opacity: 0.34, order: 3 }),
      stems: new LineSet(this.scene, { linewidth: 1.4, opacity: 0.7, order: 4 }),
      used: new LineSet(this.scene, { linewidth: 2, opacity: 0.8, order: 5 }),
      way: new LineSet(this.scene, { linewidth: 4.6, opacity: 0.95, order: 6 }),
      peer: new LineSet(this.scene, { linewidth: 3, opacity: 1, order: 7, dashed: true, dashSize: 16, gapSize: 10 }),
      ghost: new LineSet(this.scene, { linewidth: 2.2, opacity: 0.9, order: 8, dashed: true, dashSize: 12, gapSize: 9 }),
    };
    this.#people();
    this.#beads();
    this.#markers();
    this.#sky();
    this.#pointer();
    renderer.shadowMap.needsUpdate = true;
  }

  #light() {
    this.scene.add(new THREE.HemisphereLight("#ffffff", "#d6e0d9", 1.85));
    const sun = new THREE.DirectionalLight(this.mood.sun, 2.05);
    const reach = this.payload.size * 0.66;
    sun.position.set(-reach * 0.35, reach * 1.0, reach * 1.05);
    sun.castShadow = true;
    sun.shadow.mapSize.set(4096, 4096);
    Object.assign(sun.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 10, far: reach * 4 });
    sun.shadow.bias = -0.0004;
    sun.shadow.normalBias = 1.6;
    sun.shadow.radius = 3;
    this.scene.add(sun);
    const dome = new THREE.Mesh(new THREE.SphereGeometry(this.payload.size * 3.4, 32, 20), new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false, fog: false,
      uniforms: { top: { value: new THREE.Color(this.mood.top) }, low: { value: new THREE.Color(this.mood.horizon) } },
      vertexShader: "varying vec3 vDir; void main(){ vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
      fragmentShader: "uniform vec3 top, low; varying vec3 vDir;\nvoid main(){ gl_FragColor = vec4(mix(low, top, smoothstep(0.02, 0.5, vDir.y)), 1.0);\n#include <colorspace_fragment>\n}",
    }));
    this.scene.add(dome);
  }

  #dots(vertex, fragment, uniforms = {}) {
    const points = new THREE.Points(new THREE.BufferGeometry(), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, uniforms, vertexShader: vertex, fragmentShader: fragment }));
    points.frustumCulled = false;
    this.scene.add(points);
    return points;
  }

  #people() {
    this.people = this.#dots(
      `attribute vec3 tint; attribute float team; varying vec3 vTint; varying float vTeam;
       void main(){ vTint = tint; vTeam = team; vec4 p = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * p;
         gl_PointSize = team > 0.5 ? clamp(11000.0 / -p.z, 9.0, 24.0) : clamp(5200.0 / -p.z, 3.0, 12.0); }`,
      `varying vec3 vTint; varying float vTeam;
       void main(){ vec2 q = gl_PointCoord - 0.5; float r = vTeam > 0.5 ? (abs(q.x) + abs(q.y)) * 2.0 : length(q) * 2.0; if (r > 1.0) discard;
         gl_FragColor = vec4(mix(vTint, vec3(1.0), smoothstep(0.58, 0.74, r)), 1.0 - smoothstep(0.9, 1.0, r));
         #include <colorspace_fragment>
       }`);
    this.people.renderOrder = 3;
  }

  #beads() {
    this.pulses = this.#dots(
      `attribute vec3 tint; varying vec3 vTint; void main(){ vTint = tint; vec4 p = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * p; gl_PointSize = clamp(12000.0 / -p.z, 4.0, 11.0); }`,
      `varying vec3 vTint; void main(){ float r = length(gl_PointCoord - 0.5) * 2.0; if (r > 1.0) discard; gl_FragColor = vec4(mix(vec3(1.0), vTint, smoothstep(0.4, 0.7, r)), 1.0 - smoothstep(0.86, 1.0, r));
        #include <colorspace_fragment>
      }`);
    this.pulses.renderOrder = 8;
  }

  #markers() {
    const ring = (hex, inner) => {
      const mesh = new THREE.Mesh(new THREE.RingGeometry(inner, 1, 64).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: hex, transparent: true, opacity: 0.9, depthTest: false, depthWrite: false, fog: false }));
      mesh.renderOrder = 7;
      mesh.visible = false;
      this.scene.add(mesh);
      return mesh;
    };
    this.halo = ring(WAY, 0.88);
    this.spot = ring("#bb3728", 0.7);
    this.ghost = ring("#1b6280", 0.86);
  }

  /** Satellites sit symbolically above the area; their real distance is shown as a number, not drawn. */
  #sky() {
    const size = this.payload.size;
    this.orbit = { geo: createSatellite(), leo: createSatellite() };
    Object.values(this.orbit).forEach((s) => { s.scale.setScalar(size / 260); this.scene.add(s); });
  }

  // -- live state -------------------------------------------------------------
  setField(n, data, instant) {
    this.field.set(n, data, instant);
    this.#colourCity();
  }

  setUsers({ n, xy, level, serving, stations, rescuers, house }) {
    const size = this.payload.size;
    const { records } = this.city.userData;
    const position = new Float32Array(n * 3);
    const tint = new Float32Array(n * 3);
    const team = new Float32Array(n);
    const palette = LEVELS.map((l) => new THREE.Color(l.color));
    for (let k = 0; k < n; k += 1) {
      const x = (xy[k * 2] / 65535) * size;
      const y = (xy[k * 2 + 1] / 65535) * size;
      const walking = rescuers.has(k);
      const roof = house[k] >= 0 ? records[house[k]].top : this.ground.at(x, y);
      position.set(this.ground.toScene(x, y, roof + 3), k * 3);
      const c = palette[level[k]] || palette[0];
      tint.set([c.r, c.g, c.b], k * 3);
      team[k] = walking ? 1 : 0;
    }
    const geometry = this.people.geometry;
    geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
    geometry.setAttribute("tint", new THREE.BufferAttribute(tint, 3));
    geometry.setAttribute("team", new THREE.BufferAttribute(team, 1));
    this.crowd = { n, level, serving, stations, position, house };
    this.field.around = level.reduce((sum, v) => sum + (v === 3 ? 1 : 0), 0) / Math.max(n, 1);
    this.#colourCity();
    this.#spokes();
  }

  // A building takes the share of its own people who are online; empty ones follow the signal outside.
  #colourCity() {
    const { records, goal } = this.city.userData;
    const total = new Uint16Array(records.length);
    const online = new Uint16Array(records.length);
    if (this.crowd) for (let k = 0; k < this.crowd.n; k += 1) {
      const house = this.crowd.house[k];
      if (house >= 0) {
        total[house] += 1;
        if (this.crowd.level[k] >= 2) online[house] += 1;
      }
    }
    records.forEach((b, k) => { goal[k] = total[k] ? online[k] / total[k] : this.field.at(b.x / this.payload.size, b.y / this.payload.size); });
  }

  setState(state) {
    this.state = state;
    this.rainRate = state.rain;
    const seen = new Set();
    for (const d of state.devices) {
      seen.add(d.id);
      let entry = this.devices.get(d.id);
      const goal = new THREE.Vector3(...this.ground.toScene(d.x, d.y, this.#base(d)));
      if (!entry) {
        entry = { group: createDevice(d.kind, d.agl), at: goal.clone(), goal, heading: (d.heading * Math.PI) / 180 };
        this.scene.add(entry.group);
        this.devices.set(d.id, entry);
      }
      entry.data = d;
      entry.goal = goal;
      if (entry.at.distanceTo(goal) > 500) entry.at.copy(goal);
    }
    for (const [id, entry] of this.devices) {
      if (!seen.has(id)) {
        this.scene.remove(entry.group);
        this.devices.delete(id);
      }
    }
    this.#network();
  }

  #base(d) {
    if (d.kind === "uav") return d.z;
    if (d.kind === "core") return d.z - 7;
    return d.kind === "vehicle" ? this.ground.at(d.x, d.y) + 0.3 : d.z - d.agl;
  }

  /** Where links attach: the antenna, not the foot of the mast. */
  anchor(id) {
    const entry = this.devices.get(id);
    if (!entry) return null;
    const lift = { uav: 0, core: 10 }[entry.data.kind] ?? entry.data.agl + 5;
    return new THREE.Vector3(entry.at.x, entry.at.y + lift, entry.at.z);
  }

  #route(link, a, b) {
    if (link.type === "geo" || link.type === "leo") {
      const top = this.orbit[link.type].position;
      return [a, top, b];
    }
    if (link.type === "hf") {
      const top = a.clone().lerp(b, 0.5);
      top.y = Math.max(a.y, b.y) + 240;
      return new THREE.QuadraticBezierCurve3(a, top, b).getPoints(18);
    }
    return [a, b];
  }

  #network() {
    const sets = Object.fromEntries(["neighbour", "used", "way", "peer", "stems"].map((k) => [k, [[], []]]));
    const push = (key, path, hex) => {
      const c = new THREE.Color(hex);
      for (let k = 0; k < path.length - 1; k += 1) {
        sets[key][0].push(...path[k].toArray(), ...path[k + 1].toArray());
        sets[key][1].push(c.r, c.g, c.b, c.r, c.g, c.b);
      }
    };
    const { focus } = this.state;
    const way = focus?.route?.path || [];
    const types = focus?.route?.types || [];
    this.beads = [];
    for (const link of this.state.links) {
      const a = this.anchor(link.a);
      const b = this.anchor(link.b);
      if (!a || !b) continue;
      const hop = way.findIndex((id, k) => k < way.length - 1 && types[k] === link.type && ((id === link.a && way[k + 1] === link.b) || (id === link.b && way[k + 1] === link.a)));
      const path = this.#route(link, a, b);
      if (link.used) {
        push(hop >= 0 ? "way" : "used", path, hop >= 0 ? WAY : LINK_COLORS[link.type]);
        const length = path.slice(1).reduce((sum, p, k) => sum + p.distanceTo(path[k]), 0);
        this.beads.push({ path, length, load: link.load, color: new THREE.Color(hop >= 0 ? WAY : LINK_COLORS[link.type]) });
      } else if (this.layers.neighbours && link.type === "mesh") push("neighbour", path, "#33474f");
      if (this.peer && this.selected && [link.a, link.b].includes(this.selected) && [link.a, link.b].includes(this.peer) && hop < 0) push("peer", path, "#bb3728");
    }
    for (const entry of this.devices.values()) {
      if (entry.data.kind !== "uav" || entry.data.agl < 6) continue;
      const foot = entry.at.clone().setY(entry.at.y - entry.data.agl);
      push("stems", [entry.at, foot], "#4d646c");
      for (let h = 50; h < entry.data.agl; h += 50) push("stems", [foot.clone().add({ x: -5, y: h, z: 0 }), foot.clone().add({ x: 5, y: h, z: 0 })], "#4d646c");
    }
    Object.entries(sets).forEach(([key, [points, colors]]) => this.lines[key].set(points, colors));
  }

  #spokes() {
    const points = [];
    const colors = [];
    const index = this.crowd?.stations.indexOf(this.selected) ?? -1;
    const from = this.anchor(this.selected);
    if (this.layers.spokes && index >= 0 && from) {
      const [near, far] = [new THREE.Color("#2f9a7c"), new THREE.Color("#8fc9b4")];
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
    if (name === "spokes") this.#spokes();
    if (this.state) this.#network();
  }

  // -- camera -------------------------------------------------------------------
  /** The opening view: lake or sea in front where there is one, hills behind, and no ridge in between. */
  home(animate = false) {
    const { half, size } = this.ground;
    const target = new THREE.Vector3(0, this.ground.at(half, half) + 30, 0);
    const reach = size * 0.86;
    const relief = this.ground.height.reduce((a, b) => Math.max(a, b), 0);
    const lift = size * (relief > 500 ? 0.52 : 0.37); // look down into gorges, along plains
    let best = null;
    for (let k = 0; k < 24; k += 1) {
      const a = (k / 24) * Math.PI * 2;
      const [dx, dy] = [Math.sin(a) * reach, Math.cos(a) * reach];
      const eye = target.y + lift;
      let clear = 1e9;
      let behind = 0;
      for (let t = 0.12; t <= 1; t += 0.04) clear = Math.min(clear, target.y + (eye - target.y) * t - this.ground.at(half + dx * t, half + dy * t));
      for (let t = 0.3; t < 1.1; t += 0.1) behind = Math.max(behind, this.ground.at(half - dx * t, half - dy * t));
      const water = this.payload.water_level !== null && this.ground.at(half + dx * 0.55, half + dy * 0.55) < this.payload.water_level ? 160 : 0;
      const score = Math.min(clear, 60) * 4 + Math.min(behind, 600) * 0.35 + water + Math.cos(a - Math.PI * 0.78) * 45; // a light preference for the south-east
      if (!best || score > best.score) best = { score, dx, dy };
    }
    const eye = target.clone().add(new THREE.Vector3(best.dx, lift, -best.dy));
    this.view = new THREE.Vector3(-best.dx, 0, best.dy).normalize(); // satellites are drawn above the far side of this view
    eye.y = Math.max(eye.y, this.ground.at(half + best.dx, half + best.dy) + 120);
    if (animate) this.fly(eye, target);
    else {
      this.camera.position.copy(eye);
      this.controls.target.copy(target);
      this.controls.update();
    }
  }

  top() {
    const level = this.ground.at(this.ground.half, this.ground.half);
    this.fly(new THREE.Vector3(0, level + this.payload.size * 1.95, 1), new THREE.Vector3(0, level, 0));
  }

  focus(id, move = true) {
    this.selected = id;
    this.#spokes();
    if (this.state) this.#network();
    const target = this.anchor(id);
    if (!target || !move) return;
    const offset = this.camera.position.clone().sub(this.controls.target);
    const distance = THREE.MathUtils.clamp(offset.length(), 520, 1150);
    offset.setLength(distance);
    offset.y = THREE.MathUtils.clamp(offset.y, distance * 0.36, distance * 0.7);
    this.fly(target.clone().add(offset), target);
  }

  fly(eye, target) {
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.flight = { from: [this.camera.position.clone(), this.controls.target.clone()], to: [eye, target], t: still ? 1 : 0 };
  }

  heading() {
    const d = this.controls.target.clone().sub(this.camera.position);
    return ((Math.atan2(d.x, -d.z) * 180) / Math.PI + 360) % 360;
  }

  /** Look through the selected device.  Picture sharpness follows what its radio link can carry. */
  board(id) {
    this.boarded = id;
    this.controls.enabled = !id;
    this.camera.fov = id ? 62 : 32;
    this.camera.updateProjectionMatrix();
    if (!id) {
      this.sharpness = null;
      this.#ratio();
      this.focus(this.selected);
    }
  }

  setSharpness(height) {
    if (!this.boarded || height === this.sharpness) return;
    this.sharpness = height;
    this.#ratio();
  }

  // -- pointer: select, probe, drag ----------------------------------------------------
  groundHit(px, py) {
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2((px / this.width) * 2 - 1, 1 - (py / this.height) * 2), this.camera);
    const { origin, direction } = ray.ray;
    if (direction.y > -0.01) return null;
    let level = 4;
    let point = null;
    for (let k = 0; k < 6; k += 1) {
      point = this.ground.toWorld(origin.clone().addScaledVector(direction, (level - origin.y) / direction.y));
      level = this.ground.at(point.x, point.y);
    }
    const inside = point.x > 0 && point.y > 0 && point.x < this.payload.size && point.y < this.payload.size;
    return inside ? { x: point.x, y: point.y, z: level } : null;
  }

  #nearest(px, py, reach = 28) {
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
          if (!this.boarded && e.pointerType === "mouse") this.canvas.style.cursor = this.placing ? "crosshair" : this.#nearest(px, py) ? "pointer" : "grab";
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
        if (this.placing) {
          const hit = this.groundHit(px, py);
          if (hit) this.callbacks.onPlace?.(hit);
        } else if (done.id) this.callbacks.onSelect?.(done.id);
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
    const c = new THREE.Color("#1b6280");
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
  #ratio() {
    const full = Math.min(window.devicePixelRatio || 1, 1.75);
    this.renderer.setPixelRatio(this.sharpness ? Math.min(this.sharpness / this.height, full) : full);
    this.renderer.setSize(this.width, this.height, false);
  }

  resize(width, height) {
    if (!width || !height) return;
    Object.assign(this, { width, height });
    this.#ratio();
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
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

  #frame(dt) {
    const now = this.clock.elapsedTime;
    const ease = 1 - Math.exp(-dt * 6);
    const pixel = (point) => (2 * Math.tan((this.camera.fov * Math.PI) / 360) * this.camera.position.distanceTo(point)) / Math.max(this.height, 1);
    for (const [id, entry] of this.devices) {
      const { group, data, at, goal } = entry;
      at.lerp(goal, ease);
      const wanted = (data.heading * Math.PI) / 180;
      entry.heading += Math.atan2(Math.sin(wanted - entry.heading), Math.cos(wanted - entry.heading)) * ease;
      const { model, spec } = group.userData;
      group.position.copy(at);
      model.scale.setScalar(Math.max(spec.scale, (spec.floor * pixel(at)) / spec.reach));
      model.rotation.y = -entry.heading + Math.PI;
      model.visible = id !== this.boarded && (data.kind === "core" || data.status !== "standby");
      model.userData.spin?.forEach((blade, k) => { blade.rotation.y = data.agl > 2 ? now * 38 + k : 0; });
    }
    const chosen = this.devices.get(this.selected);
    this.halo.visible = Boolean(chosen) && !this.boarded;
    if (chosen) {
      const foot = chosen.data.kind === "uav" ? chosen.at.y - chosen.data.agl + 1.5 : chosen.at.y + 1.5;
      this.halo.position.set(chosen.at.x, foot, chosen.at.z);
      this.halo.scale.setScalar(Math.max(20 * pixel(this.halo.position), 10) * (1 + 0.06 * Math.sin(now * 3)));
    }
    [this.spot, this.ghost].forEach((m) => m.visible && m.scale.setScalar(Math.max(12 * pixel(m.position), 7)));
    const size = this.payload.size;
    const level = this.controls ? this.ground.at(this.ground.half, this.ground.half) : 0;
    const across = new THREE.Vector3(-this.view.z, 0, this.view.x);
    this.orbit.geo.position.copy(this.view).multiplyScalar(size * 0.3).addScaledVector(across, size * 0.36).setY(level + size * 0.3);
    this.orbit.leo.position.copy(this.view).multiplyScalar(size * 0.34).addScaledVector(across, Math.sin(now / 26) * size * 0.3).setY(level + size * 0.27);
    const linked = new Set(this.state?.links.filter((l) => l.used).map((l) => l.type));
    this.orbit.geo.visible = linked.has("geo") || this.state?.devices.some((d) => d.working && d.radios.includes("geo") && d.kind !== "core") || false;
    this.orbit.leo.visible = linked.has("leo");
    if (this.state && (this.count = (this.count || 0) + 1) % 2 === 0) this.#network();
    if (this.count % 14 === 0) this.#spokes();
    this.#flow(now);
    if (this.boarded) this.#aboard(ease);
    else {
      if (this.flight) {
        const f = this.flight;
        f.t = Math.min(f.t + dt / 1.25, 1);
        const s = f.t * f.t * (3 - 2 * f.t);
        this.camera.position.lerpVectors(f.from[0], f.to[0], s);
        this.controls.target.lerpVectors(f.from[1], f.to[1], s);
        if (f.t >= 1) this.flight = null;
      }
      this.controls.update();
      const { x, y } = this.ground.toWorld(this.camera.position);
      this.camera.position.y = Math.max(this.camera.position.y, this.ground.at(x, y) + 8);
    }
    this.field.tick(dt, now);
    this.city.userData.tick(dt);
    this.rain.userData.tick(this.camera, now, this.rainRate);
    this.renderer.render(this.scene, this.camera);
    this.callbacks.onFrame?.(now);
  }

  #aboard(ease) {
    const entry = this.devices.get(this.boarded);
    if (!entry) return;
    const eye = this.anchor(this.boarded);
    const pitch = entry.data.kind === "uav" ? 0.3 : 0.06;
    this.camera.position.lerp(eye, Math.min(1, ease * 2.5));
    this.camera.lookAt(this.camera.position.x + Math.sin(entry.heading) * 100, this.camera.position.y - Math.tan(pitch) * 100, this.camera.position.z - Math.cos(entry.heading) * 100);
  }

  // Beads travel both ways; how many there are tells how much traffic the link carries.
  #flow(now) {
    const position = [];
    const tint = [];
    const point = new THREE.Vector3();
    for (const { path, length, load, color } of this.beads) {
      const count = Math.min(Math.max(Math.round((Math.log2(1 + load) / 7) * (length / SPAN) * 0.5), 1), 16);
      for (let k = 0; k < count * 2; k += 1) {
        const back = k % 2 === 1;
        let s = (((Math.floor(k / 2) + (back ? 0.5 : 0)) / count + (now * 210) / length) % 1) * length;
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
    this.unbind();
    this.controls.dispose();
    this.field.dispose();
    this.city.userData.live.dispose();
    this.terrain.userData.plan.dispose();
    this.scene.traverse((o) => {
      o.geometry?.dispose();
      (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => m?.dispose?.());
    });
    this.renderer.dispose();
  }
}

export const unpackField = (message) => ({ n: message.n, data: decodeUint8(message.data), area: message.area });
export const unpackUsers = (message) => ({ n: message.n, xy: decodeUint16(message.xy), level: decodeUint8(message.level), serving: decodeUint8(message.serving), stations: message.stations, rescuers: new Set(message.rescuer), house: decodeRaw16(message.house) });
