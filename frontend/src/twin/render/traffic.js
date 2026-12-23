// Cars: driving on an ordinary day, stranded in the rain, afloat in the flood.  And the people outdoors.
import * as THREE from "three";
import { decodeInt16, mulberry } from "../geo.js";
import { block, join, plain, tube } from "./clutter.js";

const PAINTS = ["#d9dbda", "#e6e7e4", "#c3c7c9", "#2a2d30", "#1d2022", "#5a5f63", "#8c9296", "#6e1f1c", "#1f3552", "#3b4a3f", "#a98f5c", "#7d8388"].map((c) => new THREE.Color(c));

/** Side view of the body, pressed out to the width of a car. */
function shell(points, width, hex, shine, taper = 1) {
  const shape = new THREE.Shape(points.map(([x, y]) => new THREE.Vector2(x, y)));
  const geometry = new THREE.ExtrudeGeometry(shape, { depth: width - 0.12, bevelEnabled: true, bevelSize: 0.06, bevelThickness: 0.06, bevelSegments: 1, curveSegments: 4 }).translate(0, 0, -(width - 0.12) / 2);
  const p = geometry.attributes.position;
  for (let k = 0; k < p.count; k += 1) if (p.getY(k) > 1.0) p.setZ(k, p.getZ(k) * taper);
  geometry.computeVertexNormals();
  const c = new THREE.Color(hex);
  geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(p.count * 3).map((_, k) => [c.r, c.g, c.b][k % 3]), 3));
  geometry.setAttribute("aShine", new THREE.BufferAttribute(new Float32Array(p.count).fill(shine), 1));
  geometry.deleteAttribute("uv");
  return geometry;
}
const wheels = (front, back, half) => [[front, half], [front, -half], [back, half], [back, -half]].map(([x, z]) => { const g = tube(0.33, 0.22, "#101213", 0, 0, 0, 0, 0.33, 10).rotateX(Math.PI / 2).translate(x, 0.33, z); return g; });
const lights = (x0, x1, y, half) => [block(0.05, 0.14, 0.36, "#d9d6c8", x1, y, half * 0.68, 0.8), block(0.05, 0.14, 0.36, "#d9d6c8", x1, y, -half * 0.68, 0.8), block(0.05, 0.14, 0.36, "#701511", x0, y + 0.05, half * 0.68, 0.6), block(0.05, 0.14, 0.36, "#701511", x0, y + 0.05, -half * 0.68, 0.6)];
const MODELS = [
  () => join([shell([[-2.25, 0.32], [2.25, 0.32], [2.28, 0.72], [1.25, 0.9], [-1.55, 0.94], [-2.28, 0.9]], 1.78, "#ffffff", 0.5), shell([[-1.75, 0.92], [1.2, 0.88], [0.42, 1.42], [-0.95, 1.44]], 1.62, "#0d1215", 0.95, 0.84), shell([[-0.98, 1.40], [0.44, 1.38], [0.30, 1.47], [-0.86, 1.48]], 1.38, "#ffffff", 0.5), ...wheels(1.4, -1.38, 0.8), ...lights(-2.31, 2.33, 0.68, 0.86)]),
  () => join([shell([[-2.28, 0.4], [2.25, 0.4], [2.3, 0.88], [1.35, 1.05], [-2.24, 1.08]], 1.86, "#ffffff", 0.5), shell([[-2.2, 1.06], [1.3, 1.03], [0.62, 1.62], [-2.05, 1.66]], 1.7, "#0d1215", 0.95, 0.88), shell([[-2.06, 1.62], [0.64, 1.58], [0.46, 1.71], [-1.94, 1.73]], 1.5, "#ffffff", 0.5), ...wheels(1.42, -1.42, 0.84), ...lights(-2.34, 2.35, 0.84, 0.9)]),
  () => join([shell([[-2.35, 0.4], [2.3, 0.4], [2.36, 1.0], [1.9, 1.2], [-2.35, 1.2]], 1.8, "#ffffff", 0.4), shell([[-2.3, 1.18], [1.88, 1.18], [1.42, 1.78], [-2.28, 1.82]], 1.7, "#12181b", 0.9, 0.95), shell([[-2.3, 1.78], [1.44, 1.74], [1.28, 1.92], [-2.24, 1.95]], 1.66, "#ffffff", 0.4), ...wheels(1.5, -1.5, 0.82), ...lights(-2.39, 2.41, 0.8, 0.9)]),
];

export class Traffic {
  constructor(payload, ground, uniforms, city) {
    Object.assign(this, { ground, size: payload.size, flood: null, pace: 0, dummy: new THREE.Object3D() });
    const random = mulberry(payload.seed + 21);
    const points = decodeInt16(payload.roads.points, 10);
    const { offsets, width, bridge } = payload.roads;
    const cars = [];
    const town = ["rainstorm", "typhoon"].includes(payload.disaster);
    const limit = town ? 2300 : 420;
    this.roads = width.map((wide, r) => {
      const line = [];
      let total = 0;
      for (let q = offsets[r]; q < offsets[r + 1]; q += 1) { const at = [points[q * 2], points[q * 2 + 1]]; if (line.length) total += Math.hypot(at[0] - line.at(-1)[0], at[1] - line.at(-1)[1]); line.push([...at, total]); }
      return { line, total, wide, bridge: bridge[r] };
    });
    const order = this.roads.map((_, r) => r).filter((r) => !this.roads[r].bridge && this.roads[r].wide >= 6 && this.roads[r].total > 25).sort(() => random() - 0.5);
    for (const r of order) {
      const { total, wide } = this.roads[r];
      for (let s = 8; s < total - 8; s += town ? 6.6 : 19) {
        [-1, 1].forEach((side) => {
          if (cars.length >= limit) return;
          const draw = random();
          if (draw < (town ? 0.20 : 0.10) && wide > 7) cars.push({ road: r, s: s + random() * 1.5, off: side * (wide / 2 - 1.05), face: side, moves: false });
          else if (draw > (town ? 0.86 : 0.93)) cars.push({ road: r, s: s + random() * 3, off: side * (wide > 13 ? wide * (random() < 0.5 ? 0.15 : 0.32) : wide * 0.23), face: side, moves: true, speed: 7 + random() * 7 });
        });
      }
    }
    // courtyards fill up with parked cars
    if (town) for (const b of city.records) {
      if (cars.length >= limit + 700) break;
      if (b.style !== 0 || b.area < 200 || random() < 0.35) continue;
      const sides = b.ring.map(([ax, ay], i) => { const [bx, by] = b.ring[(i + 1) % b.ring.length]; return [Math.hypot(bx - ax, by - ay), ax, ay, bx, by]; }).sort((p, q) => q[0] - p[0]);
      const [long, ax, ay, bx, by] = sides[random() < 0.5 ? 0 : 1];
      const [nx, ny] = [(by - ay) / long, -(bx - ax) / long];
      for (let s = 4; s < long - 3; s += 2.9 + random() * 2.2) if (random() < 0.55) { const [x, y] = [ax + ((bx - ax) * s) / long + nx * 4.6, ay + ((by - ay) * s) / long + ny * 4.6]; if (city.toStreet(x, y) > 3) cars.push({ x, y, angle: Math.atan2(ny, nx) + (random() < 0.5 ? Math.PI : 0), moves: false }); }
    }
    this.cars = cars.map((c) => ({ ...c, model: Math.floor(random() ** 1.3 * 3), tint: PAINTS[Math.floor(random() * PAINTS.length)], luck: random(), drift: [0, 0], spin: 0, lift: 0, tilt: 0 }));
    const material = plain("car", uniforms, { surface: "if (vShine > 0.3 && vShine < 0.7) { sRough = 0.22; sShine = 0.09; }" });
    this.meshes = MODELS.map((make, m) => {
      const list = this.cars.filter((c) => c.model === m);
      const mesh = new THREE.InstancedMesh(make(), material, Math.max(list.length, 1));
      mesh.count = list.length;
      list.forEach((c, k) => { c.slot = k; c.mesh = mesh; mesh.setColorAt(k, c.tint); });
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      return mesh;
    });
    this.group = new THREE.Group();
    this.group.add(...this.meshes);
    this.cars.forEach((c) => this.#place(c, 0));
    this.meshes.forEach((m) => { m.instanceMatrix.needsUpdate = true; });
  }

  #along(road, s) {
    const { line } = this.roads[road];
    let k = 1;
    while (k < line.length - 1 && line[k][2] < s) k += 1;
    const [a, b] = [line[k - 1], line[k]];
    const long = Math.max(b[2] - a[2], 0.01);
    const t = Math.min(Math.max((s - a[2]) / long, 0), 1);
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, (b[0] - a[0]) / long, (b[1] - a[1]) / long];
  }

  #place(c, dt) {
    let { x, y, angle } = c;
    if (c.road !== undefined) {
      const [px, py, dx, dy] = this.#along(c.road, c.s);
      [x, y, angle] = [px - dy * c.off, py + dx * c.off, Math.atan2(dy * -c.face, dx * -c.face)];
      if (c.face < 0) angle = Math.atan2(dy, dx);
    }
    x += c.drift[0];
    y += c.drift[1];
    const base = this.ground.at(x, y) + 0.24;
    let level = base;
    if (this.flood) {
      const water = this.flood.at(x, y);
      const afloat = water.depth > 0.5 + c.luck * 0.25;
      const want = afloat ? Math.max(water.level - 0.62 - c.luck * 0.25 - base, 0) : 0; // heavy engines ride low
      c.lift += (want - c.lift) * Math.min(dt * 0.8, 1);
      c.wet = water.depth > 0.12;
      if (afloat && dt) {
        const hold = Math.max(0, 1 - Math.hypot(...c.drift) / 9);
        c.spin += dt * 0.05 * (c.luck - 0.5) * 2 * hold;
        c.drift[0] += dt * 0.12 * hold * Math.cos(c.luck * 40);
        c.drift[1] += dt * 0.12 * hold * Math.sin(c.luck * 40);
        c.tilt = 0.10 + 0.05 * Math.sin(performance.now() / 900 + c.luck * 30);
      }
      if (water.depth > 2.6) level = -1e3; else level = base + c.lift; // far below the surface: out of sight
    }
    const { dummy } = this;
    dummy.position.set(...this.ground.toScene(x, y, level));
    dummy.rotation.set(0, angle + c.spin, c.lift > 0.1 ? -c.tilt : 0, "YXZ");
    dummy.updateMatrix();
    c.mesh.setMatrixAt(c.slot, dummy.matrix);
  }

  /** `flow` 1: ordinary traffic; 0: everything stands. */
  tick(dt, flow) {
    this.pace += (flow - this.pace) * Math.min(dt * 0.7, 1);
    this.turn = ((this.turn || 0) + 1) % 3;
    this.cars.forEach((c, k) => {
      const runs = c.moves && this.pace > 0.02 && !c.wet;
      if (runs) { const { total } = this.roads[c.road]; c.s += c.speed * dt * this.pace * (c.face < 0 ? 1 : -1); if (c.s > total) c.s = 0; if (c.s < 0) c.s = total; }
      if (runs || (c.wet && k % 3 === this.turn) || (this.flood?.fresh && !c.wet)) this.#place(c, runs ? dt : dt * 3);
    });
    if (this.flood) this.flood.fresh = false;
    this.meshes.forEach((m) => { m.instanceMatrix.needsUpdate = true; });
  }
}

/** Figures for everybody who is out in the open. */
export class Crowd {
  constructor(ground, uniforms, count) {
    this.ground = ground;
    const body = join([tube(0.17, 0.82, "#23282c", 0, 0.41, 0, 0, 0.2, 6), tube(0.24, 0.62, "#ffffff", 0, 1.12, 0, 0, 0.2, 7), tube(0.12, 0.26, "#a27b60", 0, 1.56, 0, 0, 0.11, 7), tube(0.16, 0.1, "#ffffff", 0, 1.7, 0, 0.1, 0.13, 7)]);
    this.mesh = new THREE.InstancedMesh(body, plain("person", uniforms), count);
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = true;
    this.mesh.count = 0;
    this.dummy = new THREE.Object3D();
  }

  set(people) {
    const { mesh, dummy } = this;
    mesh.count = Math.min(people.length, mesh.instanceMatrix.count);
    const tint = new THREE.Color();
    for (let k = 0; k < mesh.count; k += 1) {
      const p = people[k];
      dummy.position.set(...p.at);
      dummy.rotation.y = p.turn;
      dummy.scale.setScalar(p.team ? 1.12 : 1);
      dummy.updateMatrix();
      mesh.setMatrixAt(k, dummy.matrix);
      mesh.setColorAt(k, tint.set(p.team ? "#e2571c" : ["#4d6a86", "#8b8f92", "#6d3f3b", "#3f5a4a", "#b0a48a", "#2d3338"][k % 6]));
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }
}
