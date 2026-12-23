// The ground: satellite colour at large, photographed surfaces close up, streets with their markings.
import * as THREE from "three";
import { decodeInt16, decodeUint8, mulberry } from "../geo.js";
import { SURFACE as S, SURFACE_SIZE } from "./assets.js";
import { BUMP, surfaceMaterial } from "./shader.js";

/** Terrain, open water and skyline of the 24 km around the work area. */
export class Surroundings {
  constructor(raw, ground) {
    const { terrain, water, skyline, span } = raw;
    Object.assign(this, { n: terrain.n, span, step: span / (terrain.n - 1), half: span / 2, ground, skyline: { ...skyline, cells: decodeUint8(skyline.data) } });
    this.height = decodeInt16(terrain.data, 10);
    const packed = decodeUint8(water.data);
    this.wetN = water.n;
    this.wet = new Uint8Array(water.n * water.n);
    for (let k = 0; k < this.wet.length; k += 1) this.wet[k] = (packed[k >> 3] >> (7 - (k & 7))) & 1 ? 255 : 0;
  }

  /** Height by scene coordinates: x east, y north, both from the centre. */
  at(x, y) {
    const u = Math.min(Math.max((x + this.half) / this.step, 0), this.n - 1.001);
    const v = Math.min(Math.max((y + this.half) / this.step, 0), this.n - 1.001);
    const [i, j] = [u | 0, v | 0];
    const [a, b, h, n] = [u - i, v - j, this.height, this.n];
    return (h[j * n + i] * (1 - a) + h[j * n + i + 1] * a) * (1 - b) + (h[(j + 1) * n + i] * (1 - a) + h[(j + 1) * n + i + 1] * a) * b;
  }

  isWet(x, y) {
    const [i, j] = [Math.floor(((x + this.half) / this.span) * this.wetN), Math.floor(((y + this.half) / this.span) * this.wetN)];
    return i >= 0 && j >= 0 && i < this.wetN && j < this.wetN && this.wet[j * this.wetN + i] > 0;
  }
}

const PAPER = 3072;
/** Land use as weights.  First sheet: asphalt, green, bare soil.  Second: sand, woodland, farmland. */
function plan(payload) {
  const sheet = () => {
    const canvas = Object.assign(document.createElement("canvas"), { width: PAPER, height: PAPER });
    const c = canvas.getContext("2d");
    c.fillStyle = "#000";
    c.fillRect(0, 0, PAPER, PAPER);
    const k = PAPER / payload.size;
    c.setTransform(k, 0, 0, -k, 0, PAPER);
    c.lineJoin = c.lineCap = "round";
    return [canvas, c];
  };
  const [first, a] = sheet();
  const [second, b] = sheet();
  const load = (group) => ({ ...group, points: decodeInt16(group.points, 10) });
  const trace = (c, source, index) => {
    c.beginPath();
    for (let q = source.offsets[index]; q < source.offsets[index + 1]; q += 1) c.lineTo(source.points[q * 2], source.points[q * 2 + 1]);
  };
  const areas = load(payload.areas);
  const INK = { park: [a, "#00ff00"], pitch: [a, "#00c000"], field: [b, "#0000ff"], sand: [b, "#ff0000"] };
  areas.kind.forEach((kind, n) => {
    if (!INK[kind]) return;
    const [c, tint] = INK[kind];
    trace(c, areas, n);
    c.closePath();
    c.fillStyle = tint;
    c.fill();
  });
  const rivers = load(payload.rivers);
  rivers.width.forEach((width, n) => { trace(a, rivers, n); a.lineWidth = width + 9; a.strokeStyle = "#006a40"; a.stroke(); a.lineWidth = width + 2; a.strokeStyle = "#0000ff"; a.stroke(); });
  const roads = load(payload.roads);
  roads.width.forEach((width, n) => { if (roads.bridge[n]) return; trace(a, roads, n); a.lineWidth = width; a.strokeStyle = "#ff0000"; a.stroke(); });
  if (payload.dike) {
    b.beginPath();
    payload.dike.forEach(([x, y]) => b.lineTo(x, y));
    b.lineWidth = 9;
    b.strokeStyle = "#ff0000";
    b.stroke();
  }
  return [first, second].map((canvas) => Object.assign(new THREE.CanvasTexture(canvas), { anisotropy: 8, colorSpace: THREE.NoColorSpace }));
}

/** Landslides painted with their arrival time, so one number moves all fronts. */
export function scarTexture(payload, slides) {
  const side = 1536;
  const canvas = Object.assign(document.createElement("canvas"), { width: side, height: side });
  const c = canvas.getContext("2d");
  c.fillStyle = "#000";
  c.fillRect(0, 0, side, side);
  const k = side / payload.size;
  c.setTransform(k, 0, 0, -k, 0, side);
  c.lineCap = "round";
  slides.forEach((path) => {
    for (let q = path.length - 1; q > 0; q -= 1) {
      const t = Math.round(60 + (195 * q) / path.length);
      c.strokeStyle = `rgb(${256 - t + 59},0,0)`;
      c.lineWidth = path[q][2];
      c.beginPath();
      c.moveTo(path[q - 1][0], path[q - 1][1]);
      c.lineTo(path[q][0], path[q][1]);
      c.stroke();
    }
  });
  return Object.assign(new THREE.CanvasTexture(canvas), { colorSpace: THREE.NoColorSpace });
}

const PARS = `
uniform sampler2DArray uSurface, uSurfaceDetail; uniform sampler2D uPlanA, uPlanB, uSatellite, uShade, uScar;
uniform float uTile[16]; uniform float uWet, uSize, uSpan, uTown, uSlide;
${BUMP}
struct Skin { vec3 c; vec3 d; };
Skin skin(int k, vec2 p, float turn){
  vec2 q = p / uTile[k]; float s = float(k);
  vec2 r = mat2(0.8, -0.6, 0.6, 0.8) * p / (uTile[k] * 2.7) + 0.37;
  float mixing = smoothstep(0.35, 0.65, noise2(p * 0.031 + s));
  Skin a; a.c = mix(texture(uSurface, vec3(q, s)).rgb, texture(uSurface, vec3(r, s)).rgb, mixing);
  a.d = mix(texture(uSurfaceDetail, vec3(q, s)).rgb, texture(uSurfaceDetail, vec3(r, s)).rgb, mixing); return a; }
vec3 grain(vec3 c, int k){ // brightness pattern of a surface, with only a little of its own colour
  vec3 m = textureLod(uSurface, vec3(0.5, 0.5, float(k)), 9.0).rgb; float g = dot(c, vec3(0.333)) / max(dot(m, vec3(0.333)), 0.004); return mix(vec3(g), c / max(m, vec3(0.004)), 0.18); }
void lay(inout vec3 c, inout vec3 d, Skin s, float w){ c = mix(c, s.c, w); d = mix(d, s.d, w); }
`;
const SURFACE = `
{
  vec2 p = vec2(vWorld.x, -vWorld.z);
  vec2 spot = p / uSize + 0.5;
  bool inside = all(greaterThan(spot, vec2(0.0))) && all(lessThan(spot, vec2(1.0)));
  vec3 a = inside ? texture(uPlanA, spot).rgb : vec3(0.0), b = inside ? texture(uPlanB, spot).rgb : vec3(0.0);
  vec3 sat = texture(uSatellite, p / uSpan + 0.5).rgb;
  sat = mix(vec3(dot(sat, vec3(0.3, 0.55, 0.15))), sat, 0.82) * 1.15;
  float light = dot(sat, vec3(0.3, 0.55, 0.15));
  if (inside) sat = mix(vec3(light) * vec3(1.06, 1.0, 0.92), sat, 0.35 + 0.65 * smoothstep(0.0, 0.03, sat.g - max(sat.r, sat.b))); // roofs seen from orbit must not colour the soil
  float green = smoothstep(0.0, 0.022, sat.g - max(sat.r, sat.b * 1.05));
  float slope = 1.0 - sNormal.y, patchy = cloud2(p * 0.021);
  float away = length(vWorld - cameraPosition);
  float town = inside ? uTown * (1.0 - smoothstep(0.45, 0.9, green) * smoothstep(0.012, 0.05, slope)) : 0.0;
  vec3 c, d;
  // land outside the town: what the satellite saw, with the grain of the matching surface
  Skin wood = skin(${S.canopy}, p, 0.0), turf = skin(${S.grass}, p, 0.0), soil = skin(${S.dirt}, p, 0.0);
  float forest = clamp(green * smoothstep(0.02, 0.10, slope + (light < 0.05 ? 0.05 : 0.0)), 0.0, 1.0);
  c = mix(grain(soil.c, ${S.dirt}), grain(turf.c, ${S.grass}), green); d = mix(soil.d, turf.d, green);
  c = mix(c, grain(wood.c, ${S.canopy}), forest); d = mix(d, wood.d, forest);
  c = clamp(c, 0.25, 2.6) * sat;
  if (town > 0.0) { // courtyards: concrete, paving and planted strips
    Skin yard = skin(${S.paving}, p, 0.0), slab = skin(${S.concrete}, p, 0.0);
    float planted = smoothstep(0.54, 0.62, cloud2(p * 0.047 + 3.0) * 0.8 + 0.12 * green + 0.1) * 0.85;
    vec3 y = mix(slab.c * 0.95, yard.c * 0.9, smoothstep(0.45, 0.55, noise2(p * 0.012 + 4.0))) * (0.66 + 0.6 * patchy) * mix(vec3(1.0), sat / max(light, 0.02), 0.2);
    vec3 e = mix(slab.d, yard.d, 0.5);
    y = mix(y, turf.c * 0.62, planted); e = mix(e, turf.d, planted);
    c = mix(c, y, town); d = mix(d, e, town);
  }
  lay(c, d, Skin(turf.c * (0.55 + 0.5 * patchy), turf.d), a.g * 0.96);
  lay(c, d, Skin(soil.c * 0.7, soil.d), a.b * 0.9);
  if (b.r > 0.01) { Skin sand = skin(${S.sand}, p, 0.0); lay(c, d, Skin(sand.c * 0.8, sand.d), b.r); }
  if (b.b > 0.01) { float rows = 0.5 + 0.5 * sin(p.x * 4.6 + 0.8 * noise2(p * 0.05)); c = mix(c, sat * grain(turf.c, ${S.grass}) * mix(1.0, 0.72 + 0.5 * rows, 1.0 - smoothstep(60.0, 340.0, away)), b.b); }
  if (slope > 0.16) { Skin rock = skin(${S.rock}, p + vWorld.y * 0.4, 0.0); float bare = smoothstep(0.26, 0.42, slope + 0.10 * patchy) * (1.0 - 0.75 * forest); lay(c, d, Skin(rock.c * 0.75, rock.d), bare); }
  if (a.r > 0.01) { Skin road = skin(${S.asphalt}, p, 0.0); lay(c, d, Skin(road.c * 0.62, road.d), a.r); }
  float scar = inside ? texture(uScar, spot).r : 0.0;
  if (scar > 0.02) {
    float open = smoothstep(1.0 - uSlide - 0.03, 1.0 - uSlide + 0.03, scar * 0.98 + 0.05) * smoothstep(0.02, 0.2, scar) * step(0.001, uSlide);
    float edge = open * smoothstep(0.25, 0.5, open * 0.7 + 0.5 * noise2(p * 0.12));
    Skin fresh = skin(${S.debris}, p * 0.55, 0.0);
    lay(c, d, Skin(mix(soil.c * vec3(0.95, 0.78, 0.60), fresh.c * vec3(0.92, 0.80, 0.66), 0.45 + 0.4 * noise2(p * 0.09)), fresh.d), edge);
    forest *= 1.0 - edge;
  }
  float shade = inside ? texture(uShade, spot).r : 1.0;
  float hard = max(a.r, town * (1.0 - a.g));
  float puddle = uWet * hard * smoothstep(0.60, 0.70, cloud2(p * 0.085 + 11.0)) * smoothstep(0.03, 0.0, slope) * (1.0 - 0.75 * smoothstep(250.0, 900.0, away));
  c *= mix(1.0, mix(0.82, 0.62, hard), uWet);
  sRough = mix(d.b, mix(0.74, 0.52, hard), uWet * 0.85); sShine = 0.022;
  sNormal = bump(sNormal, vec3(1, 0, 0), vec3(0, 0, -1), d.rg, mix(0.9, 1.1, forest));
  sNormal = normalize(mix(sNormal, normalize(vFace), puddle * 0.95));
  sRough = mix(sRough, 0.045, puddle); c *= 1.0 - 0.5 * puddle;
  sOcclude = shade * mix(1.0, 0.8, forest);
  diffuseColor.rgb = c * mix(0.55, 1.0, shade);
}
`;

function groundMaterial(uniforms) {
  return surfaceMaterial({ name: "land", uniforms: { ...uniforms, uTile: { value: SURFACE_SIZE } }, pars: PARS, surface: SURFACE });
}

function grid(n, place, skip) {
  const position = new Float32Array(n * n * 3);
  for (let j = 0; j < n; j += 1) for (let i = 0; i < n; i += 1) position.set(place(i, j), (j * n + i) * 3);
  const index = [];
  for (let j = 0; j < n - 1; j += 1) for (let i = 0; i < n - 1; i += 1) {
    if (skip?.(i, j)) continue;
    const k = j * n + i;
    index.push(k, k + 1, k + n, k + 1, k + n + 1, k + n);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
  geometry.setIndex(n * n > 65535 ? new THREE.BufferAttribute(new Uint32Array(index), 1) : index);
  geometry.computeVertexNormals();
  return geometry;
}

export function buildLand(payload, ground, around, uniforms) {
  const [first, second] = plan(payload);
  Object.assign(uniforms, { uPlanA: { value: first }, uPlanB: { value: second }, uSize: { value: payload.size }, uSpan: { value: around.span }, uTown: { value: ["rainstorm", "typhoon"].includes(payload.disaster) ? 1 : 0 } });
  const material = groundMaterial(uniforms);
  const { n, origin, step, half, height } = ground;
  const last = n - 1;
  // the surveyed terrain meets the coarse one along its rim
  const near = new THREE.Mesh(grid(n, (i, j) => {
    const [x, y] = [origin + i * step - half, origin + j * step - half];
    const rim = Math.min(i, j, last - i, last - j) / 14;
    const wide = around.at(x, y);
    const sunk = around.isWet(x, y) ? Math.min(wide, (payload.water_level ?? 0) - 4) : wide;
    return [x, rim < 1 ? sunk + (height[j * n + i] - sunk) * rim : height[j * n + i], -y];
  }), material);
  near.receiveShadow = true;
  const [low, high] = [origin - half, origin + last * step - half];
  const far = new THREE.Mesh(grid(around.n, (i, j) => {
    const [x, y] = [i * around.step - around.half, j * around.step - around.half];
    const z = around.at(x, y);
    const under = x > low + 60 && x < high - 60 && y > low + 60 && y < high - 60;
    return [x, (around.isWet(x, y) ? Math.min(z, (payload.water_level ?? 0) - 4) : payload.dike ? Math.min(z, (payload.water_level ?? 0) + 3) : z) - (under ? 40 : 1.2), -y];
  }, (i, j) => {
    const [x, y] = [i * around.step - around.half, j * around.step - around.half];
    return x > low + 90 && x < high - 165 && y > low + 90 && y < high - 165;
  }), material);
  const group = new THREE.Group();
  group.add(near, far);
  group.userData = { near, far };
  return group;
}

// -- streets -------------------------------------------------------------------------

const STREET = `
{
  float u = vRoad.x, v = vRoad.y, w = vRoad.z, total = vRoad.w;
  vec2 p = vec2(vWorld.x, -vWorld.z);
  float layer = vKind.y > 0.5 ? ${S.paving}.0 : ${S.asphalt}.0;
  vec2 at = p / uTile[int(layer)];
  vec3 c = texture(uSurface, vec3(at, layer)).rgb, d = texture(uSurfaceDetail, vec3(at, layer)).rgb;
  float patchy = cloud2(p * 0.05);
  if (vKind.y > 0.5) { c *= 0.7 + 0.3 * patchy; float kerb = smoothstep(0.34, 0.28, abs(abs(u) - (w * 0.5 - 2.35))); c = mix(c, vec3(0.42), kerb * 0.8); }
  else {
    c *= 0.52 + 0.34 * patchy;
    float worn = smoothstep(0.75, 0.30, cloud2(p * 0.6 + 5.0)), lane = max(floor(w / 3.4 + 0.3), 1.0), wide = w / lane;
    float px = max(fwidth(u), 0.001), py = max(fwidth(v), 0.001), show = 1.0 - smoothstep(0.35, 1.3, px);
    float paintLine = 0.0; vec3 tint = vec3(0.72);
    float end = min(v, total - v);
    float zebra = vKind.z > 0.5 && (v < total * 0.5 ? vKind.z != 2.0 : vKind.z != 1.0) ? step(1.5, end) * step(end, 5.5) : 0.0;
    float clear = step(8.0, end) + (vKind.z < 0.5 ? 1.0 : 0.0);
    if (lane > 1.5) {
      float f = abs(fract(u / wide + (mod(lane, 2.0) < 0.5 ? 0.0 : 0.5) + 0.5) - 0.5) * wide;
      float dash = smoothstep(0.0, 0.02, fract(v / 15.0) - 0.0) * (1.0 - smoothstep(0.40, 0.42, fract(v / 15.0)));
      float inner = step(abs(u), w * 0.5 - 1.6);
      paintLine = (1.0 - smoothstep(0.07, 0.07 + px, f)) * inner * dash * min(clear, 1.0);
      if (vKind.x < 0.5 && w > 8.5) { float mid = 1.0 - smoothstep(0.06, 0.06 + px, abs(abs(u) - 0.16)); if (mid > 0.01) { paintLine = max(paintLine, mid * min(clear, 1.0)); tint = vec3(0.62, 0.43, 0.10); } }
      paintLine = max(paintLine, 1.0 - smoothstep(0.07, 0.07 + px, abs(abs(u) - (w * 0.5 - 0.45))));
    }
    if (w > 8.0) paintLine = max(paintLine, zebra * step(0.5, fract(u / 1.1)) * step(abs(u), w * 0.5 - 0.7));
    if (vKind.z > 0.5 && w > 8.0) paintLine = max(paintLine, step(7.0, end) * step(end, 7.4) * step(abs(u), w * 0.5 - 0.6));
    c = mix(c, tint, paintLine * show * (0.45 + 0.4 * worn));
    float track = smoothstep(0.55, 0.0, abs(abs(fract(u / wide) - 0.5) - 0.24) * wide); c *= 1.0 - 0.12 * track;
  }
  float shade = texture(uShade, p / uSize + 0.5).r;
  float puddle = uWet * smoothstep(0.55, 0.68, cloud2(p * 0.085 + 11.0) + 0.05 * smoothstep(0.4, 0.5, abs(u) / w)) * (1.0 - 0.7 * smoothstep(250.0, 900.0, length(vWorld - cameraPosition)));
  c *= mix(1.0, 0.5, uWet) * (1.0 - 0.45 * puddle);
  sRough = mix(mix(d.b, 0.42, uWet), 0.05, puddle); sShine = 0.026;
  sNormal = normalize(mix(bump(sNormal, vec3(1, 0, 0), vec3(0, 0, -1), d.rg, 0.8), sNormal, puddle * 0.95));
  sOcclude = shade; diffuseColor.rgb = c * mix(0.55, 1.0, shade);
}
`;

export function buildStreets(payload, ground, uniforms) {
  const { points: raw, offsets, width, bridge } = payload.roads;
  const kindOf = payload.roads.class;
  const points = decodeInt16(raw, 10);
  const meet = new Map();
  const key = (q) => `${Math.round(points[q * 2])},${Math.round(points[q * 2 + 1])}`;
  const lifted = new Map();
  width.forEach((_, r) => {
    for (let q = offsets[r]; q < offsets[r + 1]; q += 1) meet.set(key(q), (meet.get(key(q)) || 0) + (q === offsets[r] || q === offsets[r + 1] - 1 ? 1 : 2));
    if (bridge[r]) [offsets[r], offsets[r + 1] - 1].forEach((q) => lifted.set(key(q), (lifted.get(key(q)) || 0) + 1));
  });
  const [position, road, kind, index] = [[], [], [], []];
  const piers = [];
  const town = uniforms.uTown.value > 0.5;
  const ribbon = (line, wide, info, lift, heights) => {
    let along = 0;
    const total = line.slice(1).reduce((sum, p, k) => sum + Math.hypot(p[0] - line[k][0], p[1] - line[k][1]), 0);
    line.forEach(([x, y], k) => {
      const [px, py] = line[Math.max(k - 1, 0)];
      const [nx, ny] = line[Math.min(k + 1, line.length - 1)];
      const reach = Math.hypot(nx - px, ny - py) || 1;
      const [sx, sy] = [-(ny - py) / reach, (nx - px) / reach];
      if (k) along += Math.hypot(x - px, y - py);
      const cross = wide > 16 ? [-1, 0, 1] : [-1, 1];
      cross.forEach((s) => {
        const [ex, ey] = [x + (sx * s * wide) / 2, y + (sy * s * wide) / 2];
        position.push(...ground.toScene(ex, ey, heights ? heights[k] + 0.05 : ground.at(ex, ey) + lift));
        road.push((s * wide) / 2, along, wide, total);
        kind.push(...info);
      });
      if (k) { const m = cross.length; const now = position.length / 3 - m; for (let s = 0; s < m - 1; s += 1) index.push(now - m + s, now + s, now - m + s + 1, now - m + s + 1, now + s, now + s + 1); }
    });
    return total;
  };
  width.forEach((wide, r) => {
    const line = [];
    for (let q = offsets[r]; q < offsets[r + 1]; q += 1) {
      const at = [points[q * 2], points[q * 2 + 1]];
      const from = line.at(-1);
      if (from) { const gap = Math.hypot(at[0] - from[0], at[1] - from[1]); if (gap < 0.3) continue; const parts = Math.ceil(gap / 9); for (let s = 1; s < parts; s += 1) line.push([from[0] + ((at[0] - from[0]) * s) / parts, from[1] + ((at[1] - from[1]) * s) / parts]); }
      line.push(at);
    }
    if (line.length < 2) return;
    const junction = [offsets[r], offsets[r + 1] - 1].map((q) => meet.get(key(q)) > 2);
    const major = ["trunk", "primary", "motorway"].includes(kindOf[r]) ? 1 : 0;
    const flags = [major, 0, junction[0] && junction[1] ? 3 : junction[0] ? 1 : junction[1] ? 2 : 0];
    if (bridge[r]) { // decks rise from the ends that touch the ground
      const level = Math.max(...line.map(([x, y]) => ground.at(x, y))) + (payload.disaster === "rainstorm" ? 7.5 : 4.5);
      let along = 0;
      const total = line.slice(1).reduce((sum, p, k) => sum + Math.hypot(p[0] - line[k][0], p[1] - line[k][1]), 0);
      const ends = [offsets[r], offsets[r + 1] - 1].map((q) => lifted.get(key(q)) > 1);
      const heights = line.map(([x, y], k) => {
        if (k) along += Math.hypot(x - line[k - 1][0], y - line[k - 1][1]);
        const ramp = Math.min(Math.max(total * 0.35, 20), 90);
        const s = Math.min(ends[0] ? 1 : along / ramp, ends[1] ? 1 : (total - along) / ramp, 1);
        return ground.at(x, y) + 0.3 + (level - ground.at(x, y)) * s * s * (3 - 2 * s);
      });
      ribbon(line, wide, flags, 0, heights);
      [-1, 1].forEach((side) => { // parapet
        let base = position.length / 3;
        line.forEach(([x, y], k) => {
          const [px, py] = line[Math.max(k - 1, 0)];
          const [nx, ny] = line[Math.min(k + 1, line.length - 1)];
          const reach = Math.hypot(nx - px, ny - py) || 1;
          const [ex, ey] = [x - ((ny - py) / reach) * side * wide * 0.5, y + ((nx - px) / reach) * side * wide * 0.5];
          [heights[k] - 1.3, heights[k] + 0.9].forEach((z) => { position.push(...ground.toScene(ex, ey, z)); road.push(0, 3, 4, 9); kind.push(1, 1, 0); });
          if (k) { index.push(base, base + 1, base + 2, base + 1, base + 3, base + 2); base += 2; }
          if (side > 0 && k % 4 === 2 && heights[k] - ground.at(x, y) > 3.5) piers.push([x, y, ground.at(x, y), heights[k] - 1.2, wide]);
        });
      });
      return;
    }
    if (town && wide >= 7) ribbon(line, wide + 4.8, [0, 1, 0], 0.10 + (r % 7) * 0.002);
    ribbon(line, wide, flags, 0.2 + wide * 0.004 + (r % 11) * 0.003);
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
  geometry.setAttribute("aRoad", new THREE.Float32BufferAttribute(road, 4));
  geometry.setAttribute("aKind", new THREE.Float32BufferAttribute(kind, 3));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, surfaceMaterial({ name: "street", side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3, uniforms: { ...uniforms, uTile: { value: SURFACE_SIZE } },
    vertexPars: "attribute vec4 aRoad; attribute vec3 aKind; varying vec4 vRoad; flat varying vec3 vKind;", vertex: "vRoad = aRoad; vKind = aKind;",
    pars: `varying vec4 vRoad; flat varying vec3 vKind; uniform sampler2DArray uSurface, uSurfaceDetail; uniform sampler2D uShade; uniform float uTile[16]; uniform float uWet, uSize;\n${BUMP}`, surface: STREET }));
  mesh.receiveShadow = true;
  const group = new THREE.Group();
  group.add(mesh);
  if (piers.length) {
    const columns = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1.1, 1, 10), new THREE.MeshStandardMaterial({ color: "#77797a", roughness: 0.9 }), piers.length);
    const m = new THREE.Matrix4();
    piers.forEach(([x, y, low, high, wide], k) => { const [sx, , sz] = ground.toScene(x, y); m.makeScale(Math.min(wide * 0.09, 1.3), high - low + 1, Math.min(wide * 0.09, 1.3)).setPosition(sx, (high + low) / 2 - 0.5, sz); columns.setMatrixAt(k, m); });
    columns.castShadow = true;
    group.add(columns);
  }
  return group;
}

/** Sky visibility on the ground, swept once from the roof heights: narrow yards are darker than squares. */
export function bakeShade(renderer, payload, ground, city) {
  const side = 2048;
  const make = (type, format) => new THREE.WebGLRenderTarget(side, side, { type, format, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false });
  const tops = new THREE.WebGLRenderTarget(side, side, { type: THREE.HalfFloatType, format: THREE.RGBAFormat, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
  const out = make(THREE.UnsignedByteType, THREE.RGBAFormat);
  const half = payload.size / 2;
  const above = new THREE.OrthographicCamera(-half, half, half, -half, 1, 6000);
  above.position.set(0, 3000, 0);
  above.up.set(0, 0, -1);
  above.lookAt(0, 0, 0);
  above.updateMatrixWorld();
  const stage = new THREE.Scene();
  const heightOf = new THREE.ShaderMaterial({ side: THREE.DoubleSide, vertexShader: "varying float vY; void main(){ vY = position.y; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }", fragmentShader: "varying float vY; void main(){ gl_FragColor = vec4(vY, 0.0, 0.0, 1.0); }" });
  stage.add(new THREE.Mesh(city.geometry, heightOf));
  const kept = renderer.getRenderTarget();
  renderer.setRenderTarget(tops);
  renderer.setClearColor(0x000000, 0);
  renderer.clear();
  renderer.render(stage, above);
  const n = ground.n;
  const land = new THREE.DataTexture(Float32Array.from(ground.height), n, n, THREE.RedFormat, THREE.FloatType);
  land.minFilter = land.magFilter = THREE.NearestFilter;
  land.needsUpdate = true;
  const pass = new THREE.ShaderMaterial({ depthTest: false, uniforms: { uTops: { value: tops.texture }, uLand: { value: land }, uSize: { value: payload.size }, uOrigin: { value: ground.origin }, uStep: { value: ground.step }, uN: { value: n } },
    vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
    fragmentShader: `uniform sampler2D uTops, uLand; uniform float uSize, uOrigin, uStep; uniform float uN; varying vec2 vUv;
      float land(vec2 p){ vec2 q = clamp((p - uOrigin) / uStep, 0.0, uN - 1.001); ivec2 i = ivec2(q); vec2 f = fract(q);
        return mix(mix(texelFetch(uLand, i, 0).r, texelFetch(uLand, i + ivec2(1, 0), 0).r, f.x), mix(texelFetch(uLand, i + ivec2(0, 1), 0).r, texelFetch(uLand, i + ivec2(1, 1), 0).r, f.x), f.y); }
      void main(){ vec2 p = vUv * uSize; float base = land(p) + 0.4, open = 0.0;
        for (int k = 0; k < 14; k++) { float a = float(k) * 0.4488 + fract(sin(dot(vUv, vec2(127.1, 311.7))) * 43758.5) * 0.4488; vec2 dir = vec2(cos(a), sin(a)); float high = 0.0;
          for (int s = 0; s < 11; s++) { float reach = 1.6 * pow(1.52, float(s)); vec2 q = vUv + dir * reach / uSize; if (any(lessThan(q, vec2(0.0))) || any(greaterThan(q, vec2(1.0)))) break;
            vec4 top = texture2D(uTops, q); float h = max(top.a > 0.5 ? top.r : -1e3, land(q * uSize)); high = max(high, (h - base) / reach); }
          open += 1.0 / (1.0 + high * high) ; }
        gl_FragColor = vec4(vec3(pow(open / 14.0, 0.85)), 1.0); }` });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), pass);
  quad.frustumCulled = false;
  renderer.setRenderTarget(out);
  renderer.render(quad, new THREE.Camera());
  renderer.setRenderTarget(kept);
  tops.dispose();
  land.dispose();
  pass.dispose();
  heightOf.dispose();
  out.texture.anisotropy = 4;
  return out;
}

export const seeded = (payload, extra) => mulberry(payload.seed + extra);
