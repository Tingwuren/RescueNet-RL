// Buildings of the mapped footprints with photographic and drawn facades, their roofs, their damage and the skyline beyond.
import * as THREE from "three";
import { decodeInt16, decodeInt32, decodeRaw16, mulberry } from "../geo.js";
import { FACADE as F, FACADE_CELL, FACADE_SIZE, SURFACE as S, SURFACE_SIZE } from "./assets.js";
import { BUMP, surfaceMaterial } from "./shader.js";

const table = (values) => values.map(([a, b]) => new THREE.Vector2(a, b));
const RES = 0, OFFICE = 1, HOUSE = 2, INDUSTRIAL = 3, PUBLIC = 4, PODIUM = 5;
const SHOP = 4.2; // storey height of the ground-floor shops

const VERTEX_PARS = `
varying vec3 vWall; flat varying vec4 vLook; varying float vLift; flat varying vec4 vState; flat varying float vSeed;
#ifdef SKYLINE
  attribute vec4 aSpot; attribute vec4 aBox; attribute vec2 aSkin;
#else
  attribute vec3 aWall; attribute vec4 aLook; attribute float aId; uniform sampler2D uState;
#endif
`;
const VERTEX = `
#ifdef SKYLINE
  { vec3 q = position * aBox.xyz; float c = cos(aSpot.w), s = sin(aSpot.w);
    place = vec3(q.x * c + q.z * s, q.y, q.z * c - q.x * s) + aSpot.xyz;
    objectNormal = vec3(normal.x * c + normal.z * s, normal.y, normal.z * c - normal.x * s);
    float across = abs(normal.x) > 0.5 ? aBox.z : aBox.x;
    vWall = normal.y > 0.5 ? vec3(place.x, -1.0, 0.0) : vec3((uv.x) * across, q.y, across);
    vLook = vec4(aBox.w, aSkin.y, aSkin.x, aBox.y); vLift = q.y; vState = vec4(0.0, 0.55, 0.0, 0.0); vSeed = aSpot.x * 0.37 + aSpot.z; }
#else
  { int id = int(aId + 0.5); vState = texelFetch(uState, ivec2(id & 127, id >> 7), 0);
    vWall = aWall; vLook = aLook; vSeed = aId * 7.31;
    vLift = aWall.y < 0.0 ? aLook.w : aWall.y;
    float fall = vState.b;
    if (fall > 0.0) { // floors pancake, corners drop at different speeds
      float corner = fract(sin(dot(position.xz, vec2(12.9898, 78.233))) * 43758.5453);
      float left = mix(1.0, 0.10 + 0.22 * corner, smoothstep(0.0, 1.0, fall));
      place.y -= vLift * (1.0 - left);
      place.xz += (vec2(corner, fract(corner * 57.0)) - 0.5) * fall * min(vLift, 14.0) * 0.5;
    } }
#endif
`;
const PARS = `
varying vec3 vWall; flat varying vec4 vLook; varying float vLift; flat varying vec4 vState; flat varying float vSeed;
uniform sampler2DArray uFacade, uFacadeDetail, uSurface, uSurfaceDetail;
uniform vec2 uSize[16]; uniform vec2 uCell[16]; uniform float uTile[16]; uniform float uDusk, uWet, uTime;
${BUMP}
vec3 paintOf(float tone){ return tone < 0.2 ? vec3(1.06, 0.99, 0.88) : tone < 0.42 ? vec3(0.98, 1.0, 1.02) : tone < 0.6 ? vec3(1.04, 0.94, 0.84) : tone < 0.8 ? vec3(0.90, 0.94, 0.96) : vec3(0.93, 0.89, 0.80); }
`;
const SURFACE = `
{
  float harm = vState.r, tone = vLook.z;
  float grime = cloud2(vWorld.xz * 0.05 + vWorld.y * 0.09);
  if (vWall.y < -0.5) { // roofs
    int layer = int(vLook.y + 0.5);
    vec2 at = (vWall.y < -1.5 ? vWall.xz : vWorld.xz) / uTile[layer];
    vec4 c = texture(uSurface, vec3(at, float(layer))), d = texture(uSurfaceDetail, vec3(at, float(layer)));
    vec3 shade = c.rgb;
    if (layer == ${S.steel}) shade *= tone < 0.5 ? vec3(0.20, 0.36, 0.58) : tone < 0.72 ? vec3(0.86, 0.88, 0.88) : tone < 0.88 ? vec3(0.50, 0.24, 0.19) : vec3(0.42, 0.52, 0.50);
    else if (layer == ${S.concrete}) shade = mix(shade * (0.62 + 0.55 * tone), shade * vec3(0.45, 0.62, 0.50), step(0.86, tone) * 0.8) * (0.72 + 0.5 * grime);
    else shade *= 0.75 + 0.45 * tone;
    shade *= 0.8 + 0.35 * cloud2(vWorld.xz * 0.31 + tone * 40.0);
    diffuseColor.rgb = shade * mix(1.0, 0.74, uWet);
    sRough = mix(d.b, 0.32 + 0.3 * grime, uWet * 0.75);
    if (vWall.y > -1.5) sNormal = bump(sNormal, vec3(1, 0, 0), vec3(0, 0, -1), d.rg, 0.8);
    else { vec3 up = normalize(cross(sNormal, normalize(cross(vec3(0, 1, 0), sNormal)))); sNormal = bump(sNormal, normalize(cross(up, sNormal)), up, d.rg, 0.9); }
    if (layer == ${S.concrete} && uWet > 0.3) { float pool = smoothstep(0.56, 0.68, cloud2(vWorld.xz * 0.12 + tone * 17.0)); sRough = mix(sRough, 0.06, pool); sNormal = normalize(mix(sNormal, vec3(0, 1, 0), pool)); diffuseColor.rgb *= 1.0 - 0.45 * pool; }
  } else {
    int layer = int(vLook.x + 0.5);
    vec2 size = uSize[layer], cell = uCell[layer];
    float slide = floor(hash11(vSeed + floor(vFace.x * 3.0) + floor(vFace.z * 7.0)) * 12.0);
    vec2 at = vec2(vWall.x + slide * cell.x, vWall.y);
    vec2 uvw = at / size;
    vec3 c = texture(uFacade, vec3(uvw.x, 1.0 - uvw.y, float(layer))).rgb, d = texture(uFacadeDetail, vec3(uvw.x, 1.0 - uvw.y, float(layer))).rgb;
    float glass = d.b;
    vec3 wall = c * paintOf(tone) * (0.86 + 0.42 * hash11(vSeed + 3.0)) * (0.86 + 0.30 * grime);
    float drip = smoothstep(0.35, 0.9, noise2(vec2(vWall.x * 1.7 + vSeed, vWall.y * 0.06)));
    wall *= 1.0 - 0.26 * drip * (1.0 - glass);
    wall *= mix(1.12, 0.86, uWet * (0.4 + 0.6 * drip)); // rain darkens plaster
    vec3 along = normalize(cross(vec3(0, 1, 0), vFace));
    vec3 pane = c * 0.55;
    diffuseColor.rgb = mix(wall, pane, glass);
    sRough = mix(mix(0.86, 0.55, uWet), 0.07, glass);
    sShine = mix(0.04, ${"layer == 7 || layer == 5 ? 0.30 : 0.16"}, glass);
    sNormal = bump(sNormal, along, vec3(0, 1, 0), d.rg, 0.85);
    // lit windows: households that are back online; the power is out everywhere else
    vec2 which = floor(at / cell);
    float luck = hash21(which + vec2(vSeed, vSeed * 0.31));
    float lit = step(luck, vState.g * (layer < 8 ? 0.2 : 0.34)) * step(0.3, vWall.z);
    vec3 warmth = mix(vec3(1.0, 0.62, 0.30), vec3(0.92, 0.88, 0.78), step(0.66, hash21(which * 1.7 + vSeed)));
    sGlow = warmth * lit * smoothstep(0.35, 0.9, glass) * uDusk * (0.55 + 0.9 * hash21(which + 9.1)) * (layer == ${F.shops} ? 0.7 : 1.0) * (0.34 + 0.9 * dot(c, vec3(0.33)));
    if (layer == ${F.shops} && vState.g > 0.35) sGlow += c * (1.0 - glass) * step(0.62, vWall.y / ${SHOP.toFixed(1)}) * uDusk * 0.75 * step(0.3, luck);
    if (harm > 0.2) { // cracks, fallen plaster, blown-out windows
      vec2 q = vec2(vWall.x, vWall.y) * 0.45 + vSeed;
      float crack = 1.0 - smoothstep(0.0, 0.055 + 0.02 * harm, abs(cloud2(q) - 0.5)) ;
      float plaster = smoothstep(0.66 - harm * 0.12, 0.69 - harm * 0.12, cloud2(q * 1.7 + 3.0) * 0.75 + 0.25 * noise2(q * 9.0));
      vec3 brick = texture(uFacade, vec3(vec2(vWall.x, vWall.y) / 6.0, ${F.brick}.0)).rgb * vec3(0.8, 0.62, 0.55);
      diffuseColor.rgb = mix(diffuseColor.rgb, brick * 0.6, plaster * (1.0 - glass) * harm * 0.8);
      diffuseColor.rgb *= 1.0 - 0.85 * crack * harm;
      float blown = step(hash21(which + 5.3), harm * 0.3) * glass;
      diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.022, 0.021, 0.02), blown); sRough = mix(sRough, 1.0, blown); sShine = mix(sShine, 0.02, blown); sGlow *= 1.0 - blown;
      diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.42, 0.38, 0.33), 0.22 * harm * grime);
    }
    float mark = vState.a * 25.5; // highest water on this wall
    if (mark > 0.15) { float wet = 1.0 - smoothstep(mark - 0.1, mark + 0.25 + 0.3 * noise2(vWall.xy * 1.3), vLift); diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.16, 0.125, 0.085) * (0.7 + 0.6 * grime), wet * 0.72); sShine = mix(sShine, 0.04, wet); sRough = mix(sRough, 0.45, wet); }
    sOcclude = 0.52 + 0.48 * smoothstep(0.0, 9.0, vLift);
  }
}
`;

function material(shared, defines) {
  return surfaceMaterial({ name: "city", defines, side: THREE.DoubleSide, uniforms: { ...shared, uSize: { value: table(FACADE_SIZE) }, uCell: { value: table(FACADE_CELL) }, uTile: { value: SURFACE_SIZE } }, vertexPars: VERTEX_PARS, vertex: VERTEX, pars: PARS, surface: SURFACE });
}

/** Which facade and roof a building gets; towns in the hills are built differently from a provincial capital. */
function dress(style, height, area, disaster, random) {
  const pickOf = (...options) => options[Math.floor(random() * options.length)];
  const rural = disaster === "flood" || disaster === "earthquake" || disaster === "debris_flow";
  if (style === HOUSE) return [disaster === "rainstorm" ? pickOf(F.slabGrey, F.slabBrick, F.village) : pickOf(F.village, F.village, F.slabGrey), rural ? pickOf(S.clay, S.clay, S.slate) : pickOf(S.clay, S.slate, S.steel)];
  if (style === INDUSTRIAL) return [F.slabGrey, S.steel];
  if (style === PUBLIC) return [height > 40 ? pickOf(F.stone, F.granite) : pickOf(F.school, F.school, F.stone), S.concrete];
  if (style === PODIUM) return [pickOf(F.curtain, F.stone, F.granite), pickOf(S.concrete, S.steel)];
  if (style === OFFICE || style === 6) return [height > 60 ? pickOf(F.glass, F.strip, F.pillar, F.curtain, F.dark) : pickOf(F.brick, F.stone, F.granite, F.curtain), S.concrete];
  if (height > 30) return [pickOf(F.towerWarm, F.towerCool, F.towerCool), S.concrete];
  return [pickOf(F.slabWarm, F.slabWarm, F.slabGrey, F.slabGrey, F.slabBrick), random() < 0.2 ? S.steel : random() < 0.16 ? S.clay : S.concrete];
}

/** Metres to the nearest street on a coarse grid; decides where shops face the kerb. */
export function streetDistance(payload) {
  const n = 300;
  const step = payload.size / n;
  const far = new Float32Array(n * n).fill(1e4);
  const points = decodeInt16(payload.roads.points, 10);
  payload.roads.width.forEach((width, r) => {
    if (width < 6.5) return;
    for (let q = payload.roads.offsets[r]; q < payload.roads.offsets[r + 1] - 1; q += 1) {
      const [ax, ay, bx, by] = points.subarray(q * 2, q * 2 + 4);
      const steps = Math.ceil(Math.hypot(bx - ax, by - ay) / (step * 0.7)) || 1;
      for (let s = 0; s <= steps; s += 1) {
        const [i, j] = [((ax + ((bx - ax) * s) / steps) / step) | 0, ((ay + ((by - ay) * s) / steps) / step) | 0];
        if (i >= 0 && j >= 0 && i < n && j < n) far[j * n + i] = Math.min(far[j * n + i], -width / 2);
      }
    }
  });
  for (let pass = 0; pass < 2; pass += 1) {
    for (let k = 0; k < n * n; k += 1) { const i = k % n; if (i) far[k] = Math.min(far[k], far[k - 1] + step); if (k >= n) far[k] = Math.min(far[k], far[k - n] + step); }
    for (let k = n * n - 1; k >= 0; k -= 1) { const i = k % n; if (i < n - 1) far[k] = Math.min(far[k], far[k + 1] + step); if (k < n * (n - 1)) far[k] = Math.min(far[k], far[k + n] + step); }
  }
  return (x, y) => far[Math.min(Math.max((y / step) | 0, 0), n - 1) * n + Math.min(Math.max((x / step) | 0, 0), n - 1)];
}

export function buildCity(payload, ground, shared) {
  const source = payload.buildings;
  const points = decodeRaw16(source.points);
  const offsets = decodeInt32(source.offsets);
  const attributes = decodeInt16(source.attributes, 10);
  const { count } = source;
  const rows = Math.max(Math.ceil(count / 128), 1);
  const bytes = new Uint8Array(128 * rows * 4);
  const state = new THREE.DataTexture(bytes, 128, rows, THREE.RGBAFormat);
  state.needsUpdate = true;
  const random = mulberry(payload.seed);
  const toStreet = streetDistance(payload);
  const [position, normal, wall, look, id, index] = [[], [], [], [], [], []];
  const records = [];
  const kit = []; // rooftop equipment
  const v = new THREE.Vector3();
  const flat = payload.disaster === "rainstorm" || payload.disaster === "typhoon";
  for (let k = 0; k < count; k += 1) {
    const [x, y, h, base] = attributes.subarray(k * 4, k * 4 + 4);
    const style = source.style[k];
    const ring = [];
    for (let q = offsets[k]; q < offsets[k + 1]; q += 1) ring.push([points[q * 2] / 10, points[q * 2 + 1] / 10]);
    const sides = ring.map(([ax, ay], i) => { const [bx, by] = ring[(i + 1) % ring.length]; return Math.hypot(bx - ax, by - ay); });
    let area = 0;
    ring.forEach(([ax, ay], i) => { const [bx, by] = ring[(i + 1) % ring.length]; area += (ax * by - bx * ay) / 2; });
    const tone = random();
    const [skin, roof] = dress(style, h, area, payload.disaster, random);
    records.push({ x, y, base, top: base + h, h, area, ring, style, state: source.state[k], onset: source.onset[k] });
    const add = (px, py, pz, n, w, layer) => {
      position.push(px - ground.half, pz, ground.half - py);
      normal.push(...n);
      wall.push(...w);
      look.push(layer ?? skin, roof, tone, h);
      id.push(k);
      return id.length - 1;
    };
    const top = base + h;
    const pitched = (roof === S.clay || roof === S.slate) && ring.length === 4 && h < 24;
    const parapet = pitched || h < 5 ? 0 : 0.9;
    const shops = h > 7 && [RES, OFFICE, PODIUM].includes(style);
    ring.forEach(([ax, ay], i) => {
      const [bx, by] = ring[(i + 1) % ring.length];
      const length = sides[i];
      if (length < 0.05) return;
      const n = [(by - ay) / length, 0, (bx - ax) / length];
      const quad = (from, to, start, layer) => {
        const [a, b] = [add(ax, ay, base + from, n, [0, from - start, length], layer), add(bx, by, base + from, n, [length, from - start, length], layer)];
        const [c, d] = [add(bx, by, base + to, n, [length, to - start, length], layer), add(ax, ay, base + to, n, [0, to - start, length], layer)];
        index.push(a, b, c, a, c, d);
      };
      const kerb = shops && length > 7 && toStreet((ax + bx) / 2 + n[0] * 9, (ay + by) / 2 - n[2] * 9) < 14;
      if (kerb) { quad(-0.0, SHOP, 0, F.shops); quad(SHOP, h, SHOP); quad(-2.5, 0, 0, F.slabGrey); } else quad(-2.5, h, 0);
    });
    if (pitched) {
      const s = sides[0] + sides[2] >= sides[1] + sides[3] ? 0 : 1;
      const at = (i) => ring[(i + s) % 4];
      const middle = (p, q) => [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
      const run = sides[(1 - s + 4) % 4] / 2 || 1;
      const rise = Math.min(run * 0.5, 3.4);
      const [r0, r1] = [middle(at(3), at(0)), middle(at(1), at(2))];
      const slope = (p, q, u, w) => {
        v.set(q[1] - p[1], 0, q[0] - p[0]).normalize();
        const reach = Math.hypot(rise, run);
        const n = [(v.x * rise) / reach, run / reach, (v.z * rise) / reach];
        const out = 0.55; // eaves
        const [px, py, qx, qy] = [p[0] + v.x * out, p[1] - v.z * out, q[0] + v.x * out, q[1] - v.z * out];
        const long = Math.hypot(q[0] - p[0], q[1] - p[1]);
        const low = top - (out * rise) / run;
        index.push(add(px, py, low, n, [0, -2, 0]), add(qx, qy, low, n, [long, -2, 0]), add(...w, top + rise, n, [long, -2, reach]), add(px, py, low, n, [0, -2, 0]), add(...w, top + rise, n, [long, -2, reach]), add(...u, top + rise, n, [0, -2, reach]));
      };
      slope(at(0), at(1), r0, r1);
      slope(at(2), at(3), r1, r0);
      [[at(1), at(2), r1], [at(3), at(0), r0]].forEach(([p, q, r]) => {
        v.set(q[1] - p[1], 0, q[0] - p[0]).normalize();
        const n = [v.x, 0, v.z];
        index.push(add(...p, top, n, [0.1, h, 0.1]), add(...q, top, n, [0.12, h, 0.1]), add(...r, top + rise, n, [0.11, h, 0.1]));
      });
      if (flat || random() < 0.35) kit.push({ kind: "solar", x: (r0[0] + r1[0]) / 2, y: (r0[1] + r1[1]) / 2, z: top + rise, turn: random() * 0.3, id: k });
    } else {
      const first = ring.map(([px, py]) => add(px, py, top - parapet, [0, 1, 0], [px, -1, py]));
      THREE.ShapeUtils.triangulateShape(ring.map(([px, py]) => new THREE.Vector2(px, py)), []).forEach(([a, b, c]) => index.push(first[a], first[b], first[c]));
      furnish({ k, x, y, z: top - parapet, area, style, ring, sides, h }, random, kit);
    }
  }
  const geometry = new THREE.BufferGeometry();
  const set = (name, values, size) => geometry.setAttribute(name, new THREE.Float32BufferAttribute(values, size));
  set("position", position, 3);
  set("normal", normal, 3);
  set("aWall", wall, 3);
  set("aLook", look, 4);
  set("aId", id, 1);
  geometry.setIndex(index);
  const mesh = new THREE.Mesh(geometry, material({ ...shared, uState: { value: state } }, {}));
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.customDepthMaterial = shadowOf(state);
  mesh.userData = { records, bytes, state, kit, goal: new Float32Array(count), toStreet };
  for (let k = 0; k < count; k += 1) bytes[k * 4 + 1] = 0;
  return mesh;
}

/** Shadows have to fall with the building. */
function shadowOf(state) {
  const depth = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
  depth.onBeforeCompile = (shader) => {
    shader.uniforms.uState = { value: state };
    shader.vertexShader = shader.vertexShader.replace("#include <common>", "#include <common>\nattribute vec3 aWall; attribute vec4 aLook; attribute float aId; uniform sampler2D uState;")
      .replace("#include <begin_vertex>", "vec3 transformed = position; { int id = int(aId + 0.5); float fall = texelFetch(uState, ivec2(id & 127, id >> 7), 0).b; transformed.y -= (aWall.y < 0.0 ? aLook.w : aWall.y) * 0.75 * fall; }");
  };
  return depth;
}

/** Stair heads, water tanks, coolers and collectors: what a roof carries, seen from the air. */
function furnish({ k, x, y, z, area, style, ring, sides, h }, random, kit) {
  if (area < 90) return;
  const longest = sides.indexOf(Math.max(...sides));
  const [a, b] = [ring[longest], ring[(longest + 1) % ring.length]];
  const turn = Math.atan2(b[1] - a[1], b[0] - a[0]);
  const [ux, uy] = [Math.cos(turn), Math.sin(turn)];
  const inside = (px, py) => {
    let hit = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i, i += 1) {
      const [[xi, yi], [xj, yj]] = [ring[i], ring[j]];
      if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) hit = !hit;
    }
    return hit;
  };
  const length = sides[longest];
  const deep = area / Math.max(length, 1);
  const put = (kind, along, across, extra = {}) => {
    const [px, py] = [x + ux * along - uy * across, y + uy * along + ux * across];
    if (inside(px, py) && inside(px + ux * 2 - uy * 1.5, py + uy * 2 + ux * 1.5) && inside(px - ux * 2 + uy * 1.5, py - uy * 2 - ux * 1.5)) kit.push({ kind, x: px, y: py, z, turn, id: k, ...extra });
  };
  if (style === INDUSTRIAL) { for (let s = -length / 2 + 6; s < length / 2 - 4; s += 11) put("vent", s, 0); return; }
  const stairs = Math.max(1, Math.round(length / 17));
  for (let s = 0; s < stairs; s += 1) put("stair", ((s + 0.5) / stairs - 0.5) * length, (random() - 0.5) * deep * 0.2);
  if (style === RES && h < 32) for (let s = 0; s < stairs * 3; s += 1) if (random() < 0.7) put(random() < 0.75 ? "solar" : "tank", (random() - 0.5) * length * 0.9, (random() - 0.5) * deep * 0.6);
  if (style === OFFICE || style === PODIUM || style === PUBLIC || h > 32) for (let s = 0; s < Math.min(area / 160, 14); s += 1) put(random() < 0.65 ? "cooler" : "tank", (random() - 0.5) * length * 0.8, (random() - 0.5) * deep * 0.6);
}

/** Instanced boxes from the 10 m height map, so the city does not end where the survey does. */
export function buildSkyline(payload, around, far, shared) {
  const { n, block, cells } = around.skyline;
  const spot = [], size = [], skin = [];
  const random = mulberry(payload.seed + 9);
  // streets near by give the direction the blocks beyond are laid out in
  const bins = new Float32Array(45);
  const points = decodeInt16(payload.roads.points, 10);
  payload.roads.width.forEach((w, r) => { for (let q = payload.roads.offsets[r]; q < payload.roads.offsets[r + 1] - 1; q += 1) { const [ax, ay, bx, by] = points.subarray(q * 2, q * 2 + 4); bins[Math.floor((((Math.atan2(by - ay, bx - ax) * 180) / Math.PI + 360) % 90) / 2)] += Math.hypot(bx - ax, by - ay); } });
  const lay = ((bins.indexOf(Math.max(...bins)) * 2 + 1) * Math.PI) / 180;
  const half = (n * block) / 2;
  for (let j = 0; j < n; j += 1) for (let i = 0; i < n; i += 1) {
    const share = cells[(j * n + i) * 2] / 255;
    const h = cells[(j * n + i) * 2 + 1];
    if (share < 0.22 || h < 4) continue;
    const [x, z] = [(i + 0.5) * block - half, half - (j + 0.5) * block];
    if (Math.abs(x) < payload.size / 2 - 4 && Math.abs(z) < payload.size / 2 - 4) continue;
    if (random() < 0.07) continue; // yards and squares the raster smears over
    const layer = h > 45 ? [F.towerWarm, F.towerCool, F.glass, F.strip][Math.floor(random() * 4)] : h > 26 ? [F.towerWarm, F.towerCool, F.stone][Math.floor(random() * 3)] : [F.slabWarm, F.slabGrey, F.slabBrick, F.slabGrey][Math.floor(random() * 4)];
    const across = random() < 0.16;
    const rows = h < 26 && share > 0.5 && !across ? 2 : 1;
    const long = block * (0.5 + 0.42 * random()) * Math.min(1, 0.55 + share);
    const slim = h > 40 ? 17 + random() * 9 : rows === 2 ? 10 + random() * 4 : 12 + random() * 10;
    const turn = lay + (across ? Math.PI / 2 : 0) + (random() < 0.12 ? (random() - 0.5) * 0.5 : 0);
    for (let r = 0; r < rows; r += 1) {
      const push = rows === 2 ? (r - 0.5) * block * 0.52 : 0;
      spot.push(x + Math.sin(turn) * push + (random() - 0.5) * 11, far.at(x, -z) - 2, z + Math.cos(turn) * push + (random() - 0.5) * 11, turn);
      size.push(long * (0.8 + random() * 0.35), h * (0.82 + random() * 0.34) + 2, slim, layer);
      skin.push(random(), random() < 0.08 ? S.steel : random() < 0.08 ? S.clay : S.concrete);
    }
  }
  const box = new THREE.BoxGeometry(1, 1, 1).translate(0, 0.5, 0);
  const geometry = new THREE.InstancedBufferGeometry();
  geometry.index = box.index;
  ["position", "normal", "uv"].forEach((name) => geometry.setAttribute(name, box.attributes[name]));
  geometry.setAttribute("aSpot", new THREE.InstancedBufferAttribute(new Float32Array(spot), 4));
  geometry.setAttribute("aBox", new THREE.InstancedBufferAttribute(new Float32Array(size), 4));
  geometry.setAttribute("aSkin", new THREE.InstancedBufferAttribute(new Float32Array(skin), 2));
  geometry.instanceCount = spot.length / 4;
  const mesh = new THREE.Mesh(geometry, material(shared, { SKYLINE: 1 }));
  mesh.frustumCulled = false;
  return mesh;
}
