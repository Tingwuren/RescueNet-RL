import * as THREE from "three";
import { decodeInt16, decodeInt32, decodeRaw16, mulberry } from "./geo.js";
import { inkify } from "./ink.js";

const color = (hex) => new THREE.Color(hex);

const MOODS = {
  typhoon: { top: "#c9dcdc", horizon: "#f1f4ee", sun: "#fff4e0" },
  flood: { top: "#ccd9d8", horizon: "#f0f2ec", sun: "#fdf3e2" },
  earthquake: { top: "#d8dcd2", horizon: "#f5f2e8", sun: "#ffefd2" },
  rainstorm: { top: "#c2cfd1", horizon: "#e8edea", sun: "#f1f4f2" },
  debris_flow: { top: "#cfdad2", horizon: "#f1f3ea", sun: "#fff3dc" },
};
export const moodOf = (disaster) => MOODS[disaster] || MOODS.earthquake;

// Colours of the painted ground plan, in the order they are laid down.
const WASH = { residential: "#d3e6cd", commercial: "#eae4d0", industrial: "#dde2de", school: "#ece6d0", hospital: "#ecefe6", park: "#a9cfa8", field: "#d9d49f", pitch: "#8fc08a", plaza: "#f0e4c4", sand: "#ead9ac", water: "#74b1bd" };

/** Streets, rivers and land use of the real place, painted once and laid over the terrain. */
function paintPlan(payload, limit) {
  const pixels = Math.min(4096, limit);
  const canvas = Object.assign(document.createElement("canvas"), { width: pixels, height: pixels });
  const c = canvas.getContext("2d");
  const k = pixels / payload.size;
  c.setTransform(k, 0, 0, -k, 0, pixels); // metres, north up
  c.lineJoin = c.lineCap = "round";
  const path = (source, index) => {
    const from = source.offsets[index];
    const to = source.offsets[index + 1];
    c.beginPath();
    for (let q = from; q < to; q += 1) c.lineTo(source.points[q * 2], source.points[q * 2 + 1]);
  };
  const load = (group) => ({ ...group, points: decodeInt16(group.points, 10) });
  const areas = load(payload.areas);
  areas.kind.forEach((kind, n) => {
    path(areas, n);
    c.closePath();
    c.fillStyle = WASH[kind] || WASH.residential;
    c.fill();
    if (kind === "park" || kind === "water" || kind === "pitch") { c.strokeStyle = "rgba(60,96,92,.35)"; c.lineWidth = 1.2; c.stroke(); }
  });
  const rivers = load(payload.rivers);
  rivers.width.forEach((width, n) => {
    path(rivers, n);
    [[width + 7, "#d8c79a"], [width, "#74b1bd"], [width * 0.45, "#8fc4cc"]].forEach(([w, tint]) => { c.lineWidth = w; c.strokeStyle = tint; c.stroke(); });
  });
  const roads = load(payload.roads);
  const order = roads.width.map((_, n) => n).sort((a, b) => roads.width[a] - roads.width[b]);
  order.forEach((n) => { path(roads, n); c.lineWidth = roads.width[n] + 2.6; c.strokeStyle = "#a3b8b0"; c.stroke(); });
  order.forEach((n) => { path(roads, n); c.lineWidth = roads.width[n]; c.strokeStyle = roads.width[n] > 14 ? "#fdfaf0" : "#f5f3ea"; c.stroke(); });
  order.filter((n) => roads.width[n] > 18).forEach((n) => { path(roads, n); c.lineWidth = 1.1; c.strokeStyle = "#cfa86a"; c.stroke(); });
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

/** Hills in the order of a blue-green scroll: ochre feet, malachite slopes, azurite peaks. */
export function buildTerrain(payload, ground, field, limit) {
  const { n, origin, step, height } = ground;
  const [meadow, ochre, malachite, azurite, sand, bed, ink] = ["#cfe0c8", "#d2bb8e", "#6fae92", "#3f7f98", "#e6dbba", "#9cc0b8", "#23424a"].map(color);
  const position = new Float32Array(n * n * 3);
  const tint = new Float32Array(n * n * 3);
  const mixed = new THREE.Color();
  const random = mulberry(7);
  const clamp = THREE.MathUtils.clamp;
  const peak = Math.max(height.reduce((a, b) => Math.max(a, b), 0), 160);
  const shore = payload.water_level ?? -1e3;
  field.uniforms.uFoot.value = Math.max(95, peak * 0.2);
  for (let j = 0; j < n; j += 1) {
    for (let i = 0; i < n; i += 1) {
      const k = j * n + i;
      const z = height[k];
      position.set([origin + i * step - ground.half, z, ground.half - origin - j * step], k * 3);
      const e = height[Math.min(i + 1, n - 1) + j * n];
      const w = height[Math.max(i - 1, 0) + j * n];
      const u = height[i + Math.min(j + 1, n - 1) * n];
      const d = height[i + Math.max(j - 1, 0) * n];
      const slope = Math.hypot(e - w, u - d) / (2 * step);
      const steep = clamp(slope * 4 - 0.25, 0, 1); // level ground stays meadow however high it lies
      mixed.copy(meadow).lerp(ochre, steep * 0.6 * clamp(1 - z / (peak * 0.35), 0, 1));
      mixed.lerp(malachite, steep * clamp((z - 20) / (peak * 0.3), 0, 1));
      mixed.lerp(azurite, steep * clamp((z - peak * 0.38) / (peak * 0.45), 0, 1) * 0.92);
      mixed.lerp(ink, clamp((slope - 0.55) * 0.42, 0, 0.32) + clamp((e + w + u + d - 4 * z) / (step * 1.6), 0, 0.3)); // folds of the rock hold the ink
      if (z < shore + 2.4) mixed.lerp(sand, Math.min(1, (shore + 2.4 - z) / 1.4));
      if (z < shore - 1) mixed.lerp(bed, 0.9);
      mixed.multiplyScalar(0.97 + random() * 0.06);
      tint.set([mixed.r, mixed.g, mixed.b], k * 3);
    }
  }
  const index = new Uint32Array((n - 1) * (n - 1) * 6);
  let p = 0;
  for (let j = 0; j < n - 1; j += 1) {
    for (let i = 0; i < n - 1; i += 1) {
      const k = j * n + i;
      index.set([k, k + 1, k + n, k + 1, k + n + 1, k + n], p);
      p += 6;
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(tint, 3));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  geometry.computeVertexNormals();
  const plan = { value: paintPlan(payload, limit) };
  const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1 });
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uPlan = plan;
    shader.fragmentShader = shader.fragmentShader.replace("#include <common>", "#include <common>\nuniform sampler2D uPlan;").replace("#include <color_fragment>", `#include <color_fragment>
{ vec2 spot = vec2(vPlace.x + uSize * 0.5, uSize * 0.5 - vPlace.z) / uSize;
  if (spot.x > 0.0 && spot.y > 0.0 && spot.x < 1.0 && spot.y < 1.0) { vec4 paint = texture2D(uPlan, spot); diffuseColor.rgb = mix(diffuseColor.rgb, paint.rgb / max(paint.a, 0.001), paint.a); } }`);
  };
  const mesh = new THREE.Mesh(geometry, inkify(material, field, { name: "terrain" }));
  mesh.receiveShadow = true;
  mesh.userData.plan = plan.value;
  return mesh;
}

// Buildings are drawn, not textured: storeys, bays and an ink outline are evaluated in metres in the shader.
const FACADE = `
{
  int style = int(vInfo.y + 0.5);
  float tone = vInfo.z;
  float high = clamp(vSpan.y / max(vInfo.x, 1.0), 0.0, 1.0);
  vec3 wall = pig(0.985, 0.972, 0.935), glass = pig(0.46, 0.67, 0.72), roof = pig(0.66, 0.80, 0.73);
  float storey = 3.1, bay = 3.7, band = 0.46, open = 0.64;
  if (style == 1) { glass = tone > 0.55 ? mix(pig(0.13, 0.45, 0.41), pig(0.72, 0.87, 0.77), pow(high, 0.85)) : mix(pig(0.12, 0.38, 0.51), pig(0.68, 0.84, 0.85), pow(high, 0.85)); wall = pig(0.94, 0.96, 0.94); storey = 4.0; bay = 3.3; band = 0.86; open = 0.92; roof = pig(0.72, 0.83, 0.80); }
  else if (style == 6) { glass = mix(mix(pig(0.08, 0.33, 0.45), pig(0.30, 0.62, 0.58), smoothstep(0.0, 0.62, high)), pig(0.93, 0.80, 0.50), smoothstep(0.62, 1.0, high)); wall = pig(0.97, 0.94, 0.84); storey = 4.2; bay = 2.7; band = 0.9; open = 0.86; roof = pig(0.88, 0.72, 0.40); }
  else if (style == 5) { glass = pig(0.42, 0.63, 0.66); storey = 5.2; bay = 6.0; band = 0.68; open = 0.9; roof = pig(0.62, 0.79, 0.64); }
  else if (style == 4) { glass = pig(0.52, 0.66, 0.68); storey = 3.8; bay = 4.6; band = 0.44; open = 0.78; roof = pig(0.84, 0.66, 0.47); }
  else if (style == 3) { wall = pig(0.87, 0.91, 0.89); glass = pig(0.62, 0.72, 0.73); storey = 11.0; bay = 9.0; band = 0.20; open = 0.8; roof = mix(pig(0.42, 0.63, 0.69), pig(0.60, 0.74, 0.70), tone); }
  else if (style == 2) { wall = pig(0.97, 0.96, 0.93); glass = pig(0.36, 0.45, 0.48); storey = 3.3; bay = 4.6; band = 0.36; open = 0.34; roof = pig(0.36, 0.45, 0.48); }
  else if (tone < 0.3) { wall = pig(0.985, 0.93, 0.82); roof = pig(0.83, 0.56, 0.36); }
  else if (tone < 0.55) { wall = pig(0.93, 0.975, 0.94); roof = pig(0.36, 0.62, 0.62); }
  vec3 shade;
  if (vSpan.z < 0.0) {
    shade = roof;
    if (style == 3) shade *= 0.93 + 0.07 * step(0.5, fract(vSpan.x / 5.0));
    if (vSpan.z < -1.5) { float tile = abs(fract(vSpan.y / 1.5) - 0.5) * 2.0, w = fwidth(vSpan.y / 1.5) * 2.0; shade = mix(shade, shade * 0.72, (1.0 - smoothstep(0.1, 0.1 + max(w, 0.05), tile)) * (1.0 - smoothstep(0.4, 1.2, w))); }
  } else {
    vec2 q = vec2(vSpan.x / bay, vSpan.y / storey), px = clamp(fwidth(q), 0.0005, 0.6);
    vec2 a = vec2(0.5 - open * 0.5, 0.5 - band * 0.5), f = fract(q);
    float pane = smoothstep(a.x - px.x, a.x + px.x, f.x) * (1.0 - smoothstep(1.0 - a.x - px.x, 1.0 - a.x + px.x, f.x)) * smoothstep(a.y - px.y, a.y + px.y, f.y) * (1.0 - smoothstep(1.0 - a.y - px.y, 1.0 - a.y + px.y, f.y));
    pane = mix(pane, open * band, smoothstep(0.25, 0.8, max(fwidth(q).x, fwidth(q).y)));
    pane *= step(0.7, vSpan.y) * step(vSpan.y, vInfo.x - 0.8) * step(2.6, vSpan.z);
    shade = mix(wall, glass * (0.9 + 0.2 * hash21(floor(q) + tone * 91.0)), pane);
    if (style == 4) shade = mix(shade, pig(0.80, 0.53, 0.33), (1.0 - pane) * (1.0 - smoothstep(0.05, 0.05 + px.y, f.y)) * 0.7);
  }
  if (vHarm > 0.05) { // damage is hatched the way a surveyor marks it
    float hatch = abs(fract((vSpan.x + vSpan.y) / 3.2) - 0.5) * 2.0;
    float w = fwidth((vSpan.x + vSpan.y) / 3.2) * 2.0;
    shade = mix(shade, pig(0.66, 0.58, 0.50), vHarm * 0.55);
    shade = mix(shade, pig(0.34, 0.27, 0.24), (1.0 - smoothstep(0.12, 0.12 + max(w, 0.05), hatch)) * vHarm * (1.0 - smoothstep(0.5, 1.4, w)) * 0.8);
  }
  diffuseColor.rgb = shade;
}
`;


function facadeMaterial(field) {
  const material = new THREE.MeshStandardMaterial({ roughness: 0.92, metalness: 0 });
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nattribute vec3 aSpan; attribute vec4 aInfo; varying vec3 vSpan; varying vec3 vInfo; varying float vHarm;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvSpan = aSpan; vInfo = aInfo.xyz; vHarm = aInfo.w;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vSpan; varying vec3 vInfo; varying float vHarm;")
      .replace("#include <color_fragment>", FACADE);
  };
  return inkify(material, field, { own: true, name: "facade" });
}

/** Every mapped footprint, extruded to its measured height.  Cottages with four corners get a tiled gable. */
export function buildBuildings(payload, ground, field) {
  const source = payload.buildings;
  const points = decodeRaw16(source.points);
  const offsets = decodeInt32(source.offsets);
  const attributes = decodeInt16(source.attributes, 10);
  const { count } = source;
  const position = [];
  const normal = [];
  const span = [];
  const info = [];
  const id = [];
  const index = [];
  const pen = [];
  const records = [];
  const random = mulberry(payload.seed);
  const v = new THREE.Vector3();
  for (let k = 0; k < count; k += 1) {
    const [x, y, h, base] = attributes.subarray(k * 4, k * 4 + 4);
    const style = source.style[k];
    const harm = source.damage[k];
    const tone = random();
    records.push({ x, y, top: base + h });
    const ring = [];
    for (let q = offsets[k]; q < offsets[k + 1]; q += 1) ring.push([points[q * 2] / 10, points[q * 2 + 1] / 10]);
    const add = (px, py, pz, nx, ny, nz, s) => {
      position.push(px - ground.half, pz, ground.half - py);
      normal.push(nx, ny, nz);
      span.push(...s);
      info.push(h, style, tone, harm);
      id.push(k);
      return id.length - 1;
    };
    const line = (a, b) => pen.push(a[0] - ground.half, a[2], ground.half - a[1], b[0] - ground.half, b[2], ground.half - b[1]);
    const top = base + h;
    const sag = harm > 0.5 ? () => (random() - 0.5) * h * 0.7 : () => 0; // collapsed blocks lose their level edge
    const tops = ring.map(() => top + sag());
    ring.forEach(([ax, ay], i) => {
      const j = (i + 1) % ring.length;
      const [bx, by] = ring[j];
      const length = Math.hypot(bx - ax, by - ay);
      const nx = (by - ay) / length;
      const nz = (bx - ax) / length;
      const a = add(ax, ay, base - 1.5, nx, 0, nz, [0, -1.5, length]);
      const b = add(bx, by, base - 1.5, nx, 0, nz, [length, -1.5, length]);
      const c = add(bx, by, tops[j], nx, 0, nz, [length, h, length]);
      const d = add(ax, ay, tops[i], nx, 0, nz, [0, h, length]);
      index.push(a, b, c, a, c, d);
      line([ax, ay, tops[i]], [bx, by, tops[j]]);
      line([ax, ay, base], [ax, ay, tops[i]]);
    });
    if (style === 2 && ring.length === 4 && harm < 0.5 && h < 15) {
      const side = (i) => Math.hypot(ring[(i + 1) % 4][0] - ring[i][0], ring[(i + 1) % 4][1] - ring[i][1]);
      const s = side(0) + side(2) >= side(1) + side(3) ? 0 : 1; // the ridge runs along the longer pair of walls
      const at = (i) => ring[(i + s) % 4];
      const middle = (p, q) => [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
      const rise = Math.min((side(1 - s) / 2) * 0.55, 4);
      const [r0, r1] = [middle(at(3), at(0)), middle(at(1), at(2))];
      const ridge = top + rise;
      const slope = (p, q, u, w) => { // eaves p-q, ridge u-w
        v.set(q[1] - p[1], 0, q[0] - p[0]).normalize();
        const run = side(1 - s) / 2;
        const [nx, ny, nz] = [v.x * rise, run, v.z * rise].map((t) => t / Math.hypot(rise, run));
        const reach = Math.hypot(rise, run);
        const a = add(...p, top - 0.1, nx, ny, nz, [0, 0, -2]);
        const b = add(...q, top - 0.1, nx, ny, nz, [1, 0, -2]);
        const c = add(...w, ridge, nx, ny, nz, [1, reach, -2]);
        const d = add(...u, ridge, nx, ny, nz, [0, reach, -2]);
        index.push(a, b, c, a, c, d);
      };
      slope(at(0), at(1), r0, r1);
      slope(at(2), at(3), r1, r0);
      [[at(1), at(2), r1], [at(3), at(0), r0]].forEach(([p, q, r]) => {
        v.set(q[1] - p[1], 0, q[0] - p[0]).normalize();
        index.push(add(...p, top, v.x, 0, v.z, [0, h, 1]), add(...q, top, v.x, 0, v.z, [1, h, 1]), add(...r, ridge, v.x, 0, v.z, [0.5, h, 1]));
      });
      line([...r0, ridge], [...r1, ridge]);
    } else {
      const first = ring.map(([px, py], i) => add(px, py, tops[i], 0, 1, 0, [px, py, -1]));
      THREE.ShapeUtils.triangulateShape(ring.map(([px, py]) => new THREE.Vector2(px, py)), []).forEach(([a, b, c]) => index.push(first[a], first[b], first[c]));
    }
  }
  const geometry = new THREE.BufferGeometry();
  const set = (name, values, size) => geometry.setAttribute(name, new THREE.Float32BufferAttribute(values, size));
  set("position", position, 3);
  set("normal", normal, 3);
  set("aSpan", span, 3);
  set("aInfo", info, 4);
  set("aId", id, 1);
  geometry.setIndex(index);
  const rows = Math.max(Math.ceil(count / 128), 1);
  const share = new Float32Array(count);
  const shown = new Uint8Array(128 * rows);
  const live = new THREE.DataTexture(shown, 128, rows, THREE.RedFormat);
  live.needsUpdate = true;
  field.uniforms.uLive.value = live;
  const group = new THREE.Group();
  const walls = new THREE.Mesh(geometry, facadeMaterial(field));
  walls.castShadow = walls.receiveShadow = true;
  const drawn = new THREE.BufferGeometry();
  drawn.setAttribute("position", new THREE.Float32BufferAttribute(pen, 3));
  const outline = new THREE.LineSegments(drawn, new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    vertexShader: "varying float vFar; void main(){ vec4 p = modelViewMatrix * vec4(position, 1.0); vFar = -p.z; p.z += 0.35; gl_Position = projectionMatrix * p; }",
    fragmentShader: "varying float vFar;\nvoid main(){ gl_FragColor = vec4(0.022, 0.048, 0.062, mix(0.5, 0.0, smoothstep(350.0, 3000.0, vFar)));\n#include <colorspace_fragment>\n}",
  }));
  outline.renderOrder = 1;
  group.add(walls, outline);
  const goal = new Float32Array(count);
  group.userData = {
    records,
    goal,
    live,
    /** Eases every building towards the share of its people who are online. */
    tick(dt) {
      const ease = 1 - Math.exp(-dt * 2.2);
      let moved = false;
      for (let k = 0; k < count; k += 1) {
        const gap = goal[k] - share[k];
        if (Math.abs(gap) > 0.003) { share[k] += gap * ease; shown[k] = Math.round(share[k] * 255); moved = true; }
      }
      if (moved) live.needsUpdate = true;
    },
  };
  return group;
}

export function buildTrees(payload, ground, field) {
  const raw = decodeInt16(payload.trees.data, payload.trees.scale);
  const { count } = payload.trees;
  const crown = new THREE.IcosahedronGeometry(1, 1).scale(1, 0.92, 1).translate(0, 1.5, 0);
  const mesh = new THREE.InstancedMesh(crown, inkify(new THREE.MeshStandardMaterial({ roughness: 1 }), field, { name: "trees" }), count);
  const matrix = new THREE.Matrix4();
  const random = mulberry(payload.seed + 3);
  const palette = ["#4c9a7f", "#6bb08c", "#3a8374", "#8fc297", "#d0a05e"].map(color);
  for (let k = 0; k < count; k += 1) {
    const [x, y, s] = raw.subarray(k * 3, k * 3 + 3);
    const size = s * (2.7 + random() * 1.5);
    matrix.makeRotationY(random() * 6).scale(new THREE.Vector3(size, size * (0.8 + random() * 0.35), size)).setPosition(...ground.toScene(x, y, ground.at(x, y) - 0.6));
    mesh.setMatrixAt(k, matrix);
    mesh.setColorAt(k, palette[random() < 0.05 ? 4 : Math.floor(random() * 4)]);
  }
  mesh.castShadow = true;
  return mesh;
}

// Overlapping arcs, the old way of drawing water.  Fades to a flat wash before it could shimmer.
const WAVES = (cell) => `
{
  vec2 p = vPlace.xz / ${cell.toFixed(1)};
  p.y += 0.06 * sin(uTime * 0.7 + p.x * 0.9) + uTime * 0.012;
  float d = 2.0;
  for (int k = 0; k < 4; k++) {
    float row = floor(p.y * 2.0) + 2.0 - float(k);
    float shift = mod(row, 2.0);
    vec2 c = vec2(floor((p.x - shift) * 0.5 + 0.5) * 2.0 + shift, row * 0.5);
    float r = length((p - c) * vec2(1.0, 1.15));
    if (r < 1.0 && d > 1.0) d = r;
  }
  float w = fwidth(p.y) + fwidth(p.x);
  float lines = 0.0;
  for (int k = 0; k < 4; k++) lines = max(lines, 1.0 - smoothstep(w * 0.25, w * 0.9 + 0.02, abs(d - 0.98 + float(k) * 0.24)));
  lines *= (1.0 - smoothstep(0.10, 0.36, w)) * step(d, 1.0);
  diffuseColor.rgb = mix(diffuseColor.rgb * (0.94 + 0.1 * mottle(vPlace.xz * 0.004)), pig(0.99, 1.0, 0.98), lines * 0.5);
}
`;

function waterMaterial(field, options, cell, name) {
  const material = new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0, ...options });
  material.onBeforeCompile = (shader) => { shader.fragmentShader = shader.fragmentShader.replace("#include <color_fragment>", `#include <color_fragment>\n${WAVES(cell)}`); };
  return inkify(material, field, { name });
}

export function buildWater(payload, ground, field) {
  const group = new THREE.Group();
  const plane = new THREE.PlaneGeometry(payload.size * 2.4, payload.size * 2.4).rotateX(-Math.PI / 2);
  const sheet = (y, options, cell, name) => {
    const mesh = new THREE.Mesh(plane, waterMaterial(field, options, cell, name));
    mesh.position.y = y;
    mesh.receiveShadow = true;
    group.add(mesh);
  };
  if (payload.water_level !== null) sheet(payload.water_level, { color: payload.disaster === "typhoon" ? "#3f93a8" : "#62aeb0" }, 62, "water");
  if (payload.flood_level) sheet(payload.flood_level, { color: "#b99f69", transparent: true, opacity: 0.8 }, 24, "flood");
  if (payload.mud.length) {
    const position = [];
    const index = [];
    payload.mud.forEach(([x, y, w], k) => {
      const [px, py] = payload.mud[Math.max(k - 1, 0)];
      const [qx, qy] = payload.mud[Math.min(k + 1, payload.mud.length - 1)];
      const length = Math.hypot(qx - px, qy - py) || 1;
      const [nx, ny] = [-(qy - py) / length, (qx - px) / length];
      for (let s = -4; s <= 4; s += 1) {
        const reach = s * w * 0.27 * (1 + 0.12 * Math.sin(k * 0.43 + s));
        const [sx, sy] = [x + nx * reach, y + ny * reach];
        position.push(...ground.toScene(sx, sy, ground.at(sx, sy) + 3.2 - Math.abs(s) * 0.72));
      }
      if (k) for (let s = 0; s < 8; s += 1) { const a = (k - 1) * 9 + s; index.push(a, a + 9, a + 1, a + 1, a + 9, a + 10); }
    });
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
    geometry.setIndex(index);
    geometry.computeVertexNormals();
    group.add(new THREE.Mesh(geometry, inkify(new THREE.MeshStandardMaterial({ color: "#a9763f", roughness: 1, side: THREE.DoubleSide }), field, { name: "mud" })));
  }
  return group;
}

export function buildRain() {
  const count = 2200;
  const reach = 520;
  const position = new Float32Array(count * 6);
  const random = mulberry(11);
  for (let k = 0; k < count; k += 1) {
    const [x, y, z] = [(random() - 0.5) * reach * 2, random() * reach, (random() - 0.5) * reach * 2];
    position.set([x, y, z, x + 2.2, y + 15, z], k * 6);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
  const lines = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: "#4f6b74", transparent: true, opacity: 0.22, depthWrite: false }));
  lines.frustumCulled = false;
  lines.userData.tick = (camera, seconds, rate) => {
    lines.visible = rate > 0.5;
    geometry.setDrawRange(0, Math.floor(count * Math.min(rate / 40, 1)) * 2);
    lines.position.set(camera.position.x, camera.position.y - ((seconds * 210) % reach) - reach * 0.1, camera.position.z);
  };
  return lines;
}
