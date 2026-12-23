// The small things that make a town believable: roof equipment, lamps, rubble, boulders.
import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { decodeInt16, mulberry } from "../geo.js";
import { SURFACE as S, SURFACE_SIZE } from "./assets.js";
import { surfaceMaterial } from "./shader.js";

const tinted = (geometry, hex, shine = 0) => {
  const c = new THREE.Color(hex);
  const count = geometry.attributes.position.count;
  geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(count * 3).map((_, k) => [c.r, c.g, c.b][k % 3]), 3));
  geometry.setAttribute("aShine", new THREE.BufferAttribute(new Float32Array(count).fill(shine), 1));
  geometry.deleteAttribute("uv");
  return geometry;
};
export const block = (w, h, d, hex, x = 0, y = 0, z = 0, shine = 0) => tinted(new THREE.BoxGeometry(w, h, d).translate(x, y, z), hex, shine);
export const tube = (r, h, hex, x = 0, y = 0, z = 0, shine = 0, top = r, sides = 8) => tinted(new THREE.CylinderGeometry(top, r, h, sides).translate(x, y, z), hex, shine);
export const join = (parts) => mergeGeometries(parts.map((p) => (p.index ? p.toNonIndexed() : p)));

const KIT = {
  stair: () => join([block(3.4, 2.7, 4.6, "#a9a59a", 0, 1.35, 0), block(3.8, 0.2, 5.0, "#8b8981", 0, 2.75, 0), block(0.06, 1.9, 0.9, "#4b5356", 1.72, 1.0, 0.8), block(0.5, 0.9, 0.5, "#8f8c84", -1.0, 3.2, 1.4)]),
  tank: () => join([tube(0.85, 1.9, "#b9bfc1", 0, 1.6, 0, 0.55, 0.85, 14), tube(0.9, 0.12, "#8d9395", 0, 0.62, 0, 0.2, 0.9, 10), block(1.5, 0.5, 1.5, "#77756e", 0, 0.25, 0)]),
  cooler: () => join([block(2.4, 1.9, 1.5, "#b3b5b1", 0, 1.15, 0, 0.1), tube(0.62, 0.12, "#3f4547", -0.55, 2.14, 0, 0, 0.62, 14), tube(0.62, 0.12, "#3f4547", 0.55, 2.14, 0, 0, 0.62, 14), block(2.5, 0.2, 1.6, "#6d6f6c", 0, 0.1, 0)]),
  solar: () => { const panel = block(1.7, 0.08, 1.8, "#1b2733", 0, 0, 0, 0.7); panel.rotateX(0.7).translate(0, 0.8, 0); const tank = tinted(new THREE.CylinderGeometry(0.24, 0.24, 1.9, 12).rotateZ(Math.PI / 2).translate(0, 1.55, -0.7), "#c5c9ca", 0.5); return join([panel, tank, block(0.06, 1.2, 0.06, "#83888a", -0.7, 0.6, -0.7), block(0.06, 1.2, 0.06, "#83888a", 0.7, 0.6, -0.7)]); },
  vent: () => join([tube(0.55, 0.9, "#a7adae", 0, 0.6, 0, 0.3, 0.55, 12), tinted(new THREE.SphereGeometry(0.75, 12, 8, 0, 6.3, 0, 1.6).translate(0, 1.0, 0), "#b4babb", 0.35)]),
};
const OWNED = `{ int id = int(aOwner + 0.5); float gone = texelFetch(uState, ivec2(id & 127, id >> 7), 0).b; place = mix(place, vec3(0.0, -60.0, 0.0), step(0.04, gone)); }`;

export function plain(name, uniforms, extra = {}) {
  return surfaceMaterial({ name, vertexColors: true, uniforms, vertexPars: `attribute float aShine; varying float vShine; ${extra.vertexPars || ""}`, vertex: `vShine = aShine; ${extra.vertex || ""}`,
    pars: `varying float vShine; uniform float uWet; ${extra.pars || ""}`, surface: `diffuseColor.rgb *= mix(1.0, 0.7, uWet * (1.0 - vShine)) * (0.84 + 0.28 * noise2(vWorld.xz * 1.3 + vWorld.y)); sRough = mix(mix(0.85, 0.5, uWet), 0.16, vShine); sShine = mix(0.04, 0.35, vShine); ${extra.surface || ""}`, ...extra.options });
}

export function buildRoofKit(kit, ground, state, uniforms) {
  const group = new THREE.Group();
  const material = plain("kit", { ...uniforms, uState: { value: state } }, { vertexPars: "attribute float aOwner; uniform sampler2D uState;", vertex: OWNED });
  const matrix = new THREE.Matrix4();
  const turn = new THREE.Quaternion();
  Object.entries(KIT).forEach(([kind, make]) => {
    const list = kit.filter((k) => k.kind === kind);
    if (!list.length) return;
    const geometry = make();
    geometry.setAttribute("aOwner", new THREE.InstancedBufferAttribute(Float32Array.from(list, (k) => k.id), 1));
    const mesh = new THREE.InstancedMesh(geometry, material, list.length);
    list.forEach((k, i) => {
      turn.setFromAxisAngle(new THREE.Vector3(0, 1, 0), k.turn);
      matrix.compose(new THREE.Vector3(...ground.toScene(k.x, k.y, k.z)), turn, new THREE.Vector3(1, 1, 1));
      mesh.setMatrixAt(i, matrix);
    });
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    group.add(mesh);
  });
  return group;
}

/** Lamps burn where the network and the power behind it are back. */
export function buildLamps(payload, ground, uniforms) {
  const points = decodeInt16(payload.roads.points, 10);
  const { offsets, width, bridge } = payload.roads;
  const spots = [];
  width.forEach((wide, r) => {
    if (wide < 8.5 || bridge[r]) return;
    let rest = 12;
    for (let q = offsets[r]; q < offsets[r + 1] - 1; q += 1) {
      const [ax, ay, bx, by] = points.subarray(q * 2, q * 2 + 4);
      const long = Math.hypot(bx - ax, by - ay);
      let s = rest;
      for (; s < long; s += 34) { const side = spots.length % 2 ? 1 : -1; const [nx, ny] = [-(by - ay) / long, (bx - ax) / long]; spots.push([ax + ((bx - ax) * s) / long + nx * side * (wide / 2 + 0.8), ay + ((by - ay) * s) / long + ny * side * (wide / 2 + 0.8), Math.atan2(ny * -side, nx * -side)]); }
      rest = s - long;
    }
  });
  if (!spots.length) return new THREE.Group();
  const head = block(1.1, 0.12, 0.34, "#f3ead6", 1.9, 8.4, 0);
  head.setAttribute("aShine", new THREE.BufferAttribute(new Float32Array(head.attributes.position.count).fill(2), 1));
  const geometry = join([tube(0.11, 8.4, "#6a7072", 0, 4.2, 0, 0.2, 0.07, 6), block(1.9, 0.09, 0.09, "#6a7072", 0.95, 8.4, 0), head]);
  const material = surfaceMaterial({ name: "lamp", vertexColors: true, uniforms, vertexPars: "attribute float aShine; varying float vShine; varying vec2 vRoot;", vertex: "vShine = aShine; vRoot = (instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xz;",
    pars: "varying float vShine; varying vec2 vRoot; uniform sampler2D uSignal; uniform float uDusk, uSize;", surface: "sRough = 0.5; float on = smoothstep(0.35, 0.7, texture(uSignal, vec2(vRoot.x, -vRoot.y) / uSize + 0.5).r); if (vShine > 1.5) sGlow = vec3(1.0, 0.74, 0.42) * on * uDusk * 7.0;" });
  const mesh = new THREE.InstancedMesh(geometry, material, spots.length);
  const matrix = new THREE.Matrix4();
  spots.forEach(([x, y, a], k) => mesh.setMatrixAt(k, matrix.makeRotationY(a).setPosition(...ground.toScene(x, y, ground.at(x, y)))));
  mesh.frustumCulled = false;
  return mesh;
}

/** Heaps of broken slabs where a building will fall; they grow out of the ground as it does. */
export function buildRubble(records, ground, state, uniforms, seed) {
  const random = mulberry(seed);
  const slabs = [];
  const heaps = [];
  records.forEach((b, id) => {
    if (b.state < 3) return;
    const whole = b.state === 4;
    const reach = Math.sqrt(b.area);
    if (whole) heaps.push({ id, x: b.x, y: b.y, size: reach * 0.72, high: Math.min(2.2 + b.h * 0.14, 6.5) });
    const count = Math.min(whole ? 14 + b.area / 9 : 10, 90);
    for (let k = 0; k < count; k += 1) {
      const wall = b.ring[Math.floor(random() * b.ring.length)];
      const inward = whole ? Math.sqrt(random()) * 1.12 : 0.96 + random() * 0.16;
      const [x, y] = [b.x + (wall[0] - b.x) * inward + (random() - 0.5) * 3, b.y + (wall[1] - b.y) * inward + (random() - 0.5) * 3];
      const high = whole ? Math.max(0, 1 - Math.hypot(x - b.x, y - b.y) / (reach * 0.8)) * Math.min(2.2 + b.h * 0.14, 6.5) : 0;
      slabs.push({ id, x, y, high: high * (0.6 + 0.6 * random()), size: [0.7 + random() * 3.4, 0.14 + random() * 0.24, 0.6 + random() * 2.2] });
    }
  });
  const group = new THREE.Group();
  if (!slabs.length) return group;
  const owned = "{ int id = int(aOwner + 0.5); vec4 st = texelFetch(uState, ivec2(id & 127, id >> 7), 0); float there = max(st.b, step(0.7, st.r) * step(st.r, 0.8)); place *= smoothstep(0.1, 0.8, there); }";
  const material = (name, layer, tile) => surfaceMaterial({ name, uniforms: { ...uniforms, uState: { value: state } }, vertexPars: "attribute float aOwner; uniform sampler2D uState; varying vec3 vIn; flat varying float vPick;", vertex: `vIn = position; vPick = fract(sin(dot((instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xz, vec2(12.98, 78.2))) * 43758.5); ${owned}`,
    pars: "varying vec3 vIn; flat varying float vPick; uniform sampler2DArray uSurface, uSurfaceDetail; uniform float uWet;", surface: `vec3 w = abs(normalize(vFace)); vec2 at = (w.y > 0.55 ? vWorld.xz : w.x > w.z ? vWorld.zy : vWorld.xy) / ${tile.toFixed(1)}; vec3 c = texture(uSurface, vec3(at, ${layer}.0)).rgb, d = texture(uSurfaceDetail, vec3(at, ${layer}.0)).rgb;
      diffuseColor.rgb = c * mix(vec3(0.95, 0.92, 0.86), vec3(0.80, 0.52, 0.42), step(0.74, vPick)) * (0.7 + 0.5 * vPick) * mix(1.0, 0.62, uWet); sRough = d.b; sOcclude = 0.65; sNormal = normalize(sNormal + vec3(d.r - 0.5, 0.0, 0.5 - d.g) * 0.8);` });
  const matrix = new THREE.Matrix4();
  const place = (list, geometry, mat, pose) => {
    geometry.setAttribute("aOwner", new THREE.InstancedBufferAttribute(Float32Array.from(list, (k) => k.id), 1));
    const mesh = new THREE.InstancedMesh(geometry, mat, list.length);
    list.forEach((k, i) => mesh.setMatrixAt(i, pose(k)));
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    group.add(mesh);
  };
  place(slabs, new THREE.BoxGeometry(1, 1, 1), material("slab", S.concrete, 3), (k) => matrix.compose(new THREE.Vector3(...ground.toScene(k.x, k.y, ground.at(k.x, k.y) + k.high + 0.15)), new THREE.Quaternion().setFromEuler(new THREE.Euler((random() - 0.5) * 1.3, random() * 6.3, (random() - 0.5) * 1.3)), new THREE.Vector3(...k.size)));
  const dome = new THREE.IcosahedronGeometry(1, 4);
  const p = dome.attributes.position;
  for (let k = 0; k < p.count; k += 1) {
    const [x, y, z] = [p.getX(k), p.getY(k), p.getZ(k)];
    const n = 1 + 0.16 * Math.sin(x * 7 + z * 3) + 0.12 * Math.sin(z * 11 - x * 5) + 0.09 * Math.sin(x * 19 + y * 13);
    p.setXYZ(k, x * n, Math.max(y, -0.05) * n, z * n);
  }
  dome.computeVertexNormals();
  place(heaps, dome, material("heap", S.rubble, 5), (k) => matrix.compose(new THREE.Vector3(...ground.toScene(k.x, k.y, ground.at(k.x, k.y) - 0.2)), new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), random() * 6), new THREE.Vector3(k.size, k.high, k.size)));
  return group;
}

/** Rocks at the feet of the landslides, or carried by the mud. */
export function buildBoulders(spots, ground, uniforms, seed) {
  if (!spots.length) return new THREE.Group();
  const random = mulberry(seed);
  const rock = new THREE.IcosahedronGeometry(1, 2);
  const p = rock.attributes.position;
  for (let k = 0; k < p.count; k += 1) { const [x, y, z] = [p.getX(k), p.getY(k), p.getZ(k)]; const n = 1 + 0.2 * Math.sin(x * 4.1 + 1) * Math.sin(z * 3.3) + 0.12 * Math.sin(y * 9 + x * 6); p.setXYZ(k, x * n, y * n * 0.74, z * n); }
  rock.computeVertexNormals();
  rock.setAttribute("aWhen", new THREE.InstancedBufferAttribute(Float32Array.from(spots, (s) => s.when), 1));
  const mesh = new THREE.InstancedMesh(rock, surfaceMaterial({ name: "rock", uniforms, vertexPars: "attribute float aWhen; uniform float uSlide;", vertex: "place *= smoothstep(aWhen - 0.02, aWhen + 0.03, uSlide);",
    pars: "uniform sampler2DArray uSurface, uSurfaceDetail; uniform float uWet;", surface: `vec3 w = abs(normalize(vFace)); vec2 at = (w.y > 0.55 ? vWorld.xz : w.x > w.z ? vWorld.zy : vWorld.xy) / 9.0; vec3 c = texture(uSurface, vec3(at, ${S.rock}.0)).rgb, d = texture(uSurfaceDetail, vec3(at, ${S.rock}.0)).rgb; diffuseColor.rgb = mix(c, vec3(dot(c, vec3(0.33))), 0.6) * vec3(0.9, 0.82, 0.72) * mix(1.0, 0.65, uWet); sRough = mix(d.b, 0.4, uWet); sNormal = normalize(sNormal + vec3(d.r - 0.5, 0.0, 0.5 - d.g)); sOcclude = 0.8;` }), spots.length);
  const matrix = new THREE.Matrix4();
  spots.forEach((s, k) => mesh.setMatrixAt(k, matrix.compose(new THREE.Vector3(...ground.toScene(s.x, s.y, (s.z ?? ground.at(s.x, s.y)) + s.size * 0.2)), new THREE.Quaternion().setFromEuler(new THREE.Euler(random() * 6, random() * 6, random() * 6)), new THREE.Vector3(s.size, s.size * (0.7 + random() * 0.4), s.size * (0.8 + random() * 0.5)))));
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  return mesh;
}
export { SURFACE_SIZE };
