// Trees as clusters of leaf cards round a trunk, bent by the wind of the hour.
import * as THREE from "three";
import { decodeInt16, mulberry } from "../geo.js";
import { surfaceMaterial } from "./shader.js";

/** A spray of leaves on a transparent card, painted once. */
function spray(seed, full = false) {
  const side = 256;
  const canvas = Object.assign(document.createElement("canvas"), { width: side, height: side });
  const c = canvas.getContext("2d");
  const random = mulberry(seed);
  c.fillStyle = "rgba(52,74,34,0)";
  c.fillRect(0, 0, side, side);
  for (let k = 0; k < (full ? 2100 : 1500); k += 1) {
    const a = random() * Math.PI * 2;
    const r = Math.pow(random(), 0.6) * side * 0.46;
    const [px, py] = full ? [random() * side, random() * side] : [side / 2 + Math.cos(a) * r, side / 2 + Math.sin(a) * r];
    const depth = random();
    const g = 70 + depth * 78;
    c.save();
    c.translate(px, py);
    c.rotate(random() * 6.3);
    c.fillStyle = `rgb(${Math.round(g * (0.68 + random() * 0.24))},${Math.round(g)},${Math.round(g * (0.30 + random() * 0.14))})`;
    c.beginPath();
    c.ellipse(0, 0, 3.5 + random() * 5, 1.6 + random() * 2.2, 0, 0, 7);
    c.fill();
    c.restore();
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  return texture;
}

/** `cards` leaf sprays of half-width `size` spread through the crown; few and wide for trees far away. */
function tree(seed, { tall = false, cards, size: wide, flat = false }) {
  const random = mulberry(seed);
  const [position, normal, uv, index, sway] = [[], [], [], [], []];
  const push = (p, n, t, s) => { position.push(...p); normal.push(...n); uv.push(...t); sway.push(s); return position.length / 3 - 1; };
  const v = new THREE.Vector3();
  if (!flat) for (let limb = 0; limb < 5; limb += 1) { // trunk and four boughs
    const lean = limb ? 0.5 : 0;
    const bend = limb * 1.57 + 0.4;
    const [x1, y1, z1] = limb ? [Math.cos(bend) * lean * 2.2, 5.0, Math.sin(bend) * lean * 2.2] : [0, 3.0, 0];
    const [y0, r0, r1] = limb ? [2.4, 0.08, 0.03] : [0, 0.17, 0.10];
    for (let k = 0; k < 5; k += 1) {
      const [a, c] = [(k / 5) * 6.283, ((k + 1) / 5) * 6.283];
      const at = (t, top) => push([(top ? x1 : 0) + Math.cos(t) * (top ? r1 : r0), top ? y1 : y0, (top ? z1 : 0) + Math.sin(t) * (top ? r1 : r0)], [Math.cos(t), 0, Math.sin(t)], [-1, 0], (top ? y1 : y0) / 8);
      const i = [at(a, 0), at(c, 0), at(c, 1), at(a, 1)];
      index.push(i[0], i[2], i[1], i[0], i[3], i[2]);
    }
  }
  const lobes = Array.from({ length: tall ? 4 : 6 }, (_, k) => { const a = k * 2.4 + random(); const r = k ? (tall ? 0.5 : 1.25) : 0; return [Math.cos(a) * r, (tall ? 3.6 + k * 1.5 : 4.3 + random() * 1.7), Math.sin(a) * r, (tall ? 1.05 : 1.45) * (0.85 + random() * 0.35)]; });
  for (let k = 0; k < cards; k += 1) { // leaves sit on the skin of a few overlapping lobes, as in a real crown
    const [lx, ly, lz, lr] = lobes[k % lobes.length];
    v.set(random() - 0.5, random() - 0.42, random() - 0.5).normalize();
    const deep = 0.62 + 0.38 * Math.sqrt(random());
    const centre = [lx + v.x * lr * deep, ly + v.y * lr * deep * 0.9, lz + v.z * lr * deep];
    const size = wide * (0.8 + random() * 0.45);
    const outward = new THREE.Vector3(centre[0] * 0.6 + v.x * 0.6, (centre[1] - 4.2) * 0.45 + v.y * 0.5 + 1.0, centre[2] * 0.6 + v.z * 0.6).normalize().toArray();
    const e = new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).cross(v).normalize();
    const f = new THREE.Vector3().crossVectors(v, e).addScaledVector(v, (random() - 0.5) * 1.1).normalize();
    const i = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => push([centre[0] + (e.x * x + f.x * y) * size, centre[1] + (e.y * x + f.y * y) * size, centre[2] + (e.z * x + f.z * y) * size], outward, [(x + 1) / 2 + (flat ? 10 : 0), (y + 1) / 2], centre[1] / 6));
    index.push(i[0], i[1], i[2], i[0], i[2], i[3]);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(normal, 3));
  geometry.setAttribute("aCard", new THREE.Float32BufferAttribute(uv, 2));
  geometry.setAttribute("aSway", new THREE.Float32BufferAttribute(sway, 1));
  geometry.setIndex(index);
  return geometry;
}

const SWAY = `vCard = aCard; vHigh = position.y;
{ vec3 root = (instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xyz; float beat = uTime * (1.3 + uWind * 0.05) + root.x * 0.045 + root.z * 0.03;
  float lean = uWind * 0.012 * (1.0 + 0.45 * sin(beat) + 0.25 * sin(beat * 2.7 + position.x)) * aSway * aSway;
  place.x -= lean * 1.6; place.z += lean * 0.7; place.y -= lean * lean * 0.35; vTone = fract(sin(dot(root.xz, vec2(12.9898, 78.233))) * 43758.5453); }`;

export function buildTrees(payload, ground, around, uniforms, toStreet, focus) {
  const raw = decodeInt16(payload.trees.data, payload.trees.scale);
  const random = mulberry(payload.seed + 3);
  const spots = [];
  for (let k = 0; k < payload.trees.count; k += 1) spots.push([raw[k * 3], raw[k * 3 + 1], raw[k * 3 + 2] * 0.95]);
  // plane trees along the wider streets, as in most Chinese towns
  const points = decodeInt16(payload.roads.points, 10);
  const { offsets, width, bridge } = payload.roads;
  width.forEach((wide, r) => {
    if (wide < 7 || bridge[r]) return;
    for (let q = offsets[r]; q < offsets[r + 1] - 1; q += 1) {
      const [ax, ay, bx, by] = points.subarray(q * 2, q * 2 + 4);
      const long = Math.hypot(bx - ax, by - ay);
      for (let s = 6 + random() * 5; s < long - 4; s += payload.disaster === "flood" ? 11 : 9) [-1, 1].forEach((side) => {
        if (random() < 0.2) return;
        const off = side * (wide / 2 + 1.7);
        const [x, y] = [ax + ((bx - ax) * s) / long - ((by - ay) / long) * off, ay + ((by - ay) * s) / long + ((bx - ax) / long) * off];
        if (toStreet(x, y) > -1.5) spots.push([x, y, 0.75 + random() * 0.45]);
      });
    }
  });
  // woodland on the slopes, where the satellite sees green; dense near the town, left to the ground texture beyond
  const woods = [];
  const picture = uniforms.uSatellite.value.image;
  const canvas = Object.assign(document.createElement("canvas"), { width: 512, height: 512 });
  const pen = canvas.getContext("2d", { willReadFrequently: true });
  const share = (payload.size * 1.9) / around.span;
  pen.drawImage(picture, (0.5 - share / 2) * picture.width, (0.5 - share / 2) * picture.height, share * picture.width, share * picture.height, 0, 0, 512, 512);
  const pixels = pen.getImageData(0, 0, 512, 512).data;
  const green = (x, y) => { const [i, j] = [(((x - payload.size / 2) / (payload.size * 1.9) + 0.5) * 512) | 0, ((0.5 - (y - payload.size / 2) / (payload.size * 1.9)) * 512) | 0]; const k = (Math.min(Math.max(j, 0), 511) * 512 + Math.min(Math.max(i, 0), 511)) * 4; return pixels[k + 1] - Math.max(pixels[k], pixels[k + 2]); };
  if (payload.disaster !== "flood") for (let tries = 0; tries < 60000 && woods.length < 9500; tries += 1) {
    const reach = 1500 * Math.sqrt(random());
    const a = random() * Math.PI * 2;
    const [x, y] = [focus[0] + Math.cos(a) * reach, focus[1] + Math.sin(a) * reach];
    const slope = Math.hypot(ground.at(x + 12, y) - ground.at(x - 12, y), ground.at(x, y + 12) - ground.at(x, y - 12)) / 24;
    if (slope < 0.09 || slope > 1.15 || green(x, y) < 7 || toStreet(x, y) < 3) continue;
    if (payload.water_level !== null && ground.at(x, y) < payload.water_level + 2) continue;
    woods.push([x, y, 0.95 + random() * 0.65]);
  }
  const shapes = [{ seed: 1 }, { seed: 5 }, { seed: 9, tall: true }];
  const lists = [[], [], []];
  [...spots, ...woods].forEach((s) => lists[random() < 0.42 ? 0 : random() < 0.62 ? 1 : 2].push(s));
  const leaf = spray(payload.seed);
  const dense = spray(payload.seed + 1, true);
  const material = surfaceMaterial({ name: "tree", side: THREE.DoubleSide, alphaTest: 0.45, uniforms: { ...uniforms, uLeaf: { value: leaf }, uDense: { value: dense } },
    vertexPars: "attribute vec2 aCard; attribute float aSway; varying vec2 vCard; varying float vTone, vHigh; uniform float uTime, uWind;", vertex: SWAY,
    pars: "varying vec2 vCard; varying float vTone, vHigh; uniform sampler2D uLeaf, uDense; uniform float uWet;",
    surface: `if (vCard.x < -0.5) diffuseColor = vec4(vec3(0.075, 0.06, 0.045), 1.0);
      else { vec4 leaf = texture(uLeaf, vCard); if (vCard.x > 5.0) { vec2 q = vCard - vec2(10.0, 0.0); leaf = texture(uDense, q * 2.2); leaf.a *= smoothstep(0.0, 0.12, 0.46 + 0.16 * (noise2(q * 7.0 + vTone * 40.0) - 0.5) - length(q - 0.5)); } diffuseColor.a = leaf.a; vec3 tint = leaf.rgb / max(leaf.a, 0.2); diffuseColor.rgb = mix(vec3(dot(tint, vec3(0.33))), tint, 0.78) * mix(vec3(0.86, 0.98, 0.78), vec3(1.22, 1.12, 0.86), vTone) * (0.62 + 0.55 * smoothstep(2.0, 6.5, vHigh)); }
      sRough = 0.85; sShine = 0.02; sOcclude = 0.62 + 0.4 * smoothstep(1.5, 6.5, vHigh);` });
  const group = new THREE.Group();
  const matrix = new THREE.Matrix4();
  const turn = new THREE.Quaternion();
  const up = new THREE.Vector3(0, 1, 0);
  const depth = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide });
  // near the camera every tree carries many small sprays, further out a few wide ones
  const stands = lists.map((list, k) => {
    const all = new Float32Array(list.length * 16);
    list.forEach(([x, y, s], i) => {
      const size = s * (0.85 + random() * 0.5);
      turn.setFromAxisAngle(up, random() * 6.283);
      matrix.compose(new THREE.Vector3(...ground.toScene(x, y, ground.at(x, y) - 0.2)), turn, new THREE.Vector3(size, size * (0.85 + random() * 0.35), size)).toArray(all, i * 16);
    });
    const meshes = [tree(shapes[k].seed, { tall: shapes[k].tall, cards: 96, size: 0.62 }), tree(shapes[k].seed, { tall: shapes[k].tall, cards: 17, size: 1.6, flat: true })].map((geometry) => {
      const mesh = new THREE.InstancedMesh(geometry, material, Math.max(list.length, 1));
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      mesh.customDepthMaterial = depth;
      group.add(mesh);
      return mesh;
    });
    return { all, count: list.length, meshes };
  });
  let last = null;
  /** Deals the trees to the two meshes again once the camera has moved on. */
  group.userData.sort = (eye) => {
    if (last && last.distanceTo(eye) < 45) return false;
    last = eye.clone();
    for (const { all, count, meshes } of stands) {
      const filled = [0, 0];
      for (let i = 0; i < count; i += 1) {
        const o = i * 16;
        const gap = Math.hypot(all[o + 12] - eye.x, all[o + 13] - eye.y, all[o + 14] - eye.z);
        const to = gap < 330 ? 0 : 1;
        meshes[to].instanceMatrix.array.set(all.subarray(o, o + 16), filled[to] * 16);
        filled[to] += 1;
      }
      meshes.forEach((m, k) => { m.count = filled[k]; m.instanceMatrix.needsUpdate = true; });
    }
    return true;
  };
  group.userData.sort(new THREE.Vector3(...ground.toScene(...focus, 60)));
  group.userData.dispose = () => { leaf.dispose(); dense.dispose(); };
  return group;
}
