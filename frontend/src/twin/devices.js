// Emergency equipment at its true size: carbon, painted steel, glass and beacons.
import * as THREE from "three";
import { block, join, plain, tube } from "./render/clutter.js";

const spot = (hex, x, y, z, size = 0.16) => { const g = block(size, size, size, hex, x, y, z, 3); return g; };
const lattice = (h, wide, slim) => { // four-legged steel tower with bracing
  const parts = [];
  const at = (y) => (wide + ((slim - wide) * y) / h) / 2;
  const strut = (a, b, r) => { const d = new THREE.Vector3().subVectors(b, a); const g = new THREE.CylinderGeometry(r, r, d.length(), 5); g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize())).translate((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2); const count = g.attributes.position.count; const c = new THREE.Color("#8d9599"); g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(count * 3).map((_, k) => [c.r, c.g, c.b][k % 3]), 3)); g.setAttribute("aShine", new THREE.BufferAttribute(new Float32Array(count).fill(0.25), 1)); g.deleteAttribute("uv"); return g; };
  const corners = [[1, 1], [1, -1], [-1, -1], [-1, 1]];
  const steps = Math.max(Math.round(h / 3.4), 2);
  corners.forEach(([x, z], c) => {
    parts.push(strut(new THREE.Vector3(x * at(0), 0, z * at(0)), new THREE.Vector3(x * at(h), h, z * at(h)), 0.11));
    const [u, w] = corners[(c + 1) % 4];
    for (let k = 0; k < steps; k += 1) { const [y0, y1] = [(k / steps) * h, ((k + 1) / steps) * h]; parts.push(strut(new THREE.Vector3(x * at(y0), y0, z * at(y0)), new THREE.Vector3(u * at(y1), y1, w * at(y1)), 0.05), strut(new THREE.Vector3(x * at(y1), y1, z * at(y1)), new THREE.Vector3(u * at(y1), y1, w * at(y1)), 0.05)); }
  });
  return parts;
};
const sectors = (y, r, high = 2.2) => [0, 1, 2].map((k) => { const a = (k / 3) * Math.PI * 2; return block(0.42, high, 0.16, "#e4e7e6", 0, 0, 0, 0.15).rotateY(a).translate(Math.sin(a) * r, y, Math.cos(a) * r); });
const dish = (r, tilt, y) => { const bowl = new THREE.SphereGeometry(r, 24, 10, 0, Math.PI * 2, 0, 0.92).rotateX(Math.PI).translate(0, r * 0.6, 0).rotateX(tilt).translate(0, y, 0); const count = bowl.attributes.position.count; bowl.setAttribute("color", new THREE.BufferAttribute(new Float32Array(count * 3).fill(0.82), 3)); bowl.setAttribute("aShine", new THREE.BufferAttribute(new Float32Array(count).fill(0.2), 1)); bowl.deleteAttribute("uv"); return [bowl, tube(0.03, r * 1.0, "#6a7173", 0, 0, 0).translate(0, r * 0.5, 0).rotateX(tilt).translate(0, y, 0)]; };
const wheel = (x, z, r = 0.52) => tube(r, 0.34, "#141617", 0, 0, 0, 0, r, 14).rotateZ(Math.PI / 2).translate(x, r, z);

const BUILD = {
  uav() {
    const parts = [block(0.62, 0.26, 0.95, "#1b1e20", 0, 0, 0, 0.35), block(0.5, 0.14, 0.7, "#2a2f32", 0, 0.19, 0, 0.3), block(0.46, 0.30, 0.5, "#d8dcdb", 0, -0.28, -0.05, 0.2), tube(0.11, 0.2, "#0c0e0f", 0, -0.36, 0.42, 0.8).rotateX(0), tube(0.035, 0.75, "#cfd4d3", 0.18, -0.72, -0.1), tube(0.035, 0.75, "#cfd4d3", -0.18, -0.72, -0.1)];
    const hubs = [];
    for (let k = 0; k < 6; k += 1) { const a = ((k + 0.5) / 6) * Math.PI * 2; const [x, z] = [Math.sin(a) * 1.32, Math.cos(a) * 1.32]; parts.push(block(0.07, 0.07, 1.3, "#14171a", 0, 0.05, 0.66, 0.4).rotateY(a), tube(0.09, 0.2, "#2c3134", x, 0.12, z, 0.4)); hubs.push([x, 0.26, z]); }
    [-0.42, 0.42].forEach((x) => { parts.push(tube(0.025, 0.7, "#1a1d1f", x, -0.42, 0.25), tube(0.025, 0.7, "#1a1d1f", x, -0.42, -0.25), block(0.04, 0.04, 0.95, "#1a1d1f", x, -0.76, 0)); });
    parts.push(spot("#ff3b28", 0, -0.02, -0.52, 0.09), spot("#35ff8a", 0, 0.0, 0.52, 0.09));
    return { parts, hubs, scale: 1.9, reach: 1.8 };
  },
  macro(agl) {
    if (agl > 20) return { parts: [...lattice(agl, 4.2, 1.1), ...sectors(agl - 1.4, 1.15, 2.4), ...sectors(agl - 5.2, 1.0, 1.6), tube(1.3, 0.14, "#7d8589", 0, agl - 3.2, 0, 0.2, 1.3, 14), tube(0.05, 2.6, "#c9cdcd", 0, agl + 1.2, 0), block(2.6, 2.6, 3.4, "#b9bcb6", 4.6, 1.3, 0), spot("#ff3322", 0, agl + 2.5, 0, 0.22)], scale: 1, reach: 6 };
    return { parts: [tube(0.13, agl, "#8f979a", 0, agl / 2, 0, 0.3), ...sectors(agl - 1.4, 0.55, 2.0), ...sectors(agl - 4.0, 0.5, 1.2), tube(0.05, agl * 0.9, "#7b8386", 1.2, agl * 0.42, 0).rotateZ(0.12), block(1.1, 1.7, 0.8, "#c6c9c4", 1.7, 0.85, 0.6), block(0.9, 1.3, 0.7, "#aeb2ad", 1.7, 0.65, -0.7), spot("#ff3322", 0, agl + 0.2, 0, 0.2)], scale: 1, reach: 5 };
  },
  vehicle() {
    return { parts: [block(2.35, 2.25, 5.2, "#dfe2e0", 0, 2.05, -0.9, 0.25), block(2.37, 0.5, 5.22, "#c2461f", 0, 1.55, -0.9, 0.2), block(2.37, 0.14, 5.22, "#e9ebe8", 0, 1.92, -0.9, 0.2), block(2.2, 1.35, 1.5, "#dfe2e0", 0, 1.3, 2.5, 0.35), block(2.05, 0.85, 1.25, "#10171a", 0, 2.2, 2.4, 0.95), block(2.0, 0.12, 1.2, "#dfe2e0", 0, 2.68, 2.35, 0.3), block(2.4, 0.42, 7.2, "#1d2123", 0, 0.68, 0), ...[2.6, -1.2, -2.5].flatMap((z) => [wheel(-1.05, z), wheel(1.05, z)]), ...dish(0.85, -0.8, 3.35).map((g) => g.translate(0, 0, -2.4)), tube(0.12, 5, "#a6adaf", 0.5, 5.6, 0.4, 0.4), tube(0.07, 5, "#c0c6c7", 0.5, 10.4, 0.4, 0.4), ...sectors(12.4, 0.45, 1.1).map((g) => g.translate(0.5, 0, 0.4)), block(1.5, 0.2, 0.34, "#20262a", 0, 2.84, 2.35), spot("#2f6bff", -0.5, 2.98, 2.35, 0.24), spot("#ff2b1c", 0.5, 2.98, 2.35, 0.24), block(0.5, 0.18, 0.06, "#fff2cf", -0.75, 1.05, 3.27, 2), block(0.5, 0.18, 0.06, "#fff2cf", 0.75, 1.05, 3.27, 2)], scale: 1.15, reach: 5 };
  },
  manpack() { return { parts: [tube(0.03, 4.6, "#8b9396", 0, 2.3, 0, 0.3), ...[0, 2.1, 4.2].map((a) => tube(0.025, 1.7, "#6e7679", 0, 0, 0).rotateX(0.5).translate(0, 0.72, 0.42).rotateY(a)), block(0.52, 0.72, 0.3, "#4a5a3c", 0.5, 0.36, 0), block(0.34, 0.55, 0.12, "#e2e5e3", 0, 4.5, 0.08, 0.2), tube(0.015, 1.1, "#1c1f20", 0, 5.2, 0), spot("#35ff8a", 0.5, 0.78, 0, 0.07)], scale: 1.4, reach: 3 }; },
  wifi() { return { parts: [tube(0.05, 6, "#8b9396", 0, 3, 0, 0.3), ...[0, 2.1, 4.2].map((a) => tube(0.03, 2.4, "#6e7679", 0, 0, 0).rotateX(0.55).translate(0, 1.0, 0.6).rotateY(a)), block(0.4, 0.55, 0.14, "#e6e8e6", 0, 6.0, 0.1, 0.2), block(0.4, 0.55, 0.14, "#e6e8e6", 0, 5.2, -0.1, 0.2), block(0.7, 0.5, 0.5, "#b9572a", 0.7, 0.25, 0), spot("#35ff8a", 0, 6.36, 0, 0.08)], scale: 1.4, reach: 3 }; },
  sat() { return { parts: [...dish(0.95, -0.85, 1.05), tube(0.06, 1.0, "#6a7274", 0, 0.5, 0, 0.3), ...[0, 2.1, 4.2].map((a) => tube(0.03, 1.1, "#6a7274", 0, 0, 0).rotateX(0.9).translate(0, 0.25, 0.4).rotateY(a)), block(0.8, 0.55, 0.55, "#4a5a3c", 1.2, 0.28, 0), block(1.9, 0.12, 1.9, "#54605a", 3.4, 1.9, 0), ...[[-0.8, -0.8], [0.8, -0.8], [-0.8, 0.8], [0.8, 0.8]].map(([x, z]) => tube(0.03, 1.9, "#8b9396", 3.4 + x, 0.95, z)), spot("#35ff8a", 1.2, 0.6, 0.2, 0.08)], scale: 1.4, reach: 3 }; },
  hf() { return { parts: [tube(0.06, 9, "#8b9396", -6, 4.5, 0, 0.3), tube(0.06, 9, "#8b9396", 6, 4.5, 0, 0.3), block(12, 0.03, 0.03, "#22282a", 0, 8.8, 0), block(0.03, 8, 0.03, "#22282a", 0, 4.8, 0), block(0.7, 0.5, 0.5, "#4a5a3c", 0, 0.3, 0.3), block(2.6, 0.12, 2.2, "#4c5748", 1.8, 2.1, 1.2), ...[[-1.2, -1], [1.2, -1], [-1.2, 1], [1.2, 1]].map(([x, z]) => tube(0.03, 2.1, "#8b9396", 1.8 + x, 1.05, 1.2 + z))], scale: 1.1, reach: 6 }; },
  core() { return { parts: [...lattice(12, 2.4, 1.0), ...sectors(10.8, 1.0, 2.0), ...dish(1.2, -0.9, 1.6).map((g) => g.translate(4.2, 0, 0)), ...dish(0.8, -0.6, 1.3).map((g) => g.translate(-4, 0, 1.5)), block(4.4, 2.6, 2.4, "#c9ccc7", 0.5, 1.3, 4.2), block(4.5, 0.3, 2.5, "#b6461f", 0.5, 2.35, 4.2), tube(0.04, 3.2, "#c9cdcd", 0, 13.4, 0), spot("#ff3322", 0, 15, 0, 0.3)], scale: 1, reach: 7 }; },
};
BUILD.leo = BUILD.sat;
BUILD.micro = BUILD.wifi;

let paint = null;
const blades = new THREE.CircleGeometry(0.62, 24).rotateX(-Math.PI / 2);
const blur = new THREE.MeshBasicMaterial({ color: "#1a1d1f", transparent: true, opacity: 0.26, depthWrite: false, side: THREE.DoubleSide });

/** `agl` is the antenna height; masts on roofs are poles, towers on the ground are lattices. */
export function createDevice(kind, agl, uniforms) {
  paint ||= plain("device", { uBeat: uniforms.uTime, uWet: uniforms.uWet }, { pars: "uniform float uBeat;", surface: "if (vShine > 2.5) { float beat = step(0.5, fract(uBeat * 1.1 + diffuseColor.b * 0.5)); sGlow = diffuseColor.rgb * (0.4 + 9.0 * beat); } else if (vShine > 1.5) sGlow = diffuseColor.rgb * 5.0;" });
  const group = new THREE.Group();
  const { parts, hubs, scale, reach } = (BUILD[kind] || BUILD.wifi)(agl);
  const model = new THREE.Group();
  const body = new THREE.Mesh(join(parts), paint);
  body.castShadow = true;
  model.add(body);
  (hubs || []).forEach(([x, y, z]) => { const disc = new THREE.Mesh(blades, blur); disc.position.set(x, y, z); model.add(disc); });
  model.scale.setScalar(scale);
  group.add(model);
  group.userData = { model, body, spec: { scale, reach }, kind };
  return group;
}
export const forgetPaint = () => { paint?.dispose(); paint = null; };
