import * as THREE from "three";

// Equipment in porcelain, azurite and a cinnabar accent, so it reads on both the ink and the pigment.
const paint = (hex, extra = {}) => new THREE.MeshStandardMaterial({ color: hex, roughness: 0.7, metalness: 0, ...extra });
const PORCELAIN = paint("#fdfdfa");
const AZURITE = paint("#1b6280");
const INK = paint("#2b3f47");
const STEEL = paint("#8ea3a8");
const CINNABAR = paint("#c8432f");
const MALACHITE = paint("#3b9a7d");

const box = (w, h, d, material, x = 0, y = 0, z = 0) => {
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), material);
  mesh.position.set(x, y, z);
  return mesh;
};
const rod = (r, h, material, x = 0, y = 0, z = 0, top = r) => {
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(top, r, h, 12), material);
  mesh.position.set(x, y, z);
  return mesh;
};
const ball = (r, material, x = 0, y = 0, z = 0, flat = 1) => {
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 14), material);
  mesh.position.set(x, y, z);
  mesh.scale.y = flat;
  return mesh;
};
const dish = (radius, tilt) => {
  const group = new THREE.Group();
  const bowl = new THREE.Mesh(new THREE.SphereGeometry(radius, 24, 12, 0, Math.PI * 2, 0, 0.95), paint("#fdfdfa", { side: THREE.DoubleSide }));
  bowl.rotation.x = Math.PI;
  bowl.position.y = radius * 0.58;
  group.add(bowl, rod(0.05, radius * 0.9, STEEL, 0, radius * 0.55, 0), ball(0.12, CINNABAR, 0, radius, 0));
  group.rotation.x = tilt;
  return group;
};

const build = {
  uav(group) {
    group.add(ball(0.72, PORCELAIN, 0, 0, 0, 0.5), ball(0.42, AZURITE, 0, 0.18, 0.34, 0.5), ball(0.24, INK, 0, -0.3, 0.42));
    const rotors = [];
    [[-1, -1], [1, -1], [-1, 1], [1, 1]].forEach(([sx, sz]) => {
      const arm = box(0.13, 0.1, 1.6, AZURITE, sx * 0.72, 0.04, sz * 0.72);
      arm.rotation.y = (sx * sz * Math.PI) / 4;
      const hoop = new THREE.Mesh(new THREE.TorusGeometry(0.66, 0.045, 8, 32).rotateX(Math.PI / 2), PORCELAIN);
      hoop.position.set(sx * 1.25, 0.2, sz * 1.25);
      const blade = box(1.16, 0.02, 0.1, INK, sx * 1.25, 0.22, sz * 1.25);
      rotors.push(blade);
      group.add(arm, hoop, blade, rod(0.08, 0.26, INK, sx * 1.25, 0.12, sz * 1.25));
    });
    group.add(rod(0.05, 0.8, CINNABAR, 0, -0.62, -0.2));
    group.userData.spin = rotors;
    return { scale: 4.4, floor: 30, reach: 2.6, hover: true };
  },
  macro(group) {
    const h = 32;
    group.add(rod(1.0, h, PORCELAIN, 0, h / 2, 0, 0.42), rod(1.9, 0.5, INK, 0, 0.25, 0), rod(1.6, 0.2, INK, 0, h - 4.4, 0), rod(1.35, 0.2, INK, 0, h - 0.6, 0));
    [8, 15, 22].forEach((y) => group.add(rod(0.98 - y * 0.015, 1.5, CINNABAR, 0, y, 0)));
    for (let k = 0; k < 3; k += 1) {
      const a = (k / 3) * Math.PI * 2;
      const panel = box(0.95, 3.4, 0.34, AZURITE, Math.sin(a) * 1.3, h - 2.4, Math.cos(a) * 1.3);
      panel.rotation.y = a;
      group.add(panel);
    }
    group.add(rod(0.08, 3.4, INK, 0, h + 1.2, 0), ball(0.3, CINNABAR, 0, h + 3, 0));
    return { scale: 1.3, floor: 34, reach: 9 };
  },
  vehicle(group) {
    group.add(box(2.5, 2.2, 5.0, PORCELAIN, 0, 2.0, -0.6), box(2.4, 1.6, 1.7, AZURITE, 0, 1.55, 2.8), box(2.1, 0.7, 0.1, INK, 0, 1.95, 3.68), box(2.54, 0.3, 5.04, CINNABAR, 0, 1.6, -0.6));
    [[-1.15, 2.5], [1.15, 2.5], [-1.15, -1.0], [1.15, -1.0], [-1.15, -2.2], [1.15, -2.2]].forEach(([x, z]) => {
      const wheel = rod(0.52, 0.34, INK, x, 0.5, z);
      wheel.rotation.z = Math.PI / 2;
      group.add(wheel);
    });
    const antenna = dish(1.1, -0.75);
    antenna.position.set(0, 3.2, -1.9);
    group.add(antenna, rod(0.14, 9.5, STEEL, 0.6, 7.6, 0.9, 0.08), box(1.4, 1.0, 0.22, AZURITE, 0.6, 12.1, 0.9));
    return { scale: 2.1, floor: 26, reach: 9 };
  },
  manpack(group) {
    group.add(rod(0.08, 4.4, STEEL, 0, 2.2, 0), box(0.95, 1.2, 0.55, MALACHITE, 0, 1.1, 0), box(0.7, 0.9, 0.2, AZURITE, 0, 4.3, 0.1), rod(0.05, 1.5, CINNABAR, 0, 5.4, 0), rod(0.9, 0.12, INK, 0, 0.06, 0));
    return { scale: 2.8, floor: 22, reach: 6 };
  },
  wifi(group) {
    group.add(rod(0.13, 7.2, STEEL, 0, 3.6, 0, 0.09), ball(0.75, PORCELAIN, 0, 7.4, 0, 0.45), rod(0.9, 0.12, INK, 0, 0.06, 0), ball(0.22, CINNABAR, 0, 7.85, 0));
    return { scale: 2.4, floor: 20, reach: 7 };
  },
  sat(group) {
    const antenna = dish(1.6, -0.8);
    antenna.position.y = 1.5;
    group.add(antenna, rod(0.14, 1.6, STEEL, 0, 0.8, 0), box(1.4, 0.8, 1.0, MALACHITE, 1.8, 0.4, 0), rod(1.1, 0.12, INK, 0, 0.06, 0));
    return { scale: 3.2, floor: 24, reach: 4.6 };
  },
  hf(group) {
    group.add(rod(0.11, 9, STEEL, -5, 4.5, 0, 0.07), rod(0.11, 9, STEEL, 5, 4.5, 0, 0.07), box(10, 0.07, 0.07, CINNABAR, 0, 8.9, 0), box(0.06, 7.8, 0.06, INK, 0, 5, 0), box(1.3, 1.1, 0.9, MALACHITE, 0, 0.55, 0));
    return { scale: 2.1, floor: 24, reach: 10 };
  },
  core(group) {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(6, 0.34, 10, 48).rotateX(Math.PI / 2), CINNABAR);
    ring.position.y = 0.8;
    group.add(ring, rod(0.55, 14, PORCELAIN, 0, 7, 0, 0.14), rod(1.6, 0.3, INK, 0, 6, 0), ball(0.5, CINNABAR, 0, 14, 0));
    for (let k = 0; k < 3; k += 1) {
      const a = (k / 3) * Math.PI * 2;
      const panel = box(1.1, 2.8, 0.4, AZURITE, Math.sin(a) * 1.7, 7.6, Math.cos(a) * 1.7);
      panel.rotation.y = a;
      group.add(panel);
    }
    return { scale: 1.4, floor: 26, reach: 14 };
  },
};
build.leo = build.sat;
build.micro = build.wifi;

/** `agl` is the antenna height; masts on roofs are shorter than towers on the ground. */
export function createDevice(kind, agl = 0) {
  const group = new THREE.Group();
  const model = new THREE.Group();
  const spec = (build[kind] || build.wifi)(model);
  if (kind === "macro") Object.assign(spec, { scale: agl / 32, reach: 13 });
  group.add(model);
  Object.assign(group.userData, { model, spec, kind });
  return group;
}

export function createSatellite() {
  const group = new THREE.Group();
  group.add(box(1.4, 1.4, 2.0, PORCELAIN), box(5.2, 0.12, 1.6, AZURITE, 3.6, 0, 0), box(5.2, 0.12, 1.6, AZURITE, -3.6, 0, 0), ball(0.4, CINNABAR, 0, -1, 0));
  return group;
}
