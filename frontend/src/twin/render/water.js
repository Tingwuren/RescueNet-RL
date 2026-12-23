// Sea, lake, flood and mud.  The flood surface is the engine's own water level, cut by the terrain it stands on.
import * as THREE from "three";
import { decodeInt16 } from "../geo.js";
import { SURFACE as S, SURFACE_SIZE } from "./assets.js";
import { surfaceMaterial } from "./shader.js";

const RIPPLE = `
vec3 ripple(vec2 p, float t, float chop, float away){
  vec2 slope = vec2(0.0); float wide = 1.0;
  for (int k = 0; k < 5; k++) { float s = pow(2.03, float(k)); vec2 dir = vec2(cos(float(k) * 2.4 + 0.6), sin(float(k) * 2.4 + 0.6));
    vec2 q = p * s * 0.045 + dir * t * (0.05 + 0.035 * float(k));
    float fade = 1.0 - smoothstep(180.0, 900.0, away * s * 0.06);
    float e = 0.18; float n = noise2(q), nx = noise2(q + vec2(e, 0.0)), ny = noise2(q + vec2(0.0, e));
    slope += vec2(n - nx, n - ny) / e * (0.55 / (1.0 + 0.35 * float(k))) * fade; }
  return normalize(vec3(slope.x * chop, 1.0, -slope.y * chop)); }
float drops(vec2 p, float t){ vec2 cell = floor(p), f = fract(p) - 0.5; float seed = hash21(cell); float age = fract(t * 1.7 + seed); vec2 o = (vec2(hash21(cell + 3.1), hash21(cell + 7.7)) - 0.5) * 0.5; float r = length(f - o); return smoothstep(0.05, 0.0, abs(r - age * 0.42)) * (1.0 - age) * step(0.35, seed); }
`;

const MIRROR = `
uniform sampler2D uMirror; uniform mat4 uMirrorView; uniform float uMirrorLevel, uMirrorOn;
vec3 mirrored(vec3 world, vec3 n, float away, float most){ // what stands behind the water, upside down; Fresnel decides how much of it shows
  vec3 view = normalize(cameraPosition - world); float facing = clamp(dot(n, view), 0.0, 1.0); float share = 0.05 + 0.95 * pow(1.0 - facing, 4.2); // a little more than still water: waves show their steep sides
  vec4 m = uMirrorView * vec4(world.x, uMirrorLevel, world.z, 1.0); vec2 uv = m.xy / m.w + n.xz * vec2(0.10, 0.22) / (1.0 + away * 0.0016);
  vec3 seen = texture2D(uMirror, clamp(uv, 0.002, 0.998)).rgb; return min(seen, vec3(6.0)) * min(share * 1.55, most) * uMirrorOn; }
`;

/** The scene seen from below a horizontal plane, at reduced size. */
export class Mirror {
  constructor(uniforms) {
    this.target = new THREE.WebGLRenderTarget(1024, 576, { type: THREE.HalfFloatType });
    this.camera = new THREE.PerspectiveCamera();
    this.camera.matrixAutoUpdate = false;
    this.uniforms = { uMirror: { value: this.target.texture }, uMirrorView: { value: new THREE.Matrix4() }, uMirrorLevel: { value: 0 }, uMirrorOn: { value: 1 } };
    Object.assign(uniforms, this.uniforms);
  }

  render(renderer, scene, camera, level, hidden) {
    const { camera: eye, target, uniforms } = this;
    uniforms.uMirrorLevel.value = level;
    const flip = new THREE.Matrix4().set(1, 0, 0, 0, 0, -1, 0, 2 * level, 0, 0, 1, 0, 0, 0, 0, 1);
    // reflect the viewer, and mirror the picture once more so that triangles keep their winding
    eye.matrixWorld.copy(flip).multiply(camera.matrixWorld).multiply(new THREE.Matrix4().makeScale(1, -1, 1));
    eye.matrixWorldInverse.copy(eye.matrixWorld).invert();
    eye.projectionMatrix.copy(camera.projectionMatrix);
    eye.projectionMatrix.elements[9] *= -1; // the off-centre part of the view is turned upside down as well
    eye.projectionMatrix.elements[8] *= 1;
    eye.near = camera.near;
    eye.far = camera.far;
    uniforms.uMirrorView.value.set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1).multiply(eye.projectionMatrix).multiply(eye.matrixWorldInverse);
    // everything below the water is cut off by tilting the near plane onto it
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -(level + 0.05)).applyMatrix4(eye.matrixWorldInverse);
    const clip = new THREE.Vector4(plane.normal.x, plane.normal.y, plane.normal.z, plane.constant);
    const p = eye.projectionMatrix.elements;
    const q = new THREE.Vector4((Math.sign(clip.x) + p[8]) / p[0], (Math.sign(clip.y) + p[9]) / p[5], -1, (1 + p[10]) / p[14]);
    clip.multiplyScalar(2 / clip.dot(q));
    [p[2], p[6], p[10], p[14]] = [clip.x, clip.y, clip.z + 1, clip.w];
    eye.projectionMatrixInverse.copy(eye.projectionMatrix).invert();
    const shown = hidden.map((m) => [m, m.visible]);
    hidden.forEach((m) => { m.visible = false; });
    renderer.setRenderTarget(target);
    renderer.clear();
    renderer.render(scene, eye);
    shown.forEach(([m, v]) => { m.visible = v; });
  }

  dispose() { this.target.dispose(); }
}

/** Permanent open water: one sheet, masked by the shoreline of the site and of the satellite classes. */
export function buildSea(payload, around, uniforms) {
  if (payload.water_level === null) return null;
  const near = new THREE.DataTexture(payload.lakeMask, payload.terrain.n, payload.terrain.n, THREE.RedFormat);
  const far = new THREE.DataTexture(around.wet, around.wetN, around.wetN, THREE.RedFormat);
  [near, far].forEach((t) => { t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; });
  const sea = payload.disaster === "typhoon";
  // one grid, dense near the camera and stretched towards the horizon; it follows the camera
  const geometry = new THREE.PlaneGeometry(2, 2, 380, 380).rotateX(-Math.PI / 2);
  const spread = geometry.attributes.position;
  for (let k = 0; k < spread.count; k += 1) { const bend = (t) => Math.sign(t) * (Math.abs(t) * 0.05 + 0.95 * Math.abs(t) ** 3) * around.span * 0.5; spread.setXYZ(k, bend(spread.getX(k)), 0, bend(spread.getZ(k))); }
  const material = surfaceMaterial({ name: "sea", transparent: true, depthWrite: true, uniforms: { ...uniforms, uNear: { value: near }, uFar: { value: far }, uRim: { value: new THREE.Vector2(payload.terrain.origin - payload.size / 2, (payload.terrain.n - 1) * payload.terrain.step) }, uSea: { value: sea ? 1 : 0 } },
    vertexPars: "uniform float uTime, uWind, uSea; varying float vCrest;",
    vertex: `{ vec2 p = (modelMatrix * vec4(position, 1.0)).xz; float fetch = uSea > 0.5 ? 1.0 : 0.28, high = min(uWind * 0.021, 1.0) * fetch * (1.0 - smoothstep(700.0, 2200.0, length(p - cameraPosition.xz))); vec3 n = vec3(0.0, 1.0, 0.0); float up = 0.0;
      for (int k = 0; k < 5; k++) { float a = 2.55 + float(k) * 0.42 - 0.8, wave = 92.0 / pow(1.42, float(k)), w = 6.2831853 / wave, pace = sqrt(9.81 * w); vec2 dir = vec2(cos(a), sin(a)); float phase = dot(dir, p) * w - pace * uTime + float(k) * 1.7, tall = high * (0.95 - 0.12 * float(k));
        up += tall * sin(phase) + tall * 0.22 * sin(phase * 2.0 + 0.6); place.xz += dir * tall * 0.75 * cos(phase); n.xz -= dir * w * tall * cos(phase); }
      place.y += up; objectNormal = normalize(n); vCrest = up / max(high * 3.0, 0.05); }`,
    pars: `varying float vCrest; uniform sampler2D uNear, uFar, uSatellite; uniform vec2 uRim; uniform float uTime, uWind, uRain, uSpan, uSea; ${RIPPLE} ${MIRROR}`,
    surface: `vec2 p = vec2(vWorld.x, -vWorld.z); vec2 n = (p - uRim.x) / uRim.y; float away = length(vWorld - cameraPosition);
      float mask = all(greaterThan(n, vec2(0.004))) && all(lessThan(n, vec2(0.996))) ? texture(uNear, n).r : texture(uFar, p / uSpan + 0.5).r;
      if (mask < 0.42) discard;
      float shallow = 1.0 - smoothstep(0.45, 1.0, mask);
      vec3 seen = texture(uSatellite, p / uSpan + 0.5).rgb;
      vec3 deep = uSea > 0.5 ? mix(vec3(0.045, 0.075, 0.072), vec3(0.10, 0.105, 0.082), cloud2(p * 0.0016)) : mix(vec3(0.13, 0.125, 0.085), vec3(0.10, 0.115, 0.08), cloud2(p * 0.002));
      diffuseColor.rgb = mix(deep, vec3(0.17, 0.145, 0.10), shallow * 0.8);
      vec3 swell = normalize(vFace); sNormal = normalize(ripple(p * 1.7, uTime * (0.6 + uWind * 0.05), 0.12 + uWind * 0.013, away) + vec3(swell.x, 0.0, swell.z) * 1.2);
      diffuseColor.rgb *= 0.85 + 0.5 * smoothstep(-0.4, 1.0, vCrest);
      float crest = cloud2(p * vec2(0.055, 0.021) + vec2(uTime * 0.10, uTime * 0.03));
      float white = smoothstep(0.80 - uWind * 0.0062, 0.90 - uWind * 0.005, crest + 0.12 * noise2(p * 0.9)) * step(7.0, uWind);
      white = max(white, smoothstep(0.62, 1.0, vCrest + 0.35 * noise2(p * 0.35 + uTime * 0.2) - 0.1) * smoothstep(9.0, 24.0, uWind) * smoothstep(0.25, 0.7, noise2(p * 1.3 - uTime * 0.4)));
      float surf = shallow * smoothstep(0.42, 0.75, noise2(p * 0.11 + uTime * 0.25)) * clamp(uWind * 0.05, 0.12, 1.0);
      float foam = clamp(white * 0.62 + surf * 0.7, 0.0, 1.0) * (1.0 - smoothstep(2600.0, 6500.0, away));
      diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.50, 0.53, 0.52), foam);
      sRough = 0.9; sShine = 0.0; sGlow = mirrored(vWorld, normalize(mix(sNormal, vec3(0.0, 1.0, 0.0), 0.2)), away, mix(0.62, 0.30, smoothstep(6.0, 26.0, uWind))) * (1.0 - foam * 0.85);
      diffuseColor.a = smoothstep(0.42, 0.56, mask) * 0.985;` });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.position.y = payload.water_level;
  mesh.frustumCulled = false;
  mesh.userData.tick = (eye, surge) => { mesh.position.set(Math.round(eye.x / 8) * 8, payload.water_level + surge, Math.round(eye.z / 8) * 8); };
  mesh.receiveShadow = true;
  mesh.userData.dispose = () => { near.dispose(); far.dispose(); };
  return mesh;
}

/** Mapped rivers as running water along their centre lines. */
export function buildRivers(payload, ground, uniforms) {
  const { offsets, width } = payload.rivers;
  if (!width.length || payload.disaster === "flood") return null;
  const points = decodeInt16(payload.rivers.points, 10);
  const [position, flow, index] = [[], [], []];
  width.forEach((wide, r) => {
    let along = 0;
    let last = null;
    for (let q = offsets[r]; q < offsets[r + 1]; q += 1) {
      const at = (k) => [points[Math.min(Math.max(k, offsets[r]), offsets[r + 1] - 1) * 2], points[Math.min(Math.max(k, offsets[r]), offsets[r + 1] - 1) * 2 + 1]];
      const [here, next] = [at(q), at(q + 1)];
      const gap = Math.hypot(next[0] - here[0], next[1] - here[1]);
      const steps = Math.max(Math.ceil(gap / 12), 1);
      for (let s = 0; s < (q === offsets[r + 1] - 1 ? 1 : steps); s += 1) {
        const [x, y] = [here[0] + ((next[0] - here[0]) * s) / steps, here[1] + ((next[1] - here[1]) * s) / steps];
        const [p, n] = [at(q - (s ? 0 : 1)), at(q + 1)];
        const reach = Math.hypot(n[0] - p[0], n[1] - p[1]) || 1;
        const side = [-(n[1] - p[1]) / reach, (n[0] - p[0]) / reach];
        if (last) along += Math.hypot(x - last[0], y - last[1]);
        last = [x, y];
        const level = ground.at(x, y) + 0.45; // a level surface across the bed
        [-0.5, -0.17, 0.17, 0.5].forEach((t) => { position.push(...ground.toScene(x + side[0] * wide * t, y + side[1] * wide * t, level)); flow.push(t * 2, along, wide); });
        const m = position.length / 3;
        if (along > 0 && m > 4) for (let t = 0; t < 3; t += 1) index.push(m - 8 + t, m - 4 + t, m - 7 + t, m - 7 + t, m - 4 + t, m - 3 + t);
      }
    }
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
  geometry.setAttribute("aFlow", new THREE.Float32BufferAttribute(flow, 3));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  const material = surfaceMaterial({ name: "river", transparent: true, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2, uniforms, vertexPars: "attribute vec3 aFlow; varying vec3 vFlow;", vertex: "vFlow = aFlow;",
    pars: `varying vec3 vFlow; uniform float uTime, uWet; ${RIPPLE}`,
    surface: `vec2 q = vec2(vFlow.x * vFlow.z * 0.5, vFlow.y - uTime * 2.6); float away = length(vWorld - cameraPosition), rim = 1.0 - abs(vFlow.x);
      float rush = cloud2(q * vec2(0.20, 0.055)), fine = cloud2(q * vec2(0.7, 0.18) + 4.0); float foam = smoothstep(0.60, 0.78, rush * 0.65 + fine * 0.42) * (1.0 - 0.5 * smoothstep(600.0, 2200.0, away));
      diffuseColor.rgb = mix(mix(vec3(0.050, 0.062, 0.048), vec3(0.115, 0.098, 0.066), uWet), vec3(0.42, 0.43, 0.41), foam * 0.8); diffuseColor.a = smoothstep(0.0, 0.16, rim + 0.10 * (fine - 0.5));
      sNormal = ripple(vWorld.xz * 2.2 + vec2(0.0, uTime), uTime, 0.22, away); sRough = mix(0.16, 0.8, foam); sShine = 0.03;` });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.receiveShadow = true;
  mesh.renderOrder = 1;
  return mesh;
}

/** Water that does not belong there, or mud.  Two level maps are blended, so the surface rises smoothly between messages. */
export class FloodSheet {
  constructor(payload, ground, uniforms) {
    const { n, cell, deepest, kind } = payload.hazard;
    Object.assign(this, { n, cell, deepest, ground, half: payload.size / 2, sea: payload.water_level, span: 1 });
    this.base = new Float32Array(n * n);
    for (let j = 0; j < n; j += 1) for (let i = 0; i < n; i += 1) {
      let sum = 0;
      for (const a of [0.25, 0.75]) for (const b of [0.25, 0.75]) sum += ground.at((i + a) * cell, (j + b) * cell);
      this.base[j * n + i] = sum / 4;
    }
    this.lake = new Uint8Array(n * n);
    if (payload.lakeMask) for (let j = 0; j < n; j += 1) for (let i = 0; i < n; i += 1) { const t = payload.terrain; const [u, v] = [Math.round(((i + 0.5) * cell - t.origin) / t.step), Math.round(((j + 0.5) * cell - t.origin) / t.step)]; this.lake[j * n + i] = payload.lakeMask[v * t.n + u] > 127 ? 1 : 0; }
    this.depth = new Float32Array(n * n);
    const texture = () => { const t = new THREE.DataTexture(new Float32Array(n * n * 4), n, n, THREE.RGBAFormat, THREE.FloatType); t.minFilter = t.magFilter = THREE.LinearFilter; return t; };
    this.maps = [texture(), texture()];
    this.uniforms = { uFrom: { value: this.maps[0] }, uTo: { value: this.maps[1] }, uBlend: { value: 1 }, uMud: { value: kind === "debris_flow" ? 1 : 0 }, uSilt: { value: new THREE.Color(kind === "flood" ? "#5a5140" : kind === "typhoon" ? "#5f5e50" : "#5f543f") } };
    // the whole polder drowned, not only the surveyed corner: past the edge the outermost level carries on
    const wide = kind === "flood" ? 2.3 : 1;
    const cells = kind === "flood" ? 460 : 300;
    const geometry = new THREE.PlaneGeometry(payload.size * wide, payload.size * wide, cells, cells).rotateX(-Math.PI / 2);
    const material = surfaceMaterial({ name: "flood", transparent: true, uniforms: { ...uniforms, ...this.uniforms, uTile: { value: SURFACE_SIZE } }, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
      vertexPars: "uniform sampler2D uFrom, uTo; uniform float uBlend, uSize, uMud, uTime; varying float vDeep;",
      vertex: `{ vec2 q = vec2(position.x, -position.z) / uSize + 0.5; vec4 s = mix(texture2D(uFrom, q), texture2D(uTo, q), uBlend); place.y = s.r; vDeep = s.g;
        if (uMud > 0.5) { float e = 1.0 / 150.0; float l = mix(texture2D(uFrom, q - vec2(e, 0)).r, texture2D(uTo, q - vec2(e, 0)).r, uBlend), r = mix(texture2D(uFrom, q + vec2(e, 0)).r, texture2D(uTo, q + vec2(e, 0)).r, uBlend), d = mix(texture2D(uFrom, q - vec2(0, e)).r, texture2D(uTo, q - vec2(0, e)).r, uBlend), t = mix(texture2D(uFrom, q + vec2(0, e)).r, texture2D(uTo, q + vec2(0, e)).r, uBlend); objectNormal = normalize(vec3(l - r, 40.0, t - d)); } }`,
      pars: `uniform sampler2DArray uSurface, uSurfaceDetail; uniform sampler2D uFrom, uTo; uniform float uTile[16]; uniform float uBlend, uSize, uTime, uWind, uRain, uMud; uniform vec3 uSilt; varying float vDeep; ${RIPPLE} ${MIRROR}`,
      surface: `vec2 p = vec2(vWorld.x, -vWorld.z); float away = length(vWorld - cameraPosition);
        vec2 q = p / uSize + 0.5; vec4 s = mix(texture(uFrom, q), texture(uTo, q), uBlend); float deep = s.g; vec2 push = s.ba;
        if (deep < 0.02) discard;
        if (uMud > 0.5) {
          vec2 at = p / uTile[${S.mud}] - push * uTime * 0.02, far = mat2(0.8, -0.6, 0.6, 0.8) * p / 31.0; float blend = smoothstep(0.3, 0.7, noise2(p * 0.035));
          vec3 c = mix(texture(uSurface, vec3(at, ${S.mud}.0)).rgb, texture(uSurface, vec3(far, ${S.mud}.0)).rgb, 0.35 + 0.6 * blend), d = mix(texture(uSurfaceDetail, vec3(at, ${S.mud}.0)).rgb, texture(uSurfaceDetail, vec3(far, ${S.mud}.0)).rgb, 0.35 + 0.6 * blend); c *= 0.75 + 0.5 * cloud2(p * 0.018); vec3 stones = texture(uSurface, vec3(p / 7.0, ${S.debris}.0)).rgb;
          float lump = cloud2(p * 0.12);
          diffuseColor.rgb = mix(c * vec3(1.05, 0.82, 0.60), stones * vec3(0.72, 0.62, 0.50), smoothstep(0.5, 0.75, lump) * 0.75) * 0.85; sRough = mix(0.34, d.b, smoothstep(0.4, 0.7, lump)); sNormal = normalize(sNormal + vec3(d.r - 0.5, 0.0, 0.5 - d.g) * 1.6); diffuseColor.a = smoothstep(0.02, 0.35, deep);
        } else {
          float flow = clamp(length(push), 0.0, 1.0);
          float streaks = cloud2(p * 0.02 + push * uTime * 0.05);
          vec3 silt = uSilt * (0.78 + 0.42 * streaks);
          diffuseColor.rgb = silt; diffuseColor.a = smoothstep(0.02, 0.22, deep) * 0.84 + smoothstep(0.2, 0.8, deep) * 0.15;
          sNormal = ripple(p * 2.3 - push * uTime * 0.6, uTime * 0.7, 0.13 + uWind * 0.008 + flow * 0.22, away);
          if (away < 420.0 && uRain > 1.0) { float ring = drops(p * 1.9, uTime) + drops(p * 2.6 + 5.0, uTime * 1.13); sNormal = normalize(sNormal + vec3(ring * 0.35, 0.0, ring * 0.22) * (1.0 - smoothstep(120.0, 420.0, away)) * clamp(uRain / 40.0, 0.2, 1.0)); }
          float foam = smoothstep(0.62, 0.86, cloud2(p * 0.13 + push * uTime * 0.3)) * smoothstep(0.35, 1.0, flow) + smoothstep(0.12, 0.02, deep) * 0.25 * step(0.5, noise2(p * 0.7 + uTime * 0.2));
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.46, 0.43, 0.36), clamp(foam, 0.0, 0.55)); sRough = 0.9; sShine = 0.0; diffuseColor.rgb *= 0.82 + 1.4 * (sNormal.x * 0.6 + sNormal.z * 0.8); sGlow = mirrored(vWorld, normalize(mix(sNormal, vec3(0.0, 1.0, 0.0), 0.25)), away, mix(0.8, 0.38, smoothstep(8.0, 26.0, uWind))) * (1.0 - clamp(foam, 0.0, 0.8)) / max(diffuseColor.a, 0.3);
        }` });
    this.mesh = new THREE.Mesh(geometry, material);
    this.mesh.receiveShadow = true;
    this.mesh.renderOrder = 2;
    this.mesh.frustumCulled = false;
  }

  /** `packed` holds the square-root scaled depth of each cell. */
  set(packed, instant) {
    const { n, base, depth, deepest, lake } = this;
    for (let k = 0; k < n * n; k += 1) { const v = packed[k] / 255; depth[k] = v * v * deepest; }
    const [from, to] = this.maps;
    if (!instant && this.ready) from.image.data.set(to.image.data);
    const out = to.image.data;
    for (let j = 0; j < n; j += 1) for (let i = 0; i < n; i += 1) {
      const k = j * n + i;
      let level = base[k] + depth[k];
      let deep = depth[k];
      if (deep < 0.03) { // carry the level of wet neighbours into dry ground, so the terrain draws the shoreline
        let sum = 0; let count = 0;
        for (let b = -1; b <= 1; b += 1) for (let a = -1; a <= 1; a += 1) {
          const [x, y] = [i + a, j + b];
          if (x < 0 || y < 0 || x >= n || y >= n) continue;
          const m = y * n + x;
          if (depth[m] > 0.12) { sum += base[m] + depth[m]; count += 1; }
        }
        level = count ? Math.min(sum / count, base[k] + 0.6) : base[k] - 1.2;
        deep = count ? 0.05 : 0;
      }
      if (lake[k]) { level = this.sea - 0.5; deep = 0; }
      const at = (x, y) => { const m = Math.min(Math.max(y, 0), n - 1) * n + Math.min(Math.max(x, 0), n - 1); return base[m] + depth[m]; };
      const [gx, gy] = depth[k] > 0.1 ? [at(i - 1, j) - at(i + 1, j), at(i, j - 1) - at(i, j + 1)] : [0, 0];
      const size = Math.hypot(gx, gy) || 1;
      const push = Math.min(size * 1.6, 1);
      out.set([level, deep, (gx / size) * push, (gy / size) * push], k * 4);
    }
    if (instant || !this.ready) from.image.data.set(out);
    this.maps.forEach((t) => { t.needsUpdate = true; });
    this.uniforms.uBlend.value = instant || !this.ready ? 1 : 0;
    this.ready = true;
  }

  tick(dt) {
    this.uniforms.uBlend.value = Math.min(1, this.uniforms.uBlend.value + dt * 1.6);
  }

  /** Depth and surface height at a place, for everything that floats or drowns. */
  at(x, y) {
    const [i, j] = [Math.min(Math.max(Math.floor(x / this.cell), 0), this.n - 1), Math.min(Math.max(Math.floor(y / this.cell), 0), this.n - 1)];
    const k = j * this.n + i;
    return { depth: this.depth[k], level: this.base[k] + this.depth[k] };
  }

  dispose() { this.maps.forEach((t) => t.dispose()); }
}
