// Rain, spray, smoke and dust.
import * as THREE from "three";
import { mulberry } from "../geo.js";

export function buildRain(uniforms) {
  const count = 15000;
  const random = mulberry(11);
  const seed = new Float32Array(count * 4);
  for (let k = 0; k < count * 4; k += 1) seed[k] = random();
  const geometry = new THREE.InstancedBufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute([-0.5, 0, 0, 0.5, 0, 0, 0.5, 1, 0, -0.5, 1, 0], 3));
  geometry.setIndex([0, 1, 2, 0, 2, 3]);
  geometry.setAttribute("aSeed", new THREE.InstancedBufferAttribute(seed, 4));
  const material = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide, uniforms: { ...uniforms, uTint: { value: new THREE.Color("#c9d6dd") }, uShow: { value: 0 } },
    vertexShader: `attribute vec4 aSeed; uniform float uTime, uWind, uShow; varying float vA; varying vec2 vQ;
      void main(){ float reach = mix(26.0, 210.0, aSeed.w * aSeed.w); vec3 box = vec3(reach, reach * 0.8, reach);
        vec3 fall = vec3(-uWind * 0.55, -(9.0 + 3.0 * aSeed.w) * 3.0, uWind * 0.22);
        vec3 p = mod(aSeed.xyz * box * 2.0 + fall * uTime - cameraPosition, box * 2.0) - box + cameraPosition;
        vec3 dir = normalize(fall), view = normalize(p - cameraPosition), side = normalize(cross(dir, view));
        float far = length(p - cameraPosition), wide = max(0.014, far * 0.0009);
        vec3 at = p + side * position.x * wide + dir * position.y * (0.9 + 0.018 * far);
        vA = uShow * smoothstep(3.0, 9.0, far) * (1.0 - smoothstep(box.x * 0.7, box.x, far)) * step(aSeed.x, 0.25 + uShow); vQ = position.xy;
        gl_Position = projectionMatrix * viewMatrix * vec4(at, 1.0); }`,
    fragmentShader: "uniform vec3 uTint; varying float vA; varying vec2 vQ; void main(){ float a = vA * (1.0 - abs(vQ.x) * 2.0) * smoothstep(0.0, 0.35, vQ.y) * smoothstep(1.0, 0.6, vQ.y); gl_FragColor = vec4(uTint * 1.05, a * 0.5); }",
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  mesh.renderOrder = 9;
  mesh.userData.tick = (rate) => {
    const show = Math.min(Math.sqrt(Math.max(rate, 0) / 90), 1);
    mesh.visible = show > 0.06;
    material.uniforms.uShow.value = show;
    geometry.instanceCount = Math.round(count * (0.25 + 0.75 * show));
  };
  return mesh;
}

/** Soft puffs that rise and drift: smoke of fires, dust of collapses, spray at the breach. */
export function buildPlumes(sources, uniforms) {
  const per = 34;
  const total = sources.length * per;
  const [place, look, tint] = [new Float32Array(total * 4), new Float32Array(total * 4), new Float32Array(total * 3)];
  const random = mulberry(41);
  sources.forEach((s, n) => {
    const c = new THREE.Color(s.tint);
    for (let k = 0; k < per; k += 1) {
      const i = n * per + k;
      place.set([s.x + (random() - 0.5) * (s.spread || 6), s.y, s.z + (random() - 0.5) * (s.spread || 6), k / per], i * 4);
      look.set([s.rise, s.size, s.strength, random()], i * 4);
      tint.set([c.r, c.g, c.b], i * 3);
    }
  });
  const geometry = new THREE.InstancedBufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3));
  geometry.setIndex([0, 1, 2, 0, 2, 3]);
  geometry.setAttribute("aPlace", new THREE.InstancedBufferAttribute(place, 4));
  geometry.setAttribute("aLook", new THREE.InstancedBufferAttribute(look, 4));
  geometry.setAttribute("aTint", new THREE.InstancedBufferAttribute(tint, 3));
  geometry.instanceCount = total;
  const material = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, uniforms: { ...uniforms, uShow: { value: 1 } },
    vertexShader: `attribute vec4 aPlace, aLook; attribute vec3 aTint; uniform float uTime, uWind; varying vec2 vQ; varying vec3 vT; varying float vA, vS;
      void main(){ float life = fract(aPlace.w + uTime * 0.045 * (0.8 + 0.4 * aLook.w)); float up = aLook.x * pow(life, 0.8);
        vec3 p = aPlace.xyz + vec3(-uWind * 1.9 * life * life * aLook.x * 0.045 - 6.0 * life, up, uWind * 0.8 * life * life * aLook.x * 0.045) + vec3(sin(aLook.w * 40.0 + life * 7.0), 0.0, cos(aLook.w * 71.0 + life * 5.0)) * aLook.y * 0.35 * life;
        float size = aLook.y * (0.28 + 1.25 * life); float turn = aLook.w * 6.28 + life * 1.4; vec2 q = mat2(cos(turn), -sin(turn), sin(turn), cos(turn)) * position.xy;
        vec4 v = viewMatrix * vec4(p, 1.0); v.xy += q * size; gl_Position = projectionMatrix * v; vQ = position.xy; vT = aTint; vS = aLook.w * 57.0; vA = aLook.z * smoothstep(0.0, 0.08, life) * pow(1.0 - life, 1.3); }`,
    fragmentShader: `varying vec2 vQ; varying vec3 vT; varying float vA, vS; uniform float uShow;
      float h(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); } float n(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }
      void main(){ float r = length(vQ); float puff = n(vQ * 2.1 + vS) * 0.6 + n(vQ * 4.7 + vS * 1.7) * 0.4; float a = smoothstep(1.0, 0.15, r + (puff - 0.5) * 0.75) * vA * uShow; if (a < 0.004) discard; gl_FragColor = vec4(vT * (0.62 + 0.6 * puff) * (0.85 + 0.3 * vQ.y), a); }`,
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  mesh.renderOrder = 8;
  return mesh;
}
