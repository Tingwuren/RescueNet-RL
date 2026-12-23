import * as THREE from "three";

// The look of the whole scene follows one physical quantity: received signal at street level.
// Where a phone could not attach, everything is reduced to ink on paper; where it could, the pigments return.
const blank = () => {
  const texture = new THREE.DataTexture(new Uint8Array(8), 2, 2, THREE.RGFormat);
  texture.needsUpdate = true;
  return texture;
};

export class SignalField {
  constructor(size, mist) {
    this.uniforms = {
      uFieldA: { value: blank() }, uFieldB: { value: blank() }, uBlend: { value: 1 }, uSize: { value: size }, uAround: { value: 0 }, uTime: { value: 0 },
      uMist: { value: new THREE.Color(mist) }, uHaze: { value: 1 / (size * 2.15) }, uEdge: { value: 1 }, uFoot: { value: 95 }, uLive: { value: null },
    };
    this.around = 0;
  }

  /** `data` interleaves signal with a way out and signal of isolated stations, row 0 in the south. */
  set(n, data, instant = false) {
    const { uFieldA, uFieldB, uBlend } = this.uniforms;
    const texture = new THREE.DataTexture(data, n, n, THREE.RGFormat);
    texture.magFilter = texture.minFilter = THREE.LinearFilter;
    texture.needsUpdate = true;
    if (uFieldA.value !== uFieldB.value) uFieldA.value.dispose();
    uFieldA.value = instant ? texture : uFieldB.value;
    uFieldB.value = texture;
    uBlend.value = instant ? 1 : 0;
    this.n = n;
    this.data = data;
  }

  /** Pigment share at a point, matching the shader; used for whole buildings. */
  at(u, v) {
    if (!this.data || u < 0 || v < 0 || u > 1 || v > 1) return 0;
    const i = Math.min(this.n - 1, (u * this.n) | 0);
    const j = Math.min(this.n - 1, (v * this.n) | 0);
    const s = this.data[(j * this.n + i) * 2] / 255;
    return THREE.MathUtils.smoothstep(s, 0.1, 0.215);
  }

  tick(dt, seconds) {
    const { uBlend, uAround, uTime } = this.uniforms;
    uBlend.value = Math.min(1, uBlend.value + dt / 1.6);
    uAround.value += (this.around - uAround.value) * (1 - Math.exp(-dt * 0.8));
    uTime.value = seconds;
  }

  dispose() {
    this.uniforms.uFieldA.value.dispose();
    this.uniforms.uFieldB.value.dispose();
  }
}

const HEAD = `
uniform sampler2D uFieldA; uniform sampler2D uFieldB; uniform float uBlend; uniform float uSize; uniform float uAround; uniform float uTime; uniform vec3 uMist; uniform float uHaze; uniform float uEdge; uniform float uFoot;
varying vec3 vPlace;
vec3 pig(float r, float g, float b){ return pow(vec3(r, g, b), vec3(2.2)); }
float hash21(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float mottle(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(hash21(i), hash21(i + vec2(1, 0)), f.x), mix(hash21(i + vec2(0, 1)), hash21(i + vec2(1, 1)), f.x), f.y); }
`;

const PIGMENT = (own) => `
{
  vec2 at = vec2(vPlace.x + uSize * 0.5, uSize * 0.5 - vPlace.z) / uSize;
  vec2 rim = smoothstep(vec2(0.0), vec2(0.03), at) * smoothstep(vec2(0.0), vec2(0.03), 1.0 - at);
  float inside = rim.x * rim.y;
  vec2 level = mix(texture2D(uFieldA, at).rg, texture2D(uFieldB, at).rg, uBlend);
  // a brush leaves an uneven edge
  float bleed = (mottle(vPlace.xz * 0.045) - 0.5) * 0.05 + (mottle(vPlace.xz * 0.17) - 0.5) * 0.02;
  float live = smoothstep(0.10, 0.215, level.r + bleed * step(0.02, level.r)) * inside;
  float local = smoothstep(0.10, 0.215, level.g) * inside * (1.0 - live);
  ${own ? "live = vLive; local = 0.0;" : ""}
  live = max(live, (1.0 - inside) * uAround);
  float tone = dot(outgoingLight, vec3(0.30, 0.59, 0.11));
  vec3 inked = mix(pig(0.25, 0.33, 0.36), pig(0.955, 0.965, 0.95), smoothstep(0.0, 0.62, pow(max(tone, 0.0), 0.72)));
  inked = mix(inked, inked * pig(1.0, 0.90, 0.76), local * 0.75);
  outgoingLight = mix(inked, outgoingLight, live);
  ${own ? "" : `
  float shore = level.r * 64.0 - 125.0 + bleed * 60.0;
  float front = 1.0 - smoothstep(0.6, 1.9, abs(shore + 114.0) / max(fwidth(shore), 0.001));
  outgoingLight = mix(outgoingLight, pig(0.13, 0.42, 0.54), front * inside * uEdge * 0.62);`}
  // mist lies low and thickens with distance, so far hills lose their feet first
  float away = length(vPlace - cameraPosition) * uHaze;
  float haze = 1.0 - exp(-pow(away, 2.6) * 1.3);
  haze = max(haze, (1.0 - exp(-pow(away, 2.0) * 1.25)) * exp(-max(vPlace.y - 4.0, 0.0) / uFoot));
  outgoingLight = mix(outgoingLight, uMist, clamp(haze, 0.0, 0.985));
}
#include <opaque_fragment>`;

/** Adds the signal-driven colouring to a standard material.  `own` reads one value per building instead of the map. */
export function inkify(material, field, { own = false, name = "plain" } = {}) {
  const before = material.onBeforeCompile;
  material.fog = false;
  material.onBeforeCompile = (shader, renderer) => {
    before?.call(material, shader, renderer);
    Object.assign(shader.uniforms, field.uniforms);
    shader.vertexShader = shader.vertexShader.replace("#include <common>", `#include <common>\nvarying vec3 vPlace;${own ? "\nattribute float aId; uniform sampler2D uLive; varying float vLive;" : ""}`)
      .replace("#include <project_vertex>", `#include <project_vertex>
{ vec4 spot = vec4(transformed, 1.0);
#ifdef USE_INSTANCING
  spot = instanceMatrix * spot;
#endif
  vPlace = (modelMatrix * spot).xyz;${own ? " vLive = texelFetch(uLive, ivec2(int(aId) % 128, int(aId) / 128), 0).r;" : ""} }`);
    shader.fragmentShader = shader.fragmentShader.replace("#include <common>", `#include <common>\n${HEAD}${own ? "varying float vLive;\n" : ""}`).replace("#include <opaque_fragment>", PIGMENT(own));
  };
  material.customProgramCacheKey = () => `ink:${name}:${own}`;
  return material;
}
