// From light to picture: ambient occlusion, bloom, film response.  Also draws the on-board pictures into their frames.
import * as THREE from "three";

const FULL = "varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }";
const FILM = `
vec3 film(vec3 x){ // ACES fit by S. Hill, with a slightly lifted toe so that night scenes keep their shadows
  const mat3 A = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
  const mat3 B = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
  vec3 v = A * x; v = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081); return clamp(B * v, 0.0, 1.0); }
vec3 srgb(vec3 c){ return mix(c * 12.92, 1.055 * pow(max(c, 0.0), vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
`;

export class Picture {
  constructor(renderer, exposure) {
    this.renderer = renderer;
    this.exposure = exposure;
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
    this.quad.frustumCulled = false;
    this.flat = new THREE.Camera();
    const shader = (fragmentShader, uniforms, extra = {}) => new THREE.ShaderMaterial({ vertexShader: FULL, fragmentShader, uniforms, depthTest: false, depthWrite: false, ...extra });
    this.occlusion = shader(`
      uniform sampler2D tDepth; uniform mat4 uUnproject; uniform vec2 uTexel; uniform float uNear, uFar, uReach, uScale; varying vec2 vUv;
      float depthAt(vec2 uv){ float d = texture2D(tDepth, uv).r; return uNear * uFar / (uFar - d * (uFar - uNear)); }
      vec3 place(vec2 uv, float z){ vec4 p = uUnproject * vec4(uv * 2.0 - 1.0, 0.5, 1.0); vec3 r = p.xyz / p.w; return r / -r.z * z; }
      void main(){ float z = depthAt(vUv); if (z > 2600.0) { gl_FragColor = vec4(1.0); return; }
        vec3 p = place(vUv, z); vec3 dx = place(vUv + vec2(uTexel.x, 0.0), depthAt(vUv + vec2(uTexel.x, 0.0))) - p, dy = place(vUv + vec2(0.0, uTexel.y), depthAt(vUv + vec2(0.0, uTexel.y))) - p;
        vec3 dx2 = p - place(vUv - vec2(uTexel.x, 0.0), depthAt(vUv - vec2(uTexel.x, 0.0))), dy2 = p - place(vUv - vec2(0.0, uTexel.y), depthAt(vUv - vec2(0.0, uTexel.y)));
        if (abs(dx2.z) < abs(dx.z)) dx = dx2; if (abs(dy2.z) < abs(dy.z)) dy = dy2;
        vec3 n = normalize(cross(dx, dy)); float reach = clamp(uReach + z * 0.006, 1.5, 14.0); float wide = min(reach * uScale / z, 0.16);
        float turn = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 6.2831853, sum = 0.0;
        for (int k = 0; k < 14; k++) { float r = sqrt((float(k) + 0.6) / 14.0), a = float(k) * 2.3999632 + turn; vec2 uv = vUv + vec2(cos(a), sin(a) * (uTexel.y / uTexel.x)) * r * wide; float h = depthAt(uv); vec3 v = place(uv, h) - p; float l = length(v);
          sum += max(dot(n, v) / max(l, 0.001) - 0.09, 0.0) * smoothstep(reach * 1.7, reach * 0.35, l); }
        float open = 1.0 - clamp(sum / 14.0 * 2.5, 0.0, 0.92); gl_FragColor = vec4(mix(open, 1.0, smoothstep(1300.0, 2600.0, z)), z / 3000.0, 0.0, 1.0); }`,
      { tDepth: { value: null }, uUnproject: { value: new THREE.Matrix4() }, uTexel: { value: new THREE.Vector2() }, uNear: { value: 1 }, uFar: { value: 1 }, uReach: { value: 2.4 }, uScale: { value: 1 } });
    this.smooth = shader(`uniform sampler2D tMap; uniform vec2 uStep; varying vec2 vUv;
      void main(){ vec4 c = texture2D(tMap, vUv); float sum = c.r * 0.25, w = 0.25; for (int k = 1; k < 4; k++) { float g = exp(-float(k * k) / 6.0) * 0.25; for (int s = -1; s < 2; s += 2) { vec4 q = texture2D(tMap, vUv + uStep * float(k * s)); float e = g * smoothstep(0.0025 + c.g * 0.02, 0.0, abs(q.g - c.g)); sum += q.r * e; w += e; } } gl_FragColor = vec4(sum / w, c.g, 0.0, 1.0); }`, { tMap: { value: null }, uStep: { value: new THREE.Vector2() } });
    this.shrink = shader(`uniform sampler2D tMap; uniform vec2 uTexel; uniform float uCut; varying vec2 vUv;
      vec3 take(vec2 o){ return min(texture2D(tMap, vUv + o * uTexel).rgb, vec3(24.0)); }
      void main(){ vec3 c = take(vec2(0.0)) * 0.5 + (take(vec2(1.0, 1.0)) + take(vec2(-1.0, 1.0)) + take(vec2(1.0, -1.0)) + take(vec2(-1.0, -1.0))) * 0.125; float l = max(c.r, max(c.g, c.b)); gl_FragColor = vec4(uCut > 0.0 ? c * smoothstep(uCut, uCut * 2.4, l) : c, 1.0); }`, { tMap: { value: null }, uTexel: { value: new THREE.Vector2() }, uCut: { value: 0 } });
    this.grow = shader(`uniform sampler2D tMap; uniform vec2 uTexel; varying vec2 vUv;
      void main(){ vec3 c = vec3(0.0); for (int x = -1; x < 2; x++) for (int y = -1; y < 2; y++) c += texture2D(tMap, vUv + vec2(x, y) * uTexel).rgb * (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0); gl_FragColor = vec4(c / 16.0, 1.0); }`, { tMap: { value: null }, uTexel: { value: new THREE.Vector2() } }, { blending: THREE.AdditiveBlending, transparent: true });
    this.develop = shader(`uniform sampler2D tColour, tOpen, tBloom; uniform float uExposure, uTime, uAspect, uGrain, uStatic, uBlocks, uGlass; uniform vec2 uLines; varying vec2 vUv; ${FILM}
      float h(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
      void main(){ vec2 uv = vUv; if (uBlocks > 0.0) uv = mix(uv, (floor(uv * uLines / uBlocks) + 0.5) * uBlocks / uLines, 0.85);
        if (uStatic > 0.0) { float band = step(0.92 - uStatic * 0.25, h(vec2(floor(uv.y * 24.0), floor(uTime * 9.0)))); uv.x += band * (h(vec2(floor(uTime * 13.0), floor(uv.y * 24.0))) - 0.5) * 0.25 * uStatic; }
        vec3 c = texture2D(tColour, uv).rgb * mix(1.0, texture2D(tOpen, uv).r, 0.86) + texture2D(tBloom, uv).rgb * 0.34;
        vec2 q = vUv - 0.5; float edge = dot(q * vec2(min(uAspect, 1.9), 1.0), q * vec2(min(uAspect, 1.9), 1.0)); c *= uExposure * (1.0 - 0.42 * smoothstep(0.12, 0.95, edge));
        c = film(c * 1.12); c = mix(c, c * c * (3.0 - 2.0 * c), 0.28); float l = dot(c, vec3(0.2126, 0.7152, 0.0722)); c = mix(vec3(l), c, 1.12); c = mix(c, c * vec3(0.95, 1.0, 1.045), 0.55 * (1.0 - l));
        c = srgb(c); if (uGlass > 0.0) c = mix(c, vec3(h(vUv * uLines + fract(uTime))), uGlass);
        c += (h(gl_FragCoord.xy + fract(uTime) * 61.0) - 0.5) * uGrain; gl_FragColor = vec4(c, 1.0); }`,
      { tColour: { value: null }, tOpen: { value: null }, tBloom: { value: null }, uExposure: { value: 1 }, uTime: { value: 0 }, uAspect: { value: 1.7 }, uGrain: { value: 0.022 }, uStatic: { value: 0 }, uBlocks: { value: 0 }, uGlass: { value: 0 }, uLines: { value: new THREE.Vector2(320, 180) } });
    this.white = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    this.black = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1);
    this.white.needsUpdate = this.black.needsUpdate = true;
    this.feeds = new Map();
  }

  #target(w, h, options = {}) {
    return new THREE.WebGLRenderTarget(Math.max(1, Math.floor(w)), Math.max(1, Math.floor(h)), { type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, ...options });
  }

  resize(width, height, ratio, fine) {
    this.#drop();
    const [w, h] = [Math.floor(width * ratio), Math.floor(height * ratio)];
    Object.assign(this, { width: w, height: h, ratio, fine });
    this.frame = this.#target(w, h, { depthBuffer: true, samples: fine ? 4 : 0 });
    this.frame.depthTexture = new THREE.DepthTexture(this.frame.width, this.frame.height, THREE.UnsignedIntType);
    this.open = fine ? [0, 1].map(() => this.#target(w / 2, h / 2)) : null;
    this.glow = [2, 4, 8, 16, 32].map((d) => this.#target(w / d, h / d));
  }

  #pass(material, target) {
    this.quad.material = material;
    this.renderer.setRenderTarget(target);
    this.renderer.render(this.quad, this.flat);
  }

  render(scene, camera, seconds) {
    const { renderer, frame } = this;
    renderer.setRenderTarget(frame);
    renderer.clear();
    renderer.render(scene, camera);
    if (this.open) {
      const u = this.occlusion.uniforms;
      u.tDepth.value = frame.depthTexture;
      u.uUnproject.value.copy(camera.projectionMatrixInverse);
      u.uTexel.value.set(1 / this.open[0].width, 1 / this.open[0].height);
      Object.assign(u.uNear, { value: camera.near });
      Object.assign(u.uFar, { value: camera.far });
      u.uScale.value = camera.projectionMatrix.elements[0] * 0.5;
      this.#pass(this.occlusion, this.open[0]);
      this.smooth.uniforms.tMap.value = this.open[0].texture;
      this.smooth.uniforms.uStep.value.set(1 / this.open[0].width, 0);
      this.#pass(this.smooth, this.open[1]);
      this.smooth.uniforms.tMap.value = this.open[1].texture;
      this.smooth.uniforms.uStep.value.set(0, 1 / this.open[0].height);
      this.#pass(this.smooth, this.open[0]);
    }
    this.glow.forEach((t, k) => {
      const from = k ? this.glow[k - 1] : frame;
      this.shrink.uniforms.tMap.value = from.texture;
      this.shrink.uniforms.uTexel.value.set(1 / from.width, 1 / from.height);
      this.shrink.uniforms.uCut.value = k ? 0 : 1.15;
      this.#pass(this.shrink, t);
    });
    renderer.autoClear = false;
    for (let k = this.glow.length - 1; k > 0; k -= 1) {
      this.grow.uniforms.tMap.value = this.glow[k].texture;
      this.grow.uniforms.uTexel.value.set(1 / this.glow[k].width, 1 / this.glow[k].height);
      this.#pass(this.grow, this.glow[k - 1]);
    }
    const u = this.develop.uniforms;
    u.tColour.value = frame.texture;
    u.tOpen.value = this.open ? this.open[0].texture : this.white;
    u.tBloom.value = this.glow[0].texture;
    u.uExposure.value = this.exposure;
    u.uTime.value = seconds % 100;
    u.uAspect.value = this.width / this.height;
    u.uGrain.value = 0.02;
    u.uStatic.value = u.uBlocks.value = u.uGlass.value = 0;
    this.#pass(this.develop, null);
    this.#frames(seconds);
    renderer.autoClear = true;
  }

  /** One more look at the scene, small, for a camera carried by a device. */
  shoot(id, scene, camera, width, height) {
    let feed = this.feeds.get(id);
    if (!feed || feed.target.width !== width) {
      feed?.target.dispose();
      feed = { target: this.#target(width, height, { depthBuffer: true, samples: 2 }) };
      this.feeds.set(id, feed);
    }
    this.renderer.setRenderTarget(feed.target);
    this.renderer.clear();
    this.renderer.render(scene, camera);
    return feed;
  }

  /** Pictures go straight into the page's empty frames, coded as coarsely as their radio link demands. */
  #frames(seconds) {
    if (!this.windows?.length) return;
    const { renderer } = this;
    const u = this.develop.uniforms;
    u.tOpen.value = this.white;
    u.tBloom.value = this.black;
    renderer.setScissorTest(true);
    for (const w of this.windows) {
      const feed = this.feeds.get(w.id);
      const [x, y, wide, high] = [w.x, this.height / this.ratio - w.y - w.height, w.width, w.height];
      renderer.setViewport(x, y, wide, high);
      renderer.setScissor(x, y, wide, high);
      u.tColour.value = feed && !w.lost ? feed.target.texture : this.black;
      u.uBlocks.value = w.blocks || 0;
      u.uStatic.value = w.noise || 0;
      u.uGlass.value = w.lost ? 0.16 : 0;
      u.uAspect.value = wide / high;
      u.uGrain.value = 0.05;
      u.uLines.value.set(wide * 1.2, high * 1.2);
      u.uTime.value = seconds % 100;
      this.#pass(this.develop, null);
    }
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, this.width / this.ratio, this.height / this.ratio);
  }

  forget(ids) {
    for (const [id, feed] of this.feeds) if (!ids.has(id)) { feed.target.dispose(); this.feeds.delete(id); }
  }

  #drop() {
    [this.frame, ...(this.open || []), ...(this.glow || [])].forEach((t) => { t?.depthTexture?.dispose(); t?.dispose(); });
  }

  dispose() {
    this.#drop();
    this.forget(new Set());
    [this.occlusion, this.smooth, this.shrink, this.grow, this.develop, this.white, this.black, this.quad.geometry].forEach((r) => r.dispose());
  }
}
