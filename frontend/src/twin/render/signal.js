// Street-level signal from the engine: drives the lamps, and can be laid over the ground as a map.
import * as THREE from "three";

export class SignalMap {
  constructor(payload, ground, uniforms) {
    this.n = 96;
    this.goal = new Float32Array(this.n * this.n * 2);
    this.now = new Float32Array(this.n * this.n * 2);
    this.bytes = new Uint8Array(this.n * this.n * 4);
    this.texture = new THREE.DataTexture(this.bytes, this.n, this.n, THREE.RGBAFormat);
    this.texture.minFilter = this.texture.magFilter = THREE.LinearFilter;
    this.texture.needsUpdate = true;
    uniforms.uSignal = { value: this.texture };
    const n = 180;
    const geometry = new THREE.PlaneGeometry(payload.size, payload.size, n, n).rotateX(-Math.PI / 2);
    const p = geometry.attributes.position;
    for (let k = 0; k < p.count; k += 1) p.setY(k, ground.at(p.getX(k) + ground.half, ground.half - p.getZ(k)) + 1.6);
    this.mesh = new THREE.Mesh(geometry, new THREE.ShaderMaterial({ transparent: true, depthWrite: false, uniforms: { uSignal: uniforms.uSignal, uSize: { value: payload.size } }, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4,
      vertexShader: "varying vec2 vQ; uniform float uSize; void main(){ vQ = vec2(position.x, -position.z) / uSize + 0.5; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
      fragmentShader: `uniform sampler2D uSignal; varying vec2 vQ;
        void main(){ vec2 s = texture2D(uSignal, vQ).rg; float level = max(s.r, s.g); float dbm = level * 64.0 - 125.0; float own = step(s.r + 0.02, s.g);
          vec3 c = mix(vec3(0.75, 0.10, 0.04), vec3(0.95, 0.55, 0.08), smoothstep(-122.0, -112.0, dbm)); c = mix(c, vec3(0.10, 0.62, 0.42), smoothstep(-112.0, -98.0, dbm)); c = mix(c, vec3(0.05, 0.42, 0.85), smoothstep(-92.0, -70.0, dbm)); c = mix(c, vec3(0.45, 0.35, 0.75), own * 0.8);
          float f = dbm / 10.0; float line = 1.0 - smoothstep(0.0, fwidth(f) * 1.6, abs(fract(f + 0.5) - 0.5)); gl_FragColor = vec4(c * 0.75 + line * 0.35, 0.34 + 0.25 * line); }` }));
    this.mesh.visible = false;
    this.mesh.renderOrder = 3;
  }

  set(n, data, instant) {
    for (let k = 0; k < n * n * 2; k += 1) this.goal[k] = data[k];
    if (instant) this.now.set(this.goal);
    this.moving = true;
  }

  at(u, v) {
    const [i, j] = [Math.min(Math.max((u * this.n) | 0, 0), this.n - 1), Math.min(Math.max((v * this.n) | 0, 0), this.n - 1)];
    return this.goal[(j * this.n + i) * 2] / 255;
  }

  tick(dt) {
    if (!this.moving) return;
    const ease = 1 - Math.exp(-dt * 1.8);
    let rest = 0;
    for (let k = 0; k < this.n * this.n; k += 1) for (let c = 0; c < 2; c += 1) {
      const m = k * 2 + c;
      const gap = this.goal[m] - this.now[m];
      this.now[m] += gap * ease;
      rest = Math.max(rest, Math.abs(gap));
      this.bytes[k * 4 + c] = this.now[m];
    }
    this.moving = rest > 0.6;
    this.texture.needsUpdate = true;
  }

  dispose() { this.texture.dispose(); this.mesh.geometry.dispose(); this.mesh.material.dispose(); }
}
