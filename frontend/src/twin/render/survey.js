// Signal strength over a surveyed town as a glowing relief: one side measured, the other side simulated.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Picture } from "./post.js";

const RELIEF = 0.16; // exaggeration is 5: a cell is 30 m wide and one unit here
const TALL = 11;

export class Survey {
  constructor(canvas, { count, cells }, onSplit) {
    this.canvas = canvas;
    this.onSplit = onSplit;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: "high-performance" });
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.setClearColor("#04080b", 1);
    this.picture = new Picture(this.renderer, 1.0);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 1, 600);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.06, enablePan: false, minDistance: 55, maxDistance: 190, maxPolarAngle: 1.35, minPolarAngle: 0.35, autoRotate: true, autoRotateSpeed: 0.35 });
    this.camera.position.set(-70, 74, 128);
    this.cells = cells;
    this.uniforms = { uSplit: { value: 0 }, uTime: { value: 0 }, uMode: { value: 0 }, uPick: { value: -1 } };
    const place = new Float32Array(count * 3);
    const value = new Float32Array(count * 3);
    for (let k = 0; k < count; k += 1) {
      const [col, row, dem, real, sim, held] = cells.subarray(k * 6, k * 6 + 6);
      place.set([col - 50.5, dem * RELIEF - 8, 50.5 - row], k * 3);
      value.set([real, sim, held], k * 3);
    }
    this.place = place;
    const box = new THREE.BoxGeometry(0.86, 1, 0.86).translate(0, 0.5, 0);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = box.index;
    ["position", "normal"].forEach((n) => geometry.setAttribute(n, box.attributes[n]));
    geometry.setAttribute("aPlace", new THREE.InstancedBufferAttribute(place, 3));
    geometry.setAttribute("aValue", new THREE.InstancedBufferAttribute(value, 3));
    geometry.instanceCount = count;
    const columns = new THREE.Mesh(geometry, new THREE.ShaderMaterial({ uniforms: this.uniforms,
      vertexShader: `attribute vec3 aPlace, aValue; uniform float uSplit, uTime, uMode; varying float vLevel, vUp, vNear, vError, vLit; varying vec3 vN;
        void main(){ float side = smoothstep(-0.8, 0.8, aPlace.x - uSplit); float dbm = mix(aValue.x, aValue.y, side); vError = abs(aValue.y - aValue.x);
          float level = clamp((dbm + 125.0) / 72.0, 0.02, 1.0); float grow = smoothstep(0.0, 1.0, uTime * 0.75 - length(aPlace.xz) * 0.016);
          float tall = mix(level * ${TALL}.0, 0.5 + vError * 0.42, uMode) * grow; vNear = exp(-abs(aPlace.x - uSplit) * 0.55) * (1.0 - uMode);
          vec3 p = vec3(aPlace.x + position.x, aPlace.y + position.y * tall, aPlace.z + position.z); vLevel = level; vUp = position.y * grow; vN = normal; vLit = grow;
          gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0); }`,
      fragmentShader: `uniform float uMode; varying float vLevel, vUp, vNear, vError, vLit; varying vec3 vN;
        vec3 ramp(float t){ vec3 a = vec3(0.02, 0.05, 0.16), b = vec3(0.02, 0.22, 0.52), c = vec3(0.0, 0.50, 0.62), d = vec3(0.20, 0.85, 0.32), e = vec3(1.0, 0.62, 0.10);
          return t < 0.25 ? mix(a, b, t * 4.0) : t < 0.5 ? mix(b, c, t * 4.0 - 1.0) : t < 0.75 ? mix(c, d, t * 4.0 - 2.0) : mix(d, e, t * 4.0 - 3.0); }
        void main(){ vec3 c = ramp(vLevel); vec3 err = mix(vec3(0.03, 0.42, 0.36), vec3(1.0, 0.22, 0.08), smoothstep(3.0, 16.0, vError)); c = mix(c, err, uMode);
          float face = vN.y > 0.5 ? 0.62 : 0.15 + 0.22 * abs(vN.x); float fade = 0.12 + 0.88 * pow(max(vUp, 0.0), 1.6); c = c * face * fade; c += vec3(0.75, 0.95, 1.0) * vNear * (0.12 + 0.75 * max(vUp, 0.0)) * vLit; gl_FragColor = vec4(c, 1.0); }` }));
    columns.frustumCulled = false;
    this.scene.add(columns);
    // the cutting plane
    this.blade = new THREE.Mesh(new THREE.PlaneGeometry(104, 34), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, uniforms: this.uniforms,
      vertexShader: "varying vec2 vQ; void main(){ vQ = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
      fragmentShader: "uniform float uTime, uMode; varying vec2 vQ; void main(){ float edge = smoothstep(0.012, 0.0, abs(vQ.y - 0.97)) + smoothstep(0.004, 0.0, min(vQ.x, 1.0 - vQ.x)); float scan = 0.5 + 0.5 * sin(vQ.y * 150.0 - uTime * 3.0); float a = (0.030 + 0.035 * scan) * smoothstep(0.0, 0.25, vQ.y) + edge * 0.7; gl_FragColor = vec4(vec3(0.45, 0.85, 1.0) * a * (1.0 - uMode), a); }" }));
    this.blade.rotation.y = Math.PI / 2;
    this.blade.position.y = 6;
    this.scene.add(this.blade);
    const floor = new THREE.GridHelper(150, 50, "#123040", "#0a1c26");
    floor.position.y = -9;
    this.scene.add(floor);
    this.clock = new THREE.Clock();
    this.split = 0;
    this.auto = true;
    this.#pointer();
  }

  /** Drag near the plane moves it; anywhere else turns the view. */
  #pointer() {
    const ray = new THREE.Raycaster();
    const ground = new THREE.Plane(new THREE.Vector3(0, 1, 0), -4);
    const at = (e) => { const r = this.canvas.getBoundingClientRect(); ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), this.camera); return ray.ray.intersectPlane(ground, new THREE.Vector3()); };
    let held = false;
    const near = (e) => { const p = at(e); return p && !this.uniforms.uMode.value && Math.abs(p.x - this.split) < 7 && Math.abs(p.z) < 56 ? p : null; };
    const run = {
      pointerdown: (e) => { if (near(e)) { held = true; this.auto = false; this.controls.enabled = false; this.canvas.setPointerCapture(e.pointerId); } },
      pointermove: (e) => { if (held) { const p = at(e); if (p) this.split = Math.min(Math.max(p.x, -50), 50); } this.canvas.style.cursor = held || near(e) ? "ew-resize" : "grab"; this.hover = e; },
      pointerup: () => { held = false; this.controls.enabled = true; },
      pointerleave: () => { this.hover = null; },
    };
    Object.entries(run).forEach(([k, f]) => this.canvas.addEventListener(k, f, { capture: true }));
    this.unbind = () => Object.entries(run).forEach(([k, f]) => this.canvas.removeEventListener(k, f, { capture: true }));
  }

  resize(width, height, shift = 0) {
    const ratio = Math.min(window.devicePixelRatio || 1, 1.5);
    this.renderer.setPixelRatio(ratio);
    this.renderer.setSize(width, height, false);
    this.picture.resize(width, height, ratio, false, 4);
    this.camera.aspect = width / height;
    this.camera.setViewOffset(width, height, shift, 0, width, height);
    this.camera.updateProjectionMatrix();
    Object.assign(this, { width, height });
  }

  setMode(error) { this.wanted = error ? 1 : 0; }

  start() {
    const frame = () => {
      this.handle = requestAnimationFrame(frame);
      const dt = Math.min(this.clock.getDelta(), 0.1);
      const now = (this.uniforms.uTime.value += dt);
      const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      this.controls.autoRotate = !still;
      if (this.auto && !still) this.split = Math.sin(now * 0.32 - 1.2) * 24;
      this.uniforms.uSplit.value += (this.split - this.uniforms.uSplit.value) * Math.min(dt * 7, 1);
      this.uniforms.uMode.value += ((this.wanted || 0) - this.uniforms.uMode.value) * Math.min(dt * 4, 1);
      if (Math.abs((this.wanted || 0) - this.uniforms.uMode.value) < 0.004) this.uniforms.uMode.value = this.wanted || 0;
      this.blade.position.x = this.uniforms.uSplit.value;
      this.blade.visible = this.uniforms.uMode.value < 0.98;
      this.controls.update();
      this.camera.updateMatrixWorld();
      this.picture.render(this.scene, this.camera, now);
      const mark = (x) => { const v = new THREE.Vector3(x, 26, 6).project(this.camera); return { x: ((v.x + 1) / 2) * this.width, y: ((1 - v.y) / 2) * this.height }; };
      this.onSplit?.(mark(this.uniforms.uSplit.value - 13), mark(this.uniforms.uSplit.value + 13));
    };
    frame();
  }

  stop() { cancelAnimationFrame(this.handle); }

  dispose() {
    this.stop();
    this.unbind();
    this.controls.dispose();
    this.picture.dispose();
    this.scene.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); });
    this.renderer.dispose();
  }
}
