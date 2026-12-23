// Sky, light and haze of the hour the disaster struck.
import * as THREE from "three";
import { loadSky } from "./assets.js";

// `sun` turns the photographed sun towards this compass bearing; `dusk` tells how much artificial light shows.
export const MOODS = {
  rainstorm: { sky: "overcast_soil_puresky", light: 1.0, dome: 0.8, sun: 250, power: 0.9, tint: "#cfdbe6", haze: 0.00026, dusk: 0.9, wet: 1, exposure: 1.0, cloud: 0.004 },
  typhoon: { sky: "kloofendal_overcast_puresky", light: 0.92, dome: 0.6, sun: 200, power: 0.9, tint: "#ccd8df", haze: 0.0002, dusk: 0.5, wet: 1, exposure: 1.0, cloud: 0.02 },
  flood: { sky: "mud_road_puresky", light: 1.5, dome: 1.1, sun: 170, power: 0.9, tint: "#e4e8e8", haze: 0.00012, dusk: 0.25, wet: 0.7, exposure: 0.98, cloud: 0.002 },
  earthquake: { sky: "drackenstein_quarry_puresky", light: 1.1, dome: 1.0, sun: 282, power: 3.4, tint: "#ffd9ae", haze: 0.00011, dusk: 0.35, wet: 0, exposure: 0.98, cloud: 0.001 },
  debris_flow: { sky: "kloppenheim_07_puresky", light: 1.2, dome: 0.95, sun: 80, power: 1.2, tint: "#dcd6d2", haze: 0.00018, dusk: 0.75, wet: 0.9, exposure: 1.05, cloud: 0.002 },
};
export const moodOf = (disaster) => MOODS[disaster] || MOODS.flood;

let patched = false;
/** Haze thins with height, so ridges and towers rise out of it.  Replaces the flat fog of the library. */
function patchFog() {
  if (patched) return;
  patched = true;
  THREE.ShaderChunk.fog_pars_vertex = "#ifdef USE_FOG\n varying vec3 vHaze;\n#endif";
  THREE.ShaderChunk.fog_vertex = `#ifdef USE_FOG
  { vec4 hazePoint = vec4(transformed, 1.0);
    #ifdef USE_INSTANCING
      hazePoint = instanceMatrix * hazePoint;
    #endif
    vHaze = (modelMatrix * hazePoint).xyz; }
#endif`;
  THREE.ShaderChunk.fog_pars_fragment = "#ifdef USE_FOG\n uniform vec3 fogColor; varying vec3 vHaze; uniform float fogDensity;\n#endif";
  THREE.ShaderChunk.fog_fragment = `#ifdef USE_FOG
  { vec3 hazeRay = vHaze - cameraPosition;
    float hazeRise = 0.5 * (max(vHaze.y, 0.0) + max(cameraPosition.y, 0.0));
    float hazeDepth = length(hazeRay) * fogDensity * exp(-hazeRise / 620.0);
    gl_FragColor.rgb = mix(gl_FragColor.rgb, fogColor, 1.0 - exp(-hazeDepth * hazeDepth * 0.6 - hazeDepth * 0.55)); }
#endif`;
}

/** Brightest direction and mean horizon colour of an equirectangular sky. */
function survey(light) {
  const { data, width, height } = light.image;
  const read = (i) => THREE.DataUtils.fromHalfFloat(data[i]);
  let best = { value: -1, x: 0, y: 0 };
  const horizon = [0, 0, 0];
  let count = 0;
  for (let y = 0; y < height * 0.5; y += 2) {
    for (let x = 0; x < width; x += 2) {
      const i = (y * width + x) * 4;
      const c = [read(i), read(i + 1), read(i + 2)];
      const value = c[0] + c[1] + c[2];
      if (value > best.value) best = { value, x, y };
      if (y > height * 0.455) { c.forEach((v, k) => { horizon[k] += Math.min(v, 4); }); count += 1; }
    }
  }
  return { azimuth: (best.x / width) * Math.PI * 2, elevation: (0.5 - best.y / height) * Math.PI, horizon: horizon.map((v) => v / count) };
}

export class Atmosphere {
  constructor(renderer, scene, disaster, size) {
    patchFog();
    Object.assign(this, { renderer, scene, size, mood: moodOf(disaster), flash: 0 });
    this.fogColor = new THREE.Color("#8d979b");
    scene.fog = new THREE.FogExp2(this.fogColor, this.mood.haze * (3000 / size));
    scene.background = null;
    this.uniforms = { uDome: { value: null }, uPower: { value: this.mood.dome }, uHaze: { value: this.fogColor }, uTurn: { value: 0 }, uFlash: { value: 0 }, uDrift: { value: 0 } };
    const dome = new THREE.Mesh(new THREE.SphereGeometry(1, 64, 32), new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false, depthTest: false, uniforms: this.uniforms,
      vertexShader: "varying vec3 vDir; void main(){ vDir = position; vec4 p = projectionMatrix * vec4(mat3(viewMatrix) * position, 1.0); gl_Position = p.xyww; }",
      fragmentShader: `uniform sampler2D uDome; uniform vec3 uHaze; uniform float uPower, uTurn, uFlash, uDrift; varying vec3 vDir;
        void main(){ vec3 d = normalize(vDir); float up = asin(clamp(d.y, -1.0, 1.0)); up = up > 0.0 ? up * (1.0 + 1.9 * exp(-up * 3.2)) : up; // clouds hang lower, as they do under a storm
          vec2 spot = vec2(atan(d.z, d.x) / 6.2831853 + 0.5 + uTurn + uDrift, clamp((up + 0.0698) / 1.6406, 0.0, 1.0));
          vec2 ex = dFdx(spot), ey = dFdy(spot); ex.x -= round(ex.x); ey.x -= round(ey.x);
          vec3 c = pow(textureGrad(uDome, spot, ex, ey).rgb, vec3(2.2)); c = c / max(1.0 - c, 0.004) * uPower;
          c *= 1.0 + uFlash * 2.2 * smoothstep(-0.05, 0.6, d.y);
          gl_FragColor = vec4(mix(uHaze * (1.0 + uFlash), c, smoothstep(-0.01, 0.085, d.y)), 1.0); }`,
    }));
    dome.frustumCulled = false;
    dome.renderOrder = -10;
    scene.add(dome);
    this.sun = new THREE.DirectionalLight(this.mood.tint, this.mood.power);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(4096, 4096);
    this.sun.shadow.bias = -0.0003;
    this.sun.shadow.normalBias = 1.2;
    this.sun.shadow.radius = this.mood.power > 1.5 ? 2 : 6;
    scene.add(this.sun, this.sun.target);
    this.reach = 0;
  }

  async load() {
    const { light, dome } = await loadSky(this.mood.sky);
    const found = survey(light);
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.environment = pmrem.fromEquirectangular(light);
    pmrem.dispose();
    this.scene.environment = this.environment.texture;
    const gain = found.horizon.reduce((a, b) => a + b, 0) / 3;
    this.gain = this.mood.light / Math.max(gain, 1e-3); // every sky gives the same amount of light before the mood is applied
    this.scene.environmentIntensity = this.gain;
    const average = found.horizon.map((v) => (v / gain) * this.mood.dome * 0.56);
    this.fogColor.setRGB(...average);
    // compass bearing (0 north, clockwise) to the angle used by the sky: east is +x, north is -z
    const wanted = ((this.mood.sun - 90) * Math.PI) / 180;
    const shown = found.azimuth - Math.PI;
    this.turn = wanted - shown;
    this.scene.environmentRotation.set(0, -this.turn, 0);
    this.uniforms.uTurn.value = -this.turn / (Math.PI * 2);
    this.uniforms.uDome.value = dome;
    const high = Math.max(found.elevation, 0.5);
    this.toSun = new THREE.Vector3(Math.cos(wanted) * Math.cos(high), Math.sin(high), Math.sin(wanted) * Math.cos(high));
    light.dispose();
  }

  /** Shadows are spent where the camera looks. */
  follow(target, distance) {
    if (!this.toSun) return false;
    const reach = THREE.MathUtils.clamp(distance * 0.95, 260, this.size * 0.72);
    const step = reach / 24;
    const at = new THREE.Vector3(Math.round(target.x / step) * step, target.y, Math.round(target.z / step) * step);
    if (this.at && this.at.distanceTo(at) < 1 && Math.abs(this.reach / reach - 1) < 0.12) return false;
    this.at = at;
    this.reach = reach;
    const camera = this.sun.shadow.camera;
    Object.assign(camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 10, far: reach * 6 + 1500 });
    camera.updateProjectionMatrix();
    this.sun.target.position.copy(at);
    this.sun.position.copy(at).addScaledVector(this.toSun, reach * 2.4 + 700);
    this.sun.target.updateMatrixWorld();
    return true;
  }

  tick(dt, rain) {
    this.uniforms.uDrift.value += dt * this.mood.cloud * 0.02;
    // rare, soft lightning; none for people who ask for less motion
    if (rain > 25 && !window.matchMedia("(prefers-reduced-motion: reduce)").matches && Math.random() < dt * 0.05) this.flash = 0.5 + Math.random() * 0.4;
    this.flash = Math.max(0, this.flash - dt * 1.9);
    const beat = this.flash * (0.75 + 0.25 * Math.sin(this.flash * 40));
    this.uniforms.uFlash.value = beat;
    if (this.gain) this.scene.environmentIntensity = this.gain * (1 + beat * 0.7);
  }

  dispose() {
    this.environment?.dispose();
    this.uniforms.uDome.value?.dispose();
    this.sun.shadow.map?.dispose();
  }
}
