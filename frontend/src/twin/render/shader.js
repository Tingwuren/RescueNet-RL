// Snippets shared by the surface shaders, and one helper that splices them into the physical material.
import * as THREE from "three";

export const NOISE = `
float hash11(float p){ p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
float hash21(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float noise2(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2(1, 0)), f.x), mix(hash21(i + vec2(0, 1)), hash21(i + vec2(1, 1)), f.x), f.y); }
float cloud2(vec2 p){ return noise2(p) * 0.5 + noise2(p * 2.13 + 7.1) * 0.27 + noise2(p * 4.31 + 3.7) * 0.15 + noise2(p * 8.9) * 0.08; }
`;

/**
 * Physical material whose surface is described by one GLSL block.
 * The block may set: diffuseColor.rgb, sRough, sMetal, sShine (reflectance), sGlow (emission), sOcclude, and sNormal (world space).
 */
export function surfaceMaterial({ name, uniforms, vertexPars = "", vertex = "", pars = "", surface, defines = {}, ...options }) {
  const material = new THREE.MeshStandardMaterial({ roughness: 1, metalness: 0, ...options });
  Object.assign(material.defines ||= {}, defines);
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", `#include <common>\nvarying vec3 vWorld; varying vec3 vFace;\n${vertexPars}`)
      .replace("#include <beginnormal_vertex>", "vec3 objectNormal = vec3(normal);\nvec3 place = vec3(position);\n__SHAPE__")
      .replace("#include <begin_vertex>", "vec3 transformed = place;")
      .replace("#include <worldpos_vertex>", `#include <worldpos_vertex>
{ vec4 w = vec4(transformed, 1.0); vec3 f = objectNormal;
#ifdef USE_INSTANCING
  w = instanceMatrix * w; f = mat3(instanceMatrix) * f;
#endif
  vWorld = (modelMatrix * w).xyz; vFace = normalize(mat3(modelMatrix) * f); }`)
      .replace("__SHAPE__", vertex);
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>\nvarying vec3 vWorld; varying vec3 vFace;\nprecision highp sampler2DArray;\n${NOISE}\n${pars}`)
      .replace("#include <color_fragment>", `#include <color_fragment>
float sRough = 0.9, sMetal = 0.0, sShine = 0.04, sOcclude = 1.0; vec3 sGlow = vec3(0.0); vec3 sNormal = normalize(vFace);
${surface}`)
      .replace("#include <roughnessmap_fragment>", "float roughnessFactor = clamp(sRough, 0.03, 1.0);")
      .replace("#include <metalnessmap_fragment>", "float metalnessFactor = sMetal;")
      .replace("#include <normal_fragment_maps>", "normal = normalize((viewMatrix * vec4(sNormal, 0.0)).xyz);\n#ifdef DOUBLE_SIDED\n normal *= faceDirection;\n#endif")
      .replace("#include <emissivemap_fragment>", "totalEmissiveRadiance += sGlow;")
      .replace("#include <lights_physical_fragment>", "#include <lights_physical_fragment>\nmaterial.specularColor = max(material.specularColor, vec3(sShine));")
      .replace("#include <aomap_fragment>", "reflectedLight.indirectDiffuse *= sOcclude; reflectedLight.indirectSpecular *= mix(1.0, sOcclude, 0.7); reflectedLight.directDiffuse *= mix(1.0, sOcclude, 0.35);");
  };
  material.customProgramCacheKey = () => `${name}|${Object.keys(defines).join()}`;
  return material;
}

/** Tangent-space detail onto a world normal, with the two in-plane axes given. */
export const BUMP = "vec3 bump(vec3 n, vec3 t, vec3 b, vec2 d, float k){ d = (d * 2.0 - 1.0) * k; return normalize(t * d.x + b * d.y + n * sqrt(max(1.0 - dot(d, d), 0.05))); }";
