// Photographic material and skies, loaded once and shared by every scene.
import * as THREE from "three";
import { RGBELoader } from "three/examples/jsm/loaders/RGBELoader.js";
import surfaceColour from "../../assets/world/surface_colour.webp";
import surfaceDetail from "../../assets/world/surface_detail.webp";
import facadeColour from "../../assets/world/facade_colour.webp";
import facadeDetail from "../../assets/world/facade_detail.webp";

const DOMES = import.meta.glob("../../assets/world/sky/*.webp", { eager: true, query: "?url", import: "default" });
const LIGHTS = import.meta.glob("../../assets/world/sky/*.hdr", { eager: true, query: "?url", import: "default" });
const SITES = import.meta.glob("../../assets/sites/*.webp", { eager: true, query: "?url", import: "default" });
const pick = (table, name) => Object.entries(table).find(([path]) => path.split("/").pop().startsWith(`${name}.`))?.[1];

// Layers of the surface array and how many metres one tile covers.
export const SURFACE = { asphalt: 0, paving: 1, grass: 2, litter: 3, dirt: 4, rock: 5, mud: 6, rubble: 7, debris: 8, clay: 9, slate: 10, concrete: 11, sand: 12, steel: 13, canopy: 14 };
export const SURFACE_SIZE = [7, 5, 22, 9, 24, 46, 6, 5, 4, 3.2, 4, 6, 18, 2.4, 46, 1];
// Facade layers: metres across and up, width of a window bay, height of a storey.
export const FACADE = { brick: 0, stone: 1, granite: 2, strip: 3, pillar: 4, glass: 5, dark: 6, curtain: 7, slabWarm: 8, slabGrey: 9, slabBrick: 10, towerWarm: 11, towerCool: 12, village: 13, school: 14, shops: 15 };
export const FACADE_SIZE = [[21, 21], [21, 21], [21, 21], [43, 43], [43, 43], [32, 32], [43, 43], [30, 30], [14.4, 12], [14.4, 12], [14.4, 12], [14.4, 12], [14.4, 12], [12, 10.2], [21.6, 14.4], [28.8, 16.8]];
export const FACADE_CELL = [[3.5, 3.5], [3.5, 3.5], [3.5, 3.5], [1.8, 3.6], [3.6, 3.6], [2, 4], [5.4, 3.6], [2.15, 3.75], [3.6, 3], [3.6, 3], [3.6, 3], [3.6, 3], [3.6, 3], [4, 3.4], [3.6, 3.6], [4.11, 4.2]];

async function bitmap(url) {
  const reply = await fetch(url);
  if (!reply.ok) throw new Error(`素材加载失败（${reply.status}）`);
  return createImageBitmap(await reply.blob());
}

const FILES = [[surfaceColour, true], [surfaceDetail, false], [facadeColour, true], [facadeDetail, false]];
let tiles = null;
/** Decoded off the main thread, cut into square tiles.  Called as soon as the page opens, before the scene arrives. */
export function preload() {
  tiles ||= Promise.all(FILES.map(async ([url]) => {
    const image = await bitmap(url);
    const side = image.width / 2;
    const cut = await Promise.all(Array.from({ length: (image.height / side) * 2 }, (_, k) => createImageBitmap(image, (k % 2) * side, Math.floor(k / 2) * side, side, side, { premultiplyAlpha: "none", colorSpaceConversion: "none" })));
    image.close();
    return cut;
  })).catch((error) => { tiles = null; throw error; });
  return tiles;
}

const uploaded = new WeakMap(); // one set per graphics context, kept while places are switched
/** Hands the tiles straight to the graphics card: no pixel passes through script memory. */
export async function loadMaterials(renderer) {
  if (uploaded.has(renderer)) return uploaded.get(renderer);
  const sets = await preload();
  const gl = renderer.getContext();
  const made = sets.map((cut, n) => {
    const side = cut[0].width;
    const texture = new THREE.DataArrayTexture(null, side, side, cut.length);
    Object.assign(texture, { wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: true, anisotropy: 8, colorSpace: FILES[n][1] ? THREE.SRGBColorSpace : THREE.NoColorSpace });
    texture.source.dataReady = false; // storage only; the pixels follow below
    texture.needsUpdate = true;
    renderer.initTexture(texture);
    renderer.state.bindTexture(gl.TEXTURE_2D_ARRAY, renderer.properties.get(texture).__webglTexture);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    cut.forEach((tile, k) => { gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, k, side, side, 1, gl.RGBA, gl.UNSIGNED_BYTE, tile); tile.close(); });
    gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
    renderer.state.unbindTexture();
    return texture;
  });
  tiles = null;
  const [surface, surfaceNormal, facade, facadeNormal] = made;
  const materials = { surface, surfaceNormal, facade, facadeNormal };
  uploaded.set(renderer, materials);
  return materials;
}

/** Pictures are decoded off the main thread as well; ImageBitmap has to be turned over while decoding. */
const texture = async (url, options) => {
  const image = await createImageBitmap(await (await fetch(url)).blob(), { imageOrientation: "flipY", premultiplyAlpha: "none", colorSpaceConversion: "none" });
  return Object.assign(new THREE.Texture(image), { flipY: false, needsUpdate: true }, options);
};

export async function loadSky(name) {
  const [light, dome] = await Promise.all([new RGBELoader().setDataType(THREE.HalfFloatType).loadAsync(pick(LIGHTS, name)), texture(pick(DOMES, name), { wrapS: THREE.RepeatWrapping, minFilter: THREE.LinearFilter, generateMipmaps: false, colorSpace: THREE.NoColorSpace })]);
  light.mapping = THREE.EquirectangularReflectionMapping;
  return { light, dome };
}

export const loadSatellite = (disaster) => texture(pick(SITES, disaster), { colorSpace: THREE.SRGBColorSpace, anisotropy: 8 });
