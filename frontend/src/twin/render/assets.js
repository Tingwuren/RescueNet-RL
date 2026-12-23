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

/** Two columns of square tiles become the layers of one array texture. */
async function layers(url, srgb, side) {
  const image = await bitmap(url);
  const tile = image.width / 2;
  const count = (image.height / tile) * 2;
  const data = new Uint8Array(side * side * 4 * count);
  const canvas = Object.assign(document.createElement("canvas"), { width: side, height: side });
  const pen = canvas.getContext("2d", { willReadFrequently: true });
  for (let k = 0; k < count; k += 1) {
    pen.drawImage(image, (k % 2) * tile, Math.floor(k / 2) * tile, tile, tile, 0, 0, side, side);
    data.set(pen.getImageData(0, 0, side, side).data, k * side * side * 4);
  }
  image.close();
  const texture = new THREE.DataArrayTexture(data, side, side, count);
  Object.assign(texture, { wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: true, anisotropy: 8, colorSpace: srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace, needsUpdate: true });
  texture.onUpdate = () => { texture.image.data = new Uint8Array(0); texture.onUpdate = null; }; // the GPU has it now
  return texture;
}

let shared = null;
export function loadMaterials(side = 1024) {
  shared ||= Promise.all([layers(surfaceColour, true, side), layers(surfaceDetail, false, side), layers(facadeColour, true, side), layers(facadeDetail, false, side)])
    .then(([surface, surfaceNormal, facade, facadeNormal]) => ({ surface, surfaceNormal, facade, facadeNormal }))
    .catch((error) => { shared = null; throw error; });
  return shared;
}

const texture = (url, options) => new THREE.TextureLoader().loadAsync(url).then((t) => Object.assign(t, options));

export async function loadSky(name) {
  const [light, dome] = await Promise.all([new RGBELoader().setDataType(THREE.HalfFloatType).loadAsync(pick(LIGHTS, name)), texture(pick(DOMES, name), { wrapS: THREE.RepeatWrapping, minFilter: THREE.LinearFilter, generateMipmaps: false, colorSpace: THREE.NoColorSpace })]);
  light.mapping = THREE.EquirectangularReflectionMapping;
  return { light, dome };
}

export const loadSatellite = (disaster) => texture(pick(SITES, disaster), { colorSpace: THREE.SRGBColorSpace, anisotropy: 8 });
