// Decoding of the scene payload and the shared coordinate convention.
// World metres (x east, y north, z up)  ->  three.js (x, z up as y, -y as z), centred on the area.

const bytes = (base64) => Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));

export const decodeInt16 = (base64, scale) => Float32Array.from(new Int16Array(bytes(base64).buffer), (v) => v / scale);
export const decodeInt32 = (base64) => new Int32Array(bytes(base64).buffer);
export const decodeRaw16 = (base64) => new Int16Array(bytes(base64).buffer);
export const decodeUint16 = (base64) => new Uint16Array(bytes(base64).buffer);
export const decodeUint8 = bytes;

export class Ground {
  constructor(payload) {
    const { n, origin, step, scale, data } = payload.terrain;
    Object.assign(this, { n, origin, step, size: payload.size, half: payload.size / 2 });
    this.height = decodeInt16(data, scale);
  }

  at(x, y) {
    const { n, origin, step, height } = this;
    const u = Math.min(Math.max((x - origin) / step, 0), n - 1.001);
    const v = Math.min(Math.max((y - origin) / step, 0), n - 1.001);
    const i = u | 0;
    const j = v | 0;
    const fu = u - i;
    const fv = v - j;
    const k = j * n + i;
    // Same triangle split as the rendered mesh, so draped surfaces never sink into it.
    return fu + fv <= 1
      ? height[k] + (height[k + 1] - height[k]) * fu + (height[k + n] - height[k]) * fv
      : height[k + n + 1] + (height[k + n] - height[k + n + 1]) * (1 - fu) + (height[k + 1] - height[k + n + 1]) * (1 - fv);
  }

  toScene(x, y, z = 0) {
    return [x - this.half, z, this.half - y];
  }

  toWorld(vector) {
    return { x: vector.x + this.half, y: this.half - vector.z, z: vector.y };
  }
}

export const mulberry = (seed) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
