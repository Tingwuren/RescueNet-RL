<template>
  <figure v-if="profile" class="cut">
    <figcaption><b>{{ profile.names[0] }} 到 {{ profile.names[1] }}</b><span class="num">{{ distanceText(profile.length) }}</span></figcaption>
    <svg viewBox="0 0 344 128" preserveAspectRatio="none" role="img" :aria-label="`链路剖面：${verdict.text}`">
      <path :d="shape.surface" class="town" /><path :d="shape.ground" class="soil" /><path :d="shape.zone" class="zone" :class="verdict.tone" /><path :d="shape.ray" class="ray" :class="verdict.tone" />
      <g v-if="!profile.open"><line :x1="shape.wx" :x2="shape.wx" :y1="shape.wy0" :y2="shape.wy1" class="gap" /><circle :cx="shape.wx" :cy="shape.wy1" r="3.500" class="gap-end" /></g>
      <text x="4" :y="shape.a - 7">{{ profile.names[0] }}</text><text x="340" :y="shape.b - 7" text-anchor="end">{{ profile.names[1] }}</text>
    </svg>
    <p :class="verdict.tone">{{ verdict.text }}<button v-if="canRaise" type="button" @click="$emit('raise', Math.min(300, agl + profile.raise + 2))">升高 {{ Math.ceil(profile.raise + 2) }} 米即可通视</button></p>
  </figure>
</template>

<script setup>
import { computed } from "vue";
import { distanceText } from "../store.js";

const props = defineProps({ profile: { type: Object, default: null }, flying: Boolean, agl: { type: Number, default: 0 } });
defineEmits(["raise"]);
const shape = computed(() => {
  const p = props.profile;
  const n = p.ray.length;
  const low = Math.min(...p.ground) - 4;
  const high = Math.max(...p.ray.map((v, k) => v + p.zone[k]), ...p.surface) + 14;
  const x = (k) => 4 + (k / (n - 1)) * 336;
  const y = (v) => 124 - ((v - low) / (high - low)) * 108;
  const line = (values, close = true) => `M${values.map((v, k) => `${x(k).toFixed(1)} ${y(v).toFixed(1)}`).join("L")}${close ? "L340 126L4 126Z" : ""}`;
  const steps = `M${p.surface.map((v, k) => `${x(Math.max(k - 0.5, 0)).toFixed(1)} ${y(v).toFixed(1)}L${x(Math.min(k + 0.5, n - 1)).toFixed(1)} ${y(v).toFixed(1)}`).join("L")}L340 126L4 126Z`;
  const upper = p.ray.map((v, k) => `${x(k).toFixed(1)} ${y(v + p.zone[k]).toFixed(1)}`);
  const lower = p.ray.map((v, k) => `${x(k).toFixed(1)} ${y(v - p.zone[k]).toFixed(1)}`).reverse();
  const w = Math.round((p.worst.at / p.length) * (n - 1));
  return { ground: line(p.ground), surface: steps, ray: line(p.ray, false), zone: `M${upper.join("L")}L${lower.join("L")}Z`, wx: x(w), wy0: y(p.ray[w]), wy1: y(p.surface[w]), a: y(p.ray[0]), b: y(p.ray[n - 1]) };
});
const verdict = computed(() => {
  const p = props.profile;
  const gap = Math.abs(p.worst.margin).toFixed(0);
  if (p.open) return { tone: "good", text: "通视，六成菲涅尔区无阻挡。" };
  if (p.clear) return { tone: "warn", text: `擦边通视，最窄处净空只有 ${gap} 米，信号会随风摆动。` };
  return { tone: "bad", text: `${distanceText(p.worst.at)} 处被挡，高出射线 ${gap} 米，绕射约损失 ${p.diffraction} dB。` };
});
const canRaise = computed(() => props.flying && !props.profile.open && props.profile.raise > 0 && props.agl + props.profile.raise + 2 <= 300);
</script>

<style scoped>
.cut { display: grid; grid-template-rows: auto minmax(0, 1fr) auto; min-height: 0; margin: 0; } figcaption { display: flex; justify-content: space-between; font-size: 13.500px; } figcaption span { color: var(--ink-2); }
svg { display: block; width: 100%; height: 100%; min-height: 0; margin: 2px 0; border-bottom: 1px solid var(--line); }
.town { fill: #3d4c53; } .soil { fill: #5d6f74; }
.ray { fill: none; stroke-width: 2; } .zone { fill-opacity: .2; } .ray.good { stroke: var(--malachite); } .zone.good { fill: var(--malachite-fill); } .ray.warn { stroke: var(--ochre); } .zone.warn { fill: var(--ochre-fill); } .ray.bad { stroke: var(--cinnabar); } .zone.bad { fill: var(--cinnabar); }
.gap { stroke: var(--cinnabar); stroke-width: 2; stroke-dasharray: 3 2; } .gap-end { fill: var(--cinnabar); }
text { fill: var(--ink-1); font-size: 11.500px; font-weight: 600; paint-order: stroke; stroke: #0b1114; stroke-width: 3px; }
p { margin: 0; font-size: 13.500px; line-height: 1.55; } p.good { color: var(--malachite); } p.warn { color: var(--ochre); } p.bad { color: var(--cinnabar); }
button { margin-left: 8px; padding: 2px 10px; border: 0; border-radius: 5px; background: var(--azurite); color: var(--accent-ink); font-size: 13px; font-weight: 700; } button:hover { background: var(--azurite-deep); }
</style>
