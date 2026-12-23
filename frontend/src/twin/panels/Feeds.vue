<template>
  <section class="feeds" aria-label="回传画面">
    <figure v-for="f in list" :key="f.id" :class="{ on: f.id === selected, lost: f.lost }">
      <button type="button" class="glass" :data-feed="f.id" :aria-label="`${f.name} 的画面，点击进入该视角`" @click="$emit('board', f.id)"><span v-if="f.lost">{{ f.why }}</span></button>
      <figcaption><b>{{ f.name }}</b><span class="num">{{ f.lost ? "" : `${f.video.profile}  ${fixed(f.video.fps, 0)} fps  ${rateText(f.video.bitrate)}` }}</span></figcaption>
    </figure>
  </section>
</template>

<script setup>
import { computed } from "vue";
import { fixed, rateText } from "../store.js";

const props = defineProps({ devices: { type: Array, default: () => [] }, selected: { type: String, default: "" }, count: { type: Number, default: 3 } });
defineEmits(["board"]);
const ORDER = { uav: 0, vehicle: 1, macro: 2 };
const list = computed(() => {
  const able = props.devices.filter((d) => d.kind in ORDER && (d.kind !== "macro" || d.working)).sort((a, b) => ORDER[a.kind] - ORDER[b.kind]);
  const shown = able.slice(0, props.count);
  const mine = able.find((d) => d.id === props.selected);
  if (mine && !shown.includes(mine)) shown[shown.length - 1] = mine;
  return shown.map((d) => ({ ...d, lost: !d.video?.fps, why: d.status === "standby" ? "待命" : !d.working ? "已关机" : !d.routed ? "回传中断" : "带宽不足" }));
});
defineExpose({ list });
</script>

<style scoped>
.feeds { display: flex; gap: 8px; } figure { display: grid; grid-template-rows: auto auto; margin: 0; }
.glass { display: grid; place-items: center; width: 248px; height: 139.500px; padding: 0; border: 1px solid rgba(214, 232, 232, .26); border-radius: 3px; background: transparent; cursor: zoom-in; } .glass:hover { border-color: var(--ink-1); } .on .glass { border-color: var(--azurite); box-shadow: 0 0 0 1px var(--azurite); }
.glass span { padding: 2px 9px; background: rgba(0, 0, 0, .6); color: var(--ink-1); font-size: 13px; } figcaption { display: flex; align-items: baseline; justify-content: space-between; padding: 4px 2px 0; font-size: 13px; text-shadow: 0 1px 4px #000; } figcaption span { color: var(--ink-2); font-size: 13px; white-space: pre; }
@media (max-width: 1500px) { .glass { width: 200px; height: 112.500px; } }
</style>
