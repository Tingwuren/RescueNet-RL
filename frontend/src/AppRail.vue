<template>
  <nav class="rail" aria-label="主导航">
    <a class="rail__mark" href="#/command" aria-label="返回指挥态势"><img :src="mark" alt="" width="44" height="44" /></a>
    <ul>
      <li v-for="item in PAGES" :key="item.route"><a :href="`#/${item.route}`" :aria-current="route === item.route ? 'page' : undefined"><svg viewBox="0 0 24 24" aria-hidden="true"><path v-for="d in item.icon" :key="d" :d="d" /></svg><span>{{ item.label }}</span></a></li>
    </ul>
    <p class="rail__state" :class="{ down: online === false }" role="status"><i></i>{{ online === false ? "离线" : online ? "在线" : "连接中" }}</p>
  </nav>
</template>

<script setup>
import { onBeforeUnmount, onMounted, ref } from "vue";
import mark from "./assets/icon.svg";
import { rescueApiBase } from "./utils/runtimeEndpoints";

defineProps({ route: { type: String, default: "" } });
const PAGES = [
  { route: "command", label: "指挥态势", icon: ["M3 18 9 8l4 6 2-3 6 7z", "M9 5.200a3 3 0 0 1 3-1.700"] },
  { route: "train", label: "模型训练", icon: ["M5 6h.01M5 12h.01M5 18h.01M12 9h.01M12 15h.01M19 12h.01", "M5 6l7 3 7 3-7 3-7 3M5 12l7-3M5 12l7 3"] },
  { route: "tester", label: "策略仿真", icon: ["M4 19V5M4 19h16", "M7 15l4-5 3 3 5-7"] },
  { route: "replay", label: "场景回放", icon: ["M4 12a8 8 0 1 0 2.600-5.900M4 5v4h4", "M12 8v4l3 2"] },
  { route: "link", label: "链路仿真", icon: ["M5 17a2 2 0 1 0 0 .01M19 7a2 2 0 1 0 0 .01", "M7 16c5 0 5-8 10-8"] },
  { route: "device", label: "设备管理", icon: ["M12 9v11M8 20h8", "M8.500 11.500a5 5 0 0 1 0-6M15.500 11.500a5 5 0 0 0 0-6M12 8.500v.01"] },
  { route: "fidelity", label: "仿真验证", icon: ["M12 4v16M7 20h10M5 7h14", "M5 7l-2.500 6h5zM19 7l-2.500 6h5z"] },
];
const online = ref(null);
let timer = 0;
const check = async () => {
  try {
    online.value = (await fetch(`${rescueApiBase}/health`, { signal: AbortSignal.timeout(6000) })).ok;
  } catch {
    online.value = false;
  }
};
onMounted(() => { check(); timer = setInterval(check, 15000); });
onBeforeUnmount(() => clearInterval(timer));
</script>

<style scoped>
.rail { position: relative; z-index: 6; display: flex; flex-direction: column; align-items: center; width: 84px; padding: 14px 0 12px; background: var(--paper-1); border-right: 1px solid var(--line-soft); }
.rail__mark { display: block; margin-bottom: 12px; border-radius: 8px; line-height: 0; }
ul { flex: 1; display: grid; align-content: start; gap: 4px; width: 100%; min-height: 0; margin: 0; padding: 0; overflow: auto; list-style: none; scrollbar-width: none; }
li a { position: relative; display: grid; justify-items: center; gap: 4px; padding: 10px 0 9px; color: var(--ink-2); font-size: 13px; line-height: 1.2; text-decoration: none; transition: color .15s; }
li a:hover { color: var(--ink-1); background: var(--paper-2); }
li a[aria-current] { color: var(--azurite); font-weight: 700; }
li a[aria-current]::before { content: ""; position: absolute; left: 0; top: 8px; bottom: 8px; width: 4px; background: var(--azurite); border-radius: 0 3px 3px 0; }
svg { width: 25px; height: 25px; fill: none; stroke: currentColor; stroke-width: 1.700; stroke-linecap: round; stroke-linejoin: round; }
.rail__state { display: grid; justify-items: center; gap: 5px; margin: 8px 0 0; color: var(--ink-3); font-size: 12px; }
.rail__state i { width: 8px; height: 8px; border-radius: 50%; background: var(--malachite-fill); }
.down { color: var(--cinnabar); } .down i { background: var(--cinnabar); }
@media (max-width: 900px) {
  .rail { flex-direction: row; width: auto; padding: 0 8px; border: 0; border-top: 1px solid var(--line-soft); }
  .rail__mark, .rail__state { display: none; } ul { display: flex; justify-content: space-between; } li a { padding: 8px 7px; font-size: 11.500px; } li a[aria-current]::before { left: 8px; right: 8px; top: 0; bottom: auto; width: auto; height: 3px; border-radius: 0; }
}
</style>
