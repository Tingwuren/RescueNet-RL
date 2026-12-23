<template>
  <header class="nav" :class="{ over }">
    <a class="nav__home" href="#/command" aria-label="返回指挥态势"><img :src="mark" alt="" width="26" height="26" /><b>广播通信融合网络模拟与资源优化调度仿真系统</b></a>
    <nav aria-label="主导航"><a v-for="item in PAGES" :key="item.route" :href="`#/${item.route}`" :aria-current="route === item.route ? 'page' : undefined">{{ item.label }}</a></nav>
    <p class="nav__state" :class="{ down: online === false }" role="status"><i></i>{{ online === false ? "引擎离线" : online ? "引擎在线" : "正在连接" }}<span class="num">{{ time }}</span></p>
  </header>
</template>

<script setup>
import { onBeforeUnmount, onMounted, ref } from "vue";
import mark from "./assets/icon.svg";
import { rescueApiBase } from "./utils/runtimeEndpoints";

defineProps({ route: { type: String, default: "" }, over: Boolean });
const PAGES = [
  { route: "command", label: "指挥态势" }, { route: "train", label: "模型训练" }, { route: "tester", label: "策略仿真" }, { route: "replay", label: "场景回放" },
  { route: "link", label: "链路仿真" }, { route: "device", label: "设备管理" }, { route: "fidelity", label: "仿真验证" },
];
const online = ref(null);
const time = ref("");
const timers = [];
const tick = () => { time.value = new Date().toLocaleTimeString("zh-CN", { hour12: false }); };
const check = async () => {
  try {
    online.value = (await fetch(`${rescueApiBase}/health`, { signal: AbortSignal.timeout(6000) })).ok;
  } catch {
    online.value = false;
  }
};
onMounted(() => { tick(); check(); timers.push(setInterval(tick, 1000), setInterval(check, 15000)); });
onBeforeUnmount(() => timers.forEach(clearInterval));
</script>

<style scoped>
.nav { position: absolute; inset: 0 0 auto; z-index: 10; display: flex; align-items: stretch; gap: 34px; height: var(--nav); padding: 0 20px; background: #0c1215; border-bottom: 1px solid var(--line-soft); }
.nav.over { background: rgba(7, 11, 13, .8); backdrop-filter: blur(16px) saturate(1.2); }
.nav__home { display: flex; align-items: center; gap: 10px; text-decoration: none; white-space: nowrap; } b { font-size: 15.500px; font-weight: 700; letter-spacing: .01em; }
nav { display: flex; flex: 1; justify-content: center; min-width: 0; overflow-x: auto; scrollbar-width: none; }
nav a { position: relative; display: flex; align-items: center; padding: 0 17px; color: var(--ink-2); font-size: 14.500px; text-decoration: none; white-space: nowrap; transition: color .15s; }
nav a:hover { color: var(--ink-1); }
nav a[aria-current] { color: var(--ink-1); font-weight: 700; }
nav a[aria-current]::after { content: ""; position: absolute; left: 17px; right: 17px; bottom: -1px; height: 2px; background: var(--azurite); }
.nav__state { display: flex; align-items: center; gap: 8px; margin: 0; color: var(--ink-2); font-size: 13px; white-space: nowrap; } .nav__state span { min-width: 62px; margin-left: 8px; color: var(--ink-1); font-size: 15px; }
i { width: 7px; height: 7px; border-radius: 50%; background: var(--malachite); } .down { color: var(--cinnabar); } .down i { background: var(--cinnabar); }
@media (max-width: 1500px) { .nav { gap: 18px; } nav a { padding: 0 12px; } nav a[aria-current]::after { left: 12px; right: 12px; } b { max-width: 15em; overflow: hidden; text-overflow: ellipsis; } }
@media (max-width: 1120px) { b { display: none; } nav { justify-content: flex-start; } .nav__state { display: none; } }
</style>
