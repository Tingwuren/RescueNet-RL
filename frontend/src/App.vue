<template>
  <div class="shell">
    <AppRail :route="route" />
    <main ref="main" class="shell__main">
      <KeepAlive v-if="view.native"><component :is="view.component" :key="route" /></KeepAlive>
      <!-- Operation pages are laid out for a 1920 px canvas and scaled as one piece, so text keeps its proportions. -->
      <div v-else class="shell__stage" :style="stage"><KeepAlive><component :is="view.component" /></KeepAlive></div>
    </main>
  </div>
</template>

<script setup>
import { computed, defineAsyncComponent, h, onBeforeUnmount, onMounted, ref } from "vue";
import AppRail from "./AppRail.vue";

const Loading = { render: () => h("p", { class: "shell__note", role: "status" }, "正在加载页面") };
const Failed = { render: () => h("p", { class: "shell__note", role: "alert" }, "页面加载失败，请刷新后重试") };
const lazy = (loader) => defineAsyncComponent({ loader, loadingComponent: Loading, errorComponent: Failed, delay: 150 });
const VIEWS = {
  command: { native: true, component: lazy(() => import("./pages/CommandPage.vue")) },
  fidelity: { native: true, component: lazy(() => import("./pages/FidelityPage.vue")) },
  train: { component: lazy(() => import("./components/PrototypeTrainingPage.vue")) },
  tester: { component: lazy(() => import("./components/StrategyTesterPage.vue")) },
  replay: { component: lazy(() => import("./components/Ns3ReplayPanel.vue")) },
  link: { component: lazy(() => import("./components/LinkSimulationPage.vue")) },
  device: { component: lazy(() => import("./components/DeviceCatalogPage.vue")) },
};
const ALIASES = { home: "command", index: "command", login: "command", training: "train", algorithm: "train", test: "tester", strategy: "tester", scene: "replay", "scene-replay": "replay", network: "link", mahimahi: "link", devices: "device", validation: "fidelity" };

const parse = () => {
  const name = window.location.hash.replace(/^#\/?/, "").split("?")[0].trim().toLowerCase();
  const key = ALIASES[name] || name;
  return VIEWS[key] ? key : "command";
};
const route = ref(parse());
const view = computed(() => VIEWS[route.value]);
const main = ref(null);
const area = ref({ width: 1836, height: 1080 });
const stage = computed(() => {
  const scale = area.value.width / 1920;
  return { height: `${area.value.height / scale}px`, transform: `scale(${scale})` };
});
const sync = () => { route.value = parse(); };
let observer = null;
onMounted(() => {
  window.addEventListener("hashchange", sync);
  observer = new ResizeObserver(([entry]) => { area.value = { width: entry.contentRect.width, height: entry.contentRect.height }; });
  observer.observe(main.value);
});
onBeforeUnmount(() => {
  window.removeEventListener("hashchange", sync);
  observer?.disconnect();
});
</script>

<style>
.shell { display: grid; grid-template-columns: auto minmax(0, 1fr); width: 100%; height: 100%; }
.shell__main { position: relative; min-width: 0; min-height: 0; overflow: hidden; }
.shell__stage { position: absolute; left: 0; top: 0; width: 1920px; overflow: auto; transform-origin: 0 0; background: var(--paper-0); }
.shell__note { padding: 60px; color: var(--ink-2); text-align: center; }
@media (max-width: 900px) { .shell { grid-template-columns: minmax(0, 1fr); grid-template-rows: minmax(0, 1fr) auto; } .shell > nav { order: 2; } }
</style>
