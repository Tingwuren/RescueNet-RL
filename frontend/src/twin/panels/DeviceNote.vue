<template>
  <section class="note" :aria-label="`${device.name} 的链路与操作`">
    <header>
      <h2>{{ device.name }}</h2><span>{{ device.label }}</span><strong :class="tone">{{ stateText }}</strong>
      <div class="acts">
        <button v-if="device.working" type="button" class="main" @click="$emit('board', device.id)">{{ device.kind === "uav" ? "登机驾驶" : "设备视角" }}</button>
        <button v-if="device.kind === 'uav' && device.agl < 5 && device.powered" type="button" @click="$emit('command', 'takeoff', { id: device.id })">起飞</button>
        <button v-if="device.kind === 'uav' && device.agl > 5" type="button" @click="$emit('command', 'home', { id: device.id })">返航</button>
        <button v-if="device.kind === 'macro'" type="button" @click="$emit('command', 'fiber', { id: device.id, on: !device.fiber })">{{ device.fiber ? "切断光缆" : "修复光缆" }}</button>
        <button v-if="device.kind !== 'core'" type="button" @click="$emit('command', 'power', { id: device.id, on: !device.powered })">{{ device.powered ? "断电" : "供电" }}</button>
        <button v-if="device.origin === 'added'" type="button" @click="$emit('command', 'remove', { id: device.id })">撤收</button>
      </div>
    </header>

    <div class="way">
      <p v-if="route"><template v-for="(id, k) in route.path" :key="id"><b>{{ nameOf(id) }}</b><i v-if="k < route.types.length">{{ LINK_LABEL[route.types[k]] }}</i></template><span class="num">单程 {{ fixed(route.latency) }} ms，还能承载 {{ rateText(route.spare) }}</span></p>
      <p v-else>{{ device.kind === "core" ? "全部回传在此汇聚。点选玫瑰图上的任一方向，查看那条链路。" : device.working ? "没有通往指挥中心的路径。靠近任一联网设备，或增派中继。" : "设备未工作。" }}</p>
      <p v-if="access" class="bars"><span>接入 {{ access.users }} / {{ device.max_users }} 人</span><s><u :style="{ width: `${Math.min(100, (access.users / device.max_users) * 100)}%` }" :class="{ full: access.users >= device.max_users }"></u></s><span>送达 {{ rateText(access.granted) }} / {{ rateText(access.wanted) }}</span><s><u :style="{ width: `${access.wanted ? Math.min(100, (access.granted / access.wanted) * 100) : 0}%` }"></u></s></p>
      <p v-else-if="device.kind === 'hf'">短波只承载低速报文和语音，不计入宽带覆盖。</p>
    </div>

    <LinkProfile v-if="profile" :profile="profile" :flying="device.kind === 'uav' && device.agl > 3" :agl="device.agl" @raise="(value) => $emit('command', 'altitude', { id: device.id, value })" />
    <p v-else class="far">{{ row ? `${LINK_LABEL[row.type]}链路全长 ${distanceText(row.distance)}，不画剖面。` : "没有可用链路。" }}</p>

    <dl v-if="row"><div><dt>{{ LINK_LABEL[row.type] }}速率</dt><dd class="num">{{ rateText(row.rate) }}</dd></div><div><dt>信噪比</dt><dd class="num">{{ row.type === "fiber" ? "—" : `${fixed(row.snr)} dB` }}</dd></div>
      <div><dt>对端收到</dt><dd class="num">{{ row.type === "fiber" ? "—" : `${fixed(row.peer_rx)} dBm` }}</dd></div><div><dt>{{ row.fade ? "雨衰" : "误包率" }}</dt><dd class="num">{{ row.fade ? `${fixed(row.fade)} dB` : percent(row.error, 2) }}</dd></div></dl>
  </section>
</template>

<script setup>
import { computed } from "vue";
import { LINK_LABEL, STATUS_LABEL, distanceText, fixed, percent, rateText } from "../store.js";
import LinkProfile from "./LinkProfile.vue";

const props = defineProps({ device: { type: Object, required: true }, focus: { type: Object, default: null }, link: { type: String, default: "" }, profile: { type: Object, default: null }, nameOf: { type: Function, required: true } });
defineEmits(["command", "board"]);
const route = computed(() => props.focus?.route);
const access = computed(() => props.focus?.access);
const row = computed(() => props.focus?.links.find((l) => `${l.peer}|${l.type}` === props.link) || null);
const tone = computed(() => (props.device.working && props.device.routed ? "ok" : "bad"));
const stateText = computed(() => { const d = props.device; return d.kind === "core" ? "汇聚点" : d.working && !d.routed ? "无回传" : STATUS_LABEL[d.status]; });
</script>

<style scoped>
.note { display: grid; grid-template-rows: auto auto minmax(0, 1fr) auto; gap: 7px; min-width: 0; padding: 12px 22px 10px; }
header { display: flex; align-items: baseline; gap: 9px; min-width: 0; } h2 { margin: 0; font-size: 20px; line-height: 1.2; white-space: nowrap; } header > span { overflow: hidden; color: var(--ink-2); font-size: 13.500px; text-overflow: ellipsis; white-space: nowrap; }
strong { padding: 1px 8px; border-radius: 4px; font-size: 12.500px; white-space: nowrap; } .ok { background: var(--ok-soft); color: var(--malachite); } .bad { background: var(--bad-soft); color: var(--cinnabar); }
.acts { display: flex; gap: 6px; margin-left: auto; } .acts button { padding: 3px 10px; border: 1px solid var(--line); border-radius: 5px; background: var(--paper-1); font-size: 13px; white-space: nowrap; } .acts button:hover { border-color: var(--azurite); color: var(--azurite); } .acts .main { border-color: var(--azurite); background: var(--azurite); color: #fff; font-weight: 600; } .acts .main:hover { background: var(--azurite-deep); color: #fff; }
p { margin: 0; font-size: 13.500px; line-height: 1.55; } .way > p:first-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; } .way b { font-weight: 700; } .way i { position: relative; margin: 0 7px; padding: 0 3px 3px; color: var(--malachite); font-size: 12px; font-style: normal; } .way i::after { content: ""; position: absolute; left: 0; right: 0; bottom: 1px; border-top: 2px solid var(--malachite-fill); } .way span { margin-left: 10px; color: var(--ink-2); }
.bars { display: grid; grid-template-columns: auto 1fr auto 1fr; align-items: center; gap: 9px; } .bars span { margin: 0; font-size: 13px; } s { height: 5px; border-radius: 3px; background: var(--paper-3); overflow: hidden; } u { display: block; height: 100%; background: var(--malachite-fill); transition: width .4s; } u.full { background: var(--ochre-fill); }
.far { display: grid; place-items: center; border-radius: 6px; background: var(--paper-2); color: var(--ink-2); }
dl { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 0; } dt { color: var(--ink-2); font-size: 12.500px; line-height: 1.3; } dd { margin: 0; font-size: 17px; font-weight: 600; line-height: 1.25; white-space: nowrap; }
</style>
