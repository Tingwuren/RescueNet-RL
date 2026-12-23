<template>
  <section class="unit" :aria-label="`${device.name} 的链路与操作`">
    <header><h2>{{ device.name }}</h2><span>{{ device.label }}<template v-if="device.kind === 'uav'">，离地 {{ fixed(device.agl, 0) }} m</template></span><strong :class="tone">{{ stateText }}</strong></header>
    <div class="acts">
      <button v-if="device.working && device.kind !== 'core'" type="button" class="main" @click="$emit('board', device.id)">{{ device.kind === "uav" ? "登机驾驶" : "设备视角" }}</button>
      <button v-if="device.kind === 'uav' && device.agl < 5 && device.powered" type="button" @click="$emit('command', 'takeoff', { id: device.id })">起飞</button>
      <button v-if="device.kind === 'uav' && device.agl > 5" type="button" @click="$emit('command', 'home', { id: device.id })">返航</button>
      <button v-if="device.kind === 'macro'" type="button" @click="$emit('command', 'fiber', { id: device.id, on: !device.fiber })">{{ device.fiber ? "切断光缆" : "修复光缆" }}</button>
      <button v-if="device.kind !== 'core'" type="button" @click="$emit('command', 'power', { id: device.id, on: !device.powered })">{{ device.powered ? "断电" : "恢复供电" }}</button>
      <button v-if="device.origin === 'added'" type="button" @click="$emit('command', 'remove', { id: device.id })">撤收</button>
    </div>
    <p v-if="route" class="way"><template v-for="(id, k) in route.path" :key="id"><b>{{ nameOf(id) }}</b><i v-if="k < route.types.length">{{ LINK_LABEL[route.types[k]] }}</i></template></p>
    <p v-else-if="device.kind !== 'core'" class="way none">{{ device.working ? "没有通往指挥中心的路径。靠近任一联网设备，或增派中继。" : "设备未工作。" }}</p>
    <dl v-if="access || route" class="facts">
      <div v-if="access"><dt>接入</dt><dd class="num">{{ access.users }}<small>/ {{ device.max_users }}</small></dd></div>
      <div v-if="route"><dt>单程时延</dt><dd class="num">{{ fixed(route.latency) }}<small>ms</small></dd></div>
      <div v-if="route"><dt>剩余容量</dt><dd class="num">{{ rateText(route.spare).split(" ")[0] }}<small>{{ rateText(route.spare).split(" ")[1] }}</small></dd></div>
      <div v-if="route"><dt>单流 TCP</dt><dd class="num">{{ rateText(route.tcp).split(" ")[0] }}<small>{{ rateText(route.tcp).split(" ")[1] }}</small></dd></div>
    </dl>

    <table v-if="links.length">
      <thead><tr><th scope="col">对端</th><th scope="col">距离</th><th scope="col">接收功率</th><th scope="col">信噪比</th><th scope="col">速率</th></tr></thead>
      <tbody><tr v-for="l in links" :key="`${l.peer}|${l.type}`" :class="{ on: `${l.peer}|${l.type}` === link, used: l.on_path, down: !l.up }" @click="$emit('pick', `${l.peer}|${l.type}`)">
        <th scope="row"><button type="button">{{ nameOf(l.peer) }}<small>{{ LINK_LABEL[l.type] }}</small></button></th><td class="num">{{ distanceText(l.distance) }}</td><td class="num">{{ l.type === "fiber" ? "—" : fixed(l.own_rx) }}</td><td class="num">{{ l.type === "fiber" ? "—" : fixed(l.snr) }}</td><td class="num">{{ rateText(l.rate).replace(" Mbps", " M").replace(" kbps", " k").replace(" Gbps", " G") }}</td>
      </tr></tbody>
    </table>
    <LinkProfile v-if="profile" class="unit__cut" :profile="profile" :flying="device.kind === 'uav' && device.agl > 3" :agl="device.agl" @raise="(value) => $emit('command', 'altitude', { id: device.id, value })" />
    <p v-else-if="row" class="far">{{ LINK_LABEL[row.type] }}链路全长 {{ distanceText(row.distance) }}{{ row.fade ? `，雨衰 ${fixed(row.fade)} dB` : "" }}，误包率 {{ percent(row.error, 2) }}</p>
  </section>
</template>

<script setup>
import { computed } from "vue";
import { LINK_LABEL, STATUS_LABEL, distanceText, fixed, percent, rateText } from "../store.js";
import LinkProfile from "./LinkProfile.vue";

const props = defineProps({ device: { type: Object, required: true }, focus: { type: Object, default: null }, link: { type: String, default: "" }, profile: { type: Object, default: null }, nameOf: { type: Function, required: true } });
defineEmits(["command", "board", "pick"]);
const route = computed(() => props.focus?.route);
const access = computed(() => props.focus?.access);
const links = computed(() => (props.focus?.links || []).slice(0, 7));
const row = computed(() => props.focus?.links.find((l) => `${l.peer}|${l.type}` === props.link) || null);
const tone = computed(() => (props.device.working && props.device.routed ? "ok" : "bad"));
const stateText = computed(() => { const d = props.device; return d.kind === "core" ? "汇聚点" : d.working && !d.routed ? "无回传" : STATUS_LABEL[d.status]; });
</script>

<style scoped>
.unit { display: flex; flex-direction: column; gap: 9px; min-height: 0; padding: 12px 16px 14px; overflow: auto; border-top: 1px solid var(--line); }
header { display: flex; align-items: baseline; gap: 9px; } h2 { margin: 0; font-size: 18px; line-height: 1.2; } header span { color: var(--ink-2); font-size: 13px; } strong { margin-left: auto; font-size: 13px; } .ok { color: var(--malachite); } .bad { color: var(--cinnabar); }
.acts { display: flex; flex-wrap: wrap; gap: 6px; } .acts:empty { display: none; } .acts button { flex: 1; padding: 5px 8px; border: 1px solid var(--line); border-radius: 4px; background: rgba(255, 255, 255, .04); font-size: 13px; white-space: nowrap; } .acts button:hover { border-color: var(--azurite); color: var(--azurite); } .acts .main { border-color: transparent; background: var(--azurite); color: var(--accent-ink); font-weight: 700; } .acts .main:hover { background: var(--azurite-deep); color: var(--accent-ink); }
p { margin: 0; } .way { font-size: 13px; line-height: 1.9; } .way b { font-weight: 600; } .way i { margin: 0 6px; padding: 0 9px 1px; border-bottom: 1.500px solid var(--malachite); color: var(--malachite); font-size: 11.500px; font-style: normal; } .none, .far { color: var(--ink-2); font-size: 13px; line-height: 1.6; }
.facts { display: grid; grid-template-columns: repeat(4, auto); justify-content: space-between; gap: 6px; margin: 0; } dt { color: var(--ink-3); font-size: 11.500px; line-height: 1.3; } dd { margin: 0; font-size: 19px; font-weight: 600; line-height: 1.2; white-space: nowrap; } dd small { margin-left: 2px; color: var(--ink-2); font-size: 12px; font-weight: 500; }
table { width: calc(100% + 16px); margin: 0 -8px; border-collapse: collapse; } thead th { padding: 0 4px 3px; color: var(--ink-3); font-size: 11.500px; font-weight: 400; text-align: right; white-space: nowrap; } thead th:first-child { padding-left: 8px; text-align: left; }
tbody tr { cursor: pointer; } tbody tr:hover { background: rgba(255, 255, 255, .055); } tbody tr.on { background: rgba(108, 198, 238, .16); } tbody th { padding: 0; font-weight: 500; text-align: left; } tbody button { width: 100%; padding: 3px 0 3px 8px; border: 0; background: none; font-size: 12.500px; font-weight: inherit; text-align: left; white-space: nowrap; } tbody small { margin-left: 5px; color: var(--ink-3); font-size: 11.500px; } td { padding: 0 4px; font-size: 13.500px; text-align: right; white-space: nowrap; } td:last-child { padding-right: 8px; } .used button { color: var(--malachite); } .down { opacity: .45; }
.unit__cut { flex: none; height: 168px; }
</style>
