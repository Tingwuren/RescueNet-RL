<template>
  <section class="fleet" aria-label="通信力量">
    <header><h2>通信力量</h2><span class="num">{{ working }} / {{ rows.length }}</span></header>
    <div class="fleet__list">
      <table>
        <thead><tr><th scope="col">设备</th><th scope="col">接入</th><th scope="col">送达 Mbps</th><th scope="col">往返 ms</th></tr></thead>
        <tbody>
          <tr v-for="d in rows" :key="d.id" :class="[tone(d), { on: d.id === selected }]" @click="$emit('select', d.id)">
            <th scope="row"><button type="button"><i></i>{{ d.name }}<small v-if="d.kind === 'uav' && d.working" class="num">{{ Math.round(d.battery) }}%</small><small v-else-if="note(d)">{{ note(d) }}</small></button></th>
            <td class="num">{{ d.working && d.max_users ? d.users : "" }}</td><td class="num">{{ d.working && d.rate ? fixed(d.rate, d.rate < 10 ? 1 : 0) : "" }}</td><td class="num">{{ d.working && d.rtt ? fixed(d.rtt, 0) : "" }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>

<script setup>
import { computed } from "vue";
import { STATUS_LABEL, fixed } from "../store.js";

const props = defineProps({ devices: { type: Array, default: () => [] }, selected: { type: String, default: "" } });
defineEmits(["select"]);
const ORDER = { core: 0, uav: 1, vehicle: 2, manpack: 3, wifi: 4, sat: 5, leo: 6, hf: 7, macro: 8 };
const rows = computed(() => [...props.devices].sort((a, b) => (ORDER[a.kind] ?? 9) - (ORDER[b.kind] ?? 9)));
const working = computed(() => rows.value.filter((d) => d.working).length);
const tone = (d) => (!d.powered || d.status === "offline" ? "off" : d.status === "standby" || d.status === "landed" ? "idle" : ["transit", "returning"].includes(d.status) ? "move" : d.routed ? "ok" : "lost");
const note = (d) => ({ off: "退服", idle: STATUS_LABEL[d.status], move: STATUS_LABEL[d.status], lost: "无回传" }[tone(d)] || "");
</script>

<style scoped>
.fleet { display: grid; grid-template-rows: auto minmax(0, 1fr); min-height: 0; } header { display: flex; align-items: baseline; justify-content: space-between; padding: 12px 16px 6px; } h2 { margin: 0; font-size: 15px; } header span { color: var(--ink-2); font-size: 15px; }
.fleet__list { overflow: auto; } table { width: 100%; border-collapse: collapse; font-size: 13px; } thead th { position: sticky; top: 0; z-index: 1; padding: 2px 6px 4px; background: #0e1518; color: var(--ink-3); font-size: 11.500px; font-weight: 400; text-align: right; white-space: nowrap; } thead th:first-child { padding-left: 32px; text-align: left; } thead th:last-child, td:last-child { padding-right: 16px; }
tbody tr { cursor: pointer; } tbody tr:hover { background: rgba(255, 255, 255, .055); } tr.on { background: rgba(108, 198, 238, .16); } tbody th { padding: 0; font-weight: 500; text-align: left; } button { display: flex; align-items: center; gap: 8px; width: 100%; padding: 3.500px 0 3.500px 16px; border: 0; background: none; font-weight: inherit; text-align: left; white-space: nowrap; }
td { padding: 0 6px; color: var(--ink-1); font-size: 14.500px; text-align: right; } small { color: var(--ink-3); font-size: 12px; } i { flex: none; width: 7px; height: 7px; border-radius: 50%; background: var(--malachite); }
.off i { background: none; box-shadow: inset 0 0 0 1.500px var(--cinnabar); } .off button { color: var(--ink-3); } .off small { color: var(--cinnabar); } .idle i { background: var(--ink-3); } .idle button { color: var(--ink-2); } .move i, .move small { color: var(--ochre); } .move i { background: var(--ochre); } .lost i { background: var(--cinnabar); } .lost small { color: var(--cinnabar); }
</style>
