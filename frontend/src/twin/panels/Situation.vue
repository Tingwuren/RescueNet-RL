<template>
  <section class="sit" aria-label="当前态势">
    <h1>广播通信融合网络模拟与资源优化调度仿真系统</h1>
    <label class="sit__pick"><span>场景</span><select :value="current" @change="$emit('open', $event.target.value)"><optgroup v-for="(items, group) in catalog" :key="group" :label="group"><option v-for="item in items" :key="item.key" :value="item.key">{{ item.label }}</option></optgroup></select></label>
    <p v-if="event" class="sit__event"><b>{{ event.title }}</b>{{ event.fact }}<a v-for="(s, k) in event.sources" :key="s.url" :href="s.url" target="_blank" rel="noreferrer" :title="s.title">[{{ k + 1 }}]</a></p>
    <template v-if="kpi">
      <div class="sit__lead">
        <p class="sit__figure num" :aria-label="`${share}% 的人宽带在线`">{{ share }}<small>%</small></p>
        <div><span class="seal" :class="state.phase" :title="`当前阶段：${PHASES[state.phase]}`">{{ PHASES[state.phase] }}</span><p>的人已能宽带联络指挥中心</p></div>
      </div>
      <p class="sit__story"><template v-for="(part, k) in story" :key="k"><b v-if="part.id" class="link" role="button" tabindex="0" @click="$emit('select', part.id)" @keydown.enter="$emit('select', part.id)">{{ part.text }}</b><b v-else-if="part.tone" :class="part.tone">{{ part.text }}</b><template v-else>{{ part.text }}</template></template></p>
      <dl class="sit__facts">
        <div title="能收到 700 MHz 广播或短波语音的人；假设六成居民有收音机"><dt>广播触达</dt><dd class="num">{{ fixed(kpi.broadcast * 100, 0) }}<small>%</small></dd></div>
        <div title="经回传送达指挥中心的总速率，括号内为业务需求"><dt>送达速率</dt><dd class="num">{{ fixed(kpi.throughput, 0) }}<small>/ {{ fixed(kpi.demand, 0) }} Mbps</small></dd></div>
        <div title="用户到指挥中心的往返时延中位数；空口部分取实测标定值"><dt>往返时延</dt><dd class="num">{{ fixed(kpi.latency, 0) }}<small>ms</small></dd></div>
        <div title="从灾害发生到覆盖率回到灾前九成（且不低于 50%）的仿真时间"><dt>恢复用时</dt><dd class="num">{{ kpi.recovery_seconds ? fixed(kpi.recovery_seconds, 0) : "—" }}<small>{{ kpi.recovery_seconds ? "秒" : "推演后统计" }}</small></dd></div>
      </dl>
    </template>
  </section>
</template>

<script setup>
import { computed } from "vue";
import { PHASES, fixed, percent } from "../store.js";

const props = defineProps({ state: { type: Object, default: null }, source: { type: Object, default: null }, event: { type: Object, default: null }, catalog: { type: Object, default: () => ({}) }, current: { type: String, default: "" } });
defineEmits(["open", "select"]);
const kpi = computed(() => props.state?.kpi);
const share = computed(() => fixed(kpi.value.coverage * 100, 1));

// One or two sentences a duty officer would say aloud, most urgent first.
const story = computed(() => {
  const s = props.state;
  const k = s.kpi;
  const out = [];
  const add = (...parts) => out.push(...parts.map((p) => (typeof p === "string" ? { text: p } : p)));
  const list = (devices) => devices.slice(0, 3).flatMap((d, i) => [...(i ? [{ text: "、" }] : []), { text: d.name, id: d.id }]);
  const lost = k.users - k.served;
  add(`${k.served.toLocaleString("zh-CN")} 人在线，`, lost ? { text: `${lost.toLocaleString("zh-CN")} 人`, tone: "bad" } : "无人", lost ? "尚未恢复。" : "掉线。");
  const claimed = props.source?.strategy_coverage;
  if (claimed && claimed - k.coverage > 0.05) add("策略自报覆盖 ", { text: percent(claimed), tone: "warn" }, "，按物理链路复算少 ", { text: `${((claimed - k.coverage) * 100).toFixed(0)} 个百分点`, tone: "bad" }, "。");
  const alone = s.devices.filter((d) => d.working && !d.routed && d.kind !== "core" && d.status === "active");
  const down = s.devices.filter((d) => ["offline"].includes(d.status) || !d.powered);
  if (alone.length) add(...list(alone), alone.length > 3 ? ` 等 ${alone.length} 台` : "", " 没有回传，只能本地互通。");
  if (down.length) add(...list(down), down.length > 3 ? ` 等 ${down.length} 台` : "", " 退服。");
  const busy = s.links.filter((l) => l.used && l.type !== "fiber" && l.rate > 0).map((l) => ({ ...l, share: l.load / l.rate })).sort((a, b) => b.share - a.share)[0];
  const at = Object.fromEntries(s.devices.map((d) => [d.id, d]));
  if (k.utilisation > 0.9) add("指挥中心回传已占用 ", { text: `${Math.round(k.utilisation * 100)}%`, tone: "warn" }, "，再接入会挤占现有业务。");
  else if (busy && busy.share > 0.2 && at[busy.a] && at[busy.b]) add("最忙的一跳是 ", { text: at[busy.a].name, id: busy.a }, " 到 ", { text: at[busy.b].name, id: busy.b }, `，占用 ${Math.round(busy.share * 100)}%。`);
  if (k.rescuer !== null && k.rescuer < 0.999) add({ text: `${Math.round((1 - k.rescuer) * 20)} 名救援人员失联`, tone: "bad" }, "。");
  return out;
});
</script>

<style scoped>
.sit { width: 400px; }
h1 { margin: 0; font-size: 16.500px; font-weight: 700; line-height: 1.35; }
.sit__pick { display: inline-flex; align-items: center; gap: 8px; margin-top: 7px; color: var(--ink-2); font-size: 13.500px; }
select { max-width: 300px; padding: 3px 8px; border: 1px solid var(--line); border-radius: 5px; background: rgba(251, 252, 250, .8); font-weight: 600; }
select:hover { border-color: var(--azurite); }
.sit__event { max-width: 372px; margin: 9px 0 0; color: var(--ink-2); font-size: 13.500px; line-height: 1.6; } .sit__event b { margin-right: 6px; color: var(--ink-1); } .sit__event a { margin-left: 3px; color: var(--azurite); font-size: 12px; text-decoration: none; pointer-events: auto; }
.sit__lead { display: flex; align-items: flex-end; gap: 12px; margin-top: 13px; }
.sit__figure { margin: 0; font-size: 92px; font-weight: 600; line-height: .84; letter-spacing: -.02em; }
.sit__figure small { margin-left: 2px; font-size: 38px; font-weight: 500; letter-spacing: 0; }
.sit__lead div { display: grid; justify-items: start; gap: 7px; } .sit__lead div p { margin: 0; font-size: 14px; line-height: 1.35; max-width: 9em; }
.seal { display: inline-block; padding: 4px 7px 5px; border-radius: 4px; background: var(--cinnabar); color: #fdf6ee; font-size: 15px; font-weight: 700; line-height: 1; letter-spacing: .08em; box-shadow: inset 0 0 0 1.500px var(--cinnabar), inset 0 0 0 2.500px rgba(253, 246, 238, .75); }
.seal.recovery { background: var(--malachite); box-shadow: inset 0 0 0 1.500px var(--malachite), inset 0 0 0 2.500px rgba(253, 246, 238, .75); }
.seal.normal { background: var(--azurite); box-shadow: inset 0 0 0 1.500px var(--azurite), inset 0 0 0 2.500px rgba(253, 246, 238, .75); }
.seal.deploying { background: var(--ochre); box-shadow: inset 0 0 0 1.500px var(--ochre), inset 0 0 0 2.500px rgba(253, 246, 238, .75); }
.sit__story { margin: 16px 0 0; font-size: 15px; line-height: 1.75; }
.sit__story b { font-weight: 700; } .link { color: var(--azurite); cursor: pointer; } .link:hover { text-decoration: underline; text-underline-offset: 3px; }
.bad { color: var(--cinnabar); } .warn { color: var(--ochre); }
.sit__facts { display: grid; grid-template-columns: repeat(2, max-content); gap: 10px 30px; margin: 15px 0 0; }
dt { color: var(--ink-2); font-size: 13px; } dd { margin: 0; font-size: 25px; font-weight: 600; line-height: 1.15; } dd small { margin-left: 4px; color: var(--ink-2); font-size: 13.500px; font-weight: 500; }
</style>
