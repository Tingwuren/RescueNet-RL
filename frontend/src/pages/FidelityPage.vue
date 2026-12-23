<template>
  <section class="fid" aria-label="仿真验证">
    <p v-if="!data" class="fid__wait" role="status">{{ failure || "正在读取验证结果" }}</p>
    <div v-else class="fid__in">
      <header>
        <h1>仿真与真实网络相差多少</h1>
        <p>用公开发布的外场实测数据检验引擎，共 {{ samples }} 条。每一轮的数据划分和合格线都在打开数据之前提交登记，之后不改；没过的照样列出。</p>
        <div class="verdict">
          <div><h2 class="ok">已经对得上</h2><ul><li>信号强度：5G 覆盖均方根误差 <b class="num">5.9 dB</b>，拿另一片区域的实测直接去预测，误差也是 5.9 dB；WiFi <b class="num">3.1 dB</b>，短波 <b class="num">6.1 dB</b></li><li>现场标定后的时延：5G 与低轨卫星在从未打开过的数据上，中位数相差不到 <b class="num">3%</b>，高速行车和静止都合格</li><li v-if="blind">传输层：标定后的吞吐公式在 {{ blind.rows.length }} 条全新链路上，{{ blind.rows.filter((r) => r.passed).length }} 条与真实 Linux 内核相差在 <b class="num">20%</b> 以内</li></ul></div>
          <div><h2 class="bad">还不能直接用</h2><ul><li>不经标定就把时延参数搬到另一个网络，中位数可能差一半以上。部署到新灾区要先沿途实测几分钟</li><li>商用网的速率：公开数据要么受负载左右，要么发的是恒速流，还没有一组能检验链路容量</li><li>静止轨道卫星的外场时延没有找到公开数据，只验证了协议栈</li></ul></div>
        </div>
      </header>

      <section class="field" aria-label="外场实测比对">
        <div class="field__list">
          <template v-for="r in rounds" :key="r.number">
            <h2>{{ r.title }}<small>{{ r.note }}</small></h2>
            <table>
              <thead><tr><th scope="col">比对项</th><th scope="col">实测条数</th><th scope="col">误差，占合格线的比例</th><th scope="col">判定</th></tr></thead>
              <tbody><tr v-for="t in r.tests" :key="t.key" :class="{ on: t.key === chosen }" @click="choose(t.key)">
                <th scope="row"><button type="button" :aria-pressed="t.key === chosen">{{ t.label }}</button></th>
                <td class="num">{{ t.n.toLocaleString("en-US") }}</td>
                <td><span v-for="c in t.checks" :key="c.metric" class="bar" :title="`${METRIC[c.metric]} ${show(c)}，合格线 ${limit(c)}`"><s><u :style="{ width: `${Math.min(Math.abs(c.value) / c.limit, 1.5) / 1.5 * 100}%` }" :class="{ over: !c.passed }"></u></s><em class="num">{{ METRIC[c.metric] }} {{ show(c) }}</em></span></td>
                <td><strong :class="t.passed ? 'ok' : 'bad'">{{ t.passed ? "合格" : "不合格" }}</strong></td>
              </tr></tbody>
            </table>
          </template>
        </div>
        <article v-if="test" class="field__one">
          <h3>{{ test.label }}</h3>
          <p v-if="test.parts?.length > 1" class="parts" role="group" aria-label="分段"><button v-for="(p, k) in test.parts" :key="p.name" type="button" :class="{ on: k === part }" :aria-pressed="k === part" @click="part = k">{{ NAME[p.name] || p.name }}</button></p>
          <figure>
            <figcaption><i class="sim"></i>仿真<i class="real"></i>实测<span>分位数曲线，越重合越好</span></figcaption>
            <svg ref="plot" viewBox="0 0 560 300" role="img" :aria-label="`${test.label}：仿真与实测的分位数曲线`" @pointermove="hover" @pointerleave="tip = null">
              <g class="grid"><template v-for="t in chart.ticks" :key="t.v"><line x1="52" x2="548" :y1="t.y" :y2="t.y" /><text x="46" :y="t.y + 4" text-anchor="end">{{ t.v }}</text></template><text v-for="q in [10, 50, 90]" :key="q" :x="52 + q * 4.96" y="292" text-anchor="middle">{{ q }}%</text></g>
              <path :d="chart.measured" class="real" /><path :d="chart.simulated" class="sim" />
              <g v-if="tip"><line :x1="tip.x" :x2="tip.x" y1="12" y2="272" class="cross" /><circle :cx="tip.x" :cy="tip.ym" r="4.500" class="real" /><circle :cx="tip.x" :cy="tip.ys" r="4.500" class="sim" /></g>
            </svg>
            <p v-if="tip" class="tip num" :style="{ left: `${tip.x / 5.6}%` }">第 {{ tip.q }} 百分位<br />实测 {{ tip.m }}<br />仿真 {{ tip.s }}</p>
          </figure>
          <dl><div v-for="c in shownChecks" :key="c.metric"><dt>{{ METRIC[c.metric] }}</dt><dd class="num">{{ show(c) }}<small>≤ {{ limit(c) }}</small></dd></div><div><dt>实测自身重复误差</dt><dd class="num">{{ ceiling }}</dd></div></dl>
          <p class="how"><b>标定</b>{{ test.calibration }}</p><p class="how"><b>判定</b>{{ test.test }}</p>
          <p v-if="WHY[test.key]" class="how"><b>说明</b>{{ WHY[test.key] }}</p>
          <p v-if="source" class="how"><b>数据</b><a :href="source.url" target="_blank" rel="noopener">{{ source.title }}</a>，{{ source.authors }}，{{ source.licence }}</p>
        </article>
      </section>

      <section v-if="stackRows.length" aria-label="真实协议栈">
        <h2>真实 Linux 协议栈<small>同一条链路，引擎先算出吞吐，再让内核 TCP/UDP 实际收发，ns-3 作第三方</small></h2>
        <table class="wide">
          <thead><tr><th scope="col">链路</th><th scope="col">速率</th><th scope="col">往返</th><th scope="col">丢包</th><th scope="col">有效吞吐，占链路速率<span class="key"><i class="sim"></i>引擎<i class="real"></i>内核<i class="third"></i>ns-3</span></th><th scope="col">引擎与内核相差</th><th scope="col">判定</th></tr></thead>
          <tbody><tr v-for="r in stackRows" :key="r.group + r.key"><th scope="row">{{ r.label }}<small>{{ r.group }}</small></th><td class="num">{{ rateText(r.rate) }}</td><td class="num">{{ r.rtt.toFixed(0) }} ms</td><td class="num">{{ (r.loss * 100).toFixed(2) }}%</td>
            <td><svg viewBox="0 0 400 22" class="dots" role="img" :aria-label="`引擎 ${rateText(r.engine.goodput)}，内核 ${rateText(r.kernel.goodput)}`"><line x1="6" x2="394" y1="11" y2="11" /><circle v-if="r.ns3?.goodput" :cx="6 + 388 * Math.min(r.ns3.goodput / r.rate, 1)" cy="11" r="5" class="third" /><circle :cx="6 + 388 * Math.min(r.kernel.goodput / r.rate, 1)" cy="11" r="5" class="real" /><circle :cx="6 + 388 * Math.min(r.engine.goodput / r.rate, 1)" cy="11" r="5" class="sim" /></svg></td>
            <td class="num">{{ signed(r.metrics.goodput_percent, 1) }}%</td><td><strong :class="r.passed ? 'ok' : 'bad'">{{ r.passed ? "合格" : "不合格" }}</strong></td></tr></tbody>
        </table>
      </section>

      <div class="pair">
        <section aria-label="灾情对照">
          <h2>灾情演进与官方通报<small>只作对照，不设合格线</small></h2>
          <table><thead><tr><th scope="col">事件</th><th scope="col">量</th><th scope="col">通报</th><th scope="col">仿真</th></tr></thead>
            <tbody><tr v-for="h in data.hazards" :key="h.item" :title="h.note"><th scope="row">{{ h.site }}</th><td class="left">{{ h.item }}<small v-if="h.note">{{ h.note }}</small></td><td class="num"><a :href="h.source.url" target="_blank" rel="noopener">{{ Array.isArray(h.observed) ? h.observed.join("–") : h.observed }} {{ h.unit }}</a></td><td class="num">{{ h.simulated ?? "未持平" }} {{ h.simulated === null ? "" : h.unit }}</td></tr></tbody></table>
        </section>
        <section aria-label="本机实网">
          <h2>本机实网<small>先测真实互联网路径，再与同参数的孪生链路同时复测</small></h2>
          <table v-if="live?.rows"><thead><tr><th scope="col">目标</th><th scope="col">往返中位数</th><th scope="col">95 分位</th><th scope="col">下载</th><th scope="col">判定</th></tr></thead>
            <tbody><tr v-for="r in live.rows" :key="r.key"><th scope="row">{{ r.label }}</th><td class="num">{{ r.real.rtt_p50 }} / {{ r.twin.rtt_p50 }} ms</td><td class="num">{{ r.real.rtt_p95 }} / {{ r.twin.rtt_p95 }} ms</td><td class="num">{{ r.real.goodput }} / {{ r.twin.goodput }} Mbps</td><td><strong :class="r.passed ? 'ok' : 'bad'">{{ r.passed ? "合格" : "不合格" }}</strong></td></tr></tbody></table>
          <p class="how">每格为 实测 / 孪生。服务器是有线校园网接入，这里检验的是标定后预测的流程，不代表无线制式。</p>
          <button type="button" class="go" :disabled="busy" @click="measure">{{ busy ? "实测中，约一分钟" : "现在重测一次" }}</button><span v-if="liveError" class="bad">{{ liveError }}</span><span v-else-if="live" class="when num">{{ live.generated }}</span>
        </section>
      </div>

      <section v-if="data.results.strategy" aria-label="策略评估与物理引擎">
        <h2>策略覆盖率是否可信<small>同一个部署方案，左为策略环境给出的覆盖率，右为物理引擎在真实地形上算出的覆盖率</small></h2>
        <p class="key"><i class="third"></i>策略环境<i class="sim"></i>物理引擎</p>
        <div class="pair"><figure v-for="g in strategy" :key="g.title" class="lines"><figcaption><b>{{ g.title }}</b>平均相差 <span class="num">{{ g.gap }}</span> 个百分点</figcaption>
          <svg viewBox="0 0 640 214" role="img" :aria-label="`${g.title}：平均相差 ${g.gap} 个百分点`"><g class="grid"><template v-for="v in [0, 50, 100]" :key="v"><line :x1="170 + v * 4.5" :x2="170 + v * 4.5" y1="4" y2="192" /><text :x="170 + v * 4.5" y="208" text-anchor="middle">{{ v }}%</text></template></g>
            <g v-for="(r, k) in g.rows" :key="r.name"><text x="158" :y="18 + k * 19" text-anchor="end">{{ r.name }}</text><line :x1="170 + r.physical * 450" :x2="170 + r.claimed * 450" :y1="14 + k * 19" :y2="14 + k * 19" class="span" /><circle :cx="170 + r.claimed * 450" :cy="14 + k * 19" r="4.500" class="third" /><circle :cx="170 + r.physical * 450" :cy="14 + k * 19" r="4.500" class="sim"><title>{{ r.name }}：策略 {{ (r.claimed * 100).toFixed(1) }}%，物理 {{ (r.physical * 100).toFixed(1) }}%</title></circle></g></svg></figure></div>
      </section>

      <section aria-label="数据来源"><h2>数据来源与许可<small>均为公开发布的外场测量，不是本项目在灾区的自测数据</small></h2>
        <ul class="sources"><li v-for="s in sources" :key="s.key"><a :href="s.url" target="_blank" rel="noopener">{{ s.title }}</a><span>{{ s.authors }}，{{ s.licence }}，提取 {{ s.records.toLocaleString("en-US") }} 条</span></li></ul></section>
    </div>
  </section>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref, shallowRef } from "vue";
import { rateText } from "../twin/store.js";
import { rescueApiBase } from "../utils/runtimeEndpoints";

const METRIC = { bias_db: "偏差", rmse_db: "均方根", quantile_error_db: "分位数", ceiling_ratio: "与自身之比", bias_percent: "均值偏差", mae_cqi: "平均误差", p50_percent: "中位数", p90_percent: "90 分位", ks: "KS 距离" };
const NAME = { operator_a: "运营商 A", operator_b: "运营商 B", satellite: "卫星终端" };
const ROUNDS = { 1: ["第一轮", "通用标定，换地点、换设备判定"], 2: ["第二轮", "现场标定后预测"], 3: ["第三轮", "沿途抽样标定，数据此前从未打开"] };
const WHY = {
  cellular_adaptation: "实测数据自身的重复误差是 1.86 级，已高于 1.5 级的合格线；商用终端上报的信道质量本来就有这么大离散。",
  cellular_latency: "把室内标定的参数直接搬到室外就会失准，说明时延必须现场标定，这也是第二、三轮的由来。",
  satellite_latency: "中位数和整体分布合格，尾部受各终端落地网关影响，需要逐终端标定。",
  cellular_latency_site: "事后发现提取时漏了清洗：数据在丢包处用前值填充，把 90 分位抬高了二十多倍。清洗后运营商 A 合格，运营商 B 的 90 分位差 −21.2%，仍略超线，所以维持不合格。",
  satellite_latency_site: "拟合参数撞上了人为上限。放宽后三项误差为 1.3%、−0.9%、0.05，但数据已开封，原判定不改。",
  cellular_rate_jutland: "打开后才知道对方发的是 10 Mbps 恒速流，读数全部堆在 10 Mbps。中位数相差不到 1%，但这批数据检验不了链路容量。",
  satellite_rate_jutland: "同上，10 Mbps 恒速流。",
};
const data = shallowRef(null);
const failure = ref("");
const chosen = ref("");
const part = ref(0);
const tip = ref(null);
const plot = ref(null);
const live = shallowRef(null);
const busy = ref(false);
const liveError = ref("");
let timer = 0;

const tests = computed(() => data.value?.results.field?.tests || []);
const blind = computed(() => data.value?.results.stack?.blind);
const samples = computed(() => tests.value.reduce((sum, t) => sum + t.n, 0).toLocaleString("en-US"));
const rounds = computed(() => [3, 2, 1].map((number) => ({ number, title: ROUNDS[number][0], note: ROUNDS[number][1], tests: tests.value.filter((t) => t.round === number) })).filter((r) => r.tests.length));
const test = computed(() => tests.value.find((t) => t.key === chosen.value));
const piece = computed(() => (test.value?.parts?.length > 1 ? test.value.parts[part.value] : null));
const shownChecks = computed(() => (piece.value ? test.value.checks.map((c) => ({ ...c, value: piece.value.metrics[c.metric] })) : test.value.checks));
const unitOf = (metric) => (metric.endsWith("percent") ? "%" : metric.endsWith("_db") ? " dB" : metric === "mae_cqi" ? " 级" : "");
const signed = (v, d) => `${v > 0 ? "+" : ""}${v.toFixed(d)}`.replace("-", "−");
const show = (c) => `${["ks", "ceiling_ratio", "rmse_db", "mae_cqi"].includes(c.metric) ? Math.abs(c.value).toFixed(2) : signed(c.value, 1)}${unitOf(c.metric)}`;
const limit = (c) => `${c.limit}${unitOf(c.metric)}`;
const ceiling = computed(() => { const v = piece.value?.ceiling ?? test.value.ceiling; return `${v.toFixed(2)}${{ dB: " dB", CQI: " 级" }[test.value.unit] || "（KS）"}`; });
const source = computed(() => { const p = data.value.protocol; const spec = [p.tests, p.second_round.tests, p.third_round.tests].map((g) => g[test.value.key]).find(Boolean); return data.value.sources[spec?.dataset]; });
const sources = computed(() => Object.entries(data.value.sources).filter(([k]) => k !== "rtt_rural_clean").map(([key, s]) => ({ key, ...s })));
const scale = computed(() => {
  const { measured, simulated, q } = (piece.value || test.value).quantiles;
  const all = [...measured.slice(0, -2), ...simulated.slice(0, -2)];
  const [low, high] = [Math.min(...all), Math.max(...all)];
  const pad = (high - low) * 0.06 || 1;
  return { measured, simulated, q, low: low - pad, high: high + pad, y: (v) => 272 - ((Math.min(v, high + pad) - low + pad) / (high - low + 2 * pad)) * 260 };
});
const chart = computed(() => {
  const { measured, simulated, q, low, high, y } = scale.value;
  const path = (values) => `M${values.map((v, k) => `${(52 + q[k] * 4.96).toFixed(1)} ${y(v).toFixed(1)}`).join("L")}`;
  const raw = (high - low) / 4;
  const base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * base).find((s) => s >= raw);
  const ticks = [];
  for (let v = Math.ceil(low / step) * step; v <= high; v += step) ticks.push({ v: +v.toFixed(3), y: y(v) });
  return { measured: path(measured), simulated: path(simulated), ticks };
});
const hover = (e) => {
  const box = plot.value.getBoundingClientRect();
  const { measured, simulated, q, y } = scale.value;
  const want = (((e.clientX - box.left) / box.width) * 560 - 52) / 4.96;
  const k = q.reduce((best, v, i) => (Math.abs(v - want) < Math.abs(q[best] - want) ? i : best), 0);
  tip.value = { x: 52 + q[k] * 4.96, ym: y(measured[k]), ys: y(simulated[k]), q: q[k], m: measured[k].toFixed(1), s: simulated[k].toFixed(1) };
};
const choose = (key) => { chosen.value = key; part.value = 0; tip.value = null; };
const stackRows = computed(() => { const s = data.value.results.stack; return [...(s?.blind?.rows || []).map((r) => ({ ...r, group: "盲测，内核标定后" })), ...(s?.retest?.rows || []).map((r) => ({ ...r, group: "复测，新条件" })), ...(s?.rows || []).map((r) => ({ ...r, group: "首测" }))]; });
const strategy = computed(() => {
  const s = data.value.results.strategy;
  return [["legacy", "对齐前"], ["measured", "对齐后，资源参数取自标定后的链路模型"]].map(([profile, title]) => ({ title, gap: s.summary[profile].mean_gap_points.toFixed(1), rows: s.rows.filter((r) => r.profile === profile).map((r) => ({ name: `${r.label} ${r.logic_label}`, claimed: r.claimed, physical: r.physical })) }));
});

const poll = async () => {
  const status = await (await fetch(`${rescueApiBase}/fidelity/live`)).json();
  busy.value = status.running;
  live.value = status.result;
  if (status.error) liveError.value = `实测未完成：${status.error}`;
  if (status.running) timer = setTimeout(poll, 3000);
};
const measure = async () => {
  liveError.value = "";
  busy.value = true;
  const reply = await fetch(`${rescueApiBase}/fidelity/live`, { method: "POST" });
  if (!reply.ok) { liveError.value = (await reply.json()).detail || "实测启动失败"; busy.value = false; return; }
  timer = setTimeout(poll, 3000);
};
onMounted(async () => {
  try {
    const reply = await fetch(`${rescueApiBase}/fidelity/summary`);
    if (!reply.ok) throw new Error(String(reply.status));
    data.value = await reply.json();
    live.value = data.value.results.live;
    chosen.value = rounds.value[0]?.tests[0]?.key || "";
    poll();
  } catch (error) {
    failure.value = `验证结果读取失败（${error.message}），请确认后端已启动`;
  }
});
onBeforeUnmount(() => clearTimeout(timer));
</script>

<style scoped>
.fid { --sim: #3a96cc; --real: #cf7f35; --third: #8f86d8; position: absolute; inset: 0; overflow: auto; background: var(--paper-0); } .fid__wait { padding: 80px; color: var(--ink-2); text-align: center; } .fid__in { display: grid; gap: 44px; max-width: 1680px; margin: 0 auto; padding: 38px 40px 80px; }
h1 { margin: 0; font-size: 30px; font-weight: 700; line-height: 1.25; } header p { max-width: 74ch; margin: 10px 0 0; color: var(--ink-2); font-size: 15px; } .verdict { display: grid; grid-template-columns: 1fr 1fr; gap: 44px; margin-top: 26px; } .verdict h2 { margin-bottom: 8px; } .verdict ul { display: grid; gap: 8px; margin: 0; padding: 0; list-style: none; } .verdict li { max-width: 62ch; padding-left: 14px; border-left: 2px solid var(--line); font-size: 15px; line-height: 1.6; } .verdict b { font-size: 18px; font-weight: 600; }
h2 { margin: 0 0 10px; font-size: 18px; } h2 small { margin-left: 12px; color: var(--ink-2); font-size: 13.500px; font-weight: 400; } h3 { margin: 0; font-size: 18px; } small { color: var(--ink-3); font-size: 12.500px; }
.field { display: grid; grid-template-columns: minmax(0, 1fr) 600px; align-items: start; gap: 36px; } .field__list h2:not(:first-child) { margin-top: 28px; } .field__one { position: sticky; top: 24px; display: grid; gap: 12px; padding: 20px 20px 22px; background: var(--paper-1); border-radius: 6px; }
table { width: 100%; border-collapse: collapse; font-size: 14px; } thead th { padding: 6px 12px 7px; border-bottom: 1px solid var(--line); color: var(--ink-3); font-size: 12.500px; font-weight: 400; text-align: left; white-space: nowrap; } tbody th, td { padding: 9px 12px; border-bottom: 1px solid var(--line-soft); text-align: left; vertical-align: middle; } tbody th { font-weight: 500; } tbody th small, td small { display: block; font-weight: 400; } .field tbody tr { cursor: pointer; } .field tbody tr:hover { background: var(--paper-1); } tr.on { background: var(--accent-soft) !important; } tbody button { padding: 0; border: 0; background: none; font-weight: 600; text-align: left; } td.num { font-size: 15.500px; white-space: nowrap; }
.bar { display: grid; grid-template-columns: 92px auto; align-items: center; gap: 10px; } s { position: relative; display: block; height: 6px; border-radius: 3px; background: var(--paper-3); text-decoration: none; } s::after { content: ""; position: absolute; left: 66.7%; top: -3px; width: 1px; height: 12px; background: var(--ink-2); } u { display: block; height: 100%; border-radius: 3px; background: var(--malachite-fill); } u.over { background: var(--cinnabar); } em { color: var(--ink-2); font-size: 13.500px; font-style: normal; white-space: nowrap; }
strong { font-size: 13.500px; white-space: nowrap; } .ok { color: var(--malachite); } .bad { color: var(--cinnabar); }
.parts { display: flex; flex-wrap: wrap; margin: 0; } .parts button { margin-left: -1px; padding: 4px 12px; border: 1px solid var(--line); background: none; color: var(--ink-2); font-size: 13px; } .parts .on { color: var(--azurite); background: var(--accent-soft); }
figure { position: relative; margin: 0; } figcaption, .key { display: flex; align-items: center; gap: 6px; color: var(--ink-1); font-size: 13.500px; } figcaption span:last-child { margin-left: auto; color: var(--ink-3); } figcaption i, .key i { width: 11px; height: 11px; border-radius: 50%; } figcaption i + i, .key i:not(:first-child) { margin-left: 12px; } i.sim { background: var(--sim); } i.real { background: var(--real); } i.third { background: var(--third); } th .key { display: inline-flex; margin-left: 14px; }
svg { display: block; width: 100%; overflow: visible; } .grid line { stroke: var(--line-soft); } text { fill: var(--ink-2); font-family: var(--figures); font-size: 13px; } path { fill: none; stroke-width: 2.200; stroke-linejoin: round; } path.sim { stroke: var(--sim); } path.real { stroke: var(--real); } circle { stroke: var(--paper-1); stroke-width: 2; } circle.sim { fill: var(--sim); } circle.real { fill: var(--real); } circle.third { fill: var(--third); } .cross { stroke: var(--ink-3); stroke-dasharray: 3 3; } .tip { position: absolute; top: 40px; margin: 0; padding: 6px 10px; transform: translateX(12px); border: 1px solid var(--line); border-radius: 4px; background: #05090b; font-size: 13px; line-height: 1.45; pointer-events: none; }
dl { display: flex; flex-wrap: wrap; gap: 8px 26px; margin: 0; } dt { color: var(--ink-3); font-size: 12.500px; } dd { margin: 0; font-size: 22px; font-weight: 600; line-height: 1.2; } dd small { margin-left: 7px; font-size: 13px; font-weight: 500; } .how { margin: 0; color: var(--ink-2); font-size: 13.500px; line-height: 1.65; } .how b { margin-right: 10px; color: var(--ink-1); font-weight: 600; } a { color: var(--azurite); text-decoration: none; } a:hover { text-decoration: underline; }
.dots { width: 400px; max-width: 100%; height: 22px; } .dots line { stroke: var(--paper-3); stroke-width: 4; stroke-linecap: round; } .dots circle { stroke: var(--paper-0); } .pair { display: grid; grid-template-columns: 1fr 1fr; align-items: start; gap: 44px; } .lines text { font-family: inherit; font-size: 13px; } .lines .grid text { font-family: var(--figures); } .lines .span { stroke: var(--ink-3); stroke-width: 1.500; } .lines figcaption { margin-bottom: 8px; color: var(--ink-2); } .lines figcaption b { color: var(--ink-1); } .lines figcaption span { margin: 0; color: var(--ink-1); font-size: 17px; } .lines circle { stroke: var(--paper-0); } .fid__in > section > .key { margin: 0 0 14px; }
.go { margin: 12px 14px 0 0; padding: 7px 18px; border: 0; border-radius: 4px; background: var(--azurite); color: var(--accent-ink); font-size: 14px; font-weight: 700; } .go:disabled { background: var(--paper-3); color: var(--ink-2); } .when { color: var(--ink-3); font-size: 14px; } .sources { display: grid; grid-template-columns: 1fr 1fr; gap: 12px 44px; margin: 0; padding: 0; list-style: none; font-size: 14px; } .sources span { display: block; color: var(--ink-2); font-size: 13px; }
@media (max-width: 1400px) { .field { grid-template-columns: minmax(0, 1fr); } .field__one { position: static; } .pair, .sources, .verdict { grid-template-columns: minmax(0, 1fr); } }
</style>
