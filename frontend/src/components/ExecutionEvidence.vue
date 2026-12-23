<template>
  <section v-if="evidence" class="execution-evidence" aria-label="执行核验结果">
    <h3>测试结果 · {{ evidence.logic_label }}</h3>
    <div class="evidence-metrics">
      <article><small>单用户理论最大带宽</small><strong>{{ number(evidence.theoretical_max_bandwidth_mbps) }} Mbps</strong><span>{{ evidence.bandwidth_pass ? '达到 ≥ 40 Mbps' : '未达到 40 Mbps' }}</span></article>
      <article><small>理论带宽资源利用率</small><strong>{{ evidence.theoretical_bandwidth_utilization == null ? '无可用资源' : number(evidence.theoretical_bandwidth_utilization * 100) + '%' }}</strong><span>{{ evidence.utilization_pass ? '达到 ≥ 95%' : '未达到 95%' }}</span></article>
    </div>
    <p>{{ evidence.bandwidth_basis }}</p>
    <p>分配 / 可用：{{ number(evidence.allocated_bandwidth_mbps) }} / {{ number(evidence.available_bandwidth_mbps) }} Mbps · logic_type={{ evidence.logic_type }}</p>
    <div class="evidence-modes"><span v-for="mode in evidence.mode_records" :key="mode.mode">{{ mode.label }}：{{ mode.selected ? '本次执行' : '未选择' }} · {{ mode.recipient_count }} 人</span></div>
    <table><caption>本次通信方式执行记录</caption><thead><tr><th>通信制式</th><th>部署 / 残余基站</th><th>新增 / 残余接入用户</th><th>分配带宽 Mbps</th></tr></thead><tbody><tr v-for="row in evidence.communication_usage" :key="row.mode"><td>{{ row.mode }}</td><td>{{ row.deployments }} / {{ row.residual_stations || 0 }}</td><td>{{ row.connected_users }} / {{ row.residual_connected_users || 0 }}</td><td>{{ number(row.allocated_mbps) }}</td></tr></tbody></table>
  </section>
</template>
<script setup>
defineProps({ evidence: Object });
const number = value => Number(value || 0).toLocaleString('zh-CN', { maximumFractionDigits: 2 });
</script>
<style scoped>
.execution-evidence{padding:16px;border:1px solid var(--line);border-radius:10px;background:var(--bg-2);color:var(--text-1);font-size:14px}.execution-evidence h3{margin:0 0 12px}.evidence-metrics{display:grid;grid-template-columns:1fr 1fr;gap:12px}.evidence-metrics article{display:flex;flex-direction:column;gap:6px;background:var(--bg-1);padding:12px;border:1px solid var(--line);border-radius:8px}.evidence-metrics strong{font-size:23px;color:var(--accent)}.execution-evidence p{line-height:1.6;color:var(--text-2)}.evidence-modes{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}.evidence-modes span{padding:6px 8px;background:var(--bg-2);border-radius:5px}.execution-evidence table{width:100%;border-collapse:collapse;text-align:left;background:var(--bg-1)}.execution-evidence caption{text-align:left;margin:6px 0;font-weight:600}.execution-evidence th,.execution-evidence td{padding:8px;border-bottom:1px solid var(--line)}.execution-evidence th{background:var(--bg-2)}
</style>
