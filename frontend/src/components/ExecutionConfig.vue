<template>
  <div class="execution-config" aria-label="资源配置与通信模式">
    <div class="execution-config__logic" role="group" aria-label="资源配置逻辑">
      <strong>资源配置逻辑</strong>
      <button v-for="(label, key) in logicLabels" :key="key" type="button" :disabled="disabled" :aria-pressed="value.logic_type === key" :class="{ active: value.logic_type === key }" @click="change('logic_type', key)">{{ label }}</button>
    </div>
    <div class="execution-config__fields">
      <label>传输方式<select :value="value.transport_mode" :disabled="disabled" @change="change('transport_mode', $event.target.value)"><option value="direct">用户直连</option><option value="relay">中继转发（两跳）</option></select></label>
      <label>播发方式<select :value="value.delivery_mode" :disabled="disabled" @change="change('delivery_mode', $event.target.value)"><option value="unicast">单播</option><option value="multicast">组播</option><option value="broadcast">广播播发</option></select></label>
      <label v-if="!hideCommunication">通信方式<select :value="value.communication_mode || ''" :disabled="disabled" @change="change('communication_mode', $event.target.value || null)"><option value="">全部制式协同</option><option v-for="mode in modes" :key="mode.key || mode" :value="mode.key || mode">{{ mode.label || mode.key || mode }}</option></select></label>
    </div>
    <p>{{ value.logic_type === 'reinforcement_learning' ? '使用所选算法的真实训练权重进行策略推理。' : value.logic_type === 'random_optimization' ? '随机采样候选动作，按当前需求、容量和成本搜索最优资源配置；无需模型权重。' : '按未覆盖用户需求、可用容量和设备成本排序调度；无需模型权重。' }}</p>
  </div>
</template>
<script setup>
const props = defineProps({ modelValue: { type: Object, required: true }, modes: { type: Array, default: () => [] }, disabled: Boolean, hideCommunication: Boolean });
const emit = defineEmits(['update:modelValue', 'change']);
const logicLabels = { reinforcement_learning: '强化学习', random_optimization: '随机优化控制', policy_scheduling: '策略调度' };
import { computed } from 'vue';
const value = computed(() => props.modelValue);
const change = (key, value) => { const next = { ...props.modelValue, [key]: value }; emit('update:modelValue', next); emit('change', next); };
</script>
<style scoped>
.execution-config{padding:16px;background:var(--bg-2);border:1px solid var(--line);border-radius:10px;color:var(--text-1);font-size:14px}.execution-config__logic{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.execution-config button,.execution-config select{min-height:40px;border:1px solid var(--line);border-radius:6px;background:var(--bg-1);padding:8px 14px;color:var(--text-1);font:inherit}.execution-config button{cursor:pointer}.execution-config button.active{border-color:var(--accent-line);background:var(--accent);color:var(--accent-ink)}.execution-config__fields{display:flex;gap:24px;margin-top:12px;flex-wrap:wrap}.execution-config label{display:flex;align-items:center;gap:10px}.execution-config p{margin:10px 0 0;color:var(--text-2)}.execution-config :focus-visible{outline:3px solid var(--accent-line);outline-offset:2px}.execution-config :disabled{opacity:.55;cursor:wait}
</style>
