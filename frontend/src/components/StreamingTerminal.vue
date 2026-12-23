<template>
  <div class="terminal">
    <div class="terminal__header">
      <div>
        <h3>{{ title }}</h3>
        <p>{{ subtitle }}</p>
      </div>
      <div class="terminal__meta">
        <span>{{ lines.length }} lines</span>
        <span class="terminal__status" :class="`terminal__status--${normalizedStatus}`">
          {{ statusLabel }}
        </span>
        <button v-if="exportable" type="button" class="terminal__export" @click="emit('export')">
          导出
        </button>
        <button v-if="clearable" type="button" class="terminal__clear" @click="emit('clear')">
          清空
        </button>
      </div>
    </div>

    <div ref="viewportRef" class="terminal__viewport" role="log" aria-live="polite">
      <div v-if="!lines.length" class="terminal__placeholder">
        {{ placeholder }}
      </div>
      <div v-for="(line, index) in lines" :key="`${index}-${line}`" class="terminal__line">
        {{ line }}
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, nextTick, onMounted, ref, watch } from "vue";

const props = defineProps({
  title: {
    type: String,
    default: "实时终端",
  },
  subtitle: {
    type: String,
    default: "显示测试阶段的状态、动作和恢复结果。",
  },
  lines: {
    type: Array,
    default: () => [],
  },
  status: {
    type: String,
    default: "idle",
  },
  placeholder: {
    type: String,
    default: "等待实时输出...",
  },
  exportable: {
    type: Boolean,
    default: false,
  },
  clearable: {
    type: Boolean,
    default: false,
  },
});

const emit = defineEmits(["export", "clear"]);

const viewportRef = ref(null);

const normalizedStatus = computed(() => {
  const raw = String(props.status || "idle").toLowerCase();
  const map = {
    idle: "idle",
    initializing: "loading",
    starting: "loading",
    loading: "loading",
    importing: "importing",
    running: "running",
    completed: "completed",
    success: "completed",
    stopped: "stopped",
    disconnected: "disconnected",
    failed: "failed",
    error: "failed",
  };
  return map[raw] || "idle";
});

const statusLabel = computed(() => {
  const labelMap = {
    idle: "空闲",
    loading: "加载中",
    importing: "准备中",
    running: "运行中",
    completed: "已完成",
    stopped: "已停止",
    disconnected: "连接中断",
    failed: "失败",
  };
  return labelMap[normalizedStatus.value];
});

const scrollToBottom = async (behavior = "auto") => {
  await nextTick();
  const viewport = viewportRef.value;
  if (!viewport) return;
  viewport.scrollTo({
    top: viewport.scrollHeight,
    behavior,
  });
};

watch(
  () => props.lines.length,
  (length, previousLength) => {
    const delta = previousLength == null ? 0 : Math.abs(Number(length || 0) - Number(previousLength || 0));
    void scrollToBottom(previousLength == null || delta > 3 ? "auto" : "smooth");
  },
  { immediate: true, flush: "post" }
);

onMounted(() => {
  void scrollToBottom("auto");
});
</script>

<style scoped>
.terminal {
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 0;
  box-sizing: border-box;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: var(--bg-1);
  padding: 14px;
  box-shadow: none;
}

.terminal__header {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  align-items: flex-start;
  min-width: 0;
}

.terminal__header h3 {
  margin: 0;
  color: var(--text-1);
  font-size: 16px;
  font-weight: 700;
}

.terminal__header p {
  margin: 4px 0 0;
  color: var(--text-2);
  font-size: 12px;
  line-height: 18px;
}

.terminal__meta {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  flex: 0 0 auto;
  color: var(--text-2);
  font-family: "Cascadia Code", "SFMono-Regular", Consolas, monospace;
  font-size: 12px;
}

.terminal__status {
  min-width: 76px;
  padding: 5px 10px;
  border-radius: 999px;
  border: 1px solid var(--line-soft);
  background: var(--bg-3);
  font-size: 12px;
  font-family: inherit;
  color: var(--text-2);
  text-align: center;
}

.terminal__status--loading,
.terminal__status--importing {
  border-color: var(--line);
  background: var(--accent-soft);
  color: var(--accent);
}

.terminal__status--running {
  border-color: var(--line);
  background: var(--accent-soft);
  color: var(--accent);
}

.terminal__status--completed {
  border-color: var(--ok-line);
  background: var(--ok-soft);
  color: var(--ok);
}

.terminal__status--stopped,
.terminal__status--disconnected {
  border-color: var(--warn-line);
  background: var(--warn-soft);
  color: var(--warn);
}

.terminal__status--failed {
  border-color: var(--bad-line);
  background: var(--bad-soft);
  color: var(--bad);
}

.terminal__export {
  height: 28px;
  padding: 0 10px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--accent-soft);
  color: var(--accent);
  font-size: 12px;
  font-family: inherit;
  cursor: pointer;
  white-space: nowrap;
}

.terminal__export:hover {
  border-color: var(--accent-line);
  background: var(--accent-soft);
}

.terminal__clear {
  height: 28px;
  padding: 0 10px;
  border: 1px solid var(--bad-line);
  border-radius: 6px;
  background: var(--bad-soft);
  color: var(--bad);
  font-size: 12px;
  font-family: inherit;
  cursor: pointer;
  white-space: nowrap;
}

.terminal__clear:hover {
  border-color: var(--bad-line);
  background: var(--bad-soft);
}

.terminal__viewport {
  height: 360px;
  overflow: auto;
  padding: 14px 16px;
  border-radius: 8px;
  border: 1px solid var(--line);
  background:
    linear-gradient(180deg, rgba(251, 252, 250, 0.98), rgba(251, 252, 250, 0.94)),
    radial-gradient(circle at top left, var(--accent-soft), transparent 34%);
  box-shadow: inset 0 1px 0 var(--line-soft);
  font-family: "Cascadia Code", "SFMono-Regular", "Menlo", "Consolas", monospace;
  font-size: 12px;
  line-height: 1.72;
  color: var(--text-1);
  text-align: left;
  scrollbar-color: #b3c2bb transparent;
  scrollbar-width: thin;
}

.terminal__placeholder {
  color: var(--text-2);
}

.terminal__line {
  white-space: pre-wrap;
  word-break: break-word;
  min-height: 20px;
}

@media (max-width: 720px) {
  .terminal__header {
    flex-direction: column;
  }

  .terminal__meta {
    flex-wrap: wrap;
  }

  .terminal__viewport {
    min-height: 220px;
  }
}
</style>
