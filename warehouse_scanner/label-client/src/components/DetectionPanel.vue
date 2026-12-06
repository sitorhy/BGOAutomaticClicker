<script setup lang="ts">
import { CircleCloseFilled, WarningFilled } from '@element-plus/icons-vue'
import { computed } from 'vue'

import type { InputFile } from '../api'
import type { LabelRow } from '../label-geometry'

const props = defineProps<{
  file: InputFile | null;
  rows: LabelRow[];
  canAdd: boolean;
  detecting: boolean;
  saving: boolean;
  deleting: boolean;
  selected: number | null;
}>()

const emit = defineEmits<{ detect: []; detectGpu: []; add: []; select: [row: LabelRow]; remove: [index: number]; save: []; deleteCache: [] }>()

/** 过小标记的级别：≤25 为错误，≤38 为警告，两者都按宽高同时判定 */
function sizeLevel(row: LabelRow): 'error' | 'warn' | null {
  if (row.width <= 25 && row.height <= 25) return 'error'
  if (row.width <= 38 && row.height <= 38) return 'warn'
  return null
}

const levelByIndex = computed(() => new Map(props.rows.map((row) => [row.index, sizeLevel(row)])))
</script>

<template>
  <div class="panel">
    <el-button-group class="actions">
      <el-button type="primary" plain :loading="detecting" :disabled="!file || detecting || saving" @click="emit('detectGpu')">
        自动检测(GPU)
      </el-button>
      <el-button type="primary" :loading="detecting" :disabled="!file || detecting || saving" @click="emit('detect')">
        自动检测
      </el-button>
    </el-button-group>
    <el-button-group class="actions">
      <el-button :disabled="!canAdd || detecting || saving || deleting" @click="emit('add')">新增</el-button>
      <el-button type="success" :loading="saving" :disabled="!canAdd || detecting || saving || deleting" @click="emit('save')">
        保存
      </el-button>
      <el-button
        type="danger"
        plain
        :loading="deleting"
        :disabled="!file || detecting || saving || deleting"
        @click="emit('deleteCache')"
      >
        删除标记缓存
      </el-button>
    </el-button-group>
    <el-table
      v-loading="detecting || saving"
      :element-loading-text="saving ? '缓存更新中…' : '模板匹配中…'"
      :data="rows"
      :current-row-key="selected ?? -1"
      row-key="index"
      height="100%"
      class="table"
      highlight-current-row
      @row-click="emit('select', $event)"
    >
      <el-table-column type="index" label="#" width="48" />
      <el-table-column prop="className" label="类别" width="104" show-overflow-tooltip>
        <template #default="{ row }">
          <span class="class-cell">
            <el-icon
              v-if="levelByIndex.get(row.index)"
              :class="`size-${levelByIndex.get(row.index)}`"
              :title="levelByIndex.get(row.index) === 'error' ? '尺寸过小（≤25px）' : '尺寸偏小（≤38px）'"
            >
              <CircleCloseFilled v-if="levelByIndex.get(row.index) === 'error'" />
              <WarningFilled v-else />
            </el-icon>
            <span class="class-name">{{ row.className }}</span>
          </span>
        </template>
      </el-table-column>
      <el-table-column prop="abs" label="绝对坐标" width="140" show-overflow-tooltip />
      <el-table-column prop="raw" label="原始标签" min-width="130" show-overflow-tooltip />
      <el-table-column label="操作" width="64" align="center">
        <template #default="{ row }">
          <el-button size="small" type="danger" text :disabled="detecting || saving" @click.stop="emit('remove', row.index)">
            删除
          </el-button>
        </template>
      </el-table-column>
    </el-table>
  </div>
</template>

<style scoped>
.panel {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-height: 0;
  padding: 12px;
  gap: 12px;
}

.table {
  flex: 1;
  min-height: 0;
}

.class-cell {
  display: flex;
  align-items: center;
  gap: 4px;
  min-width: 0;
}

.class-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.size-warn {
  flex: none;
  color: var(--el-color-warning);
}

.size-error {
  flex: none;
  color: var(--el-color-danger);
}
</style>
