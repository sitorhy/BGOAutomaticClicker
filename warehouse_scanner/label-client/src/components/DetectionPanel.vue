<script setup lang="ts">
import type { InputFile } from '../api'
import type { LabelRow } from '../label-geometry'

defineProps<{
  file: InputFile | null;
  rows: LabelRow[];
  canAdd: boolean;
  detecting: boolean;
  saving: boolean;
  selected: number | null;
}>()

const emit = defineEmits<{ detect: []; detectGpu: []; add: []; select: [row: LabelRow]; remove: [index: number]; save: [] }>()
</script>

<template>
  <div class="panel">
    <el-button-group class="actions">
      <el-button type="primary" :loading="detecting" :disabled="!file || detecting || saving" @click="emit('detect')">
        自动检测
      </el-button>
      <el-button type="primary" plain :loading="detecting" :disabled="!file || detecting || saving" @click="emit('detectGpu')">
        自动检测(GPU)
      </el-button>
    </el-button-group>
    <el-button-group class="actions">
      <el-button :disabled="!canAdd || detecting || saving" @click="emit('add')">新增</el-button>
      <el-button type="success" :loading="saving" :disabled="!canAdd || detecting || saving" @click="emit('save')">
        保存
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
      <el-table-column prop="className" label="类别" width="90" show-overflow-tooltip />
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
</style>
