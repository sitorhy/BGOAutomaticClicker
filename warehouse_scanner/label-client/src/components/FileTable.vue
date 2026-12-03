<script setup lang="ts">
import type { InputFile } from '../api'

const props = defineProps<{ files: InputFile[]; loading: boolean; disabled: boolean }>()

const emit = defineEmits<{ select: [file: InputFile] }>()

function onRowClick(row: InputFile) {
  if (!props.disabled) emit('select', row)
}
</script>

<template>
  <el-table
    v-loading="loading || disabled"
    :element-loading-text="disabled ? '检测中，暂不可切换图片' : undefined"
    :data="files"
    height="100%"
    highlight-current-row
    @row-click="onRowClick"
  >
    <el-table-column type="index" label="#" width="56" />
    <el-table-column prop="file" label="文件" width="250" show-overflow-tooltip />
    <el-table-column prop="type" label="类型" width="72" />
    <el-table-column prop="path" label="路径" show-overflow-tooltip />
  </el-table>
</template>
