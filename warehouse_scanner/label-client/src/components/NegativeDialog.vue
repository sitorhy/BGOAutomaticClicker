<script setup lang="ts">
import { ElMessage } from 'element-plus'
import { computed, ref, watch } from 'vue'

import { ApiManager, negativeImageUrl } from '../api'

const props = defineProps<{ modelValue: boolean }>()
const emit = defineEmits<{ 'update:modelValue': [value: boolean] }>()

const PAGE_SIZE = 9

const page = ref(1)
const total = ref(0)
const items = ref<string[]>([])
const loading = ref(false)

async function load(target: number) {
  loading.value = true
  try {
    const response = await ApiManager.labelService.listNegatives({ page: target, pageSize: PAGE_SIZE })
    items.value = response.data.items
    total.value = response.data.total
    page.value = response.data.page
  } catch (e: any) {
    ElMessage.error(`读取反样本失败：${e?.message ?? e}`)
  } finally {
    loading.value = false
  }
}

function onPageChange(value: number) {
  load(value)
}

const visible = computed({
  get: () => props.modelValue,
  set: (value: boolean) => emit('update:modelValue', value),
})

/** 打开时回到第一页并重新拉取，新增的反样本最新排在最前 */
watch(
  () => props.modelValue,
  (opened) => {
    if (opened) load(1)
  },
)
</script>

<template>
  <el-dialog v-model="visible" title="反样本" width="min(760px, 92vw)" class="negative-dialog">
    <div v-loading="loading" class="negative-body">
      <div v-if="items.length" class="negative-grid">
        <figure v-for="name in items" :key="name" class="negative-cell">
          <el-image
            :src="negativeImageUrl(name)"
            :preview-src-list="items.map((item) => negativeImageUrl(item))"
            :initial-index="items.indexOf(name)"
            fit="contain"
            preview-teleported
            class="negative-image"
          >
            <template #error>
              <div class="negative-broken">加载失败</div>
            </template>
          </el-image>
          <figcaption class="negative-name" :title="name">{{ name }}</figcaption>
        </figure>
      </div>
      <el-empty v-else-if="!loading" description="暂无反样本" />
    </div>
    <template #footer>
      <el-pagination
        v-model:current-page="page"
        :page-size="PAGE_SIZE"
        :total="total"
        :pager-count="7"
        layout="total, prev, pager, next"
        small
        @current-change="onPageChange"
      />
    </template>
  </el-dialog>
</template>

<style scoped>
.negative-body {
  min-height: 360px;
}

/* 九宫格：固定 3 列，每页 9 张切片 */
.negative-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 12px;
}

.negative-cell {
  min-width: 0;
  margin: 0;
  padding: 6px;
  border: 1px solid var(--el-border-color);
  border-radius: 6px;
  background-color: var(--el-fill-color-lighter);
}

.negative-image {
  display: block;
  width: 100%;
  height: 150px;
  background-color: var(--el-fill-color);
}

.negative-broken {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 150px;
  color: var(--el-text-color-secondary);
  font-size: 12px;
}

.negative-name {
  margin-top: 4px;
  overflow: hidden;
  color: var(--el-text-color-secondary);
  font-size: 12px;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.negative-dialog :deep(.el-dialog__footer) {
  display: flex;
  justify-content: flex-end;
}
</style>
