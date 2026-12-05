<script setup lang="ts">
import { ElMessage } from 'element-plus'
import { computed, onMounted, reactive, ref } from 'vue'

import type { AutoDetectResult, EmblemClass, InputFile } from './api'
import { ApiManager, emblemClassImageUrl } from './api'
import DetectionPanel from './components/DetectionPanel.vue'
import FileTable from './components/FileTable.vue'
import ImagePanel from './components/ImagePanel.vue'
import NegativeDialog from './components/NegativeDialog.vue'
import type { LabelBox, LabelRect, LabelRow } from './label-geometry'
import { clampRect, labelRows, rectToLabel } from './label-geometry'

const classes = ref<EmblemClass[]>([])
const files = ref<InputFile[]>([])
const current = ref<InputFile | null>(null)
const detectResult = ref<AutoDetectResult | null>(null)
const detecting = ref(false)
const saving = ref(false)
const deleting = ref(false)
const editing = ref<number | null>(null)
const draft = reactive({ classId: 0, x: 0, y: 0, width: 0, height: 0 })
const loading = ref(false)
const ready = ref(false)
const error = ref('')
const imagePanelRef = ref<InstanceType<typeof ImagePanel> | null>(null)
const negativeVisible = ref(false)
const addingNegative = ref(false)

/** 标签行由检测结果 + 职阶定义翻译而来，右侧表格与中间图片框共用同一份几何 */
const rows = computed(() => labelRows(detectResult.value, classes.value))

/** 图片上叠加的标签框，选中行的矩形实时跟随编辑区草稿 */
const boxes = computed<LabelBox[]>(() =>
  rows.value.map((row) => {
    const active = row.index === editing.value
    return active ? { ...row, x: draft.x, y: draft.y, width: draft.width, height: draft.height, active } : { ...row, active }
  }),
)

/** 编辑区类别下拉当前选中项，用于同时显示名称和首张模板图 */
const selectedClass = computed(() => classes.value.find((entry) => entry.id === draft.classId) ?? null)

function classImage(entry: EmblemClass | null): string {
  const image = entry?.images?.[0]
  return image ? emblemClassImageUrl(image) : ''
}

function selectRow(row: LabelRow | LabelBox) {
  editing.value = row.index
  draft.classId = row.classId
  draft.x = row.x
  draft.y = row.y
  draft.width = row.width
  draft.height = row.height
}

/** 右侧列表选中行时，把对应标签框滚到预览区中间 */
function selectRowFromTable(row: LabelRow) {
  selectRow(row)
  imagePanelRef.value?.scrollToBox(row)
}

/** 图片上拖动或缩放标签框后，把矩形写回编辑区草稿 */
function updateDraft(rect: LabelRect) {
  if (editing.value === null) return
  draft.x = rect.x
  draft.y = rect.y
  draft.width = rect.width
  draft.height = rect.height
}

/** 新增一个 80×80 的标签行：类别取职阶定义首项，位置固定在左上角，追加后立即选中以便拖动 */
function addBox() {
  const result = detectResult.value
  const first = classes.value[0]
  if (!result || !first) return
  result.labels.push(rectToLabel(first.id, { x: 0, y: 0, width: 80, height: 80 }, result.width, result.height))
  selectRow(rows.value[rows.value.length - 1])
  imagePanelRef.value?.scrollToOrigin()
}

/** 右键“添加标签”：以点击处为中心插入 80×80 的新标记并选中 */
function addBoxAt(point: { x: number; y: number }) {
  const result = detectResult.value
  const first = classes.value[0]
  if (!result || !first) return
  const rect = clampRect({ x: point.x - 40, y: point.y - 40, width: 80, height: 80 }, result)
  result.labels.push(rectToLabel(first.id, rect, result.width, result.height))
  selectRow(rows.value[rows.value.length - 1])
}

/** 删除标记行：只改工作集，点保存才落盘；删掉选中行就退出编辑，删前面的行索引跟着前移 */
function removeRow(index: number) {
  const result = detectResult.value
  if (!result) return
  result.labels.splice(index, 1)
  if (editing.value === index) editing.value = null
  else if (editing.value !== null && editing.value > index) editing.value -= 1
}

/** 提交当前工作集的标记文件文本覆盖缓存，并用返回的标签刷新表格 */
async function saveDraft() {
  const target = current.value
  const result = detectResult.value
  if (!target || !result) return
  const labels = [...result.labels]
  if (editing.value !== null) labels[editing.value] = rectToLabel(draft.classId, draft, result.width, result.height)
  const text = labels.join('\n') + '\n'
  saving.value = true
  try {
    const response = await ApiManager.labelService.saveDetectCache({ path: target.path, text })
    detectResult.value = response.data
    editing.value = null
  } catch (e: any) {
    ElMessage.error(`保存标记失败：${e?.message ?? e}`)
  } finally {
    saving.value = false
  }
}

/** 点击图片时先查缓存，已有检测结果就直接填充右侧表格 */
async function selectFile(file: InputFile) {
  current.value = file
  detectResult.value = null
  editing.value = null
  try {
    const state = await ApiManager.labelService.detectCacheState(file.path)
    if (!state.data.exists || current.value?.path !== file.path) return
    const labels = await ApiManager.labelService.detectCacheLabels(file.path)
    if (current.value?.path === file.path) detectResult.value = labels.data
  } catch (e: any) {
    ElMessage.error(`读取检测缓存失败：${e?.message ?? e}`)
  }
}

async function runDetect(endpoint: 'autoDetect' | 'autoDetectGpu') {
  const target = current.value
  if (!target) return
  detecting.value = true
  try {
    const response = await ApiManager.labelService[endpoint]({ path: target.path })
    detectResult.value = response.data
    editing.value = null
  } catch (e: any) {
    ElMessage.error(`自动检测失败：${e?.message ?? e}`)
  } finally {
    detecting.value = false
  }
}

const autoDetect = () => runDetect('autoDetect')
const autoDetectGpu = () => runDetect('autoDetectGpu')

/** 删除当前图片的标记缓存，并清空已展示的检测结果，便于重新检测 */
async function deleteCache() {
  const target = current.value
  if (!target) return
  deleting.value = true
  try {
    await ApiManager.labelService.deleteDetectCache(target.path)
    detectResult.value = null
    editing.value = null
    ElMessage.success('标记缓存已删除，可重新自动检测')
  } catch (e: any) {
    ElMessage.error(`删除标记缓存失败：${e?.message ?? e}`)
  } finally {
    deleting.value = false
  }
}

/** 把编辑区当前矩形裁剪出来存入反样本库，坐标取草稿值（与画布选中框一致） */
async function addNegativeSample() {
  const target = current.value
  const result = detectResult.value
  if (!target || !result || editing.value === null) return
  const rect = clampRect(draft, result)
  addingNegative.value = true
  try {
    const response = await ApiManager.labelService.addNegative({
      path: target.path,
      x: rect.x,
      y: rect.y,
      width: rect.width,
      height: rect.height,
    })
    ElMessage.success(`已添加反样本：${response.data.file}`)
  } catch (e: any) {
    ElMessage.error(`添加反样本失败：${e?.message ?? e}`)
  } finally {
    addingNegative.value = false
  }
}

async function loadInputFiles() {
  loading.value = true
  try {
    const response = await ApiManager.labelService.listInputFiles()
    files.value = response.data
  } catch (e: any) {
    ElMessage.error(`读取文件列表失败：${e?.message ?? e}`)
  } finally {
    loading.value = false
  }
}

/** 默认职阶 JSON 加载成功后才启动渲染 */
async function loadDefaultEmblemClasses() {
  error.value = ''
  try {
    const response = await ApiManager.labelService.listEmblemClasses()
    classes.value = response.data
  } catch (e: any) {
    error.value = `加载默认职阶 JSON 失败：${e?.message ?? e}`
    ElMessage.error(error.value)
    return
  }
  ready.value = true
  await loadInputFiles()
}

const jsonInput = ref<HTMLInputElement | null>(null)

function pickEmblemClasses() {
  jsonInput.value?.click()
}

/** 用选中的 JSON 替换当前职阶配置，已有标签行的类别随之重新翻译 */
async function onJsonFilePicked(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  input.value = ''
  if (!file) return
  try {
    const parsed = JSON.parse(await file.text())
    if (!Array.isArray(parsed) || !parsed.every((entry) => Number.isInteger(entry?.id) && typeof entry?.name === 'string')) {
      throw new Error('应为本页职阶定义的数组：[{ id, name, desc, images }]')
    }
    classes.value = parsed
    ElMessage.success(`已导入 ${file.name}，共 ${parsed.length} 个类别`)
  } catch (e: any) {
    ElMessage.error(`导入 JSON 失败：${e?.message ?? e}`)
  }
}

onMounted(loadDefaultEmblemClasses)
</script>

<template>
  <div
    v-if="!ready"
    v-loading="!error"
    element-loading-text="正在加载职阶定义…"
    class="boot"
  >
    <el-alert v-if="error" :title="error" type="error" :closable="false" show-icon class="boot-error" />
  </div>
  <el-container v-else class="layout">
    <input
      ref="jsonInput"
      type="file"
      accept="application/json,.json"
      class="file-input"
      @change="onJsonFilePicked"
    />
    <el-header class="layout-header">
      <span class="layout-title">标注客户端</span>
      <el-menu class="header-menu" mode="horizontal" :ellipsis="false">
        <el-menu-item index="import-json" @click="pickEmblemClasses">导入JSON</el-menu-item>
        <el-menu-item index="negatives" @click="negativeVisible = true">反样本</el-menu-item>
      </el-menu>
    </el-header>
    <el-container class="layout-body">
      <el-aside width="300px" class="layout-aside">
        <FileTable :files="files" :loading="loading" :disabled="detecting || saving || deleting" @select="selectFile" />
      </el-aside>
      <el-main class="layout-main">
        <ImagePanel
          ref="imagePanelRef"
          :file="current"
          :result="detectResult"
          :boxes="boxes"
          :locked="detecting || saving"
          @select="selectRow"
          @update="updateDraft"
          @add-at="addBoxAt"
        />
      </el-main>
      <el-aside width="512px" class="layout-labels">
        <DetectionPanel
          :file="current"
          :rows="rows"
          :can-add="detectResult !== null"
          :detecting="detecting"
          :saving="saving"
          :deleting="deleting"
          :selected="editing"
          @detect="autoDetect"
          @detect-gpu="autoDetectGpu"
          @add="addBox"
          @select="selectRowFromTable"
          @remove="removeRow"
          @save="saveDraft"
          @delete-cache="deleteCache"
        />
      </el-aside>
    </el-container>
    <el-footer class="layout-footer">
      <template v-if="editing !== null">
        <el-select v-model="draft.classId" size="small" class="editor-class">
          <template #label>
            <span class="editor-class-item">
              <img v-if="classImage(selectedClass)" :src="classImage(selectedClass)" alt="" class="editor-class-image" />
              <span>{{ selectedClass?.name ?? draft.classId }}</span>
            </span>
          </template>
          <el-option v-for="entry in classes" :key="entry.id" :label="entry.name" :value="entry.id">
            <span class="editor-class-item">
              <img v-if="classImage(entry)" :src="classImage(entry)" alt="" class="editor-class-image" />
              <span>{{ entry.name }}</span>
            </span>
          </el-option>
        </el-select>
        <label class="editor-field">
          X
          <el-input-number v-model="draft.x" size="small" :controls="false" :min="0" :max="detectResult?.width ?? 0" :step="1" />
        </label>
        <label class="editor-field">
          Y
          <el-input-number v-model="draft.y" size="small" :controls="false" :min="0" :max="detectResult?.height ?? 0" :step="1" />
        </label>
        <label class="editor-field">
          宽
          <el-input-number v-model="draft.width" size="small" :controls="false" :min="1" :max="detectResult?.width ?? 0" :step="1" />
        </label>
        <label class="editor-field">
          高
          <el-input-number v-model="draft.height" size="small" :controls="false" :min="1" :max="detectResult?.height ?? 0" :step="1" />
        </label>
        <el-button type="primary" size="small" :loading="saving" :disabled="detecting || saving" class="editor-confirm" @click="saveDraft">
          确定
        </el-button>
        <el-button
          size="small"
          :loading="addingNegative"
          :disabled="detecting || saving || addingNegative"
          @click="addNegativeSample"
        >
          添加为反样本
        </el-button>
      </template>
    </el-footer>
    <NegativeDialog v-model="negativeVisible" />
  </el-container>
</template>

<style scoped>
.boot {
  height: 100%;
}

.file-input {
  display: none;
}

.boot-error {
  width: 480px;
  margin: 24px auto;
}

.layout {
  height: 100%;
}

.layout-body {
  min-height: 0;
  /* el-aside 不收缩，窗口过窄时由本层横向滚动，避免预览区被挤成 0 宽 */
  overflow: auto;
}

.layout-header,
.layout-footer {
  display: flex;
  align-items: center;
}

.layout-header {
  gap: 24px;
  border-bottom: 1px solid var(--el-border-color);
}

.layout-footer {
  gap: 12px;
  border-top: 1px solid var(--el-border-color);
  color: var(--el-text-color-secondary);
  font-size: 12px;
  /* 窄窗口下编辑区内容会超出宽度，允许横向滚动，避免「确定」被裁掉无法点击 */
  overflow-x: auto;
}

.editor-class {
  flex: none;
  width: 170px;
}

.editor-class-item {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}

.editor-class-image {
  flex: none;
  width: 20px;
  height: 20px;
  object-fit: contain;
}

.editor-field {
  display: flex;
  align-items: center;
  gap: 4px;
}

.editor-field :deep(.el-input-number) {
  width: 80px;
}

.editor-confirm {
  margin-left: 12px;
}

.layout-title {
  font-size: 16px;
  font-weight: 600;
}

.header-menu {
  --el-menu-bg-color: transparent;

  border-bottom: none;
}

.layout-aside {
  border-right: 1px solid var(--el-border-color);
}

.layout-labels {
  border-left: 1px solid var(--el-border-color);
}

.layout-main {
  min-width: 400px;
  padding: 0;
  background-color: var(--el-fill-color-light);
}
</style>
