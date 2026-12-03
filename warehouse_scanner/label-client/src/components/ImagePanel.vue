<script setup lang="ts">
import { computed, ref } from 'vue'

import type { AutoDetectResult, InputFile } from '../api'
import { inputFileUrl } from '../api'
import type { LabelBox, LabelRect } from '../label-geometry'
import { clampRect } from '../label-geometry'

const props = defineProps<{
  file: InputFile | null;
  result: AutoDetectResult | null;
  boxes: LabelBox[];
  locked: boolean;
}>()

const emit = defineEmits<{ select: [box: LabelBox]; update: [rect: LabelRect] }>()

const HANDLES = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w'] as const

type Handle = (typeof HANDLES)[number]

interface Drag {
  pointerId: number;
  origin: LabelRect;
  handle: Handle | null;
  clientX: number;
  clientY: number;
  step: number;
}

const imageEl = ref<HTMLImageElement | null>(null)
const previewEl = ref<HTMLDivElement | null>(null)

/** 新增的框固定在左上角，滚动区拉回原点才不会落在视野外 */
function scrollToOrigin() {
  previewEl.value?.scrollTo({ left: 0, top: 0 })
}

defineExpose({ scrollToOrigin })

let drag: Drag | null = null

const src = computed(() => (props.file ? inputFileUrl(props.file.path) : ''))

/** 图片显示尺寸与原图像素的比值，鼠标位移要按它换算成图片坐标 */
function displayStep(): number {
  const el = imageEl.value
  const width = props.result?.width ?? 0
  if (!el || !width) return 1
  const ratio = el.getBoundingClientRect().width / width
  return ratio > 0 ? ratio : 1
}

function boxStyle(box: LabelBox): string {
  return [
    `left:${box.x}px`,
    `top:${box.y}px`,
    `width:${box.width}px`,
    `height:${box.height}px`,
    `--box-color:hsl(${(box.classId * 47) % 360} 80% 48%)`,
  ].join(';')
}

/** 标签文字默认在框外左上，贴边时翻到框内或右上，避免被图片裁掉 */
function captionClass(box: LabelBox): string {
  const result = props.result
  const inside = box.y < 17 ? 'caption-inside' : ''
  const right = result && box.x + box.width > result.width - 48 ? 'caption-right' : ''
  return [inside, right].filter(Boolean).join(' ')
}

function onDown(event: PointerEvent, box: LabelBox, handle: Handle | null) {
  if (props.locked || !props.result || event.button !== 0) return
  event.preventDefault()
  if (!box.active) emit('select', box)
  drag = {
    pointerId: event.pointerId,
    origin: { x: box.x, y: box.y, width: box.width, height: box.height },
    handle,
    clientX: event.clientX,
    clientY: event.clientY,
    step: displayStep(),
  }
  window.addEventListener('pointermove', onMove)
  window.addEventListener('pointerup', onEnd)
  window.addEventListener('pointercancel', onEnd)
}

function onEnd(event: PointerEvent) {
  if (drag?.pointerId !== event.pointerId) return
  drag = null
  window.removeEventListener('pointermove', onMove)
  window.removeEventListener('pointerup', onEnd)
  window.removeEventListener('pointercancel', onEnd)
}

function onMove(event: PointerEvent) {
  const result = props.result
  if (!drag || !result || event.pointerId !== drag.pointerId) return
  const bounds = { width: result.width, height: result.height }
  const dx = (event.clientX - drag.clientX) / drag.step
  const dy = (event.clientY - drag.clientY) / drag.step
  const { origin, handle } = drag
  if (!handle) {
    emit('update', clampRect({ ...origin, x: origin.x + dx, y: origin.y + dy }, bounds))
    return
  }
  const right = origin.x + origin.width
  const bottom = origin.y + origin.height
  let { x, y, width, height } = origin
  if (handle.includes('w')) {
    x = Math.max(0, Math.min(origin.x + dx, right - 1))
    width = right - x
  }
  if (handle.includes('e')) {
    width = Math.max(1, Math.min(origin.width + dx, bounds.width - x))
  }
  if (handle.includes('n')) {
    y = Math.max(0, Math.min(origin.y + dy, bottom - 1))
    height = bottom - y
  }
  if (handle.includes('s')) {
    height = Math.max(1, Math.min(origin.height + dy, bounds.height - y))
  }
  emit('update', { x: Math.round(x), y: Math.round(y), width: Math.round(width), height: Math.round(height) })
}
</script>

<template>
  <div v-if="file" ref="previewEl" class="preview">
    <div class="stage" :style="result ? `width:${result.width}px;height:${result.height}px` : ''">
      <img ref="imageEl" class="preview-image" :src="src" :alt="file.file" draggable="false" />
      <div v-if="boxes.length" class="overlay" :class="{ 'overlay-locked': locked }">
        <div
          v-for="box in boxes"
          :key="box.index"
          class="box"
          :class="{ 'box-active': box.active }"
          :style="boxStyle(box)"
          @pointerdown="onDown($event, box, null)"
        >
          <span class="box-caption" :class="captionClass(box)">{{ box.index + 1 }} {{ box.className }}</span>
          <span
            v-for="handle in box.active ? HANDLES : []"
            :key="handle"
            class="handle"
            :class="`handle-${handle}`"
            @pointerdown.stop="onDown($event, box, handle)"
          />
        </div>
      </div>
    </div>
  </div>
  <el-empty v-else description="点击左侧文件查看原图" />
</template>

<style scoped>
.preview {
  height: 100%;
  overflow: auto;
}

.stage {
  position: relative;
}

.preview-image {
  display: block;
  max-width: none;
  user-select: none;
}

.overlay {
  position: absolute;
  inset: 0;
  pointer-events: none;
}

.overlay-locked {
  cursor: default;
}

.box {
  position: absolute;
  box-sizing: border-box;
  border: 2px solid var(--box-color);
  pointer-events: auto;
  cursor: pointer;
  touch-action: none;
}

.box-active {
  cursor: move;
  border-width: 3px;
  box-shadow: 0 0 0 1px var(--el-bg-color);
}

.box-caption {
  position: absolute;
  top: -15px;
  left: 0;
  padding: 0 3px;
  background-color: var(--box-color);
  color: #fff;
  font-size: 11px;
  line-height: 14px;
  white-space: nowrap;
}

.caption-inside {
  top: 1px;
}

.caption-right {
  left: auto;
  right: 0;
}

.handle {
  position: absolute;
  width: 8px;
  height: 8px;
  box-sizing: border-box;
  border: 1px solid var(--box-color);
  background-color: var(--el-bg-color);
  pointer-events: auto;
}

.handle-nw,
.handle-se {
  cursor: nwse-resize;
}

.handle-ne,
.handle-sw {
  cursor: nesw-resize;
}

.handle-n,
.handle-s {
  cursor: ns-resize;
}

.handle-e,
.handle-w {
  cursor: ew-resize;
}

.handle-nw {
  top: -4px;
  left: -4px;
}

.handle-n {
  top: -4px;
  left: calc(50% - 4px);
}

.handle-ne {
  top: -4px;
  right: -4px;
}

.handle-e {
  top: calc(50% - 4px);
  right: -4px;
}

.handle-se {
  bottom: -4px;
  right: -4px;
}

.handle-s {
  bottom: -4px;
  left: calc(50% - 4px);
}

.handle-sw {
  bottom: -4px;
  left: -4px;
}

.handle-w {
  top: calc(50% - 4px);
  left: -4px;
}
</style>
