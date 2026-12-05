<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from 'vue'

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

const emit = defineEmits<{
  select: [box: LabelBox];
  update: [rect: LabelRect];
  addAt: [point: { x: number; y: number }];
}>()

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
const stageEl = ref<HTMLDivElement | null>(null)

/** 右键菜单：视口坐标定位，附带换算后的图片像素坐标 */
const menu = ref<{ clientX: number; clientY: number; x: number; y: number } | null>(null)

function closeMenu() {
  menu.value = null
  window.removeEventListener('pointerdown', onOutsidePointer, true)
  window.removeEventListener('keydown', onMenuKeydown)
  window.removeEventListener('scroll', closeMenu, true)
  window.removeEventListener('contextmenu', closeMenu, true)
  window.removeEventListener('resize', closeMenu)
}

function onOutsidePointer(event: PointerEvent) {
  const target = event.target as HTMLElement | null
  if (target?.closest('.context-menu')) return
  closeMenu()
}

function onMenuKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape') closeMenu()
}

function onContextMenu(event: MouseEvent) {
  const result = props.result
  const el = stageEl.value
  if (props.locked || !result || !el) return
  event.preventDefault()
  closeMenu()
  const rect = el.getBoundingClientRect()
  const step = displayStep() || 1
  const clamp = (value: number, size: number) => Math.max(0, Math.min(Math.round(value), Math.max(0, size - 1)))
  menu.value = {
    clientX: Math.min(event.clientX, window.innerWidth - 128),
    clientY: Math.min(event.clientY, window.innerHeight - 44),
    x: clamp((event.clientX - rect.left) / step, result.width),
    y: clamp((event.clientY - rect.top) / step, result.height),
  }
  window.addEventListener('pointerdown', onOutsidePointer, true)
  window.addEventListener('keydown', onMenuKeydown)
  window.addEventListener('scroll', closeMenu, true)
  window.addEventListener('contextmenu', closeMenu, true)
  window.addEventListener('resize', closeMenu)
}

function confirmAdd() {
  const point = menu.value
  closeMenu()
  if (point) emit('addAt', { x: point.x, y: point.y })
}

onBeforeUnmount(closeMenu)

/** 新增的框固定在左上角，滚动区拉回原点才不会落在视野外 */
function scrollToOrigin() {
  previewEl.value?.scrollTo({ left: 0, top: 0 })
}

/** 把标签框滚到预览区中央，框比视口大时尽量露出中心 */
function scrollToBox(rect: LabelRect) {
  const el = previewEl.value
  if (!el) return
  const step = displayStep()
  el.scrollTo({
    left: Math.max(0, (rect.x + rect.width / 2) * step - el.clientWidth / 2),
    top: Math.max(0, (rect.y + rect.height / 2) * step - el.clientHeight / 2),
    behavior: 'smooth',
  })
}

defineExpose({ scrollToOrigin, scrollToBox })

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
    <div ref="stageEl" class="stage" :style="result ? `width:${result.width}px;height:${result.height}px` : ''" @contextmenu="onContextMenu">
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
    <Teleport to="body">
      <ul
        v-if="menu"
        class="context-menu"
        :style="{ left: `${menu.clientX}px`, top: `${menu.clientY}px` }"
        @contextmenu.prevent
      >
        <li class="context-menu-item" @click="confirmAdd">添加标签</li>
      </ul>
    </Teleport>
  </div>
  <el-empty v-else description="点击左侧文件查看原图" />
</template>

<style scoped>
.preview {
  height: 100%;
  overflow: auto;
}

.context-menu {
  position: fixed;
  z-index: 4000;
  margin: 0;
  padding: 4px 0;
  min-width: 120px;
  border: 1px solid var(--el-border-color-light);
  border-radius: 4px;
  background-color: var(--el-bg-color);
  box-shadow: var(--el-box-shadow-light);
  list-style: none;
  user-select: none;
}

.context-menu-item {
  padding: 6px 16px;
  color: var(--el-text-color-regular);
  font-size: 14px;
  cursor: pointer;
}

.context-menu-item:hover {
  background-color: var(--el-fill-color-light);
  color: var(--el-color-primary);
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
  border: 3px solid var(--box-color);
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
  font-size: 14px;
  text-shadow: black 1px 1px;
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
