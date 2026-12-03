import type { AutoDetectResult, EmblemClass } from './api'

/** 图片绝对像素矩形 */
export interface LabelRect {
  x: number
  y: number
  width: number
  height: number
}

/** 一行 YOLO 标签翻译后的结果：原始文本 + 类别名 + 绝对像素矩形 */
export interface LabelRow extends LabelRect {
  index: number
  raw: string
  classId: number
  className: string
  abs: string
}

/** 叠加在图片上的标签框，选中行的几何会被编辑区草稿覆盖 */
export type LabelBox = LabelRow & { active: boolean }

/** YOLO 归一化标签行 → 绝对像素矩形 */
export function labelToRect(line: string, width: number, height: number): { classId: number } & LabelRect {
  const [classId, cx, cy, w, h] = line.trim().split(/\s+/).map(Number)
  const boxWidth = Math.round(w * width)
  const boxHeight = Math.round(h * height)
  return {
    classId,
    x: Math.round(cx * width - boxWidth / 2),
    y: Math.round(cy * height - boxHeight / 2),
    width: boxWidth,
    height: boxHeight,
  }
}

/** 绝对像素矩形 → YOLO 归一化标签行 */
export function rectToLabel(classId: number, rect: LabelRect, width: number, height: number): string {
  return [
    classId,
    ((rect.x + rect.width / 2) / width).toFixed(6),
    ((rect.y + rect.height / 2) / height).toFixed(6),
    (rect.width / width).toFixed(6),
    (rect.height / height).toFixed(6),
  ].join(' ')
}

/** 检测结果按职阶定义翻译为表格行 */
export function labelRows(result: AutoDetectResult | null, classes: EmblemClass[]): LabelRow[] {
  if (!result) return []
  const nameById = new Map(classes.map((entry) => [entry.id, entry.name]))
  return result.labels.map((raw, index) => {
    const rect = labelToRect(raw, result.width, result.height)
    return {
      index,
      raw,
      ...rect,
      className: nameById.get(rect.classId) ?? `未知(${rect.classId})`,
      abs: `${rect.x}, ${rect.y} · ${rect.width}×${rect.height}`,
    }
  })
}

/** 把矩形收进图片范围内，宽高至少 1px */
export function clampRect(rect: LabelRect, bounds: { width: number; height: number }): LabelRect {
  const width = Math.max(1, Math.min(Math.round(rect.width), bounds.width))
  const height = Math.max(1, Math.min(Math.round(rect.height), bounds.height))
  return {
    width,
    height,
    x: Math.round(Math.max(0, Math.min(Math.round(rect.x), bounds.width - width))),
    y: Math.round(Math.max(0, Math.min(Math.round(rect.y), bounds.height - height))),
  }
}
