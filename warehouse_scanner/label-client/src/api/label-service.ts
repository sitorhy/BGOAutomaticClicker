import { Expect, RequestBody, RequestConfig, RequestMapping, RequestParam, Service } from 'axios-annotations'

import { serverConfig } from './config'

export interface InputFile {
  file: string
  type: string
  path: string
}

export interface EmblemClass {
  id: number
  name: string
  desc: string
  images: string[]
}

export interface AutoDetectResult {
  width: number
  height: number
  labels: string[]
}

export interface DetectCacheState {
  exists: boolean
}

export interface NegativePage {
  total: number
  page: number
  pageSize: number
  items: string[]
}

export interface AddNegativeResult {
  file: string
}

/** 反样本切片的图片地址，`name` 为 negative 目录下的文件名 */
export function negativeImageUrl(name: string): string {
  const url = new URL('/api/negatives/content', serverConfig.origin)
  url.searchParams.set('name', name)
  return url.toString()
}

/** `<img>` 等非 axios 场景使用的图片地址 */
export function inputFileUrl(path: string): string {
  const url = new URL('/api/input-files/content', serverConfig.origin)
  url.searchParams.set('path', path)
  return url.toString()
}

/** 职阶模板图片地址，`path` 为 emblem_classes.json 中的仓库相对路径 */
export function emblemClassImageUrl(path: string): string {
  const url = new URL('/api/emblem-classes/image', serverConfig.origin)
  url.searchParams.set('path', path)
  return url.toString()
}

@RequestConfig(serverConfig)
@RequestMapping('/api')
export class LabelService extends Service {
  /** [GET] http://localhost:8000/api/emblem-classes */
  @RequestMapping('/emblem-classes', 'GET')
  listEmblemClasses() {
    return Expect<EmblemClass[]>({})
  }

  /** [GET] http://localhost:8000/api/input-files */
  @RequestMapping('/input-files', 'GET')
  listInputFiles() {
    return Expect<InputFile[]>({})
  }

  /** [POST] http://localhost:8000/api/auto-detect */
  @RequestMapping('/auto-detect', 'POST')
  @RequestBody()
  autoDetect(body: { path: string }) {
    return Expect<AutoDetectResult>({ body })
  }

  /** [POST] http://localhost:8000/api/auto-detect-gpu */
  @RequestMapping('/auto-detect-gpu', 'POST')
  @RequestBody()
  autoDetectGpu(body: { path: string }) {
    return Expect<AutoDetectResult>({ body })
  }

  /** [GET] http://localhost:8000/api/detect-cache?path= */
  @RequestMapping('/detect-cache', 'GET')
  @RequestParam('path')
  detectCacheState(path: string) {
    return Expect<DetectCacheState>({ path })
  }

  /** [GET] http://localhost:8000/api/detect-cache/labels?path= */
  @RequestMapping('/detect-cache/labels', 'GET')
  @RequestParam('path')
  detectCacheLabels(path: string) {
    return Expect<AutoDetectResult>({ path })
  }

  /** [POST] http://localhost:8000/api/detect-cache */
  @RequestMapping('/detect-cache', 'POST')
  @RequestBody()
  saveDetectCache(body: { path: string; text: string }) {
    return Expect<AutoDetectResult>({ body })
  }

  /** [DELETE] http://localhost:8000/api/detect-cache?path= */
  @RequestMapping('/detect-cache', 'DELETE')
  @RequestParam('path')
  deleteDetectCache(path: string) {
    return Expect<DetectCacheState>({ path })
  }

  /** [GET] http://localhost:8000/api/negatives?page=&pageSize= */
  @RequestMapping('/negatives', 'GET')
  @RequestParam('page')
  @RequestParam('pageSize')
  listNegatives(params: { page: number; pageSize: number }) {
    return Expect<NegativePage>({ ...params })
  }

  /** [POST] http://localhost:8000/api/negatives */
  @RequestMapping('/negatives', 'POST')
  @RequestBody()
  addNegative(body: { path: string; x: number; y: number; width: number; height: number }) {
    return Expect<AddNegativeResult>({ body })
  }
}
