import { LabelService } from './label-service'

/**
 * 服务实例统一在此管理：`Service` 的类级 `@RequestMapping` 前缀在实例化时会从原型上移除，
 * 因此每个服务只保留一个单例。
 */
export const ApiManager = {
  labelService: new LabelService(),
}

export { serverConfig } from './config'
export type {
  AddNegativeResult,
  AutoDetectResult,
  EmblemClass,
  InputFile,
  NegativePage,
} from './label-service'
export { emblemClassImageUrl, inputFileUrl, LabelService, negativeImageUrl } from './label-service'
