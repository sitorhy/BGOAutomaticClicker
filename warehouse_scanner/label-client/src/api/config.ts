import { Config } from 'axios-annotations'

/** label-server 地址，与 `uv run label-server` 的 uvicorn 默认监听保持一致 */
export const serverConfig = new Config({
  protocol: 'http',
  host: 'localhost',
  port: 8000,
  prefix: '',
})
