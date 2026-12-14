import { handleRequest } from '../server.mjs';

// Vercel Serverless 统一接口入口，直接复用本地核心逻辑
export default async function handler(req, res) {
  await handleRequest(req, res);
}
