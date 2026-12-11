import React, { useState } from 'react'
import { Check, Code2, Copy, ExternalLink, Terminal } from 'lucide-react'
import type { SystemInfo, VoiceInfo } from '../types'

interface ApiDocsTabProps {
  systemInfo: SystemInfo | null
  voices: VoiceInfo[]
  selectedVoiceId: string
}

export const ApiDocsTab: React.FC<ApiDocsTabProps> = ({
  systemInfo,
  voices,
  selectedVoiceId,
}) => {
  const [copiedKey, setCopiedKey] = useState<string | null>(null)
  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:8000'
  const voiceRef = selectedVoiceId || voices[0]?.id || 'voice_your_id'
  const modelId = systemInfo?.active_model || systemInfo?.default_model || 'Qwen/Qwen3-TTS-12Hz-0.6B-Base'
  const authHeader = systemInfo?.auth_enabled ? '  -H "Authorization: Bearer YOUR_API_KEY" \\\n' : ''

  const snippets = [
    {
      key: 'openai-python',
      title: 'OpenAI Python SDK（推荐第三方集成）',
      desc: '完全兼容 OpenAI /v1/audio/speech 协议，只需将 base_url 指向本服务。',
      code: `from openai import OpenAI

client = OpenAI(
    base_url="${origin}/v1",
    api_key="${systemInfo?.auth_enabled ? 'YOUR_API_KEY' : 'not-needed'}",
)

with client.audio.speech.with_streaming_response.create(
    model="${modelId}",
    voice="${voiceRef}",
    input="你好，这是通过 OpenAI 兼容接口调用的千问 3 克隆音色。",
    response_format="wav",
    extra_body={"language": "Chinese"},
) as response:
    response.stream_to_file("output.wav")`,
    },
    {
      key: 'curl-speech',
      title: 'cURL 语音合成（POST /v1/audio/speech）',
      desc: '直接返回音频二进制流，响应头包含 X-Audio-Duration、X-Generation-Time、X-RTF。',
      code: `curl -X POST "${origin}/v1/audio/speech" \\
${authHeader}  -H "Content-Type: application/json" \\
  -d '{
    "model": "${modelId}",
    "voice": "${voiceRef}",
    "input": "Hello from Qwen3-TTS running on Jetson Orin!",
    "language": "English",
    "response_format": "wav",
    "speed": 1.0
  }' \\
  --output output.wav`,
    },
    {
      key: 'curl-voice',
      title: 'cURL 上传语音制作音色（POST /v1/voices）',
      desc: '支持上传 3~60 秒（如 1 分钟）人声，自动智能选取最佳参考片段并返回 voice_id。',
      code: `curl -X POST "${origin}/v1/voices" \\
${authHeader}  -F "file=@./sample_1min.wav" \\
  -F "name=主播小千" \\
  -F "language=Chinese" \\
  -F "auto_clip=true" \\
  -F "target_clip_seconds=12" \\
  -F "ref_text=可选：参考音频对应的文本"`,
    },
    {
      key: 'curl-download',
      title: 'cURL 从中国镜像下载模型（POST /v1/models/download）',
      desc: '异步后台下载并通过 /v1/models/downloads/{task_id} 轮询进度。',
      code: `curl -X POST "${origin}/v1/models/download" \\
${authHeader}  -H "Content-Type: application/json" \\
  -d '{
    "repo_id": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "source": "mirror",
    "auto_load": true
  }'`,
    },
  ]

  const copyCode = (key: string, text: string) => {
    navigator.clipboard.writeText(text)
    setCopiedKey(key)
    setTimeout(() => setCopiedKey(null), 1500)
  }

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold text-white">
            <Code2 className="h-4 w-4 text-indigo-400" />
            第三方 API 接入指南
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            遵循 OpenAI TTS 兼容标准与 RESTful 最佳实践，支持 Bearer API Key 鉴权、X-Request-Id 追踪与 OpenAPI 3.1 交互文档。
          </p>
        </div>
        <div className="flex items-center gap-2">
          <a
            href="/docs"
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500"
          >
            打开 Swagger 文档 (/docs)
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
          <a
            href="/redoc"
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-4 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
          >
            ReDoc
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </div>
      </div>

      {/* Endpoint Overview Table */}
      <div className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/70">
        <div className="border-b border-slate-800 px-5 py-3 text-sm font-semibold text-white">
          核心接口一览
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-950/60 text-slate-400">
              <tr>
                <th className="px-5 py-2.5">方法</th>
                <th className="px-5 py-2.5">路径</th>
                <th className="px-5 py-2.5">说明</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 text-slate-300">
              {[
                ['POST', '/v1/audio/speech', 'OpenAI 兼容语音合成接口（支持 voice_id 或音色名称）'],
                ['POST', '/v1/tts/synthesize', '原生扩展语音合成接口'],
                ['POST', '/v1/voices', '上传语音（3–65s）制作克隆音色（multipart/form-data）'],
                ['GET', '/v1/voices', '获取所有已制作的音色列表'],
                ['PATCH', '/v1/voices/{voice_id}', '更新音色名称、参考文本或重新裁剪片段'],
                ['DELETE', '/v1/voices/{voice_id}', '删除音色并清理本地音频与缓存'],
                ['GET', '/v1/models', '查看预置与本地已下载模型及镜像配置'],
                ['POST', '/v1/models/download', '从 HF 官方或中国镜像后台下载模型'],
                ['GET', '/v1/models/downloads/{task_id}', '查询模型下载任务实时进度'],
                ['POST', '/v1/models/load', '加载指定本地模型到 GPU / CPU 推理引擎'],
                ['GET', '/healthz & /readyz', '容器存活探针（Liveness）与模型就绪探针（Readiness）'],
              ].map(([method, path, desc]) => (
                <tr key={path} className="hover:bg-slate-800/30">
                  <td className="px-5 py-2.5">
                    <span
                      className={`rounded px-2 py-0.5 font-mono text-[11px] font-semibold ${
                        method === 'POST'
                          ? 'bg-indigo-500/20 text-indigo-300'
                          : method === 'DELETE'
                            ? 'bg-rose-500/20 text-rose-300'
                            : method === 'PATCH'
                              ? 'bg-amber-500/20 text-amber-300'
                              : 'bg-emerald-500/20 text-emerald-300'
                      }`}
                    >
                      {method}
                    </span>
                  </td>
                  <td className="px-5 py-2.5 font-mono text-cyan-300">{path}</td>
                  <td className="px-5 py-2.5 text-slate-400">{desc}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Copyable Code Snippets */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {snippets.map((s) => (
          <div
            key={s.key}
            className="flex flex-col rounded-2xl border border-slate-800 bg-slate-900/70 p-5"
          >
            <div className="mb-2 flex items-start justify-between gap-2">
              <div>
                <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
                  <Terminal className="h-3.5 w-3.5 text-cyan-400" />
                  {s.title}
                </h3>
                <p className="mt-0.5 text-xs text-slate-400">{s.desc}</p>
              </div>
              <button
                type="button"
                onClick={() => copyCode(s.key, s.code)}
                className="flex shrink-0 items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-700"
              >
                {copiedKey === s.key ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-emerald-400" /> 已复制
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" /> 复制
                  </>
                )}
              </button>
            </div>
            <pre className="mt-2 flex-1 overflow-x-auto rounded-xl border border-slate-800 bg-slate-950 p-3.5 font-mono text-xs leading-relaxed text-slate-200">
              <code>{s.code}</code>
            </pre>
          </div>
        ))}
      </div>
    </div>
  )
}
