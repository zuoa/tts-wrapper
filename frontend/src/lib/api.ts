import type {
  AudioFormat,
  DownloadTaskInfo,
  ModelListResponse,
  SystemInfo,
  VoiceInfo,
  VoiceListResponse,
} from '../types'

const API_KEY_STORAGE = 'qwen3_tts_api_key'

export function getStoredApiKey(): string {
  return localStorage.getItem(API_KEY_STORAGE) || ''
}

export function setStoredApiKey(key: string): void {
  if (key.trim()) {
    localStorage.setItem(API_KEY_STORAGE, key.trim())
  } else {
    localStorage.removeItem(API_KEY_STORAGE)
  }
}

function buildHeaders(extra?: Record<string, string>): HeadersInit {
  const headers: Record<string, string> = { ...(extra || {}) }
  const apiKey = getStoredApiKey()
  if (apiKey) {
    headers['Authorization'] = `Bearer ${apiKey}`
  }
  return headers
}

async function handleJsonResponse<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`
    try {
      const payload = await resp.json()
      msg = payload?.error?.message || payload?.detail?.error?.message || payload?.detail || msg
    } catch {
      const text = await resp.text().catch(() => '')
      if (text) msg = text
    }
    throw new Error(msg)
  }
  if (resp.status === 204) {
    return undefined as T
  }
  return (await resp.json()) as T
}

export async function fetchSystemInfo(): Promise<SystemInfo> {
  const resp = await fetch('/v1/system/info', { headers: buildHeaders() })
  return handleJsonResponse<SystemInfo>(resp)
}

export async function fetchVoices(): Promise<VoiceListResponse> {
  const resp = await fetch('/v1/voices', { headers: buildHeaders() })
  return handleJsonResponse<VoiceListResponse>(resp)
}

export async function createVoice(formData: FormData): Promise<VoiceInfo> {
  const resp = await fetch('/v1/voices', {
    method: 'POST',
    headers: buildHeaders(),
    body: formData,
  })
  return handleJsonResponse<VoiceInfo>(resp)
}

export async function updateVoice(
  voiceId: string,
  payload: {
    name?: string
    description?: string
    language?: string
    ref_text?: string
    clip_start?: number
    clip_end?: number
  },
): Promise<VoiceInfo> {
  const resp = await fetch(`/v1/voices/${encodeURIComponent(voiceId)}`, {
    method: 'PATCH',
    headers: buildHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(payload),
  })
  return handleJsonResponse<VoiceInfo>(resp)
}

export async function deleteVoice(voiceId: string): Promise<void> {
  const resp = await fetch(`/v1/voices/${encodeURIComponent(voiceId)}`, {
    method: 'DELETE',
    headers: buildHeaders(),
  })
  return handleJsonResponse<void>(resp)
}

export async function enhanceVoice(voiceId: string): Promise<{ voice: VoiceInfo; backend: string }> {
  const resp = await fetch(`/v1/voices/${encodeURIComponent(voiceId)}/enhance`, {
    method: 'POST',
    headers: buildHeaders(),
  })
  const backend = resp.headers.get('X-Enhancer-Backend') || 'unknown'
  const voice = await handleJsonResponse<VoiceInfo>(resp)
  return { voice, backend }
}

export async function fetchVoiceSampleBlobUrl(
  voiceId: string,
  kind: 'clip' | 'original' = 'clip',
): Promise<string> {
  const resp = await fetch(
    `/v1/voices/${encodeURIComponent(voiceId)}/sample?kind=${kind}`,
    { headers: buildHeaders() },
  )
  if (!resp.ok) {
    throw new Error(`无法加载参考音频 (HTTP ${resp.status})`)
  }
  const blob = await resp.blob()
  return URL.createObjectURL(blob)
}

export async function fetchModels(): Promise<ModelListResponse> {
  const resp = await fetch('/v1/models', { headers: buildHeaders() })
  return handleJsonResponse<ModelListResponse>(resp)
}

export async function startModelDownload(payload: {
  repo_id: string
  source: 'mirror' | 'official' | 'custom'
  endpoint?: string
  hf_token?: string
  auto_load: boolean
}): Promise<DownloadTaskInfo> {
  const resp = await fetch('/v1/models/download', {
    method: 'POST',
    headers: buildHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(payload),
  })
  return handleJsonResponse<DownloadTaskInfo>(resp)
}

export async function fetchDownloadTasks(): Promise<DownloadTaskInfo[]> {
  const resp = await fetch('/v1/models/downloads', { headers: buildHeaders() })
  return handleJsonResponse<DownloadTaskInfo[]>(resp)
}

export async function loadModel(repoId: string): Promise<{ status: string; model: string }> {
  const resp = await fetch('/v1/models/load', {
    method: 'POST',
    headers: buildHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ repo_id: repoId }),
  })
  return handleJsonResponse(resp)
}

export async function unloadModel(): Promise<{ status: string }> {
  const resp = await fetch('/v1/models/unload', {
    method: 'POST',
    headers: buildHeaders(),
  })
  return handleJsonResponse(resp)
}

export interface SynthesizeOutput {
  blob: Blob
  audioUrl: string
  audioDuration: number
  generationTime: number
  rtf: number
}

export async function synthesizeSpeech(payload: {
  input: string
  voice: string
  language: string
  response_format: AudioFormat
  speed: number
  model?: string
  instructions?: string
}): Promise<SynthesizeOutput> {
  const body: Record<string, unknown> = {
    model: payload.model || 'Qwen/Qwen3-TTS-12Hz-0.6B-Base',
    input: payload.input,
    voice: payload.voice,
    response_format: payload.response_format,
    speed: payload.speed,
    language: payload.language,
  }
  if (payload.instructions && payload.instructions.trim()) {
    body.instructions = payload.instructions.trim()
  }
  const resp = await fetch('/v1/audio/speech', {
    method: 'POST',
    headers: buildHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(body),
  })
  if (!resp.ok) {
    await handleJsonResponse(resp)
  }
  const blob = await resp.blob()
  const audioUrl = URL.createObjectURL(blob)
  return {
    blob,
    audioUrl,
    audioDuration: parseFloat(resp.headers.get('X-Audio-Duration') || '0'),
    generationTime: parseFloat(resp.headers.get('X-Generation-Time') || '0'),
    rtf: parseFloat(resp.headers.get('X-RTF') || '0'),
  }
}
