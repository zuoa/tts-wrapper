export type AudioFormat = 'wav' | 'mp3' | 'flac' | 'ogg' | 'opus' | 'aac' | 'pcm'

export interface SystemInfo {
  version: string
  engine: string
  device: string
  cuda_available: boolean
  gpu_name: string | null
  active_model: string | null
  model_loaded: boolean
  default_model: string
  hf_endpoint: string
  asr_backend: string
  auth_enabled: boolean
  ffmpeg_available: boolean
  supported_languages: string[]
  supports_instruct?: boolean
  supported_inline_tags?: string[]
  supported_engines?: string[]
  min_audio_seconds: number
  max_audio_seconds: number
  target_clip_seconds: number
  voices_count: number
}

export interface VoiceInfo {
  id: string
  name: string
  description: string
  language: string
  ref_text: string
  clone_mode: 'icl' | 'x_vector'
  original_duration: number
  clip_duration: number
  clip_start: number
  clip_end: number
  sample_rate: number
  created_at: string
  updated_at: string
  sample_url: string
  original_url: string
}

export interface VoiceListResponse {
  object: string
  data: VoiceInfo[]
  total: number
}

export interface ModelInfo {
  id: string
  object: string
  name: string
  size: string
  description: string
  engine?: string
  recommended: boolean
  downloaded: boolean
  loaded: boolean
  local_path: string | null
  disk_size_mb: number | null
}

export interface ModelListResponse {
  object: string
  data: ModelInfo[]
  active_model: string | null
  default_model: string
  hf_endpoint: string
  mirrors: Record<string, string>
}

export interface DownloadTaskInfo {
  task_id: string
  repo_id: string
  endpoint: string
  status: 'pending' | 'downloading' | 'loading' | 'completed' | 'failed'
  progress: number
  downloaded_bytes: number
  total_bytes: number
  current_file: string
  message: string
  error: string | null
  local_path: string | null
  created_at: string
  updated_at: string
}

export interface SynthesisHistoryItem {
  id: string
  text: string
  voiceId: string
  voiceName: string
  language: string
  format: AudioFormat
  speed: number
  audioUrl: string
  audioDuration: number
  generationTime: number
  rtf: number
  createdAt: string
}

export type TabKey = 'playground' | 'voices' | 'models' | 'api'
