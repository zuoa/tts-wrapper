import React, { useRef, useState } from 'react'
import {
  Check,
  Copy,
  Edit3,
  Loader2,
  Mic,
  Play,
  Scissors,
  Sparkles,
  Square,
  Trash2,
  UploadCloud,
  Volume2,
  Wand2,
} from 'lucide-react'
import type { SystemInfo, VoiceInfo } from '../types'
import {
  createVoice,
  deleteVoice,
  enhanceVoice,
  fetchVoiceSampleBlobUrl,
  updateVoice,
} from '../lib/api'

interface VoicesTabProps {
  systemInfo: SystemInfo | null
  voices: VoiceInfo[]
  onVoicesChanged: () => void
  onTestVoice: (voiceId: string) => void
}

export const VoicesTab: React.FC<VoicesTabProps> = ({
  systemInfo,
  voices,
  onVoicesChanged,
  onTestVoice,
}) => {
  const [file, setFile] = useState<File | null>(null)
  const [fileDuration, setFileDuration] = useState<number | null>(null)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [language, setLanguage] = useState('Chinese')
  const [refText, setRefText] = useState('')
  const [autoClip, setAutoClip] = useState(true)
  const [targetClipSeconds, setTargetClipSeconds] = useState(12)
  const [showManualRange, setShowManualRange] = useState(false)
  const [clipStart, setClipStart] = useState('')
  const [clipEnd, setClipEnd] = useState('')
  const [autoTranscribe, setAutoTranscribe] = useState(false)
  const [denoise, setDenoise] = useState(true)
  const [enhancingId, setEnhancingId] = useState<string | null>(null)

  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [successMsg, setSuccessMsg] = useState<string | null>(null)

  // Microphone recording state
  const [recording, setRecording] = useState(false)
  const [recordSeconds, setRecordSeconds] = useState(0)
  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const recordTimerRef = useRef<number | null>(null)
  const chunksRef = useRef<Blob[]>([])

  // Voice list playback & inline editing
  const [playingId, setPlayingId] = useState<string | null>(null)
  const [audioPreviewUrl, setAudioPreviewUrl] = useState<string | null>(null)
  const [copiedId, setCopiedId] = useState<string | null>(null)
  const [editingVoice, setEditingVoice] = useState<VoiceInfo | null>(null)
  const [editRefText, setEditRefText] = useState('')
  const [editName, setEditName] = useState('')
  const [savingEdit, setSavingEdit] = useState(false)

  const minSec = systemInfo?.min_audio_seconds ?? 3
  const maxSec = systemInfo?.max_audio_seconds ?? 65
  const asrAvailable = systemInfo && systemInfo.asr_backend !== 'none'

  const inspectAudioDuration = (audioFile: File) => {
    const url = URL.createObjectURL(audioFile)
    const el = new Audio(url)
    el.onloadedmetadata = () => {
      if (Number.isFinite(el.duration)) {
        setFileDuration(el.duration)
      }
      URL.revokeObjectURL(url)
    }
    el.onerror = () => {
      setFileDuration(null)
      URL.revokeObjectURL(url)
    }
  }

  const handleFileChange = (selected: File | null) => {
    setFile(selected)
    setError(null)
    setSuccessMsg(null)
    if (selected) {
      inspectAudioDuration(selected)
      if (!name.trim()) {
        setName(selected.name.replace(/\.[^.]+$/, '').slice(0, 40))
      }
    } else {
      setFileDuration(null)
    }
  }

  const startRecording = async () => {
    setError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const recorder = new MediaRecorder(stream)
      chunksRef.current = []
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data)
      }
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop())
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || 'audio/webm' })
        const ext = recorder.mimeType.includes('ogg') ? 'ogg' : 'webm'
        const recordedFile = new File([blob], `recording_${Date.now()}.${ext}`, {
          type: blob.type,
        })
        handleFileChange(recordedFile)
      }
      mediaRecorderRef.current = recorder
      recorder.start()
      setRecording(true)
      setRecordSeconds(0)
      recordTimerRef.current = window.setInterval(() => {
        setRecordSeconds((s) => {
          if (s + 1 >= 60) {
            stopRecording()
            return 60
          }
          return s + 1
        })
      }, 1000)
    } catch {
      setError('无法访问麦克风，请检查浏览器权限或改用上传音频文件。')
    }
  }

  const stopRecording = () => {
    if (recordTimerRef.current) {
      clearInterval(recordTimerRef.current)
      recordTimerRef.current = null
    }
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop()
    }
    setRecording(false)
  }

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!file) {
      setError('请先上传或录制一段参考语音。')
      return
    }
    if (!name.trim()) {
      setError('请输入音色名称。')
      return
    }

    setError(null)
    setSuccessMsg(null)
    setSubmitting(true)

    try {
      const fd = new FormData()
      fd.append('file', file)
      fd.append('name', name.trim())
      fd.append('description', description.trim())
      fd.append('language', language)
      fd.append('ref_text', refText.trim())
      fd.append('auto_clip', String(autoClip))
      fd.append('target_clip_seconds', String(targetClipSeconds))
      fd.append('auto_transcribe', String(autoTranscribe))
      fd.append('denoise', String(denoise))

      if (showManualRange) {
        if (clipStart.trim() !== '') fd.append('clip_start', clipStart.trim())
        if (clipEnd.trim() !== '') fd.append('clip_end', clipEnd.trim())
      }

      const created = await createVoice(fd)
      setSuccessMsg(
        `音色「${created.name}」制作成功！已提取 ${created.clip_start.toFixed(1)}s–${created.clip_end.toFixed(1)}s（${created.clip_duration.toFixed(1)}s）作为参考音频。`,
      )
      setFile(null)
      setFileDuration(null)
      setName('')
      setDescription('')
      setRefText('')
      setClipStart('')
      setClipEnd('')
      onVoicesChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : '音色制作失败')
    } finally {
      setSubmitting(false)
    }
  }

  const handlePlaySample = async (voiceId: string, kind: 'clip' | 'original') => {
    const key = `${voiceId}:${kind}`
    if (playingId === key) {
      setPlayingId(null)
      setAudioPreviewUrl(null)
      return
    }
    try {
      if (audioPreviewUrl) URL.revokeObjectURL(audioPreviewUrl)
      const url = await fetchVoiceSampleBlobUrl(voiceId, kind)
      setAudioPreviewUrl(url)
      setPlayingId(key)
    } catch (err) {
      setError(err instanceof Error ? err.message : '无法加载音频样本')
    }
  }

  const handleDelete = async (voice: VoiceInfo) => {
    if (!window.confirm(`确定要删除音色「${voice.name}」吗？该操作不可恢复。`)) return
    try {
      await deleteVoice(voice.id)
      onVoicesChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : '删除失败')
    }
  }

  const handleEnhance = async (voice: VoiceInfo) => {
    setError(null)
    setSuccessMsg(null)
    setEnhancingId(voice.id)
    try {
      const { backend } = await enhanceVoice(voice.id)
      setSuccessMsg(
        `音色「${voice.name}」人声降噪净化完成（引擎：${backend}），可点击试听截取片段或直接测试合成。`,
      )
      onVoicesChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : '人声降噪净化失败')
    } finally {
      setEnhancingId(null)
    }
  }

  const handleSaveEdit = async () => {
    if (!editingVoice) return
    setSavingEdit(true)
    try {
      await updateVoice(editingVoice.id, {
        name: editName.trim() || editingVoice.name,
        ref_text: editRefText,
      })
      setEditingVoice(null)
      onVoicesChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : '更新失败')
    } finally {
      setSavingEdit(false)
    }
  }

  const copyVoiceId = (id: string) => {
    navigator.clipboard.writeText(id)
    setCopiedId(id)
    setTimeout(() => setCopiedId(null), 1500)
  }

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left: Create Voice Form */}
      <form
        onSubmit={handleCreate}
        className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/70 p-6 lg:col-span-5"
      >
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold text-white">
            <Wand2 className="h-4 w-4 text-cyan-400" />
            制作新音色
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            上传 {minSec}–{Math.floor(maxSec)} 秒（如 1 分钟）清晰人声，系统将自动标准化并智能截取最佳参考片段。
          </p>
        </div>

        {/* Upload or Record Area */}
        <div className="space-y-2">
          <label className="block cursor-pointer rounded-xl border-2 border-dashed border-slate-700 bg-slate-950/60 p-5 text-center transition hover:border-indigo-500/70 hover:bg-slate-950">
            <input
              type="file"
              accept="audio/*,.wav,.mp3,.m4a,.flac,.ogg,.webm"
              className="hidden"
              onChange={(e) => handleFileChange(e.target.files?.[0] || null)}
            />
            <UploadCloud className="mx-auto mb-2 h-7 w-7 text-indigo-400" />
            {file ? (
              <div>
                <p className="truncate text-sm font-medium text-white">{file.name}</p>
                <p className="mt-0.5 text-xs text-cyan-300">
                  {(file.size / 1024 / 1024).toFixed(2)} MB
                  {fileDuration !== null ? ` · 时长 ${fileDuration.toFixed(1)} 秒` : ''}
                </p>
              </div>
            ) : (
              <div>
                <p className="text-sm font-medium text-slate-200">点击或拖拽音频文件到此处</p>
                <p className="mt-1 text-xs text-slate-500">
                  支持 WAV / MP3 / M4A / FLAC / OGG / WebM（建议 10~60 秒清晰无背景音）
                </p>
              </div>
            )}
          </label>

          {/* Mic Recorder */}
          <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950/70 px-3.5 py-2.5">
            <span className="text-xs text-slate-400">
              {recording ? (
                <span className="flex items-center gap-1.5 text-rose-400">
                  <span className="h-2 w-2 animate-pulse rounded-full bg-rose-500" />
                  正在录音... {recordSeconds}s / 60s
                </span>
              ) : (
                '也可以直接用麦克风录制（最长 60s）'
              )}
            </span>
            {recording ? (
              <button
                type="button"
                onClick={stopRecording}
                className="flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-500"
              >
                <Square className="h-3 w-3 fill-current" /> 停止录音
              </button>
            ) : (
              <button
                type="button"
                onClick={startRecording}
                className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
              >
                <Mic className="h-3.5 w-3.5 text-rose-400" /> 开始录音
              </button>
            )}
          </div>
        </div>

        {/* Name & Language */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-300">音色名称 *</label>
            <input
              type="text"
              required
              maxLength={80}
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="例如：女声客服 / 主播阿明"
              className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
            />
          </div>
          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-300">默认语种</label>
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
            >
              {(systemInfo?.supported_languages || ['Auto', 'Chinese', 'English', 'Japanese']).map(
                (l) => (
                  <option key={l} value={l}>
                    {l}
                  </option>
                ),
              )}
            </select>
          </div>
        </div>

        <div className="space-y-1">
          <label className="text-xs font-medium text-slate-300">备注描述（可选）</label>
          <input
            type="text"
            maxLength={500}
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="例如：沉稳男声，适合新闻播报"
            className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
          />
        </div>

        {/* Reference Text */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <label className="text-xs font-medium text-slate-300">参考音频文本（推荐填写）</label>
            <span className="text-[11px] text-slate-500">留空则启用 X-Vector 模式</span>
          </div>
          <textarea
            rows={2}
            value={refText}
            onChange={(e) => setRefText(e.target.value)}
            placeholder="填写参考片段中说的话可显著提升 Qwen3-TTS 音色还原度与韵律；长音频自动裁剪后可试听再补充编辑。"
            className="w-full rounded-xl border border-slate-700 bg-slate-950 p-2.5 text-xs leading-relaxed text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
          />
          {asrAvailable && (
            <label className="flex items-center gap-2 text-xs text-cyan-300">
              <input
                type="checkbox"
                checked={autoTranscribe}
                onChange={(e) => setAutoTranscribe(e.target.checked)}
                className="rounded border-slate-600 bg-slate-900 accent-cyan-500"
              />
              留空时自动调用 ASR ({systemInfo?.asr_backend}) 识别参考文本
            </label>
          )}
        </div>

        {/* Smart Clip Extraction Options */}
        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
          <div className="flex items-center justify-between">
            <label className="flex items-center gap-2 text-xs font-medium text-slate-200">
              <Scissors className="h-3.5 w-3.5 text-indigo-400" />
              长音频智能选取最佳参考片段
            </label>
            <input
              type="checkbox"
              checked={autoClip}
              onChange={(e) => setAutoClip(e.target.checked)}
              className="h-4 w-4 accent-indigo-500"
            />
          </div>

          {autoClip && !showManualRange && (
            <div className="space-y-1">
              <div className="flex justify-between text-[11px] text-slate-400">
                <span>目标截取时长（推荐 10–15s）</span>
                <span className="font-mono text-indigo-300">{targetClipSeconds}s</span>
              </div>
              <input
                type="range"
                min={5}
                max={20}
                step={1}
                value={targetClipSeconds}
                onChange={(e) => setTargetClipSeconds(parseInt(e.target.value, 10))}
                className="w-full accent-indigo-500"
              />
            </div>
          )}

          <div className="flex items-center justify-between border-t border-slate-800/80 pt-3">
            <div>
              <label className="flex items-center gap-2 text-xs font-medium text-slate-200">
                <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
                AI 人声降噪净化（推荐开启）
              </label>
              <p className="mt-0.5 text-[11px] text-slate-500">
                使用 ClearVoice 48kHz 去除背景底噪与混响，避免克隆出混浊背景音（首次处理约需 30–60s）
              </p>
            </div>
            <input
              type="checkbox"
              checked={denoise}
              onChange={(e) => setDenoise(e.target.checked)}
              className="h-4 w-4 shrink-0 accent-cyan-500"
            />
          </div>

          <button
            type="button"
            onClick={() => setShowManualRange((v) => !v)}
            className="text-[11px] text-indigo-400 hover:text-indigo-300"
          >
            {showManualRange ? '收起手动起止区间' : '高级：手动指定截取起止秒数'}
          </button>

          {showManualRange && (
            <div className="grid grid-cols-2 gap-2">
              <input
                type="number"
                step="0.5"
                min="0"
                placeholder="起始秒 (如 5.0)"
                value={clipStart}
                onChange={(e) => setClipStart(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
              />
              <input
                type="number"
                step="0.5"
                min="3"
                placeholder="结束秒 (如 17.0)"
                value={clipEnd}
                onChange={(e) => setClipEnd(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
              />
            </div>
          )}
        </div>

        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200">
            {error}
          </div>
        )}
        {successMsg && (
          <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-3.5 py-2.5 text-xs text-emerald-200">
            {successMsg}
          </div>
        )}

        <button
          type="submit"
          disabled={submitting || !file}
          className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {submitting ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              正在处理音频并创建音色...
            </>
          ) : (
            '制作并保存音色'
          )}
        </button>
      </form>

      {/* Right: Voice Library */}
      <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/70 p-6 lg:col-span-7">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-white">已制作音色库</h2>
            <p className="text-xs text-slate-400">
              共 {voices.length} 个音色 · 所有音色均可通过 API 的 <code className="text-indigo-300">voice</code> 参数直接调用
            </p>
          </div>
        </div>

        {voices.length === 0 ? (
          <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 py-16 text-center">
            <Volume2 className="mb-3 h-10 w-10 text-slate-700" />
            <p className="text-sm font-medium text-slate-300">音色库为空</p>
            <p className="mt-1 text-xs text-slate-500">
              在左侧上传一段 1 分钟以内的语音即可立即克隆音色
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {voices.map((v) => {
              const isPlayingClip = playingId === `${v.id}:clip`
              const isPlayingOrig = playingId === `${v.id}:original`
              return (
                <div
                  key={v.id}
                  className="rounded-xl border border-slate-800 bg-slate-950/75 p-4 transition hover:border-slate-700"
                >
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <h3 className="text-sm font-semibold text-white">{v.name}</h3>
                        <span
                          className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                            v.clone_mode === 'icl'
                              ? 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30'
                              : 'bg-slate-800 text-slate-300 ring-1 ring-slate-700'
                          }`}
                        >
                          {v.clone_mode === 'icl' ? 'ICL 高保真' : 'X-Vector'}
                        </span>
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                          {v.language}
                        </span>
                      </div>
                      {v.description && (
                        <p className="mt-1 text-xs text-slate-400">{v.description}</p>
                      )}
                      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-slate-500">
                        <button
                          type="button"
                          onClick={() => copyVoiceId(v.id)}
                          className="inline-flex items-center gap-1 font-mono text-indigo-300 hover:text-indigo-200"
                        >
                          {v.id}
                          {copiedId === v.id ? (
                            <Check className="h-3 w-3 text-emerald-400" />
                          ) : (
                            <Copy className="h-3 w-3" />
                          )}
                        </button>
                        <span>
                          参考片段: {v.clip_duration.toFixed(1)}s ({v.clip_start.toFixed(1)}s–
                          {v.clip_end.toFixed(1)}s) / 原长 {v.original_duration.toFixed(1)}s
                        </span>
                      </div>
                      {v.ref_text && (
                        <p className="mt-2 rounded-lg bg-slate-900 px-2.5 py-1.5 text-xs text-slate-300">
                          参考文本：{v.ref_text}
                        </p>
                      )}
                    </div>

                    <div className="flex shrink-0 items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => onTestVoice(v.id)}
                        className="flex items-center gap-1 rounded-lg bg-indigo-600/90 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
                      >
                        <Play className="h-3 w-3 fill-current" /> 去测试
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setEditingVoice(v)
                          setEditName(v.name)
                          setEditRefText(v.ref_text)
                        }}
                        className="rounded-lg border border-slate-700 bg-slate-800 p-1.5 text-slate-300 hover:text-white"
                        title="编辑名称 / 参考文本"
                      >
                        <Edit3 className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => handleDelete(v)}
                        className="rounded-lg border border-slate-700 bg-slate-800 p-1.5 text-slate-400 hover:border-rose-500/40 hover:text-rose-400"
                        title="删除音色"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>

                  {/* Audio Sample Preview Controls */}
                  <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-800/80 pt-3">
                    <button
                      type="button"
                      onClick={() => handlePlaySample(v.id, 'clip')}
                      className={`rounded-lg px-2.5 py-1 text-xs transition ${
                        isPlayingClip
                          ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40'
                          : 'bg-slate-900 text-slate-300 hover:bg-slate-800'
                      }`}
                    >
                      {isPlayingClip ? '收起参考片段' : '试听截取片段'}
                    </button>
                    <button
                      type="button"
                      onClick={() => handlePlaySample(v.id, 'original')}
                      className={`rounded-lg px-2.5 py-1 text-xs transition ${
                        isPlayingOrig
                          ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/40'
                          : 'bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                      }`}
                    >
                      {isPlayingOrig ? '收起原始音频' : '试听完整原音'}
                    </button>
                    <button
                      type="button"
                      disabled={enhancingId === v.id}
                      onClick={() => handleEnhance(v)}
                      className="flex items-center gap-1 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1 text-xs text-cyan-200 transition hover:bg-cyan-500/20 disabled:opacity-50"
                      title="使用 ClearVoice 48kHz 对参考片段进行人声去噪提纯"
                    >
                      {enhancingId === v.id ? (
                        <>
                          <Loader2 className="h-3 w-3 animate-spin" />
                          正在净化...
                        </>
                      ) : (
                        <>
                          <Sparkles className="h-3 w-3" />
                          一键人声净化
                        </>
                      )}
                    </button>
                  </div>

                  {(isPlayingClip || isPlayingOrig) && audioPreviewUrl && (
                    <div className="mt-2.5">
                      <audio controls autoPlay src={audioPreviewUrl} className="h-9 w-full" />
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        )}
      </div>

      {/* Inline Edit Modal */}
      {editingVoice && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <div className="w-full max-w-lg rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-2xl">
            <h3 className="mb-4 text-base font-semibold text-white">编辑音色信息</h3>
            <div className="space-y-4">
              <div>
                <label className="mb-1 block text-xs text-slate-400">音色名称</label>
                <input
                  type="text"
                  value={editName}
                  onChange={(e) => setEditName(e.target.value)}
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-slate-400">
                  参考片段文本（填写后自动切换为 ICL 高保真模式，留空则使用 X-Vector 模式）
                </label>
                <textarea
                  rows={3}
                  value={editRefText}
                  onChange={(e) => setEditRefText(e.target.value)}
                  className="w-full rounded-xl border border-slate-700 bg-slate-950 p-3 text-sm text-white"
                />
              </div>
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setEditingVoice(null)}
                  className="rounded-xl border border-slate-700 px-4 py-2 text-xs text-slate-300 hover:bg-slate-800"
                >
                  取消
                </button>
                <button
                  type="button"
                  disabled={savingEdit}
                  onClick={handleSaveEdit}
                  className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
                >
                  {savingEdit ? '保存中...' : '保存修改'}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
