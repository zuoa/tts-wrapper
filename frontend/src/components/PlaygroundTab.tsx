import React, { useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  Clock,
  Download,
  Gauge,
  History,
  Loader2,
  Mic2,
  Play,
  Sparkles,
  Volume2,
} from 'lucide-react'
import type {
  AudioFormat,
  SynthesisHistoryItem,
  SystemInfo,
  TabKey,
  VoiceInfo,
} from '../types'
import { fetchVoiceSampleBlobUrl, synthesizeSpeech } from '../lib/api'

interface PlaygroundTabProps {
  systemInfo: SystemInfo | null
  voices: VoiceInfo[]
  selectedVoiceId: string
  onSelectVoice: (voiceId: string) => void
  onNavigate: (tab: TabKey) => void
}

const SAMPLE_PROMPTS = [
  {
    label: '中文播报',
    lang: 'Chinese',
    text: '你好！欢迎使用基于千问三零点六B构建的开源语音克隆服务，现在你听到的是实时合成的克隆音色。',
  },
  {
    label: 'English Demo',
    lang: 'English',
    text: 'Hello! Welcome to Qwen3-TTS voice cloning studio running cleanly on edge hardware.',
  },
  {
    label: '日本語テスト',
    lang: 'Japanese',
    text: 'こんにちは、Qwen3-TTS音声クローンサービスのテスト音声です。自然な発音を確認してください。',
  },
]

const INSTRUCT_PRESETS = [
  { label: '开心带笑', value: '用开心、带着轻笑的语气说这句话' },
  { label: '温柔低语', value: '用温柔、轻声耳语的语气说这句话' },
  { label: '严肃播报', value: '用沉稳、严肃的新闻播报语气说这句话' },
  { label: '激动兴奋', value: '用非常兴奋激动的语气说这句话' },
  { label: '四川话', value: '用四川话说这句话' },
  { label: '粤语', value: '请用广东话表达。' },
]

const INLINE_TAG_LABELS: Record<string, string> = {
  '[laughter]': '[laughter] 笑声',
  '[breath]': '[breath] 换气',
  '[sigh]': '[sigh] 叹气',
  '[cough]': '[cough] 咳嗽',
  '[quick_breath]': '[quick_breath] 吸气',
  '[lipsmack]': '[lipsmack] 咂嘴',
  '<laughter>...</laughter>': '<laughter>笑着说</laughter>',
  '<strong>...</strong>': '<strong>重音</strong>',
}

export const PlaygroundTab: React.FC<PlaygroundTabProps> = ({
  systemInfo,
  voices,
  selectedVoiceId,
  onSelectVoice,
  onNavigate,
}) => {
  const [text, setText] = useState(SAMPLE_PROMPTS[0].text)
  const [instruct, setInstruct] = useState('')
  const [language, setLanguage] = useState('Auto')
  const [format, setFormat] = useState<AudioFormat>('wav')
  const [speed, setSpeed] = useState(1.0)
  const [synthesizing, setSynthesizing] = useState(false)
  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [history, setHistory] = useState<SynthesisHistoryItem[]>([])
  const [activeAudio, setActiveAudio] = useState<SynthesisHistoryItem | null>(null)
  const [previewingVoice, setPreviewingVoice] = useState(false)
  const textareaRef = useRef<HTMLTextAreaElement | null>(null)

  useEffect(() => {
    if (!synthesizing) {
      setElapsedSeconds(0)
      return
    }
    const startedAt = Date.now()
    const timer = window.setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - startedAt) / 1000))
    }, 1000)
    return () => clearInterval(timer)
  }, [synthesizing])

  useEffect(() => {
    if (!selectedVoiceId && voices.length > 0) {
      onSelectVoice(voices[0].id)
    }
  }, [voices, selectedVoiceId, onSelectVoice])

  const selectedVoice = voices.find((v) => v.id === selectedVoiceId) || null
  const languages = systemInfo?.supported_languages || [
    'Auto',
    'Chinese',
    'English',
    'Japanese',
    'Korean',
    'German',
    'French',
    'Russian',
    'Portuguese',
    'Spanish',
    'Italian',
  ]

  const availableFormats: AudioFormat[] = systemInfo?.ffmpeg_available
    ? ['wav', 'mp3', 'flac', 'ogg', 'opus']
    : ['wav', 'flac', 'ogg']

  const supportsInstruct = Boolean(systemInfo?.supports_instruct)
  const inlineTags = systemInfo?.supported_inline_tags || []

  const insertInlineTag = (tag: string) => {
    const el = textareaRef.current
    const insertion =
      tag === '<laughter>...</laughter>'
        ? '<laughter>哈哈</laughter>'
        : tag === '<strong>...</strong>'
          ? '<strong>重点</strong>'
          : tag
    if (!el) {
      setText((prev) => `${prev}${insertion}`)
      return
    }
    const start = el.selectionStart ?? text.length
    const end = el.selectionEnd ?? text.length
    const selected = text.slice(start, end)
    let snippet = insertion
    if (selected && tag === '<laughter>...</laughter>') {
      snippet = `<laughter>${selected}</laughter>`
    } else if (selected && tag === '<strong>...</strong>') {
      snippet = `<strong>${selected}</strong>`
    }
    const next = text.slice(0, start) + snippet + text.slice(end)
    setText(next)
    window.requestAnimationFrame(() => {
      el.focus()
      const cursor = start + snippet.length
      el.setSelectionRange(cursor, cursor)
    })
  }

  const handleSynthesize = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!selectedVoice) {
      setError('请先选择一个音色，或前往「音色工坊」制作新音色。')
      return
    }
    if (!text.trim()) {
      setError('请输入需要合成的文本内容。')
      return
    }

    setError(null)
    setSynthesizing(true)
    try {
      const output = await synthesizeSpeech({
        input: text.trim(),
        voice: selectedVoice.id,
        language,
        response_format: format,
        speed,
        model: systemInfo?.active_model || systemInfo?.default_model,
        instructions: supportsInstruct ? instruct.trim() || undefined : undefined,
      })

      const item: SynthesisHistoryItem = {
        id: `${Date.now()}`,
        text: text.trim(),
        voiceId: selectedVoice.id,
        voiceName: selectedVoice.name,
        language,
        format,
        speed,
        audioUrl: output.audioUrl,
        audioDuration: output.audioDuration,
        generationTime: output.generationTime,
        rtf: output.rtf,
        createdAt: new Date().toLocaleTimeString(),
      }
      setActiveAudio(item)
      setHistory((prev) => [item, ...prev].slice(0, 15))
    } catch (err) {
      setError(err instanceof Error ? err.message : '语音合成失败')
    } finally {
      setSynthesizing(false)
    }
  }

  const handlePreviewVoiceClip = async () => {
    if (!selectedVoice) return
    setPreviewingVoice(true)
    try {
      const url = await fetchVoiceSampleBlobUrl(selectedVoice.id, 'clip')
      const audio = new Audio(url)
      audio.onended = () => URL.revokeObjectURL(url)
      await audio.play()
    } catch (err) {
      setError(err instanceof Error ? err.message : '无法播放参考音频')
    } finally {
      setPreviewingVoice(false)
    }
  }

  return (
    <div className="space-y-6">
      {/* Readiness banners */}
      {systemInfo && !systemInfo.model_loaded && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
          <div className="flex items-center gap-2.5">
            <AlertCircle className="h-5 w-5 shrink-0 text-amber-400" />
            <span>
              当前尚未加载 TTS 模型（默认推荐 <strong>{systemInfo.default_model}</strong>），请先下载并加载模型后再测试发音。
            </span>
          </div>
          <button
            onClick={() => onNavigate('models')}
            className="rounded-xl bg-amber-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-amber-400"
          >
            前往模型中心
          </button>
        </div>
      )}

      {voices.length === 0 && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-indigo-500/30 bg-indigo-500/10 px-4 py-3 text-sm text-indigo-200">
          <div className="flex items-center gap-2.5">
            <Mic2 className="h-5 w-5 shrink-0 text-indigo-400" />
            <span>
              还没有制作任何音色。上传一段 3~60 秒的语音，即可快速克隆专属音色。
            </span>
          </div>
          <button
            onClick={() => onNavigate('voices')}
            className="rounded-xl bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-500"
          >
            立即制作音色
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Synthesis Form */}
        <form
          onSubmit={handleSynthesize}
          className="space-y-5 rounded-2xl border border-slate-800 bg-slate-900/70 p-6 lg:col-span-7"
        >
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-base font-semibold text-white">
              <Sparkles className="h-4 w-4 text-indigo-400" />
              发音测试工作台
            </h2>
            <div className="flex items-center gap-1.5">
              {SAMPLE_PROMPTS.map((sample) => (
                <button
                  key={sample.label}
                  type="button"
                  onClick={() => {
                    setText(sample.text)
                    setLanguage(sample.lang)
                  }}
                  className="rounded-lg border border-slate-700/80 bg-slate-800/70 px-2.5 py-1 text-xs text-slate-300 transition hover:border-indigo-500/50 hover:text-white"
                >
                  {sample.label}
                </button>
              ))}
            </div>
          </div>

          {/* Voice Selector */}
          <div className="space-y-2">
            <label className="text-xs font-medium text-slate-300">选择音色</label>
            <div className="flex gap-2">
              <select
                value={selectedVoiceId}
                onChange={(e) => onSelectVoice(e.target.value)}
                className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
              >
                {voices.length === 0 ? (
                  <option value="">-- 暂无音色，请先去音色工坊创建 --</option>
                ) : (
                  voices.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name} ({v.clone_mode === 'icl' ? 'ICL高保真' : 'X-Vector'} ·{' '}
                      {v.clip_duration.toFixed(1)}s)
                    </option>
                  ))
                )}
              </select>
              <button
                type="button"
                disabled={!selectedVoice || previewingVoice}
                onClick={handlePreviewVoiceClip}
                className="flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-slate-600 hover:bg-slate-700 disabled:opacity-40"
                title="试听该音色的参考语音片段"
              >
                <Volume2 className="h-4 w-4 text-cyan-400" />
                试听原声
              </button>
            </div>
            {selectedVoice && (
              <p className="text-xs text-slate-400">
                Voice ID: <code className="font-mono text-indigo-300">{selectedVoice.id}</code>
                {selectedVoice.ref_text ? (
                  <span className="ml-2 text-emerald-400">· 已配置参考文本 (ICL 最佳效果)</span>
                ) : (
                  <span className="ml-2 text-slate-400">· X-Vector 免文本模式</span>
                )}
              </p>
            )}
          </div>

          {/* Input Text */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <label className="text-xs font-medium text-slate-300">合成文本</label>
              <span className="text-xs text-slate-500">{text.length} / 5000 字</span>
            </div>
            {inlineTags.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[11px] text-slate-400">快捷情绪标签：</span>
                {inlineTags.map((tag) => (
                  <button
                    key={tag}
                    type="button"
                    onClick={() => insertInlineTag(tag)}
                    className="rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[11px] text-cyan-200 transition hover:bg-cyan-500/20"
                  >
                    {INLINE_TAG_LABELS[tag] || tag}
                  </button>
                ))}
              </div>
            )}
            <textarea
              ref={textareaRef}
              rows={6}
              maxLength={5000}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="在这里输入要让克隆音色朗读的文字（支持中、英、日、韩等 10 种语言）..."
              className="w-full resize-y rounded-xl border border-slate-700 bg-slate-950 p-3.5 text-sm leading-relaxed text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            />
          </div>

          {/* Optional Natural Language Instruct (CosyVoice 2/3) */}
          {supportsInstruct && (
            <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label className="text-xs font-medium text-slate-200">
                  情绪 / 风格指令（可选，Instruct2）
                </label>
                <div className="flex flex-wrap gap-1">
                  {INSTRUCT_PRESETS.map((preset) => (
                    <button
                      key={preset.label}
                      type="button"
                      onClick={() => setInstruct(preset.value)}
                      className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300 transition hover:border-indigo-500/60 hover:text-white"
                    >
                      {preset.label}
                    </button>
                  ))}
                  {instruct && (
                    <button
                      type="button"
                      onClick={() => setInstruct('')}
                      className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-400 hover:text-rose-300"
                    >
                      清空
                    </button>
                  )}
                </div>
              </div>
              <input
                type="text"
                maxLength={500}
                value={instruct}
                onChange={(e) => setInstruct(e.target.value)}
                placeholder="例如：用开心、带着轻笑的语气说这句话 / 用四川话说这句话（留空则按原音色正常合成）"
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
            </div>
          )}

          {/* Parameters Row */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-slate-300">目标语种</label>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
              >
                {languages.map((lang) => (
                  <option key={lang} value={lang}>
                    {lang === 'Auto' ? 'Auto (自动识别)' : lang}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <label className="text-xs font-medium text-slate-300">输出格式</label>
              <select
                value={format}
                onChange={(e) => setFormat(e.target.value as AudioFormat)}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm uppercase text-white focus:border-indigo-500 focus:outline-none"
              >
                {availableFormats.map((fmt) => (
                  <option key={fmt} value={fmt}>
                    {fmt.toUpperCase()}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <label className="font-medium text-slate-300">语速</label>
                <span className="font-mono text-indigo-300">{speed.toFixed(2)}x</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={2.0}
                step={0.05}
                value={speed}
                onChange={(e) => setSpeed(parseFloat(e.target.value))}
                className="mt-2 w-full accent-indigo-500"
              />
            </div>
          </div>

          {error && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={synthesizing || !selectedVoice}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-indigo-600 to-cyan-600 px-5 py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-600/20 transition hover:from-indigo-500 hover:to-cyan-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {synthesizing ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                正在合成语音... ({elapsedSeconds}s)
              </>
            ) : (
              <>
                <Play className="h-4 w-4 fill-current" />
                生成克隆语音
              </>
            )}
          </button>
          {synthesizing && (
            <p className="text-center text-xs text-slate-400">
              正在推理中（首次运行会预热推理图，耗时略长）；切换顶部页面不会中断当前合成。
            </p>
          )}
        </form>

        {/* Right: Audio Output & History */}
        <div className="space-y-5 lg:col-span-5">
          {/* Active Output Card */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
            <h3 className="mb-4 text-sm font-semibold text-white">合成结果</h3>
            {activeAudio ? (
              <div className="space-y-4">
                <div className="rounded-xl border border-indigo-500/30 bg-slate-950/90 p-4">
                  <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
                    <span className="font-medium text-indigo-300">{activeAudio.voiceName}</span>
                    <span className="uppercase">{activeAudio.format}</span>
                  </div>
                  <p className="mb-3 line-clamp-3 text-xs leading-relaxed text-slate-300">
                    “{activeAudio.text}”
                  </p>
                  <audio
                    key={activeAudio.id}
                    controls
                    autoPlay
                    src={activeAudio.audioUrl}
                    className="w-full"
                  />
                </div>

                {/* Metrics */}
                <div className="grid grid-cols-3 gap-2">
                  <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-2.5 text-center">
                    <div className="flex items-center justify-center gap-1 text-[11px] text-slate-400">
                      <Clock className="h-3 w-3" /> 音频时长
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold text-white">
                      {activeAudio.audioDuration.toFixed(2)}s
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-2.5 text-center">
                    <div className="flex items-center justify-center gap-1 text-[11px] text-slate-400">
                      <Sparkles className="h-3 w-3" /> 推理耗时
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold text-cyan-300">
                      {activeAudio.generationTime.toFixed(2)}s
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-2.5 text-center">
                    <div className="flex items-center justify-center gap-1 text-[11px] text-slate-400">
                      <Gauge className="h-3 w-3" /> RTF
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold text-emerald-300">
                      {activeAudio.rtf.toFixed(2)}x
                    </div>
                  </div>
                </div>

                <a
                  href={activeAudio.audioUrl}
                  download={`tts_${activeAudio.voiceName}_${activeAudio.id}.${activeAudio.format}`}
                  className="flex w-full items-center justify-center gap-2 rounded-xl border border-slate-700 bg-slate-800 py-2.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
                >
                  <Download className="h-4 w-4" />
                  下载音频文件 (.{activeAudio.format})
                </a>
              </div>
            ) : (
              <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 py-12 text-center">
                <Volume2 className="mb-2 h-8 w-8 text-slate-600" />
                <p className="text-xs text-slate-400">选择音色并输入文本后，合成音频将在此播放</p>
              </div>
            )}
          </div>

          {/* Session History */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="flex items-center gap-1.5 text-sm font-semibold text-white">
                <History className="h-4 w-4 text-slate-400" />
                本次测试记录
              </h3>
              <span className="text-xs text-slate-500">{history.length} 条</span>
            </div>
            {history.length === 0 ? (
              <p className="py-4 text-center text-xs text-slate-500">暂无合成历史</p>
            ) : (
              <div className="max-h-64 space-y-2 overflow-y-auto pr-1">
                {history.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setActiveAudio(item)}
                    className={`w-full rounded-xl border p-3 text-left transition ${
                      activeAudio?.id === item.id
                        ? 'border-indigo-500/50 bg-indigo-500/10'
                        : 'border-slate-800 bg-slate-950/60 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between text-[11px] text-slate-400">
                      <span className="font-medium text-slate-200">{item.voiceName}</span>
                      <span>
                        {item.audioDuration.toFixed(1)}s · {item.createdAt}
                      </span>
                    </div>
                    <p className="mt-1 truncate text-xs text-slate-400">{item.text}</p>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
