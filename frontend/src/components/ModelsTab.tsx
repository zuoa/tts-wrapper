import React, { useEffect, useState } from 'react'
import {
  CheckCircle2,
  Download,
  Globe,
  HardDrive,
  Loader2,
  Play,
  PowerOff,
  Server,
  XCircle,
} from 'lucide-react'
import type { DownloadTaskInfo, ModelListResponse } from '../types'
import {
  fetchDownloadTasks,
  loadModel,
  startModelDownload,
  unloadModel,
} from '../lib/api'

interface ModelsTabProps {
  modelsData: ModelListResponse | null
  onModelsChanged: () => void
}

function formatBytes(bytes: number): string {
  if (!bytes) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  let val = bytes
  let idx = 0
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024
    idx++
  }
  return `${val.toFixed(idx >= 2 ? 2 : 0)} ${units[idx]}`
}

export const ModelsTab: React.FC<ModelsTabProps> = ({ modelsData, onModelsChanged }) => {
  const [source, setSource] = useState<'mirror' | 'official' | 'custom'>('mirror')
  const [customEndpoint, setCustomEndpoint] = useState('https://hf-mirror.com')
  const [hfToken, setHfToken] = useState('')
  const [customRepoId, setCustomRepoId] = useState('Qwen/Qwen3-TTS-12Hz-0.6B-Base')
  const [autoLoad, setAutoLoad] = useState(true)

  const [tasks, setTasks] = useState<DownloadTaskInfo[]>([])
  const [busyModel, setBusyModel] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const refreshTasks = async () => {
    try {
      const list = await fetchDownloadTasks()
      setTasks(list)
      return list
    } catch {
      return []
    }
  }

  useEffect(() => {
    refreshTasks()
  }, [])

  // Poll active download tasks every 1.5s
  useEffect(() => {
    const hasActive = tasks.some(
      (t) => t.status === 'pending' || t.status === 'downloading' || t.status === 'loading',
    )
    if (!hasActive) return
    const timer = window.setInterval(async () => {
      const updated = await refreshTasks()
      const stillActive = updated.some(
        (t) => t.status === 'pending' || t.status === 'downloading' || t.status === 'loading',
      )
      if (!stillActive) {
        onModelsChanged()
      }
    }, 1500)
    return () => clearInterval(timer)
  }, [tasks, onModelsChanged])

  const handleDownload = async (repoId: string) => {
    setError(null)
    try {
      const task = await startModelDownload({
        repo_id: repoId.trim(),
        source,
        endpoint: source === 'custom' ? customEndpoint.trim() : undefined,
        hf_token: hfToken.trim() || undefined,
        auto_load: autoLoad,
      })
      setTasks((prev) => [task, ...prev.filter((t) => t.task_id !== task.task_id)])
    } catch (err) {
      setError(err instanceof Error ? err.message : '启动下载失败')
    }
  }

  const handleLoad = async (repoId: string) => {
    setError(null)
    setBusyModel(repoId)
    try {
      await loadModel(repoId)
      onModelsChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : '加载模型失败')
    } finally {
      setBusyModel(null)
    }
  }

  const handleUnload = async () => {
    setError(null)
    setBusyModel('__unload__')
    try {
      await unloadModel()
      onModelsChanged()
    } catch (err) {
      setError(err instanceof Error ? err.message : '卸载模型失败')
    } finally {
      setBusyModel(null)
    }
  }

  return (
    <div className="space-y-6">
      {/* Mirror Source Configuration */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold text-white">
              <Globe className="h-4 w-4 text-cyan-400" />
              Hugging Face 模型下载源配置
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              支持切换 Hugging Face 官方站或中国镜像站（hf-mirror.com），默认模型为千问 3 TTS 0.6B。
            </p>
          </div>
          {modelsData?.active_model && (
            <button
              onClick={handleUnload}
              disabled={busyModel === '__unload__'}
              className="flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-amber-500/40 hover:text-amber-300"
            >
              <PowerOff className="h-3.5 w-3.5" />
              卸载当前模型（释放显存）
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <button
            type="button"
            onClick={() => setSource('mirror')}
            className={`rounded-xl border p-3.5 text-left transition ${
              source === 'mirror'
                ? 'border-indigo-500 bg-indigo-500/10'
                : 'border-slate-800 bg-slate-950/60 hover:border-slate-700'
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold text-white">中国镜像站 (推荐)</span>
              <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300">
                国内高速
              </span>
            </div>
            <p className="mt-1 font-mono text-xs text-slate-400">https://hf-mirror.com</p>
          </button>

          <button
            type="button"
            onClick={() => setSource('official')}
            className={`rounded-xl border p-3.5 text-left transition ${
              source === 'official'
                ? 'border-indigo-500 bg-indigo-500/10'
                : 'border-slate-800 bg-slate-950/60 hover:border-slate-700'
            }`}
          >
            <div className="text-sm font-semibold text-white">Hugging Face 官方</div>
            <p className="mt-1 font-mono text-xs text-slate-400">https://huggingface.co</p>
          </button>

          <button
            type="button"
            onClick={() => setSource('custom')}
            className={`rounded-xl border p-3.5 text-left transition ${
              source === 'custom'
                ? 'border-indigo-500 bg-indigo-500/10'
                : 'border-slate-800 bg-slate-950/60 hover:border-slate-700'
            }`}
          >
            <div className="text-sm font-semibold text-white">自定义镜像地址</div>
            <p className="mt-1 text-xs text-slate-400">内网代理或私有 Hub</p>
          </button>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
          {source === 'custom' && (
            <input
              type="url"
              value={customEndpoint}
              onChange={(e) => setCustomEndpoint(e.target.value)}
              placeholder="https://your-hf-mirror.example.com"
              className="rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs text-white"
            />
          )}
          <input
            type="password"
            value={hfToken}
            onChange={(e) => setHfToken(e.target.value)}
            placeholder="可选：HF_TOKEN（访问私有或受限仓库时填写）"
            className="rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs text-white placeholder-slate-500"
          />
          <label className="flex items-center gap-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={autoLoad}
              onChange={(e) => setAutoLoad(e.target.checked)}
              className="h-4 w-4 accent-indigo-500"
            />
            下载完成后自动加载为当前推理模型
          </label>
        </div>

        {error && (
          <div className="mt-4 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200">
            {error}
          </div>
        )}
      </div>

      {/* Preset & Local Models */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {(modelsData?.data || []).map((m) => (
          <div
            key={m.id}
            className={`flex flex-col justify-between rounded-2xl border p-5 transition ${
              m.loaded
                ? 'border-emerald-500/50 bg-emerald-500/5'
                : 'border-slate-800 bg-slate-900/70'
            }`}
          >
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-sm font-semibold text-white">{m.name}</h3>
                {m.engine && (
                  <span className="rounded-full bg-slate-800 px-2 py-0.5 font-mono text-[10px] font-medium text-cyan-300 ring-1 ring-slate-700">
                    {m.engine}
                  </span>
                )}
                {m.recommended && (
                  <span className="rounded-full bg-indigo-500/20 px-2 py-0.5 text-[10px] font-medium text-indigo-300">
                    默认推荐
                  </span>
                )}
                {m.loaded && (
                  <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                    运行中
                  </span>
                )}
              </div>
              <p className="mt-1 font-mono text-xs text-indigo-300">{m.id}</p>
              <p className="mt-2 text-xs leading-relaxed text-slate-400">{m.description}</p>
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-3.5">
              <div className="flex items-center gap-2 text-xs text-slate-400">
                <HardDrive className="h-3.5 w-3.5" />
                {m.downloaded ? (
                  <span className="text-emerald-400">
                    已下载{m.disk_size_mb ? ` (${m.disk_size_mb} MB)` : ''}
                  </span>
                ) : (
                  <span>未下载 {m.size ? `· 约 ${m.size}` : ''}</span>
                )}
              </div>

              <div className="flex items-center gap-2">
                {m.downloaded && !m.loaded && (
                  <button
                    type="button"
                    disabled={busyModel === m.id}
                    onClick={() => handleLoad(m.id)}
                    className="flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
                  >
                    {busyModel === m.id ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Play className="h-3.5 w-3.5 fill-current" />
                    )}
                    加载模型
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => handleDownload(m.id)}
                  className="flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
                >
                  <Download className="h-3.5 w-3.5" />
                  {m.downloaded ? '重新拉取/校验' : '立即下载'}
                </button>
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Custom Repo Download */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
        <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
          <Server className="h-4 w-4 text-slate-400" />
          下载自定义 Hugging Face 模型仓库
        </h3>
        <div className="flex flex-col gap-2 sm:flex-row">
          <input
            type="text"
            value={customRepoId}
            onChange={(e) => setCustomRepoId(e.target.value)}
            placeholder="例如：Qwen/Qwen3-TTS-12Hz-0.6B-Base"
            className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 font-mono text-xs text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
          />
          <button
            type="button"
            onClick={() => handleDownload(customRepoId)}
            disabled={!customRepoId.trim()}
            className="flex items-center justify-center gap-1.5 rounded-xl bg-slate-800 px-5 py-2.5 text-xs font-semibold text-white ring-1 ring-slate-700 transition hover:bg-indigo-600 hover:ring-indigo-500 disabled:opacity-50"
          >
            <Download className="h-3.5 w-3.5" />
            开始下载
          </button>
        </div>
      </div>

      {/* Active & Recent Download Tasks */}
      {tasks.length > 0 && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h3 className="mb-3 text-sm font-semibold text-white">下载任务进度</h3>
          <div className="space-y-3">
            {tasks.slice(0, 6).map((t) => (
              <div
                key={t.task_id}
                className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex items-center gap-2">
                    {t.status === 'completed' ? (
                      <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                    ) : t.status === 'failed' ? (
                      <XCircle className="h-4 w-4 text-rose-400" />
                    ) : (
                      <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
                    )}
                    <span className="font-mono font-medium text-white">{t.repo_id}</span>
                    <span className="text-slate-500">via {t.endpoint}</span>
                  </div>
                  <span className="font-mono text-indigo-300">{t.progress.toFixed(1)}%</span>
                </div>

                <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full transition-all duration-300 ${
                      t.status === 'failed'
                        ? 'bg-rose-500'
                        : t.status === 'completed'
                          ? 'bg-emerald-500'
                          : 'bg-gradient-to-r from-indigo-500 to-cyan-500'
                    }`}
                    style={{ width: `${Math.max(2, t.progress)}%` }}
                  />
                </div>

                <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                  <span className="truncate">{t.error || t.message}</span>
                  {t.total_bytes > 0 && (
                    <span className="font-mono">
                      {formatBytes(t.downloaded_bytes)} / {formatBytes(t.total_bytes)}
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
