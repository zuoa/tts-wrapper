import React, { useState } from 'react'
import {
  AudioWaveform,
  BookOpen,
  Cpu,
  DownloadCloud,
  KeyRound,
  Mic2,
  PlayCircle,
  RefreshCw,
  X,
} from 'lucide-react'
import type { SystemInfo, TabKey } from '../types'
import { getStoredApiKey, setStoredApiKey } from '../lib/api'

interface HeaderProps {
  activeTab: TabKey
  onTabChange: (tab: TabKey) => void
  systemInfo: SystemInfo | null
  loading: boolean
  onRefresh: () => void
}

const NAV_ITEMS: { key: TabKey; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { key: 'playground', label: '发音测试', icon: PlayCircle },
  { key: 'voices', label: '音色工坊', icon: Mic2 },
  { key: 'models', label: '模型中心', icon: DownloadCloud },
  { key: 'api', label: 'API 接入', icon: BookOpen },
]

export const Header: React.FC<HeaderProps> = ({
  activeTab,
  onTabChange,
  systemInfo,
  loading,
  onRefresh,
}) => {
  const [keyModalOpen, setKeyModalOpen] = useState(false)
  const [apiKeyDraft, setApiKeyDraft] = useState(() => getStoredApiKey())

  const handleSaveKey = (e: React.FormEvent) => {
    e.preventDefault()
    setStoredApiKey(apiKeyDraft)
    setKeyModalOpen(false)
    onRefresh()
  }

  return (
    <>
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
          {/* Brand */}
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-500 shadow-lg shadow-indigo-500/20">
              <AudioWaveform className="h-5 w-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-semibold tracking-tight text-white">
                  Qwen3-TTS Studio
                </h1>
                <span className="rounded-full bg-indigo-500/15 px-2 py-0.5 text-[11px] font-medium text-indigo-300 ring-1 ring-inset ring-indigo-500/30">
                  v{systemInfo?.version || '0.1.0'}
                </span>
              </div>
              <p className="text-xs text-slate-400">
                开源语音克隆与合成服务 · Jetson Orin Ready
              </p>
            </div>
          </div>

          {/* Navigation */}
          <nav className="flex items-center gap-1 rounded-xl border border-slate-800 bg-slate-900/80 p-1">
            {NAV_ITEMS.map(({ key, label, icon: Icon }) => {
              const active = activeTab === key
              return (
                <button
                  key={key}
                  onClick={() => onTabChange(key)}
                  className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition-all ${
                    active
                      ? 'bg-indigo-600 text-white shadow-sm shadow-indigo-600/30'
                      : 'text-slate-400 hover:bg-slate-800/70 hover:text-slate-100'
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  <span>{label}</span>
                </button>
              )
            })}
          </nav>

          {/* Status & Actions */}
          <div className="flex items-center gap-2">
            {systemInfo && (
              <div
                onClick={() => onTabChange('models')}
                className="hidden cursor-pointer items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-1.5 text-xs transition hover:border-slate-700 lg:flex"
                title="点击前往模型中心"
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    systemInfo.model_loaded
                      ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.8)]'
                      : 'bg-amber-400'
                  }`}
                />
                <span className="max-w-[180px] truncate text-slate-200">
                  {systemInfo.active_model
                    ? systemInfo.active_model.split('/').pop()
                    : '未加载模型'}
                </span>
                <span className="flex items-center gap-1 rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                  <Cpu className="h-3 w-3" />
                  {systemInfo.engine} · {systemInfo.device}
                </span>
              </div>
            )}

            <button
              onClick={() => {
                setApiKeyDraft(getStoredApiKey())
                setKeyModalOpen(true)
              }}
              className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                getStoredApiKey()
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                  : 'border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-700 hover:text-white'
              }`}
              title="配置 Bearer API Key"
            >
              <KeyRound className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">API Key</span>
            </button>

            <button
              onClick={onRefresh}
              disabled={loading}
              className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-400 transition hover:border-slate-700 hover:text-white disabled:opacity-50"
              title="刷新状态"
            >
              <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </div>
      </header>

      {/* API Key Modal */}
      {keyModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-2xl">
            <div className="mb-4 flex items-center justify-between">
              <h3 className="text-base font-semibold text-white">配置 API Key</h3>
              <button
                onClick={() => setKeyModalOpen(false)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="mb-4 text-xs leading-relaxed text-slate-400">
              当服务端通过环境变量 <code className="text-indigo-300">TTS_API_KEYS</code>{' '}
              开启鉴权时，请在此输入 Bearer API Key。留空则不发送鉴权头。
            </p>
            <form onSubmit={handleSaveKey} className="space-y-4">
              <input
                type="password"
                value={apiKeyDraft}
                onChange={(e) => setApiKeyDraft(e.target.value)}
                placeholder="sk-... 或自定义 API Key"
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
              />
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setKeyModalOpen(false)}
                  className="rounded-xl border border-slate-700 px-4 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
                >
                  取消
                </button>
                <button
                  type="submit"
                  className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-500"
                >
                  保存并刷新
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </>
  )
}
