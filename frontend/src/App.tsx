import React, { useCallback, useEffect, useState } from 'react'
import { AlertTriangle } from 'lucide-react'
import type { ModelListResponse, SystemInfo, TabKey, VoiceInfo } from './types'
import { fetchModels, fetchSystemInfo, fetchVoices } from './lib/api'
import { Header } from './components/Header'
import { PlaygroundTab } from './components/PlaygroundTab'
import { VoicesTab } from './components/VoicesTab'
import { ModelsTab } from './components/ModelsTab'
import { ApiDocsTab } from './components/ApiDocsTab'

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabKey>('playground')
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null)
  const [voices, setVoices] = useState<VoiceInfo[]>([])
  const [modelsData, setModelsData] = useState<ModelListResponse | null>(null)
  const [selectedVoiceId, setSelectedVoiceId] = useState('')
  const [loading, setLoading] = useState(false)
  const [globalError, setGlobalError] = useState<string | null>(null)

  const refreshAll = useCallback(async () => {
    setLoading(true)
    setGlobalError(null)
    try {
      const [sys, voiceRes, modelRes] = await Promise.all([
        fetchSystemInfo(),
        fetchVoices(),
        fetchModels(),
      ])
      setSystemInfo(sys)
      setVoices(voiceRes.data)
      setModelsData(modelRes)
    } catch (err) {
      setGlobalError(
        err instanceof Error
          ? err.message
          : '无法连接到 TTS 后端服务，请确认服务已启动或检查 API Key 配置。',
      )
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    refreshAll()
  }, [refreshAll])

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <Header
        activeTab={activeTab}
        onTabChange={setActiveTab}
        systemInfo={systemInfo}
        loading={loading}
        onRefresh={refreshAll}
      />

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {globalError && (
          <div className="mb-6 flex items-center gap-2.5 rounded-2xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            <AlertTriangle className="h-5 w-5 shrink-0 text-rose-400" />
            <span>{globalError}</span>
          </div>
        )}

        <div className={activeTab === 'playground' ? '' : 'hidden'}>
          <PlaygroundTab
            systemInfo={systemInfo}
            voices={voices}
            selectedVoiceId={selectedVoiceId}
            onSelectVoice={setSelectedVoiceId}
            onNavigate={setActiveTab}
          />
        </div>

        <div className={activeTab === 'voices' ? '' : 'hidden'}>
          <VoicesTab
            systemInfo={systemInfo}
            voices={voices}
            onVoicesChanged={refreshAll}
            onTestVoice={(id) => {
              setSelectedVoiceId(id)
              setActiveTab('playground')
            }}
          />
        </div>

        <div className={activeTab === 'models' ? '' : 'hidden'}>
          <ModelsTab modelsData={modelsData} onModelsChanged={refreshAll} />
        </div>

        <div className={activeTab === 'api' ? '' : 'hidden'}>
          <ApiDocsTab
            systemInfo={systemInfo}
            voices={voices}
            selectedVoiceId={selectedVoiceId}
          />
        </div>
      </main>
    </div>
  )
}

export default App
