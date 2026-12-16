import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Box,
  CloudRain,
  Cpu,
  Flame,
  GitBranch,
  History,
  Menu,
  Network,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Siren,
  Square,
  TrendingUp,
  X,
} from 'lucide-react';
import SixJunctionResearchPage from './pages/SixJunctionResearchPage.tsx';
import { DEFAULT_FASTAPI_WS_URL, useTrafficTwin } from './hooks/useTrafficTwin.ts';
import {
  ExperimentHistoryPage,
  ModelComparisonPage,
} from './pages/EvaluationPages.tsx';
import {
  DigitalTwinPage,
  OverviewPage,
} from './pages/OverviewAndTwinPages.tsx';
import {
  AIOptimizationPage,
  TrafficPredictionPage,
} from './pages/PredictionAndAIPages.tsx';
import {
  EmergencyPriorityPage,
  PollutionAnalyticsPage,
  WeatherScenariosPage,
  WhatIfPage,
} from './pages/ScenarioPages.tsx';

type PageId =
  | 'overview'
  | 'twin'
  | 'research'
  | 'prediction'
  | 'whatif'
  | 'ai'
  | 'emergency'
  | 'weather'
  | 'pollution'
  | 'comparison'
  | 'history';

const NAV_ITEMS: { id: PageId; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'overview', label: 'Dashboard', icon: Activity },
  { id: 'twin', label: '3D Digital Twin', icon: Box },
  { id: 'research', label: 'Six-Junction Research', icon: Network },
  { id: 'prediction', label: 'Traffic Prediction', icon: TrendingUp },
  { id: 'whatif', label: 'What-If Analysis', icon: GitBranch },
  { id: 'ai', label: 'Adaptive Optimization', icon: Cpu },
  { id: 'emergency', label: 'Emergency Management', icon: Siren },
  { id: 'weather', label: 'Weather Scenarios', icon: CloudRain },
  { id: 'pollution', label: 'Analytics', icon: Flame },
  { id: 'comparison', label: 'Experiment Comparison', icon: BarChart3 },
  { id: 'history', label: 'Experiment Log & Bridge', icon: History },
];

export default function App() {
  const [page, setPage] = useState<PageId>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [gmpQuotaExceeded, setGmpQuotaExceeded] = useState(false);

  useEffect(() => {
    const onQuotaExceeded = () => setGmpQuotaExceeded(true);
    window.addEventListener('gmp-quota-exceeded', onQuotaExceeded);
    return () => window.removeEventListener('gmp-quota-exceeded', onQuotaExceeded);
  }, []);

  const {
    frame,
    telemetryHistory,
    decisions,
    lstm,
    setLstm,
    gnnTraining,
    setGnnTraining,
    rl,
    setRl,
    scenarios,
    datasets,
    experiments,
    analytics,
    evaluationArtifacts,
    backendHealth,
    apiBase,
    isDemoMode,
    isLiveSumo,
    wsConnected,
    wsLatencyMs,
    wsError,
    apiError,
    wsEndpoint,
    setWsEndpoint,
    updateConfig,
    resetSimulation,
    startSimulation,
    stopSimulation,
    dispatchEmergency,
    addNormalVehicle,
    clearVehicles,
    optimizeNow,
    refreshExperiments,
    refreshAnalytics,
    retryConnection,
  } = useTrafficTwin();

  const navigate = (next: string) => {
    setPage(next as PageId);
    setMobileMenuOpen(false);
  };

  const activeError = wsError || apiError;

  const provenanceBadge = isDemoMode
    ? { label: 'DEMO SIMULATOR (NOT SUMO)', cls: 'border-amber-300 bg-amber-50 text-amber-800' }
    : wsConnected && isLiveSumo
      ? { label: 'LIVE SUMO + TRACI', cls: 'border-emerald-300 bg-emerald-50 text-emerald-800' }
      : wsConnected
        ? { label: 'BACKEND CONNECTED', cls: 'border-blue-300 bg-blue-50 text-blue-800' }
        : { label: 'BACKEND DISCONNECTED', cls: 'border-rose-300 bg-rose-50 text-rose-800' };

  return (
    <div className="flex h-screen w-full overflow-hidden bg-slate-50 text-slate-900">
      {/* Desktop Left Research Navigation Sidebar */}
      <aside className="hidden lg:flex lg:w-60 lg:flex-col lg:shrink-0 border-r border-slate-200 bg-white">
        <div className="flex h-14 items-center border-b border-slate-200 px-5">
          <span className="text-sm font-bold tracking-tight text-slate-900 whitespace-nowrap">
            NexusTwin ITS
          </span>
        </div>

        <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-0.5" aria-label="Primary research modules">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = page === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => navigate(item.id)}
                className={`flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-left text-xs font-medium transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Honest Stream & Data Provenance Footer */}
        <div className="border-t border-slate-200 px-4 py-3 text-[11px] text-slate-500 space-y-1.5">
          <div className={`font-semibold ${wsConnected ? 'text-emerald-700' : 'text-rose-700'}`}>
            {wsConnected ? '● WebSocket Connected' : '○ WebSocket Disconnected'}
          </div>
          <div className="font-mono text-[10px] text-slate-700">
            {isDemoMode
              ? 'DEMO: In-process IDM/Krauss'
              : isLiveSumo
                ? 'LIVE: Eclipse SUMO + TraCI'
                : 'Target: FastAPI + SUMO'}
          </div>
          <div className="font-mono truncate text-[10px]" title={wsEndpoint}>
            {wsEndpoint === 'internal' ? '/ws/simulation (demo)' : wsEndpoint}
          </div>
        </div>
      </aside>

      {/* Mobile Drawer Overlay */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div className="fixed inset-0 bg-slate-900/40" onClick={() => setMobileMenuOpen(false)} />
          <aside className="relative z-50 flex w-64 flex-col bg-white border-r border-slate-200">
            <div className="flex h-14 items-center justify-between border-b border-slate-200 px-4">
              <span className="text-sm font-bold tracking-tight text-slate-900">NexusTwin ITS</span>
              <button
                type="button"
                aria-label="Close navigation menu"
                onClick={() => setMobileMenuOpen(false)}
                className="p-1.5 text-slate-500 hover:text-slate-900"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <nav className="flex-1 overflow-y-auto px-3 py-3 space-y-0.5">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = page === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => navigate(item.id)}
                    className={`flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-left text-xs font-medium ${
                      active
                        ? 'bg-slate-900 text-white'
                        : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                    }`}
                  >
                    <Icon className="h-4 w-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Research Workspace */}
      <div className="flex flex-1 flex-col min-w-0 overflow-hidden">
        {gmpQuotaExceeded && (
          <div className="bg-amber-50 border-b border-amber-200 text-amber-900 px-4 py-2 text-xs text-center sticky top-0 z-50">
            Google Maps Platform quota reached — using live coordinates or offline view.
          </div>
        )}

        {/* Explicit Connection / Backend Error Banner (Never hides backend failure) */}
        {activeError && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-2 border-b border-rose-200 bg-rose-50 px-4 py-2 text-xs text-rose-900"
          >
            <div className="flex items-center gap-2 min-w-0">
              <AlertTriangle className="h-4 w-4 shrink-0 text-rose-600" />
              <span className="font-medium truncate">{activeError}</span>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={retryConnection}
                className="inline-flex items-center gap-1 rounded border border-rose-300 bg-white px-2.5 py-1 text-[11px] font-medium text-rose-800 hover:bg-rose-100"
              >
                <RefreshCw className="h-3 w-3" />
                Retry FastAPI
              </button>
              {wsEndpoint !== DEFAULT_FASTAPI_WS_URL && (
                <button
                  type="button"
                  onClick={() => setWsEndpoint(DEFAULT_FASTAPI_WS_URL)}
                  className="rounded bg-rose-700 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-rose-800"
                >
                  Connect :8000
                </button>
              )}
            </div>
          </div>
        )}

        {/* Compact Top Telemetry & Simulation Control Bar */}
        <header className="flex h-14 shrink-0 items-center justify-between gap-4 border-b border-slate-200 bg-white px-4 lg:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <span
              className={`inline-flex items-center rounded border px-2 py-0.5 font-mono text-[10px] font-semibold whitespace-nowrap ${provenanceBadge.cls}`}
            >
              {provenanceBadge.label}
            </span>
            <div className="flex items-center gap-2.5 text-xs font-mono tabular-nums text-slate-600 truncate">
              <span className="font-semibold text-slate-900">
                {frame ? frame.signal.phase.replace('_', ' ') : 'NO TELEMETRY'}
              </span>
              <span aria-hidden="true">·</span>
              <span>t = {frame ? frame.simTime.toFixed(1) : '0.0'} s</span>
              <span className="hidden sm:inline" aria-hidden="true">·</span>
              <span className="hidden sm:inline">
                Demand {frame ? frame.config.demandMultiplier.toFixed(2) : '—'}×
              </span>
              <span className="hidden md:inline" aria-hidden="true">·</span>
              <span className="hidden md:inline capitalize">
                {frame?.config.weather ?? '—'}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <label className="hidden xl:flex items-center gap-2 text-xs text-slate-600">
              <span>Demand</span>
              <input
                type="range"
                min={0.5}
                max={2.0}
                step={0.05}
                value={frame?.config.demandMultiplier ?? 1.0}
                onChange={(e) => updateConfig({ demandMultiplier: Number(e.target.value) })}
                className="w-20"
              />
            </label>

            <div className="flex items-center rounded-md border border-slate-200 bg-slate-50 p-0.5 text-xs font-mono">
              {([1, 2, 4] as const).map((spd) => (
                <button
                  key={spd}
                  type="button"
                  onClick={() => updateConfig({ speedMultiplier: spd })}
                  className={`rounded px-2 py-1 whitespace-nowrap ${
                    frame?.config.speedMultiplier === spd
                      ? 'bg-white font-semibold text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {spd}×
                </button>
              ))}
            </div>

            {!isDemoMode && (
              <>
                <button
                  type="button"
                  onClick={() => startSimulation()}
                  title="Start SUMO simulation"
                  className="hidden sm:flex items-center gap-1 rounded-md border border-emerald-300 bg-emerald-50 px-2.5 py-1.5 text-xs font-medium text-emerald-800 hover:bg-emerald-100 whitespace-nowrap"
                >
                  <Play className="h-3 w-3" />
                  <span>Start</span>
                </button>
                <button
                  type="button"
                  onClick={() => stopSimulation()}
                  title="Stop SUMO and save run"
                  className="hidden sm:flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
                >
                  <Square className="h-3 w-3" />
                  <span>Stop</span>
                </button>
              </>
            )}

            <button
              type="button"
              onClick={() => updateConfig({ running: !(frame?.config.running ?? true) })}
              title={frame?.config.running === false ? 'Resume simulation' : 'Pause simulation'}
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                frame?.config.running === false
                  ? 'bg-emerald-600 text-white hover:bg-emerald-700'
                  : 'border border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
              }`}
            >
              {frame?.config.running === false ? (
                <>
                  <Play className="h-3.5 w-3.5" />
                  <span>Resume</span>
                </>
              ) : (
                <>
                  <Pause className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">Pause</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={() => resetSimulation()}
              title="Reset simulation with current seed"
              className="flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Reset</span>
            </button>
          </div>
        </header>

        {/* Active Module Scrollable Viewport */}
        <main className="flex-1 overflow-y-auto p-4 lg:p-6">
          <div className="mx-auto max-w-[1440px]">
            {page === 'overview' && (
              <OverviewPage
                frame={frame}
                telemetryHistory={telemetryHistory}
                decisions={decisions}
                lstm={lstm}
                rl={rl}
                wsConnected={wsConnected}
                wsLatencyMs={wsLatencyMs}
                isLiveSumo={isLiveSumo}
                isDemoMode={isDemoMode}
                backendHealth={backendHealth}
                onUpdateConfig={updateConfig}
                onDispatchEmergency={dispatchEmergency}
                onNavigate={navigate}
              />
            )}
            {page === 'twin' && (
              <DigitalTwinPage
                frame={frame}
                isLiveSumo={isLiveSumo}
                isDemoMode={isDemoMode}
                wsLatencyMs={wsLatencyMs}
                onUpdateConfig={updateConfig}
                onDispatchEmergency={dispatchEmergency}
                onAddVehicle={addNormalVehicle}
                onClearVehicles={clearVehicles}
                onStartSimulation={() => startSimulation()}
                onStopSimulation={() => stopSimulation()}
                onResetSimulation={() => resetSimulation()}
              />
            )}
            {page === 'research' && <SixJunctionResearchPage />}
            {page === 'prediction' && (
              <TrafficPredictionPage
                frame={frame}
                telemetryHistory={telemetryHistory}
                lstm={lstm}
                datasets={datasets}
                apiBase={apiBase}
                isDemoMode={isDemoMode}
                evaluationArtifacts={evaluationArtifacts}
                onLstmUpdated={setLstm}
                onExperimentRecorded={refreshExperiments}
              />
            )}
            {page === 'ai' && (
              <AIOptimizationPage
                frame={frame}
                gnnTraining={gnnTraining}
                rl={rl}
                decisions={decisions}
                apiBase={apiBase}
                isDemoMode={isDemoMode}
                onOptimizeNow={optimizeNow}
                onGnnUpdated={setGnnTraining}
                onRlUpdated={setRl}
                onUpdateConfig={updateConfig}
                onExperimentRecorded={refreshExperiments}
              />
            )}
            {page === 'whatif' && (
              <WhatIfPage
                apiBase={apiBase}
                isDemoMode={isDemoMode}
                onExperimentRecorded={refreshExperiments}
              />
            )}
            {page === 'emergency' && (
              <EmergencyPriorityPage
                frame={frame}
                onUpdateConfig={updateConfig}
                onDispatchEmergency={dispatchEmergency}
              />
            )}
            {page === 'weather' && (
              <WeatherScenariosPage
                frame={frame}
                evaluationArtifacts={evaluationArtifacts}
                onUpdateConfig={updateConfig}
              />
            )}
            {page === 'pollution' && (
              <PollutionAnalyticsPage
                frame={frame}
                telemetryHistory={telemetryHistory}
                analytics={analytics}
                evaluationArtifacts={evaluationArtifacts}
                apiBase={apiBase}
                onRefreshAnalytics={refreshAnalytics}
              />
            )}
            {page === 'comparison' && (
              <ModelComparisonPage
                scenarios={scenarios}
                apiBase={apiBase}
                isDemoMode={isDemoMode}
                evaluationArtifacts={evaluationArtifacts}
                experiments={experiments}
                onExperimentRecorded={refreshExperiments}
              />
            )}
            {page === 'history' && (
              <ExperimentHistoryPage
                experiments={experiments}
                datasets={datasets}
                apiBase={apiBase}
                wsEndpoint={wsEndpoint}
                wsConnected={wsConnected}
                isLiveSumo={isLiveSumo}
                onWsEndpointChange={setWsEndpoint}
                onRefresh={refreshExperiments}
              />
            )}
          </div>
        </main>
      </div>
    </div>
  );
}
