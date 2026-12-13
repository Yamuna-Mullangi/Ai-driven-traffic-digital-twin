import React, { useEffect, useState } from 'react';
import {
  Activity,
  Box,
  Columns2,
  MapPin,
  Pause,
  Play,
  Siren,
  Wifi,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { CorridorGeoMap, hasValidGoogleMapsKey } from '../components/CorridorGeoMap.tsx';
import { DigitalTwin3D } from '../components/DigitalTwin3D.tsx';
import {
  ApproachId,
  ControllerType,
  ExplainableDecision,
  LSTMModelStatus,
  RLTrainingStatus,
  SimulationConfig,
  SimulationTickFrame,
  TelemetryHistoryPoint,
  WeatherCondition,
} from '../shared/types.ts';

interface OverviewPageProps {
  frame: SimulationTickFrame | null;
  telemetryHistory: TelemetryHistoryPoint[];
  decisions: ExplainableDecision[];
  lstm: LSTMModelStatus | null;
  rl: RLTrainingStatus | null;
  wsConnected: boolean;
  wsLatencyMs?: number | null;
  isLiveSumo: boolean;
  isDemoMode: boolean;
  backendHealth: Record<string, unknown> | null;
  onUpdateConfig: (patch: Partial<SimulationConfig>) => void;
  onDispatchEmergency: (approach?: ApproachId) => void;
  onNavigate: (page: string) => void;
}

const CONTROLLER_NAMES: Record<ControllerType, string> = {
  fixed_time: 'Fixed-Time',
  actuated: 'Actuated Rule',
  dqn: 'DQN',
  ppo: 'PPO',
  gnn_ppo: 'GNN + LSTM + PPO',
  lstm_ppo: 'LSTM + PPO',
  lstm_gnn_ppo: 'LSTM + GNN + PPO',
  full_ppo: 'Full LSTM+GNN+Weather+EV PPO',
};

export const OverviewPage: React.FC<OverviewPageProps> = ({
  frame,
  telemetryHistory,
  decisions,
  lstm,
  rl,
  wsConnected,
  wsLatencyMs,
  isLiveSumo,
  isDemoMode,
  backendHealth,
  onUpdateConfig,
  onDispatchEmergency,
  onNavigate,
}) => {
  const s = frame?.summary;
  const sig = frame?.signal;
  const em = frame?.emissions;
  const marl = frame?.marlNetwork;
  const approaches: ApproachId[] = ['N', 'S', 'E', 'W'];
  const [sensorTab, setSensorTab] = useState<'grid' | 'j0'>(marl ? 'grid' : 'j0');

  useEffect(() => {
    if (!marl && sensorTab === 'grid') setSensorTab('j0');
  }, [marl, sensorTab]);

  const statusText = !wsConnected
    ? 'Disconnected'
    : frame?.config.running === false
      ? 'Paused'
      : 'Running';

  const sourceSubtitle = isDemoMode
    ? 'DEMO MODE: In-Process IDM/Krauss Simulator (not Eclipse SUMO)'
    : isLiveSumo
      ? `LIVE SUMO + TRACI · Database: ${String(backendHealth?.database ?? 'sqlite_fallback')}`
      : 'Connecting to FastAPI + Eclipse SUMO backend...';

  return (
    <div className="space-y-6">
      {/* Page Header & Quick Actions */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            NexusTwin ITS — Traffic Digital Twin Dashboard
          </h1>
          <p className="mt-1 text-xs text-slate-500">
            {sourceSubtitle} · Controller: {frame ? (CONTROLLER_NAMES[frame.config.controller] ?? frame.config.controller) : '—'} · Sim Time {frame ? frame.simTime.toFixed(1) : '0.0'} s{wsLatencyMs != null ? ` · WS ${wsLatencyMs.toFixed(1)} ms` : ''}
          </p>
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
            <span className="rounded bg-emerald-50 border border-emerald-200 px-1.5 py-0.5 text-emerald-800">
              Simulated: Live SUMO TraCI ({frame?.vehicles.length ?? 0} veh)
            </span>
            <span className="rounded bg-blue-50 border border-blue-200 px-1.5 py-0.5 text-blue-800">
              Predicted: Causal LSTM + 5-Node GNN
            </span>
            <span className="rounded bg-slate-100 border border-slate-200 px-1.5 py-0.5 text-slate-700">
              Historical: SQLite/PostgreSQL Telemetry ({telemetryHistory.length} pts)
            </span>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => onUpdateConfig({ running: !(frame?.config.running ?? true) })}
            className={`inline-flex items-center gap-1.5 rounded-md px-3.5 py-2 text-xs font-medium whitespace-nowrap transition-colors ${frame?.config.running === false
              ? 'bg-emerald-600 text-white hover:bg-emerald-700'
              : 'border border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
              }`}
          >
            {frame?.config.running === false ? <Play className="h-3.5 w-3.5 shrink-0" /> : <Pause className="h-3.5 w-3.5 shrink-0" />}
            <span>{frame?.config.running === false ? 'Resume Simulation' : 'Pause Simulation'}</span>
          </button>
          <button
            type="button"
            onClick={() => onDispatchEmergency()}
            className="inline-flex items-center gap-1.5 rounded-md bg-rose-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-rose-700 whitespace-nowrap"
          >
            <Siren className="h-3.5 w-3.5 shrink-0" />
            <span>Dispatch Emergency Vehicle</span>
          </button>
          <button
            type="button"
            onClick={() => onNavigate('twin')}
            className="inline-flex items-center gap-1.5 rounded-md bg-blue-700 px-3.5 py-2 text-xs font-medium text-white hover:bg-blue-800 whitespace-nowrap"
          >
            <Box className="h-3.5 w-3.5 shrink-0" />
            <span>Open Full 3D Viewport</span>
          </button>
        </div>
      </div>

      {/* Primary Quantitative KPI Strip covering all 7 Dashboard Metrics */}
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-7">
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Simulation Status</div>
          <div
            className={`mt-1.5 text-lg font-semibold ${!wsConnected
              ? 'text-rose-700'
              : frame?.config.running === false
                ? 'text-amber-700'
                : 'text-emerald-700'
              }`}
          >
            {statusText}
          </div>
          <div className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
            {sig ? sig.phase.replace('_', ' ') : '—'} · {frame ? `${frame.simTime.toFixed(1)}s` : '—'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Vehicle Count</div>
          <div className="mt-1.5 flex items-baseline">
            <span className="font-mono text-2xl font-semibold tabular-nums text-slate-900">
              {s ? (marl ? marl.totalNetworkVehicles : s.activeVehicles) : '—'}
            </span>
            <span className="ml-1.5 font-mono text-xs text-slate-400">veh</span>
          </div>
          <div className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
            {isLiveSumo ? 'Live SUMO J0' : isDemoMode ? 'Demo Grid' : 'Awaiting stream'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Average Speed</div>
          <div className="mt-1.5 flex items-baseline">
            <span className="font-mono text-2xl font-semibold tabular-nums text-slate-900">
              {s ? s.avgSpeedKmh.toFixed(1) : '—'}
            </span>
            <span className="ml-1.5 font-mono text-xs text-slate-400">km/h</span>
          </div>
          <div className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
            Congestion: {s ? `${s.congestionIndex.toFixed(0)}%` : '—'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Queue Length</div>
          <div className="mt-1.5 flex items-baseline">
            <span className="font-mono text-2xl font-semibold tabular-nums text-slate-900">
              {s ? (marl ? marl.totalNetworkQueue.toFixed(0) : s.totalQueue) : '—'}
            </span>
            <span className="ml-1.5 font-mono text-xs text-slate-400">veh</span>
          </div>
          <div className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
            NS {(frame?.approaches.N.queueLength ?? 0) + (frame?.approaches.S.queueLength ?? 0)} · EW {(frame?.approaches.E.queueLength ?? 0) + (frame?.approaches.W.queueLength ?? 0)}
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Waiting Time</div>
          <div className="mt-1.5 flex items-baseline">
            <span className="font-mono text-2xl font-semibold tabular-nums text-slate-900">
              {s ? s.avgWaitingTimeSec.toFixed(1) : '—'}
            </span>
            <span className="ml-1.5 font-mono text-xs text-slate-400">sec</span>
          </div>
          <div className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
            Travel: {s ? `${s.avgTravelTimeSec.toFixed(1)} s` : '—'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Throughput</div>
          <div className="mt-1.5 flex items-baseline">
            <span className="font-mono text-2xl font-semibold tabular-nums text-emerald-700">
              {s ? Math.round(s.throughputVph) : '—'}
            </span>
            <span className="ml-1.5 font-mono text-xs text-slate-400">vph</span>
          </div>
          <div className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
            Exited: {s ? s.throughputTotal : '—'} veh
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Emissions (CO₂)</div>
          <div className="mt-1.5 flex items-baseline">
            <span className="font-mono text-2xl font-semibold tabular-nums text-slate-900">
              {em ? em.co2RateGps.toFixed(1) : '—'}
            </span>
            <span className="ml-1.5 font-mono text-xs text-slate-400">g/s</span>
          </div>
          <div className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
            {em ? `${em.cumulativeCo2Kg.toFixed(3)} kg · ${em.fuelRateMlps.toFixed(1)} mL/s` : '—'}
          </div>
        </div>
      </div>

      {/* Main Split: Embedded 3D Digital Twin + Live J0 Approach Telemetry */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="xl:col-span-7 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              {marl
                ? 'Synchronized 3D Multi-Intersection Grid (Demo Simulator)'
                : 'Synchronized 3D Intersection J0 (Live Eclipse SUMO TraCI)'}
            </h2>
            <span className="text-xs font-mono text-slate-500 tabular-nums">
              J0 {sig?.phase ?? '—'} · AI {lstm?.trained ? 'LSTM+GNN+PPO Ready' : 'Models Loading'} · RL Ep {(rl?.dqnEpisodes ?? 0) + (rl?.ppoEpisodes ?? 0) + (rl?.gnnPpoEpisodes ?? 0)}
            </span>
          </div>
          <DigitalTwin3D frame={frame} compact />
        </div>

        <div className="xl:col-span-5 flex flex-col gap-4">
          <div className="rounded-lg border border-slate-200 bg-white p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-slate-900">
                {sensorTab === 'grid' && marl
                  ? 'Connected Intersections (Demo 2×3 Grid)'
                  : 'J0 Approach Loop-Detector Telemetry'}
              </h2>
              {marl && (
                <div className="inline-flex rounded border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
                  <button
                    type="button"
                    onClick={() => setSensorTab('grid')}
                    className={`rounded px-2 py-0.5 font-medium ${sensorTab === 'grid'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                      }`}
                  >
                    J0–J5 Grid
                  </button>
                  <button
                    type="button"
                    onClick={() => setSensorTab('j0')}
                    className={`rounded px-2 py-0.5 font-medium ${sensorTab === 'j0'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                      }`}
                  >
                    J0 Sensors
                  </button>
                </div>
              )}
            </div>

            {sensorTab === 'grid' && marl ? (
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-1.5 font-medium">Junction</th>
                    <th className="py-1.5 font-medium">Phase</th>
                    <th className="py-1.5 font-medium text-right">NS/EW Q</th>
                    <th className="py-1.5 font-medium text-right">Speed</th>
                    <th className="py-1.5 font-medium text-right">GNN ||m||</th>
                    <th className="py-1.5 font-medium text-right">r_coop</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {marl.junctions.map((j) => {
                    const phaseTone =
                      j.phase === 'NS_GREEN'
                        ? 'text-emerald-700 font-semibold'
                        : j.phase === 'EW_GREEN'
                          ? 'text-blue-700 font-semibold'
                          : 'text-amber-700 font-semibold';
                    const phaseShort =
                      j.phase === 'NS_GREEN'
                        ? 'NS-GRN'
                        : j.phase === 'EW_GREEN'
                          ? 'EW-GRN'
                          : 'YELLOW';
                    return (
                      <tr key={j.id} className="hover:bg-slate-50">
                        <td className="py-1.5 font-sans font-semibold text-slate-900">{j.id}</td>
                        <td className={`py-1.5 ${phaseTone}`}>{phaseShort}</td>
                        <td className="py-1.5 text-right text-slate-800">
                          {j.nsQueue.toFixed(0)}/{j.ewQueue.toFixed(0)}
                        </td>
                        <td className="py-1.5 text-right text-slate-700">
                          {j.avgSpeedKmh.toFixed(0)}
                        </td>
                        <td className="py-1.5 text-right text-blue-700 font-medium">
                          {j.neighborMessageNorm.toFixed(2)}
                        </td>
                        <td className="py-1.5 text-right font-semibold text-slate-900">
                          {j.cooperativeReward.toFixed(2)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            ) : (
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 font-medium">Approach</th>
                    <th className="py-2 font-medium">Signal</th>
                    <th className="py-2 font-medium text-right">Veh</th>
                    <th className="py-2 font-medium text-right">Queue</th>
                    <th className="py-2 font-medium text-right">Speed</th>
                    <th className="py-2 font-medium text-right">Wait</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {approaches.map((a) => {
                    const m = frame?.approaches[a];
                    const sigLabel =
                      m?.signalColor === 'green'
                        ? 'GREEN'
                        : m?.signalColor === 'yellow'
                          ? 'YELLOW'
                          : 'RED';
                    const sigTone =
                      m?.signalColor === 'green'
                        ? 'text-emerald-700 font-semibold'
                        : m?.signalColor === 'yellow'
                          ? 'text-amber-700 font-semibold'
                          : 'text-rose-700 font-semibold';
                    return (
                      <tr key={a}>
                        <td className="py-2 font-sans font-medium text-slate-900">
                          {a === 'N' ? 'North' : a === 'S' ? 'South' : a === 'E' ? 'East' : 'West'}
                        </td>
                        <td className={`py-2 ${sigTone}`}>{sigLabel}</td>
                        <td className="py-2 text-right text-slate-700">{m?.vehicleCount ?? 0}</td>
                        <td className="py-2 text-right font-semibold text-slate-900">
                          {m?.queueLength ?? 0}
                        </td>
                        <td className="py-2 text-right text-slate-700">
                          {m ? m.avgSpeedKmh.toFixed(1) : '0.0'}
                        </td>
                        <td className="py-2 text-right text-slate-700">
                          {m ? m.avgWaitingTimeSec.toFixed(1) : '0.0'}s
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>

          {/* Latest Explainable AI Decision */}
          <div className="rounded-lg border border-slate-200 bg-white p-4 flex-1">
            <div className="mb-2 flex items-baseline justify-between">
              <h2 className="text-sm font-semibold text-slate-900">
                Latest Signal Control Explanation
              </h2>
              <button
                type="button"
                onClick={() => onNavigate('ai')}
                className="text-xs font-medium text-blue-700 hover:underline"
              >
                Full Decision Log
              </button>
            </div>
            {decisions[0] ? (
              <div className="space-y-2.5 text-xs">
                <div className="flex flex-wrap items-center gap-2 font-mono text-slate-600 tabular-nums">
                  <span className="font-semibold text-slate-900">{decisions[0].action}</span>
                  <span>·</span>
                  <span>
                    {decisions[0].previousPhase} → {decisions[0].nextPhase}
                  </span>
                  <span>·</span>
                  <span>t = {decisions[0].simTime}s</span>
                </div>
                <p className="text-slate-700 leading-relaxed">{decisions[0].reason}</p>
                <div className="grid grid-cols-2 gap-2 border-t border-slate-100 pt-2 font-mono text-[11px] text-slate-500 tabular-nums">
                  <div>
                    N/S Queue: {decisions[0].factors.northQueue + decisions[0].factors.southQueue} veh
                  </div>
                  <div>
                    E/W Queue: {decisions[0].factors.eastQueue + decisions[0].factors.westQueue} veh
                  </div>
                  <div>
                    GNN Pressure: {decisions[0].factors.gnnSpatialPressureNs.toFixed(2)} /{' '}
                    {decisions[0].factors.gnnSpatialPressureEw.toFixed(2)}
                  </div>
                  <div>Reward Δ: {decisions[0].factors.rewardDelta.toFixed(2)}</div>
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-500">
                Waiting for first controller phase evaluation cycle...
              </p>
            )}
          </div>
        </div>
      </div>

      {/* Real-Time Telemetry Time-Series Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="mb-3 flex items-baseline justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              Corridor Queue Length (N/S vs E/W)
            </h2>
            <span className="text-xs font-mono text-slate-500">vehicles queued</span>
          </div>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={telemetryHistory}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="simTime" tick={{ fontSize: 11 }} unit="s" stroke="#94a3b8" />
                <YAxis tick={{ fontSize: 11 }} stroke="#94a3b8" />
                <Tooltip contentStyle={{ fontSize: 12, borderColor: '#cbd5e1' }} />
                <Line
                  type="monotone"
                  dataKey="nsQueue"
                  name="North-South Queue"
                  stroke="#1d4ed8"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="ewQueue"
                  name="East-West Queue"
                  stroke="#d97706"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="mb-3 flex items-baseline justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              Mean Speed &amp; CO₂ Emission Rate
            </h2>
            <span className="text-xs font-mono text-slate-500">km/h · g/s</span>
          </div>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={telemetryHistory}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="simTime" tick={{ fontSize: 11 }} unit="s" stroke="#94a3b8" />
                <YAxis tick={{ fontSize: 11 }} stroke="#94a3b8" />
                <Tooltip contentStyle={{ fontSize: 12, borderColor: '#cbd5e1' }} />
                <Area
                  type="monotone"
                  dataKey="avgSpeedKmh"
                  name="Mean Speed (km/h)"
                  stroke="#059669"
                  fill="#059669"
                  fillOpacity={0.12}
                  strokeWidth={2}
                  isAnimationActive={false}
                />
                <Area
                  type="monotone"
                  dataKey="co2RateGps"
                  name="CO₂ Rate (g/s)"
                  stroke="#dc2626"
                  fill="#dc2626"
                  fillOpacity={0.08}
                  strokeWidth={2}
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};

interface DigitalTwinPageProps {
  frame: SimulationTickFrame | null;
  isLiveSumo: boolean;
  isDemoMode: boolean;
  wsLatencyMs?: number | null;
  onUpdateConfig: (patch: Partial<SimulationConfig>) => void;
  onDispatchEmergency: (approach?: ApproachId) => void;
  onAddVehicle: (approach?: ApproachId, vtype?: 'car' | 'bus') => void;
  onClearVehicles: () => void;
  onStartSimulation: () => void;
  onStopSimulation: () => void;
  onResetSimulation: () => void;
}

export const DigitalTwinPage: React.FC<DigitalTwinPageProps> = ({
  frame,
  isLiveSumo,
  isDemoMode,
  wsLatencyMs,
  onUpdateConfig,
  onDispatchEmergency,
  onAddVehicle,
  onClearVehicles,
  onStartSimulation,
  onStopSimulation,
  onResetSimulation,
}) => {
  const hasMapsKey = hasValidGoogleMapsKey(import.meta.env.VITE_GOOGLE_MAPS_API_KEY as string | undefined);
  const [viewMode, setViewMode] = useState<'3d' | 'map' | 'split'>(() => (hasMapsKey ? 'split' : '3d'));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            3D &amp; Geospatial Traffic Digital Twin
          </h1>
          <p className="text-xs text-slate-500">
            {isLiveSumo
              ? 'Streaming live Eclipse SUMO vehicle positions, speeds, signal phases, and emergency priority corridors.'
              : isDemoMode
                ? 'DEMO MODE: Streaming In-Process TS IDM/Krauss physics (switch WebSocket bridge to :8000 for live SUMO).'
                : 'Awaiting live SUMO TraCI WebSocket vehicle stream.'}
            {!hasMapsKey && ' · 3D-only mode active (Maps API key omitted)'}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center rounded-md border border-slate-200 bg-white p-0.5 text-xs">
            {(
              [
                ['split', 'Split 3D + Map', Columns2],
                ['3d', '3D Twin Only', Box],
                ['map', hasMapsKey ? 'Google Maps Geo' : 'Geo Fallback', MapPin],
              ] as const
            ).map(([id, label, ModeIcon]) => (
              <button
                key={id}
                type="button"
                onClick={() => setViewMode(id)}
                className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 font-medium whitespace-nowrap ${viewMode === id
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:text-slate-900'
                  }`}
              >
                <ModeIcon className="h-3.5 w-3.5 shrink-0" />
                <span>{label}</span>
              </button>
            ))}
          </div>
          <div className="hidden xl:flex items-center gap-2 text-xs font-mono tabular-nums text-slate-600">
            <span className="inline-flex items-center gap-1">
              <Activity className="h-3.5 w-3.5 text-emerald-600 shrink-0" />
              Sync: {frame?.summary.activeVehicles ?? 0}/{frame?.vehicles.length ?? 0} veh
            </span>
            <span>·</span>
            <span>Speed: {frame?.summary.avgSpeedKmh.toFixed(1) ?? '0.0'} km/h</span>
            <span>·</span>
            <span>Queue: {frame?.summary.totalQueue ?? 0} veh</span>
            {wsLatencyMs != null && (
              <>
                <span>·</span>
                <span className="inline-flex items-center gap-1">
                  <Wifi className="h-3.5 w-3.5 text-blue-600 shrink-0" />
                  {wsLatencyMs.toFixed(1)} ms
                </span>
              </>
            )}
          </div>
        </div>
      </div>

      {/* Vehicle Color & Emergency State Legend */}
      <div className="flex flex-wrap items-center gap-4 rounded-lg border border-slate-200 bg-white px-4 py-2 text-xs text-slate-700">
        <span className="font-semibold text-slate-900">Vehicle State Legend:</span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-blue-600" /> Free-Flow Car (&ge;5.5 m/s)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-amber-500" /> Slowing / Transit Bus
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-red-600" /> Queued / Stopped Car (&lt;0.8 m/s)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-rose-600 ring-2 ring-rose-300" /> Emergency Vehicle (Strobe + Beacon Ring)
        </span>
      </div>

      {viewMode === '3d' && (
        <DigitalTwin3D
          frame={frame}
          showControls
          onWeatherChange={(w: WeatherCondition) => onUpdateConfig({ weather: w })}
          onControllerChange={(c: ControllerType) => onUpdateConfig({ controller: c })}
          onDemandChange={(demandMultiplier: number) => onUpdateConfig({ demandMultiplier })}
          onDispatchEmergency={onDispatchEmergency}
          onAddVehicle={onAddVehicle}
          onClearVehicles={onClearVehicles}
          onStartSimulation={onStartSimulation}
          onStopSimulation={onStopSimulation}
          onResetSimulation={onResetSimulation}
          onToggleRunning={() => onUpdateConfig({ running: !(frame?.config.running ?? true) })}
        />
      )}

      {viewMode === 'map' && <CorridorGeoMap frame={frame} heightClass="h-[600px]" />}

      {viewMode === 'split' && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
          <div className="xl:col-span-7">
            <DigitalTwin3D
              frame={frame}
              compact
              showControls
              onWeatherChange={(w: WeatherCondition) => onUpdateConfig({ weather: w })}
              onControllerChange={(c: ControllerType) => onUpdateConfig({ controller: c })}
              onDemandChange={(demandMultiplier: number) => onUpdateConfig({ demandMultiplier })}
              onDispatchEmergency={onDispatchEmergency}
              onAddVehicle={onAddVehicle}
              onClearVehicles={onClearVehicles}
              onStartSimulation={onStartSimulation}
              onStopSimulation={onStopSimulation}
              onResetSimulation={onResetSimulation}
              onToggleRunning={() => onUpdateConfig({ running: !(frame?.config.running ?? true) })}
            />
          </div>
          <div className="xl:col-span-5">
            <CorridorGeoMap frame={frame} heightClass="h-[520px]" />
          </div>
        </div>
      )}
    </div>
  );
};
