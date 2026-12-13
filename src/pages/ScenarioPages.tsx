import React, { useState } from 'react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AnalyticsSnapshot, EvaluationArtifacts } from '../hooks/useTrafficTwin.ts';
import {
  ApproachId,
  ControllerType,
  SimulationConfig,
  SimulationTickFrame,
  TelemetryHistoryPoint,
  WeatherCondition,
} from '../shared/types.ts';

interface WhatIfPageProps {
  apiBase: string;
  isDemoMode: boolean;
  onExperimentRecorded: () => void;
}

interface NormalizedWhatIfView {
  sourceLabel: string;
  storedRunId?: number | null;
  scenarioName: string;
  seed: number;
  baselineController: string;
  candidateController: string;
  baseline: {
    avgWaitingTimeSec: number;
    avgQueueLength: number;
    avgSpeedKmh: number;
    throughputVehicles: number;
    totalCo2Kg: number;
    totalFuelL: number;
    emergencyDelaySec: number;
  };
  candidate: {
    avgWaitingTimeSec: number;
    avgQueueLength: number;
    avgSpeedKmh: number;
    throughputVehicles: number;
    totalCo2Kg: number;
    totalFuelL: number;
    emergencyDelaySec: number;
  };
  deltas: {
    waitingTimePct: number | null;
    queuePct: number | null;
    throughputPct: number | null;
    co2Pct: number | null;
  };
}

export const WhatIfPage: React.FC<WhatIfPageProps> = ({
  apiBase,
  isDemoMode,
  onExperimentRecorded,
}) => {
  const [name, setName] = useState('Rain Peak Emergency Counterfactual');
  const [durationSec, setDurationSec] = useState(35);
  const [demandMultiplier, setDemandMultiplier] = useState(1.2);
  const [weather, setWeather] = useState<WeatherCondition>('rain');
  const [emergencyEnabled, setEmergencyEnabled] = useState(true);
  const [candidateController, setCandidateController] = useState<ControllerType>('gnn_ppo');
  const [seed, setSeed] = useState(42);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<NormalizedWhatIfView | null>(null);

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    try {
      if (!isDemoMode) {
        const res = await fetch(`${apiBase}/api/scenarios/what-if`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            scenarioName: name,
            controller: candidateController,
            weather,
            demandMultiplier,
            emergency: emergencyEnabled,
            durationSec: Math.max(15, Math.min(120, durationSec)),
            seed,
            compareBaseline: candidateController !== 'fixed_time',
          }),
        });
        if (!res.ok) {
          const txt = await res.text();
          throw new Error(`HTTP ${res.status}: ${txt.slice(0, 140)}`);
        }
        const data = await res.json();
        const cand = data.candidate;
        const base = data.baseline ?? cand;
        const d = data.deltas ?? {};
        setResult({
          sourceLabel: 'Live Eclipse SUMO + TraCI Counterfactual',
          storedRunId: data.storedRunId,
          scenarioName: data.scenarioName ?? name,
          seed: cand.seed ?? seed,
          baselineController: base.controller ?? 'fixed_time',
          candidateController: cand.resolvedAgent ?? cand.controller ?? candidateController,
          baseline: base,
          candidate: cand,
          deltas: {
            waitingTimePct: d.waitingTimeDeltaPct ?? null,
            queuePct: d.queueDeltaPct ?? null,
            throughputPct: d.throughputDeltaPct ?? null,
            co2Pct: d.co2DeltaPct ?? null,
          },
        });
        onExperimentRecorded();
      } else {
        const res = await fetch('/api/what-if', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name,
            durationSec,
            demandMultiplier,
            nsEwRatio: 0.55,
            weather,
            emergencyEnabled,
            pedestrianDemand: 'medium',
            baselineController: 'fixed_time',
            candidateController,
            seed,
          }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const r = data.result;
        setResult({
          sourceLabel: 'DEMO Simulator (In-Process TS Engine)',
          scenarioName: name,
          seed,
          baselineController: 'fixed_time',
          candidateController,
          baseline: r.baseline,
          candidate: r.candidate,
          deltas: {
            waitingTimePct: r.deltas.waitingTimePct,
            queuePct: r.deltas.queuePct,
            throughputPct: r.deltas.throughputPct,
            co2Pct: r.deltas.co2Pct,
          },
        });
        onExperimentRecorded();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'What-If request failed');
    } finally {
      setRunning(false);
    }
  };

  const comparisonBars = result
    ? [
        { metric: 'Avg Wait (s)', Baseline: result.baseline.avgWaitingTimeSec, Candidate: result.candidate.avgWaitingTimeSec },
        { metric: 'Avg Queue (veh)', Baseline: result.baseline.avgQueueLength, Candidate: result.candidate.avgQueueLength },
        { metric: 'Speed (km/h)', Baseline: result.baseline.avgSpeedKmh, Candidate: result.candidate.avgSpeedKmh },
        { metric: 'Throughput', Baseline: result.baseline.throughputVehicles, Candidate: result.candidate.throughputVehicles },
      ]
    : [];

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 pb-4">
        <h1 className="text-xl font-semibold tracking-tight text-slate-900">
          What-If Counterfactual Analysis ({isDemoMode ? 'Demo Engine' : 'Live SUMO + TraCI'})
        </h1>
        <p className="mt-1 text-xs text-slate-500">
          Executes a bounded deterministic SUMO + TraCI scenario under identical random seed, weather, demand multiplier, and emergency injection against Fixed-Time baseline and stores the run in SQLAlchemy DB.
        </p>
      </div>

      {error && (
        <div className="rounded-md border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs font-medium text-rose-800">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-4 rounded-lg border border-slate-200 bg-white p-5 space-y-4">
          <h2 className="text-sm font-semibold text-slate-900">Counterfactual Parameters</h2>

          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">Scenario Title</label>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full rounded-md border border-slate-300 px-3 py-1.5 text-xs"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="font-medium text-slate-700">Demand Multiplier</span>
              <span className="font-mono tabular-nums text-slate-900">{demandMultiplier.toFixed(2)}×</span>
            </div>
            <input
              type="range"
              min={0.5}
              max={2.2}
              step={0.05}
              value={demandMultiplier}
              onChange={(e) => setDemandMultiplier(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Weather</label>
              <select
                value={weather}
                onChange={(e) => setWeather(e.target.value as WeatherCondition)}
                className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
              >
                <option value="clear">Clear</option>
                <option value="rain">Rain</option>
                <option value="fog">Fog</option>
              </select>
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">AI Candidate</label>
              <select
                value={candidateController}
                onChange={(e) => setCandidateController(e.target.value as ControllerType)}
                className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
              >
                <option value="gnn_ppo">Full LSTM + GNN + PPO</option>
                <option value="ppo">PPO</option>
                <option value="dqn">DQN</option>
                <option value="actuated">Actuated</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Duration (15–120s)</label>
              <input
                type="number"
                min={15}
                max={120}
                value={durationSec}
                onChange={(e) => setDurationSec(Number(e.target.value))}
                className="w-full rounded-md border border-slate-300 px-2.5 py-1.5 font-mono text-xs tabular-nums"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">Random Seed</label>
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
                className="w-full rounded-md border border-slate-300 px-2.5 py-1.5 font-mono text-xs tabular-nums"
              />
            </div>
          </div>

          <label className="flex items-center gap-2 text-xs text-slate-700">
            <input
              type="checkbox"
              checked={emergencyEnabled}
              onChange={(e) => setEmergencyEnabled(e.target.checked)}
              className="rounded border-slate-300"
            />
            Inject Emergency Vehicle at t = 5s
          </label>

          <button
            type="button"
            disabled={running}
            onClick={handleRun}
            className="w-full rounded-md bg-blue-700 px-4 py-2.5 text-xs font-medium text-white hover:bg-blue-800 disabled:opacity-50"
          >
            {running ? 'Running SUMO Counterfactual...' : 'Run What-If Comparison'}
          </button>
        </div>

        <div className="lg:col-span-8 space-y-5">
          {!result ? (
            <div className="flex h-full min-h-[320px] flex-col items-center justify-center rounded-lg border border-slate-200 bg-white p-8 text-center">
              <h2 className="text-sm font-semibold text-slate-900">Ready to Execute Counterfactual Run</h2>
              <p className="mt-1.5 max-w-md text-xs text-slate-500">
                Configure weather, traffic demand, and controller on the left, then execute to run real SUMO episodes via <span className="font-mono">POST /api/scenarios/what-if</span>.
              </p>
            </div>
          ) : (
            <>
              <div className="rounded-lg border border-slate-200 bg-white p-5">
                <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-900">
                      {result.scenarioName} (Seed {result.seed})
                    </h2>
                    <div className="text-[11px] font-mono text-emerald-700">
                      {result.sourceLabel}{result.storedRunId ? ` · DB Run #${result.storedRunId}` : ''}
                    </div>
                  </div>
                  <span className="text-xs font-mono text-slate-500">
                    {result.baselineController} vs {result.candidateController}
                  </span>
                </div>
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 font-medium">Metric</th>
                      <th className="py-2 font-medium text-right">Fixed-Time Baseline</th>
                      <th className="py-2 font-medium text-right">AI Candidate</th>
                      <th className="py-2 font-medium text-right">Measured Delta</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {[
                      { label: 'Avg Waiting Time (s)', b: result.baseline.avgWaitingTimeSec, c: result.candidate.avgWaitingTimeSec, d: result.deltas.waitingTimePct, lowerBetter: true },
                      { label: 'Avg Queue Length (veh)', b: result.baseline.avgQueueLength, c: result.candidate.avgQueueLength, d: result.deltas.queuePct, lowerBetter: true },
                      { label: 'Mean Speed (km/h)', b: result.baseline.avgSpeedKmh, c: result.candidate.avgSpeedKmh, d: null, lowerBetter: false },
                      { label: 'Throughput (veh)', b: result.baseline.throughputVehicles, c: result.candidate.throughputVehicles, d: result.deltas.throughputPct, lowerBetter: false },
                      { label: 'Total CO₂ (kg)', b: result.baseline.totalCo2Kg, c: result.candidate.totalCo2Kg, d: result.deltas.co2Pct, lowerBetter: true },
                      { label: 'Total Fuel (L)', b: result.baseline.totalFuelL, c: result.candidate.totalFuelL, d: null, lowerBetter: true },
                      { label: 'Emergency Delay (s)', b: result.baseline.emergencyDelaySec, c: result.candidate.emergencyDelaySec, d: null, lowerBetter: true },
                    ].map((row) => {
                      const improved = row.d !== null && (row.lowerBetter ? row.d < 0 : row.d > 0);
                      return (
                        <tr key={row.label}>
                          <td className="py-2 font-sans text-slate-800">{row.label}</td>
                          <td className="py-2 text-right text-slate-600">{row.b}</td>
                          <td className="py-2 text-right font-semibold text-slate-900">{row.c}</td>
                          <td
                            className={`py-2 text-right font-semibold ${
                              row.d === null
                                ? 'text-slate-400'
                                : improved
                                  ? 'text-emerald-700'
                                  : row.d === 0
                                    ? 'text-slate-600'
                                    : 'text-rose-700'
                            }`}
                          >
                            {row.d === null ? '—' : `${row.d > 0 ? '+' : ''}${row.d}%`}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="rounded-lg border border-slate-200 bg-white p-4">
                <h3 className="mb-2 text-xs font-semibold text-slate-900">
                  Baseline vs AI Candidate Side-by-Side Comparison
                </h3>
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={comparisonBars}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="metric" tick={{ fontSize: 10 }} stroke="#94a3b8" />
                      <YAxis tick={{ fontSize: 10 }} stroke="#94a3b8" />
                      <Tooltip contentStyle={{ fontSize: 11 }} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="Baseline" fill="#94a3b8" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="Candidate" fill="#1d4ed8" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

interface EmergencyPriorityPageProps {
  frame: SimulationTickFrame | null;
  onUpdateConfig: (patch: Partial<SimulationConfig>) => void;
  onDispatchEmergency: (approach?: ApproachId) => void;
}

export const EmergencyPriorityPage: React.FC<EmergencyPriorityPageProps> = ({
  frame,
  onUpdateConfig,
  onDispatchEmergency,
}) => {
  const activeEv = frame?.emergencyActive ?? null;
  const history = frame?.emergencyHistory ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Emergency Vehicle Management &amp; Green Corridor Priority
          </h1>
          <p className="mt-1 text-xs text-slate-500">
            Detects ambulance vehicles in SUMO via TraCI, computes corridor ETA, enforces safe 3.0s yellow + 1.0s all-red clearance before preemption, and restores adaptive control cleanly.
          </p>
        </div>
        <label className="flex items-center gap-2 text-xs font-medium text-slate-800">
          <input
            type="checkbox"
            checked={frame?.config.emergencyPriorityEnabled ?? true}
            onChange={(e) => onUpdateConfig({ emergencyPriorityEnabled: e.target.checked })}
            className="rounded border-slate-300"
          />
          Enable Automated Signal Preemption
        </label>
      </div>

      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <h2 className="mb-3 text-sm font-semibold text-slate-900">
          Dispatch Emergency Vehicle onto Corridor (`POST /api/emergency`)
        </h2>
        <div className="flex flex-wrap gap-2.5">
          {(['N', 'S', 'E', 'W'] as ApproachId[]).map((app) => (
            <button
              key={app}
              type="button"
              onClick={() => onDispatchEmergency(app)}
              className="rounded-md border border-rose-200 bg-rose-50 px-4 py-2 text-xs font-medium text-rose-800 hover:bg-rose-100 whitespace-nowrap"
            >
              Dispatch from {app === 'N' ? 'North' : app === 'S' ? 'South' : app === 'E' ? 'East' : 'West'} Approach
            </button>
          ))}
        </div>
      </div>

      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <h2 className="mb-3 text-sm font-semibold text-slate-900">
          Active Emergency Corridor Tracking
        </h2>
        {activeEv ? (
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6 font-mono tabular-nums">
            <div>
              <div className="font-sans text-xs text-slate-500">Vehicle ID</div>
              <div className="mt-1 text-lg font-semibold text-rose-700">{activeEv.vehicleId}</div>
            </div>
            <div>
              <div className="font-sans text-xs text-slate-500">Approach / Lane</div>
              <div className="mt-1 text-lg font-semibold text-slate-900">
                {activeEv.approach} · Lane {activeEv.lane}
              </div>
            </div>
            <div>
              <div className="font-sans text-xs text-slate-500">Distance to Stop Line</div>
              <div className="mt-1 text-lg font-semibold text-slate-900">
                {activeEv.distanceMeters.toFixed(1)} m
              </div>
            </div>
            <div>
              <div className="font-sans text-xs text-slate-500">Estimated ETA</div>
              <div className="mt-1 text-lg font-semibold text-slate-900">
                {activeEv.etaSec.toFixed(1)} s
              </div>
            </div>
            <div>
              <div className="font-sans text-xs text-slate-500">Measured Delay</div>
              <div className="mt-1 text-lg font-semibold text-slate-900">
                {activeEv.delaySec.toFixed(1)} s
              </div>
            </div>
            <div>
              <div className="font-sans text-xs text-slate-500">Preemption Status</div>
              <div className="mt-1 font-sans text-xs font-semibold text-emerald-700 capitalize">
                {activeEv.status}
              </div>
              <div className="mt-0.5 font-sans text-[11px] text-slate-600">
                {activeEv.signalAction}
              </div>
            </div>
          </div>
        ) : (
          <p className="text-xs text-slate-500">
            No emergency vehicle currently in network. Dispatch one above to observe live preemption in SUMO and the 3D Digital Twin.
          </p>
        )}
      </div>

      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <h2 className="mb-3 text-sm font-semibold text-slate-900">
          Emergency Clearance Log
        </h2>
        {history.length === 0 ? (
          <p className="text-xs text-slate-500">No completed emergency clearances logged yet.</p>
        ) : (
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 font-medium">Vehicle ID</th>
                <th className="py-2 font-medium">Route</th>
                <th className="py-2 font-medium">Signal Action</th>
                <th className="py-2 font-medium text-right">Spawn t</th>
                <th className="py-2 font-medium text-right">Clear t</th>
                <th className="py-2 font-medium text-right">Measured Delay</th>
                <th className="py-2 font-medium text-right">Est. Time Saved</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {history.map((e) => (
                <tr key={e.vehicleId}>
                  <td className="py-2 font-semibold text-rose-700">{e.vehicleId}</td>
                  <td className="py-2 font-sans text-slate-800">{e.approach} Corridor</td>
                  <td className="py-2 font-sans text-slate-700">{e.signalAction}</td>
                  <td className="py-2 text-right text-slate-600">{e.spawnSimTime}s</td>
                  <td className="py-2 text-right text-slate-600">{e.clearSimTime ?? '—'}s</td>
                  <td className="py-2 text-right font-semibold text-slate-900">{e.delaySec}s</td>
                  <td className="py-2 text-right font-semibold text-emerald-700">
                    +{e.estimatedTimeSavedSec}s
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};

interface WeatherScenariosPageProps {
  frame: SimulationTickFrame | null;
  evaluationArtifacts: EvaluationArtifacts | null;
  onUpdateConfig: (patch: Partial<SimulationConfig>) => void;
}

export const WeatherScenariosPage: React.FC<WeatherScenariosPageProps> = ({
  frame,
  evaluationArtifacts,
  onUpdateConfig,
}) => {
  const wp = frame?.weatherPhysics;
  const empirical = evaluationArtifacts?.weatherEmergencyReport?.weather_analysis?.empirical_and_params;

  const profiles: { id: WeatherCondition; title: string; summary: string; speed: string; decel: string; headway: string; co2: string }[] = [
    {
      id: 'clear',
      title: 'Clear Dry Conditions',
      summary: 'Nominal pavement friction, 10 km visibility, baseline SUMO free-flow speeds.',
      speed: '100% v₀',
      decel: '100% b',
      headway: '1.00× τ',
      co2: '1.00× load',
    },
    {
      id: 'rain',
      title: 'Heavy Rainfall (14.2 mm/h)',
      summary: 'Wet asphalt reduces TraCI deceleration, caps edge speed at 78%, widens headway by 32%, and adds emission drag.',
      speed: '78% v₀',
      decel: '72% b',
      headway: '1.32× τ',
      co2: '1.14× load',
    },
    {
      id: 'fog',
      title: 'Dense Fog (160 m Visibility)',
      summary: 'Low visibility limits edge speed to 62% and extends headway τ by 45%, triggering longer green platoon clearance.',
      speed: '62% v₀',
      decel: '80% b',
      headway: '1.45× τ',
      co2: '1.08× load',
    },
  ];

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 pb-4">
        <h1 className="text-xl font-semibold tracking-tight text-slate-900">
          Weather-Aware Physics &amp; Signal Adaptation
        </h1>
        <p className="mt-1 text-xs text-slate-500">
          Clearly separates calibrated SUMO scenario physics (`setMaxSpeed`, `setDecel`, `setTau`, `setImperfection`) from offline measured dataset observations.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {profiles.map((p) => {
          const active = frame?.config.weather === p.id;
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => onUpdateConfig({ weather: p.id })}
              className={`rounded-lg border p-5 text-left transition-colors ${
                active
                  ? 'border-blue-700 bg-blue-50/70'
                  : 'border-slate-200 bg-white hover:bg-slate-50'
              }`}
            >
              <div className="flex items-baseline justify-between">
                <h2 className="text-sm font-semibold text-slate-900">{p.title}</h2>
                <span className="font-mono text-xs text-blue-700">
                  {active ? 'Active' : 'Activate'}
                </span>
              </div>
              <p className="mt-2 text-xs text-slate-600 leading-relaxed">{p.summary}</p>
              <div className="mt-4 grid grid-cols-2 gap-2 border-t border-slate-200/80 pt-3 font-mono text-xs tabular-nums text-slate-700">
                <div>Speed Cap: {p.speed}</div>
                <div>Braking: {p.decel}</div>
                <div>Headway: {p.headway}</div>
                <div>Emission: {p.co2}</div>
              </div>
            </button>
          );
        })}
      </div>

      {wp && (
        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">
            Active SUMO Physical Weather Parameters (`frame.weatherPhysics`)
          </h2>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-5 font-mono tabular-nums">
            <div>
              <div className="font-sans text-xs text-slate-500">Precipitation</div>
              <div className="mt-1 text-xl font-semibold text-slate-900">{wp.precipitationMmH} mm/h</div>
            </div>
            <div>
              <div className="font-sans text-xs text-slate-500">Visibility</div>
              <div className="mt-1 text-xl font-semibold text-slate-900">{wp.visibilityMeters} m</div>
            </div>
            <div>
              <div className="font-sans text-xs text-slate-500">Speed Factor</div>
              <div className="mt-1 text-xl font-semibold text-slate-900">{wp.speedLimitFactor}×</div>
            </div>
            <div>
              <div className="font-sans text-xs text-slate-500">Headway Factor</div>
              <div className="mt-1 text-xl font-semibold text-slate-900">{wp.headwayFactor}×</div>
            </div>
            <div>
              <div className="font-sans text-xs text-slate-500">Emission Drag</div>
              <div className="mt-1 text-xl font-semibold text-slate-900">{wp.emissionFactor}×</div>
            </div>
          </div>
        </div>
      )}

      {empirical && (
        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">
            Measured Weather Dataset Observations vs. Configured SUMO Scenario Parameters
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 font-medium">Condition</th>
                  <th className="py-2 font-medium text-right">Empirical Samples</th>
                  <th className="py-2 font-medium text-right">Dataset Avg Speed</th>
                  <th className="py-2 font-medium text-right">Dataset Avg Wait</th>
                  <th className="py-2 font-medium text-right">SUMO Speed Cap</th>
                  <th className="py-2 font-medium text-right">SUMO Headway</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {(['clear', 'rain', 'fog'] as const).map((k) => {
                  const row = empirical[k];
                  const cfg = (row?.configured_sumo_params as Record<string, number>) ?? {};
                  return (
                    <tr key={k}>
                      <td className="py-2 font-sans font-semibold capitalize text-slate-900">{k}</td>
                      <td className="py-2 text-right text-slate-700">{String(row?.empirical_samples ?? 0)}</td>
                      <td className="py-2 text-right text-slate-700">{String(row?.empirical_avg_speed_kmh ?? '—')} km/h</td>
                      <td className="py-2 text-right text-slate-700">{String(row?.empirical_avg_wait_s ?? '—')} s</td>
                      <td className="py-2 text-right font-semibold text-blue-700">{String(cfg.speed_limit_factor ?? '—')}×</td>
                      <td className="py-2 text-right font-semibold text-slate-900">{String(cfg.headway_factor ?? '—')}×</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};

interface PollutionAnalyticsPageProps {
  frame: SimulationTickFrame | null;
  telemetryHistory: TelemetryHistoryPoint[];
  analytics: AnalyticsSnapshot | null;
  evaluationArtifacts: EvaluationArtifacts | null;
  apiBase: string;
  onRefreshAnalytics: () => void;
}

export const PollutionAnalyticsPage: React.FC<PollutionAnalyticsPageProps> = ({
  frame,
  telemetryHistory,
  analytics,
  evaluationArtifacts,
  onRefreshAnalytics,
}) => {
  const em = frame?.emissions;
  const s = frame?.summary;
  const benchRows = evaluationArtifacts?.benchmark?.rows ?? [];
  const topEmitters = [...(frame?.vehicles ?? [])]
    .sort((a, b) => b.co2RateGps - a.co2RateGps)
    .slice(0, 10);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Traffic Performance &amp; HBEFA3 Emissions Analytics
          </h1>
          <p className="mt-1 text-xs text-slate-500">
            Unified analytics across live SUMO telemetry, SQLAlchemy persisted historical runs ({analytics?.database ?? 'sqlite_fallback'}), and multi-controller emissions, waiting time, queue length, and throughput.
          </p>
        </div>
        <button
          type="button"
          onClick={onRefreshAnalytics}
          className="rounded-md border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          Refresh /api/analytics
        </button>
      </div>

      {/* Live KPI + DB Aggregates Strip */}
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Waiting Time (Live)</div>
          <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
            {s ? s.avgWaitingTimeSec.toFixed(2) : '—'}
            <span className="ml-1 text-xs font-normal text-slate-400">s</span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-500">
            DB Avg: {analytics?.aggregateRuns?.avgWaitSec?.toFixed(2) ?? '—'} s
          </div>
        </div>
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Queue Length (Live)</div>
          <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
            {s ? s.totalQueue : '—'}
            <span className="ml-1 text-xs font-normal text-slate-400">veh</span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-500">
            Speed: {s ? s.avgSpeedKmh.toFixed(1) : '—'} km/h
          </div>
        </div>
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Throughput (Live)</div>
          <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-emerald-700">
            {s ? Math.round(s.throughputVph) : '—'}
            <span className="ml-1 text-xs font-normal text-slate-400">vph</span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-500">
            Total: {s?.throughputTotal ?? 0} veh
          </div>
        </div>
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">CO₂ Rate</div>
          <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
            {em ? em.co2RateGps.toFixed(1) : '—'}
            <span className="ml-1 text-xs font-normal text-slate-400">g/s</span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-500">
            Cum: {em ? em.cumulativeCo2Kg.toFixed(3) : '0.000'} kg · NOx: {em?.cumulativeNoxG !== undefined ? em.cumulativeNoxG.toFixed(2) : '0.00'} g
          </div>
        </div>
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Fuel Rate</div>
          <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
            {em ? em.fuelRateMlps.toFixed(1) : '—'}
            <span className="ml-1 text-xs font-normal text-slate-400">mL/s</span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-500">
            Cum: {em ? em.cumulativeFuelL.toFixed(3) : '0.000'} L
          </div>
        </div>
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">DB Persisted Rows</div>
          <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
            {analytics?.counts?.traffic_metrics ?? 0}
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-500">
            Runs: {analytics?.counts?.simulation_runs ?? 0} · Pred: {analytics?.counts?.predictions ?? 0}
          </div>
        </div>
      </div>

      {/* Historical Time-Series Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <div className="mb-3 flex items-baseline justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              Historical Waiting Time, Queue Length &amp; Throughput
            </h2>
            <span className="text-xs font-mono text-slate-500">Live SUMO stream</span>
          </div>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={telemetryHistory}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="simTime" tick={{ fontSize: 11 }} unit="s" stroke="#94a3b8" />
                <YAxis yAxisId="left" tick={{ fontSize: 11 }} stroke="#1d4ed8" />
                <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 11 }} stroke="#059669" />
                <Tooltip contentStyle={{ fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line yAxisId="left" type="monotone" dataKey="avgWaitingTimeSec" name="Avg Wait (s)" stroke="#1d4ed8" strokeWidth={2} dot={false} isAnimationActive={false} />
                <Line yAxisId="left" type="monotone" dataKey="totalQueue" name="Queue (veh)" stroke="#d97706" strokeWidth={2} dot={false} isAnimationActive={false} />
                <Line yAxisId="right" type="monotone" dataKey="throughputVph" name="Throughput (vph)" stroke="#059669" strokeWidth={2} dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <div className="mb-3 flex items-baseline justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              Instantaneous CO₂ &amp; Fuel Emissions Trajectory
            </h2>
            <span className="text-xs font-mono text-slate-500">g/s · mL/s</span>
          </div>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={telemetryHistory}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="simTime" tick={{ fontSize: 11 }} unit="s" stroke="#94a3b8" />
                <YAxis tick={{ fontSize: 11 }} stroke="#94a3b8" />
                <Tooltip contentStyle={{ fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Area type="monotone" dataKey="co2RateGps" name="CO₂ (g/s)" stroke="#dc2626" fill="#dc2626" fillOpacity={0.12} strokeWidth={2} isAnimationActive={false} />
                <Area type="monotone" dataKey="fuelRateMlps" name="Fuel (mL/s)" stroke="#d97706" fill="#d97706" fillOpacity={0.1} strokeWidth={2} isAnimationActive={false} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Controller Comparison Chart (from verified SUMO benchmark) */}
      {benchRows.length > 0 && (
        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <div className="mb-3 flex items-baseline justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              Multi-Controller Performance Comparison (Native SUMO Benchmark)
            </h2>
            <span className="text-xs font-mono text-slate-500">
              Waiting Time (s) · Queue (veh) · CO₂ (kg)
            </span>
          </div>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={benchRows}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="controller" tick={{ fontSize: 11 }} stroke="#94a3b8" />
                <YAxis tick={{ fontSize: 11 }} stroke="#94a3b8" />
                <Tooltip contentStyle={{ fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="waitingTimeMean" name="Wait (s)" fill="#1d4ed8" radius={[3, 3, 0, 0]} />
                <Bar dataKey="queueMean" name="Queue (veh)" fill="#d97706" radius={[3, 3, 0, 0]} />
                <Bar dataKey="co2KgMean" name="CO₂ (kg)" fill="#dc2626" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Live Per-Vehicle Top Emitters */}
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <h2 className="mb-3 text-sm font-semibold text-slate-900">
          Live Per-Vehicle Highest Emission Telemetry
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 font-medium">Vehicle ID</th>
                <th className="py-2 font-medium">Class</th>
                <th className="py-2 font-medium">Approach</th>
                <th className="py-2 font-medium text-right">Speed (m/s)</th>
                <th className="py-2 font-medium text-right">Accel (m/s²)</th>
                <th className="py-2 font-medium text-right">Wait (s)</th>
                <th className="py-2 font-medium text-right">CO₂ (g/s)</th>
                <th className="py-2 font-medium text-right">Fuel (mL/s)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {topEmitters.map((v) => (
                <tr key={v.id}>
                  <td className="py-2 font-medium text-slate-900">{v.id}</td>
                  <td className="py-2 font-sans capitalize text-slate-700">{v.type}</td>
                  <td className="py-2 text-slate-700">{v.approach} · L{v.lane}</td>
                  <td className="py-2 text-right text-slate-700">{v.speed.toFixed(1)}</td>
                  <td className="py-2 text-right text-slate-700">{v.acceleration.toFixed(2)}</td>
                  <td className="py-2 text-right text-slate-700">{v.waitingTime.toFixed(1)}</td>
                  <td className="py-2 text-right font-semibold text-rose-700">{v.co2RateGps.toFixed(2)}</td>
                  <td className="py-2 text-right text-slate-700">{v.fuelRateMlps.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
