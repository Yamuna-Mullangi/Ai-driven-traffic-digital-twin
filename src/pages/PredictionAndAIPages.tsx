import React, { useEffect, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { RoadGraphViz } from '../components/RoadGraphViz.tsx';
import { EvaluationArtifacts } from '../hooks/useTrafficTwin.ts';
import {
  ControllerType,
  DatasetArtifactInfo,
  ExplainableDecision,
  GNNTrainingStatus,
  LSTMModelStatus,
  RLTrainingStatus,
  SimulationConfig,
  SimulationTickFrame,
  TelemetryHistoryPoint,
} from '../shared/types.ts';

interface TrafficPredictionPageProps {
  frame: SimulationTickFrame | null;
  telemetryHistory: TelemetryHistoryPoint[];
  lstm: LSTMModelStatus | null;
  datasets: DatasetArtifactInfo[];
  apiBase: string;
  isDemoMode: boolean;
  evaluationArtifacts: EvaluationArtifacts | null;
  onLstmUpdated: (status: LSTMModelStatus) => void;
  onExperimentRecorded: () => void;
}

export const TrafficPredictionPage: React.FC<TrafficPredictionPageProps> = ({
  frame,
  telemetryHistory,
  lstm,
  datasets,
  apiBase,
  isDemoMode,
  evaluationArtifacts,
  onLstmUpdated,
  onExperimentRecorded,
}) => {
  const [epochs, setEpochs] = useState(32);
  const [seed, setSeed] = useState(42);
  const [csvText, setCsvText] = useState('');
  const [training, setTraining] = useState(false);
  const [inferring, setInferring] = useState(false);
  const [livePredictOut, setLivePredictOut] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleLivePredict = async () => {
    setInferring(true);
    setError(null);
    try {
      const res = await fetch(`${apiBase}/api/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ history: [] }),
      });
      if (!res.ok) {
        const txt = await res.text();
        throw new Error(`HTTP ${res.status}: ${txt.slice(0, 120)}`);
      }
      setLivePredictOut(await res.json());
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Prediction request failed');
    } finally {
      setInferring(false);
    }
  };

  const handleTrain = async () => {
    setTraining(true);
    setError(null);
    try {
      const res = await fetch(`${apiBase}/api/lstm/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epochs, seed, csvText }),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data.error || data.detail || 'Training endpoint unavailable');
      } else if (data.lstm) {
        onLstmUpdated(data.lstm);
        onExperimentRecorded();
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Network error');
    } finally {
      setTraining(false);
    }
  };

  const handleCsvUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setCsvText(reader.result);
      }
    };
    reader.readAsText(file);
  };

  const liveForecasts = frame?.lstmLiveForecasts ?? lstm?.liveForecasts ?? [];
  const pemsHorizons = evaluationArtifacts?.pemsBayHorizonReport?.per_horizon_test_metrics_mph ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            LSTM Traffic Prediction &amp; Multi-Horizon Forecasting
          </h1>
          <p className="mt-1 text-xs text-slate-500">
            Streams historical SUMO corridor trajectories alongside live rolling PyTorch LSTM forecasts (+5s / +15s / +30s) and offline held-out evaluation vs Persistence, MA-6, and Linear AR baselines.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={inferring}
            onClick={handleLivePredict}
            className="rounded-md bg-blue-700 px-3.5 py-2 text-xs font-medium text-white hover:bg-blue-800 disabled:opacity-50"
          >
            {inferring ? 'Predicting...' : 'Run Live /api/predict'}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs font-medium text-rose-800">
          {error}
        </div>
      )}

      {/* Section 1: LIVE SUMO Historical Traffic & Live Rolling LSTM Forecasts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7 rounded-lg border border-slate-200 bg-white p-4">
          <div className="mb-3 flex items-baseline justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              Historical Live Traffic Trajectory ({isDemoMode ? 'Demo Stream' : 'SUMO TraCI'})
            </h2>
            <span className="text-xs font-mono text-slate-500">
              {telemetryHistory.length} samples · t = {frame ? frame.simTime.toFixed(1) : '0.0'} s
            </span>
          </div>
          {telemetryHistory.length > 0 ? (
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={telemetryHistory}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="simTime" tick={{ fontSize: 11 }} unit="s" stroke="#94a3b8" />
                  <YAxis yAxisId="left" tick={{ fontSize: 11 }} stroke="#1d4ed8" />
                  <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 11 }} stroke="#059669" />
                  <Tooltip contentStyle={{ fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line yAxisId="left" type="monotone" dataKey="activeVehicles" name="Active Vehicles" stroke="#1d4ed8" strokeWidth={2} dot={false} isAnimationActive={false} />
                  <Line yAxisId="left" type="monotone" dataKey="totalQueue" name="Total Queue (veh)" stroke="#d97706" strokeWidth={2} dot={false} isAnimationActive={false} />
                  <Line yAxisId="right" type="monotone" dataKey="avgSpeedKmh" name="Avg Speed (km/h)" stroke="#059669" strokeWidth={2} dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-60 items-center justify-center text-xs text-slate-500">
              Awaiting historical traffic samples from WebSocket...
            </div>
          )}
        </div>

        <div className="lg:col-span-5 rounded-lg border border-slate-200 bg-white p-4 space-y-3">
          <div className="flex items-baseline justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              Live Closed-Loop LSTM Forecast ({isDemoMode ? 'Demo' : 'SUMO TraCI'})
            </h2>
            <span className="font-mono text-[11px] text-emerald-700">
              {lstm?.trained ? 'Checkpoint Active' : 'Pending'}
            </span>
          </div>
          {liveForecasts.length > 0 ? (
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 font-medium">Horizon</th>
                  <th className="py-2 font-medium text-right">Pred Veh</th>
                  <th className="py-2 font-medium text-right">Pred N/S Q</th>
                  <th className="py-2 font-medium text-right">Pred E/W Q</th>
                  <th className="py-2 font-medium text-right">Pred Speed</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {liveForecasts.map((f) => (
                  <tr key={f.horizonMin}>
                    <td className="py-2 font-sans font-medium text-slate-900">
                      +{Math.round(f.horizonMin * 60)}s
                    </td>
                    <td className="py-2 text-right font-semibold text-slate-900">
                      {f.predictedTotalVehicles.toFixed(1)}
                    </td>
                    <td className="py-2 text-right text-blue-700">{f.predictedNsQueue.toFixed(1)}</td>
                    <td className="py-2 text-right text-amber-700">{f.predictedEwQueue.toFixed(1)}</td>
                    <td className="py-2 text-right text-slate-700">
                      {f.predictedAvgSpeedKmh.toFixed(1)} km/h
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="py-6 text-xs text-slate-500">
              Accumulating 6 consecutive SUMO windows (2s each) for live LSTM inference...
            </p>
          )}
          {livePredictOut && (
            <div className="rounded border border-blue-200 bg-blue-50/70 p-2.5 text-[11px] font-mono text-slate-700">
              Latest `/api/predict` response at t={String(livePredictOut.simTime)}s · GNN Spatial N/S={(livePredictOut.gnn as Record<string, number>)?.nsSpatialScore} · E/W={(livePredictOut.gnn as Record<string, number>)?.ewSpatialScore}
            </div>
          )}
          <div className="border-t border-slate-100 pt-2 text-[11px] text-slate-500">
            Current actual intersection state: <span className="font-mono text-slate-800">{frame?.summary.activeVehicles ?? 0} veh · Q={frame?.summary.totalQueue ?? 0} · {frame ? frame.summary.avgSpeedKmh.toFixed(1) : '0.0'} km/h</span>
          </div>
        </div>
      </div>

      {/* Section 2: Dataset Provenance & Training */}
      {datasets.length > 0 && (
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="mb-2 flex items-baseline justify-between">
            <h2 className="text-xs font-semibold text-slate-900">
              Forecasting Datasets (Strict Chronological Splits · Zero Future Leakage)
            </h2>
            <span className="text-xs text-slate-500">Highway PEMS-BAY separated from SUMO J0</span>
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3 text-xs">
            {datasets.map((ds) => (
              <div key={ds.id} className="border-t border-slate-100 pt-2">
                <div className="font-semibold text-slate-900">{ds.name}</div>
                <div className="mt-0.5 text-[11px] text-slate-600">{ds.purpose}</div>
                <div className="mt-1 flex items-center justify-between font-mono text-[11px] text-slate-500">
                  <span>{ds.rowCount > 0 ? `${ds.rowCount} rows on disk` : 'Processed NPZ active'}</span>
                  {ds.id !== 'dataset_a' && ds.rowCount > 0 && (
                    <a
                      href={`${apiBase}/api/datasets/${ds.id}/download`}
                      className="font-sans font-medium text-blue-700 hover:underline"
                    >
                      Download CSV
                    </a>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {isDemoMode && (
        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12 items-end">
            <div className="lg:col-span-2">
              <label className="block text-xs font-medium text-slate-700 mb-1">Epochs</label>
              <input
                type="number"
                min={5}
                max={60}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full rounded-md border border-slate-300 px-3 py-2 font-mono text-xs tabular-nums"
              />
            </div>
            <div className="lg:col-span-2">
              <label className="block text-xs font-medium text-slate-700 mb-1">Seed</label>
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
                className="w-full rounded-md border border-slate-300 px-3 py-2 font-mono text-xs tabular-nums"
              />
            </div>
            <div className="lg:col-span-5">
              <label className="block text-xs font-medium text-slate-700 mb-1">Optional CSV Upload</label>
              <input type="file" accept=".csv,.txt" onChange={handleCsvUpload} className="block w-full text-xs text-slate-600" />
            </div>
            <div className="lg:col-span-3 flex justify-end">
              <button
                type="button"
                disabled={training}
                onClick={handleTrain}
                className="w-full rounded-md bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
              >
                {training ? 'Training...' : 'Retrain Demo LSTM'}
              </button>
            </div>
          </div>
          {csvText && (
            <button type="button" onClick={() => setCsvText('')} className="mt-2 text-xs text-rose-600 hover:underline">
              Clear CSV
            </button>
          )}
        </div>
      )}

      {/* Section 3: Offline Held-Out Test Evaluation (Actual vs Predicted & Baselines) */}
      {lstm?.trained && (
        <>
          <div className="rounded-lg border border-slate-200 bg-white p-4">
            <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-sm font-semibold text-slate-900">
                Offline Evaluation (Held-Out Test Split · {lstm.datasetSource})
              </h2>
              <span className="font-mono text-xs text-slate-500">
                Train {lstm.trainSamples} / Val {lstm.valSamples} / Test {lstm.testSamples} windows
              </span>
            </div>
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
              <div>
                <div className="text-xs text-slate-500">Test MAE</div>
                <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
                  {lstm.metrics.mae?.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Test RMSE</div>
                <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
                  {lstm.metrics.rmse?.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Test MAPE</div>
                <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
                  {lstm.metrics.mape?.toFixed(2)}%
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Test R²</div>
                <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
                  {lstm.metrics.r2?.toFixed(4)}
                </div>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="mb-3 flex items-baseline justify-between">
                <h2 className="text-sm font-semibold text-slate-900">
                  Actual vs Predicted Comparison (Held-Out Test Windows)
                </h2>
                <span className="text-xs font-mono text-slate-500">SUMO vehicles (+5s)</span>
              </div>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={lstm.actualVsPredicted}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="step" tick={{ fontSize: 11 }} stroke="#94a3b8" />
                    <YAxis tick={{ fontSize: 11 }} stroke="#94a3b8" />
                    <Tooltip contentStyle={{ fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="actual" name="Actual" stroke="#0f172a" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="predicted" name="PyTorch LSTM Predicted" stroke="#1d4ed8" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="baselinePersistence" name="Persistence Baseline" stroke="#94a3b8" strokeDasharray="4 4" strokeWidth={1.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="mb-3 flex items-baseline justify-between">
                <h2 className="text-sm font-semibold text-slate-900">
                  Training &amp; Validation Loss Convergence
                </h2>
                <span className="text-xs font-mono text-slate-500">Normalized MSE per epoch</span>
              </div>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={lstm.lossHistory}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="epoch" tick={{ fontSize: 11 }} stroke="#94a3b8" />
                    <YAxis tick={{ fontSize: 11 }} stroke="#94a3b8" />
                    <Tooltip contentStyle={{ fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="trainLoss" name="Train MSE" stroke="#1d4ed8" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="valLoss" name="Validation MSE" stroke="#d97706" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {lstm.baselineComparison && lstm.baselineComparison.length > 0 && (
            <div className="rounded-lg border border-slate-200 bg-white p-5">
              <h2 className="mb-3 text-sm font-semibold text-slate-900">
                SUMO Intersection Forecasting Baselines (Held-Out Test Split)
              </h2>
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 font-medium">Forecasting Model</th>
                    <th className="py-2 font-medium text-right">MAE</th>
                    <th className="py-2 font-medium text-right">RMSE</th>
                    <th className="py-2 font-medium text-right">MAPE (%)</th>
                    <th className="py-2 font-medium text-right">R²</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {lstm.baselineComparison.map((row) => (
                    <tr key={row.model} className="hover:bg-slate-50">
                      <td className="py-2 font-sans font-medium text-slate-900">{row.model}</td>
                      <td className="py-2 text-right text-slate-700">{row.mae.toFixed(4)}</td>
                      <td className="py-2 text-right text-slate-700">{row.rmse.toFixed(4)}</td>
                      <td className="py-2 text-right text-slate-700">{row.mape.toFixed(2)}%</td>
                      <td className="py-2 text-right font-semibold text-slate-900">{row.r2.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {pemsHorizons.length > 0 && (
            <div className="rounded-lg border border-slate-200 bg-white p-5">
              <h2 className="mb-3 text-sm font-semibold text-slate-900">
                PEMS-BAY Highway Multi-Horizon Speed Forecast (5–60 min · Decoupled from J0 Control)
              </h2>
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 font-medium">Horizon</th>
                    <th className="py-2 font-medium text-right">Persistence MAE</th>
                    <th className="py-2 font-medium text-right">Residual LSTM MAE</th>
                    <th className="py-2 font-medium text-right">GCN-LSTM MAE</th>
                    <th className="py-2 font-medium text-right">Residual LSTM R²</th>
                    <th className="py-2 font-medium text-right">Best Model</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {pemsHorizons.map((h) => {
                    const p = h.persistence as Record<string, number> | undefined;
                    const r = h.residual_lstm as Record<string, number> | undefined;
                    const g = h.gcn_lstm as Record<string, number> | undefined;
                    return (
                      <tr key={String(h.horizon_min)} className="hover:bg-slate-50">
                        <td className="py-2 font-sans font-medium text-slate-900">+{String(h.horizon_min)} min</td>
                        <td className="py-2 text-right text-slate-700">{p?.mae?.toFixed(4) ?? '—'} mph</td>
                        <td className="py-2 text-right font-semibold text-blue-700">{r?.mae?.toFixed(4) ?? '—'} mph</td>
                        <td className="py-2 text-right text-slate-700">{g?.mae?.toFixed(4) ?? '—'} mph</td>
                        <td className="py-2 text-right text-slate-700">{r?.r2?.toFixed(4) ?? '—'}</td>
                        <td className="py-2 text-right font-sans font-semibold text-emerald-700">{String(h.best_model_by_mae ?? '—')}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </div>
  );
};

interface AIOptimizationPageProps {
  frame: SimulationTickFrame | null;
  gnnTraining: GNNTrainingStatus | null;
  rl: RLTrainingStatus | null;
  decisions: ExplainableDecision[];
  apiBase: string;
  isDemoMode: boolean;
  onOptimizeNow: () => Promise<Record<string, unknown>>;
  onGnnUpdated: (status: GNNTrainingStatus) => void;
  onRlUpdated: (rl: RLTrainingStatus) => void;
  onUpdateConfig: (patch: Partial<SimulationConfig>) => void;
  onExperimentRecorded: () => void;
}

export const AIOptimizationPage: React.FC<AIOptimizationPageProps> = ({
  frame,
  gnnTraining,
  rl,
  decisions,
  apiBase,
  isDemoMode,
  onOptimizeNow,
  onGnnUpdated,
  onRlUpdated,
  onUpdateConfig,
  onExperimentRecorded,
}) => {
  const [trainTarget, setTrainTarget] = useState<'dqn' | 'ppo' | 'gnn_ppo'>('gnn_ppo');
  const [episodes, setEpisodes] = useState(8);
  const [trainingRl, setTrainingRl] = useState(false);
  const [trainingGnn, setTrainingGnn] = useState(false);
  const [optimizing, setOptimizing] = useState(false);
  const [optResult, setOptResult] = useState<Record<string, unknown> | null>(null);
  const [optError, setOptError] = useState<string | null>(null);

  const handleRunOptimize = async () => {
    setOptimizing(true);
    setOptError(null);
    try {
      const data = await onOptimizeNow();
      setOptResult(data);
    } catch (e) {
      setOptError(e instanceof Error ? e.message : 'Optimization call failed');
    } finally {
      setOptimizing(false);
    }
  };

  const handleTrainGNN = async () => {
    setTrainingGnn(true);
    setOptError(null);
    try {
      const res = await fetch(`${apiBase}/api/gnn/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epochs: 28, seed: 42 }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data.gnnTraining) onGnnUpdated(data.gnnTraining);
      onExperimentRecorded();
    } catch (e) {
      setOptError(e instanceof Error ? e.message : 'GNN training unavailable');
    } finally {
      setTrainingGnn(false);
    }
  };

  const handleTrainRL = async () => {
    setTrainingRl(true);
    setOptError(null);
    try {
      const res = await fetch(`${apiBase}/api/rl/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          controller: trainTarget,
          episodes,
          episodeDurationSec: 90,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data.rl) onRlUpdated(data.rl);
      onExperimentRecorded();
    } catch (e) {
      setOptError(e instanceof Error ? e.message : 'RL training unavailable');
    } finally {
      setTrainingRl(false);
    }
  };

  const controllers: { id: ControllerType; label: string; desc: string }[] = [
    { id: 'fixed_time', label: 'Fixed-Time', desc: 'Deterministic 28s green / 3.0s yellow + 1s all-red' },
    { id: 'actuated', label: 'Actuated Rule', desc: 'Queue-pressure extension and gap-out logic' },
    { id: 'dqn', label: 'DQN', desc: `Q-Network baseline (${rl?.dqnEpisodes ?? 0} ep)` },
    { id: 'ppo', label: 'PPO', desc: `PPO Actor-Critic baseline (${rl?.ppoEpisodes ?? 0} ep)` },
    { id: 'gnn_ppo', label: 'GNN + LSTM + PPO', desc: `Integrated 18-D S(t) policy (${rl?.gnnPpoEpisodes ?? 0} ep)` },
  ];

  const latestDec = decisions[0];
  const sig = frame?.signal;
  const activeOptDec = (optResult?.decision as ExplainableDecision | undefined) ?? latestDec;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Adaptive Signal Optimization: Integrated LSTM-GNN-PPO
          </h1>
          <p className="mt-1 text-xs text-slate-500">
            Closed-loop policy executing S(t) = [X(t), L(t), G(t), W(t), E(t)] on Eclipse SUMO TraCI with yellow/all-red safety enforcement and XAI attribution.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs font-mono tabular-nums text-slate-600">
          <span>
            GNN: {gnnTraining?.trained ? `Verified (Val RMSE ${gnnTraining.initialValRmse} → ${gnnTraining.finalValRmse})` : 'Untrained'}
          </span>
          {!isDemoMode && (
            <button
              type="button"
              disabled={optimizing}
              onClick={handleRunOptimize}
              className="rounded-md bg-blue-700 px-3.5 py-2 font-sans text-xs font-medium text-white hover:bg-blue-800 disabled:opacity-50"
            >
              {optimizing ? 'Optimizing...' : 'Step & Optimize Now (/api/optimize)'}
            </button>
          )}
          {isDemoMode && (
            <button
              type="button"
              disabled={trainingGnn}
              onClick={handleTrainGNN}
              className="rounded-md border border-slate-300 bg-white px-3 py-1.5 font-sans text-xs font-medium text-slate-800 hover:bg-slate-50 disabled:opacity-50"
            >
              {trainingGnn ? 'Training GCN...' : 'Train 2-Layer GCN'}
            </button>
          )}
        </div>
      </div>

      {optError && (
        <div className="rounded-md border border-rose-200 bg-rose-50 px-4 py-2 text-xs font-medium text-rose-800">
          {optError}
        </div>
      )}

      {/* Active Controller Switcher + Ablation Feature Toggles */}
      <div className="space-y-3">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {controllers.map((c) => {
            const active = frame?.config.controller === c.id;
            return (
              <button
                key={c.id}
                type="button"
                onClick={() => onUpdateConfig({ controller: c.id })}
                className={`rounded-lg border p-3.5 text-left transition-colors ${
                  active
                    ? 'border-blue-700 bg-blue-50/70 text-slate-900'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                <div className="text-xs font-semibold text-slate-900">{c.label}</div>
                <div className="mt-1 text-[11px] text-slate-500 leading-snug">{c.desc}</div>
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-4 rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-xs">
          <span className="font-semibold text-slate-900">Integrated State Vector Switches:</span>
          <label className="inline-flex items-center gap-1.5 text-slate-700">
            <input
              type="checkbox"
              checked={frame?.config.useLstm ?? true}
              onChange={(e) => onUpdateConfig({ useLstm: e.target.checked })}
            />
            LSTM L(t)
          </label>
          <label className="inline-flex items-center gap-1.5 text-slate-700">
            <input
              type="checkbox"
              checked={frame?.config.useGnn ?? true}
              onChange={(e) => onUpdateConfig({ useGnn: e.target.checked })}
            />
            GNN G(t)
          </label>
          <label className="inline-flex items-center gap-1.5 text-slate-700">
            <input
              type="checkbox"
              checked={frame?.config.emergencyPriorityEnabled ?? true}
              onChange={(e) => onUpdateConfig({ emergencyPriorityEnabled: e.target.checked })}
            />
            Emergency Preemption E(t)
          </label>
          <span className="ml-auto font-mono text-[11px] text-slate-500">
            Inference: {optResult ? `${String(optResult.inferenceTimeMs)} ms (${String(optResult.activeVariant)})` : `${rl?.lastInferenceMs?.toFixed(2) ?? '0.00'} ms`}
          </span>
        </div>
      </div>

      {/* Live Traffic State, Selected Signal Action, Timing & Controller Explanation */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Selected Controller &amp; Action</div>
          <div className="mt-1 font-mono text-lg font-semibold text-blue-700">
            {activeOptDec?.action ?? 'AWAITING'}
          </div>
          <div className="mt-1 text-xs font-mono text-slate-600">
            Policy: {optResult ? String(optResult.activeVariant) : (frame?.config.controller ?? '—')}
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Signal Timing State</div>
          <div className="mt-1 font-mono text-lg font-semibold text-slate-900">
            {sig ? sig.phase.replace('_', ' ') : '—'}
          </div>
          <div className="mt-1 text-xs font-mono text-slate-600 tabular-nums">
            Elapsed {sig ? sig.phaseElapsedSec.toFixed(1) : '0.0'}s / Max {sig ? sig.phaseTargetSec.toFixed(0) : '45'}s · NS {sig?.nsColor?.toUpperCase() ?? '—'} · EW {sig?.ewColor?.toUpperCase() ?? '—'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Current Traffic State X(t)</div>
          <div className="mt-1 font-mono text-lg font-semibold text-slate-900 tabular-nums">
            Q={frame?.summary.totalQueue ?? 0} · {frame ? frame.summary.avgSpeedKmh.toFixed(1) : '0.0'} km/h
          </div>
          <div className="mt-1 text-xs font-mono text-slate-600 tabular-nums">
            NS={(frame?.approaches.N.queueLength ?? 0) + (frame?.approaches.S.queueLength ?? 0)} · EW={(frame?.approaches.E.queueLength ?? 0) + (frame?.approaches.W.queueLength ?? 0)} · {frame?.config.weather ?? 'clear'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs text-slate-500">Controller Explanation</div>
          <p className="mt-1 text-xs text-slate-700 leading-relaxed line-clamp-3">
            {activeOptDec?.reason ?? 'Run simulation or click Step & Optimize Now to inspect XAI decision reasoning.'}
          </p>
        </div>
      </div>

      <RoadGraphViz gnn={frame?.gnn ?? null} marlNetwork={frame?.marlNetwork ?? null} />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-5 rounded-lg border border-slate-200 bg-white p-5 space-y-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              {isDemoMode ? 'Online Demo RL Episode Trainer' : 'Trained PyTorch RL Agents Summary'}
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              {isDemoMode
                ? 'Executes multi-weather episodes in the in-process TS demo simulator.'
                : 'Loaded verified SUMO checkpoints from models/checkpoints/sumo_*_agent.pt and training histories from results/.'}
            </p>
          </div>

          {isDemoMode && (
            <>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">Target Agent</label>
                  <select
                    value={trainTarget}
                    onChange={(e) => setTrainTarget(e.target.value as 'dqn' | 'ppo' | 'gnn_ppo')}
                    className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-xs"
                  >
                    <option value="gnn_ppo">GNN + LSTM + PPO</option>
                    <option value="ppo">PPO (Actor-Critic)</option>
                    <option value="dqn">DQN (Q-Network)</option>
                  </select>
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">Episodes</label>
                  <input
                    type="number"
                    min={2}
                    max={20}
                    value={episodes}
                    onChange={(e) => setEpisodes(Number(e.target.value))}
                    className="w-full rounded-md border border-slate-300 px-3 py-2 font-mono text-xs tabular-nums"
                  />
                </div>
              </div>
              <button
                type="button"
                disabled={trainingRl}
                onClick={handleTrainRL}
                className="w-full rounded-md bg-blue-700 px-4 py-2.5 text-xs font-medium text-white hover:bg-blue-800 disabled:opacity-50"
              >
                {trainingRl ? 'Running Demo Episodes...' : `Train ${trainTarget.toUpperCase()} (${episodes} Ep)`}
              </button>
            </>
          )}

          <div className="border-t border-slate-100 pt-3 text-xs font-mono tabular-nums text-slate-700 space-y-1.5">
            <div>DQN Training Episodes: {rl?.dqnEpisodes ?? 0}</div>
            <div>PPO Training Episodes: {rl?.ppoEpisodes ?? 0}</div>
            <div>Full LSTM+GNN+PPO Episodes: {rl?.gnnPpoEpisodes ?? 0}</div>
          </div>
        </div>

        <div className="lg:col-span-7 rounded-lg border border-slate-200 bg-white p-5">
          <div className="mb-3 flex items-baseline justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              RL Training Episode Reward &amp; Avg Waiting Time
            </h2>
            <span className="text-xs font-mono text-slate-500">Observed training logs</span>
          </div>
          {rl && rl.rewardHistory.length > 0 ? (
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={rl.rewardHistory}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="episode" tick={{ fontSize: 11 }} stroke="#94a3b8" />
                  <YAxis yAxisId="left" tick={{ fontSize: 11 }} stroke="#1d4ed8" />
                  <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 11 }} stroke="#d97706" />
                  <Tooltip contentStyle={{ fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line yAxisId="left" type="monotone" dataKey="totalReward" name="Episode Reward" stroke="#1d4ed8" strokeWidth={2} />
                  <Line yAxisId="right" type="monotone" dataKey="avgWaitSec" name="Avg Wait (s)" stroke="#d97706" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-60 items-center justify-center text-xs text-slate-500">
              No RL training episode logs loaded.
            </div>
          )}
        </div>
      </div>

      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <div className="mb-3 flex items-baseline justify-between">
          <h2 className="text-sm font-semibold text-slate-900">
            Explainable AI Signal Decision Log
          </h2>
          <span className="text-xs text-slate-500">
            Derived directly from live queue, GNN spatial pressure, LSTM prediction, weather, and emergency state
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-medium">Sim Time</th>
                <th className="py-2 px-2 font-medium">Controller</th>
                <th className="py-2 px-2 font-medium">Action</th>
                <th className="py-2 px-2 font-medium">Queues (N/S vs E/W)</th>
                <th className="py-2 px-2 font-medium">GNN Pressure</th>
                <th className="py-2 pl-2 font-medium">Measured Explanation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {decisions.slice(0, 12).map((d) => (
                <tr key={d.id} className="align-top hover:bg-slate-50">
                  <td className="py-2.5 pr-3 font-mono tabular-nums text-slate-600 whitespace-nowrap">
                    {d.simTime.toFixed(1)}s
                  </td>
                  <td className="py-2.5 px-2 font-mono text-slate-700 whitespace-nowrap">{d.controller}</td>
                  <td className="py-2.5 px-2 font-mono font-semibold text-blue-800 whitespace-nowrap">{d.action}</td>
                  <td className="py-2.5 px-2 font-mono tabular-nums text-slate-700 whitespace-nowrap">
                    {d.factors.northQueue + d.factors.southQueue} vs {d.factors.eastQueue + d.factors.westQueue}
                  </td>
                  <td className="py-2.5 px-2 font-mono tabular-nums text-slate-700 whitespace-nowrap">
                    {d.factors.gnnSpatialPressureNs.toFixed(2)} / {d.factors.gnnSpatialPressureEw.toFixed(2)}
                  </td>
                  <td className="py-2.5 pl-2 text-slate-700 leading-relaxed">{d.reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
