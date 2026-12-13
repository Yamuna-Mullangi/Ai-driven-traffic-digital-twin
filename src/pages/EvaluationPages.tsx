import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { EvaluationArtifacts, ScenarioMeta } from '../hooks/useTrafficTwin.ts';
import {
  AblationRow,
  BenchmarkRow,
  DatasetArtifactInfo,
  ExperimentRecord,
  StatisticalComparison,
} from '../shared/types.ts';

interface ScenarioMatrixRow {
  scenario: string;
  weather: string;
  fixedWait: number;
  proposedWait: number;
  fixedCo2: number;
  proposedCo2: number;
  evDelayProposed: number;
}

interface ModelComparisonPageProps {
  scenarios: ScenarioMeta[];
  apiBase: string;
  isDemoMode: boolean;
  evaluationArtifacts: EvaluationArtifacts | null;
  experiments: ExperimentRecord[];
  onExperimentRecorded: () => void;
}

export const ModelComparisonPage: React.FC<ModelComparisonPageProps> = ({
  scenarios,
  apiBase,
  isDemoMode,
  evaluationArtifacts,
  experiments,
  onExperimentRecorded,
}) => {
  const [scenarioId, setScenarioId] = useState('peak_emergency');
  const [seedsInput, setSeedsInput] = useState('42, 108, 256, 512, 1024');
  const [durationSec, setDurationSec] = useState(90);
  const [runningBench, setRunningBench] = useState(false);
  const [runningAblation, setRunningAblation] = useState(false);
  const [benchRows, setBenchRows] = useState<BenchmarkRow[]>([]);
  const [statsRows, setStatsRows] = useState<StatisticalComparison[]>([]);
  const [ablationRows, setAblationRows] = useState<AblationRow[]>([]);
  const [allNineRows, setAllNineRows] = useState<ScenarioMatrixRow[]>([]);
  const [benchSource, setBenchSource] = useState<string>('');
  const [error, setError] = useState<string | null>(null);
  const [copiedLatex, setCopiedLatex] = useState(false);

  useEffect(() => {
    if (evaluationArtifacts) {
      if (evaluationArtifacts.benchmark?.rows) {
        setBenchRows(evaluationArtifacts.benchmark.rows);
        setBenchSource(evaluationArtifacts.benchmark.source ?? '');
      }
      if (evaluationArtifacts.benchmark?.stats) setStatsRows(evaluationArtifacts.benchmark.stats);
      if (evaluationArtifacts.ablation?.rows) setAblationRows(evaluationArtifacts.ablation.rows);
      if (Array.isArray(evaluationArtifacts.allNineScenarios)) {
        setAllNineRows(evaluationArtifacts.allNineScenarios);
      }
      return;
    }

    fetch(`${apiBase}/api/evaluation-artifacts`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((data) => {
        if (data.benchmark?.rows) {
          setBenchRows(data.benchmark.rows);
          setBenchSource(data.benchmark.source ?? '');
        }
        if (data.benchmark?.stats) setStatsRows(data.benchmark.stats);
        if (data.ablation?.rows) setAblationRows(data.ablation.rows);
        if (Array.isArray(data.allNineScenarios)) setAllNineRows(data.allNineScenarios);
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : 'Unable to fetch evaluation artifacts');
      });
  }, [apiBase, evaluationArtifacts]);

  const parseSeeds = () =>
    seedsInput
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => !Number.isNaN(n) && n > 0);

  const runBenchmark = async () => {
    setRunningBench(true);
    setError(null);
    try {
      const endpoint = isDemoMode ? '/api/benchmark' : `${apiBase}/api/benchmarks`;
      const res = await fetch(
        endpoint,
        isDemoMode
          ? {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ scenarioId, seeds: parseSeeds(), durationSec }),
            }
          : { method: 'GET' }
      );
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (Array.isArray(data.rows)) {
        setBenchRows(data.rows);
        setStatsRows(data.stats ?? []);
      } else if (Array.isArray(data.benchmarks)) {
        setBenchSource('SQLAlchemy benchmark_results table (results/native_sumo_benchmark.json)');
      }
      onExperimentRecorded();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Benchmark query failed');
    } finally {
      setRunningBench(false);
    }
  };

  const runAblation = async () => {
    setRunningAblation(true);
    setError(null);
    try {
      if (isDemoMode) {
        const res = await fetch('/api/ablation', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ scenarioId, seeds: parseSeeds(), durationSec }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        setAblationRows(data.rows ?? []);
      } else {
        const res = await fetch(`${apiBase}/api/controller/ablation`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
      }
      onExperimentRecorded();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Ablation query failed');
    } finally {
      setRunningAblation(false);
    }
  };

  const copyLatexTable = () => {
    if (benchRows.length === 0) return;
    const header = `\\begin{table}[t]\n\\centering\n\\caption{Multi-Seed Controller Benchmark (${scenarioId})}\n\\begin{tabular}{lccccc}\n\\hline\nController & Wait (s) & Queue (veh) & Speed (km/h) & Throughput & CO$_2$ (kg) \\\\\n\\hline`;
    const body = benchRows
      .map(
        (r) =>
          `${r.label} & $${r.waitingTimeMean} \\pm ${r.waitingTimeStd}$ & $${r.queueMean} \\pm ${r.queueStd}$ & $${r.avgSpeedMean}$ & $${r.throughputMean}$ & $${r.co2KgMean}$ \\\\`
      )
      .join('\n');
    const footer = `\\hline\n\\end{tabular}\n\\end{table}`;
    navigator.clipboard.writeText(`${header}\n${body}\n${footer}`);
    setCopiedLatex(true);
    setTimeout(() => setCopiedLatex(false), 2500);
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 pb-4">
        <h1 className="text-xl font-semibold tracking-tight text-slate-900">
          Experiment Comparison, Multi-Seed SUMO Benchmarks &amp; Ablation
        </h1>
        <p className="mt-1 text-xs text-slate-500">
          {benchSource || 'Loaded from /api/benchmarks and /api/evaluation-artifacts'} · Compares Fixed-Time, Actuated, DQN, PPO, LSTM-PPO, GNN-PPO, and Full Integrated LSTM-GNN-PPO across repeated random seeds.
        </p>
      </div>

      {error && (
        <div className="rounded-md border border-rose-200 bg-rose-50 px-4 py-2 text-xs font-medium text-rose-800">
          {error}
        </div>
      )}

      {/* Controls */}
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12 items-end">
          <div className="lg:col-span-4">
            <label className="block text-xs font-medium text-slate-700 mb-1">
              Scenario Reference
            </label>
            <select
              value={scenarioId}
              onChange={(e) => setScenarioId(e.target.value)}
              className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-xs"
            >
              {scenarios.map((sc) => (
                <option key={sc.id} value={sc.id}>
                  {sc.label} ({sc.weather}, {sc.demandMultiplier}×)
                </option>
              ))}
            </select>
          </div>
          <div className="lg:col-span-3">
            <label className="block text-xs font-medium text-slate-700 mb-1">Seeds</label>
            <input
              type="text"
              value={seedsInput}
              onChange={(e) => setSeedsInput(e.target.value)}
              className="w-full rounded-md border border-slate-300 px-3 py-2 font-mono text-xs"
            />
          </div>
          <div className="lg:col-span-1">
            <label className="block text-xs font-medium text-slate-700 mb-1">Dur (s)</label>
            <input
              type="number"
              min={15}
              max={180}
              value={durationSec}
              onChange={(e) => setDurationSec(Number(e.target.value))}
              className="w-full rounded-md border border-slate-300 px-2.5 py-2 font-mono text-xs tabular-nums"
            />
          </div>
          <div className="lg:col-span-4 flex gap-2">
            <button
              type="button"
              disabled={runningBench}
              onClick={runBenchmark}
              className="flex-1 rounded-md bg-blue-700 px-3 py-2 text-xs font-medium text-white hover:bg-blue-800 disabled:opacity-50 whitespace-nowrap"
            >
              {runningBench ? 'Syncing...' : isDemoMode ? 'Run Demo Benchmark' : 'Sync DB Benchmarks'}
            </button>
            <button
              type="button"
              disabled={runningAblation}
              onClick={runAblation}
              className="flex-1 rounded-md border border-slate-300 bg-slate-900 px-3 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50 whitespace-nowrap"
            >
              {runningAblation ? 'Querying...' : isDemoMode ? 'Run Demo Ablation' : 'Refresh Ablation'}
            </button>
          </div>
        </div>
      </div>

      {/* Multi-Controller Benchmark Results */}
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Controller Comparison Table (Mean ± Std across Seeds)
          </h2>
          {benchRows.length > 0 && (
            <button
              type="button"
              onClick={copyLatexTable}
              className="text-xs font-medium text-blue-700 hover:underline"
            >
              {copiedLatex ? 'Copied LaTeX Table' : 'Copy LaTeX Table'}
            </button>
          )}
        </div>

        {benchRows.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-500">
            No benchmark rows loaded yet. Ensure FastAPI backend is reachable at {apiBase || 'same-origin'}.
          </p>
        ) : (
          <div className="space-y-5">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-medium">Controller</th>
                    <th className="py-2 px-2 font-medium text-right">Wait (s)</th>
                    <th className="py-2 px-2 font-medium text-right">Queue (veh)</th>
                    <th className="py-2 px-2 font-medium text-right">Speed (km/h)</th>
                    <th className="py-2 px-2 font-medium text-right">Throughput</th>
                    <th className="py-2 px-2 font-medium text-right">CO₂ (kg)</th>
                    <th className="py-2 px-2 font-medium text-right">Fuel (L)</th>
                    <th className="py-2 pl-2 font-medium text-right">EV Delay (s)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {benchRows.map((r) => (
                    <tr key={r.controller} className="hover:bg-slate-50">
                      <td className="py-2.5 pr-3 font-sans font-medium text-slate-900">{r.label}</td>
                      <td className="py-2.5 px-2 text-right font-semibold text-slate-900">
                        {r.waitingTimeMean} ± {r.waitingTimeStd}
                      </td>
                      <td className="py-2.5 px-2 text-right text-slate-700">
                        {r.queueMean} ± {r.queueStd}
                      </td>
                      <td className="py-2.5 px-2 text-right text-slate-700">{r.avgSpeedMean}</td>
                      <td className="py-2.5 px-2 text-right text-slate-700">{r.throughputMean}</td>
                      <td className="py-2.5 px-2 text-right text-slate-700">
                        {r.co2KgMean} ± {r.co2KgStd}
                      </td>
                      <td className="py-2.5 px-2 text-right text-slate-700">{r.fuelLMean}</td>
                      <td className="py-2.5 pl-2 text-right text-slate-700">{r.emergencyDelayMean}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {statsRows.length > 0 && (
              <div className="border-t border-slate-200 pt-4 overflow-x-auto">
                <h3 className="mb-2 text-xs font-semibold text-slate-900">Paired Statistical Significance</h3>
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-1.5 font-medium">Comparison</th>
                      <th className="py-1.5 font-medium text-right">n Seeds</th>
                      <th className="py-1.5 font-medium text-right">Wait Δ ± 95% CI</th>
                      <th className="py-1.5 font-medium text-right">p-value</th>
                      <th className="py-1.5 font-medium text-right">Cohen&apos;s d</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {statsRows.map((st) => (
                      <tr key={st.baselineLabel}>
                        <td className="py-2 font-sans text-slate-800">{st.candidateLabel} vs {st.baselineLabel}</td>
                        <td className="py-2 text-right text-slate-600">{st.nSeeds}</td>
                        <td className="py-2 text-right font-semibold text-slate-900">{st.waitDeltaMeanSec} ± {st.waitDeltaCi95Sec} s</td>
                        <td className={`py-2 text-right font-semibold ${st.waitPValue < 0.05 ? 'text-emerald-700' : 'text-slate-600'}`}>{st.waitPValue}</td>
                        <td className="py-2 text-right text-slate-700">{st.waitCohensD}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={benchRows}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="controller" tick={{ fontSize: 11 }} stroke="#94a3b8" />
                  <YAxis tick={{ fontSize: 11 }} stroke="#94a3b8" />
                  <Tooltip contentStyle={{ fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="waitingTimeMean" name="Mean Wait (s)" fill="#1d4ed8" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="queueMean" name="Mean Queue (veh)" fill="#d97706" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>

      {/* Component Ablation Study (A through F) */}
      {ablationRows.length > 0 && (
        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">
            Component Ablation Study (Variants A through F)
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Variant</th>
                  <th className="py-2 px-2 font-medium text-center">LSTM</th>
                  <th className="py-2 px-2 font-medium text-center">GNN</th>
                  <th className="py-2 px-2 font-medium text-center">Weather</th>
                  <th className="py-2 px-2 font-medium text-center">EV Priority</th>
                  <th className="py-2 px-2 font-medium text-right">Wait (s)</th>
                  <th className="py-2 px-2 font-medium text-right">Queue</th>
                  <th className="py-2 px-2 font-medium text-right">CO₂ (kg)</th>
                  <th className="py-2 pl-2 font-medium text-right">EV Delay (s)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {ablationRows.map((r) => (
                  <tr key={r.variantId} className="hover:bg-slate-50">
                    <td className="py-2.5 pr-3 font-sans font-medium text-slate-900">{r.label}</td>
                    <td className="py-2.5 px-2 text-center">{r.components.lstm ? 'Yes' : '—'}</td>
                    <td className="py-2.5 px-2 text-center">{r.components.gnn ? 'Yes' : '—'}</td>
                    <td className="py-2.5 px-2 text-center">{r.components.weather ? 'Yes' : '—'}</td>
                    <td className="py-2.5 px-2 text-center">{r.components.emergency ? 'Yes' : '—'}</td>
                    <td className="py-2.5 px-2 text-right font-semibold text-slate-900">{r.waitingTimeMean} ± {r.waitingTimeStd}</td>
                    <td className="py-2.5 px-2 text-right text-slate-700">{r.queueMean}</td>
                    <td className="py-2.5 px-2 text-right text-slate-700">{r.co2KgMean}</td>
                    <td className="py-2.5 pl-2 text-right text-slate-700">{r.emergencyDelayMean}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Nine-Scenario Matrix */}
      {allNineRows.length > 0 && (
        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">
            Nine-Scenario Stress Evaluation Matrix
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Scenario</th>
                  <th className="py-2 px-2 font-medium">Weather</th>
                  <th className="py-2 px-2 font-medium text-right">Fixed Wait (s)</th>
                  <th className="py-2 px-2 font-medium text-right">GNN+PPO Wait (s)</th>
                  <th className="py-2 px-2 font-medium text-right">Fixed CO₂ (kg)</th>
                  <th className="py-2 px-2 font-medium text-right">GNN+PPO CO₂ (kg)</th>
                  <th className="py-2 pl-2 font-medium text-right">EV Delay (s)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {allNineRows.map((row) => (
                  <tr key={row.scenario} className="hover:bg-slate-50">
                    <td className="py-2 pr-3 font-sans font-medium text-slate-900">{row.scenario}</td>
                    <td className="py-2 px-2 font-sans capitalize text-slate-600">{row.weather}</td>
                    <td className="py-2 px-2 text-right text-slate-600">{row.fixedWait}</td>
                    <td className="py-2 px-2 text-right font-semibold text-blue-800">{row.proposedWait}</td>
                    <td className="py-2 px-2 text-right text-slate-600">{row.fixedCo2}</td>
                    <td className="py-2 px-2 text-right font-semibold text-slate-900">{row.proposedCo2}</td>
                    <td className="py-2 pl-2 text-right text-slate-700">{row.evDelayProposed}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* DB Simulation Runs Comparison Summary */}
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <h2 className="mb-3 text-sm font-semibold text-slate-900">
          Persisted Simulation Runs Comparison ({experiments.length} runs in DB)
        </h2>
        {experiments.length === 0 ? (
          <p className="text-xs text-slate-500">No persisted experiment runs yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Scenario</th>
                  <th className="py-2 px-2 font-medium">Controller &amp; Weather</th>
                  <th className="py-2 pl-2 font-medium">Measured KPIs</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {experiments.slice(0, 12).map((exp) => (
                  <tr key={exp.id}>
                    <td className="py-2 pr-3 font-medium text-slate-900">{exp.title}</td>
                    <td className="py-2 px-2 font-mono text-[11px] text-slate-600">{exp.scenario}</td>
                    <td className="py-2 pl-2 font-mono text-[11px] text-slate-800">{exp.summary}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Phases 4-6 GymSUMOSignalEnv RL, Ablation & Dynamic Scenario Matrix */}
      {(evaluationArtifacts?.phase4RlReport?.baseline_comparison ||
        evaluationArtifacts?.phase5AblationReport?.regimes ||
        evaluationArtifacts?.phase6ScenarioReport?.scenario_matrix) && (
        <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Phases 4–6 GymSUMOSignalEnv RL, Ablation &amp; Dynamic Scenario Matrix
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                All results below are SUMO/TraCI simulation-generated experiments loaded directly from verified backend JSON artifacts.
              </p>
            </div>
            <span className="rounded bg-blue-50 border border-blue-200 px-2 py-0.5 font-mono text-[10px] font-medium text-blue-800">
              Simulated: SUMO TraCI (Phases 4–6)
            </span>
          </div>

          {evaluationArtifacts?.phase4RlReport?.baseline_comparison && (
            <div>
              <h3 className="mb-2 text-xs font-semibold text-slate-800">
                Phase 4: 5-Controller GymSUMOSignalEnv Benchmark (5 Seeds × 180s)
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-1.5 font-medium">Controller</th>
                      <th className="py-1.5 text-right font-medium">Avg Wait (s)</th>
                      <th className="py-1.5 text-right font-medium">Avg Queue (veh)</th>
                      <th className="py-1.5 text-right font-medium">Delay (s)</th>
                      <th className="py-1.5 text-right font-medium">Throughput</th>
                      <th className="py-1.5 text-right font-medium">Episode Reward</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {evaluationArtifacts.phase4RlReport.baseline_comparison.map((row) => (
                      <tr key={row.strategy}>
                        <td className="py-1.5 font-sans font-medium text-slate-900">{row.strategy}</td>
                        <td className="py-1.5 text-right">{row.aggregate.avg_wait_sec?.mean.toFixed(4)}</td>
                        <td className="py-1.5 text-right">{row.aggregate.avg_queue_veh?.mean.toFixed(4)}</td>
                        <td className="py-1.5 text-right">{row.aggregate.avg_delay_sec?.mean.toFixed(4)}</td>
                        <td className="py-1.5 text-right">{row.aggregate.throughput_veh?.mean.toFixed(1)}</td>
                        <td className="py-1.5 text-right font-semibold text-blue-700">{row.aggregate.episode_reward?.mean.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {evaluationArtifacts?.phase5AblationReport?.regimes?.stationary_peak?.variants && (
            <div className="border-t border-slate-200 pt-4">
              <h3 className="mb-2 text-xs font-semibold text-slate-800">
                Phase 5: 4-Variant Integrated LSTM+GNN+PPO Ablation (5 Seeds × 180s)
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-1.5 font-medium">Variant</th>
                      <th className="py-1.5 text-right font-medium">State Dim</th>
                      <th className="py-1.5 text-right font-medium">Peak Wait (s)</th>
                      <th className="py-1.5 text-right font-medium">Surge+Rain Wait (s)</th>
                      <th className="py-1.5 text-right font-medium">Surge Throughput</th>
                      <th className="py-1.5 text-right font-medium">Inference (ms)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {evaluationArtifacts.phase5AblationReport.regimes.stationary_peak.variants.map((v, idx) => {
                      const dyn = evaluationArtifacts.phase5AblationReport?.regimes?.dynamic_surge_rain?.variants?.[idx];
                      return (
                        <tr key={v.mode}>
                          <td className="py-1.5 font-sans font-medium text-slate-900">{v.label}</td>
                          <td className="py-1.5 text-right">{v.state_dim}D</td>
                          <td className="py-1.5 text-right">{v.aggregate.avg_wait_sec?.mean.toFixed(4)}</td>
                          <td className="py-1.5 text-right">{dyn?.aggregate.avg_wait_sec?.mean.toFixed(4) ?? '—'}</td>
                          <td className="py-1.5 text-right">{dyn?.aggregate.throughput_veh?.mean.toFixed(1) ?? '—'}</td>
                          <td className="py-1.5 text-right">{v.aggregate.inference_ms?.mean.toFixed(3)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {evaluationArtifacts?.phase6ScenarioReport?.scenario_matrix && (
            <div className="border-t border-slate-200 pt-4">
              <h3 className="mb-2 text-xs font-semibold text-slate-800">
                Phase 6: Dynamic Scenario Matrix (Fixed-Time vs LSTM+GNN+PPO+EV, Simulation-Generated)
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-1.5 font-medium">Scenario</th>
                      <th className="py-1.5 text-right font-medium">Fixed Wait (s)</th>
                      <th className="py-1.5 text-right font-medium">RL Wait (s)</th>
                      <th className="py-1.5 text-right font-medium">EV TT Fixed → RL (s)</th>
                      <th className="py-1.5 text-right font-medium">CO₂ Fixed → RL (kg)</th>
                      <th className="py-1.5 text-right font-medium">NOx RL (g)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {Object.entries(evaluationArtifacts.phase6ScenarioReport.scenario_matrix).map(([scKey, block]) => (
                      <tr key={scKey}>
                        <td className="py-1.5 font-sans font-medium text-slate-900">{scKey}</td>
                        <td className="py-1.5 text-right">{block.fixed_time?.general_wait_time_sec?.mean.toFixed(2)}</td>
                        <td className="py-1.5 text-right font-semibold text-blue-700">{block.lstm_gnn_ppo?.general_wait_time_sec?.mean.toFixed(2)}</td>
                        <td className="py-1.5 text-right">
                          {block.fixed_time?.ev_travel_time_sec?.mean ? `${block.fixed_time.ev_travel_time_sec.mean.toFixed(1)} → ${block.lstm_gnn_ppo.ev_travel_time_sec.mean.toFixed(1)}` : '—'}
                        </td>
                        <td className="py-1.5 text-right">
                          {block.fixed_time?.co2_kg?.mean.toFixed(2)} → {block.lstm_gnn_ppo?.co2_kg?.mean.toFixed(2)}
                        </td>
                        <td className="py-1.5 text-right">{block.lstm_gnn_ppo?.nox_g?.mean.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

interface ExperimentHistoryPageProps {
  experiments: ExperimentRecord[];
  datasets: DatasetArtifactInfo[];
  apiBase: string;
  wsEndpoint: string;
  wsConnected: boolean;
  isLiveSumo: boolean;
  onWsEndpointChange: (url: string) => void;
  onRefresh: () => void;
}

interface AuditSnapshot {
  runtimeEnvironment: string;
  simulationEngine: string;
  sumoBinaryDetected: boolean;
  traciConnected: boolean;
  databaseBackend?: string;
  postgresConnected: boolean;
  lstmTrained: boolean;
  gnnTrained: boolean;
  rlEpisodesTrained: { dqn: number; ppo: number; gnn_ppo: number };
  datasetBRows: number;
  datasetCRows: number;
  externalSumoBridgeUrl: string;
}

export const ExperimentHistoryPage: React.FC<ExperimentHistoryPageProps> = ({
  experiments,
  datasets,
  apiBase,
  wsEndpoint,
  wsConnected,
  isLiveSumo,
  onWsEndpointChange,
  onRefresh,
}) => {
  const [audit, setAudit] = useState<AuditSnapshot | null>(null);
  const [auditError, setAuditError] = useState<string | null>(null);
  const [customUrl, setCustomUrl] = useState('ws://localhost:8000/ws/simulation');

  useEffect(() => {
    setAuditError(null);
    fetch(`${apiBase}/api/audit`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setAudit)
      .catch((err) => setAuditError(err instanceof Error ? err.message : 'Unable to fetch /api/audit'));
  }, [apiBase, experiments.length]);

  const exportCsv = () => {
    const header = 'id,createdAt,type,title,scenario,seeds,summary\n';
    const rows = experiments
      .map(
        (e) =>
          `"${e.id}","${e.createdAt}","${e.type}","${e.title.replace(/"/g, '""')}","${e.scenario}","${e.seeds.join(';')}","${e.summary.replace(/"/g, '""')}"`
      )
      .join('\n');
    const blob = new Blob([header + rows], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `nexustwin_experiments_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Experiment History, Datasets &amp; SUMO WebSocket Bridge
          </h1>
          <p className="mt-1 text-xs text-slate-500">
            Persisted SQLAlchemy simulation runs, verified dataset provenance, runtime audit, and WebSocket endpoint configuration.
          </p>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={onRefresh}
            className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            Refresh Log
          </button>
          <button
            type="button"
            disabled={experiments.length === 0}
            onClick={exportCsv}
            className="rounded-md bg-blue-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-800 disabled:opacity-50"
          >
            Export CSV
          </button>
        </div>
      </div>

      {/* Datasets Provenance */}
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <h2 className="mb-3 text-sm font-semibold text-slate-900">
          Datasets Used in NexusTwin ITS (Datasets A, B &amp; C)
        </h2>
        <div className="space-y-4">
          {datasets.map((ds) => (
            <div key={ds.id} className="border-t border-slate-100 pt-3 first:border-t-0 first:pt-0">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div>
                  <span className="text-xs font-semibold text-slate-900">{ds.name}</span>
                  <span className="ml-2 font-mono text-[11px] text-slate-500">
                    {ds.filePath} · {ds.rowCount} rows
                  </span>
                </div>
                {ds.id !== 'dataset_a' && ds.rowCount > 0 && (
                  <a
                    href={`${apiBase}/api/datasets/${ds.id}/download`}
                    className="text-xs font-medium text-blue-700 hover:underline"
                  >
                    Download CSV
                  </a>
                )}
              </div>
              <p className="mt-1 text-xs text-slate-600">{ds.purpose}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Runtime Matrix & WebSocket Connector */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7 rounded-lg border border-slate-200 bg-white p-5">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">
            Backend Verification Matrix (`/api/audit`)
          </h2>
          {auditError ? (
            <p className="text-xs text-rose-700">{auditError}</p>
          ) : audit ? (
            <table className="w-full text-left text-xs border-collapse">
              <tbody className="divide-y divide-slate-100">
                <tr>
                  <td className="py-2 text-slate-500">Live Simulation Engine</td>
                  <td className="py-2 font-mono text-slate-900">{audit.simulationEngine}</td>
                </tr>
                <tr>
                  <td className="py-2 text-slate-500">Database Backend</td>
                  <td className="py-2 font-mono text-slate-900">{audit.databaseBackend ?? (audit.postgresConnected ? 'postgresql' : 'sqlite_fallback')}</td>
                </tr>
                <tr>
                  <td className="py-2 text-slate-500">TraCI / SUMO State</td>
                  <td className="py-2 font-mono text-slate-900">{audit.traciConnected ? 'TraCI Running' : 'Standby'}</td>
                </tr>
                <tr>
                  <td className="py-2 text-slate-500">LSTM &amp; GNN Checkpoints</td>
                  <td className="py-2 font-mono text-slate-900">
                    LSTM: {audit.lstmTrained ? 'Trained' : 'Untrained'} · GNN: {audit.gnnTrained ? 'Verified' : 'Untrained'}
                  </td>
                </tr>
                <tr>
                  <td className="py-2 text-slate-500">RL Training Episodes</td>
                  <td className="py-2 font-mono tabular-nums text-slate-900">
                    DQN: {audit.rlEpisodesTrained.dqn} · PPO: {audit.rlEpisodesTrained.ppo} · Full PPO: {audit.rlEpisodesTrained.gnn_ppo}
                  </td>
                </tr>
              </tbody>
            </table>
          ) : (
            <p className="text-xs text-slate-500">Loading backend audit...</p>
          )}
        </div>

        <div className="lg:col-span-5 rounded-lg border border-slate-200 bg-white p-5 space-y-3">
          <h2 className="text-sm font-semibold text-slate-900">WebSocket Simulation Bridge</h2>
          <p className="text-xs text-slate-500 leading-relaxed">
            Connect directly to the Python FastAPI + Eclipse SUMO TraCI server (`ws://localhost:8000/ws/simulation`) or explicitly switch to the in-process Demo Simulator.
          </p>
          <div className="text-xs font-mono text-slate-700">
            Active: {wsEndpoint === 'internal' ? 'DEMO Simulator (/ws/simulation)' : wsEndpoint} · {wsConnected ? (isLiveSumo ? 'Connected (LIVE SUMO)' : 'Connected') : 'Disconnected'}
          </div>
          <input
            type="text"
            value={customUrl}
            onChange={(e) => setCustomUrl(e.target.value)}
            className="w-full rounded-md border border-slate-300 px-3 py-1.5 font-mono text-xs"
          />
          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => onWsEndpointChange(customUrl)}
              className="flex-1 rounded-md bg-slate-900 px-3 py-2 text-xs font-medium text-white hover:bg-slate-800"
            >
              Connect FastAPI + SUMO
            </button>
            <button
              type="button"
              onClick={() => onWsEndpointChange('internal')}
              className="flex-1 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Use Demo Simulator
            </button>
          </div>
        </div>
      </div>

      {/* Persisted Experiment History */}
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <h2 className="mb-3 text-sm font-semibold text-slate-900">
          Recorded Experimental Runs ({experiments.length})
        </h2>
        {experiments.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-500">No experiments persisted yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Run / Time</th>
                  <th className="py-2 px-2 font-medium">Type</th>
                  <th className="py-2 px-2 font-medium">Title</th>
                  <th className="py-2 px-2 font-medium">Config</th>
                  <th className="py-2 pl-2 font-medium">Measured Summary</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {experiments.map((exp) => (
                  <tr key={exp.id} className="hover:bg-slate-50">
                    <td className="py-2.5 pr-3 font-mono text-[11px] text-slate-500 whitespace-nowrap">
                      #{exp.id}
                    </td>
                    <td className="py-2.5 px-2 font-mono text-[11px] uppercase text-blue-700 whitespace-nowrap">
                      {exp.type}
                    </td>
                    <td className="py-2.5 px-2 font-medium text-slate-900">{exp.title}</td>
                    <td className="py-2.5 px-2 font-mono text-[11px] text-slate-600">
                      {exp.scenario} · seed {exp.seeds.join(', ')}
                    </td>
                    <td className="py-2.5 pl-2 font-mono text-[11px] text-slate-800">{exp.summary}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
