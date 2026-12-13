import fs from 'fs';
import path from 'path';
import {
  AblationRow,
  BenchmarkRow,
  ControllerType,
  DatasetArtifactInfo,
  EpisodeSummaryMetrics,
  ExperimentRecord,
  GNNTrainingStatus,
  RLTrainingStatus,
  StatisticalComparison,
  WeatherCondition,
  WhatIfRequest,
  WhatIfResult,
} from '../shared/types.ts';
import {
  buildNodeFeatureMatrix,
  exportGNNCheckpoint,
  GNNTrainingSample,
  loadGNNCheckpoint,
  trainGNNOnSamples,
} from './gnn.ts';
import { TemporalLSTMForecaster, TrafficTimeStepSample } from './lstm.ts';
import {
  AblationFlags,
  FULL_ABLATION_FLAGS,
  LinearDQNAgent,
  PPOActorCriticAgent,
  RLStateVector,
} from './rl.ts';
import { MicroscopicTrafficSimulator } from './simulator.ts';
import { getWeatherPhysics } from './weather.ts';

export interface ScenarioDefinition {
  id: string;
  label: string;
  demandMultiplier: number;
  nsEwRatio: number;
  weather: WeatherCondition;
  emergencyAtSec: number | null;
  pedestrianDemand: 'low' | 'medium' | 'high';
}

export const EXPERIMENTAL_SCENARIOS: ScenarioDefinition[] = [
  { id: 'normal', label: '1. Normal Traffic', demandMultiplier: 1.0, nsEwRatio: 0.52, weather: 'clear', emergencyAtSec: null, pedestrianDemand: 'low' },
  { id: 'peak', label: '2. Peak Traffic', demandMultiplier: 1.65, nsEwRatio: 0.62, weather: 'clear', emergencyAtSec: null, pedestrianDemand: 'medium' },
  { id: 'low', label: '3. Low Traffic', demandMultiplier: 0.55, nsEwRatio: 0.5, weather: 'clear', emergencyAtSec: null, pedestrianDemand: 'low' },
  { id: 'rain', label: '4. Rain', demandMultiplier: 1.05, nsEwRatio: 0.54, weather: 'rain', emergencyAtSec: null, pedestrianDemand: 'low' },
  { id: 'fog', label: '5. Fog', demandMultiplier: 1.0, nsEwRatio: 0.52, weather: 'fog', emergencyAtSec: null, pedestrianDemand: 'low' },
  { id: 'emergency', label: '6. Emergency Vehicle', demandMultiplier: 1.1, nsEwRatio: 0.55, weather: 'clear', emergencyAtSec: 38, pedestrianDemand: 'low' },
  { id: 'peak_rain', label: '7. Peak + Rain', demandMultiplier: 1.55, nsEwRatio: 0.6, weather: 'rain', emergencyAtSec: null, pedestrianDemand: 'medium' },
  { id: 'peak_emergency', label: '8. Peak + Emergency', demandMultiplier: 1.55, nsEwRatio: 0.6, weather: 'clear', emergencyAtSec: 42, pedestrianDemand: 'medium' },
  { id: 'rain_emergency', label: '9. Rain + Emergency', demandMultiplier: 1.15, nsEwRatio: 0.56, weather: 'rain', emergencyAtSec: 36, pedestrianDemand: 'low' },
];

const CONTROLLER_LABELS: Record<ControllerType, string> = {
  fixed_time: 'Fixed-Time (28s Cycle)',
  actuated: 'Rule-Based Actuated',
  dqn: 'DQN (Deep Q-Network)',
  ppo: 'PPO (Actor-Critic)',
  gnn_ppo: 'GNN + LSTM + PPO (Proposed)',
  lstm_ppo: 'LSTM + PPO',
  lstm_gnn_ppo: 'LSTM + GNN + PPO',
  full_ppo: 'Full LSTM+GNN+Weather+EV PPO',
};

const DATA_DIR = path.resolve(process.cwd(), 'data');
const RESULTS_DIR = path.resolve(process.cwd(), 'results');
const PLOTS_DIR = path.resolve(process.cwd(), 'plots');
const CHECKPOINT_DIR = path.resolve(process.cwd(), 'models', 'checkpoints');
export const CHECKPOINT_FILE = path.join(CHECKPOINT_DIR, 'trained_models.json');
const EXPERIMENTS_FILE = path.join(RESULTS_DIR, 'experiments.json');
export const LATEST_BENCHMARK_FILE = path.join(RESULTS_DIR, 'latest_benchmark.json');
export const LATEST_ABLATION_FILE = path.join(RESULTS_DIR, 'latest_ablation.json');
export const DATASET_B_FILE = path.join(DATA_DIR, 'dataset_b_microscopic_trajectories.csv');
export const DATASET_C_FILE = path.join(DATA_DIR, 'dataset_c_weather_aligned.csv');

function ensureDir(dir: string) {
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
}

export function loadExperimentHistory(): ExperimentRecord[] {
  try {
    if (!fs.existsSync(EXPERIMENTS_FILE)) return [];
    const parsed = JSON.parse(fs.readFileSync(EXPERIMENTS_FILE, 'utf-8'));
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function appendExperimentRecord(record: ExperimentRecord): ExperimentRecord[] {
  try {
    ensureDir(RESULTS_DIR);
    const existing = loadExperimentHistory();
    const updated = [record, ...existing].slice(0, 120);
    fs.writeFileSync(EXPERIMENTS_FILE, JSON.stringify(updated, null, 2), 'utf-8');
    return updated;
  } catch {
    return [record];
  }
}

export function saveModelCheckpoints(params: {
  lstm: TemporalLSTMForecaster;
  dqn: LinearDQNAgent;
  ppo: PPOActorCriticAgent;
  gnnPpo: PPOActorCriticAgent;
  rlRewardHistory: RLTrainingStatus['rewardHistory'];
}) {
  ensureDir(CHECKPOINT_DIR);
  const payload = {
    savedAt: new Date().toISOString(),
    lstm: params.lstm.exportCheckpoint(),
    gnn: exportGNNCheckpoint(),
    dqn: params.dqn.exportState(),
    ppo: params.ppo.exportState(),
    gnnPpo: params.gnnPpo.exportState(),
    rlRewardHistory: params.rlRewardHistory,
  };
  fs.writeFileSync(CHECKPOINT_FILE, JSON.stringify(payload, null, 2), 'utf-8');
}

export function loadModelCheckpointsIfPresent(params: {
  lstm: TemporalLSTMForecaster;
  dqn: LinearDQNAgent;
  ppo: PPOActorCriticAgent;
  gnnPpo: PPOActorCriticAgent;
  rlRewardHistory: RLTrainingStatus['rewardHistory'];
}): boolean {
  try {
    if (!fs.existsSync(CHECKPOINT_FILE)) return false;
    const raw = JSON.parse(fs.readFileSync(CHECKPOINT_FILE, 'utf-8'));
    if (raw.lstm) params.lstm.loadCheckpoint(raw.lstm);
    if (raw.gnn) loadGNNCheckpoint(raw.gnn);
    if (raw.dqn) params.dqn.loadState(raw.dqn);
    if (raw.ppo) params.ppo.loadState(raw.ppo);
    if (raw.gnnPpo) params.gnnPpo.loadState(raw.gnnPpo);
    if (Array.isArray(raw.rlRewardHistory)) {
      params.rlRewardHistory.splice(0, params.rlRewardHistory.length, ...raw.rlRewardHistory);
    }
    return true;
  } catch {
    return false;
  }
}

function mean(vals: number[]): number {
  if (vals.length === 0) return 0;
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}

function std(vals: number[]): number {
  if (vals.length <= 1) return 0;
  const m = mean(vals);
  return Math.sqrt(vals.reduce((s, v) => s + (v - m) ** 2, 0) / (vals.length - 1));
}

// Accurate normal approximation of two-tailed p-value via Abramowitz & Stegun erfc
function twoTailedPValue(tStat: number, df: number): number {
  const x = Math.abs(tStat);
  if (df <= 0 || !Number.isFinite(x)) return 1.0;
  // Convert Student-t to effective z via Peizer-Pratt approximation for small df
  const z = x * Math.sqrt(df / (df + (x * x) / 3));
  const t = 1 / (1 + 0.3275911 * (z / Math.SQRT2));
  const poly =
    t *
    (0.254829592 +
      t *
        (-0.284496736 +
          t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const erfc = poly * Math.exp(-(z * z) / 2);
  return Number(Math.max(0.0001, Math.min(1, erfc)).toFixed(4));
}

export function computeStatisticalComparison(
  baselineLabel: string,
  candidateLabel: string,
  baseRuns: EpisodeSummaryMetrics[],
  candRuns: EpisodeSummaryMetrics[]
): StatisticalComparison {
  const n = Math.min(baseRuns.length, candRuns.length);
  const waitDiffs = Array.from({ length: n }, (_, i) => candRuns[i].avgWaitingTimeSec - baseRuns[i].avgWaitingTimeSec);
  const co2Diffs = Array.from({ length: n }, (_, i) => candRuns[i].totalCo2Kg - baseRuns[i].totalCo2Kg);

  const wMean = mean(waitDiffs);
  const wStd = std(waitDiffs);
  const wSe = wStd / Math.sqrt(Math.max(1, n));
  const wT = wSe > 1e-6 ? wMean / wSe : 0;
  const wP = twoTailedPValue(wT, Math.max(1, n - 1));
  const wCi95 = 2.776 * wSe; // ~t_{0.975, df=4} conservative CI
  const wCohensD = wStd > 1e-6 ? wMean / wStd : 0;

  const cMean = mean(co2Diffs);
  const cStd = std(co2Diffs);
  const cSe = cStd / Math.sqrt(Math.max(1, n));
  const cT = cSe > 1e-6 ? cMean / cSe : 0;
  const cP = twoTailedPValue(cT, Math.max(1, n - 1));

  return {
    baselineLabel,
    candidateLabel,
    nSeeds: n,
    waitDeltaMeanSec: Number(wMean.toFixed(2)),
    waitDeltaCi95Sec: Number(wCi95.toFixed(2)),
    waitTStat: Number(wT.toFixed(3)),
    waitPValue: wP,
    waitCohensD: Number(wCohensD.toFixed(2)),
    co2DeltaMeanKg: Number(cMean.toFixed(3)),
    co2PValue: cP,
    statisticallySignificant: wP < 0.05,
  };
}

/**
 * Generates and persists Dataset B (Microscopic Traffic Trajectories) and
 * Dataset C (Aligned Meteorological Weather Parameters) from genuine simulation runs.
 */
export function generateAndSaveDatasets(seed = 42): {
  lstmSeries: TrafficTimeStepSample[];
  gnnSamples: GNNTrainingSample[];
  rowCountB: number;
  rowCountC: number;
} {
  ensureDir(DATA_DIR);

  const sim = new MicroscopicTrafficSimulator({
    controller: 'actuated',
    weather: 'clear',
    demandMultiplier: 1.0,
    nsEwRatio: 0.55,
    seed,
  });

  const rowsB: string[] = [
    'sim_time_s,weather,demand_mult,active_vehicles,ns_queue,ew_queue,total_queue,avg_speed_kmh,avg_wait_s,occupancy_pct,throughput_vph,signal_phase,co2_rate_gps,fuel_rate_mlps',
  ];
  const rowsC: string[] = [
    'sim_time_s,condition,precipitation_mm_h,visibility_m,temperature_c,humidity_pct,wind_speed_ms,speed_limit_factor,decel_factor,headway_factor,emission_factor',
  ];

  const lstmSeries: TrafficTimeStepSample[] = [];
  const rawMatrices: { X: number[][]; nextQueues: number[] }[] = [];

  const dt = 0.25;
  const durationSec = 520;
  const steps = Math.floor(durationSec / dt);

  for (let i = 0; i < steps; i++) {
    const t = i * dt;
    // Periodic multi-day weather cycles (strictly chronological across train/val/test)
    const cyclePos = t % 150;
    const weather: WeatherCondition = cyclePos < 75 ? 'clear' : cyclePos < 120 ? 'rain' : 'fog';
    const demand = Number((0.95 + 0.55 * Math.sin((t / 90) * Math.PI * 2)).toFixed(2));
    sim.updateConfig({ weather, demandMultiplier: Math.max(0.5, demand) });

    const frame = sim.step(dt);

    // Record every 2 seconds (260 chronological rows)
    if (i % 8 === 0) {
      const nsQ = frame.approaches.N.queueLength + frame.approaches.S.queueLength;
      const ewQ = frame.approaches.E.queueLength + frame.approaches.W.queueLength;
      const occ =
        (frame.approaches.N.occupancyPct +
          frame.approaches.S.occupancyPct +
          frame.approaches.E.occupancyPct +
          frame.approaches.W.occupancyPct) /
        4;
      const wp = getWeatherPhysics(weather);

      rowsB.push(
        [
          frame.simTime.toFixed(1),
          weather,
          demand.toFixed(2),
          frame.summary.activeVehicles,
          nsQ,
          ewQ,
          frame.summary.totalQueue,
          frame.summary.avgSpeedKmh.toFixed(1),
          frame.summary.avgWaitingTimeSec.toFixed(1),
          occ.toFixed(1),
          frame.summary.throughputVph,
          frame.signal.phase,
          frame.emissions.co2RateGps.toFixed(2),
          frame.emissions.fuelRateMlps.toFixed(2),
        ].join(',')
      );

      rowsC.push(
        [
          frame.simTime.toFixed(1),
          wp.condition,
          wp.precipitationMmH.toFixed(1),
          wp.visibilityMeters,
          wp.temperatureC.toFixed(1),
          wp.humidityPct,
          wp.windSpeedMs.toFixed(1),
          wp.speedLimitFactor.toFixed(2),
          wp.decelFactor.toFixed(2),
          wp.headwayFactor.toFixed(2),
          wp.emissionFactor.toFixed(2),
        ].join(',')
      );

      lstmSeries.push({
        simTime: frame.simTime,
        totalVehicles: frame.summary.activeVehicles,
        nsQueue: nsQ,
        ewQueue: ewQ,
        avgSpeedKmh: frame.summary.avgSpeedKmh,
        occupancyPct: occ,
        weatherCode: weather === 'clear' ? 0 : weather === 'rain' ? 0.5 : 1.0,
      });

      const X = buildNodeFeatureMatrix(frame.approaches, frame.signal.phase);
      const qVec = [
        Math.min(1, frame.summary.totalQueue / 24),
        Math.min(1, frame.approaches.N.queueLength / 10),
        Math.min(1, frame.approaches.S.queueLength / 10),
        Math.min(1, frame.approaches.E.queueLength / 10),
        Math.min(1, frame.approaches.W.queueLength / 10),
      ];
      rawMatrices.push({ X, nextQueues: qVec });
    }
  }

  const gnnSamples: GNNTrainingSample[] = [];
  for (let i = 0; i + 1 < rawMatrices.length; i++) {
    gnnSamples.push({
      X: rawMatrices[i].X,
      targetNextQueueNorm: rawMatrices[i + 1].nextQueues,
    });
  }

  fs.writeFileSync(DATASET_B_FILE, rowsB.join('\n'), 'utf-8');
  fs.writeFileSync(DATASET_C_FILE, rowsC.join('\n'), 'utf-8');

  return {
    lstmSeries,
    gnnSamples,
    rowCountB: rowsB.length - 1,
    rowCountC: rowsC.length - 1,
  };
}

function parseCsvPreview(filePath: string, limit = 5): {
  rowCount: number;
  columns: string[];
  sampleRows: Record<string, string | number>[];
} {
  if (!fs.existsSync(filePath)) return { rowCount: 0, columns: [], sampleRows: [] };
  const lines = fs.readFileSync(filePath, 'utf-8').trim().split(/\r?\n/);
  if (lines.length === 0) return { rowCount: 0, columns: [], sampleRows: [] };
  const columns = lines[0].split(',');
  const sampleRows = lines.slice(1, 1 + limit).map((line) => {
    const vals = line.split(',');
    const obj: Record<string, string | number> = {};
    columns.forEach((col, i) => {
      const n = Number(vals[i]);
      obj[col] = vals[i] !== '' && !Number.isNaN(n) ? n : vals[i];
    });
    return obj;
  });
  return { rowCount: Math.max(0, lines.length - 1), columns, sampleRows };
}

export function inspectDatasets(): DatasetArtifactInfo[] {
  const bMeta = parseCsvPreview(DATASET_B_FILE, 5);
  const cMeta = parseCsvPreview(DATASET_C_FILE, 5);
  const pemsH5Exists = fs.existsSync(path.join(DATA_DIR, 'pems-bay.h5'));

  return [
    {
      id: 'dataset_a',
      name: 'Dataset A — PEMS-BAY (Bay Area Highway Sensors)',
      purpose: 'Large-scale temporal traffic forecasting & spatial graph modeling (325 sensors, 5-min intervals)',
      source: 'Zenodo Record 4264445 (https://zenodo.org/records/4264445) · Download via scripts/download_pems_bay.py or upload CSV in Traffic Prediction',
      status: pemsH5Exists ? 'active_generated' : 'download_ready',
      filePath: 'data/pems-bay.h5',
      rowCount: pemsH5Exists ? 52116 : 0,
      columns: ['timestamp', 'sensor_0..sensor_324 (speed mph)'],
      sampleRows: [],
    },
    {
      id: 'dataset_b',
      name: 'Dataset B — Microscopic Traffic Simulation Trajectories',
      purpose: 'Primary RL control, LSTM training, GNN spatial encoding, and HBEFA3 emission evaluation',
      source: 'Generated live by NexusTwin Microscopic IDM/Krauss Engine (and SUMO TraCI on Windows)',
      status: bMeta.rowCount > 0 ? 'active_generated' : 'download_ready',
      filePath: 'data/dataset_b_microscopic_trajectories.csv',
      rowCount: bMeta.rowCount,
      columns: bMeta.columns,
      sampleRows: bMeta.sampleRows,
    },
    {
      id: 'dataset_c',
      name: 'Dataset C — Aligned Meteorological Weather Telemetry',
      purpose: 'Physical weather parameterization coupling precipitation, visibility, and wind to IDM driving behavior & HBEFA3 emissions',
      source: 'FHWA Road Weather Management profiles aligned chronologically with Dataset B',
      status: cMeta.rowCount > 0 ? 'active_generated' : 'download_ready',
      filePath: 'data/dataset_c_weather_aligned.csv',
      rowCount: cMeta.rowCount,
      columns: cMeta.columns,
      sampleRows: cMeta.sampleRows,
    },
  ];
}

export function generateSimulationTrajectoryDataset(
  durationSec = 440,
  seed = 42
): TrafficTimeStepSample[] {
  const sim = new MicroscopicTrafficSimulator({
    controller: 'actuated',
    weather: 'clear',
    demandMultiplier: 1.15,
    nsEwRatio: 0.56,
    seed,
  });
  const dt = 0.25;
  const steps = Math.floor(durationSec / dt);
  for (let i = 0; i < steps; i++) {
    const t = i * dt;
    const wave = 0.85 + 0.55 * Math.sin((t / durationSec) * Math.PI * 3);
    sim.updateConfig({ demandMultiplier: Number(wave.toFixed(2)) });
    sim.step(dt);
  }
  return sim.getLstmSampleBuffer();
}

export function trainGNNOnSimulationData(epochs = 25, seed = 42): GNNTrainingStatus {
  const { gnnSamples } = generateAndSaveDatasets(seed);
  return trainGNNOnSamples(gnnSamples, epochs, 0.015);
}

export function runHeadlessEpisode(params: {
  controller: ControllerType;
  durationSec: number;
  demandMultiplier: number;
  nsEwRatio: number;
  weather: WeatherCondition;
  emergencyAtSec: number | null;
  pedestrianDemand: 'low' | 'medium' | 'high';
  emergencyPriorityEnabled: boolean;
  seed: number;
  models: {
    lstm: TemporalLSTMForecaster;
    dqn: LinearDQNAgent;
    ppo: PPOActorCriticAgent;
    gnnPpo: PPOActorCriticAgent;
  };
  ablationFlags?: AblationFlags;
}): EpisodeSummaryMetrics {
  const t0 = performance.now();
  const sim = new MicroscopicTrafficSimulator(
    {
      controller: params.controller,
      weather: params.weather,
      demandMultiplier: params.demandMultiplier,
      nsEwRatio: params.nsEwRatio,
      pedestrianDemand: params.pedestrianDemand,
      emergencyPriorityEnabled: params.emergencyPriorityEnabled,
      seed: params.seed,
    },
    params.models,
    params.ablationFlags ?? FULL_ABLATION_FLAGS
  );

  const dt = 0.25;
  const steps = Math.floor(params.durationSec / dt);
  let waitSum = 0;
  let queueSum = 0;
  let speedSum = 0;
  let congSum = 0;
  let samples = 0;
  let evSpawned = false;

  let lastFrame = sim.lastFrame!;
  for (let i = 0; i < steps; i++) {
    const t = i * dt;
    if (params.emergencyAtSec !== null && !evSpawned && t >= params.emergencyAtSec) {
      sim.dispatchEmergencyVehicle('E');
      evSpawned = true;
    }
    lastFrame = sim.step(dt);
    if (i % 4 === 0) {
      waitSum += lastFrame.summary.avgWaitingTimeSec;
      queueSum += lastFrame.summary.totalQueue;
      speedSum += lastFrame.summary.avgSpeedKmh;
      congSum += lastFrame.summary.congestionIndex;
      samples++;
    }
  }

  const evDelay =
    lastFrame.emergencyHistory.length > 0
      ? mean(lastFrame.emergencyHistory.map((e) => e.delaySec))
      : lastFrame.emergencyActive
        ? lastFrame.emergencyActive.delaySec
        : 0;

  return {
    controller: params.controller,
    avgWaitingTimeSec: Number((waitSum / Math.max(1, samples)).toFixed(2)),
    avgQueueLength: Number((queueSum / Math.max(1, samples)).toFixed(2)),
    avgSpeedKmh: Number((speedSum / Math.max(1, samples)).toFixed(2)),
    throughputVehicles: lastFrame.summary.throughputTotal,
    avgTravelTimeSec: lastFrame.summary.avgTravelTimeSec,
    totalCo2Kg: lastFrame.emissions.cumulativeCo2Kg,
    totalFuelL: lastFrame.emissions.cumulativeFuelL,
    congestionIndex: Number((congSum / Math.max(1, samples)).toFixed(1)),
    emergencyDelaySec: Number(evDelay.toFixed(2)),
    computeTimeMs: Number((performance.now() - t0).toFixed(1)),
  };
}

export function trainRLAgentEpisodes(params: {
  controller: 'dqn' | 'ppo' | 'gnn_ppo';
  episodes: number;
  episodeDurationSec: number;
  models: {
    lstm: TemporalLSTMForecaster;
    dqn: LinearDQNAgent;
    ppo: PPOActorCriticAgent;
    gnnPpo: PPOActorCriticAgent;
  };
  historyTarget: RLTrainingStatus['rewardHistory'];
}) {
  const dt = 0.25;
  const steps = Math.floor(params.episodeDurationSec / dt);
  const startIdx = params.historyTarget.filter((h) => h.controller === params.controller).length;

  for (let ep = 1; ep <= params.episodes; ep++) {
    const seed = 500 + startIdx * 17 + ep * 13;
    const weather: WeatherCondition = ep % 3 === 0 ? 'rain' : ep % 5 === 0 ? 'fog' : 'clear';
    const sim = new MicroscopicTrafficSimulator(
      {
        controller: params.controller,
        weather,
        demandMultiplier: 0.95 + (ep % 4) * 0.22,
        nsEwRatio: 0.42 + (ep % 3) * 0.12,
        emergencyPriorityEnabled: true,
        seed,
      },
      params.models,
      FULL_ABLATION_FLAGS
    );

    const trajectory: {
      state: RLStateVector;
      actionIdx: number;
      oldProb: number;
      reward: number;
      value: number;
    }[] = [];

    let prevDqnState: RLStateVector | null = null;
    let prevDqnAction = 0;
    let totalReward = 0;
    let waitSum = 0;
    let queueSum = 0;
    let samples = 0;

    let lastFrame = sim.lastFrame!;
    for (let i = 0; i < steps; i++) {
      lastFrame = sim.step(dt, {
        mode: params.controller,
        onDecision: (state, actionIdx, prob, value, reward) => {
          totalReward += reward;
          if (params.controller === 'dqn') {
            if (prevDqnState) {
              params.models.dqn.updateTD(prevDqnState, prevDqnAction, reward, state, {
                useLSTM: false,
                useGNN: false,
                useWeather: true,
                useEmergency: true,
              });
            }
            prevDqnState = state;
            prevDqnAction = actionIdx;
          } else {
            trajectory.push({ state, actionIdx, oldProb: prob, reward, value });
          }
        },
      });
      if (i % 8 === 0) {
        waitSum += lastFrame.summary.avgWaitingTimeSec;
        queueSum += lastFrame.summary.totalQueue;
        samples++;
      }
    }

    if (params.controller === 'dqn') {
      params.models.dqn.finishEpisode();
    } else if (params.controller === 'ppo') {
      params.models.ppo.updateRollout(trajectory, {
        useLSTM: true,
        useGNN: false,
        useWeather: true,
        useEmergency: true,
      });
    } else {
      params.models.gnnPpo.updateRollout(trajectory, FULL_ABLATION_FLAGS);
    }

    params.historyTarget.push({
      episode: startIdx + ep,
      controller: params.controller,
      totalReward: Number(totalReward.toFixed(2)),
      avgWaitSec: Number((waitSum / Math.max(1, samples)).toFixed(2)),
      avgQueue: Number((queueSum / Math.max(1, samples)).toFixed(2)),
      throughput: lastFrame.summary.throughputTotal,
      co2Kg: lastFrame.emissions.cumulativeCo2Kg,
    });
  }
}

export function runWhatIfExperiment(
  req: WhatIfRequest,
  models: {
    lstm: TemporalLSTMForecaster;
    dqn: LinearDQNAgent;
    ppo: PPOActorCriticAgent;
    gnnPpo: PPOActorCriticAgent;
  }
): WhatIfResult {
  const baseline = runHeadlessEpisode({
    controller: req.baselineController,
    durationSec: req.durationSec,
    demandMultiplier: req.demandMultiplier,
    nsEwRatio: req.nsEwRatio,
    weather: req.weather,
    emergencyAtSec: req.emergencyEnabled ? Math.min(35, req.durationSec * 0.3) : null,
    pedestrianDemand: req.pedestrianDemand,
    emergencyPriorityEnabled: false,
    seed: req.seed,
    models,
  });

  const candidate = runHeadlessEpisode({
    controller: req.candidateController,
    durationSec: req.durationSec,
    demandMultiplier: req.demandMultiplier,
    nsEwRatio: req.nsEwRatio,
    weather: req.weather,
    emergencyAtSec: req.emergencyEnabled ? Math.min(35, req.durationSec * 0.3) : null,
    pedestrianDemand: req.pedestrianDemand,
    emergencyPriorityEnabled: req.emergencyEnabled,
    seed: req.seed,
    models,
  });

  const pct = (cand: number, base: number) =>
    base > 1e-6 ? Number((((cand - base) / base) * 100).toFixed(2)) : 0;

  const deltas = {
    waitingTimePct: pct(candidate.avgWaitingTimeSec, baseline.avgWaitingTimeSec),
    queuePct: pct(candidate.avgQueueLength, baseline.avgQueueLength),
    speedPct: pct(candidate.avgSpeedKmh, baseline.avgSpeedKmh),
    throughputPct: pct(candidate.throughputVehicles, baseline.throughputVehicles),
    co2Pct: pct(candidate.totalCo2Kg, baseline.totalCo2Kg),
    fuelPct: pct(candidate.totalFuelL, baseline.totalFuelL),
    congestionPct: pct(candidate.congestionIndex, baseline.congestionIndex),
  };

  const recommendations: string[] = [];
  if (deltas.waitingTimePct < -3) {
    recommendations.push(
      `Measured waiting time decreased by ${Math.abs(deltas.waitingTimePct)}% (${baseline.avgWaitingTimeSec}s → ${candidate.avgWaitingTimeSec}s) under ${req.weather} conditions using ${CONTROLLER_LABELS[req.candidateController]}.`
    );
  } else if (deltas.waitingTimePct > 3) {
    recommendations.push(
      `Measured waiting time increased by ${deltas.waitingTimePct}% vs baseline; train the RL policy further on this demand profile (${req.demandMultiplier}x) before deployment.`
    );
  } else {
    recommendations.push(
      `Measured waiting time delta (${deltas.waitingTimePct}%) was within ±3% of baseline on seed ${req.seed}; run multi-seed benchmarking for statistical significance.`
    );
  }

  if (deltas.co2Pct < -1) {
    recommendations.push(
      `HBEFA3 CO2 emissions dropped by ${Math.abs(deltas.co2Pct)}% (${baseline.totalCo2Kg} kg → ${candidate.totalCo2Kg} kg), saving ${(baseline.totalFuelL - candidate.totalFuelL).toFixed(3)} L fuel over ${req.durationSec}s.`
    );
  } else {
    recommendations.push(
      `Measured CO2 emissions changed by ${deltas.co2Pct > 0 ? '+' : ''}${deltas.co2Pct}% (${baseline.totalCo2Kg} kg → ${candidate.totalCo2Kg} kg).`
    );
  }

  if (req.emergencyEnabled) {
    recommendations.push(
      `Emergency vehicle measured delay: ${candidate.emergencyDelaySec}s (candidate) vs ${baseline.emergencyDelaySec}s (baseline).`
    );
  }

  const result: WhatIfResult = {
    id: `whatif-${Date.now()}`,
    createdAt: new Date().toISOString(),
    request: req,
    baseline,
    candidate,
    deltas,
    recommendations,
  };

  appendExperimentRecord({
    id: result.id,
    createdAt: result.createdAt,
    type: 'what_if',
    title: req.name || `What-If: ${req.candidateController} vs ${req.baselineController}`,
    scenario: `${req.weather} · ${req.demandMultiplier}x demand · ${req.durationSec}s`,
    seeds: [req.seed],
    summary: `Wait Δ ${deltas.waitingTimePct}% · Queue Δ ${deltas.queuePct}% · CO2 Δ ${deltas.co2Pct}%`,
    payload: result,
  });

  return result;
}

export function runBenchmarkSuite(params: {
  scenarioId: string;
  seeds: number[];
  durationSec: number;
  models: {
    lstm: TemporalLSTMForecaster;
    dqn: LinearDQNAgent;
    ppo: PPOActorCriticAgent;
    gnnPpo: PPOActorCriticAgent;
  };
}): {
  scenario: ScenarioDefinition;
  rows: BenchmarkRow[];
  stats: StatisticalComparison[];
} {
  const scenario =
    EXPERIMENTAL_SCENARIOS.find((s) => s.id === params.scenarioId) ??
    EXPERIMENTAL_SCENARIOS[0];

  const controllers: ControllerType[] = [
    'fixed_time',
    'actuated',
    'dqn',
    'ppo',
    'gnn_ppo',
  ];

  const runsByController = {} as Record<ControllerType, EpisodeSummaryMetrics[]>;
  const rows: BenchmarkRow[] = controllers.map((ctrl) => {
    const runs = params.seeds.map((seed) =>
      runHeadlessEpisode({
        controller: ctrl,
        durationSec: params.durationSec,
        demandMultiplier: scenario.demandMultiplier,
        nsEwRatio: scenario.nsEwRatio,
        weather: scenario.weather,
        emergencyAtSec: scenario.emergencyAtSec,
        pedestrianDemand: scenario.pedestrianDemand,
        emergencyPriorityEnabled: ctrl === 'gnn_ppo' || ctrl === 'ppo',
        seed,
        models: params.models,
      })
    );
    runsByController[ctrl] = runs;

    return {
      controller: ctrl,
      label: CONTROLLER_LABELS[ctrl],
      seeds: params.seeds,
      waitingTimeMean: Number(mean(runs.map((r) => r.avgWaitingTimeSec)).toFixed(2)),
      waitingTimeStd: Number(std(runs.map((r) => r.avgWaitingTimeSec)).toFixed(2)),
      queueMean: Number(mean(runs.map((r) => r.avgQueueLength)).toFixed(2)),
      queueStd: Number(std(runs.map((r) => r.avgQueueLength)).toFixed(2)),
      throughputMean: Number(mean(runs.map((r) => r.throughputVehicles)).toFixed(1)),
      throughputStd: Number(std(runs.map((r) => r.throughputVehicles)).toFixed(1)),
      avgSpeedMean: Number(mean(runs.map((r) => r.avgSpeedKmh)).toFixed(2)),
      avgSpeedStd: Number(std(runs.map((r) => r.avgSpeedKmh)).toFixed(2)),
      travelTimeMean: Number(mean(runs.map((r) => r.avgTravelTimeSec)).toFixed(2)),
      co2KgMean: Number(mean(runs.map((r) => r.totalCo2Kg)).toFixed(3)),
      co2KgStd: Number(std(runs.map((r) => r.totalCo2Kg)).toFixed(3)),
      fuelLMean: Number(mean(runs.map((r) => r.totalFuelL)).toFixed(3)),
      emergencyDelayMean: Number(mean(runs.map((r) => r.emergencyDelaySec)).toFixed(2)),
      inferenceMsMean: Number(
        (mean(runs.map((r) => r.computeTimeMs)) / Math.max(1, params.durationSec / 4)).toFixed(3)
      ),
    };
  });

  const stats: StatisticalComparison[] = [
    computeStatisticalComparison(
      'Fixed-Time',
      'GNN + LSTM + PPO',
      runsByController.fixed_time,
      runsByController.gnn_ppo
    ),
    computeStatisticalComparison(
      'Actuated Rule',
      'GNN + LSTM + PPO',
      runsByController.actuated,
      runsByController.gnn_ppo
    ),
  ];

  ensureDir(RESULTS_DIR);
  fs.writeFileSync(LATEST_BENCHMARK_FILE, JSON.stringify({ scenario, rows, stats }, null, 2), 'utf-8');
  saveBenchmarkSvgPlot(scenario.label, rows);

  appendExperimentRecord({
    id: `bench-${Date.now()}`,
    createdAt: new Date().toISOString(),
    type: 'benchmark',
    title: `Benchmark: ${scenario.label}`,
    scenario: `${scenario.weather} · ${scenario.demandMultiplier}x · ${params.seeds.length} seeds`,
    seeds: params.seeds,
    summary: `Fixed-Time wait ${rows[0].waitingTimeMean}s vs GNN+PPO ${rows[4].waitingTimeMean}s (p=${stats[0].waitPValue})`,
    payload: { scenario, rows, stats },
  });

  return { scenario, rows, stats };
}

export function runAblationStudy(params: {
  scenarioId: string;
  seeds: number[];
  durationSec: number;
  models: {
    lstm: TemporalLSTMForecaster;
    dqn: LinearDQNAgent;
    ppo: PPOActorCriticAgent;
    gnnPpo: PPOActorCriticAgent;
  };
}): { scenario: ScenarioDefinition; rows: AblationRow[] } {
  const scenario =
    EXPERIMENTAL_SCENARIOS.find((s) => s.id === params.scenarioId) ??
    EXPERIMENTAL_SCENARIOS[7];

  const variants: {
    variantId: AblationRow['variantId'];
    label: string;
    flags: AblationFlags;
  }[] = [
    { variantId: 'A', label: 'A. RL Only (No Prediction / GNN)', flags: { useLSTM: false, useGNN: false, useWeather: false, useEmergency: false } },
    { variantId: 'B', label: 'B. RL + LSTM Prediction', flags: { useLSTM: true, useGNN: false, useWeather: false, useEmergency: false } },
    { variantId: 'C', label: 'C. RL + GNN Spatial Encoder', flags: { useLSTM: false, useGNN: true, useWeather: false, useEmergency: false } },
    { variantId: 'D', label: 'D. RL + LSTM + GNN', flags: { useLSTM: true, useGNN: true, useWeather: false, useEmergency: false } },
    { variantId: 'E', label: 'E. RL + LSTM + GNN + Weather', flags: { useLSTM: true, useGNN: true, useWeather: true, useEmergency: false } },
    { variantId: 'F', label: 'F. Full System (+ Emergency Priority)', flags: { useLSTM: true, useGNN: true, useWeather: true, useEmergency: true } },
  ];

  const rows: AblationRow[] = variants.map((v) => {
    const runs = params.seeds.map((seed) =>
      runHeadlessEpisode({
        controller: 'gnn_ppo',
        durationSec: params.durationSec,
        demandMultiplier: scenario.demandMultiplier,
        nsEwRatio: scenario.nsEwRatio,
        weather: scenario.weather,
        emergencyAtSec: scenario.emergencyAtSec ?? 35,
        pedestrianDemand: scenario.pedestrianDemand,
        emergencyPriorityEnabled: v.flags.useEmergency,
        seed,
        models: params.models,
        ablationFlags: v.flags,
      })
    );

    return {
      variantId: v.variantId,
      label: v.label,
      components: {
        rl: true,
        lstm: v.flags.useLSTM,
        gnn: v.flags.useGNN,
        weather: v.flags.useWeather,
        emergency: v.flags.useEmergency,
      },
      waitingTimeMean: Number(mean(runs.map((r) => r.avgWaitingTimeSec)).toFixed(2)),
      waitingTimeStd: Number(std(runs.map((r) => r.avgWaitingTimeSec)).toFixed(2)),
      queueMean: Number(mean(runs.map((r) => r.avgQueueLength)).toFixed(2)),
      co2KgMean: Number(mean(runs.map((r) => r.totalCo2Kg)).toFixed(3)),
      emergencyDelayMean: Number(mean(runs.map((r) => r.emergencyDelaySec)).toFixed(2)),
      throughputMean: Number(mean(runs.map((r) => r.throughputVehicles)).toFixed(1)),
    };
  });

  ensureDir(RESULTS_DIR);
  fs.writeFileSync(LATEST_ABLATION_FILE, JSON.stringify({ scenario, rows }, null, 2), 'utf-8');
  saveAblationSvgPlot(scenario.label, rows);

  appendExperimentRecord({
    id: `ablation-${Date.now()}`,
    createdAt: new Date().toISOString(),
    type: 'ablation',
    title: `Ablation Study (A–F): ${scenario.label}`,
    scenario: `${scenario.weather} · ${scenario.demandMultiplier}x · ${params.seeds.length} seeds`,
    seeds: params.seeds,
    summary: `Variant A wait ${rows[0].waitingTimeMean}s → Variant F wait ${rows[5].waitingTimeMean}s · EV delay ${rows[0].emergencyDelayMean}s → ${rows[5].emergencyDelayMean}s`,
    payload: { scenario, rows },
  });

  return { scenario, rows };
}

function saveBenchmarkSvgPlot(scenarioLabel: string, rows: BenchmarkRow[]) {
  ensureDir(PLOTS_DIR);
  const maxVal = Math.max(1, ...rows.map((r) => r.waitingTimeMean + r.waitingTimeStd));
  const bars = rows
    .map((r, i) => {
      const x = 70 + i * 115;
      const h = (r.waitingTimeMean / maxVal) * 180;
      const y = 230 - h;
      const errH = (r.waitingTimeStd / maxVal) * 180;
      const color = r.controller === 'gnn_ppo' ? '#1d4ed8' : '#64748b';
      return `<rect x="${x}" y="${y.toFixed(1)}" width="62" height="${h.toFixed(1)}" fill="${color}" rx="3"/>
        <line x1="${x + 31}" y1="${Math.max(30, y - errH).toFixed(1)}" x2="${x + 31}" y2="${Math.min(230, y + errH).toFixed(1)}" stroke="#0f172a" stroke-width="1.5"/>
        <text x="${x + 31}" y="${(y - 8).toFixed(1)}" text-anchor="middle" font-family="monospace" font-size="11" fill="#0f172a">${r.waitingTimeMean}s</text>
        <text x="${x + 31}" y="250" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#334155">${r.controller}</text>`;
    })
    .join('\n');

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="660" height="285" viewBox="0 0 660 285">
    <rect width="660" height="285" fill="#ffffff"/>
    <text x="330" y="24" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="600" fill="#0f172a">IEEE Fig. 1 — Mean Waiting Time (± SD): ${scenarioLabel}</text>
    <line x1="55" y1="230" x2="635" y2="230" stroke="#94a3b8" stroke-width="1"/>
    ${bars}
  </svg>`;
  fs.writeFileSync(path.join(PLOTS_DIR, 'fig1_controller_benchmark.svg'), svg, 'utf-8');
}

function saveAblationSvgPlot(scenarioLabel: string, rows: AblationRow[]) {
  ensureDir(PLOTS_DIR);
  const maxVal = Math.max(1, ...rows.map((r) => r.waitingTimeMean));
  const bars = rows
    .map((r, i) => {
      const x = 65 + i * 95;
      const h = (r.waitingTimeMean / maxVal) * 175;
      const y = 230 - h;
      const color = r.variantId === 'F' ? '#059669' : '#334155';
      return `<rect x="${x}" y="${y.toFixed(1)}" width="54" height="${h.toFixed(1)}" fill="${color}" rx="3"/>
        <text x="${x + 27}" y="${(y - 7).toFixed(1)}" text-anchor="middle" font-family="monospace" font-size="11" fill="#0f172a">${r.waitingTimeMean}s</text>
        <text x="${x + 27}" y="250" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#334155">Var ${r.variantId}</text>`;
    })
    .join('\n');

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="660" height="285" viewBox="0 0 660 285">
    <rect width="660" height="285" fill="#ffffff"/>
    <text x="330" y="24" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="600" fill="#0f172a">IEEE Fig. 2 — Component Ablation Study (A–F): ${scenarioLabel}</text>
    <line x1="50" y1="230" x2="635" y2="230" stroke="#94a3b8" stroke-width="1"/>
    ${bars}
  </svg>`;
  fs.writeFileSync(path.join(PLOTS_DIR, 'fig2_ablation_study.svg'), svg, 'utf-8');
}
