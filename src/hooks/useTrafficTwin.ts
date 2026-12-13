import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AblationRow,
  ApproachId,
  BenchmarkRow,
  DatasetArtifactInfo,
  ExplainableDecision,
  ExperimentRecord,
  GNNTrainingStatus,
  LSTMModelStatus,
  RLTrainingStatus,
  SimulationConfig,
  SimulationTickFrame,
  StatisticalComparison,
  TelemetryHistoryPoint,
  WeatherCondition,
} from '../shared/types.ts';

export interface ScenarioMeta {
  id: string;
  label: string;
  demandMultiplier: number;
  nsEwRatio: number;
  weather: 'clear' | 'rain' | 'fog';
  emergencyAtSec: number | null;
  pedestrianDemand: 'low' | 'medium' | 'high';
}

export interface AnalyticsSnapshot {
  database?: string;
  counts?: Record<string, number>;
  aggregateRuns?: {
    avgWaitSec: number;
    avgCo2Kg: number;
    avgSpeedKmh: number;
  };
  liveSummary?: SimulationTickFrame['summary'];
  recentDecisions?: ExplainableDecision[];
}

export interface EvaluationArtifacts {
  benchmark?: { rows: BenchmarkRow[]; stats: StatisticalComparison[]; source?: string };
  ablation?: { rows: AblationRow[]; source?: string };
  allNineScenarios?: Array<{
    scenario: string;
    weather: string;
    fixedWait: number;
    proposedWait: number;
    fixedCo2: number;
    proposedCo2: number;
    evDelayProposed: number;
  }>;
  pemsBayHorizonReport?: {
    dataset?: string;
    num_sensors?: number;
    splits?: Record<string, number>;
    per_horizon_test_metrics_mph?: Array<Record<string, unknown>>;
  };
  weatherEmergencyReport?: {
    weather_analysis?: {
      empirical_and_params?: Record<string, Record<string, unknown>>;
    };
    mode_comparison?: Record<string, Array<Record<string, unknown>>>;
  };
  phase4RlReport?: {
    baseline_comparison?: Array<{
      strategy: string;
      aggregate: Record<string, { mean: number; std: number }>;
    }>;
  };
  phase5AblationReport?: {
    regimes?: Record<string, {
      variants: Array<{
        mode: string;
        label: string;
        state_dim: number;
        aggregate: Record<string, { mean: number; std: number }>;
      }>;
    }>;
  };
  phase6ScenarioReport?: {
    data_origin?: string;
    disclaimer?: string;
    'demand_variation_0.5_to_2.0'?: Record<string, Record<string, Record<string, { mean: number; std: number }>>>;
    scenario_matrix?: Record<string, Record<string, Record<string, { mean: number; std: number }>>>;
  };
}

export const DEFAULT_FASTAPI_WS_URL = 'ws://localhost:8000/ws/simulation';

function normalizeExperiments(data: Record<string, unknown>): ExperimentRecord[] {
  if (Array.isArray(data.experiments)) {
    return data.experiments as ExperimentRecord[];
  }
  if (Array.isArray(data.runs)) {
    return (data.runs as Array<Record<string, unknown>>).map((r) => ({
      id: String(r.id ?? ''),
      createdAt: String(r.created_at ?? new Date().toISOString()),
      type: 'what_if',
      title: String(r.scenario_name ?? 'SUMO Run'),
      scenario: `${String(r.controller ?? 'unknown')} · ${String(r.weather ?? 'clear')}`,
      seeds: [Number(r.seed ?? 42)],
      summary: `Wait ${Number(r.avg_waiting_time_sec ?? 0).toFixed(2)}s · Q ${Number(r.avg_queue_length ?? 0).toFixed(2)} · Speed ${Number(r.avg_speed_kmh ?? 0).toFixed(1)} km/h · TP ${Number(r.throughput_vehicles ?? 0)} · CO2 ${Number(r.total_co2_kg ?? 0).toFixed(3)} kg`,
      payload: r,
    }));
  }
  return [];
}

export function useTrafficTwin() {
  const [frame, setFrame] = useState<SimulationTickFrame | null>(null);
  const [telemetryHistory, setTelemetryHistory] = useState<TelemetryHistoryPoint[]>([]);
  const [decisions, setDecisions] = useState<ExplainableDecision[]>([]);
  const [lstm, setLstm] = useState<LSTMModelStatus | null>(null);
  const [gnnTraining, setGnnTraining] = useState<GNNTrainingStatus | null>(null);
  const [rl, setRl] = useState<RLTrainingStatus | null>(null);
  const [scenarios, setScenarios] = useState<ScenarioMeta[]>([]);
  const [datasets, setDatasets] = useState<DatasetArtifactInfo[]>([]);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [analytics, setAnalytics] = useState<AnalyticsSnapshot | null>(null);
  const [evaluationArtifacts, setEvaluationArtifacts] = useState<EvaluationArtifacts | null>(null);
  const [backendHealth, setBackendHealth] = useState<Record<string, unknown> | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [wsLatencyMs, setWsLatencyMs] = useState<number | null>(null);
  const [wsError, setWsError] = useState<string | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [reconnectNonce, setReconnectNonce] = useState(0);
  const [wsEndpoint, setWsEndpoint] = useState<string>(
    () => (import.meta.env.VITE_WS_SIMULATION_URL as string | undefined) || DEFAULT_FASTAPI_WS_URL
  );
  const wsRef = useRef<WebSocket | null>(null);
  const lastHistoryPushRef = useRef<number>(-1);

  const getApiBase = useCallback(() => {
    if (wsEndpoint === 'internal') return '';
    try {
      const u = new URL(wsEndpoint);
      const httpProto = u.protocol === 'wss:' ? 'https:' : 'http:';
      return `${httpProto}//${u.host}`;
    } catch {
      return 'http://localhost:8000';
    }
  }, [wsEndpoint]);

  const apiBase = getApiBase();
  const isDemoMode = wsEndpoint === 'internal';
  const isLiveSumo = !isDemoMode && frame?.engineSource === 'external_sumo_traci';

  const fetchSnapshot = useCallback(async () => {
    try {
      const base = getApiBase();
      const [stateRes, expRes, healthRes, evalRes, anaRes] = await Promise.all([
        fetch(`${base}/api/state`),
        fetch(`${base}/api/experiments`),
        fetch(`${base}/health`).catch(() => null),
        fetch(`${base}/api/evaluation-artifacts`).catch(() => null),
        fetch(`${base}/api/analytics`).catch(() => null),
      ]);

      if (!stateRes.ok) {
        const txt = await stateRes.text();
        setApiError(`Backend /api/state returned HTTP ${stateRes.status}: ${txt.slice(0, 140)}`);
      } else {
        const data = await stateRes.json();
        if (data.frame) setFrame(data.frame);
        if (Array.isArray(data.telemetryHistory)) setTelemetryHistory(data.telemetryHistory);
        if (Array.isArray(data.decisions)) setDecisions(data.decisions);
        if (data.lstm) setLstm(data.lstm);
        if (data.gnnTraining) setGnnTraining(data.gnnTraining);
        if (data.rl) setRl(data.rl);
        if (Array.isArray(data.scenarios)) setScenarios(data.scenarios);
        if (Array.isArray(data.datasets)) setDatasets(data.datasets);
        setApiError(null);
      }

      if (expRes.ok) {
        const expData = await expRes.json();
        setExperiments(normalizeExperiments(expData));
      }
      if (healthRes && healthRes.ok) {
        setBackendHealth(await healthRes.json());
      }
      if (evalRes && evalRes.ok) {
        setEvaluationArtifacts(await evalRes.json());
      }
      if (anaRes && anaRes.ok) {
        setAnalytics(await anaRes.json());
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to reach backend API';
      setApiError(`Cannot reach FastAPI backend (${getApiBase() || 'same-origin'}): ${msg}`);
    }
  }, [getApiBase]);

  useEffect(() => {
    fetchSnapshot();
  }, [fetchSnapshot, reconnectNonce]);

  useEffect(() => {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url =
      wsEndpoint === 'internal'
        ? `${proto}//${window.location.host}/ws/simulation`
        : wsEndpoint;

    let cancelled = false;
    let reconnectTimer = 0;

    function connect() {
      if (cancelled) return;
      try {
        const ws = new WebSocket(url);
        wsRef.current = ws;

        ws.onopen = () => {
          if (!cancelled) {
            setWsConnected(true);
            setWsError(null);
          }
        };

        ws.onmessage = (ev) => {
          if (cancelled) return;
          try {
            const msg = JSON.parse(ev.data);
            if (msg.type === 'error') {
              setWsError(String(msg.detail || 'WebSocket error'));
              return;
            }
            const tickFrame: SimulationTickFrame | undefined =
              msg.type === 'tick' ? msg.frame : msg.simTime !== undefined ? msg : undefined;
            if (!tickFrame) return;

            if (typeof msg.wsSentEpochMs === 'number') {
              const rawLat = Date.now() - Number(msg.wsSentEpochMs);
              setWsLatencyMs(Math.max(0.2, Math.round(rawLat * 10) / 10));
            }
            setFrame(tickFrame);
            setWsError(null);

            if (
              tickFrame.simTime - lastHistoryPushRef.current >= 2.0 ||
              tickFrame.simTime < lastHistoryPushRef.current
            ) {
              lastHistoryPushRef.current = tickFrame.simTime;
              const nQ = tickFrame.approaches.N?.queueLength ?? 0;
              const sQ = tickFrame.approaches.S?.queueLength ?? 0;
              const eQ = tickFrame.approaches.E?.queueLength ?? 0;
              const wQ = tickFrame.approaches.W?.queueLength ?? 0;
              const pt: TelemetryHistoryPoint = {
                simTime: tickFrame.simTime,
                totalQueue: tickFrame.summary.totalQueue,
                avgSpeedKmh: tickFrame.summary.avgSpeedKmh,
                avgWaitingTimeSec: tickFrame.summary.avgWaitingTimeSec,
                throughputVph: tickFrame.summary.throughputVph,
                co2RateGps: tickFrame.emissions.co2RateGps,
                fuelRateMlps: tickFrame.emissions.fuelRateMlps,
                congestionIndex: tickFrame.summary.congestionIndex,
                activeVehicles: tickFrame.summary.activeVehicles,
                nsQueue: nQ + sQ,
                ewQueue: eQ + wQ,
              };
              setTelemetryHistory((prev) => {
                if (tickFrame.simTime < (prev[prev.length - 1]?.simTime ?? 0)) {
                  return [pt];
                }
                const next = [...prev, pt];
                return next.length > 100 ? next.slice(-100) : next;
              });
            }

            if (tickFrame.latestDecision) {
              const latest = tickFrame.latestDecision;
              setDecisions((prev) => {
                if (prev[0]?.id === latest.id) return prev;
                return [latest, ...prev].slice(0, 60);
              });
            }
          } catch {
            // ignore malformed frame
          }
        };

        ws.onclose = (ev) => {
          if (!cancelled) {
            setWsConnected(false);
            setWsError(
              `WebSocket disconnected from ${url}${ev.reason ? ` (${ev.reason})` : ''} — retrying...`
            );
            reconnectTimer = window.setTimeout(connect, 2500);
          }
        };

        ws.onerror = () => {
          if (!cancelled) {
            setWsError(`WebSocket connection failed to ${url}. Ensure FastAPI backend is running.`);
          }
          ws.close();
        };
      } catch (err) {
        setWsConnected(false);
        setWsError(err instanceof Error ? err.message : `Invalid WebSocket URL: ${url}`);
      }
    }

    connect();
    return () => {
      cancelled = true;
      window.clearTimeout(reconnectTimer);
      wsRef.current?.close();
    };
  }, [wsEndpoint, reconnectNonce]);

  const updateConfig = useCallback(
    async (patch: Partial<SimulationConfig>) => {
      setFrame((prev) => (prev ? { ...prev, config: { ...prev.config, ...patch } } : prev));
      try {
        const res = await fetch(`${getApiBase()}/api/config`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(patch),
        });
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        const data = await res.json();
        if (data.frame) {
          setFrame({
            ...data.frame,
            config: data.config ? { ...data.config } : data.frame.config,
          });
        }
        setApiError(null);
      } catch (err) {
        setApiError(
          `Failed to update simulation config: ${err instanceof Error ? err.message : 'network error'}`
        );
      }
    },
    [getApiBase]
  );

  const resetSimulation = useCallback(
    async (seed?: number) => {
      try {
        const res = await fetch(`${getApiBase()}/api/reset`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ seed }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (data.frame) setFrame(data.frame);
        setTelemetryHistory([]);
        setDecisions([]);
        lastHistoryPushRef.current = -1;
        setApiError(null);
      } catch (err) {
        setApiError(`Reset failed: ${err instanceof Error ? err.message : 'network error'}`);
      }
    },
    [getApiBase]
  );

  const startSimulation = useCallback(
    async (opts?: { seed?: number; demandMultiplier?: number; weather?: WeatherCondition }) => {
      try {
        const endpoint = isDemoMode ? '/api/config' : `${getApiBase()}/api/simulation/start`;
        const res = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(isDemoMode ? { running: true } : opts ?? {}),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (data.frame) setFrame(data.frame);
        setApiError(null);
      } catch (err) {
        setApiError(`Start failed: ${err instanceof Error ? err.message : 'network error'}`);
      }
    },
    [getApiBase, isDemoMode]
  );

  const stopSimulation = useCallback(async () => {
    try {
      const endpoint = isDemoMode ? '/api/config' : `${getApiBase()}/api/simulation/stop`;
      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: isDemoMode ? JSON.stringify({ running: false }) : undefined,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      await fetchSnapshot();
      setApiError(null);
    } catch (err) {
      setApiError(`Stop failed: ${err instanceof Error ? err.message : 'network error'}`);
    }
  }, [fetchSnapshot, getApiBase, isDemoMode]);

  const dispatchEmergency = useCallback(
    async (approach?: ApproachId) => {
      try {
        const res = await fetch(`${getApiBase()}/api/emergency`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ approach }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (data.frame) setFrame(data.frame);
        setApiError(null);
        return data.event ?? data.vehicle_id;
      } catch (err) {
        setApiError(
          `Emergency dispatch failed: ${err instanceof Error ? err.message : 'network error'}`
        );
        return null;
      }
    },
    [getApiBase]
  );

  const addNormalVehicle = useCallback(
    async (approach: ApproachId = 'N', vtype: 'car' | 'bus' = 'car') => {
      try {
        const res = await fetch(`${getApiBase()}/api/vehicles/add`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ approach, vtype }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (data.frame) setFrame(data.frame);
        setApiError(null);
        return data.vehicle_id as string;
      } catch (err) {
        setApiError(
          `Add vehicle failed: ${err instanceof Error ? err.message : 'network error'}`
        );
        return null;
      }
    },
    [getApiBase]
  );

  const clearVehicles = useCallback(async () => {
    try {
      const res = await fetch(`${getApiBase()}/api/vehicles/clear`, {
        method: 'POST',
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data.frame) setFrame(data.frame);
      setApiError(null);
      return Number(data.removed ?? 0);
    } catch (err) {
      setApiError(
        `Clear vehicles failed: ${err instanceof Error ? err.message : 'network error'}`
      );
      return 0;
    }
  }, [getApiBase]);

  const optimizeNow = useCallback(async () => {
    const res = await fetch(`${getApiBase()}/api/optimize`, { method: 'POST' });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(`POST /api/optimize failed (${res.status}): ${txt}`);
    }
    const data = await res.json();
    if (data.decision) {
      setDecisions((prev) => {
        if (prev[0]?.id === data.decision.id) return prev;
        return [data.decision, ...prev].slice(0, 60);
      });
    }
    await fetchSnapshot();
    return data;
  }, [fetchSnapshot, getApiBase]);

  const refreshAnalytics = useCallback(async () => {
    try {
      const base = getApiBase();
      const [anaRes, expRes, evalRes] = await Promise.all([
        fetch(`${base}/api/analytics`).catch(() => null),
        fetch(`${base}/api/experiments`),
        fetch(`${base}/api/evaluation-artifacts`).catch(() => null),
      ]);
      if (anaRes && anaRes.ok) setAnalytics(await anaRes.json());
      if (expRes.ok) setExperiments(normalizeExperiments(await expRes.json()));
      if (evalRes && evalRes.ok) setEvaluationArtifacts(await evalRes.json());
    } catch (err) {
      setApiError(
        `Failed to refresh analytics: ${err instanceof Error ? err.message : 'network error'}`
      );
    }
  }, [getApiBase]);

  const refreshExperiments = useCallback(async () => {
    await refreshAnalytics();
  }, [refreshAnalytics]);

  const retryConnection = useCallback(() => {
    setApiError(null);
    setWsError(null);
    setReconnectNonce((n) => n + 1);
  }, []);

  return {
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
    setDatasets,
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
    fetchSnapshot,
    retryConnection,
  };
}
