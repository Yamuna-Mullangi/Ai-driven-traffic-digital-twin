export type ApproachId = 'N' | 'S' | 'E' | 'W';

export type WeatherCondition = 'clear' | 'rain' | 'fog';

export type ControllerType =
  | 'fixed_time'
  | 'actuated'
  | 'dqn'
  | 'ppo'
  | 'gnn_ppo'
  | 'lstm_ppo'
  | 'lstm_gnn_ppo'
  | 'full_ppo';

export type VehicleType = 'car' | 'bus' | 'emergency';

export type SignalPhaseId =
  | 'NS_GREEN'
  | 'NS_YELLOW'
  | 'EW_GREEN'
  | 'EW_YELLOW';

export type SignalColor = 'green' | 'yellow' | 'red';

export type RLActionType =
  | 'KEEP_PHASE'
  | 'SWITCH_PHASE'
  | 'EXTEND_GREEN'
  | 'REDUCE_GREEN';

export interface VehicleState {
  id: string;
  type: VehicleType;
  approach: ApproachId;
  roadId?: string;
  lane: 0 | 1; // 0 = outer lane, 1 = inner lane
  x: number; // world coordinate meters (-120 to +120)
  z: number; // world coordinate meters (-120 to +120)
  heading: number; // radians in Three.js XZ plane
  speed: number; // m/s
  maxSpeed: number; // m/s
  acceleration: number; // m/s^2
  waitingTime: number; // seconds stopped/creeping
  distanceToStopLine: number; // meters, negative once past intersection
  co2RateGps: number; // g/s instantaneous CO2
  fuelRateMlps: number; // mL/s instantaneous fuel
  colorHex: string;
}

export interface ApproachMetrics {
  approach: ApproachId;
  vehicleCount: number;
  queueLength: number;
  avgSpeedKmh: number;
  avgWaitingTimeSec: number;
  occupancyPct: number;
  inflowVph: number;
  signalColor: SignalColor;
}

export interface WeatherPhysics {
  condition: WeatherCondition;
  label: string;
  precipitationMmH: number;
  visibilityMeters: number;
  temperatureC: number;
  humidityPct: number;
  windSpeedMs: number;
  speedLimitFactor: number; // 1.0 clear, 0.78 rain, 0.62 fog
  decelFactor: number; // 1.0 clear, 0.72 rain, 0.80 fog
  headwayFactor: number; // 1.0 clear, 1.32 rain, 1.45 fog
  emissionFactor: number; // 1.0 clear, 1.14 rain, 1.08 fog
}

export interface EmergencyEvent {
  vehicleId: string;
  approach: ApproachId;
  lane: 0 | 1;
  distanceMeters: number;
  etaSec: number;
  status: 'approaching' | 'preempting' | 'clearing' | 'cleared';
  signalAction: string;
  spawnSimTime: number;
  clearSimTime: number | null;
  delaySec: number;
  estimatedTimeSavedSec: number;
}

export interface EmissionSnapshot {
  co2RateGps: number;
  fuelRateMlps: number;
  noxRateMgps: number;
  coRateMgps: number;
  hcRateMgps: number;
  pmxRateMgps: number;
  cumulativeCo2Kg: number;
  cumulativeFuelL: number;
  cumulativeNoxG?: number;
  idleVehicleRatio: number;
}

export interface ExplainableDecision {
  id: string;
  simTime: number;
  timestamp: string;
  controller: ControllerType;
  action: RLActionType;
  previousPhase: SignalPhaseId;
  nextPhase: SignalPhaseId;
  reason: string;
  factors: {
    northQueue: number;
    southQueue: number;
    eastQueue: number;
    westQueue: number;
    predictedNsDemand: number;
    predictedEwDemand: number;
    gnnSpatialPressureNs: number;
    gnnSpatialPressureEw: number;
    weatherCondition: WeatherCondition;
    emergencyActive: boolean;
    phaseElapsedSec: number;
    rewardDelta: number;
  };
}

export interface GraphNodeState {
  id: string;
  label: string;
  x: number;
  y: number;
  features: {
    vehicleCount: number;
    queueLength: number;
    avgSpeedKmh: number;
    waitingTimeSec: number;
    signalPhaseNum: number;
  };
  embedding: number[]; // 4-dim real GNN message-passing output
  attentionScore: number;
}

export interface GraphEdgeState {
  id: string;
  source: string;
  target: string;
  roadLengthM: number;
  capacityVph: number;
  trafficFlowVph: number;
  travelTimeSec: number;
  congestionRatio: number;
}

export interface GNNStateSnapshot {
  nodes: GraphNodeState[];
  edges: GraphEdgeState[];
  nsSpatialScore: number;
  ewSpatialScore: number;
  networkCongestionIndex: number;
  inferenceTimeMs: number;
}

export interface LSTMForecastPoint {
  horizonMin: number;
  predictedTotalVehicles: number;
  predictedNsQueue: number;
  predictedEwQueue: number;
  predictedAvgSpeedKmh: number;
}

export interface ForecastBaselineRow {
  model: string;
  mae: number;
  rmse: number;
  mape: number;
  r2: number;
}

export interface LSTMModelStatus {
  trained: boolean;
  datasetSource: string;
  trainSamples: number;
  valSamples: number;
  testSamples: number;
  epochsCompleted: number;
  finalTrainLoss: number | null;
  finalValLoss: number | null;
  lossHistory: { epoch: number; trainLoss: number; valLoss: number }[];
  metrics: {
    mae: number | null;
    rmse: number | null;
    mape: number | null;
    r2: number | null;
  };
  baselineComparison: ForecastBaselineRow[];
  horizonMetrics: {
    horizonMin: number;
    mae: number;
    rmse: number;
    mape: number;
    r2: number;
    persistenceMae?: number;
    persistenceRmse?: number;
    winner?: 'LSTM' | 'Persistence' | 'Tie';
  }[];
  actualVsPredicted: {
    step: number;
    actual: number;
    predicted: number;
    baselinePersistence: number;
  }[];
  liveForecasts: LSTMForecastPoint[];
}

export interface GNNTrainingStatus {
  trained: boolean;
  epochsCompleted: number;
  samplesUsed: number;
  initialValRmse: number | null;
  finalValRmse: number | null;
  lossHistory: { epoch: number; trainMse: number; valMse: number }[];
}

export interface StatisticalComparison {
  baselineLabel: string;
  candidateLabel: string;
  nSeeds: number;
  waitDeltaMeanSec: number;
  waitDeltaCi95Sec: number;
  waitTStat: number;
  waitPValue: number;
  waitCohensD: number;
  co2DeltaMeanKg: number;
  co2PValue: number;
  statisticallySignificant: boolean;
}

export interface DatasetArtifactInfo {
  id: 'dataset_a' | 'dataset_b' | 'dataset_c';
  name: string;
  purpose: string;
  source: string;
  status: 'active_generated' | 'download_ready';
  filePath: string;
  rowCount: number;
  columns: string[];
  sampleRows: Record<string, string | number>[];
}

export interface RLTrainingStatus {
  dqnEpisodes: number;
  ppoEpisodes: number;
  gnnPpoEpisodes: number;
  activeAgentTrained: boolean;
  rewardHistory: {
    episode: number;
    controller: ControllerType;
    totalReward: number;
    avgWaitSec: number;
    avgQueue: number;
    throughput: number;
    co2Kg: number;
  }[];
  lastInferenceMs: number;
}

export interface SimulationConfig {
  controller: ControllerType;
  weather: WeatherCondition;
  demandMultiplier: number; // 0.4 to 2.2
  nsEwRatio: number; // 0.25 to 0.75 (fraction NS)
  pedestrianDemand: 'low' | 'medium' | 'high';
  emergencyPriorityEnabled: boolean;
  useLstm?: boolean;
  useGnn?: boolean;
  running: boolean;
  speedMultiplier: 1 | 2 | 4;
  seed: number;
}

export type MARLJunctionId = 'J0' | 'J1' | 'J2' | 'J3' | 'J4' | 'J5';

export interface MARLJunctionState {
  id: MARLJunctionId;
  label: string;
  gridX: number; // 0, 1, or 2
  gridY: number; // 0 or 1
  sceneX: number; // 3D world meters (0, 120, 240)
  sceneZ: number; // 3D world meters (0, 120)
  offsetMetersX: number; // Geospatial meters (0, 200, 400)
  offsetMetersZ: number; // Geospatial meters (0, 200)
  phase: SignalPhaseId;
  phaseElapsedSec: number;
  nsQueue: number;
  ewQueue: number;
  avgSpeedKmh: number;
  localReward: number;
  cooperativeReward: number;
  neighborMessageNorm: number;
  gnnEmbedding: number[]; // 4-dim inter-intersection 2-layer GCN embedding
  lastAction: RLActionType;
  emergencyWaveActive: boolean;
}

export interface MARLArterialLink {
  id: string;
  from: MARLJunctionId;
  to: MARLJunctionId;
  axis: 'NS' | 'EW';
  lengthMeters: number;
  platoonFlowVph: number;
  travelTimeSec: number;
  spillbackRatio: number; // 0..1 downstream queue saturation affecting upstream
  greenWaveSynced: boolean;
}

export interface MARLNetworkSnapshot {
  topology: '2x3_urban_grid';
  junctions: MARLJunctionState[];
  links: MARLArterialLink[];
  corridorVehicles: VehicleState[];
  totalNetworkVehicles: number;
  totalNetworkQueue: number;
  greenWaveScorePct: number;
  networkMeanQueue: number;
  coopWeight: number;
  gnnMessagePassingMs: number;
  modeLabel: string;
}

export interface SimulationTickFrame {
  engineSource: 'in_process_idm_krauss' | 'external_sumo_traci';
  simTime: number;
  stepCount: number;
  config: SimulationConfig;
  signal: {
    phase: SignalPhaseId;
    phaseElapsedSec: number;
    phaseTargetSec: number;
    nsColor: SignalColor;
    ewColor: SignalColor;
    pedestrianCrossingActive: boolean;
  };
  vehicles: VehicleState[];
  approaches: Record<ApproachId, ApproachMetrics>;
  weatherPhysics: WeatherPhysics;
  emissions: EmissionSnapshot;
  emergencyActive: EmergencyEvent | null;
  emergencyHistory: EmergencyEvent[];
  gnn: GNNStateSnapshot;
  marlNetwork: MARLNetworkSnapshot;
  lstmLiveForecasts: LSTMForecastPoint[];
  summary: {
    activeVehicles: number;
    totalQueue: number;
    avgSpeedKmh: number;
    avgWaitingTimeSec: number;
    throughputTotal: number;
    throughputVph: number;
    congestionIndex: number; // 0-100
    avgTravelTimeSec: number;
  };
  latestDecision: ExplainableDecision | null;
}

export interface TelemetryHistoryPoint {
  simTime: number;
  totalQueue: number;
  avgSpeedKmh: number;
  avgWaitingTimeSec: number;
  throughputVph: number;
  co2RateGps: number;
  fuelRateMlps: number;
  congestionIndex: number;
  activeVehicles: number;
  nsQueue: number;
  ewQueue: number;
}

export interface WhatIfRequest {
  name: string;
  durationSec: number;
  demandMultiplier: number;
  nsEwRatio: number;
  weather: WeatherCondition;
  emergencyEnabled: boolean;
  pedestrianDemand: 'low' | 'medium' | 'high';
  baselineController: ControllerType;
  candidateController: ControllerType;
  seed: number;
}

export interface EpisodeSummaryMetrics {
  controller: ControllerType;
  avgWaitingTimeSec: number;
  avgQueueLength: number;
  avgSpeedKmh: number;
  throughputVehicles: number;
  avgTravelTimeSec: number;
  totalCo2Kg: number;
  totalFuelL: number;
  congestionIndex: number;
  emergencyDelaySec: number;
  computeTimeMs: number;
}

export interface WhatIfResult {
  id: string;
  createdAt: string;
  request: WhatIfRequest;
  baseline: EpisodeSummaryMetrics;
  candidate: EpisodeSummaryMetrics;
  deltas: {
    waitingTimePct: number;
    queuePct: number;
    speedPct: number;
    throughputPct: number;
    co2Pct: number;
    fuelPct: number;
    congestionPct: number;
  };
  recommendations: string[];
}

export interface BenchmarkRow {
  controller: ControllerType;
  label: string;
  seeds: number[];
  waitingTimeMean: number;
  waitingTimeStd: number;
  queueMean: number;
  queueStd: number;
  throughputMean: number;
  throughputStd: number;
  avgSpeedMean: number;
  avgSpeedStd: number;
  travelTimeMean: number;
  co2KgMean: number;
  co2KgStd: number;
  fuelLMean: number;
  emergencyDelayMean: number;
  inferenceMsMean: number;
}

export interface AblationRow {
  variantId: 'A' | 'B' | 'C' | 'D' | 'E' | 'F';
  label: string;
  components: {
    rl: boolean;
    lstm: boolean;
    gnn: boolean;
    weather: boolean;
    emergency: boolean;
  };
  waitingTimeMean: number;
  waitingTimeStd: number;
  queueMean: number;
  co2KgMean: number;
  emergencyDelayMean: number;
  throughputMean: number;
}

export interface ExperimentRecord {
  id: string;
  createdAt: string;
  type: 'what_if' | 'benchmark' | 'ablation' | 'lstm_training' | 'rl_training';
  title: string;
  scenario: string;
  seeds: number[];
  summary: string;
  payload: unknown;
}
