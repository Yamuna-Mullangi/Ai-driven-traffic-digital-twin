import {
  ApproachId,
  ApproachMetrics,
  ControllerType,
  EmergencyEvent,
  EmissionSnapshot,
  ExplainableDecision,
  MARLNetworkSnapshot,
  RLActionType,
  SignalColor,
  SignalPhaseId,
  SimulationConfig,
  SimulationTickFrame,
  TelemetryHistoryPoint,
  VehicleState,
  VehicleType,
} from '../shared/types.ts';
import { runGNNForwardPass } from './gnn.ts';
import { TemporalLSTMForecaster, TrafficTimeStepSample } from './lstm.ts';
import { MARLGridCoordinator } from './marlGrid.ts';
import { SeededRNG } from './prng.ts';
import {
  AblationFlags,
  buildExplanation,
  computeMultiObjectiveReward,
  FULL_ABLATION_FLAGS,
  LinearDQNAgent,
  PPOActorCriticAgent,
  RLStateVector,
} from './rl.ts';
import { getWeatherPhysics } from './weather.ts';

interface InternalVehicle {
  id: string;
  type: VehicleType;
  approach: ApproachId;
  lane: 0 | 1;
  s: number; // position along corridor from -110m (spawn) to +110m (exit); intersection center at 0, stop line at -14m
  speed: number; // m/s
  baseMaxSpeed: number; // m/s
  length: number; // meters
  acceleration: number; // m/s^2
  spawnTime: number;
  waitingTime: number;
  co2RateGps: number;
  fuelRateMlps: number;
  colorHex: string;
}

const SPAWN_S = -108;
const STOP_LINE_S = -14.5;
const EXIT_S = 108;
const YELLOW_DURATION = 3.5;
const MIN_GREEN_BASE = 10;
const MAX_GREEN_BASE = 52;
const FIXED_GREEN_DURATION = 28;

// Right-hand driving lane lateral offsets (meters from road centerline)
const LANE_OFFSET: Record<0 | 1, number> = {
  0: 5.4, // outer curb lane
  1: 2.0, // inner lane near median
};

const CAR_PALETTE = [
  '#334155',
  '#475569',
  '#1E3A5F',
  '#64748B',
  '#0F4C81',
  '#7C2D12',
  '#3F6212',
  '#94A3B8',
];

function approachToWorld(
  approach: ApproachId,
  s: number,
  lane: 0 | 1
): { x: number; z: number; heading: number } {
  const lat = LANE_OFFSET[lane];
  switch (approach) {
    case 'N': // Heading South (+Z), right-hand side is -X
      return { x: -lat, z: s, heading: 0 };
    case 'S': // Heading North (-Z), right-hand side is +X
      return { x: lat, z: -s, heading: Math.PI };
    case 'E': // Heading West (-X), right-hand side is -Z
      return { x: -s, z: -lat, heading: -Math.PI / 2 };
    case 'W': // Heading East (+X), right-hand side is +Z
      return { x: s, z: lat, heading: Math.PI / 2 };
  }
}

/**
 * HBEFA3-calibrated instantaneous emission equations (g/s CO2, mL/s fuel, mg/s NOx/CO/HC/PMx)
 * as a function of physical speed v (m/s), acceleration a (m/s^2), vehicle class, and weather drag.
 */
function computeHBEFA3Emissions(
  v: number,
  a: number,
  type: VehicleType,
  weatherEmissionFactor: number
) {
  const posAccel = Math.max(0, a);
  const classScale = type === 'bus' ? 2.65 : type === 'emergency' ? 1.55 : 1.0;
  // Base idle burn + aerodynamic/rolling load + positive acceleration power demand
  const co2Base = 0.62 + 0.048 * v + 0.0021 * v * v + 0.42 * v * posAccel + 0.35 * posAccel;
  const co2RateGps = co2Base * classScale * weatherEmissionFactor;
  // ~2.31 kg CO2 per liter gasoline/diesel blend -> 1 g CO2 ≈ 0.433 mL fuel
  const fuelRateMlps = co2RateGps * 0.433;
  const noxRateMgps = co2RateGps * (type === 'bus' ? 4.8 : 1.9);
  const coRateMgps = co2RateGps * (v < 2 ? 9.2 : 4.5);
  const hcRateMgps = co2RateGps * (v < 2 ? 1.8 : 0.75);
  const pmxRateMgps = co2RateGps * (type === 'bus' ? 0.24 : 0.07);

  return { co2RateGps, fuelRateMlps, noxRateMgps, coRateMgps, hcRateMgps, pmxRateMgps };
}

export class MicroscopicTrafficSimulator {
  private config: SimulationConfig;
  private rng: SeededRNG;
  private vehicles: InternalVehicle[] = [];
  private simTime = 0;
  private stepCount = 0;
  private vehicleSeq = 1;

  // Signal controller state
  private phase: SignalPhaseId = 'NS_GREEN';
  private phaseElapsedSec = 0;
  private phaseTargetSec = FIXED_GREEN_DURATION;
  private decisionCooldownSec = 0;

  // Cumulative metrics
  private throughputTotal = 0;
  private throughputWindowTimestamps: number[] = [];
  private completedTravelTimes: number[] = [];
  private cumulativeCo2Kg = 0;
  private cumulativeFuelL = 0;

  // Emergency vehicle tracking
  private activeEmergency: EmergencyEvent | null = null;
  private emergencyHistory: EmergencyEvent[] = [];

  // AI modules
  private lstm: TemporalLSTMForecaster;
  private dqn: LinearDQNAgent;
  private ppo: PPOActorCriticAgent;
  private gnnPpo: PPOActorCriticAgent;
  private marlGrid: MARLGridCoordinator;
  private ablationFlags: AblationFlags;

  // Histories
  private telemetryHistory: TelemetryHistoryPoint[] = [];
  private lstmSampleBuffer: TrafficTimeStepSample[] = [];
  private decisionLog: ExplainableDecision[] = [];
  private latestDecision: ExplainableDecision | null = null;
  private lastInferenceMs = 0.12;
  private lastSampleRecordTime = -1;
  private lastThroughputForReward = 0;

  // Optional external training hooks
  public lastFrame: SimulationTickFrame | null = null;

  constructor(
    initialConfig: Partial<SimulationConfig> = {},
    sharedModels?: {
      lstm: TemporalLSTMForecaster;
      dqn: LinearDQNAgent;
      ppo: PPOActorCriticAgent;
      gnnPpo: PPOActorCriticAgent;
    },
    ablationFlags: AblationFlags = FULL_ABLATION_FLAGS
  ) {
    this.config = {
      controller: initialConfig.controller ?? 'gnn_ppo',
      weather: initialConfig.weather ?? 'clear',
      demandMultiplier: initialConfig.demandMultiplier ?? 1.0,
      nsEwRatio: initialConfig.nsEwRatio ?? 0.52,
      pedestrianDemand: initialConfig.pedestrianDemand ?? 'low',
      emergencyPriorityEnabled: initialConfig.emergencyPriorityEnabled ?? true,
      running: initialConfig.running ?? true,
      speedMultiplier: initialConfig.speedMultiplier ?? 1,
      seed: initialConfig.seed ?? 42,
    };
    this.rng = new SeededRNG(this.config.seed);
    this.lstm = sharedModels?.lstm ?? new TemporalLSTMForecaster(42);
    this.dqn = sharedModels?.dqn ?? new LinearDQNAgent(101);
    this.ppo = sharedModels?.ppo ?? new PPOActorCriticAgent(202, false);
    this.gnnPpo = sharedModels?.gnnPpo ?? new PPOActorCriticAgent(303, true);
    this.marlGrid = new MARLGridCoordinator();
    this.ablationFlags = ablationFlags;

    // Seed initial vehicles realistically spaced along approaches so the scene opens populated
    this.seedInitialTraffic();
    this.lastFrame = this.buildTickFrame(
      this.computeApproachMetrics(),
      this.computeEmissionsSnapshot(0.1)
    );
  }

  private seedInitialTraffic() {
    const approaches: ApproachId[] = ['N', 'S', 'E', 'W'];
    for (const app of approaches) {
      for (let lane = 0 as 0 | 1; lane <= 1; lane = (lane + 1) as 0 | 1) {
        const count = 2 + Math.floor(this.rng.next() * 2);
        for (let i = 0; i < count; i++) {
          const s = -24 - i * 24 - this.rng.range(0, 6);
          const isBus = this.rng.next() < 0.14;
          this.vehicles.push({
            id: `VEH-${String(this.vehicleSeq++).padStart(4, '0')}`,
            type: isBus ? 'bus' : 'car',
            approach: app,
            lane,
            s,
            speed: this.rng.range(5, 11),
            baseMaxSpeed: isBus ? 11.5 : this.rng.range(13.2, 15.2),
            length: isBus ? 9.5 : 4.5,
            acceleration: 0,
            spawnTime: 0,
            waitingTime: 0,
            co2RateGps: 1.1,
            fuelRateMlps: 0.48,
            colorHex: isBus ? '#D97706' : this.rng.pick(CAR_PALETTE),
          });
        }
      }
    }
  }

  public getConfig(): SimulationConfig {
    return { ...this.config };
  }

  public updateConfig(patch: Partial<SimulationConfig>) {
    this.config = { ...this.config, ...patch };
    if (this.lastFrame) {
      this.lastFrame = {
        ...this.lastFrame,
        config: { ...this.config },
        weatherPhysics: getWeatherPhysics(this.config.weather),
      };
    }
  }

  public reset(newSeed?: number) {
    if (newSeed !== undefined) this.config.seed = newSeed;
    this.rng = new SeededRNG(this.config.seed);
    this.vehicles = [];
    this.simTime = 0;
    this.stepCount = 0;
    this.vehicleSeq = 1;
    this.phase = 'NS_GREEN';
    this.phaseElapsedSec = 0;
    this.phaseTargetSec = FIXED_GREEN_DURATION;
    this.decisionCooldownSec = 0;
    this.throughputTotal = 0;
    this.throughputWindowTimestamps = [];
    this.completedTravelTimes = [];
    this.cumulativeCo2Kg = 0;
    this.cumulativeFuelL = 0;
    this.activeEmergency = null;
    this.telemetryHistory = [];
    this.decisionLog = [];
    this.latestDecision = null;
    this.lastSampleRecordTime = -1;
    this.lastThroughputForReward = 0;
    this.marlGrid.reset();
    this.seedInitialTraffic();
    this.lastFrame = this.buildTickFrame(
      this.computeApproachMetrics(),
      this.computeEmissionsSnapshot(0.1)
    );
  }

  public dispatchEmergencyVehicle(approach?: ApproachId): EmergencyEvent {
    const chosen: ApproachId =
      approach ?? this.rng.pick(['N', 'S', 'E', 'W'] as const);
    const lane: 0 | 1 = 1; // Inner priority lane
    const id = `EV-${String(this.vehicleSeq++).padStart(3, '0')}`;

    // Clear overlapping spawn space if needed
    this.vehicles = this.vehicles.filter(
      (v) => !(v.approach === chosen && v.lane === lane && v.s < SPAWN_S + 16)
    );

    const veh: InternalVehicle = {
      id,
      type: 'emergency',
      approach: chosen,
      lane,
      s: SPAWN_S,
      speed: 14.5,
      baseMaxSpeed: 19.5, // ~70 km/h urban emergency response
      length: 6.4,
      acceleration: 0,
      spawnTime: this.simTime,
      waitingTime: 0,
      co2RateGps: 2.2,
      fuelRateMlps: 0.95,
      colorHex: '#DC2626',
    };
    this.vehicles.push(veh);

    const dist = Math.abs(STOP_LINE_S - SPAWN_S);
    const evt: EmergencyEvent = {
      vehicleId: id,
      approach: chosen,
      lane,
      distanceMeters: Number(dist.toFixed(1)),
      etaSec: Number((dist / veh.speed).toFixed(1)),
      status: 'approaching',
      signalAction: this.config.emergencyPriorityEnabled
        ? 'Monitoring corridor for safe preemption'
        : 'Priority disabled (normal signal operation)',
      spawnSimTime: Number(this.simTime.toFixed(1)),
      clearSimTime: null,
      delaySec: 0,
      estimatedTimeSavedSec: 0,
    };
    this.activeEmergency = evt;
    return evt;
  }

  public getTelemetryHistory(): TelemetryHistoryPoint[] {
    return this.telemetryHistory;
  }

  public getDecisionLog(): ExplainableDecision[] {
    return this.decisionLog;
  }

  public getLstmSampleBuffer(): TrafficTimeStepSample[] {
    return this.lstmSampleBuffer;
  }

  public getLastInferenceMs(): number {
    return this.lastInferenceMs;
  }

  private getSignalColors(): { ns: SignalColor; ew: SignalColor } {
    switch (this.phase) {
      case 'NS_GREEN':
        return { ns: 'green', ew: 'red' };
      case 'NS_YELLOW':
        return { ns: 'yellow', ew: 'red' };
      case 'EW_GREEN':
        return { ns: 'red', ew: 'green' };
      case 'EW_YELLOW':
        return { ns: 'red', ew: 'yellow' };
    }
  }

  private spawnVehicles(dt: number) {
    // Base Poisson arrival rate (~0.42 veh/s total across 4 approaches at demand=1.0 -> ~1512 vph)
    const timeModulation = 1 + 0.18 * Math.sin(this.simTime * 0.035);
    const totalRate = 0.44 * this.config.demandMultiplier * timeModulation;
    const nsRate = totalRate * this.config.nsEwRatio * 0.5;
    const ewRate = totalRate * (1 - this.config.nsEwRatio) * 0.5;

    const rates: Record<ApproachId, number> = {
      N: nsRate,
      S: nsRate,
      E: ewRate,
      W: ewRate,
    };

    const approaches: ApproachId[] = ['N', 'S', 'E', 'W'];
    for (const app of approaches) {
      if (this.rng.next() < rates[app] * dt) {
        const lane: 0 | 1 = this.rng.next() < 0.5 ? 0 : 1;
        // Check safe spawn gap
        const blocked = this.vehicles.some(
          (v) => v.approach === app && v.lane === lane && v.s < SPAWN_S + 14
        );
        if (blocked) continue;
        // Cap density to avoid unphysical overflow
        if (this.vehicles.length >= 64) continue;

        const isBus = this.rng.next() < 0.12;
        this.vehicles.push({
          id: `VEH-${String(this.vehicleSeq++).padStart(4, '0')}`,
          type: isBus ? 'bus' : 'car',
          approach: app,
          lane,
          s: SPAWN_S,
          speed: isBus ? 9.5 : 12.2,
          baseMaxSpeed: isBus ? 11.2 : this.rng.range(13.0, 15.4),
          length: isBus ? 9.5 : 4.5,
          acceleration: 0,
          spawnTime: this.simTime,
          waitingTime: 0,
          co2RateGps: 1.0,
          fuelRateMlps: 0.43,
          colorHex: isBus ? '#D97706' : this.rng.pick(CAR_PALETTE),
        });
      }
    }
  }

  private updateVehicleKinematics(dt: number) {
    const weather = getWeatherPhysics(this.config.weather);
    const colors = this.getSignalColors();
    const pedFactor =
      this.config.pedestrianDemand === 'high'
        ? 0.86
        : this.config.pedestrianDemand === 'medium'
          ? 0.93
          : 1.0;

    // Group vehicles by approach & lane sorted front-to-back (descending s)
    const buckets = new Map<string, InternalVehicle[]>();
    for (const v of this.vehicles) {
      const key = `${v.approach}-${v.lane}`;
      const arr = buckets.get(key);
      if (arr) arr.push(v);
      else buckets.set(key, [v]);
    }

    for (const [, laneVehicles] of buckets) {
      laneVehicles.sort((a, b) => b.s - a.s);

      for (let i = 0; i < laneVehicles.length; i++) {
        const v = laneVehicles[i];
        const leader = i > 0 ? laneVehicles[i - 1] : null;
        const sigColor =
          v.approach === 'N' || v.approach === 'S' ? colors.ns : colors.ew;

        // IDM parameters modified by physical weather conditions
        const v0 = v.baseMaxSpeed * weather.speedLimitFactor * (v.s > -20 && v.s < 16 ? pedFactor : 1);
        const aMax = (v.type === 'bus' ? 1.5 : v.type === 'emergency' ? 3.2 : 2.4) * weather.decelFactor;
        const bComf = (v.type === 'bus' ? 2.1 : 3.0) * weather.decelFactor;
        const T = (v.type === 'emergency' ? 0.9 : 1.35) * weather.headwayFactor;
        const s0 = v.type === 'bus' ? 3.2 : 2.4;

        // Free-road acceleration term
        let accel = aMax * (1 - Math.pow(Math.max(0, v.speed) / Math.max(1, v0), 4));

        // Car-following interaction with leader vehicle
        if (leader) {
          const netGap = Math.max(0.4, leader.s - leader.length * 0.5 - (v.s + v.length * 0.5));
          const dv = v.speed - leader.speed;
          const sStar =
            s0 + Math.max(0, v.speed * T + (v.speed * dv) / (2 * Math.sqrt(aMax * bComf)));
          accel -= aMax * Math.pow(sStar / netGap, 2);
        }

        // Traffic signal stop-line interaction (for vehicles upstream of stop line)
        const distToStop = STOP_LINE_S - (v.s + v.length * 0.5);
        if (distToStop > -0.5 && distToStop < 55) {
          const mustStop =
            sigColor === 'red' || (sigColor === 'yellow' && distToStop > 8.5);
          if (mustStop) {
            const effGap = Math.max(0.35, distToStop);
            const sStarStop =
              1.6 + Math.max(0, v.speed * 0.85 + (v.speed * v.speed) / (2 * Math.sqrt(aMax * bComf)));
            const stopDecel = aMax * Math.pow(sStarStop / effGap, 2);
            accel = Math.min(accel, -stopDecel);
            if (distToStop < 1.8 && v.speed < 1.2) {
              v.speed = 0;
              accel = 0;
            }
          }
        }

        accel = Math.max(-5.8 * weather.decelFactor, Math.min(aMax, accel));
        v.acceleration = accel;
        v.speed = Math.max(0, Math.min(v0 * 1.05, v.speed + accel * dt));
        v.s += v.speed * dt;

        // Hard non-overlap constraint
        if (leader) {
          const maxS = leader.s - leader.length * 0.5 - v.length * 0.5 - 1.2;
          if (v.s > maxS) {
            v.s = maxS;
            v.speed = Math.min(v.speed, leader.speed);
          }
        }

        // Accumulate waiting time when queued/creeping (< 1.2 m/s) upstream of stop line
        if (v.speed < 1.2 && v.s < STOP_LINE_S + 2) {
          v.waitingTime += dt;
        }

        // HBEFA3 instantaneous emissions
        const em = computeHBEFA3Emissions(v.speed, v.acceleration, v.type, weather.emissionFactor);
        v.co2RateGps = em.co2RateGps;
        v.fuelRateMlps = em.fuelRateMlps;
        this.cumulativeCo2Kg += (em.co2RateGps * dt) / 1000;
        this.cumulativeFuelL += (em.fuelRateMlps * dt) / 1000;
      }
    }

    // Track emergency vehicle progression
    if (this.activeEmergency) {
      const ev = this.vehicles.find((v) => v.id === this.activeEmergency?.vehicleId);
      if (ev) {
        const dist = STOP_LINE_S - ev.s;
        this.activeEmergency.distanceMeters = Number(Math.max(0, dist).toFixed(1));
        this.activeEmergency.etaSec =
          dist > 0 ? Number((dist / Math.max(2, ev.speed)).toFixed(1)) : 0;
        this.activeEmergency.delaySec = Number(ev.waitingTime.toFixed(1));
        if (ev.s > 14) {
          this.activeEmergency.status = 'cleared';
          this.activeEmergency.clearSimTime = Number(this.simTime.toFixed(1));
          // Counterfactual expected red delay in fixed-time is ~15.5s on opposing phase
          this.activeEmergency.estimatedTimeSavedSec = Number(
            Math.max(0, 15.5 - this.activeEmergency.delaySec).toFixed(1)
          );
          this.emergencyHistory.unshift({ ...this.activeEmergency });
          if (this.emergencyHistory.length > 25) this.emergencyHistory.pop();
          this.activeEmergency = null;
        } else if (ev.s > STOP_LINE_S) {
          this.activeEmergency.status = 'clearing';
        }
      } else {
        this.activeEmergency = null;
      }
    }

    // Remove vehicles that exited the network & record throughput/travel time
    const remaining: InternalVehicle[] = [];
    for (const v of this.vehicles) {
      if (v.s >= EXIT_S) {
        this.throughputTotal++;
        this.throughputWindowTimestamps.push(this.simTime);
        this.completedTravelTimes.push(this.simTime - v.spawnTime);
        if (this.completedTravelTimes.length > 150) this.completedTravelTimes.shift();
      } else {
        remaining.push(v);
      }
    }
    this.vehicles = remaining;
    // Prune rolling 60s throughput window
    const cutoff = this.simTime - 60;
    while (
      this.throughputWindowTimestamps.length > 0 &&
      this.throughputWindowTimestamps[0] < cutoff
    ) {
      this.throughputWindowTimestamps.shift();
    }
  }

  private computeApproachMetrics(): Record<ApproachId, ApproachMetrics> {
    const colors = this.getSignalColors();
    const result = {} as Record<ApproachId, ApproachMetrics>;
    const approaches: ApproachId[] = ['N', 'S', 'E', 'W'];

    for (const app of approaches) {
      const appVehs = this.vehicles.filter((v) => v.approach === app && v.s < 16);
      const count = appVehs.length;
      const queue = appVehs.filter((v) => v.speed < 1.8 && v.s < STOP_LINE_S + 2).length;
      const avgSpeedKmh =
        count > 0
          ? (appVehs.reduce((s, v) => s + v.speed, 0) / count) * 3.6
          : 48 * getWeatherPhysics(this.config.weather).speedLimitFactor;
      const avgWait =
        count > 0 ? appVehs.reduce((s, v) => s + v.waitingTime, 0) / count : 0;
      const occ = Math.min(100, (count / 16) * 100);
      const inflowVph =
        0.44 *
        this.config.demandMultiplier *
        (app === 'N' || app === 'S'
          ? this.config.nsEwRatio * 0.5
          : (1 - this.config.nsEwRatio) * 0.5) *
        3600;

      result[app] = {
        approach: app,
        vehicleCount: count,
        queueLength: queue,
        avgSpeedKmh: Number(avgSpeedKmh.toFixed(1)),
        avgWaitingTimeSec: Number(avgWait.toFixed(1)),
        occupancyPct: Number(occ.toFixed(1)),
        inflowVph: Math.round(inflowVph),
        signalColor: app === 'N' || app === 'S' ? colors.ns : colors.ew,
      };
    }
    return result;
  }

  private computeEmissionsSnapshot(dt: number): EmissionSnapshot {
    const weather = getWeatherPhysics(this.config.weather);
    let co2 = 0;
    let fuel = 0;
    let nox = 0;
    let co = 0;
    let hc = 0;
    let pmx = 0;
    let idleCount = 0;

    for (const v of this.vehicles) {
      const em = computeHBEFA3Emissions(v.speed, v.acceleration, v.type, weather.emissionFactor);
      co2 += em.co2RateGps;
      fuel += em.fuelRateMlps;
      nox += em.noxRateMgps;
      co += em.coRateMgps;
      hc += em.hcRateMgps;
      pmx += em.pmxRateMgps;
      if (v.speed < 1.2) idleCount++;
    }
    void dt;

    return {
      co2RateGps: Number(co2.toFixed(2)),
      fuelRateMlps: Number(fuel.toFixed(2)),
      noxRateMgps: Number(nox.toFixed(1)),
      coRateMgps: Number(co.toFixed(1)),
      hcRateMgps: Number(hc.toFixed(1)),
      pmxRateMgps: Number(pmx.toFixed(2)),
      cumulativeCo2Kg: Number(this.cumulativeCo2Kg.toFixed(3)),
      cumulativeFuelL: Number(this.cumulativeFuelL.toFixed(3)),
      idleVehicleRatio:
        this.vehicles.length > 0
          ? Number(((idleCount / this.vehicles.length) * 100).toFixed(1))
          : 0,
    };
  }

  private buildRLState(
    approaches: Record<ApproachId, ApproachMetrics>,
    gnn: ReturnType<typeof runGNNForwardPass>,
    lstmForecasts: ReturnType<TemporalLSTMForecaster['forecastLive']>
  ): RLStateVector {
    const firstForecast = lstmForecasts[0];
    const emergencyAxis = this.activeEmergency
      ? this.activeEmergency.approach === 'N' || this.activeEmergency.approach === 'S'
        ? 'NS'
        : 'EW'
      : null;

    return {
      northQueue: approaches.N.queueLength,
      southQueue: approaches.S.queueLength,
      eastQueue: approaches.E.queueLength,
      westQueue: approaches.W.queueLength,
      nsVehicles: approaches.N.vehicleCount + approaches.S.vehicleCount,
      ewVehicles: approaches.E.vehicleCount + approaches.W.vehicleCount,
      nsAvgSpeedKmh: (approaches.N.avgSpeedKmh + approaches.S.avgSpeedKmh) / 2,
      ewAvgSpeedKmh: (approaches.E.avgSpeedKmh + approaches.W.avgSpeedKmh) / 2,
      nsAvgWaitSec: (approaches.N.avgWaitingTimeSec + approaches.S.avgWaitingTimeSec) / 2,
      ewAvgWaitSec: (approaches.E.avgWaitingTimeSec + approaches.W.avgWaitingTimeSec) / 2,
      currentPhase: this.phase,
      phaseElapsedSec: this.phaseElapsedSec,
      phaseTargetSec: this.phaseTargetSec,
      predictedNsQueue: firstForecast ? firstForecast.predictedNsQueue : 0,
      predictedEwQueue: firstForecast ? firstForecast.predictedEwQueue : 0,
      gnnNsScore: gnn.nsSpatialScore,
      gnnEwScore: gnn.ewSpatialScore,
      weather: this.config.weather,
      emergencyActive: this.activeEmergency !== null,
      emergencyAxis,
    };
  }

  /**
   * Closed-loop signal phase transition and AI control step.
   */
  private stepSignalControl(
    dt: number,
    approaches: Record<ApproachId, ApproachMetrics>,
    gnn: ReturnType<typeof runGNNForwardPass>,
    lstmForecasts: ReturnType<TemporalLSTMForecaster['forecastLive']>,
    emissions: EmissionSnapshot,
    trainingHook?: {
      mode: 'dqn' | 'ppo' | 'gnn_ppo';
      onDecision: (
        state: RLStateVector,
        actionIdx: number,
        prob: number,
        value: number,
        reward: number
      ) => void;
    }
  ) {
    this.phaseElapsedSec += dt;
    this.decisionCooldownSec = Math.max(0, this.decisionCooldownSec - dt);

    // Handle mandatory yellow safety clearance phases
    if (this.phase === 'NS_YELLOW') {
      if (this.phaseElapsedSec >= YELLOW_DURATION) {
        this.phase = 'EW_GREEN';
        this.phaseElapsedSec = 0;
        this.phaseTargetSec = FIXED_GREEN_DURATION;
      }
      return;
    }
    if (this.phase === 'EW_YELLOW') {
      if (this.phaseElapsedSec >= YELLOW_DURATION) {
        this.phase = 'NS_GREEN';
        this.phaseElapsedSec = 0;
        this.phaseTargetSec = FIXED_GREEN_DURATION;
      }
      return;
    }

    const pedExtraMinGreen =
      this.config.pedestrianDemand === 'high'
        ? 4
        : this.config.pedestrianDemand === 'medium'
          ? 2
          : 0;
    const minGreen = MIN_GREEN_BASE + pedExtraMinGreen;
    const weatherExtraMax =
      this.config.weather === 'fog' ? 8 : this.config.weather === 'rain' ? 5 : 0;
    const maxGreen = MAX_GREEN_BASE + weatherExtraMax;

    const rlState = this.buildRLState(approaches, gnn, lstmForecasts);
    const prevPhase = this.phase;

    // 1. Emergency Vehicle Priority override (when enabled in config & ablation flags)
    if (
      this.config.emergencyPriorityEnabled &&
      this.ablationFlags.useEmergency &&
      this.activeEmergency &&
      this.activeEmergency.distanceMeters < 82
    ) {
      const evAxis = rlState.emergencyAxis;
      const isCurrentlyGreenForEv =
        (evAxis === 'NS' && this.phase === 'NS_GREEN') ||
        (evAxis === 'EW' && this.phase === 'EW_GREEN');

      if (!isCurrentlyGreenForEv && this.phaseElapsedSec >= 5) {
        this.phase = this.phase === 'NS_GREEN' ? 'NS_YELLOW' : 'EW_YELLOW';
        this.phaseElapsedSec = 0;
        this.activeEmergency.status = 'preempting';
        this.activeEmergency.signalAction = `Safe yellow transition → Preempting ${evAxis} Green`;
        this.recordDecision(
          buildExplanation(this.simTime, this.config.controller, 'SWITCH_PHASE', prevPhase, this.phase, rlState, 0)
        );
        return;
      } else if (isCurrentlyGreenForEv) {
        this.phaseTargetSec = Math.max(this.phaseTargetSec, this.phaseElapsedSec + 8);
        this.activeEmergency.status = 'preempting';
        this.activeEmergency.signalAction = `Holding ${evAxis} Green Corridor until clearance`;
        return;
      }
    }

    // 2. Fixed-Time Controller
    if (this.config.controller === 'fixed_time') {
      if (this.phaseElapsedSec >= FIXED_GREEN_DURATION) {
        this.phase = this.phase === 'NS_GREEN' ? 'NS_YELLOW' : 'EW_YELLOW';
        this.phaseElapsedSec = 0;
        this.recordDecision(
          buildExplanation(this.simTime, 'fixed_time', 'SWITCH_PHASE', prevPhase, this.phase, rlState, 0)
        );
      }
      return;
    }

    // Evaluate adaptive/RL controllers every 4 seconds once minGreen is satisfied (or at maxGreen)
    if (this.decisionCooldownSec > 0 && this.phaseElapsedSec < maxGreen) return;
    if (this.phaseElapsedSec < minGreen) return;

    this.decisionCooldownSec = 4.0;
    const t0 = performance.now();

    const throughputDelta = this.throughputTotal - this.lastThroughputForReward;
    this.lastThroughputForReward = this.throughputTotal;
    const totalQueue =
      approaches.N.queueLength +
      approaches.S.queueLength +
      approaches.E.queueLength +
      approaches.W.queueLength;
    const avgWait =
      (approaches.N.avgWaitingTimeSec +
        approaches.S.avgWaitingTimeSec +
        approaches.E.avgWaitingTimeSec +
        approaches.W.avgWaitingTimeSec) /
      4;
    const evStopped =
      this.activeEmergency &&
      this.vehicles.some((v) => v.id === this.activeEmergency?.vehicleId && v.speed < 1.5)
        ? 1
        : 0;

    const reward = computeMultiObjectiveReward({
      avgWaitSec: avgWait,
      totalQueue,
      throughputDelta,
      co2RateGps: emissions.co2RateGps,
      emergencyStoppedCount: evStopped,
    });

    let action: RLActionType = 'KEEP_PHASE';
    let actionIdx = 0;
    let prob = 1.0;
    let value = 0;

    const isNs = this.phase === 'NS_GREEN';
    const activeQ = isNs ? rlState.northQueue + rlState.southQueue : rlState.eastQueue + rlState.westQueue;
    const oppQ = isNs ? rlState.eastQueue + rlState.westQueue : rlState.northQueue + rlState.southQueue;

    if (this.config.controller === 'actuated') {
      // Max-pressure / queue-actuated heuristic
      if (this.phaseElapsedSec >= maxGreen || (oppQ > activeQ + 2 && activeQ <= 2)) {
        action = 'SWITCH_PHASE';
        actionIdx = 1;
      } else if (activeQ >= 4 && this.phaseElapsedSec < maxGreen - 5) {
        action = 'EXTEND_GREEN';
        actionIdx = 2;
      } else if (activeQ === 0 && oppQ > 0) {
        action = 'REDUCE_GREEN';
        actionIdx = 3;
      }
    } else if (this.config.controller === 'dqn') {
      const dqnFlags: AblationFlags = {
        useLSTM: false,
        useGNN: false,
        useWeather: this.ablationFlags.useWeather,
        useEmergency: this.ablationFlags.useEmergency,
      };
      const sel = this.dqn.selectAction(
        rlState,
        dqnFlags,
        trainingHook?.mode === 'dqn',
        this.rng
      );
      action = sel.action;
      actionIdx = sel.actionIdx;
    } else if (this.config.controller === 'ppo') {
      const ppoFlags: AblationFlags = {
        useLSTM: this.ablationFlags.useLSTM,
        useGNN: false,
        useWeather: this.ablationFlags.useWeather,
        useEmergency: this.ablationFlags.useEmergency,
      };
      const sel = this.ppo.selectAction(
        rlState,
        ppoFlags,
        trainingHook?.mode === 'ppo',
        this.rng
      );
      action = sel.action;
      actionIdx = sel.actionIdx;
      prob = sel.prob;
      value = sel.value;
    } else {
      // gnn_ppo (Full integrated architecture)
      const sel = this.gnnPpo.selectAction(
        rlState,
        this.ablationFlags,
        trainingHook?.mode === 'gnn_ppo',
        this.rng
      );
      action = sel.action;
      actionIdx = sel.actionIdx;
      prob = sel.prob;
      value = sel.value;
    }

    // Enforce max green starvation guard
    if (this.phaseElapsedSec >= maxGreen) {
      action = 'SWITCH_PHASE';
      actionIdx = 1;
    }

    this.lastInferenceMs = Number(Math.max(0.08, performance.now() - t0).toFixed(3));

    if (trainingHook) {
      trainingHook.onDecision(rlState, actionIdx, prob, value, reward);
    }

    // Execute chosen traffic signal action in the simulation
    if (action === 'SWITCH_PHASE') {
      this.phase = this.phase === 'NS_GREEN' ? 'NS_YELLOW' : 'EW_YELLOW';
      this.phaseElapsedSec = 0;
    } else if (action === 'EXTEND_GREEN') {
      this.phaseTargetSec = Math.min(maxGreen, this.phaseTargetSec + 5);
    } else if (action === 'REDUCE_GREEN') {
      this.phaseTargetSec = Math.max(minGreen, this.phaseTargetSec - 4);
      if (this.phaseElapsedSec >= this.phaseTargetSec) {
        this.phase = this.phase === 'NS_GREEN' ? 'NS_YELLOW' : 'EW_YELLOW';
        this.phaseElapsedSec = 0;
      }
    }

    if (action !== 'KEEP_PHASE' || this.decisionLog.length === 0) {
      this.recordDecision(
        buildExplanation(
          this.simTime,
          this.config.controller,
          action,
          prevPhase,
          this.phase,
          rlState,
          reward
        )
      );
    }
  }

  private recordDecision(dec: ExplainableDecision) {
    this.latestDecision = dec;
    this.decisionLog.unshift(dec);
    if (this.decisionLog.length > 60) this.decisionLog.pop();
  }

  /**
   * Advances simulation by dt seconds (default 0.1s -> 10Hz real-time physics)
   */
  public step(
    dt = 0.1,
    trainingHook?: {
      mode: 'dqn' | 'ppo' | 'gnn_ppo';
      onDecision: (
        state: RLStateVector,
        actionIdx: number,
        prob: number,
        value: number,
        reward: number
      ) => void;
    }
  ): SimulationTickFrame {
    this.simTime += dt;
    this.stepCount++;

    this.spawnVehicles(dt);
    this.updateVehicleKinematics(dt);

    const approaches = this.computeApproachMetrics();
    const emissions = this.computeEmissionsSnapshot(dt);
    const gnn = runGNNForwardPass(approaches, this.phase);

    // Step coupled 2×2 multi-intersection MARL + Inter-Junction 2-Layer GCN network
    const marlStep = this.marlGrid.step({
      dt,
      j0Approaches: approaches,
      j0VehicleCount: this.vehicles.length,
      j0Phase: this.phase,
      j0PhaseElapsedSec: this.phaseElapsedSec,
      j0LastAction: this.latestDecision?.action ?? 'KEEP_PHASE',
      controller: this.config.controller,
      weather: this.config.weather,
      demandMultiplier: this.config.demandMultiplier,
      nsEwRatio: this.config.nsEwRatio,
      emergencyActive: this.activeEmergency !== null,
      emergencyApproach: this.activeEmergency?.approach ?? null,
    });

    // Couple neighbor arterial platoon & spillback feedback into J0 GNN pressure
    if (this.config.controller === 'gnn_ppo' && this.ablationFlags.useGNN) {
      gnn.nsSpatialScore = Number(
        Math.max(0, gnn.nsSpatialScore + marlStep.j0NeighborSpillbackNs).toFixed(3)
      );
      gnn.ewSpatialScore = Number(
        Math.max(0, gnn.ewSpatialScore + marlStep.j0NeighborSpillbackEw).toFixed(3)
      );
    }

    // Record 2-second time-series samples for telemetry & LSTM training buffer
    if (this.simTime - this.lastSampleRecordTime >= 2.0) {
      this.lastSampleRecordTime = this.simTime;
      const totalQueue =
        approaches.N.queueLength +
        approaches.S.queueLength +
        approaches.E.queueLength +
        approaches.W.queueLength;
      const avgSpeedKmh =
        (approaches.N.avgSpeedKmh +
          approaches.S.avgSpeedKmh +
          approaches.E.avgSpeedKmh +
          approaches.W.avgSpeedKmh) /
        4;
      const avgWaitSec =
        (approaches.N.avgWaitingTimeSec +
          approaches.S.avgWaitingTimeSec +
          approaches.E.avgWaitingTimeSec +
          approaches.W.avgWaitingTimeSec) /
        4;
      const occ =
        (approaches.N.occupancyPct +
          approaches.S.occupancyPct +
          approaches.E.occupancyPct +
          approaches.W.occupancyPct) /
        4;

      const weatherCode =
        this.config.weather === 'clear' ? 0 : this.config.weather === 'rain' ? 0.5 : 1.0;

      this.lstmSampleBuffer.push({
        simTime: Number(this.simTime.toFixed(1)),
        totalVehicles: this.vehicles.length,
        nsQueue: approaches.N.queueLength + approaches.S.queueLength,
        ewQueue: approaches.E.queueLength + approaches.W.queueLength,
        avgSpeedKmh: Number(avgSpeedKmh.toFixed(1)),
        occupancyPct: Number(occ.toFixed(1)),
        weatherCode,
      });
      if (this.lstmSampleBuffer.length > 400) this.lstmSampleBuffer.shift();

      this.telemetryHistory.push({
        simTime: Number(this.simTime.toFixed(1)),
        totalQueue,
        avgSpeedKmh: Number(avgSpeedKmh.toFixed(1)),
        avgWaitingTimeSec: Number(avgWaitSec.toFixed(1)),
        throughputVph: Math.round(this.throughputWindowTimestamps.length * 60),
        co2RateGps: emissions.co2RateGps,
        fuelRateMlps: emissions.fuelRateMlps,
        congestionIndex: gnn.networkCongestionIndex,
        activeVehicles: this.vehicles.length,
        nsQueue: approaches.N.queueLength + approaches.S.queueLength,
        ewQueue: approaches.E.queueLength + approaches.W.queueLength,
      });
      if (this.telemetryHistory.length > 120) this.telemetryHistory.shift();
    }

    const lstmForecasts = this.lstm.forecastLive(this.lstmSampleBuffer, this.config.weather);
    this.stepSignalControl(dt, approaches, gnn, lstmForecasts, emissions, trainingHook);

    const frame = this.buildTickFrame(
      approaches,
      emissions,
      gnn,
      lstmForecasts,
      marlStep.snapshot
    );
    this.lastFrame = frame;
    return frame;
  }

  private buildTickFrame(
    approaches: Record<ApproachId, ApproachMetrics>,
    emissions: EmissionSnapshot,
    gnnOverride?: ReturnType<typeof runGNNForwardPass>,
    lstmOverride?: ReturnType<TemporalLSTMForecaster['forecastLive']>,
    marlOverride?: MARLNetworkSnapshot
  ): SimulationTickFrame {
    const gnn = gnnOverride ?? runGNNForwardPass(approaches, this.phase);
    const lstmForecasts =
      lstmOverride ?? this.lstm.forecastLive(this.lstmSampleBuffer, this.config.weather);
    const marlNetwork =
      marlOverride ??
      this.marlGrid.step({
        dt: 0,
        j0Approaches: approaches,
        j0VehicleCount: this.vehicles.length,
        j0Phase: this.phase,
        j0PhaseElapsedSec: this.phaseElapsedSec,
        j0LastAction: this.latestDecision?.action ?? 'KEEP_PHASE',
        controller: this.config.controller,
        weather: this.config.weather,
        demandMultiplier: this.config.demandMultiplier,
        nsEwRatio: this.config.nsEwRatio,
        emergencyActive: this.activeEmergency !== null,
        emergencyApproach: this.activeEmergency?.approach ?? null,
      }).snapshot;
    const colors = this.getSignalColors();

    const vehiclesOut: VehicleState[] = this.vehicles.map((v) => {
      const world = approachToWorld(v.approach, v.s, v.lane);
      return {
        id: v.id,
        type: v.type,
        approach: v.approach,
        lane: v.lane,
        x: Number(world.x.toFixed(2)),
        z: Number(world.z.toFixed(2)),
        heading: world.heading,
        speed: Number(v.speed.toFixed(2)),
        maxSpeed: Number(v.baseMaxSpeed.toFixed(2)),
        acceleration: Number(v.acceleration.toFixed(2)),
        waitingTime: Number(v.waitingTime.toFixed(1)),
        distanceToStopLine: Number((STOP_LINE_S - v.s).toFixed(1)),
        co2RateGps: Number(v.co2RateGps.toFixed(2)),
        fuelRateMlps: Number(v.fuelRateMlps.toFixed(2)),
        colorHex: v.colorHex,
      };
    });

    const totalQueue =
      approaches.N.queueLength +
      approaches.S.queueLength +
      approaches.E.queueLength +
      approaches.W.queueLength;
    const avgSpeedKmh =
      (approaches.N.avgSpeedKmh +
        approaches.S.avgSpeedKmh +
        approaches.E.avgSpeedKmh +
        approaches.W.avgSpeedKmh) /
      4;
    const avgWaitingTimeSec =
      (approaches.N.avgWaitingTimeSec +
        approaches.S.avgWaitingTimeSec +
        approaches.E.avgWaitingTimeSec +
        approaches.W.avgWaitingTimeSec) /
      4;
    const avgTravelTimeSec =
      this.completedTravelTimes.length > 0
        ? this.completedTravelTimes.reduce((a, b) => a + b, 0) /
          this.completedTravelTimes.length
        : 22.0;

    return {
      engineSource: 'in_process_idm_krauss',
      simTime: Number(this.simTime.toFixed(1)),
      stepCount: this.stepCount,
      config: { ...this.config },
      signal: {
        phase: this.phase,
        phaseElapsedSec: Number(this.phaseElapsedSec.toFixed(1)),
        phaseTargetSec: Number(this.phaseTargetSec.toFixed(1)),
        nsColor: colors.ns,
        ewColor: colors.ew,
        pedestrianCrossingActive:
          this.config.pedestrianDemand !== 'low' &&
          (this.phase === 'NS_GREEN' || this.phase === 'EW_GREEN'),
      },
      vehicles: vehiclesOut,
      approaches,
      weatherPhysics: getWeatherPhysics(this.config.weather),
      emissions,
      emergencyActive: this.activeEmergency ? { ...this.activeEmergency } : null,
      emergencyHistory: [...this.emergencyHistory],
      gnn,
      marlNetwork,
      lstmLiveForecasts: lstmForecasts,
      summary: {
        activeVehicles: this.vehicles.length,
        totalQueue,
        avgSpeedKmh: Number(avgSpeedKmh.toFixed(1)),
        avgWaitingTimeSec: Number(avgWaitingTimeSec.toFixed(1)),
        throughputTotal: this.throughputTotal,
        throughputVph: Math.round(this.throughputWindowTimestamps.length * 60),
        congestionIndex: gnn.networkCongestionIndex,
        avgTravelTimeSec: Number(avgTravelTimeSec.toFixed(1)),
      },
      latestDecision: this.latestDecision,
    };
  }
}
