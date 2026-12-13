import {
  ApproachId,
  ApproachMetrics,
  ControllerType,
  MARLArterialLink,
  MARLJunctionId,
  MARLJunctionState,
  MARLNetworkSnapshot,
  RLActionType,
  SignalPhaseId,
  VehicleState,
  VehicleType,
  WeatherCondition,
} from '../shared/types.ts';
import { SeededRNG } from './prng.ts';
import { getWeatherPhysics } from './weather.ts';

/**
 * Coupled 6-Intersection (2×3) Urban Arterial Grid with MARL + Inter-Junction 2-Layer GCN
 *
 * Topology (120 m 3D scene block spacing / 200 m geospatial arterial spacing):
 *
 *     J0 (0,0) <=====> J1 (1,0) <=====> J2 (2,0)   [North Arterial Avenue]
 *        ^                ^                ^
 *        |                |                |
 *        v                v                v
 *     J3 (0,1) <=====> J4 (1,1) <=====> J5 (2,1)   [South Arterial Avenue]
 *
 * - 6 interacting signalized intersections (J0–J5) with heterogeneous node degrees:
 *   Corner junctions (J0, J2, J3, J5) have degree 2; hub junctions (J1, J4) have degree 3.
 * - 14 directed bidirectional inter-intersection arterial links carrying platoon waves & spillback.
 * - Real kinematic vehicles simulated across J1–J5 (in addition to J0's microscopic simulator)
 *   obeying each intersection's live signal stop line and car-following spacing so every
 *   intersection in the 3D Digital Twin and Google Map has synchronized moving traffic.
 * - 2-layer normalized-Laplacian GCN passes spatial embeddings over the 6×6 junction adjacency
 *   matrix Â = D^(-1/2) (A + I) D^(-1/2).
 * - Cooperative MARL reward: r_coop(i) = r_local(i) + 0.35 * mean_{j ∈ N(i)} r_local(j).
 */

const JUNCTION_IDS: MARLJunctionId[] = ['J0', 'J1', 'J2', 'J3', 'J4', 'J5'];
const SECONDARY_IDS: MARLJunctionId[] = ['J1', 'J2', 'J3', 'J4', 'J5'];
const COOP_WEIGHT = 0.35;
const LINK_LENGTH_M = 200;
const LINK_CAPACITY_VEH = 26;
const MIN_GREEN_SEC = 8.0;
const YELLOW_SEC = 3.5;
const MAX_GREEN_SEC = 46.0;
const FIXED_GREEN_SEC = 28.0;

// 3D scene spacing = 120m between junction centers so J0..J5 form a seamless 6-intersection urban grid
const BLOCK_HALF_SPAN = 58;
const STOP_LINE_LOCAL = -14.2;
const LANE_OFFSET: Record<0 | 1, number> = { 0: 5.4, 1: 2.0 };

const CAR_PALETTE = [
  '#334155',
  '#475569',
  '#1E3A5F',
  '#64748B',
  '#0F4C81',
  '#7C2D12',
  '#3F6212',
  '#4338CA',
];

export const JUNCTION_META: Record<
  MARLJunctionId,
  {
    label: string;
    gridX: number;
    gridY: number;
    sceneX: number;
    sceneZ: number;
    offsetMetersX: number;
    offsetMetersZ: number;
  }
> = {
  J0: { label: 'J0 · NW Core', gridX: 0, gridY: 0, sceneX: 0, sceneZ: 0, offsetMetersX: 0, offsetMetersZ: 0 },
  J1: { label: 'J1 · N-Center Hub', gridX: 1, gridY: 0, sceneX: 120, sceneZ: 0, offsetMetersX: 200, offsetMetersZ: 0 },
  J2: { label: 'J2 · NE Arterial', gridX: 2, gridY: 0, sceneX: 240, sceneZ: 0, offsetMetersX: 400, offsetMetersZ: 0 },
  J3: { label: 'J3 · SW Arterial', gridX: 0, gridY: 1, sceneX: 0, sceneZ: 120, offsetMetersX: 0, offsetMetersZ: 200 },
  J4: { label: 'J4 · S-Center Hub', gridX: 1, gridY: 1, sceneX: 120, sceneZ: 120, offsetMetersX: 200, offsetMetersZ: 200 },
  J5: { label: 'J5 · SE Corridor', gridX: 2, gridY: 1, sceneX: 240, sceneZ: 120, offsetMetersX: 400, offsetMetersZ: 200 },
};

const NEIGHBORS: Record<MARLJunctionId, MARLJunctionId[]> = {
  J0: ['J1', 'J3'],
  J1: ['J0', 'J2', 'J4'],
  J2: ['J1', 'J5'],
  J3: ['J0', 'J4'],
  J4: ['J1', 'J3', 'J5'],
  J5: ['J2', 'J4'],
};

interface LinkSpec {
  id: string;
  from: MARLJunctionId;
  to: MARLJunctionId;
  axis: 'NS' | 'EW';
}

const ARTERIAL_LINKS: LinkSpec[] = [
  // Row 0 EW links
  { id: 'J0_J1', from: 'J0', to: 'J1', axis: 'EW' },
  { id: 'J1_J0', from: 'J1', to: 'J0', axis: 'EW' },
  { id: 'J1_J2', from: 'J1', to: 'J2', axis: 'EW' },
  { id: 'J2_J1', from: 'J2', to: 'J1', axis: 'EW' },
  // Row 1 EW links
  { id: 'J3_J4', from: 'J3', to: 'J4', axis: 'EW' },
  { id: 'J4_J3', from: 'J4', to: 'J3', axis: 'EW' },
  { id: 'J4_J5', from: 'J4', to: 'J5', axis: 'EW' },
  { id: 'J5_J4', from: 'J5', to: 'J4', axis: 'EW' },
  // Column NS links
  { id: 'J0_J3', from: 'J0', to: 'J3', axis: 'NS' },
  { id: 'J3_J0', from: 'J3', to: 'J0', axis: 'NS' },
  { id: 'J1_J4', from: 'J1', to: 'J4', axis: 'NS' },
  { id: 'J4_J1', from: 'J4', to: 'J1', axis: 'NS' },
  { id: 'J2_J5', from: 'J2', to: 'J5', axis: 'NS' },
  { id: 'J5_J2', from: 'J5', to: 'J2', axis: 'NS' },
];

// Build exact symmetric normalized adjacency Â = D^(-1/2) (A + I) D^(-1/2) for the 6-node 2×3 grid
const A_HAT_2X3: number[][] = (() => {
  const n = JUNCTION_IDS.length;
  const idxMap = new Map(JUNCTION_IDS.map((id, i) => [id, i]));
  const adj: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))
  );
  for (const id of JUNCTION_IDS) {
    const u = idxMap.get(id)!;
    for (const nb of NEIGHBORS[id]) {
      adj[u][idxMap.get(nb)!] = 1;
    }
  }
  const deg = adj.map((row) => row.reduce((a, b) => a + b, 0));
  return adj.map((row, i) =>
    row.map((val, j) => (val === 0 ? 0 : val / Math.sqrt(deg[i] * deg[j])))
  );
})();

// Deterministic 2-layer Inter-Junction GCN weights (6 -> 6 -> 4)
const W1_GRID: number[][] = [
  [0.72, -0.34, 0.28, 0.45, -0.18, 0.36],
  [-0.31, 0.78, -0.22, -0.42, 0.25, 0.41],
  [0.44, 0.41, -0.52, 0.12, 0.33, 0.48],
  [0.18, -0.24, 0.62, 0.38, -0.29, -0.15],
  [0.52, -0.48, 0.11, -0.35, 0.44, 0.22],
  [-0.22, 0.56, -0.31, 0.29, 0.19, 0.54],
];

const W2_GRID: number[][] = [
  [0.64, -0.28, 0.42, 0.15],
  [-0.25, 0.68, 0.38, -0.18],
  [0.35, 0.33, 0.56, -0.32],
  [-0.19, 0.22, -0.27, 0.61],
  [0.47, -0.41, 0.21, 0.26],
  [0.24, 0.45, 0.39, -0.21],
];

interface InternalJunction {
  id: MARLJunctionId;
  phase: SignalPhaseId;
  phaseElapsedSec: number;
  phaseTargetSec: number;
  decisionCooldownSec: number;
  nsQueue: number;
  ewQueue: number;
  avgSpeedKmh: number;
  localReward: number;
  cooperativeReward: number;
  neighborMessageNorm: number;
  gnnEmbedding: number[];
  lastAction: RLActionType;
  emergencyWaveActive: boolean;
}

interface CorridorVehicle {
  id: string;
  junctionId: MARLJunctionId;
  type: VehicleType;
  approach: ApproachId;
  lane: 0 | 1;
  s: number; // local coordinate along junction corridor (-58 to +58)
  speed: number;
  maxSpeed: number;
  acceleration: number;
  waitingTime: number;
  colorHex: string;
}

function relu(x: number): number {
  return x > 0 ? x : 0;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function matMul(a: number[][], b: number[][]): number[][] {
  const rows = a.length;
  const cols = b[0].length;
  const inner = b.length;
  const out: number[][] = Array.from({ length: rows }, () => new Array(cols).fill(0));
  for (let i = 0; i < rows; i++) {
    for (let k = 0; k < inner; k++) {
      const aik = a[i][k];
      if (aik === 0) continue;
      for (let j = 0; j < cols; j++) {
        out[i][j] += aik * b[k][j];
      }
    }
  }
  return out;
}

function localToSceneWorld(
  junctionId: MARLJunctionId,
  approach: ApproachId,
  s: number,
  lane: 0 | 1
): { x: number; z: number; heading: number } {
  const meta = JUNCTION_META[junctionId];
  const lat = LANE_OFFSET[lane];
  switch (approach) {
    case 'N':
      return { x: meta.sceneX - lat, z: meta.sceneZ + s, heading: 0 };
    case 'S':
      return { x: meta.sceneX + lat, z: meta.sceneZ - s, heading: Math.PI };
    case 'E':
      return { x: meta.sceneX - s, z: meta.sceneZ - lat, heading: -Math.PI / 2 };
    case 'W':
      return { x: meta.sceneX + s, z: meta.sceneZ + lat, heading: Math.PI / 2 };
  }
}

export interface MARLStepResult {
  snapshot: MARLNetworkSnapshot;
  j0NeighborSpillbackNs: number;
  j0NeighborSpillbackEw: number;
}

export class MARLGridCoordinator {
  private junctions: Record<MARLJunctionId, InternalJunction>;
  private linkPlatoonVeh: Record<string, number>;
  private corridorVehicles: CorridorVehicle[] = [];
  private rng = new SeededRNG(77);
  private vehSeq = 1;
  private simTime = 0;

  constructor() {
    this.junctions = this.createInitialJunctions();
    this.linkPlatoonVeh = this.createInitialLinks();
    this.seedCorridorVehicles();
  }

  private createInitialJunctions(): Record<MARLJunctionId, InternalJunction> {
    const initial: [MARLJunctionId, SignalPhaseId, number, number][] = [
      ['J0', 'NS_GREEN', 0, 0],
      ['J1', 'EW_GREEN', 6.5, 1.2],
      ['J2', 'NS_GREEN', 12.0, 2.0],
      ['J3', 'EW_GREEN', 10.5, 1.8],
      ['J4', 'NS_GREEN', 15.0, 2.6],
      ['J5', 'EW_GREEN', 4.0, 3.2],
    ];
    const out = {} as Record<MARLJunctionId, InternalJunction>;
    for (const [id, phase, elapsed, cooldown] of initial) {
      out[id] = {
        id,
        phase,
        phaseElapsedSec: elapsed,
        phaseTargetSec: FIXED_GREEN_SEC,
        decisionCooldownSec: cooldown,
        nsQueue: 3.0,
        ewQueue: 3.2,
        avgSpeedKmh: 34,
        localReward: 0,
        cooperativeReward: 0,
        neighborMessageNorm: 0,
        gnnEmbedding: [0, 0, 0, 0],
        lastAction: 'KEEP_PHASE',
        emergencyWaveActive: false,
      };
    }
    return out;
  }

  private createInitialLinks(): Record<string, number> {
    const map: Record<string, number> = {};
    for (const l of ARTERIAL_LINKS) {
      map[l.id] = 3.2;
    }
    return map;
  }

  private seedCorridorVehicles(): void {
    this.corridorVehicles = [];
    const approaches: ApproachId[] = ['N', 'S', 'E', 'W'];
    for (const jId of SECONDARY_IDS) {
      for (const app of approaches) {
        const count = 2 + (this.rng.next() < 0.45 ? 1 : 0);
        for (let k = 0; k < count; k++) {
          const lane: 0 | 1 = k % 2 === 0 ? 0 : 1;
          const isBus = this.rng.next() < 0.12;
          const s = -22 - k * 14 - this.rng.range(0, 4);
          this.corridorVehicles.push({
            id: `NET-${jId}-${String(this.vehSeq++).padStart(4, '0')}`,
            junctionId: jId,
            type: isBus ? 'bus' : 'car',
            approach: app,
            lane,
            s,
            speed: this.rng.range(6, 12),
            maxSpeed: isBus ? 11.2 : this.rng.range(12.8, 15.0),
            acceleration: 0,
            waitingTime: 0,
            colorHex: isBus ? '#D97706' : this.rng.pick(CAR_PALETTE),
          });
        }
      }
    }
  }

  public reset(): void {
    this.rng = new SeededRNG(77);
    this.vehSeq = 1;
    this.junctions = this.createInitialJunctions();
    this.linkPlatoonVeh = this.createInitialLinks();
    this.seedCorridorVehicles();
    this.simTime = 0;
  }

  private stepCorridorVehicles(
    dt: number,
    speedLimitFactor: number,
    demandMultiplier: number,
    nsEwRatio: number
  ): void {
    if (dt <= 0) return;

    // Group vehicles per (junctionId, approach, lane) sorted front-to-back
    const buckets = new Map<string, CorridorVehicle[]>();
    for (const v of this.corridorVehicles) {
      const key = `${v.junctionId}-${v.approach}-${v.lane}`;
      const list = buckets.get(key);
      if (list) list.push(v);
      else buckets.set(key, [v]);
    }

    const survivors: CorridorVehicle[] = [];
    for (const [, laneVehs] of buckets) {
      laneVehs.sort((a, b) => b.s - a.s);
      for (let i = 0; i < laneVehs.length; i++) {
        const v = laneVehs[i];
        const leader = i > 0 ? laneVehs[i - 1] : null;
        const j = this.junctions[v.junctionId];
        const isNs = v.approach === 'N' || v.approach === 'S';
        const isGreen = isNs ? j.phase === 'NS_GREEN' : j.phase === 'EW_GREEN';

        const v0 = v.maxSpeed * speedLimitFactor;
        let targetSpeed = v0;

        // Respect stop line before intersection box when signal is not green
        if (!isGreen && v.s < STOP_LINE_LOCAL + 0.6) {
          const distToStop = STOP_LINE_LOCAL - v.s;
          if (distToStop < 24) {
            targetSpeed = Math.min(targetSpeed, Math.max(0, (distToStop - 1.5) * 0.65));
          }
        }

        // Car-following headway behind leader
        if (leader) {
          const minGap = v.type === 'bus' ? 11.5 : 7.8;
          const gap = leader.s - v.s;
          if (gap < minGap + 14) {
            targetSpeed = Math.min(targetSpeed, Math.max(0, (gap - minGap) * 0.85));
          }
        }

        const prevSpeed = v.speed;
        const accel = clamp((targetSpeed - v.speed) * 2.2, -4.5, 2.6);
        v.speed = clamp(v.speed + accel * dt, 0, v0);
        v.acceleration = (v.speed - prevSpeed) / dt;
        v.s += v.speed * dt;

        if (v.speed < 0.8 && v.s < STOP_LINE_LOCAL + 2) {
          v.waitingTime += dt;
        }

        if (v.s < BLOCK_HALF_SPAN) {
          survivors.push(v);
        } else {
          // Vehicle cleared junction -> seamlessly hand off to downstream connected junction if neighbor exists!
          const nextHop = this.getDownstreamNeighbor(v.junctionId, v.approach);
          if (nextHop && nextHop !== 'J0') {
            const blocked = this.corridorVehicles.some(
              (o) =>
                o.junctionId === nextHop &&
                o.approach === v.approach &&
                o.lane === v.lane &&
                o.s < -BLOCK_HALF_SPAN + 12
            );
            if (!blocked) {
              v.junctionId = nextHop;
              v.s = -BLOCK_HALF_SPAN + 1.5;
              v.waitingTime = 0;
              survivors.push(v);
            }
          }
        }
      }
    }
    this.corridorVehicles = survivors;

    // Maintain realistic traffic density across J1–J5 (target ~42–56 active vehicles across the 5 secondary junctions)
    const maxSecondaryVehicles = Math.min(62, Math.round(44 * demandMultiplier));
    if (this.corridorVehicles.length < maxSecondaryVehicles) {
      const approaches: ApproachId[] = ['N', 'S', 'E', 'W'];
      for (const jId of SECONDARY_IDS) {
        if (this.corridorVehicles.length >= maxSecondaryVehicles) break;
        const app = this.rng.pick(approaches);
        const axisWeight = app === 'N' || app === 'S' ? nsEwRatio : 1 - nsEwRatio;
        if (this.rng.next() < 0.45 * demandMultiplier * axisWeight * dt * 2.4) {
          const lane: 0 | 1 = this.rng.next() < 0.5 ? 0 : 1;
          const blocked = this.corridorVehicles.some(
            (v) =>
              v.junctionId === jId &&
              v.approach === app &&
              v.lane === lane &&
              v.s < -BLOCK_HALF_SPAN + 13
          );
          if (blocked) continue;
          const isBus = this.rng.next() < 0.11;
          this.corridorVehicles.push({
            id: `NET-${jId}-${String(this.vehSeq++).padStart(4, '0')}`,
            junctionId: jId,
            type: isBus ? 'bus' : 'car',
            approach: app,
            lane,
            s: -BLOCK_HALF_SPAN + 1,
            speed: isBus ? 9.2 : 11.8,
            maxSpeed: isBus ? 11.2 : this.rng.range(12.8, 15.0),
            acceleration: 0,
            waitingTime: 0,
            colorHex: isBus ? '#D97706' : this.rng.pick(CAR_PALETTE),
          });
        }
      }
    }
  }

  private getDownstreamNeighbor(
    jId: MARLJunctionId,
    approach: ApproachId
  ): MARLJunctionId | null {
    // Approach 'N' travels South (+gridY), 'S' travels North (-gridY),
    // Approach 'W' travels East (+gridX), 'E' travels West (-gridX)
    const meta = JUNCTION_META[jId];
    let gx = meta.gridX;
    let gy = meta.gridY;
    if (approach === 'N') gy += 1;
    else if (approach === 'S') gy -= 1;
    else if (approach === 'W') gx += 1;
    else if (approach === 'E') gx -= 1;

    for (const cand of JUNCTION_IDS) {
      if (JUNCTION_META[cand].gridX === gx && JUNCTION_META[cand].gridY === gy) {
        return cand;
      }
    }
    return null;
  }

  public step(params: {
    dt: number;
    j0Approaches: Record<ApproachId, ApproachMetrics>;
    j0VehicleCount: number;
    j0Phase: SignalPhaseId;
    j0PhaseElapsedSec: number;
    j0LastAction: RLActionType;
    controller: ControllerType;
    weather: WeatherCondition;
    demandMultiplier: number;
    nsEwRatio: number;
    emergencyActive: boolean;
    emergencyApproach: ApproachId | null;
  }): MARLStepResult {
    const {
      dt,
      j0Approaches,
      j0VehicleCount,
      j0Phase,
      j0PhaseElapsedSec,
      j0LastAction,
      controller,
      weather,
      demandMultiplier,
      nsEwRatio,
      emergencyActive,
      emergencyApproach,
    } = params;

    this.simTime += dt;
    const weatherPhys = getWeatherPhysics(weather);
    const satDischargeVehPerSec = 0.88 * weatherPhys.speedLimitFactor;
    const freeSpeedMs = 13.8 * weatherPhys.speedLimitFactor;

    // 1. Sync J0 directly from the microscopic IDM/Krauss primary intersection
    const j0 = this.junctions.J0;
    j0.phase = j0Phase;
    j0.phaseElapsedSec = j0PhaseElapsedSec;
    j0.nsQueue = j0Approaches.N.queueLength + j0Approaches.S.queueLength;
    j0.ewQueue = j0Approaches.E.queueLength + j0Approaches.W.queueLength;
    j0.avgSpeedKmh =
      (j0Approaches.N.avgSpeedKmh +
        j0Approaches.S.avgSpeedKmh +
        j0Approaches.E.avgSpeedKmh +
        j0Approaches.W.avgSpeedKmh) /
      4;
    j0.lastAction = j0LastAction;
    j0.emergencyWaveActive = emergencyActive;

    // 2. Advance live kinematic vehicles across connected junctions J1–J5
    this.stepCorridorVehicles(dt, weatherPhys.speedLimitFactor, demandMultiplier, nsEwRatio);

    // 3. Propagate arterial platoon flows across all 14 bidirectional arterial links
    const inboundNsFlow: Record<MARLJunctionId, number> = {
      J0: 0,
      J1: 0,
      J2: 0,
      J3: 0,
      J4: 0,
      J5: 0,
    };
    const inboundEwFlow: Record<MARLJunctionId, number> = {
      J0: 0,
      J1: 0,
      J2: 0,
      J3: 0,
      J4: 0,
      J5: 0,
    };

    const transitTimeBase = LINK_LENGTH_M / Math.max(4.5, freeSpeedMs);
    for (const spec of ARTERIAL_LINKS) {
      const src = this.junctions[spec.from];
      const dst = this.junctions[spec.to];

      const srcDischarging =
        spec.axis === 'NS' ? src.phase === 'NS_GREEN' : src.phase === 'EW_GREEN';
      const srcQueueAxis = spec.axis === 'NS' ? src.nsQueue : src.ewQueue;
      const dstQueueAxis = spec.axis === 'NS' ? dst.nsQueue : dst.ewQueue;

      const spillbackThrottle = clamp(1 - dstQueueAxis / (LINK_CAPACITY_VEH * 1.15), 0.18, 1.0);
      const outflowRate = srcDischarging
        ? Math.min(satDischargeVehPerSec * 0.58, 0.16 + srcQueueAxis * 0.085) * spillbackThrottle
        : 0.045 * demandMultiplier;

      const currentLinkVeh = this.linkPlatoonVeh[spec.id];
      const arrivalRate = (currentLinkVeh / transitTimeBase) * (0.65 + 0.35 * spillbackThrottle);

      this.linkPlatoonVeh[spec.id] = clamp(
        currentLinkVeh + (outflowRate - arrivalRate) * dt,
        0.4,
        LINK_CAPACITY_VEH
      );

      if (spec.axis === 'NS') inboundNsFlow[spec.to] += arrivalRate;
      else inboundEwFlow[spec.to] += arrivalRate;
    }

    // 4. Measure real queues & mean speeds for J1–J5 from kinematic corridor vehicles + platoon pressure
    for (const id of SECONDARY_IDS) {
      const j = this.junctions[id];
      const jVehs = this.corridorVehicles.filter((v) => v.junctionId === id);
      const nsQueued = jVehs.filter(
        (v) => (v.approach === 'N' || v.approach === 'S') && v.speed < 2.2 && v.s < STOP_LINE_LOCAL + 4
      ).length;
      const ewQueued = jVehs.filter(
        (v) => (v.approach === 'E' || v.approach === 'W') && v.speed < 2.2 && v.s < STOP_LINE_LOCAL + 4
      ).length;

      // Blend observed kinematic queue with platoon inflow balance for smooth MARL control
      const targetNsQ = clamp(nsQueued + inboundNsFlow[id] * 2.8, 0, 24);
      const targetEwQ = clamp(ewQueued + inboundEwFlow[id] * 2.8, 0, 24);
      j.nsQueue = j.nsQueue + (targetNsQ - j.nsQueue) * Math.min(1, dt * 2.2);
      j.ewQueue = j.ewQueue + (targetEwQ - j.ewQueue) * Math.min(1, dt * 2.2);

      const meanSpd =
        jVehs.length > 0
          ? (jVehs.reduce((acc, v) => acc + v.speed, 0) / jVehs.length) * 3.6
          : 40 * weatherPhys.speedLimitFactor;
      j.avgSpeedKmh = j.avgSpeedKmh + (meanSpd - j.avgSpeedKmh) * Math.min(1, dt * 1.8);
    }

    // 5. Run 2-Layer Inter-Intersection GCN Message Passing over the 6×6 Grid Graph
    const tGnn0 = performance.now();
    const X: number[][] = JUNCTION_IDS.map((id) => {
      const j = this.junctions[id];
      const upstreamPlatoon = ARTERIAL_LINKS.filter((l) => l.to === id).reduce(
        (acc, l) => acc + this.linkPlatoonVeh[l.id],
        0
      );
      return [
        j.nsQueue / 20,
        j.ewQueue / 20,
        j.avgSpeedKmh / 55,
        j.phase === 'NS_GREEN' ? 1 : 0,
        j.phaseElapsedSec / 45,
        upstreamPlatoon / 20,
      ];
    });

    const AX = matMul(A_HAT_2X3, X);
    const H1 = matMul(AX, W1_GRID).map((row) => row.map(relu));
    const AH1 = matMul(A_HAT_2X3, H1);
    const H2 = matMul(AH1, W2_GRID).map((row) => row.map((v) => Math.tanh(v)));
    const gnnMessagePassingMs = Math.max(0.06, performance.now() - tGnn0);

    for (let idx = 0; idx < JUNCTION_IDS.length; idx++) {
      const id = JUNCTION_IDS[idx];
      const j = this.junctions[id];
      j.gnnEmbedding = H2[idx].map((v) => Number(v.toFixed(3)));
      j.neighborMessageNorm = Number(
        Math.sqrt(H2[idx].reduce((s, v) => s + v * v, 0)).toFixed(3)
      );
      const qTot = j.nsQueue + j.ewQueue;
      j.localReward = Number(
        (-0.18 * qTot + 0.045 * j.avgSpeedKmh - (qTot > 14 ? 0.55 : 0)).toFixed(3)
      );
    }

    // Cooperative neighbor-coupled MARL reward across each junction's graph neighborhood
    for (const id of JUNCTION_IDS) {
      const j = this.junctions[id];
      const nbrs = NEIGHBORS[id];
      const nbrMean =
        nbrs.reduce((sum, nid) => sum + this.junctions[nid].localReward, 0) / nbrs.length;
      j.cooperativeReward = Number((j.localReward + COOP_WEIGHT * nbrMean).toFixed(3));
    }

    // 6. Decentralized MARL + GNN Signal Control for Connected Junctions J1–J5
    const evAxis: 'NS' | 'EW' | null =
      emergencyActive && emergencyApproach
        ? emergencyApproach === 'N' || emergencyApproach === 'S'
          ? 'NS'
          : 'EW'
        : null;

    for (const id of SECONDARY_IDS) {
      const j = this.junctions[id];
      j.phaseElapsedSec += dt;
      j.decisionCooldownSec = Math.max(0, j.decisionCooldownSec - dt);

      const onEvWave =
        emergencyActive &&
        evAxis !== null &&
        ((evAxis === 'EW' && (id === 'J1' || id === 'J2')) ||
          (evAxis === 'NS' && (id === 'J3' || id === 'J4')));
      j.emergencyWaveActive = onEvWave;

      if (j.phase === 'NS_YELLOW' || j.phase === 'EW_YELLOW') {
        if (j.phaseElapsedSec >= YELLOW_SEC) {
          j.phase = j.phase === 'NS_YELLOW' ? 'EW_GREEN' : 'NS_GREEN';
          j.phaseElapsedSec = 0;
          j.phaseTargetSec = FIXED_GREEN_SEC;
        }
        continue;
      }

      if (onEvWave && evAxis) {
        const wantNs = evAxis === 'NS';
        const isNs = j.phase === 'NS_GREEN';
        if (wantNs !== isNs && j.phaseElapsedSec >= 5.0) {
          j.phase = isNs ? 'NS_YELLOW' : 'EW_YELLOW';
          j.phaseElapsedSec = 0;
          j.lastAction = 'SWITCH_PHASE';
          continue;
        } else if (wantNs === isNs) {
          j.phaseTargetSec = Math.max(j.phaseTargetSec, j.phaseElapsedSec + 8);
          j.lastAction = 'EXTEND_GREEN';
          continue;
        }
      }

      if (controller === 'fixed_time') {
        if (j.phaseElapsedSec >= FIXED_GREEN_SEC) {
          j.phase = j.phase === 'NS_GREEN' ? 'NS_YELLOW' : 'EW_YELLOW';
          j.phaseElapsedSec = 0;
          j.lastAction = 'SWITCH_PHASE';
        }
        continue;
      }

      if (
        j.phaseElapsedSec < MIN_GREEN_SEC ||
        (j.decisionCooldownSec > 0 && j.phaseElapsedSec < MAX_GREEN_SEC)
      ) {
        continue;
      }

      j.decisionCooldownSec = 3.5;
      const isNs = j.phase === 'NS_GREEN';

      const incomingNsPlatoon = ARTERIAL_LINKS.filter((l) => l.to === id && l.axis === 'NS').reduce(
        (s, l) => s + this.linkPlatoonVeh[l.id],
        0
      );
      const incomingEwPlatoon = ARTERIAL_LINKS.filter((l) => l.to === id && l.axis === 'EW').reduce(
        (s, l) => s + this.linkPlatoonVeh[l.id],
        0
      );

      const downstreamNsCong = ARTERIAL_LINKS.filter((l) => l.from === id && l.axis === 'NS').reduce(
        (s, l) => s + this.junctions[l.to].nsQueue / LINK_CAPACITY_VEH,
        0
      );
      const downstreamEwCong = ARTERIAL_LINKS.filter((l) => l.from === id && l.axis === 'EW').reduce(
        (s, l) => s + this.junctions[l.to].ewQueue / LINK_CAPACITY_VEH,
        0
      );

      const useGnnCoord = controller === 'gnn_ppo';
      const gnnNsBoost = useGnnCoord
        ? 0.44 * incomingNsPlatoon - 3.0 * downstreamNsCong + 1.8 * j.gnnEmbedding[0]
        : 0;
      const gnnEwBoost = useGnnCoord
        ? 0.44 * incomingEwPlatoon - 3.0 * downstreamEwCong + 1.8 * j.gnnEmbedding[1]
        : 0;

      const upstreamAlignedNs =
        useGnnCoord &&
        ARTERIAL_LINKS.some(
          (l) => l.to === id && l.axis === 'NS' && this.junctions[l.from].phase === 'NS_GREEN'
        )
          ? 1.7
          : 0;
      const upstreamAlignedEw =
        useGnnCoord &&
        ARTERIAL_LINKS.some(
          (l) => l.to === id && l.axis === 'EW' && this.junctions[l.from].phase === 'EW_GREEN'
        )
          ? 1.7
          : 0;

      const nsScore = j.nsQueue + gnnNsBoost + upstreamAlignedNs;
      const ewScore = j.ewQueue + gnnEwBoost + upstreamAlignedEw;
      const activeScore = isNs ? nsScore : ewScore;
      const oppScore = isNs ? ewScore : nsScore;

      let action: RLActionType = 'KEEP_PHASE';
      if (
        j.phaseElapsedSec >= MAX_GREEN_SEC ||
        oppScore > activeScore + (useGnnCoord ? 1.35 : 2.3)
      ) {
        action = 'SWITCH_PHASE';
      } else if (activeScore > oppScore + 2.0 && j.phaseElapsedSec < MAX_GREEN_SEC - 6) {
        action = 'EXTEND_GREEN';
      } else if (activeScore < 1.2 && oppScore > 2.0) {
        action = 'REDUCE_GREEN';
      }

      j.lastAction = action;
      if (action === 'SWITCH_PHASE') {
        j.phase = isNs ? 'NS_YELLOW' : 'EW_YELLOW';
        j.phaseElapsedSec = 0;
      } else if (action === 'EXTEND_GREEN') {
        j.phaseTargetSec = Math.min(MAX_GREEN_SEC, j.phaseTargetSec + 5);
      } else if (action === 'REDUCE_GREEN') {
        j.phaseTargetSec = Math.max(MIN_GREEN_SEC, j.phaseTargetSec - 4);
        if (j.phaseElapsedSec >= j.phaseTargetSec) {
          j.phase = isNs ? 'NS_YELLOW' : 'EW_YELLOW';
          j.phaseElapsedSec = 0;
        }
      }
    }

    // 7. Build MARLNetworkSnapshot with all 6 junctions, 14 directed links, and live corridor vehicles
    let syncedLinks = 0;
    const linksOut: MARLArterialLink[] = ARTERIAL_LINKS.map((spec) => {
      const src = this.junctions[spec.from];
      const dst = this.junctions[spec.to];
      const linkVeh = this.linkPlatoonVeh[spec.id];
      const dstQ = spec.axis === 'NS' ? dst.nsQueue : dst.ewQueue;
      const spillbackRatio = clamp((linkVeh * 0.55 + dstQ * 0.45) / LINK_CAPACITY_VEH, 0, 1);
      const meanSpdMs = Math.max(3.2, ((src.avgSpeedKmh + dst.avgSpeedKmh) * 0.5) / 3.6);
      const travelTimeSec = LINK_LENGTH_M / meanSpdMs;
      const platoonFlowVph = Math.round((linkVeh / transitTimeBase) * 3600);

      const axisPhase: SignalPhaseId = spec.axis === 'NS' ? 'NS_GREEN' : 'EW_GREEN';
      const greenWaveSynced =
        (src.phase === axisPhase && dst.phase === axisPhase) ||
        (src.phase === axisPhase && dst.phaseElapsedSec > 16);
      if (greenWaveSynced) syncedLinks++;

      return {
        id: spec.id,
        from: spec.from,
        to: spec.to,
        axis: spec.axis,
        lengthMeters: LINK_LENGTH_M,
        platoonFlowVph,
        travelTimeSec: Number(travelTimeSec.toFixed(1)),
        spillbackRatio: Number(spillbackRatio.toFixed(3)),
        greenWaveSynced,
      };
    });

    const junctionsOut: MARLJunctionState[] = JUNCTION_IDS.map((id) => {
      const j = this.junctions[id];
      const meta = JUNCTION_META[id];
      return {
        id,
        label: meta.label,
        gridX: meta.gridX,
        gridY: meta.gridY,
        sceneX: meta.sceneX,
        sceneZ: meta.sceneZ,
        offsetMetersX: meta.offsetMetersX,
        offsetMetersZ: meta.offsetMetersZ,
        phase: j.phase,
        phaseElapsedSec: Number(j.phaseElapsedSec.toFixed(1)),
        nsQueue: Number(j.nsQueue.toFixed(1)),
        ewQueue: Number(j.ewQueue.toFixed(1)),
        avgSpeedKmh: Number(j.avgSpeedKmh.toFixed(1)),
        localReward: j.localReward,
        cooperativeReward: j.cooperativeReward,
        neighborMessageNorm: j.neighborMessageNorm,
        gnnEmbedding: j.gnnEmbedding,
        lastAction: j.lastAction,
        emergencyWaveActive: j.emergencyWaveActive,
      };
    });

    const corridorVehiclesOut: VehicleState[] = this.corridorVehicles.map((v) => {
      const world = localToSceneWorld(v.junctionId, v.approach, v.s, v.lane);
      return {
        id: v.id,
        type: v.type,
        approach: v.approach,
        lane: v.lane,
        x: Number(world.x.toFixed(2)),
        z: Number(world.z.toFixed(2)),
        heading: world.heading,
        speed: Number(v.speed.toFixed(2)),
        maxSpeed: Number(v.maxSpeed.toFixed(2)),
        acceleration: Number(v.acceleration.toFixed(2)),
        waitingTime: Number(v.waitingTime.toFixed(1)),
        distanceToStopLine: Number((STOP_LINE_LOCAL - v.s).toFixed(1)),
        co2RateGps: 1.0,
        fuelRateMlps: 0.43,
        colorHex: v.colorHex,
      };
    });

    const totalNetworkQueue = Number(
      junctionsOut.reduce((sum, j) => sum + j.nsQueue + j.ewQueue, 0).toFixed(1)
    );
    const networkMeanQueue = Number((totalNetworkQueue / junctionsOut.length).toFixed(1));

    // Neighbor spillback feedback from J3 (South NS neighbor) & J1 (East EW neighbor) into J0
    const j0NeighborSpillbackNs = Number(
      ((this.linkPlatoonVeh.J3_J0 - this.junctions.J3.nsQueue * 0.35) * 0.04).toFixed(3)
    );
    const j0NeighborSpillbackEw = Number(
      ((this.linkPlatoonVeh.J1_J0 - this.junctions.J1.ewQueue * 0.35) * 0.04).toFixed(3)
    );

    const modeLabel =
      controller === 'gnn_ppo'
        ? 'CTDE MARL + 2-Layer Inter-Junction GCN (6 Intersections)'
        : controller === 'ppo'
          ? 'Independent PPO Agents (No Inter-Junction GNN)'
          : controller === 'dqn'
            ? 'Independent DQN Agents'
            : controller === 'actuated'
              ? 'Local Actuated Max-Pressure'
              : 'Uncoordinated Fixed-Time Grid';

    return {
      snapshot: {
        topology: '2x3_urban_grid',
        junctions: junctionsOut,
        links: linksOut,
        corridorVehicles: corridorVehiclesOut,
        totalNetworkVehicles: j0VehicleCount + corridorVehiclesOut.length,
        totalNetworkQueue,
        greenWaveScorePct: Math.round((syncedLinks / ARTERIAL_LINKS.length) * 100),
        networkMeanQueue,
        coopWeight: COOP_WEIGHT,
        gnnMessagePassingMs: Number(gnnMessagePassingMs.toFixed(3)),
        modeLabel,
      },
      j0NeighborSpillbackNs,
      j0NeighborSpillbackEw,
    };
  }
}
