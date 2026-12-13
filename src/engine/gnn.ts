import {
  ApproachId,
  ApproachMetrics,
  GNNStateSnapshot,
  GNNTrainingStatus,
  GraphEdgeState,
  GraphNodeState,
  SignalPhaseId,
} from '../shared/types.ts';

/**
 * Trainable 2-Layer Graph Convolutional Network (GCN) / Spatial Message-Passing Encoder
 * representing the 4-way intersection topology:
 *   Nodes: J0 (Center Intersection), N1, S1, E1, W1 (Upstream Approach Sensors)
 *   Edges: 8 directed road segments connecting approaches to J0 and outgoing corridors.
 *
 * Computes normalized Laplacian propagation: H^(l+1) = LeakyReLU(D^-1/2 A~ D^-1/2 H^(l) W^(l))
 * Supports real gradient training on chronological corridor congestion snapshots.
 */
const ROAD_LENGTH_M = 110;
const LANE_CAPACITY_VPH = 1800;

let W1: number[][] = [
  [0.42, -0.18, 0.31, 0.25, 0.14, -0.09],
  [0.58, 0.44, -0.12, 0.51, 0.37, 0.21],
  [-0.36, -0.29, 0.48, -0.33, 0.15, 0.28],
  [0.52, 0.39, -0.15, 0.47, 0.29, -0.11],
  [-0.21, 0.35, 0.27, -0.18, 0.41, 0.19],
];

let W2: number[][] = [
  [0.48, 0.22, -0.14, 0.33],
  [0.39, 0.41, 0.18, -0.21],
  [-0.19, 0.34, 0.45, 0.27],
  [0.51, -0.16, 0.31, 0.42],
  [0.24, 0.29, -0.22, 0.35],
  [-0.12, 0.19, 0.38, 0.16],
];

// Readout head mapping 4-dim node embedding -> next-step corridor queue pressure
let W_readout: number[] = [0.35, 0.25, 0.2, 0.2];
let b_readout = 0.05;

let gnnTrainStatus: GNNTrainingStatus = {
  trained: false,
  epochsCompleted: 0,
  samplesUsed: 0,
  initialValRmse: null,
  finalValRmse: null,
  lossHistory: [],
};

// Adjacency with self-loops: indices [0: J0, 1: N1, 2: S1, 3: E1, 4: W1]
const ADJ: number[][] = [
  [1, 1, 1, 1, 1],
  [1, 1, 0.35, 0.15, 0.15],
  [1, 0.35, 1, 0.15, 0.15],
  [1, 0.15, 0.15, 1, 0.35],
  [1, 0.15, 0.15, 0.35, 1],
];

function computeNormalizedAdjacency(adj: number[][]): number[][] {
  const n = adj.length;
  const degInvSqrt = adj.map((row) => {
    const d = row.reduce((a, b) => a + b, 0);
    return d > 0 ? 1 / Math.sqrt(d) : 0;
  });
  const norm: number[][] = Array.from({ length: n }, () => Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      norm[i][j] = degInvSqrt[i] * adj[i][j] * degInvSqrt[j];
    }
  }
  return norm;
}

const A_HAT = computeNormalizedAdjacency(ADJ);

function matMul(a: number[][], b: number[][]): number[][] {
  const rows = a.length;
  const inner = b.length;
  const cols = b[0].length;
  const out: number[][] = Array.from({ length: rows }, () => Array(cols).fill(0));
  for (let i = 0; i < rows; i++) {
    for (let k = 0; k < inner; k++) {
      const aik = a[i][k];
      for (let j = 0; j < cols; j++) {
        out[i][j] += aik * b[k][j];
      }
    }
  }
  return out;
}

function leakyRelu(m: number[][]): number[][] {
  return m.map((row) => row.map((v) => (v > 0 ? v : 0.05 * v)));
}

export interface GNNTrainingSample {
  X: number[][]; // 5 x 5 node features at step t
  targetNextQueueNorm: number[]; // length 5 target normalized queues at step t+1
}

export function getGNNTrainingStatus(): GNNTrainingStatus {
  return gnnTrainStatus;
}

export function exportGNNCheckpoint() {
  return {
    W1,
    W2,
    W_readout,
    b_readout,
    status: gnnTrainStatus,
  };
}

export function loadGNNCheckpoint(ckpt: {
  W1: number[][];
  W2: number[][];
  W_readout: number[];
  b_readout: number;
  status: GNNTrainingStatus;
}) {
  if (Array.isArray(ckpt.W1) && ckpt.W1.length === 5) W1 = ckpt.W1;
  if (Array.isArray(ckpt.W2) && ckpt.W2.length === 6) W2 = ckpt.W2;
  if (Array.isArray(ckpt.W_readout) && ckpt.W_readout.length === 4) W_readout = ckpt.W_readout;
  if (typeof ckpt.b_readout === 'number') b_readout = ckpt.b_readout;
  if (ckpt.status) gnnTrainStatus = ckpt.status;
}

/**
 * Trains the 2-layer GCN spatial encoder via backpropagation on chronological
 * graph snapshots (80% train / 20% val) to predict next-step corridor queue density.
 */
export function trainGNNOnSamples(
  samples: GNNTrainingSample[],
  epochs = 25,
  lr = 0.015
): GNNTrainingStatus {
  if (samples.length < 20) {
    throw new Error('At least 20 chronological graph snapshots are required to train the GNN.');
  }

  const split = Math.floor(samples.length * 0.8);
  const trainSet = samples.slice(0, split);
  const valSet = samples.slice(split);

  const evalMse = (set: GNNTrainingSample[]) => {
    let mseSum = 0;
    for (const s of set) {
      const Z1 = matMul(matMul(A_HAT, s.X), W1);
      const H1 = leakyRelu(Z1);
      const Z2 = matMul(matMul(A_HAT, H1), W2);
      const H2 = leakyRelu(Z2);
      let nodeErr = 0;
      for (let i = 0; i < 5; i++) {
        const pred =
          b_readout + H2[i].reduce((acc, v, d) => acc + v * W_readout[d], 0);
        const e = pred - s.targetNextQueueNorm[i];
        nodeErr += e * e;
      }
      mseSum += nodeErr / 5;
    }
    return mseSum / Math.max(1, set.length);
  };

  const initialValMse = evalMse(valSet);
  const lossHistory: { epoch: number; trainMse: number; valMse: number }[] = [];

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const stepLr = lr * Math.pow(0.96, epoch - 1);
    let trainMseSum = 0;

    for (const s of trainSet) {
      const AX = matMul(A_HAT, s.X); // 5x5
      const Z1 = matMul(AX, W1); // 5x6
      const H1 = leakyRelu(Z1); // 5x6
      const AH1 = matMul(A_HAT, H1); // 5x6
      const Z2 = matMul(AH1, W2); // 5x4
      const H2 = leakyRelu(Z2); // 5x4

      // Compute prediction error per node
      const dH2: number[][] = Array.from({ length: 5 }, () => Array(4).fill(0));
      let sampleMse = 0;
      for (let i = 0; i < 5; i++) {
        const pred =
          b_readout + H2[i].reduce((acc, v, d) => acc + v * W_readout[d], 0);
        const err = pred - s.targetNextQueueNorm[i];
        sampleMse += err * err;
        const dOut = Math.max(-1, Math.min(1, (2 * err) / 5));
        b_readout -= stepLr * dOut;
        for (let d = 0; d < 4; d++) {
          dH2[i][d] = dOut * W_readout[d];
          W_readout[d] -= stepLr * dOut * H2[i][d];
        }
      }
      trainMseSum += sampleMse / 5;

      // Backprop through LeakyReLU + W2
      const dZ2: number[][] = Array.from({ length: 5 }, (_, i) =>
        Array.from({ length: 4 }, (_, d) => dH2[i][d] * (Z2[i][d] > 0 ? 1 : 0.05))
      );

      // Gradient for W2 (6 x 4) and dAH1 (5 x 6)
      const dAH1: number[][] = Array.from({ length: 5 }, () => Array(6).fill(0));
      for (let k = 0; k < 6; k++) {
        for (let d = 0; d < 4; d++) {
          let gW2 = 0;
          for (let i = 0; i < 5; i++) {
            gW2 += AH1[i][k] * dZ2[i][d];
            dAH1[i][k] += dZ2[i][d] * W2[k][d];
          }
          W2[k][d] -= stepLr * Math.max(-0.5, Math.min(0.5, gW2));
        }
      }

      // Propagate through symmetric A_HAT to dH1, then LeakyReLU & W1
      const dH1 = matMul(A_HAT, dAH1);
      const dZ1: number[][] = Array.from({ length: 5 }, (_, i) =>
        Array.from({ length: 6 }, (_, k) => dH1[i][k] * (Z1[i][k] > 0 ? 1 : 0.05))
      );
      for (let f = 0; f < 5; f++) {
        for (let k = 0; k < 6; k++) {
          let gW1 = 0;
          for (let i = 0; i < 5; i++) {
            gW1 += AX[i][f] * dZ1[i][k];
          }
          W1[f][k] -= stepLr * Math.max(-0.5, Math.min(0.5, gW1));
        }
      }
    }

    const trainMse = trainMseSum / Math.max(1, trainSet.length);
    const valMse = evalMse(valSet);
    lossHistory.push({
      epoch,
      trainMse: Number(trainMse.toFixed(5)),
      valMse: Number(valMse.toFixed(5)),
    });
  }

  const finalValMse = lossHistory[lossHistory.length - 1]?.valMse ?? initialValMse;
  gnnTrainStatus = {
    trained: true,
    epochsCompleted: epochs,
    samplesUsed: samples.length,
    initialValRmse: Number(Math.sqrt(initialValMse).toFixed(4)),
    finalValRmse: Number(Math.sqrt(finalValMse).toFixed(4)),
    lossHistory,
  };
  return gnnTrainStatus;
}

export function buildNodeFeatureMatrix(
  approaches: Record<ApproachId, ApproachMetrics>,
  signalPhase: SignalPhaseId
): number[][] {
  const list: ApproachId[] = ['N', 'S', 'E', 'W'];
  const totalVehicles = list.reduce((s, a) => s + approaches[a].vehicleCount, 0);
  const totalQueue = list.reduce((s, a) => s + approaches[a].queueLength, 0);
  const avgSpeed = list.reduce((s, a) => s + approaches[a].avgSpeedKmh, 0) / 4;
  const avgWait = list.reduce((s, a) => s + approaches[a].avgWaitingTimeSec, 0) / 4;
  const phaseNum =
    signalPhase === 'NS_GREEN' ? 1 : signalPhase === 'NS_YELLOW' ? 0.5 : signalPhase === 'EW_GREEN' ? -1 : -0.5;

  return [
    [Math.min(1, totalVehicles / 40), Math.min(1, totalQueue / 24), Math.min(1, avgSpeed / 50), Math.min(1, avgWait / 60), phaseNum],
    [Math.min(1, approaches.N.vehicleCount / 14), Math.min(1, approaches.N.queueLength / 10), Math.min(1, approaches.N.avgSpeedKmh / 50), Math.min(1, approaches.N.avgWaitingTimeSec / 60), approaches.N.signalColor === 'green' ? 1 : 0],
    [Math.min(1, approaches.S.vehicleCount / 14), Math.min(1, approaches.S.queueLength / 10), Math.min(1, approaches.S.avgSpeedKmh / 50), Math.min(1, approaches.S.avgWaitingTimeSec / 60), approaches.S.signalColor === 'green' ? 1 : 0],
    [Math.min(1, approaches.E.vehicleCount / 14), Math.min(1, approaches.E.queueLength / 10), Math.min(1, approaches.E.avgSpeedKmh / 50), Math.min(1, approaches.E.avgWaitingTimeSec / 60), approaches.E.signalColor === 'green' ? 1 : 0],
    [Math.min(1, approaches.W.vehicleCount / 14), Math.min(1, approaches.W.queueLength / 10), Math.min(1, approaches.W.avgSpeedKmh / 50), Math.min(1, approaches.W.avgWaitingTimeSec / 60), approaches.W.signalColor === 'green' ? 1 : 0],
  ];
}

export function runGNNForwardPass(
  approaches: Record<ApproachId, ApproachMetrics>,
  signalPhase: SignalPhaseId
): GNNStateSnapshot {
  const t0 = performance.now();

  const list: ApproachId[] = ['N', 'S', 'E', 'W'];
  const totalVehicles = list.reduce((s, a) => s + approaches[a].vehicleCount, 0);
  const totalQueue = list.reduce((s, a) => s + approaches[a].queueLength, 0);
  const avgSpeed = list.reduce((s, a) => s + approaches[a].avgSpeedKmh, 0) / 4;
  const avgWait = list.reduce((s, a) => s + approaches[a].avgWaitingTimeSec, 0) / 4;
  const phaseNum =
    signalPhase === 'NS_GREEN' ? 1.0 : signalPhase === 'NS_YELLOW' ? 0.5 : signalPhase === 'EW_GREEN' ? -1.0 : -0.5;

  const X = buildNodeFeatureMatrix(approaches, signalPhase);
  const H1 = leakyRelu(matMul(matMul(A_HAT, X), W1));
  const H2 = leakyRelu(matMul(matMul(A_HAT, H1), W2));

  const norms = H2.map((emb) => Math.sqrt(emb.reduce((s, v) => s + v * v, 0)));
  const expSum = norms.reduce((s, v) => s + Math.exp(v), 0) || 1;

  const rawMeta: { id: string; label: string; x: number; y: number; features: GraphNodeState['features'] }[] = [
    {
      id: 'J0',
      label: 'J0 · Central Intersection',
      x: 50,
      y: 50,
      features: { vehicleCount: totalVehicles, queueLength: totalQueue, avgSpeedKmh: Number(avgSpeed.toFixed(1)), waitingTimeSec: Number(avgWait.toFixed(1)), signalPhaseNum: phaseNum },
    },
    {
      id: 'N1',
      label: 'N1 · North Corridor',
      x: 50,
      y: 12,
      features: { vehicleCount: approaches.N.vehicleCount, queueLength: approaches.N.queueLength, avgSpeedKmh: Number(approaches.N.avgSpeedKmh.toFixed(1)), waitingTimeSec: Number(approaches.N.avgWaitingTimeSec.toFixed(1)), signalPhaseNum: approaches.N.signalColor === 'green' ? 1 : 0 },
    },
    {
      id: 'S1',
      label: 'S1 · South Corridor',
      x: 50,
      y: 88,
      features: { vehicleCount: approaches.S.vehicleCount, queueLength: approaches.S.queueLength, avgSpeedKmh: Number(approaches.S.avgSpeedKmh.toFixed(1)), waitingTimeSec: Number(approaches.S.avgWaitingTimeSec.toFixed(1)), signalPhaseNum: approaches.S.signalColor === 'green' ? 1 : 0 },
    },
    {
      id: 'E1',
      label: 'E1 · East Corridor',
      x: 88,
      y: 50,
      features: { vehicleCount: approaches.E.vehicleCount, queueLength: approaches.E.queueLength, avgSpeedKmh: Number(approaches.E.avgSpeedKmh.toFixed(1)), waitingTimeSec: Number(approaches.E.avgWaitingTimeSec.toFixed(1)), signalPhaseNum: approaches.E.signalColor === 'green' ? 1 : 0 },
    },
    {
      id: 'W1',
      label: 'W1 · West Corridor',
      x: 12,
      y: 50,
      features: { vehicleCount: approaches.W.vehicleCount, queueLength: approaches.W.queueLength, avgSpeedKmh: Number(approaches.W.avgSpeedKmh.toFixed(1)), waitingTimeSec: Number(approaches.W.avgWaitingTimeSec.toFixed(1)), signalPhaseNum: approaches.W.signalColor === 'green' ? 1 : 0 },
    },
  ];

  const nodes: GraphNodeState[] = rawMeta.map((n, i) => ({
    ...n,
    embedding: H2[i].map((v) => Number(v.toFixed(3))),
    attentionScore: Number((Math.exp(norms[i]) / expSum).toFixed(3)),
  }));

  const approachIds: { node: string; app: ApproachId }[] = [
    { node: 'N1', app: 'N' },
    { node: 'S1', app: 'S' },
    { node: 'E1', app: 'E' },
    { node: 'W1', app: 'W' },
  ];

  const edges: GraphEdgeState[] = [];
  for (const item of approachIds) {
    const m = approaches[item.app];
    const speedMs = Math.max(1.5, m.avgSpeedKmh / 3.6);
    const travelTimeSec = Number((ROAD_LENGTH_M / speedMs + m.avgWaitingTimeSec * 0.4).toFixed(1));
    const congestionRatio = Number(
      Math.min(1, (m.queueLength / 10) * 0.65 + (1 - Math.min(1, m.avgSpeedKmh / 48)) * 0.35).toFixed(2)
    );
    edges.push({
      id: `${item.node}->J0`,
      source: item.node,
      target: 'J0',
      roadLengthM: ROAD_LENGTH_M,
      capacityVph: LANE_CAPACITY_VPH,
      trafficFlowVph: Math.round(m.inflowVph),
      travelTimeSec,
      congestionRatio,
    });
    edges.push({
      id: `J0->${item.node}`,
      source: 'J0',
      target: item.node,
      roadLengthM: ROAD_LENGTH_M,
      capacityVph: LANE_CAPACITY_VPH,
      trafficFlowVph: Math.round(m.inflowVph * 0.88),
      travelTimeSec: Number((ROAD_LENGTH_M / Math.max(4, speedMs * 1.15)).toFixed(1)),
      congestionRatio: Number((congestionRatio * 0.45).toFixed(2)),
    });
  }

  const nsSpatialScore = Number(((norms[1] + norms[2]) * 0.5).toFixed(3));
  const ewSpatialScore = Number(((norms[3] + norms[4]) * 0.5).toFixed(3));
  const networkCongestionIndex = Number(
    Math.min(100, (edges.filter((e) => e.target === 'J0').reduce((s, e) => s + e.congestionRatio, 0) / 4) * 100).toFixed(1)
  );

  return {
    nodes,
    edges,
    nsSpatialScore,
    ewSpatialScore,
    networkCongestionIndex,
    inferenceTimeMs: Number(Math.max(0.05, performance.now() - t0).toFixed(3)),
  };
}
