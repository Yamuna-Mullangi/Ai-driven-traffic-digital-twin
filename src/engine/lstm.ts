import {
  ForecastBaselineRow,
  LSTMForecastPoint,
  LSTMModelStatus,
  WeatherCondition,
} from '../shared/types.ts';
import { SeededRNG } from './prng.ts';

export interface TrafficTimeStepSample {
  simTime: number;
  totalVehicles: number;
  nsQueue: number;
  ewQueue: number;
  avgSpeedKmh: number;
  occupancyPct: number;
  weatherCode: number;
}

function sigmoid(x: number): number {
  const c = Math.max(-12, Math.min(12, x));
  return 1 / (1 + Math.exp(-c));
}

function tanh(x: number): number {
  const c = Math.max(-12, Math.min(12, x));
  return Math.tanh(c);
}

/**
 * Trainable single-layer LSTM with input/forget/cell/output gates,
 * chronological 70/15/15 split, baseline forecasting comparison
 * (Persistence, Moving Average, Linear Regression), and checkpoint persistence.
 */
export class TemporalLSTMForecaster {
  private readonly inputDim = 6;
  private readonly hiddenDim = 10;
  private readonly outputDim = 3;

  private W: number[][] = [];
  private b: number[] = [];
  private Wy: number[][] = [];
  private by: number[] = [];

  private trained = false;
  private status: LSTMModelStatus = {
    trained: false,
    datasetSource: 'Not yet trained',
    trainSamples: 0,
    valSamples: 0,
    testSamples: 0,
    epochsCompleted: 0,
    finalTrainLoss: null,
    finalValLoss: null,
    lossHistory: [],
    metrics: { mae: null, rmse: null, mape: null, r2: null },
    baselineComparison: [],
    horizonMetrics: [],
    actualVsPredicted: [],
    liveForecasts: [],
  };

  private normMax = {
    vehicles: 45,
    nsQueue: 22,
    ewQueue: 22,
    speed: 55,
    occupancy: 100,
  };

  constructor(seed = 42) {
    this.initWeights(seed);
  }

  private initWeights(seed: number) {
    const rng = new SeededRNG(seed);
    const concatDim = this.inputDim + this.hiddenDim;
    const scale = Math.sqrt(2 / (concatDim + this.hiddenDim));

    this.W = Array.from({ length: 4 * this.hiddenDim }, () =>
      Array.from({ length: concatDim }, () => (rng.next() * 2 - 1) * scale)
    );
    this.b = Array.from({ length: 4 * this.hiddenDim }, (_, idx) =>
      idx >= this.hiddenDim && idx < 2 * this.hiddenDim ? 1.0 : 0.0
    );

    const outScale = Math.sqrt(1 / (this.hiddenDim + this.outputDim)) * 0.25;
    this.Wy = Array.from({ length: this.outputDim }, () =>
      Array.from({ length: this.hiddenDim }, () => (rng.next() * 2 - 1) * outScale)
    );
    this.by = Array(this.outputDim).fill(0.0);
  }

  public exportCheckpoint() {
    return {
      W: this.W,
      b: this.b,
      Wy: this.Wy,
      by: this.by,
      trained: this.trained,
      status: this.status,
    };
  }

  public loadCheckpoint(ckpt: {
    W: number[][];
    b: number[];
    Wy: number[][];
    by: number[];
    trained: boolean;
    status: LSTMModelStatus;
  }) {
    this.W = ckpt.W;
    this.b = ckpt.b;
    this.Wy = ckpt.Wy;
    this.by = ckpt.by;
    this.trained = ckpt.trained;
    this.status = ckpt.status;
  }

  private normalizeInput(s: TrafficTimeStepSample): number[] {
    return [
      Math.min(1.5, s.totalVehicles / this.normMax.vehicles),
      Math.min(1.5, s.nsQueue / this.normMax.nsQueue),
      Math.min(1.5, s.ewQueue / this.normMax.ewQueue),
      Math.min(1.5, s.avgSpeedKmh / this.normMax.speed),
      Math.min(1.5, s.occupancyPct / this.normMax.occupancy),
      s.weatherCode,
    ];
  }

  private normalizeTarget(s: TrafficTimeStepSample): number[] {
    return [
      s.totalVehicles / this.normMax.vehicles,
      s.nsQueue / this.normMax.nsQueue,
      s.ewQueue / this.normMax.ewQueue,
    ];
  }

  private forwardStep(x: number[], hPrev: number[], cPrev: number[]) {
    const H = this.hiddenDim;
    const z = [...x, ...hPrev];
    const iGate = new Array<number>(H);
    const fGate = new Array<number>(H);
    const gGate = new Array<number>(H);
    const oGate = new Array<number>(H);
    const c = new Array<number>(H);
    const h = new Array<number>(H);
    const cTanh = new Array<number>(H);

    for (let j = 0; j < H; j++) {
      let si = this.b[j];
      let sf = this.b[H + j];
      let sg = this.b[2 * H + j];
      let so = this.b[3 * H + j];
      const wi = this.W[j];
      const wf = this.W[H + j];
      const wg = this.W[2 * H + j];
      const wo = this.W[3 * H + j];
      for (let k = 0; k < z.length; k++) {
        const zk = z[k];
        si += wi[k] * zk;
        sf += wf[k] * zk;
        sg += wg[k] * zk;
        so += wo[k] * zk;
      }
      iGate[j] = sigmoid(si);
      fGate[j] = sigmoid(sf);
      gGate[j] = tanh(sg);
      oGate[j] = sigmoid(so);
      c[j] = fGate[j] * cPrev[j] + iGate[j] * gGate[j];
      cTanh[j] = tanh(c[j]);
      h[j] = oGate[j] * cTanh[j];
    }

    const y = new Array<number>(this.outputDim);
    for (let o = 0; o < this.outputDim; o++) {
      let sum = this.by[o];
      for (let j = 0; j < H; j++) sum += this.Wy[o][j] * h[j];
      // Standard residual skip connection: predict delta relative to current observation x[o]
      y[o] = x[o] + sum;
    }

    return { h, c, y, cache: { z, iGate, fGate, gGate, oGate, cPrev, cTanh } };
  }

  public trainOnSeries(
    series: TrafficTimeStepSample[],
    datasetSource: string,
    epochs = 28,
    learningRate = 0.018,
    seqLen = 6,
    seed = 42
  ): LSTMModelStatus {
    if (series.length < 40) {
      throw new Error('At least 40 chronological traffic samples are required to train and validate the LSTM.');
    }

    this.initWeights(seed);

    const windows: {
      xs: number[][];
      rawWindow: TrafficTimeStepSample[];
      target: number[];
      rawTarget: TrafficTimeStepSample;
      prevRaw: TrafficTimeStepSample;
    }[] = [];

    for (let t = seqLen; t < series.length; t++) {
      const xs: number[][] = [];
      const rawWindow: TrafficTimeStepSample[] = [];
      for (let k = t - seqLen; k < t; k++) {
        xs.push(this.normalizeInput(series[k]));
        rawWindow.push(series[k]);
      }
      windows.push({
        xs,
        rawWindow,
        target: this.normalizeTarget(series[t]),
        rawTarget: series[t],
        prevRaw: series[t - 1],
      });
    }

    const n = windows.length;
    const trainEnd = Math.floor(n * 0.7);
    const valEnd = Math.floor(n * 0.85);

    const trainSet = windows.slice(0, trainEnd);
    const valSet = windows.slice(trainEnd, valEnd);
    const testSet = windows.slice(valEnd);

    // Phase 9 Baseline: Train linear autoregressive baseline (AR-6 via SGD) strictly on trainSet
    const linW = new Array<number>(seqLen).fill(1 / seqLen);
    let linB = 0;
    for (let ep = 0; ep < 40; ep++) {
      for (const s of trainSet) {
        const feats = s.rawWindow.map((w) => w.totalVehicles / this.normMax.vehicles);
        const pred = linB + feats.reduce((acc, v, i) => acc + v * linW[i], 0);
        const err = pred - s.target[0];
        linB -= 0.02 * err;
        for (let i = 0; i < seqLen; i++) linW[i] -= 0.02 * err * feats[i];
      }
    }

    // Phase 10: Train LSTM via truncated BPTT strictly on trainSet
    const H = this.hiddenDim;
    const concatDim = this.inputDim + H;
    const lossHistory: { epoch: number; trainLoss: number; valLoss: number }[] = [];

    for (let epoch = 1; epoch <= epochs; epoch++) {
      const lr = learningRate * Math.pow(0.96, epoch - 1);
      let trainLossSum = 0;

      for (const sample of trainSet) {
        let h = new Array<number>(H).fill(0);
        let c = new Array<number>(H).fill(0);
        const caches: ReturnType<TemporalLSTMForecaster['forwardStep']>[] = [];

        for (let step = 0; step < sample.xs.length; step++) {
          const res = this.forwardStep(sample.xs[step], h, c);
          caches.push(res);
          h = res.h;
          c = res.c;
        }

        const last = caches[caches.length - 1];
        const dy = new Array<number>(this.outputDim);
        let sampleLoss = 0;
        for (let o = 0; o < this.outputDim; o++) {
          const err = last.y[o] - sample.target[o];
          sampleLoss += err * err;
          dy[o] = (2 * err) / this.outputDim;
        }
        trainLossSum += sampleLoss / this.outputDim;

        const dhNext = new Array<number>(H).fill(0);
        for (let o = 0; o < this.outputDim; o++) {
          this.by[o] -= lr * Math.max(-1, Math.min(1, dy[o]));
          for (let j = 0; j < H; j++) {
            dhNext[j] += this.Wy[o][j] * dy[o];
            const g = Math.max(-1, Math.min(1, dy[o] * last.h[j]));
            this.Wy[o][j] -= lr * g;
          }
        }

        let dh = dhNext;
        let dc = new Array<number>(H).fill(0);
        for (let step = caches.length - 1; step >= 0; step--) {
          const { cache } = caches[step];
          const dhPrev = new Array<number>(H).fill(0);
          const dcPrev = new Array<number>(H).fill(0);

          for (let j = 0; j < H; j++) {
            const doGate = dh[j] * cache.cTanh[j];
            const dcTotal =
              dc[j] + dh[j] * cache.oGate[j] * (1 - cache.cTanh[j] * cache.cTanh[j]);
            const diGate = dcTotal * cache.gGate[j];
            const dfGate = dcTotal * cache.cPrev[j];
            const dgGate = dcTotal * cache.iGate[j];

            const dsi = Math.max(-1, Math.min(1, diGate * cache.iGate[j] * (1 - cache.iGate[j])));
            const dsf = Math.max(-1, Math.min(1, dfGate * cache.fGate[j] * (1 - cache.fGate[j])));
            const dsg = Math.max(-1, Math.min(1, dgGate * (1 - cache.gGate[j] * cache.gGate[j])));
            const dso = Math.max(-1, Math.min(1, doGate * cache.oGate[j] * (1 - cache.oGate[j])));

            this.b[j] -= lr * dsi;
            this.b[H + j] -= lr * dsf;
            this.b[2 * H + j] -= lr * dsg;
            this.b[3 * H + j] -= lr * dso;
            dcPrev[j] = dcTotal * cache.fGate[j];

            for (let k = 0; k < concatDim; k++) {
              const zk = cache.z[k];
              if (k >= this.inputDim) {
                const hIdx = k - this.inputDim;
                dhPrev[hIdx] +=
                  this.W[j][k] * dsi +
                  this.W[H + j][k] * dsf +
                  this.W[2 * H + j][k] * dsg +
                  this.W[3 * H + j][k] * dso;
              }
              this.W[j][k] -= lr * dsi * zk;
              this.W[H + j][k] -= lr * dsf * zk;
              this.W[2 * H + j][k] -= lr * dsg * zk;
              this.W[3 * H + j][k] -= lr * dso * zk;
            }
          }
          dh = dhPrev;
          dc = dcPrev;
        }
      }

      lossHistory.push({
        epoch,
        trainLoss: Number((trainLossSum / Math.max(1, trainSet.length)).toFixed(5)),
        valLoss: Number(this.evaluateMSE(valSet).toFixed(5)),
      });
    }

    // Held-out chronological test evaluation across LSTM & 3 baselines
    const actualVals: number[] = [];
    const lstmPreds: number[] = [];
    const persistencePreds: number[] = [];
    const maPreds: number[] = [];
    const linearPreds: number[] = [];
    const actualVsPredicted: LSTMModelStatus['actualVsPredicted'] = [];

    for (let i = 0; i < testSet.length; i++) {
      const sample = testSet[i];
      const predNorm = this.predictSequence(sample.xs);
      const predVeh = Math.max(0, predNorm[0] * this.normMax.vehicles);
      const actualVeh = sample.rawTarget.totalVehicles;
      const persVeh = sample.prevRaw.totalVehicles;
      const maVeh =
        sample.rawWindow.reduce((s, w) => s + w.totalVehicles, 0) / sample.rawWindow.length;
      const linFeats = sample.rawWindow.map((w) => w.totalVehicles / this.normMax.vehicles);
      const linVeh = Math.max(
        0,
        (linB + linFeats.reduce((acc, v, idx) => acc + v * linW[idx], 0)) * this.normMax.vehicles
      );

      actualVals.push(actualVeh);
      lstmPreds.push(predVeh);
      persistencePreds.push(persVeh);
      maPreds.push(maVeh);
      linearPreds.push(linVeh);

      actualVsPredicted.push({
        step: i + 1,
        actual: Number(actualVeh.toFixed(2)),
        predicted: Number(predVeh.toFixed(2)),
        baselinePersistence: Number(persVeh.toFixed(2)),
      });
    }

    const overall = this.computeMetrics(actualVals, lstmPreds);
    const baselineComparison: ForecastBaselineRow[] = [
      { model: 'Persistence (Last Value)', ...this.computeMetrics(actualVals, persistencePreds) },
      { model: 'Moving Average (MA-6)', ...this.computeMetrics(actualVals, maPreds) },
      { model: 'Linear Autoregressive (AR-6)', ...this.computeMetrics(actualVals, linearPreds) },
      { model: 'LSTM Forecaster (Proposed)', ...overall },
    ];

    const horizons = [1, 3, 5, 10];
    const horizonMetrics = horizons.map((hSteps) => {
      const hActual: number[] = [];
      const hPred: number[] = [];
      const hPersist: number[] = [];
      for (let i = 0; i + hSteps < testSet.length; i++) {
        let seq = testSet[i].xs.map((v) => [...v]);
        let predNorm = [0, 0, 0];
        for (let step = 0; step < hSteps; step++) {
          predNorm = this.predictSequence(seq);
          const lastX = seq[seq.length - 1];
          seq = [
            ...seq.slice(1),
            [Math.max(0, predNorm[0]), Math.max(0, predNorm[1]), Math.max(0, predNorm[2]), lastX[3], lastX[4], lastX[5]],
          ];
        }
        hActual.push(testSet[i + hSteps - 1].rawTarget.totalVehicles);
        hPred.push(Math.max(0, predNorm[0] * this.normMax.vehicles));
        hPersist.push(testSet[i].prevRaw.totalVehicles);
      }
      const lstmM = this.computeMetrics(hActual, hPred);
      const persM = this.computeMetrics(hActual, hPersist);
      const winner: 'LSTM' | 'Persistence' | 'Tie' =
        Math.abs(lstmM.mae - persM.mae) < 0.015
          ? 'Tie'
          : lstmM.mae < persM.mae
            ? 'LSTM'
            : 'Persistence';
      return {
        horizonMin: hSteps,
        ...lstmM,
        persistenceMae: persM.mae,
        persistenceRmse: persM.rmse,
        winner,
      };
    });

    this.trained = true;
    this.status = {
      trained: true,
      datasetSource,
      trainSamples: trainSet.length,
      valSamples: valSet.length,
      testSamples: testSet.length,
      epochsCompleted: epochs,
      finalTrainLoss: lossHistory[lossHistory.length - 1]?.trainLoss ?? null,
      finalValLoss: lossHistory[lossHistory.length - 1]?.valLoss ?? null,
      lossHistory,
      metrics: overall,
      baselineComparison,
      horizonMetrics,
      actualVsPredicted: actualVsPredicted.slice(0, 60),
      liveForecasts: this.status.liveForecasts,
    };

    return this.status;
  }

  private evaluateMSE(dataset: { xs: number[][]; target: number[] }[]): number {
    if (dataset.length === 0) return 0;
    let total = 0;
    for (const s of dataset) {
      const pred = this.predictSequence(s.xs);
      let mse = 0;
      for (let o = 0; o < this.outputDim; o++) {
        const e = pred[o] - s.target[o];
        mse += e * e;
      }
      total += mse / this.outputDim;
    }
    return total / dataset.length;
  }

  private computeMetrics(actual: number[], pred: number[]) {
    const n = actual.length;
    if (n === 0) return { mae: 0, rmse: 0, mape: 0, r2: 0 };
    let absErr = 0;
    let sqErr = 0;
    let ape = 0;
    let apeCount = 0;
    const meanAct = actual.reduce((a, b) => a + b, 0) / n;
    let ssTot = 0;

    for (let i = 0; i < n; i++) {
      const e = pred[i] - actual[i];
      absErr += Math.abs(e);
      sqErr += e * e;
      if (actual[i] > 0.5) {
        ape += Math.abs(e / actual[i]);
        apeCount++;
      }
      const d = actual[i] - meanAct;
      ssTot += d * d;
    }

    return {
      mae: Number((absErr / n).toFixed(3)),
      rmse: Number(Math.sqrt(sqErr / n).toFixed(3)),
      mape: Number((apeCount > 0 ? (ape / apeCount) * 100 : 0).toFixed(2)),
      r2: Number((ssTot > 1e-6 ? 1 - sqErr / ssTot : 0).toFixed(4)),
    };
  }

  private predictSequence(xs: number[][]): number[] {
    let h = new Array<number>(this.hiddenDim).fill(0);
    let c = new Array<number>(this.hiddenDim).fill(0);
    let y = new Array<number>(this.outputDim).fill(0);
    for (const x of xs) {
      const res = this.forwardStep(x, h, c);
      h = res.h;
      c = res.c;
      y = res.y;
    }
    return y;
  }

  public isTrained(): boolean {
    return this.trained;
  }

  public getStatus(): LSTMModelStatus {
    return this.status;
  }

  public forecastLive(
    recentSamples: TrafficTimeStepSample[],
    weather: WeatherCondition
  ): LSTMForecastPoint[] {
    if (!this.trained || recentSamples.length < 6) {
      this.status.liveForecasts = [];
      return [];
    }

    const weatherCode = weather === 'clear' ? 0 : weather === 'rain' ? 0.5 : 1.0;
    let seq = recentSamples.slice(-6).map((s) => this.normalizeInput({ ...s, weatherCode }));
    const horizons = [1, 3, 5, 10];
    const results: LSTMForecastPoint[] = [];

    let stepIdx = 0;
    for (const targetHorizon of horizons) {
      let predNorm = [0, 0, 0];
      while (stepIdx < targetHorizon) {
        predNorm = this.predictSequence(seq);
        const lastX = seq[seq.length - 1];
        seq = [
          ...seq.slice(1),
          [Math.max(0, predNorm[0]), Math.max(0, predNorm[1]), Math.max(0, predNorm[2]), lastX[3], lastX[4], weatherCode],
        ];
        stepIdx++;
      }
      const totalVeh = Math.max(0, predNorm[0] * this.normMax.vehicles);
      const nsQ = Math.max(0, predNorm[1] * this.normMax.nsQueue);
      const ewQ = Math.max(0, predNorm[2] * this.normMax.ewQueue);
      const estSpeed = Math.max(
        8,
        (weather === 'clear' ? 46 : weather === 'rain' ? 35 : 28) - (nsQ + ewQ) * 1.1
      );
      results.push({
        horizonMin: targetHorizon,
        predictedTotalVehicles: Number(totalVeh.toFixed(1)),
        predictedNsQueue: Number(nsQ.toFixed(1)),
        predictedEwQueue: Number(ewQ.toFixed(1)),
        predictedAvgSpeedKmh: Number(estSpeed.toFixed(1)),
      });
    }

    this.status.liveForecasts = results;
    return results;
  }
}
