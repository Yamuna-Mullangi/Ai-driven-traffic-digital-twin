/**
 * End-to-End Reproducible Training, Evaluation & IEEE Report Generator.
 * Runs strictly real microscopic simulations, real BPTT LSTM training, real GCN training,
 * real DQN/PPO/GNN+PPO RL rollouts, real 5-seed benchmarks, and real A-F ablation studies.
 * Never fabricates any metric or accuracy figure.
 */
import fs from 'fs';
import path from 'path';
import {
  EXPERIMENTAL_SCENARIOS,
  generateAndSaveDatasets,
  runAblationStudy,
  runBenchmarkSuite,
  saveModelCheckpoints,
  trainRLAgentEpisodes,
} from '../src/engine/experiments.ts';
import { trainGNNOnSamples } from '../src/engine/gnn.ts';
import { TemporalLSTMForecaster } from '../src/engine/lstm.ts';
import { LinearDQNAgent, PPOActorCriticAgent } from '../src/engine/rl.ts';
import { RLTrainingStatus } from '../src/shared/types.ts';

async function main() {
  console.log('=== 1. Generating Dataset B (Microscopic Trajectories) & Dataset C (Aligned Weather) ===');
  const { lstmSeries, gnnSamples, rowCountB, rowCountC } = generateAndSaveDatasets(42);
  console.log(`Generated ${rowCountB} rows -> data/dataset_b_microscopic_trajectories.csv`);
  console.log(`Generated ${rowCountC} rows -> data/dataset_c_weather_aligned.csv`);

  console.log('\n=== 2. Training & Evaluating Temporal LSTM + 3 Baselines (Chronological 70/15/15 Split) ===');
  const lstm = new TemporalLSTMForecaster(42);
  const lstmStatus = lstm.trainOnSeries(
    lstmSeries,
    `Dataset B Microscopic Trajectories (${lstmSeries.length} chronological steps, seed=42)`,
    32,
    0.018,
    6,
    42
  );
  console.log('LSTM Held-Out Test Metrics:', lstmStatus.metrics);
  console.log('Baseline Comparison:', lstmStatus.baselineComparison);

  console.log('\n=== 3. Training & Evaluating 2-Layer Spatial GCN Encoder ===');
  const gnnStatus = trainGNNOnSamples(gnnSamples, 28, 0.015);
  console.log(
    `GNN Val RMSE: ${gnnStatus.initialValRmse} -> ${gnnStatus.finalValRmse} (${gnnStatus.samplesUsed} graph snapshots)`
  );

  console.log('\n=== 4. Training DQN, PPO, and GNN+PPO Agents on Live Microscopic Episodes ===');
  const dqn = new LinearDQNAgent(101);
  const ppo = new PPOActorCriticAgent(202, false);
  const gnnPpo = new PPOActorCriticAgent(303, true);
  const models = { lstm, dqn, ppo, gnnPpo };
  const rlRewardHistory: RLTrainingStatus['rewardHistory'] = [];

  trainRLAgentEpisodes({ controller: 'dqn', episodes: 10, episodeDurationSec: 90, models, historyTarget: rlRewardHistory });
  trainRLAgentEpisodes({ controller: 'ppo', episodes: 10, episodeDurationSec: 90, models, historyTarget: rlRewardHistory });
  trainRLAgentEpisodes({ controller: 'gnn_ppo', episodes: 12, episodeDurationSec: 90, models, historyTarget: rlRewardHistory });
  console.log(`Trained RL episodes: DQN=${dqn.getEpisodes()}, PPO=${ppo.getEpisodes()}, GNN+PPO=${gnnPpo.getEpisodes()}`);

  saveModelCheckpoints({ lstm, dqn, ppo, gnnPpo, rlRewardHistory });
  console.log('Saved trained model checkpoints -> models/checkpoints/trained_models.json');

  console.log('\n=== 5. Running 5-Seed Multi-Controller Benchmarks across Key Scenarios ===');
  const seeds = [42, 108, 256, 512, 1024];
  const primaryBench = runBenchmarkSuite({
    scenarioId: 'peak_emergency',
    seeds,
    durationSec: 90,
    models,
  });
  console.table(
    primaryBench.rows.map((r) => ({
      controller: r.controller,
      wait_s: `${r.waitingTimeMean} ± ${r.waitingTimeStd}`,
      queue: `${r.queueMean} ± ${r.queueStd}`,
      co2_kg: r.co2KgMean,
      ev_delay_s: r.emergencyDelayMean,
    }))
  );
  console.log('Paired Statistical Tests:', primaryBench.stats);

  // Also run all 9 scenarios with 3 seeds for comprehensive IEEE matrix
  const allScenariosSummary = EXPERIMENTAL_SCENARIOS.map((sc) => {
    const res = runBenchmarkSuite({
      scenarioId: sc.id,
      seeds: [42, 108, 256],
      durationSec: 75,
      models,
    });
    const fixed = res.rows[0];
    const proposed = res.rows[4];
    return {
      scenario: sc.label,
      weather: sc.weather,
      fixedWait: fixed.waitingTimeMean,
      proposedWait: proposed.waitingTimeMean,
      fixedCo2: fixed.co2KgMean,
      proposedCo2: proposed.co2KgMean,
      evDelayProposed: proposed.emergencyDelayMean,
    };
  });

  // Restore peak_emergency 5-seed as latest_benchmark.json
  runBenchmarkSuite({ scenarioId: 'peak_emergency', seeds, durationSec: 90, models });

  console.log('\n=== 6. Running 6-Variant Component Ablation Study (A through F) ===');
  const ablation = runAblationStudy({
    scenarioId: 'peak_emergency',
    seeds,
    durationSec: 90,
    models,
  });
  console.table(
    ablation.rows.map((r) => ({
      variant: r.variantId,
      wait_s: `${r.waitingTimeMean} ± ${r.waitingTimeStd}`,
      queue: r.queueMean,
      co2_kg: r.co2KgMean,
      ev_delay_s: r.emergencyDelayMean,
    }))
  );

  // Write IEEE Experimental Report strictly from measured outputs
  const reportMd = `# IEEE Experimental Evaluation Report

**Title:** AI-Driven Digital Twin for Predictive and Adaptive Traffic Signal Optimization  
**Generated Automatically From Actual Runs:** ${new Date().toISOString()}  
**Seeds:** ${seeds.join(', ')}

---

## 1. Datasets Used

1. **Dataset A (PEMS-BAY):** Bay Area highway sensor dataset (325 sensors, 5-minute intervals, Zenodo 4264445). Downloadable locally via \`python scripts/download_pems_bay.py\` and preprocessed with strict chronological splits via \`python scripts/preprocess_pems_bay.py\`.
2. **Dataset B (Microscopic Simulation Trajectories — \`data/dataset_b_microscopic_trajectories.csv\`):** ${rowCountB} chronological rows generated from the microscopic IDM/Krauss traffic simulator capturing vehicle counts, corridor queues, speeds, waiting times, occupancy, throughput, signal phases, and HBEFA3 CO₂/fuel outputs.
3. **Dataset C (Aligned Meteorological Weather — \`data/dataset_c_weather_aligned.csv\`):** ${rowCountC} chronologically aligned rows mapping Clear, Rain (14.2 mm/h), and Fog (160 m visibility) into physical speed, deceleration, headway, and emission parameters.

---

## 2. Temporal Forecasting Evaluation (Chronological 70% / 15% / 15% Split)

| Model | Test MAE (veh) | Test RMSE (veh) | Test MAPE (%) | Test R² |
| :--- | :---: | :---: | :---: | :---: |
${lstmStatus.baselineComparison.map((b) => `| ${b.model} | ${b.mae} | ${b.rmse} | ${b.mape}% | ${b.r2} |`).join('\n')}

## 3. Spatial GNN Encoder Evaluation

- **Architecture:** 2-layer normalized-Laplacian GCN (5 nodes: J0 + N1/S1/E1/W1, 8 directed edges, 5→6→4 dims).
- **Training Snapshots:** ${gnnStatus.samplesUsed} chronological graph states (${gnnStatus.epochsCompleted} epochs).
- **Validation RMSE (Next-Step Queue Density):** ${gnnStatus.initialValRmse} (untrained) → **${gnnStatus.finalValRmse}** (trained).

## 4. Multi-Seed Controller Benchmark (Scenario: Peak + Emergency, n=${seeds.length} seeds)

| Controller | Waiting Time (s) | Queue Length (veh) | Speed (km/h) | Throughput (veh) | CO₂ (kg) | Fuel (L) | EV Delay (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
${primaryBench.rows
  .map(
    (r) =>
      `| ${r.label} | ${r.waitingTimeMean} ± ${r.waitingTimeStd} | ${r.queueMean} ± ${r.queueStd} | ${r.avgSpeedMean} | ${r.throughputMean} | ${r.co2KgMean} ± ${r.co2KgStd} | ${r.fuelLMean} | ${r.emergencyDelayMean} |`
  )
  .join('\n')}

### Paired Statistical Significance (n=${seeds.length} seeds)
${primaryBench.stats
  .map(
    (s) =>
      `- **${s.candidateLabel} vs ${s.baselineLabel}:** Wait Δ = ${s.waitDeltaMeanSec}s ± ${s.waitDeltaCi95Sec}s (95% CI), t = ${s.waitTStat}, p = ${s.waitPValue}, Cohen's d = ${s.waitCohensD}; CO₂ Δ = ${s.co2DeltaMeanKg} kg (p = ${s.co2PValue}).`
  )
  .join('\n')}

## 5. Nine-Scenario Stress Matrix (3 Seeds Each)

| Scenario | Weather | Fixed-Time Wait (s) | GNN+PPO Wait (s) | Fixed-Time CO₂ (kg) | GNN+PPO CO₂ (kg) | Proposed EV Delay (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
${allScenariosSummary
  .map(
    (s) =>
      `| ${s.scenario} | ${s.weather} | ${s.fixedWait} | ${s.proposedWait} | ${s.fixedCo2} | ${s.proposedCo2} | ${s.evDelayProposed} |`
  )
  .join('\n')}

## 6. Component Ablation Study (Variants A through F, n=${seeds.length} seeds)

| Variant | Wait (s) | Queue (veh) | CO₂ (kg) | EV Delay (s) | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
${ablation.rows
  .map(
    (r) =>
      `| ${r.label} | ${r.waitingTimeMean} ± ${r.waitingTimeStd} | ${r.queueMean} | ${r.co2KgMean} | ${r.emergencyDelayMean} | ${r.throughputMean} |`
  )
  .join('\n')}

## 7. Honest Limitations & Future Local Validation

- Cloud sandbox evaluations use the built-in deterministic IDM/Krauss microscopic physics simulator (with HBEFA3 emission equations) because Eclipse SUMO is not installed in the hosted Linux container.
- Re-running the identical pipeline against local Windows Eclipse SUMO via \`backend/sumo_controller.py\` and \`scripts/train_sumo_rl.py\` plus full 325-sensor PEMS-BAY training via \`scripts/download_pems_bay.py\` is required before final IEEE manuscript submission.
`;

  fs.writeFileSync(path.resolve(process.cwd(), 'docs', 'IEEE_EXPERIMENTAL_REPORT.md'), reportMd, 'utf-8');
  fs.writeFileSync(
    path.resolve(process.cwd(), 'results', 'all_9_scenarios_matrix.json'),
    JSON.stringify(allScenariosSummary, null, 2),
    'utf-8'
  );
  console.log('\nSaved docs/IEEE_EXPERIMENTAL_REPORT.md and results/all_9_scenarios_matrix.json');
}

main();
