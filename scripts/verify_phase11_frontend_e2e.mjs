import { createRequire } from 'module';
import fs from 'fs';
import path from 'path';

const require = createRequire(import.meta.url);
const pwPath = 'C:\\Users\\mulla\\AppData\\Local\\npm-cache\\_npx\\e41f203b7505f1fb\\node_modules\\playwright';
const { chromium } = require(pwPath);

const FRONTEND_URL = 'http://localhost:4173/';
const OUT_PATH = path.resolve(process.cwd(), 'results', 'phase11_frontend_e2e.json');

async function main() {
  const browser = await chromium.launch({
    executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    headless: true,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'],
  });

  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();

  const consoleErrorsBeforeDisconnect = [];
  const consoleErrorsOnDisconnect = [];
  const failedRequests = [];
  const wsUrls = [];
  let testingDisconnect = false;

  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      if (testingDisconnect) consoleErrorsOnDisconnect.push(msg.text());
      else consoleErrorsBeforeDisconnect.push(msg.text());
    }
  });
  page.on('pageerror', (err) => {
    if (testingDisconnect) consoleErrorsOnDisconnect.push(err.message);
    else consoleErrorsBeforeDisconnect.push(err.message);
  });
  page.on('response', (res) => {
    if (res.status() >= 400 && !res.url().includes(':9999') && !res.url().endsWith('/favicon.ico')) {
      failedRequests.push({ url: res.url(), status: res.status() });
    }
  });
  page.on('websocket', (ws) => {
    wsUrls.push(ws.url());
  });

  const report = {
    frontendUrl: FRONTEND_URL,
    wsUrls: [],
    pages: {},
    disconnectionErrorAlertVerified: false,
    consoleErrorsBeforeDisconnect: [],
    consoleErrorsOnDisconnect: [],
    failedRequests: [],
  };

  try {
    await page.goto(FRONTEND_URL, { waitUntil: 'networkidle', timeout: 20000 });
    await page.waitForSelector('text=LIVE SUMO + TRACI', { timeout: 15000 });
    await page.waitForTimeout(1500);

    // 1. Dashboard
    const dashText = await page.locator('main').innerText();
    const headerText = await page.locator('header').innerText();
    const dashRequired = [
      'Simulation Status',
      'Vehicle Count',
      'Average Speed',
      'Queue Length',
      'Waiting Time',
      'Throughput',
      'Emissions (CO₂)',
    ];
    for (const k of dashRequired) {
      if (!dashText.includes(k)) throw new Error(`Dashboard missing metric: ${k}`);
    }
    report.pages.dashboard = {
      passed: true,
      headerBadgeAndTime: headerText.replace(/\s+/g, ' ').trim(),
      liveTelemetryPresent: !dashText.includes('DEMO MODE'),
    };

    // 2. 3D Digital Twin
    await page.getByRole('button', { name: '3D Digital Twin' }).click();
    await page.waitForTimeout(1000);
    const canvasCount = await page.locator('canvas').count();
    const twinText = await page.locator('main').innerText();
    if (canvasCount < 1 || !twinText.includes('LIVE SUMO J0 (TraCI)')) {
      throw new Error(`3D Digital Twin verification failed (canvasCount=${canvasCount})`);
    }
    report.pages.digitalTwin3D = {
      passed: true,
      canvasCount,
      legendVisible: twinText.includes('Vehicle State Legend'),
    };

    // 3. Traffic Prediction
    await page.getByRole('button', { name: 'Traffic Prediction' }).click();
    await page.waitForSelector('text=LSTM Traffic Prediction', { timeout: 8000 });
    await page.getByRole('button', { name: /Run Live \/api\/predict/i }).click();
    await page.waitForSelector('text=Latest `/api/predict` response', { timeout: 10000 });
    const predText = await page.locator('main').innerText();
    report.pages.trafficPrediction = {
      passed: predText.includes('Actual vs Predicted Comparison') && predText.includes('PEMS-BAY'),
      livePredictWorked: predText.includes('Latest `/api/predict` response'),
    };

    // 4. What-If Analysis
    await page.getByRole('button', { name: 'What-If Analysis' }).click();
    await page.waitForSelector('text=Counterfactual Parameters', { timeout: 8000 });
    const durInput = page.locator('input[type="number"]').first();
    await durInput.fill('18');
    await page.getByRole('button', { name: 'Run What-If Comparison' }).click();
    await page.waitForSelector('text=Live Eclipse SUMO + TraCI Counterfactual', { timeout: 30000 });
    const wiText = await page.locator('main').innerText();
    report.pages.whatIfAnalysis = {
      passed: wiText.includes('Avg Waiting Time (s)') && wiText.includes('Fixed-Time Baseline'),
      storedInDb: wiText.includes('DB Run #'),
    };

    // 5. Adaptive Optimization
    await page.getByRole('button', { name: 'Adaptive Optimization' }).click();
    await page.waitForSelector('text=Adaptive Signal Optimization', { timeout: 8000 });
    await page.getByRole('button', { name: /Step & Optimize Now/i }).click();
    await page.waitForTimeout(1200);
    const optText = await page.locator('main').innerText();
    report.pages.adaptiveOptimization = {
      passed:
        optText.includes('Selected Controller & Action') &&
        optText.includes('Signal Timing State') &&
        optText.includes('Controller Explanation') &&
        optText.includes('Junction J0 Approach Sensor Graph'),
      inferenceVisible: optText.includes('Inference:'),
    };

    // 6. Emergency Management
    await page.getByRole('button', { name: 'Emergency Management' }).click();
    await page.waitForSelector('text=Emergency Vehicle Management', { timeout: 8000 });
    await page.getByRole('button', { name: 'Dispatch from East Approach' }).click();
    await page.waitForSelector('text=EV-', { timeout: 10000 });
    const emText = await page.locator('main').innerText();
    report.pages.emergencyManagement = {
      passed: emText.includes('EV-') && emText.includes('Active Emergency Corridor Tracking'),
    };

    // 7. Weather Scenarios
    await page.getByRole('button', { name: 'Weather Scenarios' }).click();
    await page.waitForSelector('text=Weather-Aware Physics', { timeout: 8000 });
    await page.getByRole('button', { name: /Heavy Rainfall/i }).click();
    await page.waitForSelector('text=14.2 mm/h', { timeout: 8000 });
    const wText = await page.locator('main').innerText();
    report.pages.weatherScenarios = {
      passed:
        wText.includes('14.2 mm/h') &&
        wText.includes('0.78×') &&
        wText.includes('Measured Weather Dataset Observations vs. Configured SUMO Scenario Parameters'),
    };

    // 8. Analytics
    await page.getByRole('button', { name: 'Analytics' }).click();
    await page.waitForSelector('text=Traffic Performance & HBEFA3 Emissions Analytics', { timeout: 8000 });
    await page.getByRole('button', { name: 'Refresh /api/analytics' }).click();
    await page.waitForTimeout(800);
    const anaText = await page.locator('main').innerText();
    report.pages.analytics = {
      passed:
        anaText.includes('Waiting Time (Live)') &&
        anaText.includes('Queue Length (Live)') &&
        anaText.includes('Throughput (Live)') &&
        anaText.includes('DB Persisted Rows') &&
        anaText.includes('Multi-Controller Performance Comparison'),
    };

    // 9. Experiment Comparison
    await page.getByRole('button', { name: 'Experiment Comparison' }).click();
    await page.waitForSelector('text=Controller Comparison Table', { timeout: 8000 });
    const cmpText = await page.locator('main').innerText();
    report.pages.experimentComparison = {
      passed:
        cmpText.includes('Fixed-Time') &&
        cmpText.includes('Component Ablation Study') &&
        cmpText.includes('Nine-Scenario Stress Evaluation Matrix') &&
        cmpText.includes('Persisted Simulation Runs Comparison'),
    };

    // 10. Experiment Log & Bridge + Error State Verification
    await page.getByRole('button', { name: 'Experiment Log & Bridge' }).click();
    await page.waitForSelector('text=Eclipse SUMO (external_sumo_traci)', { timeout: 10000 });
    const histText = await page.locator('main').innerText();
    report.pages.experimentHistoryAndBridge = {
      passed:
        histText.includes('Eclipse SUMO (external_sumo_traci)') &&
        histText.includes('Connected (LIVE SUMO)'),
    };

    // Verify real connection error alert surfaces cleanly on unreachable port (not silent fake data)
    testingDisconnect = true;
    const wsInput = page.locator('input[type="text"]').first();
    await wsInput.fill('ws://127.0.0.1:9999/ws/simulation');
    await page.getByRole('button', { name: 'Connect FastAPI + SUMO' }).click();
    await page.waitForSelector('[role="alert"]', { timeout: 10000 });
    const alertText = await page.locator('[role="alert"]').innerText();
    report.disconnectionErrorAlertVerified =
      alertText.includes('Cannot reach FastAPI backend') || alertText.includes('WebSocket');

    report.wsUrls = [...new Set(wsUrls)];
    report.consoleErrorsBeforeDisconnect = consoleErrorsBeforeDisconnect.filter((e) => !e.includes('404'));
    report.consoleErrorsOnDisconnect = consoleErrorsOnDisconnect;
    report.failedRequests = failedRequests;
  } finally {
    await browser.close();
  }

  fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
  fs.writeFileSync(OUT_PATH, JSON.stringify(report, null, 2), 'utf-8');
  console.log(JSON.stringify(report, null, 2));

  const allPassed = Object.values(report.pages).every((p) => p.passed) && report.disconnectionErrorAlertVerified;
  if (!allPassed || report.consoleErrorsBeforeDisconnect.length > 0 || failedRequests.length > 0) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
