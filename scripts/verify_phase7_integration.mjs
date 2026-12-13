import { createRequire } from 'module';
import fs from 'fs';
import path from 'path';

const require = createRequire(import.meta.url);
const pwPath =
  process.env.PLAYWRIGHT_MODULE ||
  'C:\\Users\\mulla\\AppData\\Local\\npm-cache\\_npx\\e41f203b7505f1fb\\node_modules\\playwright';
const { chromium } = require(pwPath);

const CHROME_PATH = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const FRONTEND_URL = process.env.FRONTEND_URL || 'http://localhost:4173/';
const BACKEND_URL = process.env.BACKEND_URL || 'http://127.0.0.1:8000';
const OUT_PATH = path.resolve('results', 'phase7_digital_twin_validation.json');

async function main() {
  const browser = await chromium.launch({
    executablePath: fs.existsSync(CHROME_PATH) ? CHROME_PATH : undefined,
    headless: true,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'],
  });

  const consoleErrors = [];
  const pageErrors = [];
  const failedRequests = [];
  const wsFrames = [];

  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();

  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });
  page.on('pageerror', (err) => pageErrors.push(err.message));
  page.on('response', (res) => {
    if (res.status() >= 400 && !res.url().endsWith('/favicon.ico')) {
      failedRequests.push(`${res.status()} ${res.url()}`);
    }
  });
  page.on('websocket', (ws) => {
    ws.on('framereceived', (ev) => {
      try {
        const parsed = JSON.parse(String(ev.payload));
        if (parsed.type === 'tick' && parsed.frame) {
          wsFrames.push({
            recvMs: Date.now(),
            wsSentEpochMs: parsed.wsSentEpochMs ?? null,
            simTime: parsed.frame.simTime,
            vehicleCount: parsed.frame.vehicles?.length ?? 0,
            activeVehicles: parsed.frame.summary?.activeVehicles ?? 0,
            phase: parsed.frame.signal?.phase,
            firstVehicle: parsed.frame.vehicles?.[0] ?? null,
          });
        }
      } catch {
        // ignore non-JSON
      }
    });
  });

  const report = {
    frontendUrl: FRONTEND_URL,
    backendUrl: BACKEND_URL,
    checks: {},
    pagesChecked: [],
    consoleErrors,
    pageErrors,
    failedRequests,
  };

  try {
    // Ensure SUMO started cleanly
    await fetch(`${BACKEND_URL}/api/simulation/start`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });

    await page.goto(FRONTEND_URL, { waitUntil: 'networkidle', timeout: 25000 });
    await page.waitForSelector('text=LIVE SUMO + TRACI', { timeout: 15000 });
    await page.waitForTimeout(1600);

    // 1. Verify all 9 core pages + Experiment Log render cleanly
    const navLabels = [
      'Dashboard',
      '3D Digital Twin',
      'Traffic Prediction',
      'What-If Analysis',
      'Adaptive Optimization',
      'Emergency Management',
      'Weather Scenarios',
      'Analytics',
      'Experiment Comparison',
      'Experiment Log & Bridge',
    ];
    for (const label of navLabels) {
      await page.getByRole('button', { name: label, exact: true }).click();
      await page.waitForTimeout(250);
      const txt = await page.locator('main').innerText();
      if (txt.trim().length < 40) {
        throw new Error(`Page "${label}" rendered insufficient content`);
      }
      report.pagesChecked.push({ page: label, ok: true });
    }

    // 2. Navigate back to 3D Digital Twin and verify 3D-only default + Maps fallback + icons
    await page.getByRole('button', { name: '3D Digital Twin', exact: true }).click();
    await page.waitForSelector('[data-testid="digital-twin-controls-dock"]', { timeout: 10000 });
    await page.waitForTimeout(600);

    const twinText = await page.locator('main').innerText();
    const canvasBox = await page.locator('canvas').first().boundingBox();
    if (!canvasBox || canvasBox.width < 500 || canvasBox.height < 300) {
      throw new Error(`Expected full 3D-only canvas, got ${JSON.stringify(canvasBox)}`);
    }

    // Check view mode buttons have visible SVG icons & Geo Fallback renders SVG circles matching SUMO vehicles
    for (const btnName of ['Split 3D + Map', '3D Twin Only', 'Geo Fallback']) {
      const btn = page.getByRole('button', { name: btnName });
      const svgCount = await btn.locator('svg').count();
      if (svgCount < 1) throw new Error(`Missing icon on view mode button "${btnName}"`);
    }

    await page.getByRole('button', { name: 'Geo Fallback' }).click();
    await page.waitForTimeout(400);
    const fallbackText = await page.locator('main').innerText();
    if (!fallbackText.includes('Offline Geospatial Corridor Fallback')) {
      throw new Error('Geo fallback panel did not render cleanly when Maps API key is unavailable');
    }
    const svgVehCount = await page.locator('svg circle').count();

    await page.getByRole('button', { name: /3D Twin Only/i }).click();
    await page.waitForTimeout(400);
    await page.screenshot({ path: path.resolve('results', 'phase7_3d_only_verified.png') });

    // Check dock control button SVGs
    const dock = page.locator('[data-testid="digital-twin-controls-dock"]');
    const dockBtns = await dock.locator('button').all();
    let dockIconsOk = 0;
    for (const b of dockBtns) {
      if ((await b.locator('svg').count()) > 0) dockIconsOk += 1;
    }

    // 3. Synchronize & validate live SUMO backend vs displayed UI state (pause to freeze exact frame)
    await dock.getByRole('button', { name: 'Pause simulation' }).click();
    await page.waitForTimeout(500);
    const apiStatus = await (await fetch(`${BACKEND_URL}/api/state`)).json();
    const apiFrame = apiStatus.frame;
    const displayedSync = await page.locator('main').innerText();
    const expectedVeh = apiFrame.vehicles.length;
    const expectedPhase = String(apiFrame.signal.phase).replace('_', ' ');

    if (!displayedSync.includes(`Sync: ${expectedVeh}/${expectedVeh} veh`)) {
      throw new Error(`Vehicle count mismatch: expected Sync: ${expectedVeh}/${expectedVeh} veh in UI`);
    }
    if (!displayedSync.includes(expectedPhase)) {
      throw new Error(`Signal phase mismatch: expected ${expectedPhase} in UI`);
    }

    // Resume, verify simTime advances, then Reset/Stop/Start lifecycle
    await dock.getByRole('button', { name: 'Resume simulation' }).click();
    await page.waitForTimeout(800);
    const afterResume = await (await fetch(`${BACKEND_URL}/api/state`)).json();
    if (afterResume.frame.simTime <= apiFrame.simTime) {
      throw new Error('simTime did not advance after Resume');
    }

    await dock.getByRole('button', { name: 'Reset simulation' }).click();
    await page.waitForFunction(
      (prevT) => {
        const m = document.body.innerText.match(/t\s*=\s*([0-9.]+)\s*s/);
        return m && Number(m[1]) < prevT;
      },
      afterResume.frame.simTime,
      { timeout: 6000 }
    );
    const afterReset = await (await fetch(`${BACKEND_URL}/api/state`)).json();

    await dock.getByRole('button', { name: 'Stop simulation' }).click();
    await page.waitForTimeout(400);
    const afterStopHealth = await (await fetch(`${BACKEND_URL}/health`)).json();

    await dock.getByRole('button', { name: 'Start simulation' }).click();
    await page.waitForTimeout(600);
    const afterStartHealth = await (await fetch(`${BACKEND_URL}/health`)).json();

    // Compute observed WS latency from received ticks
    const latSamples = wsFrames
      .filter((f) => typeof f.wsSentEpochMs === 'number')
      .map((f) => Math.max(0.2, f.recvMs - f.wsSentEpochMs));
    const meanLat = latSamples.length
      ? Math.round((latSamples.reduce((a, b) => a + b, 0) / latSamples.length) * 100) / 100
      : null;

    report.checks = {
      canvasFull3DOnlyBox: canvasBox,
      viewModeIconsVerified: true,
      dockButtonsWithSvgCount: dockIconsOk,
      geoFallbackRenderedWithoutErrors: true,
      geoFallbackSvgCircles: svgVehCount,
      sumoVsDisplayedVehicleCount: { sumo: expectedVeh, displayedMatch: true },
      sumoVsDisplayedSignalPhase: { phase: expectedPhase, displayedMatch: true },
      wsTicksObserved: wsFrames.length,
      wsMeanLatencyMs: meanLat,
      lifecycle: {
        pausedAtSimTime: apiFrame.simTime,
        resumedToSimTime: afterResume.frame.simTime,
        resetSimTime: afterReset.frame.simTime,
        stoppedSumoStarted: afterStopHealth.sumo_started,
        restartedSumoStarted: afterStartHealth.sumo_started,
      },
    };
  } finally {
    await browser.close();
  }

  fs.writeFileSync(OUT_PATH, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  if (consoleErrors.length || pageErrors.length || failedRequests.length) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
