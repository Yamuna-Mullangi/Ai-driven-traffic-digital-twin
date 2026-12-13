import { createRequire } from 'module';
import fs from 'fs';
import path from 'path';

const require = createRequire(import.meta.url);
const playwrightPath =
  process.env.PLAYWRIGHT_MODULE ||
  'C:\\Users\\mulla\\AppData\\Local\\npm-cache\\_npx\\e41f203b7505f1fb\\node_modules\\playwright';
const { chromium } = require(playwrightPath);

const CHROME_PATH = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const FRONTEND_URL = process.env.FRONTEND_URL || 'http://localhost:4173';
const RESULTS_DIR = path.resolve('results');
fs.mkdirSync(RESULTS_DIR, { recursive: true });

async function checkVisibleControl(locator, label) {
  await locator.scrollIntoViewIfNeeded();
  const box = await locator.boundingBox();
  if (!box || box.width <= 0 || box.height <= 0) {
    throw new Error(`Control "${label}" has zero or missing bounding box`);
  }
  const style = await locator.evaluate((el) => {
    const cs = window.getComputedStyle(el);
    return {
      display: cs.display,
      visibility: cs.visibility,
      opacity: Number(cs.opacity),
      disabled: el.hasAttribute('disabled'),
    };
  });
  if (style.display === 'none' || style.visibility === 'hidden' || style.opacity <= 0) {
    throw new Error(`Control "${label}" is hidden by CSS: ${JSON.stringify(style)}`);
  }
  const svgCount = await locator.locator('svg').count();
  if (svgCount > 0) {
    const svgBox = await locator.locator('svg').first().boundingBox();
    if (!svgBox || svgBox.width <= 0 || svgBox.height <= 0) {
      throw new Error(`Control "${label}" icon SVG has zero size`);
    }
  }
  return { label, width: Math.round(box.width), height: Math.round(box.height), hasSvg: svgCount > 0 };
}

async function main() {
  const browser = await chromium.launch({
    executablePath: fs.existsSync(CHROME_PATH) ? CHROME_PATH : undefined,
    headless: true,
    args: ['--use-gl=angle', '--use-angle=swiftshader'],
  });

  const consoleErrors = [];
  const pageErrors = [];
  const failedRequests = [];

  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();

    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(err.message));
    page.on('response', (res) => {
      if (res.status() >= 400) {
        failedRequests.push(`${res.status()} ${res.request().method()} ${res.url()}`);
      }
    });
    page.on('requestfailed', (req) => {
      failedRequests.push(`${req.method()} ${req.url()}: ${req.failure()?.errorText}`);
    });

    await page.goto(FRONTEND_URL, { waitUntil: 'networkidle', timeout: 30000 });
    await page.getByRole('button', { name: /3D Digital Twin/i }).first().click();
    await page.waitForSelector('[data-testid="digital-twin-controls-dock"]', { timeout: 15000 });
    await page.waitForFunction(
      () => document.body.innerText.includes('LIVE SUMO J0 (TraCI)'),
      { timeout: 15000 }
    );

    const report = {
      url: FRONTEND_URL,
      viewportDesktop: { width: 1440, height: 900 },
      controlsChecked: [],
      apiActions: {},
      screenshots: [],
    };

    const dock = page.locator('[data-testid="digital-twin-controls-dock"]');

    // Check WebGL canvas non-zero dimensions
    const canvasBox = await page.locator('canvas').first().boundingBox();
    if (!canvasBox || canvasBox.width < 250 || canvasBox.height < 200) {
      throw new Error(`3D WebGL canvas too small: ${JSON.stringify(canvasBox)}`);
    }
    report.canvasBox = canvasBox;

    // 1. Verify all expected controls inside the dock have valid boxes & icons
    const dockButtons = [
      ['Start', dock.getByRole('button', { name: 'Start simulation' })],
      ['Stop', dock.getByRole('button', { name: 'Stop simulation' })],
      ['Pause/Resume', dock.locator('button[aria-label="Pause simulation"], button[aria-label="Resume simulation"]').first()],
      ['Reset', dock.getByRole('button', { name: 'Reset simulation' })],
      ['Add Emergency Vehicle', dock.getByRole('button', { name: 'Add Emergency Vehicle' })],
      ['Add Normal Vehicle', dock.getByRole('button', { name: 'Add Normal Vehicle' })],
      ['Clear Vehicles', dock.getByRole('button', { name: 'Clear Vehicles' })],
      ['Weather: Clear', dock.getByRole('button', { name: 'Weather: Clear' })],
      ['Weather: Rain', dock.getByRole('button', { name: 'Weather: Rain' })],
      ['Weather: Fog', dock.getByRole('button', { name: 'Weather: Fog' })],
      ['Traffic Demand Control', dock.getByLabel('Traffic Demand Control')],
      ['6-Grid Overview', dock.getByRole('button', { name: '6-Grid Overview' })],
      ['Top-Down Grid', dock.getByRole('button', { name: 'Top-Down Grid' })],
      ['Focus J0', dock.getByRole('button', { name: 'Focus J0' })],
      ['Green Wave', dock.getByRole('button', { name: 'Green Wave' })],
      ['Controller Select', dock.getByLabel('Active signal controller')],
    ];

    for (const [label, loc] of dockButtons) {
      report.controlsChecked.push(await checkVisibleControl(loc, label));
    }

    // 2. Test View Mode toggles: Split 3D + Map -> 3D Twin Only -> Google Maps Geo -> Split 3D + Map
    await checkVisibleControl(page.getByRole('button', { name: 'Split 3D + Map' }), 'View: Split 3D + Map');
    await checkVisibleControl(page.getByRole('button', { name: '3D Twin Only' }), 'View: 3D Twin Only');
    await checkVisibleControl(page.getByRole('button', { name: 'Google Maps Geo' }), 'View: Google Maps Geo');

    const splitShot = path.join(RESULTS_DIR, 'digital_twin_split_verified.png');
    await page.screenshot({ path: splitShot, fullPage: true });
    report.screenshots.push(splitShot);

    await page.getByRole('button', { name: '3D Twin Only' }).click();
    await page.waitForSelector('[data-testid="digital-twin-controls-dock"]', { timeout: 5000 });
    const full3dShot = path.join(RESULTS_DIR, 'digital_twin_controls_verified.png');
    await page.screenshot({ path: full3dShot, fullPage: true });
    report.screenshots.push(full3dShot);

    await page.getByRole('button', { name: 'Google Maps Geo' }).click();
    await page.waitForTimeout(400);
    report.apiActions.geoViewRendered = await page.locator('h1').innerText();

    await page.getByRole('button', { name: '3D Twin Only' }).click();
    await page.waitForSelector('[data-testid="digital-twin-controls-dock"]', { timeout: 5000 });

    // 3. Test Camera Presets
    for (const preset of ['6-Grid Overview', 'Top-Down Grid', 'Focus J0', 'Green Wave']) {
      const btn = dock.getByRole('button', { name: preset });
      await btn.click();
      const cls = await btn.getAttribute('class');
      if (!cls || !cls.includes('bg-blue-600')) {
        throw new Error(`Camera preset "${preset}" did not activate on click`);
      }
    }
    report.apiActions.cameraPresets = 'all 4 activated';

    // 4. Test Weather buttons (Rain -> Fog -> Clear) with real FastAPI /api/config verification
    for (const w of ['Rain', 'Fog', 'Clear']) {
      const [resp] = await Promise.all([
        page.waitForResponse((r) => r.url().includes('/api/config') && r.request().method() === 'POST'),
        dock.getByRole('button', { name: `Weather: ${w}` }).click(),
      ]);
      const data = await resp.json();
      if (resp.status() !== 200 || data.config?.weather !== w.toLowerCase()) {
        throw new Error(`Weather ${w} failed: status=${resp.status()} got=${JSON.stringify(data.config?.weather)}`);
      }
      report.apiActions[`weather_${w.toLowerCase()}`] = {
        status: resp.status(),
        speedFactor: data.frame?.weatherPhysics?.speedFactor ?? null,
      };
    }

    // 5. Test Demand slider
    const slider = dock.getByLabel('Traffic Demand Control');
    const [demandResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/config') && r.request().method() === 'POST'),
      slider.fill('1.4'),
    ]);
    const demandJson = await demandResp.json();
    report.apiActions.demand = {
      status: demandResp.status(),
      demandMultiplier: demandJson.config?.demandMultiplier,
    };

    // 6. Test Add Normal Vehicle via TraCI
    const [addVehResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/vehicles/add') && r.request().method() === 'POST'),
      dock.getByRole('button', { name: 'Add Normal Vehicle' }).click(),
    ]);
    const addVehJson = await addVehResp.json();
    if (addVehResp.status() !== 200 || !String(addVehJson.vehicle_id).startsWith('MANUAL-')) {
      throw new Error(`Add Normal Vehicle unexpected response: ${JSON.stringify(addVehJson)}`);
    }
    report.apiActions.addNormalVehicle = {
      status: addVehResp.status(),
      vehicleId: addVehJson.vehicle_id,
      activeVehicles: addVehJson.frame?.vehicles?.length ?? 0,
    };

    // 7. Test Add Emergency Vehicle via TraCI
    const [addEvResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/emergency') && r.request().method() === 'POST'),
      dock.getByRole('button', { name: 'Add Emergency Vehicle' }).click(),
    ]);
    const addEvJson = await addEvResp.json();
    if (addEvResp.status() !== 200 || !String(addEvJson.vehicle_id).startsWith('EV-')) {
      throw new Error(`Add Emergency Vehicle unexpected response: ${JSON.stringify(addEvJson)}`);
    }
    report.apiActions.addEmergencyVehicle = {
      status: addEvResp.status(),
      vehicleId: addEvJson.vehicle_id,
      evActive: addEvJson.frame?.emergencyActive?.vehicleId ?? null,
    };

    // 8. Test Clear Vehicles via TraCI
    const [clearResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/vehicles/clear') && r.request().method() === 'POST'),
      dock.getByRole('button', { name: 'Clear Vehicles' }).click(),
    ]);
    const clearJson = await clearResp.json();
    if (clearResp.status() !== 200 || typeof clearJson.removed !== 'number') {
      throw new Error(`Clear Vehicles unexpected response: ${JSON.stringify(clearJson)}`);
    }
    report.apiActions.clearVehicles = {
      status: clearResp.status(),
      removed: clearJson.removed,
      postClearVehicles: clearJson.frame?.vehicles?.length ?? 0,
    };

    // 9. Test Pause -> Resume -> Reset -> Stop -> Start
    const [pauseResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/config') && r.request().method() === 'POST'),
      dock.getByRole('button', { name: 'Pause simulation' }).click(),
    ]);
    const pauseJson = await pauseResp.json();

    const [resumeResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/config') && r.request().method() === 'POST'),
      dock.getByRole('button', { name: 'Resume simulation' }).click(),
    ]);
    const resumeJson = await resumeResp.json();

    const [resetResp] = await Promise.all([
      page.waitForResponse(
        (r) =>
          (r.url().includes('/api/reset') || r.url().includes('/api/simulation/reset')) &&
          r.request().method() === 'POST'
      ),
      dock.getByRole('button', { name: 'Reset simulation' }).click(),
    ]);
    const resetJson = await resetResp.json();

    const [stopResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/simulation/stop') && r.request().method() === 'POST'),
      dock.getByRole('button', { name: 'Stop simulation' }).click(),
    ]);
    const stopJson = await stopResp.json();

    const [startResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/simulation/start') && r.request().method() === 'POST'),
      dock.getByRole('button', { name: 'Start simulation' }).click(),
    ]);
    const startJson = await startResp.json();

    // Restore demand to 1.0 cleanly after verification
    await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/config') && r.request().method() === 'POST'),
      slider.fill('1'),
    ]);

    report.apiActions.lifecycle = {
      pause: pauseResp.status() === 200 && pauseJson.config?.running === false,
      resume: resumeResp.status() === 200 && resumeJson.config?.running === true,
      reset: resetResp.status() === 200 && resetJson.ok === true && resetJson.status?.started === true,
      stop: stopResp.status() === 200 && stopJson.ok === true && stopJson.status?.started === false,
      start: startResp.status() === 200 && startJson.ok === true && startJson.status?.started === true,
    };

    // 10. Check responsive tablet viewport (768x900) for zero horizontal page overflow
    await page.setViewportSize({ width: 768, height: 900 });
    await page.waitForTimeout(300);
    report.tabletOverflowPx = await page.evaluate(
      () => document.documentElement.scrollWidth - window.innerWidth
    );
    report.consoleErrors = consoleErrors;
    report.pageErrors = pageErrors;
    report.failedRequests = failedRequests;

    console.log(JSON.stringify(report, null, 2));

    if (pageErrors.length > 0 || consoleErrors.length > 0) {
      throw new Error(`Console/Page errors encountered: page=${JSON.stringify(pageErrors)} console=${JSON.stringify(consoleErrors)}`);
    }
    if (report.tabletOverflowPx > 2) {
      throw new Error(`Responsive horizontal overflow on 768px viewport: +${report.tabletOverflowPx}px`);
    }
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error('VERIFICATION FAILED:', err);
  process.exit(1);
});
