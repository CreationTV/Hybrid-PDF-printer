// Live handwriting progress regression test.
//
// The script starts its own isolated web server (never 8000/8001/8002/18476),
// connects the mock GRBL sender, generates a text page, sends the current page
// and then verifies that the device live progress really follows the sender:
// HUD line/progress, canvas pixels, pause/resume, a transient live_trace
// failure, and switching to the conversion preview and back.
//
// Run from the repository root:
//   node scripts/check_live_progress.cjs
//
// Requires: Node.js, playwright-core, Edge (or BROWSER_CHANNEL=chrome), and
// the project's .venv. Set NODE_PATH if playwright-core is installed elsewhere.
// The server writes generated pages under output/, which
// is test data, not user configuration. config/*.yaml is checked before/after
// and must not change.
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs');
const http = require('node:http');
const net = require('node:net');
const os = require('node:os');
const path = require('node:path');
const { spawn, spawnSync } = require('node:child_process');
const { chromium } = require('playwright-core');

const ROOT = path.resolve(__dirname, '..');
const PYTHON = process.env.PYTHON || path.join(ROOT, '.venv', 'Scripts', 'python.exe');
const BROWSER_CHANNEL = process.env.BROWSER_CHANNEL || 'msedge';
const FORBIDDEN_PORTS = new Set([8000, 8001, 8002, 18476]);
const SERVER_READY_TIMEOUT_MS = 90000;
const CONFIG_FILES = [
  path.join(ROOT, 'config', 'machine_profile.yaml'),
  path.join(ROOT, 'config', 'pipeline_config.yaml'),
];

function hashFile(file) {
  if (!fs.existsSync(file)) return null;
  return crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
}

function configSnapshot() {
  const result = {};
  for (const file of CONFIG_FILES) result[file] = hashFile(file);
  return result;
}

function assertOwnPort(port) {
  assert(!FORBIDDEN_PORTS.has(port), 'Refusing to use reserved port ' + port);
  assert(port > 1024 && port < 65536, 'Invalid test port ' + port);
}

function freePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.unref();
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const port = server.address().port;
      server.close(error => {
        if (error) reject(error);
        else {
          try {
            assertOwnPort(port);
            resolve(port);
          } catch (assertionError) {
            reject(assertionError);
          }
        }
      });
    });
  });
}

function httpGet(url) {
  return new Promise((resolve, reject) => {
    const request = http.get(url, { timeout: 3000 }, response => {
      let body = '';
      response.setEncoding('utf8');
      response.on('data', chunk => { body += chunk; });
      response.on('end', () => resolve({ status: response.statusCode, body }));
    });
    request.on('timeout', () => request.destroy(new Error('health check timeout')));
    request.on('error', reject);
  });
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function killServer(child) {
  if (!child || child.exitCode !== null || child.killed) return;
  if (process.platform === 'win32') {
    spawnSync('taskkill', ['/pid', String(child.pid), '/t', '/f'], { stdio: 'ignore' });
  } else {
    child.kill('SIGTERM');
    setTimeout(() => { try { child.kill('SIGKILL'); } catch (ignored) {} }, 1000).unref();
  }
}

async function startServer() {
  assert(fs.existsSync(PYTHON), 'Python venv not found: ' + PYTHON);
  const port = await freePort();
  assertOwnPort(port);
  const url = 'http://127.0.0.1:' + port + '/';
  const healthUrl = 'http://127.0.0.1:' + port + '/api/device/ports';
  let log = '';
  const child = spawn(PYTHON, [
    'run_web.py',
    '--host', '127.0.0.1',
    '--port', String(port),
    '--no-browser',
  ], {
    cwd: ROOT,
    windowsHide: true,
    env: { ...process.env, PYTHONIOENCODING: 'utf-8', PYTHONUNBUFFERED: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  const append = chunk => {
    log += chunk.toString();
    if (log.length > 12000) log = log.slice(-12000);
  };
  child.stdout.on('data', append);
  child.stderr.on('data', append);
  child.on('error', error => { log += '\nspawn error: ' + error.message; });

  const startedAt = Date.now();
  while (Date.now() - startedAt < SERVER_READY_TIMEOUT_MS) {
    if (child.exitCode !== null) {
      throw new Error('Test server exited before becoming ready (code ' + child.exitCode + ')\n' + log);
    }
    try {
      const response = await httpGet(healthUrl);
      if (response.status === 200) {
        const payload = JSON.parse(response.body);
        if (payload && payload.ok) {
          return { child, port, url, log: () => log };
        }
      }
    } catch (ignored) { /* not ready yet */ }
    await sleep(250);
  }
  killServer(child);
  throw new Error('Test server did not become ready in ' + SERVER_READY_TIMEOUT_MS + 'ms\n' + log);
}

async function collectFrame(page) {
  return page.evaluate(() => {
    const text = element => (element ? (element.innerText || element.textContent || '').replace(/\s+/g, ' ').trim() : '');
    const canvas = document.querySelector('#liveCanvas');
    const box = document.querySelector('#liveCanvasBox');
    const hudElement = document.querySelector('#liveHud');
    const msgElement = document.querySelector('#liveStripMsg');
    const liveMsg = document.querySelector('#liveMsg');
    const result = {
      hud: text(hudElement),
      hudClass: hudElement ? hudElement.className : '',
      msg: text(msgElement),
      hint: text(document.querySelector('#liveStripHint')),
      dev: text(document.querySelector('#devProgressText')),
      liveMsg: text(liveMsg),
      liveMsgVisible: !!(liveMsg && liveMsg.style.display !== 'none'),
      canvas: null,
    };
    if (!canvas || !box) return result;
    const canvasRect = canvas.getBoundingClientRect();
    const boxRect = box.getBoundingClientRect();
    const snapshot = {
      cssW: Math.round(canvasRect.width),
      cssH: Math.round(canvasRect.height),
      boxW: Math.round(boxRect.width),
      boxH: Math.round(boxRect.height),
      width: canvas.width,
      height: canvas.height,
      hash: null,
      ink: 0,
      error: null,
    };
    try {
      const context = canvas.getContext('2d', { willReadFrequently: true });
      const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
      let hash = 2166136261;
      let ink = 0;
      for (let index = 0; index < pixels.length; index += 4) {
        const red = pixels[index];
        const green = pixels[index + 1];
        const blue = pixels[index + 2];
        hash ^= (red << 16) ^ (green << 8) ^ blue;
        hash = Math.imul(hash, 16777619);
        if (red < 170 && green < 170 && blue < 200) ink += 1;
      }
      snapshot.hash = (hash >>> 0).toString(16);
      snapshot.ink = ink;
    } catch (error) {
      snapshot.error = String(error && error.message || error);
    }
    result.canvas = snapshot;
    return result;
  });
}

function parseFrame(frame) {
  const lineMatch = frame.hud.match(/行\s*(\d+)\s*\/\s*(\d+)/);
  const pctMatch = frame.hud.match(/已写\s*([\d.]+)\s*%/);
  const writtenMatch = frame.hud.match(/已写笔画\s*(\d+)/);
  return {
    ...frame,
    line: lineMatch ? Number(lineMatch[1]) : null,
    totalLines: lineMatch ? Number(lineMatch[2]) : null,
    pct: pctMatch ? Number(pctMatch[1]) : null,
    written: writtenMatch ? Number(writtenMatch[1]) : null,
  };
}

async function readFrame(page) {
  return parseFrame(await collectFrame(page));
}

async function waitForFrame(page, predicate, timeoutMs, label) {
  const startedAt = Date.now();
  let last = null;
  while (Date.now() - startedAt < timeoutMs) {
    last = await readFrame(page);
    if (predicate(last)) return last;
    await sleep(200);
  }
  throw new Error('Timed out waiting for ' + label + '\nLast frame: ' + JSON.stringify(last, null, 2));
}

function assertCanvasFits(frame, label) {
  const canvas = frame.canvas;
  assert(canvas, label + ': live canvas missing');
  assert(!canvas.error, label + ': canvas read failed: ' + canvas.error);
  assert(canvas.cssW >= 120 && canvas.cssH >= 160,
    label + ': canvas is too small (' + canvas.cssW + 'x' + canvas.cssH + ')');
  assert(canvas.cssW <= canvas.boxW - 8,
    label + ': canvas width ' + canvas.cssW + ' overflows box ' + canvas.boxW);
  assert(canvas.cssH <= canvas.boxH - 8,
    label + ': canvas height ' + canvas.cssH + ' overflows box ' + canvas.boxH);
  assert(canvas.boxW > 200 && canvas.boxH > 250,
    label + ': canvas box collapsed (' + canvas.boxW + 'x' + canvas.boxH + ')');
  const ratio = canvas.cssW / canvas.cssH;
  assert(ratio > 0.62 && ratio < 0.78,
    label + ': canvas aspect ' + ratio.toFixed(3) + ' is not A4-like');
}

function assertProgression(frames, label) {
  const active = frames.filter(frame => frame.line !== null && /正在书写/.test(frame.hud));
  assert(active.length >= 3, label + ': expected at least 3 running frames, got ' + active.length);
  const lines = active.map(frame => frame.line);
  assert(new Set(lines).size >= 3, label + ': HUD line number did not advance: ' + lines.join(','));
  assert(lines[lines.length - 1] > lines[0], label + ': HUD line number went backwards');
  const hashes = active.map(frame => frame.canvas && frame.canvas.hash).filter(Boolean);
  assert(new Set(hashes).size >= 3, label + ': canvas pixels did not change');
  const first = active[0];
  const last = active[active.length - 1];
  assert(last.canvas.ink > first.canvas.ink,
    label + ': canvas ink did not grow (' + first.canvas.ink + ' -> ' + last.canvas.ink + ')');
  for (const frame of active) assertCanvasFits(frame, label);
  const widths = active.map(frame => frame.canvas.cssW);
  const heights = active.map(frame => frame.canvas.cssH);
  assert(Math.max(...widths) - Math.min(...widths) <= 3,
    label + ': canvas width is unstable while running: ' + widths.join(','));
  assert(Math.max(...heights) - Math.min(...heights) <= 3,
    label + ': canvas height is unstable while running: ' + heights.join(','));
  assert(active.every(frame => !/正在读取轨迹/.test(frame.msg)),
    label + ': strip message is stuck at "正在读取轨迹…"');
  assert(active.every(frame => !/等待发送/.test(frame.hud)),
    label + ': HUD is stuck at "等待发送…"');
}

async function run() {
  const configBefore = configSnapshot();
  const server = await startServer();
  let browser = null;
  let page = null;
  const errors = [];
  try {
    console.log('test server: ' + server.url + ' (pid ' + server.child.pid + ')');
    browser = await chromium.launch({ channel: BROWSER_CHANNEL, headless: !process.env.HEADED });
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    page = await context.newPage();
    page.setDefaultTimeout(30000);
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(server.url, { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('#fontSelect:enabled', { timeout: 60000 });

    // Generate a page with enough pen-down segments to observe real progress.
    await page.click('[data-mode=text]');
    await page.fill('#editorText',
      '实时写字进度自动回放测试 0123456789 ABC abc 一二三四五六七八九十');
    await page.click('#tbGenerate');
    await page.waitForSelector('#paperStage', { timeout: 120000 });
    assert(await page.isVisible('#pageTabs'), 'page tabs did not appear after generation');
    assert(await page.locator('#pageTabs button').count() > 0, 'generated job has no pages');

    await page.click('[data-view=device]');
    await page.waitForSelector('#viewDevice:not([hidden])');
    await page.waitForSelector('#devPort option[value="mock:grbl"]', { state: 'attached', timeout: 30000 });
    await page.selectOption('#devPort', 'mock:grbl');
    await page.fill('#devMockDelay', '0.02');
    const selectedPort = await page.inputValue('#devPort');
    assert.equal(selectedPort, 'mock:grbl', 'refusing to connect to non-mock port ' + selectedPort);
    await page.click('#devConnect');
    const connected = await waitForFrame(
      page,
      frame => /mock:grbl/.test(frame.hud) || /空闲/.test(frame.dev),
      15000,
      'mock sender connection',
    );
    assert((await page.innerText('#devBadge')).includes('mock:grbl'), 'not connected to mock:grbl');
    await page.waitForFunction(() => !document.querySelector('#devSendPage').disabled, null, { timeout: 30000 });
    console.log('mock sender connected, badge=' + connected.dev);

    // Send the current page. The live view must open automatically; do not
    // click #devOpenLive and do not call any refresh endpoint from the test.
    await page.click('#devSendPage');
    await page.waitForSelector('#liveCanvas', { timeout: 30000 });
    await page.waitForFunction(() => {
      const strip = document.querySelector('#liveStrip');
      return strip && strip.getBoundingClientRect().height > 100;
    }, null, { timeout: 15000 });
    const firstRunning = await waitForFrame(
      page,
      frame => frame.line !== null && frame.line > 0 && /正在书写/.test(frame.hud),
      20000,
      'automatic live progress',
    );
    assert(firstRunning.msg.includes('正在书写'), 'strip did not enter 正在书写: ' + firstRunning.msg);
    console.log('live progress started: line ' + firstRunning.line + '/' + firstRunning.totalLines +
      ', canvas ' + firstRunning.canvas.cssW + 'x' + firstRunning.canvas.cssH);

    const runningFrames = [firstRunning];
    for (let index = 0; index < 4; index += 1) {
      await sleep(500);
      const frame = await readFrame(page);
      if (/已完成/.test(frame.hud)) break;
      runningFrames.push(frame);
    }
    assertProgression(runningFrames, 'initial live progress');
    console.log('progress frames: ' + runningFrames.map(frame => frame.line).join(' -> '));

    // Pause: live status must say paused and line must stop advancing.
    await page.click('#devPause');
    const paused = await waitForFrame(
      page,
      frame => /已暂停/.test(frame.hud) || /已暂停/.test(frame.msg),
      8000,
      'paused live status',
    );
    assert(paused.msg.includes('已暂停') || paused.hud.includes('已暂停'), 'pause was not reflected');
    await sleep(900);
    const pausedLater = await readFrame(page);
    assert(pausedLater.line !== null, 'line number disappeared while paused');
    assert(pausedLater.line - paused.line <= 2,
      'line advanced too far while paused: ' + paused.line + ' -> ' + pausedLater.line);
    console.log('paused at line ' + pausedLater.line);

    // Resume: progress must continue from the paused state.
    await page.click('#devResume');
    await waitForFrame(page, frame => /正在书写/.test(frame.hud), 8000, 'resumed live status');
    const beforeResumeAdvance = (await readFrame(page)).line;
    await sleep(1200);
    const afterResumeAdvance = await readFrame(page);
    assert(afterResumeAdvance.line > beforeResumeAdvance,
      'line did not advance after resume: ' + beforeResumeAdvance + ' -> ' + afterResumeAdvance.line);
    console.log('resumed, line ' + beforeResumeAdvance + ' -> ' + afterResumeAdvance.line);

    // Transient transport failure: show an explicit error, then clear it and
    // continue from the last real trace. No fake animation.
    let abortedOnce = false;
    const routeHandler = async route => {
      if (!abortedOnce) {
        abortedOnce = true;
        await route.abort('failed');
        return;
      }
      await route.continue();
    };
    await page.route('**/api/device/live_trace*', routeHandler);
    const failed = await waitForFrame(
      page,
      frame => /读取失败/.test(frame.msg) || /读取失败/.test(frame.liveMsg),
      8000,
      'live_trace error message',
    );
    assert(failed.liveMsgVisible || /读取失败/.test(failed.msg), 'error message was not visible');
    assert(failed.canvas && failed.canvas.cssW > 0, 'last canvas frame was cleared on error');
    console.log('transient live_trace error shown: ' + failed.liveMsg);
    const recovered = await waitForFrame(
      page,
      frame => !/读取失败/.test(frame.msg) && !/读取失败/.test(frame.liveMsg) &&
        /正在书写/.test(frame.hud) && !frame.liveMsgVisible,
      12000,
      'live_trace error recovery',
    );
    await page.unroute('**/api/device/live_trace*', routeHandler);
    assertCanvasFits(recovered, 'recovered live progress');
    console.log('live_trace error recovered at line ' + recovered.line);

    // Hide the device page (conversion preview), then come back. Polling is
    // allowed to pause while hidden but must immediately catch up on return.
    const beforeHide = await readFrame(page);
    await page.click('[data-view=convert]');
    await page.waitForFunction(() => document.querySelector('#viewDevice').hidden, null, { timeout: 5000 });
    await sleep(700);
    const hiddenFrame = await readFrame(page);
    assert(/当前页面隐藏/.test(hiddenFrame.msg),
      'hidden live view did not mark itself paused: ' + hiddenFrame.msg);
    await page.click('[data-view=overlay]');
    await sleep(300);
    await page.click('[data-view=device]');
    await page.waitForSelector('#viewDevice:not([hidden])');
    const returned = await waitForFrame(
      page,
      frame => frame.canvas && frame.canvas.cssW > 0 &&
        (/正在书写/.test(frame.hud) || /已完成/.test(frame.hud)),
      12000,
      'live view after returning from preview',
    );
    assert(returned.line >= beforeHide.line,
      'live line rewound after returning: ' + beforeHide.line + ' -> ' + returned.line);
    if (!/已完成/.test(returned.hud)) {
      await sleep(1000);
      const returnedLater = await readFrame(page);
      assert(returnedLater.line > returned.line || /已完成/.test(returnedLater.hud),
        'live view did not resume refreshing after returning');
    }
    assertCanvasFits(returned, 'returned live progress');
    console.log('returned from preview at line ' + returned.line + '; still refreshing');

    // Resize while live is running: the canvas must refit its real container.
    await page.setViewportSize({ width: 1280, height: 800 });
    await sleep(900);
    const resized = await readFrame(page);
    assertCanvasFits(resized, 'resized live progress');
    assert(resized.line >= returned.line,
      'live line rewound after resize: ' + returned.line + ' -> ' + resized.line);
    assert(resized.canvas.cssW !== returned.canvas.cssW ||
      resized.canvas.cssH !== returned.canvas.cssH,
      'live canvas did not refit after viewport resize');
    console.log('resized live canvas ' + returned.canvas.cssW + 'x' + returned.canvas.cssH +
      ' -> ' + resized.canvas.cssW + 'x' + resized.canvas.cssH);
    // In shorter windows the serial log must not stretch the canvas below
    // the fold. The floating controls should leave the full legend visible.
    for (const [width, height] of [[1280, 800], [1366, 768]]) {
      await page.setViewportSize({ width, height });
      await page.waitForFunction(() => {
        const rect = selector => document.querySelector(selector).getBoundingClientRect();
        const box = document.querySelector('#liveBox');
        const paper = rect('#liveCanvas');
        const legend = rect('.live-legend');
        return paper.width > 100 && paper.top >= 0 && paper.bottom <= legend.top &&
          legend.bottom <= rect('#floatPad').top && box.scrollHeight <= box.clientHeight + 1;
      }, null, { timeout: 4000 });
    }
    await page.setViewportSize({ width: 1440, height: 900 });
    await sleep(500);

    // Final state: 100%, all lines, final frame retained.
    const finalFrame = await waitForFrame(
      page,
      frame => /已完成/.test(frame.hud) && /100%/.test(frame.msg),
      45000,
      'completed live progress',
    );
    assertCanvasFits(finalFrame, 'completed live progress');
    assert.equal(finalFrame.line, finalFrame.totalLines,
      'completed frame is not at the last source line: ' + finalFrame.line + '/' + finalFrame.totalLines);
    assert(finalFrame.canvas.ink > firstRunning.canvas.ink,
      'completed canvas has less ink than the first running frame');
    assert(/已完成/.test(finalFrame.msg), 'completed strip message missing: ' + finalFrame.msg);
    await page.waitForFunction(() => /空闲/.test(document.querySelector('#devBadge').textContent || ''),
      null, { timeout: 10000 });
    console.log('completed at line ' + finalFrame.line + '/' + finalFrame.totalLines +
      ', ink ' + finalFrame.canvas.ink + ', canvas ' + finalFrame.canvas.cssW + 'x' + finalFrame.canvas.cssH);

    // Send a new job without reopening the live panel. Source page two
    // is the only sheet in this queue and must not be displayed as page one.
    await page.click('[data-view=convert]');
    await page.click('[data-mode=pdf]');
    await page.click('#tbSample');
    await page.fill('#pages', '2');
    await page.click('#tbGenerate');
    await page.locator('#pageTabs button.active').filter({ hasText: /^第 2 页$/ })
      .waitFor({ timeout: 60000 });
    await page.click('[data-view=device]');
    assert((await page.innerText('#devBadge')).includes('mock:grbl'));
    const nextTrace = page.waitForResponse(response =>
      response.url().includes('/api/device/live_trace') && response.ok());
    await page.click('#devSendPage');
    assert.equal((await (await nextTrace).json()).page, 2);
    const second = await waitForFrame(page, frame =>
      /正在书写/.test(frame.hud) && frame.line > 0 && [frame.hud, frame.msg, frame.dev]
        .every(label => label.includes('第 2 页')), 10000, 'second page labels');
    await waitForFrame(page, frame => frame.line > second.line &&
      frame.canvas?.hash !== second.canvas.hash, 10000, 'second page playback');
    console.log('second job started on source page 2');
    await page.click('#devDisconnect');

    // The app must not page-error, and the test must not rewrite user config.
    assert.deepEqual(errors, [], 'page errors: ' + errors.join(' | '));
    assert.deepEqual(configSnapshot(), configBefore, 'test changed config/*.yaml');
    console.log('Live progress checks passed');
  } catch (error) {
    if (page) {
      try {
        const shot = path.join(os.tmpdir(), 'hybrid-live-progress-failure.png');
        await page.screenshot({ path: shot, fullPage: true });
        console.error('failure screenshot: ' + shot);
      } catch (ignored) { /* screenshot is best effort */ }
    }
    console.error(server.log());
    throw error;
  } finally {
    if (browser) await browser.close();
    killServer(server.child);
  }
}

run().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
