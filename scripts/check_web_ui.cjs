// Run against an idle local workbench. This generates sample pages and never connects a device.
// Requires Node.js, playwright-core and Edge (or set BROWSER_CHANNEL=chrome).
const assert = require('node:assert/strict');
const { chromium } = require('playwright-core');

async function check(page, url) {
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/api/device/**', route => {
    if (route.request().method() === 'GET') return route.continue();
    errors.push('Unexpected device request ' + route.request().url());
    return route.abort();
  });
  await page.goto(url);
  await page.waitForSelector('#fontSelect:enabled');

  const checkWidths = async () => {
    for (const width of [1280, 1161, 1024, 941, 800, 601, 441, 390, 320]) {
      await page.setViewportSize({ width, height: 800 });
      const problems = await page.evaluate(() => {
        const issues = [];
        if (document.documentElement.scrollWidth > innerWidth) issues.push('horizontal overflow');
        const targets = '.tb-left button,#btnMachine,#tbConnect,#themeToggle,#tbStatus';
        const items = Array.from(document.querySelectorAll(targets)).filter(el => el.offsetWidth);
        for (const el of items) {
          const r = el.getBoundingClientRect();
          if (r.x < 0 || r.right > innerWidth) issues.push(el.id + ' clipped');
          for (const other of items.slice(items.indexOf(el) + 1)) {
            const b = other.getBoundingClientRect();
            if (r.left < b.right && b.left < r.right && r.top < b.bottom && b.top < r.bottom) {
              issues.push((el.id || el.innerText) + ' overlaps ' + (other.id || other.innerText));
            }
          }
        }
        return issues;
      });
      assert.deepEqual(problems, [], 'width ' + width + ' ' + problems.join(', '));
    }
  };
  await checkWidths();
  await page.click('#btnMachine');
  const popup = await page.locator('#machinePop').boundingBox();
  assert(popup.x >= 0 && popup.x + popup.width <= 320);
  await page.keyboard.press('Escape');
  assert(await page.isHidden('#machinePop'));

  await page.setViewportSize({width: 1280, height: 800});
  await page.click('[data-mode=text]');
  await page.click('#tbGenerate');
  assert(await page.isVisible('#errorNotice'));
  assert(await page.locator('#editorText').evaluate(el => el === document.activeElement));
  await page.fill('#editorText', '手写排版 ABC');
  await page.click('#tbSample');
  assert(await page.isVisible('#pdfSourceBlock'));
  assert(await page.isHidden('#errorNotice'));
  await page.setInputFiles('#pdfFile', { name: '旧文档.doc', mimeType: 'application/msword', buffer: Buffer.from('test') });
  await page.click('#tbGenerate');
  assert(await page.isVisible('#errorNotice'));
  assert(await page.isHidden('#cpMain'));

  await page.click('#tbSample');
  await page.click('#themeToggle');
  await page.click('#previewCollapse');
  await page.click('[data-view=device]');
  assert(await page.isHidden('#previewRestore'));
  await page.click('#tbGenerate');
  await page.waitForSelector('#paperStage', {timeout: 60000});
  await page.waitForSelector('#editToggle');
  assert(await page.isVisible('#pageActions a[download]'));
  assert(await page.isHidden('#previewRestore'));
  assert(await page.isEnabled('#tbGenerate'));
  const paper = page.locator('#paperStage');
  const before = await paper.boundingBox();
  assert(before.height > 420);
  const output = await page.inputValue('#contentScalePct');
  await page.click('#vzoomIn');
  assert((await paper.boundingBox()).height > before.height);
  assert.equal(await page.inputValue('#contentScalePct'), output);
  await page.click('#vzoomReset');
  await page.click('#editToggle');
  await page.click('#elemSelectAll');
  assert(await page.isVisible('#elemGroupBox'));
  await page.click('#elemClearSel');
  await page.click('#statsToggle');
  assert(await page.isHidden('#elemPanel'));
  assert(await page.isVisible('#statgrid'));
  await page.click('#statsToggle');
  await page.click('[data-view=html]');
  const replay = page.frameLocator('#viewbox iframe');
  await replay.locator('#clock').filter({hasText: '/'}).waitFor();
  const frame = await page.locator('#viewbox iframe').boundingBox();
  const panel = await page.locator('#results').boundingBox();
  assert(frame.height > 400 && frame.y + frame.height <= panel.y + panel.height + 1);
  assert(await page.isVisible('#pageTabs'));
  for (const width of [1280, 941, 390]) {
    await page.setViewportSize({ width, height: 800 });
    if (width === 390) await page.locator('#results').evaluate(el => el.scrollIntoView());
    await replay.locator('#cv').evaluate(() => new Promise(resolve =>
      requestAnimationFrame(() => requestAnimationFrame(() => resolve()))
    ));
    const clock = await replay.locator('#clock').boundingBox();
    const pad = await page.locator('#floatPad').boundingBox();
    assert(clock.x + clock.width <= pad.x || clock.y + clock.height <= pad.y, 'covered replay clock at ' + width);
  }
  await page.click('[data-view=paper]');
  await checkWidths();

  await page.setViewportSize({width: 390, height: 844});
  await page.click('#viewSeg [data-view=convert]');
  await page.click('[data-mode=text]');
  assert.equal(await page.inputValue('#editorText'), '手写排版 ABC');
  await page.click('#tbGenerate');
  await page.waitForSelector('#editToggle', { state: 'hidden', timeout: 60000 });
  await page.waitForSelector('#paperStage');
  assert(await page.isVisible('#pageActions'));
  const rect = await page.locator('#results').boundingBox();
  assert(rect.y >= 84 && rect.y < 140, 'preview should scroll into view');

  const download = page.locator('#pageActions a[download]').first();
  const oldLink = await download.getAttribute('href');
  const chooser = page.waitForEvent('filechooser');
  await page.click('#tbImport');
  await (await chooser).setFiles({ name: '损坏.pdf', mimeType: 'application/pdf', buffer: Buffer.from('invalid') });
  assert(await page.isVisible('#pdfSourceBlock'));
  await page.click('#tbGenerate');
  await page.waitForSelector('#errorNotice');
  assert.match(await page.innerText('#errorText'), /上次结果/);
  assert.equal(await download.getAttribute('href'), oldLink);
  assert(await page.isEnabled('#tbGenerate'));
  assert.deepEqual(errors, []);
}

async function main() {
  const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL || 'msedge' });
  try {
    const page = await browser.newPage({viewport: {width: 1280, height: 800}});
    await check(page, process.argv[2] || 'http://127.0.0.1:8000/');
    console.log('Web UI checks passed');
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
