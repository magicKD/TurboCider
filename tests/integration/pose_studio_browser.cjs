'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const fsp = require('node:fs/promises');
const path = require('node:path');
const http = require('node:http');
const { chromium } = require(process.env.TURBOCIDER_PLAYWRIGHT || 'playwright-core');

const root = path.resolve(__dirname, '../../assets/mini-apps/pose-studio');
const rig = process.env.TURBOCIDER_POSE_STUDIO_TEST_RIG;
const person = path.resolve(root, '../people-studio/samples/demo-person.webp');
const rigPath = '/pose_studio/assets/pose_studio_makehuman.v2.bin.gz';
const artifacts = process.env.TURBOCIDER_POSE_STUDIO_TEST_ARTIFACTS;
const mime = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css' };

async function setup(t, viewport = { width: 1120, height: 740 }, library = false) {
  let rigRequests = 0;
  const server = http.createServer((request, response) => {
    const url = new URL(request.url, 'http://localhost');
    const leaf = decodeURIComponent(url.pathname === '/' ? '/index.html' : url.pathname);
    const file = leaf === rigPath ? rig : path.resolve(root, '.' + leaf);
    if (leaf === rigPath) rigRequests++;
    if (!file || (leaf !== rigPath && !file.startsWith(root + path.sep)) || !fs.existsSync(file)) {
      response.writeHead(404).end();
      return;
    }
    response.writeHead(200, {
      'Content-Type': mime[path.extname(file)] || 'application/octet-stream',
      'Content-Security-Policy': "default-src 'none'; script-src 'self'; worker-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; connect-src 'self'"
    });
    fs.createReadStream(file).pipe(response);
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => server.close());
  const browser = await chromium.launch({
    executablePath: process.env.TURBOCIDER_TEST_CHROME,
    args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']
  });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport, colorScheme: 'light' });
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.addInitScript(library => {
    const calls = [], imports = [], saves = [], plans = [];
    const assets = { mannequin: {phase: 'missing', total: 37857679, bytes: 0}, adapter: {phase: 'missing', total: 159436400, bytes: 0} };
    const reported = 'manifest.org.turbocider.pose-studio-v3@3.0.0';
    if (localStorage.getItem('rig-installed')) assets.mannequin.phase = 'ready';
    if (localStorage.getItem('v3-installed')) assets.adapter.phase = 'ready';
    window.TurboCiderStorage = { theme: localStorage.getItem('storage:theme') };
    const libraryImage = { id: 'material-person', name: '生成的角色', url: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+rX2sAAAAASUVORK5CYII=', width: 1, height: 1 };
    window.testHost = { calls, imports, saves, plans, cancelLibrary: false };
    document.addEventListener('DOMContentLoaded', () => { document.documentElement.dataset.tcWeb = 'true'; });
    async function picture(blob) {
      const bmp = await createImageBitmap(blob);
      const canvas = document.createElement('canvas');
      canvas.width = bmp.width; canvas.height = bmp.height;
      const g = canvas.getContext('2d'); g.drawImage(bmp, 0, 0);
      const {data} = g.getImageData(0, 0, bmp.width, bmp.height);
      const corner = [...data.slice(0, 4)];
      let pixels = 0, guides = 0;
      for (let i=0; i<data.length; i+=4) {
        if (data[i+3] > 1 && data[i]+data[i+1]+data[i+2] < 735) pixels++;
        if (data[i] > 200 && data[i+1] > 90 && data[i+1] < 200 && data[i+2] < 50) guides++;
      }
      const digest = [...new Uint8Array(await crypto.subtle.digest('SHA-256', await blob.arrayBuffer()))];
      return {width: bmp.width, height: bmp.height, digest: digest.join(','), corner, pixels, guides};
    }
    window.TurboCider = {
      call: async (method, payload = {}) => {
        calls.push({method,payload});
        if (method === 'pose.assets.status') return { assets: structuredClone(assets), canManage: true, adapterID: reported };
        if (method === 'pose.assets.download') {
          const item = assets[payload.asset];
          item.phase = 'downloading';
          setTimeout(() => {
            if (item.phase !== 'downloading') return;
            item.phase = 'ready'; item.bytes = item.total;
            localStorage.setItem(payload.asset === 'mannequin' ? 'rig-installed' : 'v3-installed', '1');
          }, 160);
          return true;
        }
        if (method === 'pose.assets.cancel') { assets[payload.asset].phase = 'missing'; return true; }
        if (method === 'models.list') return [{ id: 'qwen-image-2.1-turbo', installed: true }];
        if (method === 'adapters.list') return assets.adapter.phase === 'ready' ? [{ id: reported, strength: 1 }] : [];
        throw new Error(method);
      },
      storage: {
        get: async key => localStorage.getItem('storage:' + key),
        set: async (key,value) => { localStorage.setItem('storage:' + key,value); }
      },
      media: {
        ...(library ? { async pickFromLibrary() { return testHost.cancelLibrary ? [] : [libraryImage]; } } : {}),
        async import(blob,name) {
          const result = { id: crypto.randomUUID(), name, url: URL.createObjectURL(blob), ...(await picture(blob)) };
          imports.push(result);
          return result;
        },
        async get(id) {
          if (library && id === libraryImage.id) return libraryImage;
          throw new Error('No mock history media');
        },
        async saveBlob(blob,name) {
          saves.push(name.endsWith('.json') ? {name, text: await blob.text()} : {name,...(await picture(blob))});
          return true;
        },
        async save() { return true; }
      },
      createRequestID: () => crypto.randomUUID(),
      workflow: { async plan(value) { plans.push(value); return {id:'plan'}; } },
      jobs: {
        async list() { return []; },
        async submit() { return [{id:'job-' + plans.length,state:'running',completed:1,total:8}]; },
        async *watch(id) {
          const {width, height} = plans.at(-1).shots[0];
          const resized = width === 1024 && height === 768 ? {renderWidth:896,renderHeight:672} : {};
          yield {id,state:'succeeded',output:{...imports.at(-1),width,height},completed:8,total:8,...resized};
        }
      }
    };
  }, library);
  await page.goto('http://127.0.0.1:' + server.address().port);
  await page.waitForFunction(() => !document.querySelector('#rig-action').disabled);
  return {page, errors, requests: () => rigRequests};
}

async function changed(page, element, value) {
  await page.locator(element).evaluate((input, next) => {
    input.value = next;
    input.dispatchEvent(new Event('input', {bubbles: true}));
    input.dispatchEvent(new Event('change', {bubbles: true}));
  }, String(value));
}

async function savePNG(page) {
  const count = await page.evaluate(() => testHost.saves.length);
  await page.locator('#export-png').click();
  await page.waitForFunction(n => testHost.saves.length > n, count);
  return page.evaluate(() => testHost.saves.at(-1));
}

async function screenshot(page, name) {
  if (!artifacts) return;
  await fsp.mkdir(artifacts, {recursive: true});
  await page.screenshot({path: path.join(artifacts, name + '.png')});
}

async function dragJoint(page) {
  const elbow = await page.locator('#rig-canvas').evaluate(source => {
    const canvas = document.createElement('canvas');
    const { width, height } = source;
    canvas.width = width; canvas.height = height;
    const context = canvas.getContext('2d');
    context.drawImage(source, 0, 0);
    const { data } = context.getImageData(0, 0, width, height);
    let nearest = null;
    for (let y = Math.floor(height * .35); y < height * .58; y++) {
      for (let x = Math.floor(width * .40); x < width * .48; x++) {
        const index = (y * width + x) * 4;
        if (data[index] > 200 && data[index + 1] > 95 && data[index + 1] < 205 && data[index + 2] < 85) {
          const distance = Math.hypot(x / width - .455, y / height - .433);
          if (!nearest || distance < nearest.distance) nearest = { x: x / width, y: y / height, distance };
        }
      }
    }
    return nearest;
  });
  assert.ok(elbow, 'find the rendered IK elbow marker');
  const box = await page.locator('#rig-canvas').boundingBox();
  const x = box.x + elbow.x * box.width, y = box.y + elbow.y * box.height;
  await page.mouse.move(x, y);
  await page.mouse.down();
  const before = await page.locator('#rig-canvas').evaluate(canvas => canvas.toDataURL());
  await page.mouse.move(x - 62, y - 48, {steps: 14});
  assert.notEqual(await page.locator('#rig-canvas').evaluate(canvas => canvas.toDataURL()), before,
    'the viewport must update during an active pointer drag');
  await page.mouse.up();
}

test('first open offers a separate asset download without requesting any weight', { timeout: 15_000 }, async t => {
  const {page, errors, requests} = await setup(t);
  assert.equal(requests(), 0);
  assert.equal(await page.locator('#export-png').isDisabled(), true);
  assert.match(await page.locator('#rig-action').textContent(), /36 MiB/);
  assert.equal(await page.evaluate(() => testHost.calls.filter(c => c.method === 'pose.assets.download').length), 0);
  assert.deepEqual(errors, []);
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
  await screenshot(page, 'pose-studio-empty');
  await page.locator('#appearance').selectOption('dark');
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
  await page.reload();
  assert.equal(await page.locator('#appearance').inputValue(), 'dark');
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
  await page.locator('#appearance').selectOption('system');
  await page.emulateMedia({colorScheme:'dark'});
  await page.waitForFunction(() => document.documentElement.dataset.theme === 'dark');
  await page.locator('#appearance').selectOption('light');
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
});

test('Pose Studio reuses a library result alongside local uploads', { timeout: 15_000 }, async t => {
  const { page, errors } = await setup(t, undefined, true);
  await page.locator('#tab-generate').click();
  const pick = page.locator('#pick-character-library');
  await pick.click();
  await page.locator('#character-label').getByText('生成的角色', { exact: true }).waitFor();
  assert.equal(await page.evaluate(() => localStorage.getItem('storage:character.v1')), 'material-person');
  await page.evaluate(() => { testHost.cancelLibrary = true; });
  await pick.click();
  assert.equal(await page.locator('#character-label').textContent(), '生成的角色');
  await page.reload();
  await page.locator('#tab-generate').click();
  await page.locator('#character-label').getByText('生成的角色', { exact: true }).waitFor();
  await page.locator('#character-file').setInputFiles(person);
  await page.locator('#character-label').getByText(path.basename(person), { exact: true }).waitFor();
  assert.deepEqual(errors, []);
});

test('real rig, joint editing, camera, PNG and V3 shot through the visible mini-app',
  { timeout: 90_000, skip: !rig }, async t => {
    const {page, errors, requests} = await setup(t);
    await page.locator('#rig-action').click();
    await page.waitForFunction(() => document.querySelector('#view').dataset.ready === 'true', null, {timeout: 25_000});
    assert.equal(requests(), 1);
    await screenshot(page, 'pose-studio-editor');

    await page.locator('#tab-camera').click();
    await page.locator('#resolution').selectOption('512');
    const start = await savePNG(page);
    assert.deepEqual([start.width, start.height, start.corner], [512,512,[255,255,255,255]]);
    assert.ok(start.pixels > 3000 && start.pixels < 200000, 'mannequin must occupy a useful part of the capture');
    assert.equal(start.guides, 0);

    const box = await page.locator('#rig-canvas').boundingBox();
    await page.mouse.move(box.x + box.width * .50, box.y + box.height * .41);
    await page.mouse.down({button:'right'});
    await page.mouse.move(box.x + box.width * .68, box.y + box.height * .45, {steps: 12});
    await page.mouse.up({button:'right'});
    await page.waitForTimeout(350);
    assert.equal((await savePNG(page)).digest, start.digest, 'Orbiting the preview should preserve the output camera');
    await page.locator('#align-camera').click();
    assert.notEqual((await savePNG(page)).digest, start.digest, 'Aligning must adopt the current view');
    await page.locator('[data-yaw="0"]').click();

    await page.locator('#tab-body').click();
    const neutral = await savePNG(page);
    await dragJoint(page);
    assert.notEqual((await savePNG(page)).digest, neutral.digest, 'IK pointer drag must change the captured pose');
    await page.locator('#undo').click();
    assert.equal((await savePNG(page)).digest, neutral.digest, 'undo restores the pose after a pointer drag');
    assert.equal(await page.locator('#joint option[value="thigh_l"]').textContent(), '左大腿');
    await page.locator('[data-pose="seat"]').click();
    assert.notEqual((await savePNG(page)).digest, neutral.digest, 'a seated preset must bend the leg joints');
    await page.locator('#undo').click();
    assert.equal((await savePNG(page)).digest, neutral.digest);
    await page.locator('#joint').selectOption('upperarm_r');
    await changed(page, '#joint-fields-z', 50);
    assert.notEqual((await savePNG(page)).digest, neutral.digest, 'FK joint must change the capture');
    await page.locator('#undo').click();
    assert.equal((await savePNG(page)).digest, neutral.digest);
    await page.locator('#redo').click();
    assert.notEqual((await savePNG(page)).digest, neutral.digest);
    await page.locator('[data-pose="wave"]').click();
    await changed(page, '#shape-fields-weight', 79);
    await page.waitForFunction(() => !document.querySelector('#export-png').disabled);
    assert.notEqual((await savePNG(page)).digest, neutral.digest);
    await page.locator('#tab-camera').click();
    await page.locator('#aspect').selectOption('2:3');
    await page.locator('#transparent').check();
    await page.locator('#fit-camera').click();
    const transparent = await savePNG(page);
    assert.deepEqual([transparent.width, transparent.height, transparent.corner[3]], [341,512,0]);
    assert.ok(transparent.pixels > 3000 && transparent.guides === 0);
    await page.locator('#capture-preview').click();
    await page.waitForFunction(() => document.querySelector('#preview-image').naturalWidth === 341);
    await screenshot(page, 'pose-studio-capture');
    await page.locator('#capture-preview').click();

    await page.locator('#save-project').click();
    await page.waitForFunction(() => testHost.saves.at(-1).name.endsWith('.json'));
    const project = await page.evaluate(() => testHost.saves.at(-1));
    await page.reload();
    await page.waitForFunction(() => document.querySelector('#view').dataset.ready === 'true');
    assert.equal((await savePNG(page)).digest, transparent.digest, 'Draft must survive a document reload');
    await page.locator('#project-file').setInputFiles({name:'test.json',mimeType:'application/json',buffer:Buffer.from(project.text)});
    await page.waitForFunction(() => document.querySelector('#status').textContent.includes('已打开'));
    assert.equal((await savePNG(page)).digest, transparent.digest, 'Opening our project must preserve framing and body');

    await page.locator('[data-pose="seat"]').click();
    await page.locator('#tab-camera').click();
    await page.locator('[data-yaw="45"]').click();
    await page.locator('#tab-generate').click();
    await page.locator('#character-file').setInputFiles(person);
    assert.equal(await page.locator('#generate').isDisabled(), true);
    await page.locator('#adapter-action').click();
    await page.waitForFunction(() => !document.querySelector('#generate').disabled);
    assert.equal(await page.locator('[data-generation-size="square"]').getAttribute('aria-pressed'), 'true');
    await page.locator('#capture-preview').click();
    for (const [name, width, height] of [['square', 512, 512], ['landscape', 768, 384], ['portrait', 384, 768]]) {
      await page.locator(`[data-generation-size="${name}"]`).click();
      await page.locator('#fit-generation').click();
      await page.waitForFunction(([w, h]) => {
        const img = document.querySelector('#preview-image');
        return img.naturalWidth === w && img.naturalHeight === h;
      }, [width, height]);
      await page.locator('#generate').click();
      await page.waitForFunction(size => document.querySelector('#job-phase').textContent === '生成完成 · ' + size, `${width} × ${height}`);
    }
    await page.locator('[data-generation-size="square"]').click();
    await page.locator('#generation-resolution').selectOption('2');
    await page.waitForFunction(() => document.querySelector('#preview-image').naturalWidth === 543);
    await page.locator('#generate').click();
    await page.waitForFunction(() => document.querySelector('#job-phase').textContent === '生成完成 · 1024 × 1024');
    await page.locator('#generation-resolution').selectOption('custom');
    await changed(page, '#generation-width', 1000);
    assert.equal(await page.locator('#generate').isDisabled(), true);
    assert.equal(await page.locator('#generation-size-error').isVisible(), true);
    await changed(page, '#generation-width', 2048);
    assert.equal(await page.locator('#generate').isDisabled(), true, 'enforce area in addition to edge lengths');
    await changed(page, '#generation-width', 1024);
    await changed(page, '#generation-height', 768);
    assert.equal(await page.locator('#generation-size-error').isVisible(), false);
    await page.locator('#generate').click();
    await page.waitForFunction(() => document.querySelector('#job-phase').textContent === '生成完成 · 1024 × 768 · 896 × 672 生成后缩放');
    const {calls, plans, imports} = await page.evaluate(() => testHost);
    assert.deepEqual(calls.filter(c => c.method === 'pose.assets.download').map(c => c.payload.asset), ['adapter']);
    const generationSizes = [[512,512], [768,384], [384,768], [1024,1024], [1024,768]];
    assert.deepEqual(plans.map(({shots: [shot]}) => [shot.width, shot.height]), generationSizes);
    for (const [index, {shots: [shot]}] of plans.entries()) {
      const mannequin = imports[index + 1];
      assert.deepEqual(shot.references, [{mediaID:mannequin.id,role:'pose'},{mediaID:imports[0].id,role:'person'}]);
      assert.deepEqual(shot.adapters, [{id:'manifest.org.turbocider.pose-studio-v3@3.0.0',strength:1}]);
      const sizes = [...generationSizes.slice(0, 3), [543,543], [627,470]];
      assert.deepEqual([mannequin.width,mannequin.height,mannequin.corner[3],mannequin.guides], [...sizes[index],255,0]);
    }
    await screenshot(page, 'pose-studio-generation-portrait');
    const stillPNG = await savePNG(page);
    assert.deepEqual([stillPNG.width, stillPNG.height, stillPNG.corner[3]], [341,512,0], 'generation size does not change PNG export settings');
    await page.waitForFunction(() => JSON.parse(localStorage.getItem('storage:scene.v1')).generationCustom?.height === 768);
    await page.reload();
    await page.waitForFunction(() => document.querySelector('#view').dataset.ready === 'true');
    await page.locator('#tab-generate').click();
    assert.equal(await page.locator('#generation-resolution').inputValue(), 'custom');
    assert.equal(await page.locator('#generation-width').inputValue(), '1024');
    assert.equal(await page.locator('#generation-height').inputValue(), '768');
    await page.locator('#tab-camera').click();
    await page.locator('#aspect').selectOption('3:2');
    await page.locator('#resolution').selectOption('2048');
    await page.locator('#fit-camera').click();
    const full = await savePNG(page);
    assert.deepEqual([full.width, full.height, full.corner[3], full.guides], [2048,1365,0,0]);
    assert.ok(full.pixels > 20_000);
    await page.setViewportSize({width: 740, height: 635});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
    await screenshot(page, 'pose-studio-compact');
    await page.locator('#appearance').selectOption('dark');
    await screenshot(page, 'pose-studio-dark');
    assert.deepEqual(errors, []);
  });
