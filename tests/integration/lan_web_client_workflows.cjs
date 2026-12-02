'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { after, before, test } = require('node:test');
const { chromium } = require(process.env.TURBOCIDER_PLAYWRIGHT || 'playwright-core');

const origin = 'http://turbocider.test';
const assets = path.resolve(__dirname, '../../assets/web-studio');
const sample = path.resolve(__dirname, '../../assets/mini-apps/people-studio/samples/anime.png');
const own = { id: 'own', name: '我的图片', kind: 'image', width: 96, height: 96, url: '/fixture.png' };
const host = { ...own, id: 'host', name: 'Mac 结果' };
const job = { id: 'job', operation: 'image.edit', state: 'succeeded', label: '网页任务', created: 1 };
const catalog = {
  models: [{ id: 'qwen-image-2.1', name: 'Qwen Image 2.1', kind: 'image', operations: ['image.generate', 'image.edit'],
    width: 512, height: 512, steps: 8, variants: [], installations: [{ id: 'turbo', name: 'Turbo', turbo: true, steps: 8, loras: [] }] }],
  preferred: 'qwen-image-2.1', templates: [], ane: [], tinyVAE: []
};

let browser;
before(async () => { browser = await chromium.launch({ executablePath: process.env.TURBOCIDER_CHROME }); });
after(async () => { await browser?.close(); });

async function workspace(t, hash, { beforeReuse, beforeMacResults, failMacResults, uploads = [own],
  additionalCatalog = catalog, readCatalog, catalogUnavailable, readLibrary, readJobs, reuse, prepare, hostCommand,
  readSession, readDevice, readApps, uploadMedia, requestModel, removeUpload, submit, submitResult, context } = {}) {
  const page = context ? await context.newPage() : await browser.newPage({ viewport: { width: 1280, height: 900 } });
  t.after(() => page.close());
  page.setDefaultTimeout(3500);
  await page.route(origin + '/**', async route => {
    const url = new URL(route.request().url());
    switch (url.pathname) {
      case '/api/session':
        return route.fulfill({ json: readSession?.() ?? { state: 'ready', workspace: 'client-workflows', canManage: true } });
      case '/api/apps': return route.fulfill({ json: await readApps?.() ?? [] });
      case '/api/studio/catalog':
        return route.fulfill(catalogUnavailable?.() ? { status: 503, json: { error: '模型目录暂不可读取' } }
          : { json: await readCatalog?.() ?? additionalCatalog });
      case '/api/studio/jobs':
        return route.fulfill({ json: readJobs?.(url) ?? { items: [job], busy: false, queued: 0 } });
      case '/api/studio/device': return route.fulfill(await readDevice?.() ?? { json: { cacheDays: 7, download: false } });
      case '/api/studio/upload': return route.fulfill({ json: await uploadMedia(route.request()) });
      case '/api/studio/model-request':
        return route.fulfill({ json: await requestModel(route.request().postDataJSON()) });
      case '/api/studio/remove-upload':
        await removeUpload(route.request().postDataJSON()); return route.fulfill({ json: true });
      case '/api/studio/submit': {
        const payload = route.request().postDataJSON();
        submit?.(payload);
        const created = submitResult ? await submitResult(payload) : [{ ...job, state: 'queued' }];
        return route.fulfill({ json: created, status: 201 });
      }
      case '/api/studio/host':
        await hostCommand?.(route.request().postDataJSON());
        return route.fulfill({ json: true });
      case '/api/studio/prepare':
        return route.fulfill({ json: await prepare(route.request().postDataJSON()) });
      case '/api/studio/library':
        if (readLibrary) return route.fulfill({ json: readLibrary(url) });
        if (url.searchParams.get('scope') !== 'host') return route.fulfill({ json: { uploads, outputs: [] } });
        if (failMacResults) return route.fulfill({ status: 503, json: { error: 'Mac 结果暂不可用' } });
        await beforeMacResults?.();
        return route.fulfill({ json: { uploads: [], outputs: [{ ...job, label: 'Mac 样例', output: host }] } });
      case '/api/studio/reuse':
        await beforeReuse?.();
        return route.fulfill({ json: reuse ?? { installation: 'turbo', operation: 'image.edit',
          prompt: '历史任务提示词', media: [own.id], referenceAssets: [own], width: 512, height: 512, steps: 8 } });
      case '/fixture.png': return route.fulfill({ path: sample });
      case '/': return route.fulfill({ path: path.join(assets, 'index.html') });
      default: {
        const files = url.pathname.startsWith('/apps/org.turbocider.people-studio/samples/') ? path.dirname(sample) : assets;
        return route.fulfill({ path: path.join(files, path.basename(url.pathname)) });
      }
    }
  });
  await page.goto(origin + '/#' + hash);
  return page;
}

function button(page, name) { return page.getByRole('button', { name, exact: true }); }
function prompt(page) { return page.getByRole('textbox', { name: '提示词', exact: true }); }

test('Tiny VAE defaults follow the selected workflow unless the browser user overrides them', async t => {
  const model = { ...catalog.models[0], id: 'z-image-turbo', operations: ['image.generate'],
    installations: [{ ...catalog.models[0].installations[0], tinyVAEDefault: true }] };
  const page = await workspace(t, 'create', { additionalCatalog: { ...catalog, models: [model], preferred: model.id } });
  await page.getByText('高级参数', { exact: true }).click();
  const decoder = page.getByRole('checkbox', { name: 'Tiny VAE 解码' });
  const preview = page.getByRole('checkbox', { name: '实时采样预览' });
  const tier = page.getByRole('combobox', { name: '公共流式内存档位' });
  assert.equal(await decoder.isChecked() && await preview.isChecked(), true);
  await tier.selectOption('tier12');
  assert.equal(await decoder.isChecked() || await preview.isChecked(), false);
  await tier.selectOption('off');
  assert.equal(await decoder.isChecked() && await preview.isChecked(), true);
  await decoder.uncheck();
  await prompt(page).fill('清晨的山间湖泊');
  const submitted = page.waitForRequest(request => request.url().endsWith('/api/studio/submit'));
  await button(page, '开始生成 ↗').click();
  const payload = (await submitted).postDataJSON();
  assert.equal(payload.tinyDecoder, false);
  assert.equal('tinyPreview' in payload, false);
});

test('the Turbo composer offers a 1024 square canvas for streamed Tiny VAE output', async t => {
  const model = { ...catalog.models[0], installations: [{ ...catalog.models[0].installations[0],
    convrot: true, residency: 'streamed', tinyVAEDefault: true }] };
  const page = await workspace(t, 'create', { additionalCatalog: { ...catalog, models: [model] } });
  const large = button(page, '1024 × 1024');
  await large.waitFor();
  await page.getByText('高级参数', { exact: true }).click();
  const decoder = page.getByRole('checkbox', { name: 'Tiny VAE 解码' });
  await decoder.uncheck();
  assert.equal(await large.isDisabled(), true);
  await decoder.check();
  await large.click();
  await prompt(page).fill('清晨的山间湖泊');
  const submitted = page.waitForRequest(request => request.url().endsWith('/api/studio/submit'));
  await button(page, '开始生成 ↗').click();
  const payload = (await submitted).postDataJSON();
  assert.deepEqual([payload.width, payload.height, payload.tinyDecoder], [1024, 1024, true]);
});

test('the Turbo edit reference default follows residency and preserves explicit encoding', async t => {
  const page = await workspace(t, 'create');
  await button(page, '修图').click();
  await page.getByText('高级参数', { exact: true }).click();
  const load = page.getByRole('combobox', { name: '权重加载方式' });
  const encode = page.getByRole('combobox', { name: '参考图编码' });
  assert.equal(await encode.inputValue(), 'budget');
  await load.selectOption('resident');
  assert.equal(await encode.inputValue(), 'standard');
  await load.selectOption('streamed');
  assert.equal(await encode.inputValue(), 'budget');
  await encode.selectOption('standard');
  await load.selectOption('component_staged');
  assert.equal(await encode.inputValue(), 'standard');
});

test('Z-Image ConvRot hides unsupported public tiers and advertises automatic native budgets', async t => {
  const model = { ...catalog.models[0], id: 'z-image-turbo', operations: ['image.generate'],
    installations: [{ ...catalog.models[0].installations[0],
      tinyVAEDefault: true, publicStreaming: false, zImageBudgets: [0, 6, 8] }] };
  const page = await workspace(t, 'create', { additionalCatalog: { ...catalog, models: [model], preferred: model.id } });
  await page.getByText('高级参数', { exact: true }).click();
  await page.getByText('当前模型安装不支持公共流式内存档位。').waitFor();
  assert.equal(await page.getByRole('combobox', { name: '公共流式内存档位' }).count(), 0);
  const budgets = page.getByRole('combobox', { name: 'Z-Image 流式预算' });
  assert.equal(await budgets.inputValue(), '0');
  assert.deepEqual(await budgets.locator('option').allTextContents(), ['自动', '6 GiB', '8 GiB']);
  assert.equal(await page.getByRole('checkbox', { name: 'Tiny VAE 解码' }).isChecked(), true);
});

test('an empty calibration catalog explains why public tiers are unavailable', async t => {
  const unavailable = '当前版本没有可选的公共校准内存档位。';
  const model = { ...catalog.models[0], id: 'z-image-turbo', operations: ['image.generate'],
    installations: [{ ...catalog.models[0].installations[0],
      publicStreaming: false, publicStreamingMessage: unavailable }] };
  const page = await workspace(t, 'create', { additionalCatalog: { ...catalog, models: [model], preferred: model.id } });
  await page.getByText('高级参数', { exact: true }).click();
  await page.getByText(unavailable, { exact: true }).waitFor();
  assert.equal(await page.getByRole('combobox', { name: '公共流式内存档位' }).count(), 0);
});

test('FLUX single-image modification submits GPU block streaming and strength', async t => {
  const model = { ...catalog.models[0], id: 'flux2-klein-4b', name: 'FLUX.2 Klein 4B',
    operations: ['image.generate', 'image.transform'], installations: [{ id: 'flux', name: 'BF16',
      residency: 'streamed', publicStreaming: true, loras: [] }] };
  const page = await workspace(t, 'create', { additionalCatalog: { ...catalog, models: [model], preferred: model.id } });
  await button(page, '修图').click();
  await button(page, '从素材库选').click();
  await button(page.getByRole('dialog'), '查看 ' + own.name).click();
  await page.getByText('高级参数', { exact: true }).click();
  const load = page.getByRole('combobox', { name: '权重加载方式' });
  assert.equal(await load.locator('option:checked').textContent(), '模型默认 · 分块流式加载');
  await load.selectOption('streamed');
  assert.equal(await page.getByRole('combobox', { name: '公共流式内存档位' }).count(), 0);
  await page.getByText('当前工作流不支持公共校准内存档位。请使用上方的权重加载方式。').waitFor();
  await page.getByRole('spinbutton', { name: '输入强度' }).fill('1');
  await prompt(page).fill('保留构图，改为清晨光线');
  const reply = page.waitForRequest(request => request.url().endsWith('/api/studio/submit'));
  await button(page, '开始生成 ↗').click();
  const payload = (await reply).postDataJSON();
  assert.deepEqual([payload.operation, payload.residency, Number(payload.strength), payload.media],
    ['image.transform', 'streamed', 1, [own.id]]);
});

test('姿势工作室 has its own official entry alongside 人物工作室', async t => {
  const pose = { id: 'org.turbocider.pose-studio', name: '姿势工作室', official: true, description: '3D 姿势工作台',
    url: '/apps/org.turbocider.pose-studio/', permissions: [] };
  const people = { id: 'org.turbocider.people-studio', name: '人物工作室', official: true,
    url: '/apps/org.turbocider.people-studio/', permissions: [] };
  const page = await workspace(t, 'apps', { readApps: () => [pose, people] });
  const card = page.locator(`[data-app-id="${pose.id}"]`);
  await card.getByRole('heading', { name: pose.name, exact: true }).waitFor();
  assert.equal(await card.getByRole('link', { name: '打开 姿势工作室 ↗' }).getAttribute('href'), pose.url);
  assert.equal(await card.getByRole('button', { name: '移除', exact: true }).count(), 0);
  assert.equal(await page.locator('.look-person img').getAttribute('src'), people.url + 'samples/demo-person.webp');
});

test('the gallery, queue and settings work while the model catalog is unavailable', async t => {
  let unavailable = true, catalogRequests = 0, libraryRequests = 0;
  const page = await workspace(t, 'library', {
    catalogUnavailable: () => { catalogRequests++; return unavailable; },
    readLibrary: () => { libraryRequests++; return { uploads: [own], outputs: [] }; }
  });
  const media = button(page, '查看 我的图片');
  const catalogError = page.getByText('模型目录暂不可读取', { exact: true });
  await Promise.race([media.waitFor(), catalogError.waitFor()]);
  assert.deepEqual({ media: await media.isVisible(), libraryRequests, catalogRequests },
    { media: true, libraryRequests: 1, catalogRequests: 0 });

  await page.getByRole('link', { name: '任务', exact: true }).click();
  await page.getByText('网页任务', { exact: true }).waitFor();
  await page.getByRole('link', { name: '设置', exact: true }).click();
  await page.getByRole('heading', { name: '当前连接', exact: true }).waitFor();
  assert.equal(catalogRequests, 0);

  await page.getByRole('link', { name: '素材库', exact: true }).click();
  await media.click();
  await button(page, '用作素材').click();
  await button(page, '继续编辑').click();
  await catalogError.waitFor();
  assert.equal(new URL(page.url()).hash, '#library');
  unavailable = false;
  await button(page, '继续编辑').click();
  await page.locator('#create .ref-name').getByText(own.name, { exact: true }).waitFor();
  assert.equal(catalogRequests, 2);
});

test('reusing a job from the initial queue page loads its model catalog on demand', async t => {
  let catalogRequests = 0;
  const page = await workspace(t, 'jobs', { readCatalog: () => { catalogRequests++; return catalog; } });
  const reuse = button(page, '复用设置');
  await reuse.waitFor();
  assert.equal(catalogRequests, 0);
  await reuse.click();
  await page.locator('#create .ref-name').getByText(own.name, { exact: true }).waitFor();
  assert.equal(await prompt(page).inputValue(), '历史任务提示词');
  assert.equal(catalogRequests, 1);
});

test('Mac results are visible from the uploads filter and each scope keeps its own filter', async t => {
  const page = await workspace(t, 'library');
  await button(page, '已上传').click();
  await button(page, '查看 Mac 结果').click();
  await button(page, '返回我的素材').waitFor();
  assert.equal(await button(page, '全部').getAttribute('aria-pressed'), 'true');
  await button(page, '查看 Mac 样例').waitFor();
  await button(page, '图片').click();
  await button(page, '返回我的素材').click();
  await button(page, '查看 Mac 结果').waitFor();
  assert.equal(await button(page, '已上传').getAttribute('aria-pressed'), 'true');
  await button(page, '查看 Mac 结果').click();
  await button(page, '返回我的素材').waitFor();
  assert.equal(await button(page, '图片').getAttribute('aria-pressed'), 'true');
});

test('failure to load Mac results leaves the current library filters usable', async t => {
  const page = await workspace(t, 'library', { failMacResults: true });
  await button(page, '已上传').click();
  await button(page, '查看 Mac 结果').click();
  await page.getByText('Mac 结果暂不可用').waitFor();
  await button(page, '图片').click();
  assert.equal(await button(page, '图片').getAttribute('aria-pressed'), 'true');
  await button(page, '查看 我的图片').waitFor();
});

test('the most recent scope choice survives a delayed response from an earlier switch', async t => {
  let finishFirst;
  let macRequests = 0;
  const pending = new Promise(resolve => { finishFirst = resolve; });
  const page = await workspace(t, 'library', { beforeMacResults: () => ++macRequests === 1 ? pending : undefined });
  const sent = page.waitForRequest(request => new URL(request.url()).searchParams.get('scope') === 'host');
  await button(page, '查看 Mac 结果').click();
  const first = await sent;
  try {
    await button(page, '图片').click();
    await button(page, '查看 Mac 结果').click();
    await button(page, '返回我的素材').click();
    await button(page, '查看 Mac 结果').waitFor();
  } finally {
    finishFirst();
  }
  const response = await first.response();
  await response.finished();
  // Let the browser deliver the response to the gallery before inspecting the selected scope.
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await button(page, '查看 Mac 结果').isVisible(), true);
  assert.equal(await button(page, '查看 我的图片').isVisible(), true);
});

test('reusing media in a new draft preserves and restores the current draft after reload', async t => {
  const page = await workspace(t, 'create');
  await prompt(page).fill('要保留的草稿');
  await page.getByRole('spinbutton', { name: '宽度（px）', exact: true }).fill('768');
  await page.getByRole('link', { name: '素材库', exact: true }).click();
  await button(page, '查看 我的图片').click();
  await button(page, '用作素材').click();
  await button(page, '继续编辑').click();
  await button(page, '保留当前草稿并继续').click();
  await page.locator('#create .ref-name').getByText('我的图片', { exact: true }).waitFor();
  await prompt(page).fill('新草稿');
  await page.reload();
  await button(page, '保留的草稿').click();
  await button(page, '要保留的草稿').click();
  assert.equal(await prompt(page).inputValue(), '要保留的草稿');
  assert.equal(await page.getByRole('spinbutton', { name: '宽度（px）', exact: true }).inputValue(), '768');
  await button(page, '保留的草稿').click();
  await button(page, '新草稿').click();
  assert.equal(await prompt(page).inputValue(), '新草稿');
  assert.equal(await page.locator('#create .ref-name').allTextContents().then(items => items.join()), '我的图片');
});

test('a browser quota failure keeps the current draft and allows saving it after storage recovers', async t => {
  const page = await workspace(t, 'create', {
    readDevice: () => ({ status: 401, json: { error: '连接失效' } })
  });
  await prompt(page).fill('已经保存的提示词');
  const quotaExceeded = await page.evaluate(() => {
    let low = 0, high = 6 * 1024 * 1024, hitQuota = false;
    while (high - low > 1) {
      const length = Math.floor((low + high) / 2);
      try {
        localStorage.setItem('qa-quota-filler', 'x'.repeat(length));
        low = length;
      } catch (error) {
        if (error.name !== 'QuotaExceededError') throw error;
        hitQuota = true;
        high = length;
      }
    }
    return hitQuota;
  });
  assert.equal(quotaExceeded, true);
  const latest = '保存失败时保留这份新编辑'.repeat(35);
  await prompt(page).fill(latest);
  const retry = button(page, '重试保存草稿');
  assert.deepEqual({ draftRetained: await prompt(page).inputValue() === latest, saved: await page.evaluate(() =>
    TC.preference('turbocider.drafts.client-workflows/create')?.active?.prompt), retry: await retry.isVisible() },
  { draftRetained: true, saved: '已经保存的提示词', retry: true });
  const unloadAllowed = () => page.evaluate(() => dispatchEvent(new Event('beforeunload', { cancelable: true })));
  assert.equal(await unloadAllowed(), false);
  await page.locator('.rail [data-nav=jobs]').click();
  await page.locator('.rail [data-nav=create]').click();
  assert.equal(await prompt(page).inputValue(), latest);
  assert.equal(await retry.isVisible(), true);
  await page.evaluate(() => TC.api('/api/studio/device').catch(() => {}));
  await button(page, '重试连接').click();
  await retry.waitFor();
  assert.equal(await prompt(page).inputValue(), latest);
  await page.evaluate(() => localStorage.removeItem('qa-quota-filler'));
  await retry.click();
  await retry.waitFor({ state: 'hidden' });
  assert.equal(await unloadAllowed(), true);
  await page.reload();
  assert.equal(await prompt(page).inputValue(), latest);
});

test('retrying a draft save preserves the draft archived while storage was unavailable', async t => {
  const page = await workspace(t, 'create');
  const original = '保留在归档中的提示词';
  await prompt(page).fill(original);
  await page.evaluate(() => {
    window.originalSetItem = Storage.prototype.setItem;
    Storage.prototype.setItem = function (key, value) {
      if (key.startsWith('turbocider.drafts.')) throw new DOMException('fixture write blocked', 'QuotaExceededError');
      return window.originalSetItem.call(this, key, value);
    };
  });
  await page.locator('.rail [data-nav=jobs]').click();
  await button(page, '复用设置').click();
  await button(page, '保留当前草稿并继续').click();
  await button(page, '重试保存草稿').waitFor();
  assert.equal(await prompt(page).inputValue(), '历史任务提示词');
  await button(page, '保留的草稿').click();
  await button(page, original).waitFor();
  await button(page.getByRole('dialog'), '关闭').click();
  await page.evaluate(() => { Storage.prototype.setItem = window.originalSetItem; });
  await button(page, '重试保存草稿').click();
  await page.reload();
  await button(page, '保留的草稿').click();
  await button(page, original).click();
  assert.equal(await prompt(page).inputValue(), original);
});

test('job settings reuse leaves the draft intact on cancel and can explicitly replace it', async t => {
  const page = await workspace(t, 'create');
  let reuseRequests = 0;
  page.on('request', request => {
    if (new URL(request.url()).pathname === '/api/studio/reuse') reuseRequests++;
  });
  await prompt(page).fill('当前草稿');
  const jobs = page.getByRole('link', { name: '任务', exact: true });
  await jobs.click();
  await button(page, '复用设置').click();
  const choice = page.getByRole('dialog');
  await choice.getByRole('button', { name: '关闭' }).click();
  assert.equal(reuseRequests, 0, 'Cancelling reuse must not fetch or import the task settings');
  await page.getByRole('link', { name: '创作', exact: true }).click();
  assert.equal(await prompt(page).inputValue(), '当前草稿');
  await jobs.click();
  await button(page, '复用设置').click();
  await button(page, '替换草稿').click();
  assert.equal(await prompt(page).inputValue(), '历史任务提示词');
  assert.equal(await page.locator('#create .ref-name').allTextContents().then(items => items.join()), '我的图片');
  assert.equal(await button(page, '保留的草稿').count(), 0);
});

test('confirming job reuse commits the draft even if the browser goes back while the request runs', async t => {
  let finishReuse;
  const pending = new Promise(resolve => { finishReuse = resolve; });
  const page = await workspace(t, 'create', { beforeReuse: () => pending });
  await prompt(page).fill('当前草稿');
  await page.getByRole('link', { name: '任务', exact: true }).click();
  await button(page, '复用设置').click();
  const started = page.waitForRequest(request => new URL(request.url()).pathname === '/api/studio/reuse', { timeout: 3500 });
  await button(page, '保留当前草稿并继续').click();
  try {
    await started;
    const dialog = page.getByRole('dialog');
    assert.equal(await button(dialog, '关闭').isEnabled(), false);
    await page.keyboard.press('Escape');
    assert.equal(await dialog.isVisible(), true, 'Escape closed a reuse that was already committed');
    await page.goBack();
    await page.waitForURL(origin + '/#create');
  } finally {
    finishReuse();
  }
  await page.waitForFunction(() => document.querySelector('#create textarea')?.value === '历史任务提示词');
  await button(page, '保留的草稿').click();
  await button(page, '当前草稿').click();
  assert.equal(await prompt(page).inputValue(), '当前草稿');
});

test('only the most recent history reuse can open the same destination draft', async t => {
  const earlier = { ...job, id: 'older', label: '较早选中的任务' };
  const latest = { ...job, id: 'latest', label: '最后选中的任务' };
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  const page = await workspace(t, 'jobs', {
    readJobs: () => ({ items: [earlier, latest], busy: false, queued: 0 })
  });
  await page.route('**/api/studio/reuse', async route => {
    const { id } = route.request().postDataJSON();
    if (id === earlier.id) await pending;
    await route.fulfill({ json: { installation: 'turbo', operation: 'image.generate', prompt: id,
      media: [], referenceAssets: [], width: 512, height: 512, steps: 8 } });
  });
  const requested = page.waitForRequest(request => request.url().endsWith('/api/studio/reuse'));
  await button(page.locator('#job-list li').filter({ hasText: earlier.label }), '复用设置').click();
  const stale = await requested;
  try {
    await button(page.locator('#job-list li').filter({ hasText: latest.label }), '复用设置').click();
    await page.waitForFunction(() => document.querySelector('#create textarea')?.value === 'latest');
  } finally { release(); }
  await (await stale.response()).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  const active = await prompt(page).inputValue();
  await page.reload();
  assert.deepEqual([active, await prompt(page).inputValue()], [latest.id, latest.id]);
});

test('a delayed history reuse cannot replace a draft started while it was loading', async t => {
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  const page = await workspace(t, 'jobs', { beforeReuse: () => pending });
  const requested = page.waitForRequest(request => request.url().endsWith('/api/studio/reuse'));
  await button(page, '复用设置').click();
  const delayed = await requested;
  const latest = '等待期间新写的草稿';
  try {
    await page.locator('.rail [data-nav=create]').click();
    await prompt(page).fill(latest);
  } finally { release(); }
  await (await delayed.response()).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  const active = await prompt(page).inputValue();
  const notified = await page.getByText('草稿已有新改动。请重新选择复用方式。', { exact: true }).isVisible();
  await page.reload();
  assert.deepEqual([active, await prompt(page).inputValue()], [latest, latest]);
  assert.equal(notified, true);

  await page.locator('.rail [data-nav=jobs]').click();
  await button(page, '复用设置').click();
  await button(page, '保留当前草稿并继续').click();
  assert.equal(await prompt(page).inputValue(), '历史任务提示词');
  await button(page, '保留的草稿').click();
  await button(page, latest).click();
  assert.equal(await prompt(page).inputValue(), latest);
});

test('delayed reference preparation follows the original image across a reorder', async t => {
  const second = { ...own, id: 'second', name: '第二张参考图' };
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  const page = await workspace(t, 'create', { uploads: [own, second], prepare: async () => {
    await pending;
    return { ...own, id: 'scaled', name: '缩小后的图片' };
  } });
  await button(page, '修图').click();
  for (const asset of [own, second]) {
    await button(page, '从素材库选').click();
    await button(page.getByRole('dialog'), '查看 ' + asset.name).click();
  }
  const row = page.locator('#create .reference').filter({ hasText: own.name });
  const sent = page.waitForRequest(request => request.url().endsWith('/api/studio/prepare'));
  await row.getByRole('combobox', { name: '处理参考图片尺寸' }).selectOption('automatic');
  try {
    await sent;
    await button(row, '向后移动参考图').click();
  } finally { release(); }
  await page.getByText('缩小后的图片', { exact: true }).waitFor();
  assert.deepEqual(await page.locator('#create .ref-name').allTextContents(), [second.name, '缩小后的图片']);
});

test('a removed and added reference ignores preparation started for the previous selection', async t => {
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  const page = await workspace(t, 'create', { prepare: async () => {
    await pending;
    return { ...own, id: 'scaled', name: '迟到的缩放结果' };
  } });
  const add = async () => {
    await button(page, '从素材库选').click();
    await button(page.getByRole('dialog'), '查看 ' + own.name).click();
  };
  await button(page, '修图').click();
  await add();
  const sent = page.waitForRequest(request => request.url().endsWith('/api/studio/prepare'));
  await page.getByRole('combobox', { name: '处理参考图片尺寸' }).selectOption('automatic');
  const request = await sent;
  try {
    await button(page, '移除').click();
    await add();
  } finally { release(); }
  const reply = await request.response();
  await reply.finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.deepEqual(await page.locator('#create .ref-name').allTextContents(), [own.name]);
});

test('reusing a job resolves older references and shows which reference is missing', async t => {
  const old = { ...own, id: 'old', name: '旧素材库中的图片' };
  const page = await workspace(t, 'jobs', { reuse: { installation: 'turbo', operation: 'image.edit',
    prompt: '旧任务', media: [old.id, 'lost'], referenceAssets: [old], missingReferences: ['失效源图片.png'],
    width: 512, height: 512, steps: 8 } });
  await button(page, '复用设置').click();
  await page.waitForURL(origin + '/#create');
  await prompt(page).waitFor();
  assert.deepEqual(await page.locator('#create .ref-name').allTextContents(), [old.name]);
  await page.getByText(/失效源图片\.png/).waitFor();
  await page.reload();
  await page.getByText(/失效源图片\.png/).waitFor();
});

test('using a model-center installation offers to preserve the current draft', async t => {
  const page = await workspace(t, 'create');
  await prompt(page).fill('待续写的草稿');
  await page.getByRole('spinbutton', { name: '宽度（px）', exact: true }).fill('768');
  await page.getByRole('link', { name: '模型', exact: true }).click();
  await page.locator('#models details[data-id="qwen-image-2.1"] summary').click();
  await button(page, '用于创作').click();
  assert.equal(await button(page, '保留当前草稿并继续').isVisible(), true);
  await button(page, '保留当前草稿并继续').click();
  await page.waitForURL(origin + '/#create');
  await button(page, '保留的草稿').click();
  await button(page, '待续写的草稿').click();
  assert.equal(await prompt(page).inputValue(), '待续写的草稿');
  assert.equal(await page.getByRole('spinbutton', { name: '宽度（px）', exact: true }).inputValue(), '768');
});

test('status polling leaves an edited cache retention option and uses a queue summary', async t => {
  const reads = [];
  let submitted;
  const page = await workspace(t, 'settings', { readJobs: url => {
    reads.push(url.searchParams.get('summary'));
    return { items: [], busy: false, queued: 0 };
  }, hostCommand: request => { submitted = request; } });
  const days = page.getByRole('combobox', { name: '张量缓存保留期限' });
  await page.waitForFunction(() => document.querySelector('#settings select')?.value === '7');
  await days.selectOption('30');
  await days.evaluate(input => input.blur());
  await page.evaluate(() => {
    const original = fetch;
    window.receivedFreshDeviceState = false;
    window.fetch = async (...args) => {
      const response = await original(...args);
      if (args[0] === '/api/studio/device') setTimeout(() => { window.receivedFreshDeviceState = true; }, 50);
      return response;
    };
  });
  await page.waitForFunction(() => window.receivedFreshDeviceState);
  assert.equal(await days.inputValue(), '30');
  assert.ok(reads.length > 0 && reads.every(value => value === '1'));
  await button(page, '保存保留期限').click();
  assert.deepEqual(submitted, { action: 'cacheRetention', days: 30 });
});

test('a failed settings read leaves a successful queue status connected', async t => {
  let deviceUnavailable = false;
  const page = await workspace(t, 'settings', {
    readJobs: () => ({ busy: true, queued: 2 }),
    readDevice: () => deviceUnavailable ? { status: 503, json: { error: '设备状态暂不可用' } }
      : { json: { cacheDays: 7, download: false } }
  });
  await page.waitForFunction(() => document.querySelector('#settings select')?.value === '7');
  deviceUnavailable = true;
  const failed = page.waitForResponse(response => response.status() === 503 && response.url().endsWith('/api/studio/device'));
  await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
  await (await failed).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await page.locator('#queue-text').textContent(), '排队 2');
  assert.equal(await page.locator('#queue.is-offline').count(), 0);
});

test('a delayed queue transport failure cannot overwrite a newer successful refresh', async t => {
  const page = await workspace(t, 'jobs');
  await page.locator('#job-list li').first().waitFor();
  let release, reads = 0, unavailable = false;
  const pending = new Promise(resolve => { release = resolve; });
  await page.route('**/api/studio/jobs', async route => {
    if (++reads === 1) {
      await pending;
      return route.abort('failed');
    }
    if (unavailable) return route.abort('failed');
    return route.fulfill({ json: { items: [job], busy: true, queued: 3 } });
  });
  const request = page.waitForRequest(request => request.url().endsWith('/api/studio/jobs'));
  await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
  const stale = await request;
  const failure = page.waitForEvent('requestfailed', { predicate: request => request === stale });
  try {
    await button(page, '刷新').click();
    await page.waitForFunction(() => document.querySelector('#queue-text')?.textContent === '排队 3');
  } finally { release(); }
  await failure;
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await page.locator('#queue-text').textContent(), '排队 3');
  assert.equal(await page.locator('#queue.is-offline').count(), 0);

  unavailable = true;
  await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
  await page.locator('#queue.is-offline').waitFor();
  unavailable = false;
  await button(page, '刷新').click();
  await page.locator('#queue.is-offline').waitFor({ state: 'detached' });
  assert.equal(await page.locator('#queue-text').textContent(), '排队 3');
});

test('a stalled browser queue poll cannot freeze the newly selected Mac queue', async t => {
  const macJob = { ...job, id: 'mac-job', label: 'Mac 队列任务', state: 'queued' };
  let release, hostReads = 0, macQueued = 1;
  const pending = new Promise(resolve => { release = resolve; });
  t.after(release);
  const page = await workspace(t, 'jobs');
  await page.getByText(job.label, { exact: true }).waitFor();
  await page.route(/\/api\/studio\/jobs(?:\?.*)?$/, async route => {
    if (new URL(route.request().url()).searchParams.get('scope') === 'host') {
      hostReads++;
      return route.fulfill({ json: { items: [macJob], busy: true, queued: macQueued } });
    }
    await pending;
    return route.fulfill({ json: { items: [job], busy: true, queued: 9 } });
  });
  const requested = page.waitForRequest(request => request.url().endsWith('/api/studio/jobs'));
  await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
  const stale = await requested;
  const status = page.locator('#queue-text');
  try {
    await button(page, '查看 Mac / API 任务').click();
    await page.getByText(macJob.label, { exact: true }).waitFor();
    assert.equal(await status.textContent(), '排队 1');
    macQueued = 4;
    await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
    await page.waitForFunction(() => document.querySelector('#queue-text')?.textContent === '排队 4', null, { timeout: 2800 })
      .catch(error => { if (error.name !== 'TimeoutError') throw error; });
    assert.deepEqual({ status: await status.textContent(), refreshed: hostReads > 1 }, { status: '排队 4', refreshed: true });
  } finally { release(); }
  await (await stale.response()).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await status.textContent(), '排队 4');
  assert.equal(await page.getByText(job.label, { exact: true }).count(), 0);
});

test('a confirmed task record deletion survives a failed refresh and an older queue reply', async t => {
  const target = { ...job, label: '要删除的任务记录', output: { ...own, id: 'saved-output' } };
  const other = { ...job, id: 'keep-job', label: '保留的任务记录' };
  const original = { items: [target, other], busy: false, queued: 0 };
  let attempts = 0, deleted = false, unavailable = true, reads = 0, release;
  const pending = new Promise(resolve => { release = resolve; });
  t.after(release);
  const page = await workspace(t, 'jobs', {
    readJobs: () => original,
    readLibrary: () => ({ uploads: [], outputs: [target] })
  });
  const removedRow = page.locator('#job-list li').filter({ hasText: target.label });
  const keptRow = page.locator('#job-list li').filter({ hasText: other.label });
  await removedRow.waitFor();
  await page.route(/\/api\/studio\/jobs(?:\?.*)?$/, async route => {
    if (++reads === 1) { await pending; return route.fulfill({ json: original }); }
    if (deleted && unavailable) return route.fulfill({ status: 503, json: { error: '队列暂不可读取' } });
    return route.fulfill({ json: { ...original, items: deleted ? [other] : original.items } });
  });
  await page.route('**/api/studio/delete', route => {
    assert.deepEqual(route.request().postDataJSON(), { id: target.id });
    if (++attempts === 1) return route.fulfill({ status: 503, json: { error: 'Mac 暂时无法删除记录' } });
    deleted = true;
    return route.fulfill({ json: true });
  });
  const previousRead = page.waitForRequest(request => request.url().endsWith('/api/studio/jobs'));
  await button(page, '刷新').click();
  const stale = await previousRead;
  try {
    page.once('dialog', dialog => dialog.accept());
    await button(removedRow, '删除记录').click();
    await page.getByText('Mac 暂时无法删除记录', { exact: true }).waitFor();
    assert.equal(await removedRow.isVisible(), true);

    page.once('dialog', dialog => dialog.accept());
    await button(removedRow, '删除记录').click();
    await page.locator('#queue.is-offline').waitFor();
    assert.deepEqual({ attempts, deleted, target: await removedRow.count(), other: await keptRow.count() },
      { attempts: 2, deleted: true, target: 0, other: 1 });
    await page.getByText('已删除任务记录。', { exact: true }).waitFor();
  } finally { release(); }
  await (await stale.response()).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await removedRow.count(), 0);
  assert.equal(await keptRow.isVisible(), true);

  unavailable = false;
  await button(page, '刷新').click();
  await page.locator('#queue.is-offline').waitFor({ state: 'detached' });
  assert.equal(await removedRow.count(), 0);
  await page.locator('.rail [data-nav=library]').click();
  await button(page, '查看 ' + target.label).waitFor();
});

test('queue polling continues while an earlier settings request is still waiting', async t => {
  let queued = 0, release;
  const pending = new Promise(resolve => { release = resolve; });
  const page = await workspace(t, 'settings', {
    readJobs: () => ({ items: [job], busy: queued > 0, queued })
  });
  await page.waitForFunction(() => document.querySelector('#settings select')?.value === '7');
  await page.route('**/api/studio/device', async route => {
    await pending;
    await route.fulfill({ json: { cacheDays: 7, download: false } });
  });
  const settings = page.waitForRequest(request => request.url().endsWith('/api/studio/device'));
  await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
  await settings;
  try {
    queued = 1;
    await page.locator('.rail [data-nav=jobs]').click();
    await page.waitForFunction(() => document.querySelector('#queue-text')?.textContent === '排队 1');
    queued = 2;
    await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
    await page.waitForFunction(() => document.querySelector('#queue-text')?.textContent === '排队 2', null, { timeout: 1250 });
  } finally { release(); }
});

test('task progress updates keep mounted history rows and keyboard focus', async t => {
  let completed = 1;
  const queued = { ...job, id: 'active', label: '正在运行', state: 'running', completed, total: 10 };
  const history = Array.from({ length: 120 }, (_, index) => ({ ...job, id: 'row-' + index }));
  const page = await workspace(t, 'jobs', { readJobs: () =>
    ({ items: [{ ...queued, completed }, ...history], busy: true, queued: 0 }) });
  await button(page, '复用设置').first().focus();
  await page.evaluate(() => { window.rowsBeforeProgress = [...document.querySelectorAll('#job-list > li')]; });
  completed = 2;
  await page.locator('#job-list progress[value="2"]').waitFor();
  const observed = await page.evaluate(() => ({ mounted: window.rowsBeforeProgress.filter(row => row.isConnected).length,
    focus: document.activeElement.matches('#job-list button') ? document.activeElement.textContent : document.activeElement.tagName }));
  assert.deepEqual(observed, { mounted: 121, focus: '复用设置' });
});

test('cancelling the same web task stays locked across progress and page changes and can recover after failure', async t => {
  let current = { ...job, id: 'cancel-task', operation: 'image.generate', state: 'queued', position: 1 };
  let requestID, release, attempts = 0;
  const pending = new Promise(resolve => { release = resolve; });
  t.after(release);
  const page = await workspace(t, 'create', {
    submitResult: payload => { requestID = payload.requestID; return [current]; },
    readJobs: url => ({ items: [current], busy: true, queued: 0,
      submission: requestID && url.searchParams.get('submission') === requestID ? current : null })
  });
  await page.route('**/api/studio/cancel', async route => {
    assert.deepEqual(route.request().postDataJSON(), { id: current.id });
    if (++attempts === 1) {
      await pending;
      return route.fulfill({ status: 503, json: { error: '暂时无法取消任务' } });
    }
    current = { ...current, state: 'cancelling' };
    return route.fulfill({ json: true });
  });
  const canvas = page.getByRole('region', { name: '预览' });
  await prompt(page).fill('要取消的任务');
  await page.locator('#create button[type=submit]').click();
  const started = page.waitForRequest(request => request.url().endsWith('/api/studio/cancel'));
  await button(canvas, '取消任务').click();
  await started;
  let rowCancel;
  try {
    current = { ...current, state: 'running', phase: 'denoise', position: 0, completed: 1, total: 8 };
    await button(canvas, '查看进度').click();
    const row = page.locator('#job-list li').filter({ hasText: job.label });
    await row.getByText('推理中', { exact: true }).waitFor();
    rowCancel = button(row, '取消');
    const locked = await rowCancel.isDisabled();
    if (!locked) {
      const duplicate = page.waitForResponse(response => response.url().endsWith('/api/studio/cancel'));
      await rowCancel.click();
      await duplicate;
    }
    assert.deepEqual({ locked, attempts }, { locked: true, attempts: 1 });
  } finally { release(); }
  await page.getByText('暂时无法取消任务', { exact: true }).waitFor();
  await rowCancel.click();
  await page.locator('#job-list [data-state=cancelling]').waitFor();
  await page.locator('.rail [data-nav=create]').click();
  await canvas.getByText('正在停止', { exact: true }).first().waitFor();
  assert.equal(await button(canvas, '取消任务').count(), 0);
  assert.equal(attempts, 2);
});

test('an acknowledged cancellation stays locked until a fresh queue read can report the task state', async t => {
  const active = { ...job, id: 'cancel-while-offline', label: '要取消的队列任务', state: 'queued' };
  let attempts = 0, reads = 0, unavailable = true, release;
  const pending = new Promise(resolve => { release = resolve; });
  t.after(release);
  const page = await workspace(t, 'jobs', { readJobs: () => ({ items: [active], busy: true, queued: 1 }) });
  const row = page.locator('#job-list li').filter({ hasText: active.label });
  const cancel = button(row, '取消');
  await cancel.waitFor();
  await page.route('**/api/studio/cancel', route => {
    assert.deepEqual(route.request().postDataJSON(), { id: active.id });
    attempts++;
    return route.fulfill({ json: true });
  });
  await page.route('**/api/studio/jobs', async route => {
    if (++reads === 1) { await pending; return route.fulfill({ json: { items: [active], busy: true, queued: 1 } }); }
    if (unavailable) return route.fulfill({ status: 503, json: { error: '队列暂不可读取' } });
    return route.fulfill({ json: { items: [{ ...active, state: 'cancelled' }], busy: false, queued: 0 } });
  });
  const requested = page.waitForRequest(request => request.url().endsWith('/api/studio/jobs'));
  await button(page, '刷新').click();
  const stale = await requested;
  try {
    await cancel.click();
    await page.locator('#queue.is-offline').waitFor();
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    assert.deepEqual({ attempts, locked: await cancel.isDisabled() }, { attempts: 1, locked: true });
    await page.getByText('已请求取消任务。', { exact: true }).waitFor();
  } finally { release(); }
  await (await stale.response()).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await cancel.isDisabled(), true);
  unavailable = false;
  await button(page, '刷新').click();
  await row.getByText('已取消', { exact: true }).waitFor();
  assert.equal(await cancel.count(), 0);
  assert.equal(attempts, 1);
});

test('the app launcher stays available while the template catalog is offline', async t => {
  const app = { id: 'fixture-app', name: '已安装的工作室', url: '/apps/fixture-app/', description: '', permissions: [] };
  const template = { id: 'outpaint', name: '图片扩展', detail: '扩展边缘' };
  let unavailable = true, appReads = 0, catalogReads = 0;
  const page = await workspace(t, 'apps', {
    readApps: () => { appReads++; return [app]; },
    catalogUnavailable: () => { catalogReads++; return unavailable; },
    additionalCatalog: { ...catalog, templates: [template] }
  });
  const launcher = page.getByRole('heading', { name: app.name, exact: true });
  const error = page.getByText('模型目录暂不可读取', { exact: true });
  await Promise.race([launcher.waitFor(), error.waitFor()]);
  assert.deepEqual({ appReads, available: await launcher.isVisible() }, { appReads: 1, available: true });

  const open = page.getByRole('link', { name: '打开应用 ↗', exact: true });
  const retry = button(page, '重试加载模板');
  await retry.waitFor();
  assert.equal(await open.getAttribute('href'), app.url);
  assert.equal(await page.locator('#template-list').getByText('模型目录暂不可读取', { exact: true }).isVisible(), true);
  assert.equal(await page.locator('#app-admin input[type=file]').getAttribute('accept'), '.tcapp');

  unavailable = false;
  await retry.click();
  await page.getByRole('link', { name: '打开模板 · ' + template.name, exact: true }).waitFor();
  assert.equal(await retry.count(), 0);
  assert.equal(await open.isVisible(), true);
  assert.deepEqual({ appReads, catalogReads }, { appReads: 1, catalogReads: 2 });
});

test('a delayed app list cannot bring back a community app removed on the Mac', async t => {
  const app = { id: 'fixture-app', name: '社区测试应用', url: '/apps/fixture-app/', description: '', permissions: [] };
  let reads = 0, installed = true, release;
  const pending = new Promise(resolve => { release = resolve; });
  const page = await workspace(t, 'apps', {
    async readApps() {
      const snapshot = installed ? [app] : [];
      if (++reads === 2) await pending;
      return snapshot;
    },
    hostCommand(payload) {
      assert.deepEqual(payload, { action: 'uninstallApp', id: app.id });
      installed = false;
    }
  });
  const card = page.getByRole('heading', { name: app.name });
  await card.waitFor();
  await page.locator('.rail [data-nav=jobs]').click();
  const requested = page.waitForRequest(request => request.url().endsWith('/api/apps'));
  await page.locator('.rail [data-nav=apps]').click();
  const stale = await requested;
  try {
    page.once('dialog', dialog => dialog.accept());
    await button(page, '移除').click();
    await card.waitFor({ state: 'detached' });
  } finally { release(); }
  await (await stale.response()).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await card.count(), 0);
});

test('a confirmed app removal survives a list outage and a delayed pre-removal response', async t => {
  const app = { id: 'remove-fixture', name: '要移除的应用', url: '/apps/remove-fixture/', description: '', permissions: [] };
  const other = { ...app, id: 'keep-fixture', name: '保留的应用', url: '/apps/keep-fixture/' };
  let reads = 0, attempts = 0, removed = false, unavailable = true, release;
  const pending = new Promise(resolve => { release = resolve; });
  t.after(release);
  const page = await workspace(t, 'apps', { readApps: () => [app, other] });
  const card = page.locator('#app-list article').filter({ has: page.getByRole('heading', { name: app.name, exact: true }) });
  const kept = page.getByRole('heading', { name: other.name, exact: true });
  await card.waitFor();
  await page.route('**/api/apps', async route => {
    if (++reads === 1) { await pending; return route.fulfill({ json: [app, other] }); }
    return route.fulfill(unavailable ? { status: 503, json: { error: '应用列表暂不可读取' } }
      : { json: [other] });
  });
  await page.route('**/api/studio/host', route => {
    assert.deepEqual(route.request().postDataJSON(), { action: 'uninstallApp', id: app.id });
    if (++attempts === 1) return route.fulfill({ status: 503, json: { error: 'Mac 暂时无法移除应用' } });
    removed = true;
    return route.fulfill({ json: true });
  });
  await page.locator('.rail [data-nav=jobs]').click();
  const requested = page.waitForRequest(request => request.url().endsWith('/api/apps'));
  await page.locator('.rail [data-nav=apps]').click();
  const stale = await requested;
  try {
    page.once('dialog', dialog => dialog.accept());
    await button(card, '移除').click();
    await page.getByText('Mac 暂时无法移除应用', { exact: true }).waitFor();
    assert.equal(await card.isVisible(), true);

    page.once('dialog', dialog => dialog.accept());
    await button(card, '移除').click();
    await page.getByText('应用列表暂不可读取').waitFor();
    assert.deepEqual({ removed, target: await card.count(), other: await kept.isVisible() },
      { removed: true, target: 0, other: true });
    assert.match(await page.locator('#toast').textContent(), /已移除应用。应用列表刷新失败。/);
  } finally { release(); }
  await (await stale.response()).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await card.count(), 0);
  unavailable = false;
  await page.locator('.rail [data-nav=jobs]').click();
  const recovered = page.waitForResponse(response => response.ok() && response.url().endsWith('/api/apps'));
  await page.locator('.rail [data-nav=apps]').click();
  await (await recovered).finished();
  assert.equal(await kept.isVisible(), true);
  assert.equal(await card.count(), 0);
});

test('Web LTX timing shows fixed step and rate with presets and accepts valid custom frames', async t => {
  const ltx = { id: 'ltx-2.5-distilled', name: 'LTX 2.5 Distilled', kind: 'video', operations: ['video.generate'],
    width: 512, height: 512, frames: 121, fps: 24, steps: 11,
    installations: [{ id: 'ltx', name: 'LTX', steps: 11, loras: [] }] };
  const page = await workspace(t, 'create', { additionalCatalog: { ...catalog, models: [ltx], preferred: ltx.id } });
  const fps = page.getByRole('spinbutton', { name: '帧率', exact: true });
  const frames = page.getByRole('spinbutton', { name: '帧数', exact: true });
  await fps.waitFor();
  assert.equal(await fps.isEditable(), false);
  assert.equal(await fps.inputValue(), '24');
  await page.locator('#create .advanced summary').click();
  const steps = page.getByRole('spinbutton', { name: '采样步数', exact: true });
  assert.equal(await steps.isEditable(), false);
  assert.equal(await steps.inputValue(), '11');
  await button(page, '2 秒').click();
  assert.equal(await frames.inputValue(), '49');
  await frames.fill('120');
  assert.equal(await frames.evaluate(input => input.validity.valid), false);
  await frames.fill('369');
  assert.equal(await frames.evaluate(input => input.validity.valid), false);
  await frames.fill('361');
  assert.equal(await frames.evaluate(input => input.validity.valid), true);
  await frames.fill('33');
  assert.equal(await frames.evaluate(input => input.validity.valid), true);
  await page.reload();
  assert.equal(await frames.inputValue(), '33');
});

test('Web task list disables deletion when a subsequent job requires the record', async t => {
  const blocked = { ...job, id: 'prerequisite', label: '前置任务',
    canDelete: false, deleteBlockedReason: '后续任务依赖此记录' };
  const removable = { ...job, id: 'removable', label: '普通任务', canDelete: true };
  const page = await workspace(t, 'jobs', {
    readJobs: () => ({ items: [blocked, removable], busy: true, queued: 1 })
  });
  const rows = page.locator('#job-list > li');
  assert.equal(await button(rows.filter({ hasText: '前置任务' }), '删除记录').isEnabled(), false);
  await rows.filter({ hasText: '前置任务' }).getByText(blocked.deleteBlockedReason, { exact: true }).waitFor();
  assert.equal(await button(rows.filter({ hasText: '普通任务' }), '删除记录').isEnabled(), true);
});

test('reference upload stops before sending later files to a reconnected workspace', async t => {
  let workspaceID = 'upload-workspace-a', expired = false;
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  const uploads = [];
  const page = await workspace(t, 'create', {
    readSession: () => ({ state: 'ready', workspace: workspaceID, canManage: true }),
    readDevice: () => expired ? { status: 401, json: { error: '连接失效' } } : { json: { cacheDays: 7, download: false } },
    uploadMedia: async request => {
      uploads.push([workspaceID, request.headers()['x-turbocider-filename']]);
      if (uploads.length === 1) await pending;
      return { ...own, id: 'uploaded-' + uploads.length };
    }
  });
  await button(page, '修图').click();
  const first = page.waitForRequest(request => request.url().endsWith('/api/studio/upload'));
  await page.locator('#create input[type=file]').setInputFiles(['first.png', 'second.png'].map(name => ({
    name, mimeType: 'image/png', buffer: Buffer.from('isolated fixture')
  })));
  const request = await first;
  try {
    expired = true;
    await page.evaluate(() => TC.api('/api/studio/device').catch(() => {}));
    const reconnect = button(page, '重试连接');
    await reconnect.waitFor();
    workspaceID = 'upload-workspace-b';
    expired = false;
    await reconnect.click();
    await page.waitForFunction(() => TC.getSession()?.workspace === 'upload-workspace-b');
  } finally { release(); }
  const reply = await request.response();
  await reply.finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.deepEqual(uploads, [['upload-workspace-a', 'first.png']]);
});

test('a delayed error from an earlier connection leaves the reconnected workspace usable', async t => {
  let workspaceID = 'delayed-error-a', release, calls = 0;
  const pending = new Promise(resolve => { release = resolve; });
  const page = await workspace(t, 'create', {
    readSession: () => ({ state: 'ready', workspace: workspaceID }),
    async readDevice() {
      if (++calls === 1) await pending;
      return { status: 401, json: { error: '连接失效' } };
    }
  });
  await prompt(page).waitFor();
  const request = page.waitForRequest(request => request.url().endsWith('/api/studio/device'));
  const oldResponse = page.evaluate(() => TC.api('/api/studio/device').catch(error => error.status));
  await request;
  try {
    await page.evaluate(() => TC.api('/api/studio/device').catch(() => {}));
    const reconnect = button(page, '重试连接');
    await reconnect.waitFor();
    workspaceID = 'delayed-error-b';
    await reconnect.click();
    await page.waitForFunction(() => TC.getSession()?.workspace === 'delayed-error-b');
  } finally { release(); }
  assert.equal(await oldResponse, 401);
  assert.equal(await page.evaluate(() => TC.getSession()?.workspace), 'delayed-error-b');
  await prompt(page).fill('已恢复连接的草稿');
});

test('reconnecting the same workspace refreshes the model catalog independently of its earlier request', async t => {
  const oldModel = { ...catalog.models[0], name: '旧连接里的模型' };
  const newModel = { ...catalog.models[0], name: '重连后的模型' };
  let sessions = 0, reads = 0, beginOldRead, releaseOldRead;
  const firstRead = new Promise(resolve => { beginOldRead = resolve; });
  const pending = new Promise(resolve => { releaseOldRead = resolve; });
  t.after(releaseOldRead);
  const page = await workspace(t, 'models', {
    readSession: () => { sessions++; return { state: 'ready', workspace: 'same-model-workspace', canManage: true }; },
    async readCatalog() {
      if (++reads === 1) {
        beginOldRead();
        await pending;
        return { ...catalog, models: [oldModel] };
      }
      return { ...catalog, models: [newModel] };
    }
  });
  await firstRead;
  await page.route('**/api/studio/jobs?summary=1', route => sessions === 1
    ? route.fulfill({ status: 401, json: { error: '连接失效' } })
    : route.fulfill({ json: { busy: false, queued: 0 } }));
  await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
  const reconnect = button(page, '重试连接');
  await reconnect.waitFor();
  const current = page.getByText(newModel.name, { exact: true });
  const old = page.getByText(oldModel.name, { exact: true });
  try {
    await reconnect.click();
    await current.waitFor({ timeout: 1500 }).catch(error => { if (error.name !== 'TimeoutError') throw error; });
    assert.deepEqual({ sessions, reads, current: await current.isVisible() }, { sessions: 2, reads: 2, current: true });
  } catch (error) { releaseOldRead(); throw error; }

  const stale = page.waitForResponse(response => response.url().endsWith('/api/studio/catalog'));
  releaseOldRead();
  await (await stale).finished();
  await page.locator('.rail [data-nav=settings]').click();
  await page.getByRole('heading', { name: '当前连接', exact: true }).waitFor();
  await page.locator('.rail [data-nav=models]').click();
  await current.waitFor();
  assert.equal(reads, 2);
  assert.equal(await old.count(), 0);
});

test('a failed gallery load after reconnect cannot expose the previous workspace media', async t => {
  const previous = { ...own, id: 'previous-workspace-image', name: '之前工作区的图片' };
  const current = { ...own, id: 'current-workspace-image', name: '当前工作区的图片' };
  let workspaceID = 'gallery-session-a', unavailable = true;
  const page = await workspace(t, 'library', {
    uploads: [previous],
    readSession: () => ({ state: 'ready', workspace: workspaceID, canManage: workspaceID === 'gallery-session-a' })
  });
  const oldCard = button(page, '查看 ' + previous.name);
  const oldScope = button(page, '查看 Mac 结果');
  await oldCard.waitFor();
  assert.equal(await oldScope.isVisible(), true);
  await page.route('**/api/studio/jobs?summary=1', route => workspaceID === 'gallery-session-a'
    ? route.fulfill({ status: 401, json: { error: '连接失效' } })
    : route.fulfill({ json: { busy: false, queued: 0 } }));
  await page.route('**/api/studio/library', route => unavailable
    ? route.fulfill({ status: 503, json: { error: '当前素材库暂不可读取' } })
    : route.fulfill({ json: { uploads: [current], outputs: [] } }));

  await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
  const reconnect = button(page, '重试连接');
  await reconnect.waitFor();
  workspaceID = 'gallery-session-b';
  await reconnect.click();
  await page.getByText('当前素材库暂不可读取', { exact: true }).waitFor();
  assert.deepEqual({ oldCard: await oldCard.isVisible(), oldScope: await oldScope.isVisible() },
    { oldCard: false, oldScope: false });

  unavailable = false;
  await page.locator('.rail [data-nav=jobs]').click();
  await page.locator('.rail [data-nav=library]').click();
  await button(page, '查看 ' + current.name).waitFor();
  assert.equal(await oldCard.count(), 0);
  assert.equal(await oldScope.count(), 0);
});

test('library upload stops before sending later files to a reconnected workspace', async t => {
  let workspaceID = 'library-upload-a', release;
  const pending = new Promise(resolve => { release = resolve; });
  const uploads = [];
  const page = await workspace(t, 'library', {
    readSession: () => ({ state: 'ready', workspace: workspaceID }),
    readDevice: () => ({ status: 401, json: { error: '连接失效' } }),
    async uploadMedia(request) {
      uploads.push([workspaceID, request.headers()['x-turbocider-filename']]);
      if (uploads.length === 1) await pending;
      return { ...own, id: 'library-upload-' + uploads.length };
    }
  });
  const first = page.waitForRequest(request => request.url().endsWith('/api/studio/upload'));
  await page.getByLabel('导入素材', { exact: true }).setInputFiles(['first.png', 'second.png'].map(name => ({
    name, mimeType: 'image/png', buffer: Buffer.from('isolated fixture')
  })));
  const request = await first;
  try {
    await page.evaluate(() => TC.api('/api/studio/device').catch(() => {}));
    const reconnect = button(page, '重试连接');
    await reconnect.waitFor();
    workspaceID = 'library-upload-b';
    await reconnect.click();
    await page.waitForFunction(() => TC.getSession()?.workspace === 'library-upload-b');
  } finally { release(); }
  const response = await request.response();
  await response.finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.deepEqual(uploads, [['library-upload-a', 'first.png']]);
});

test('a submit network retry never sends the previous draft to a reconnected workspace', async t => {
  let workspaceID = 'submit-retry-a', release;
  const pending = new Promise(resolve => { release = resolve; });
  const submissions = [];
  const page = await workspace(t, 'create', {
    readSession: () => ({ state: 'ready', workspace: workspaceID }),
    readDevice: () => ({ status: 401, json: { error: '连接失效' } })
  });
  await page.route('**/api/studio/submit', async route => {
    submissions.push(workspaceID);
    if (submissions.length === 1) {
      await pending;
      await route.abort('failed');
    } else { await route.fulfill({ status: 201, json: [{ ...job, state: 'queued' }] }); }
  });
  await prompt(page).fill('前一连接的草稿');
  const sent = page.waitForRequest(request => request.url().endsWith('/api/studio/submit'));
  await page.locator('#create button[type=submit]').click();
  const original = await sent;
  const failed = page.waitForEvent('requestfailed', request => request === original);
  try {
    await page.evaluate(() => TC.api('/api/studio/device').catch(() => {}));
    const reconnect = button(page, '重试连接');
    await reconnect.waitFor();
    workspaceID = 'submit-retry-b';
    await reconnect.click();
    await page.waitForFunction(() => TC.getSession()?.workspace === 'submit-retry-b');
  } finally { release(); }
  await failed;
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.deepEqual(submissions, ['submit-retry-a']);
  assert.equal(await prompt(page).inputValue(), '');
});

test('a submit network retry keeps the same request ID on the current connection', async t => {
  const page = await workspace(t, 'create');
  const submissions = [];
  await page.route('**/api/studio/submit', route => {
    submissions.push(route.request().postDataJSON());
    return submissions.length === 1 ? route.abort('failed')
      : route.fulfill({ status: 201, json: [{ ...job, state: 'queued' }] });
  });
  await prompt(page).fill('保留请求编号的重试');
  await page.locator('#create button[type=submit]').click();
  await page.getByText('已提交到 Mac 的任务队列。', { exact: true }).waitFor();
  assert.equal(submissions.length, 2);
  assert.ok(submissions[0].requestID);
  assert.deepEqual(submissions[1], submissions[0]);
});

test('retrying an unacknowledged web submission after reload recovers the same Mac task', async t => {
  const submissions = [], accepted = new Map();
  const page = await workspace(t, 'create', {
    readJobs: url => ({ items: [], busy: false, queued: 0,
      submission: submissions.length > 2 ? accepted.get(url.searchParams.get('submission')) ?? null : null })
  });
  await page.route('**/api/studio/submit', route => {
    const payload = route.request().postDataJSON();
    submissions.push(payload);
    if (!accepted.has(payload.requestID)) {
      accepted.set(payload.requestID, { ...job, id: 'accepted-' + (accepted.size + 1), state: 'queued' });
    }
    if (submissions.length <= 2) return route.abort('failed');
    return route.fulfill({ status: 201, json: [accepted.get(payload.requestID)] });
  });
  await prompt(page).fill('网络恢复后找回这次生成');
  const submit = page.locator('#create button[type=submit]');
  await submit.click();
  await page.locator('#create .submission-feedback:not([hidden])').waitFor();
  assert.equal(submissions.length, 2);
  await page.reload();
  assert.equal(await prompt(page).inputValue(), '网络恢复后找回这次生成');
  await submit.click();
  await page.getByText('已提交到 Mac 的任务队列。', { exact: true }).waitFor();
  assert.deepEqual(submissions[2], submissions[0]);
  assert.equal(accepted.size, 1);

  const newSubmission = page.waitForResponse(response => response.url().endsWith('/api/studio/submit'));
  await submit.click();
  await newSubmission;
  assert.notEqual(submissions[3].requestID, submissions[2].requestID);
  assert.equal(accepted.size, 2);
});

test('acknowledging a submission does not replace a draft saved later in another tab', async t => {
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  const context = await browser.newContext();
  t.after(() => context.close());
  const first = await workspace(t, 'create', { context, submitResult: async () => {
    await pending;
    return [{ ...job, state: 'queued' }];
  } });
  await prompt(first).fill('第一个标签提交的草稿');
  const requested = first.waitForRequest(request => request.url().endsWith('/api/studio/submit'));
  await first.locator('#create button[type=submit]').click();
  await requested;
  const second = await workspace(t, 'create', { context });
  const latest = '另一个标签正在编辑的草稿';
  try { await prompt(second).fill(latest); }
  finally { release(); }
  await first.getByText('已提交到 Mac 的任务队列。', { exact: true }).waitFor();
  await second.reload();
  assert.equal(await prompt(second).inputValue(), latest);
});

test('submission confirmation updates the queue after leaving creation even if refresh fails', async t => {
  const accepted = { ...job, id: 'accepted-while-on-queue', label: '刚刚提交的任务', operation: 'image.generate', state: 'queued' };
  let confirmSubmission, releaseOldQueue, reads = 0;
  const submitReply = new Promise(resolve => { confirmSubmission = resolve; });
  const oldQueueReply = new Promise(resolve => { releaseOldQueue = resolve; });
  t.after(() => { confirmSubmission(); releaseOldQueue(); });
  const page = await workspace(t, 'create', {
    submitResult: async () => { await submitReply; return [accepted]; }
  });
  await prompt(page).fill('提交时继续查看队列');
  const submitted = page.waitForRequest(request => request.url().endsWith('/api/studio/submit'));
  await page.locator('#create button[type=submit]').click();
  await submitted;
  await page.locator('.rail [data-nav=jobs]').click();
  const existing = page.getByText(job.label, { exact: true });
  await existing.waitFor();
  await page.route('**/api/studio/jobs', async route => {
    if (++reads === 1) {
      await oldQueueReply;
      return route.fulfill({ json: { items: [job], busy: false, queued: 0 } });
    }
    return route.fulfill({ status: 503, json: { error: '队列暂不可读取' } });
  });
  const reading = page.waitForRequest(request => request.url().endsWith('/api/studio/jobs'));
  await button(page, '刷新').click();
  const stale = await reading;
  const row = page.locator('#job-list li').filter({ hasText: accepted.label });
  try {
    confirmSubmission();
    await page.getByText('已提交到 Mac 的任务队列。', { exact: true }).waitFor();
    await page.locator('#queue.is-offline').waitFor();
    assert.deepEqual({ accepted: await row.count(), existing: await existing.isVisible() }, { accepted: 1, existing: true });
    assert.equal(await button(row, '取消').isEnabled(), true);
  } finally { releaseOldQueue(); }
  await (await stale.response()).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await row.isVisible(), true);
  assert.equal(await existing.isVisible(), true);
});

test('a newer single-source choice wins over an earlier upload', async t => {
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  const model = { ...catalog.models[0], id: 'flux2-klein-4b', operations: ['image.transform'] };
  const page = await workspace(t, 'create', { additionalCatalog: { ...catalog, models: [model], preferred: model.id },
    uploadMedia: async () => { await pending; return { ...own, id: 'late-upload', name: '较早上传的图片' }; } });
  await button(page, '从素材库选').waitFor();
  const sent = page.waitForRequest(request => request.url().endsWith('/api/studio/upload'));
  await page.locator('#create input[type=file]').setInputFiles({ name: 'old.png', mimeType: 'image/png', buffer: Buffer.from('fixture') });
  const request = await sent;
  try {
    await button(page, '从素材库选').click();
    await button(page.getByRole('dialog'), '查看 ' + own.name).click();
  } finally { release(); }
  const reply = await request.response();
  await reply.finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.deepEqual(await page.locator('#create .ref-name').allTextContents(), [own.name]);
});

test('generation waits for the replacement reference instead of sending the old source', async t => {
  const replacement = { ...own, id: 'replacement', name: '替换后的参考图' };
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  const submissions = [];
  const model = { ...catalog.models[0], id: 'flux2-klein-4b', operations: ['image.transform'] };
  const page = await workspace(t, 'create', {
    additionalCatalog: { ...catalog, models: [model], preferred: model.id },
    uploadMedia: async () => { await pending; return replacement; },
    submit: request => submissions.push(request)
  });
  await selectUploaded(page, own);
  await prompt(page).fill('保留主体并提亮画面');
  const submit = page.locator('#create button[type=submit]');
  assert.equal(await submit.isEnabled(), true);
  const sent = page.waitForRequest(request => request.url().endsWith('/api/studio/upload'));
  await page.locator('#create input[type=file]').setInputFiles({ name: 'replacement.png', mimeType: 'image/png', buffer: Buffer.from('fixture') });
  await sent;
  try {
    const disabled = await submit.isDisabled();
    assert.deepEqual(await page.locator('#create .ref-name').allTextContents(), [own.name]);
    const premature = disabled ? null : page.waitForResponse(response => response.url().endsWith('/api/studio/submit'));
    await page.locator('#create form').evaluate(form => form.requestSubmit());
    await premature;
    assert.deepEqual({ disabled, media: submissions.map(request => request.media) }, { disabled: true, media: [] });
  } finally { release(); }
  await page.getByText(replacement.name, { exact: true }).waitFor();
  assert.equal(await submit.isEnabled(), true);
  const posted = page.waitForResponse(response => response.url().endsWith('/api/studio/submit'));
  await submit.click();
  await posted;
  assert.equal(submissions.length, 1);
  assert.deepEqual(submissions[0].media, [replacement.id]);
});

test('a failed file in a reference batch keeps earlier confirmed uploads in the draft', async t => {
  const first = { ...own, id: 'first-reference', name: '首张参考图' };
  const last = { ...own, id: 'second-reference', name: '第二张参考图' };
  const submissions = [], uploaded = [];
  const page = await workspace(t, 'create', { submit: request => submissions.push(request) });
  await page.route('**/api/studio/upload', route => {
    const name = route.request().headers()['x-turbocider-filename'];
    uploaded.push(name);
    if (uploaded.length === 2) return route.fulfill({ status: 415, json: { error: '第二张图片无法读取' } });
    return route.fulfill({ status: 201, json: name === 'first.png' ? first : last });
  });
  await button(page, '修图').click();
  const input = page.locator('#create input[type=file]');
  const file = name => ({ name, mimeType: 'image/png', buffer: Buffer.from('isolated fixture') });
  await input.setInputFiles([file('first.png'), file('second.png')]);
  await page.getByText('第二张图片无法读取', { exact: true }).waitFor();
  assert.deepEqual(await page.locator('#create .ref-name').allTextContents(), [first.name]);

  await input.setInputFiles(file('second.png'));
  await page.locator('#create .ref-name').getByText(last.name, { exact: true }).waitFor();
  assert.deepEqual(uploaded, ['first.png', 'second.png', 'second.png']);
  await prompt(page).fill('保留第一张的人脸，匹配第二张的色彩');
  await page.reload();
  await prompt(page).waitFor();
  assert.deepEqual(await page.locator('#create .ref-name').allTextContents(), [first.name, last.name]);
  const posted = page.waitForResponse(response => response.url().endsWith('/api/studio/submit'));
  await page.locator('#create button[type=submit]').click();
  await posted;
  assert.deepEqual(submissions[0].media, [first.id, last.id]);
});

test('saving cache retention does not overwrite a newer choice equal to the old device value', async t => {
  let saved = 30, release;
  const pending = new Promise(resolve => { release = resolve; });
  const page = await workspace(t, 'settings', {
    readDevice: () => ({ json: { cacheDays: saved, download: false } }),
    hostCommand: async request => { await pending; saved = request.days; }
  });
  const days = page.getByRole('combobox', { name: '张量缓存保留期限' });
  await page.waitForFunction(() => document.querySelector('#settings select')?.value === '30');
  await days.selectOption('60');
  const sent = page.waitForRequest(request => request.url().endsWith('/api/studio/host'));
  await button(page, '保存保留期限').click();
  await sent;
  const published = page.waitForResponse(async response =>
    response.url().endsWith('/api/studio/device') && (await response.json()).cacheDays === 60);
  try { await days.selectOption('30'); }
  finally { release(); }
  await published;
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await days.inputValue(), '30');
});

test('settings report skipped cache paths alongside healthy inventory and clear the warning after recovery', async t => {
  let unavailable = 2;
  const page = await workspace(t, 'settings', {
    readDevice: () => ({ json: { cacheEntries: 3, cacheBytes: 2048, cacheUnavailableRoots: unavailable } })
  });
  const warning = page.getByText('已跳过 2 个失效的缓存路径。', { exact: true });
  await warning.waitFor();
  assert.equal(await page.getByText(/^3 项 · /).isVisible(), true);
  unavailable = 0;
  await button(page, '刷新状态').click();
  await warning.waitFor({ state: 'hidden' });
  assert.equal(await page.getByText(/^3 项 · /).isVisible(), true);
});

test('a paired guest requests a starter model and continues the same editing draft after installation', async t => {
  let requested, installed = false;
  const base = catalog.models[0];
  const page = await workspace(t, 'create', {
    readSession: () => ({ state: 'ready', workspace: 'first-use', canManage: false, direct: false }),
    readCatalog: () => ({ ...catalog, models: [{ ...base, installations: installed ? base.installations : [],
      variants: [{ id: 'standard', name: 'GPU 标准版', preparation: '编辑和生成' }] }] }),
    requestModel: body => { requested = body; return { status: 'pending' }; }
  });
  await prompt(page).fill('保留原有衣服，换成暖色背景');
  assert.equal(await button(page, '先修一张图').isVisible(), true);
  await button(page, '先修一张图').click();
  assert.equal(await button(page, '修图').getAttribute('aria-pressed'), 'true');
  await button(page, '请求 Mac 安装').click();
  await page.getByText(/已向 Mac 发送安装请求/).waitFor();
  assert.deepEqual(requested, { model: base.id });
  assert.equal(await prompt(page).inputValue(), '保留原有衣服，换成暖色背景');
  installed = true;
  await page.getByRole('combobox', { name: '模型安装' }).waitFor({ timeout: 7000 });
  assert.equal(await prompt(page).inputValue(), '保留原有衣服，换成暖色背景');
  assert.equal(await button(page, '修图').getAttribute('aria-pressed'), 'true');
});

test('reference editing explains the missing input and blocks submission until it is supplied', async t => {
  const sent = [];
  const page = await workspace(t, 'create', { submit: request => sent.push(request) });
  await button(page, '修图').click();
  await prompt(page).fill('稍微调整亮度');
  const submit = page.locator('#create button[type=submit]');
  assert.equal(await submit.isEnabled(), false);
  await page.getByText('请添加至少一张参考图。', { exact: true }).waitFor();
  assert.deepEqual(sent, []);
  await button(page, '从素材库选').click();
  await button(page.getByRole('dialog'), '查看 ' + own.name).click();
  const accepted = page.waitForResponse(response => response.url().endsWith('/api/studio/submit'));
  await submit.click();
  await accepted;
  assert.deepEqual(sent[0]?.media, [own.id]);
});

test('the prompt byte budget is checked before submission', async t => {
  const page = await workspace(t, 'create');
  await prompt(page).fill('图'.repeat(4001));
  const submit = page.locator('#create button[type=submit]');
  assert.equal(await submit.isEnabled(), false);
  await page.getByText('提示词超过 12,000 字节，请缩短后提交。', { exact: true }).waitFor();
  await button(page, '前往补充').click();
  assert.equal(await prompt(page).evaluate(el => document.activeElement === el), true);
  await prompt(page).fill('图'.repeat(4000));
  assert.equal(await submit.isEnabled(), true);
});

test('the SeedVR2 output summary follows the default preset and a saved manual size', async t => {
  const model = { id: 'seedvr2-3b', name: 'SeedVR2', kind: 'image', operations: ['image.upscale'],
    width: 512, height: 512, steps: 1, installations: [{ id: 'seedvr2', name: 'SeedVR2', loras: [] }] };
  const sent = [];
  const page = await workspace(t, 'upscale', {
    additionalCatalog: { ...catalog, models: [model], preferred: model.id }, submit: request => sent.push(request)
  });
  const size = page.getByRole('combobox', { name: '输出尺寸', exact: true });
  const summary = page.locator('#upscale .composer > .inline-note');
  assert.equal(await size.inputValue(), 'scale2');
  assert.equal(await summary.textContent(), '按超分尺寸预设输出');
  await size.selectOption({ label: '手动设置' });
  await page.getByRole('spinbutton', { name: '宽度（px）', exact: true }).fill('640');
  await button(page, '从素材库选').click();
  await button(page.getByRole('dialog'), '查看 ' + own.name).click();
  assert.equal(await size.inputValue(), 'manual');
  assert.equal(await summary.textContent(), '640 × 512');
  const accepted = page.waitForResponse(response => response.url().endsWith('/api/studio/submit'));
  await page.locator('#upscale button[type=submit]').click();
  await accepted;
  assert.equal(sent[0]?.seedVR2Size, undefined);
  assert.equal(sent[0]?.width, 640);
});

test('reusing video upscale with a missing installation keeps the video workflow until a compatible model is ready', async t => {
  const savedVideo = { ...own, id: 'saved-video', name: '历史任务的源视频', kind: 'video', frames: 9, fps: 24 };
  const pictureModel = { id: 'real-esrgan-x2plus', name: 'Real-ESRGAN', kind: 'image', coreML: true,
    operations: ['image.upscale'], installations: [{ id: 'image-upscaler', name: '图片超分', loras: [] }] };
  const relay = { id: 'relayvsr-2x', name: 'RelayVSR', kind: 'video', operations: ['video.upscale'],
    width: 512, height: 512, steps: 1, variants: [{ id: 'int8', name: 'RelayVSR INT8' }] };
  const previous = { ...job, operation: 'video.upscale' };
  let registered = false;
  const sent = [];
  const page = await workspace(t, 'jobs', {
    readJobs: () => ({ items: [previous], busy: false, queued: 0 }),
    readCatalog: () => ({ ...catalog, models: [
      { ...relay, installations: registered ? [{ id: 'recovered-video', name: '视频超分', loras: [] }] : [] }, pictureModel
    ] }),
    reuse: { installation: 'removed-video', operation: 'video.upscale', prompt: '', media: [savedVideo.id],
      referenceAssets: [savedVideo], width: 192, height: 192, frames: 9, fps: 24, audio: true },
    submit: request => sent.push(request)
  });
  await button(page, '复用设置').click();
  await page.waitForURL(origin + '/#upscale');
  const workflow = page.getByRole('combobox', { name: '工作流', exact: true });
  assert.equal(await workflow.inputValue(), 'video.upscale');
  assert.equal(await page.locator('#upscale .ref-name').textContent(), savedVideo.name);
  const submit = page.locator('#upscale button[type=submit]');
  assert.equal(await submit.isDisabled(), true);
  await page.getByText('Mac 尚未安装 RelayVSR。', { exact: true }).waitFor();

  registered = true;
  await button(page, '检查安装状态').click();
  await page.getByRole('combobox', { name: '模型安装', exact: true }).waitFor();
  assert.equal(await workflow.inputValue(), 'video.upscale');
  await page.evaluate(() => {
    const slot = 'turbocider.drafts.client-workflows/upscale';
    const saved = TC.preference(slot);
    Object.assign(saved.active, { operation: 'image.upscale', model: 'real-esrgan-x2plus', installation: 'image-upscaler' });
    TC.preference(slot, saved);
  });
  await page.reload();
  assert.equal(await workflow.inputValue(), 'video.upscale');
  assert.equal(await submit.isEnabled(), true);
  const accepted = page.waitForResponse(response => response.url().endsWith('/api/studio/submit'));
  await submit.click();
  await accepted;
  assert.equal(sent[0]?.operation, 'video.upscale');
  assert.equal(sent[0]?.installation, 'recovered-video');
  assert.deepEqual(sent[0]?.media, [savedVideo.id]);
});

test('Web library loads older uploads and removes one through its own media action', async t => {
  const older = { ...own, id: 'older', name: '较早上传的图片' };
  let removed = false;
  const page = await workspace(t, 'library', {
    readLibrary: url => url.searchParams.get('cursor') === 'older'
      ? { uploads: [older], outputs: [], nextCursor: null }
      : { uploads: [own], outputs: [], nextCursor: removed ? null : 'older' },
    removeUpload: ({ id }) => { assert.equal(id, older.id); removed = true; }
  });
  await button(page, '已上传').click();
  assert.equal(await button(page, '加载更多').isVisible(), true);
  await button(page, '加载更多').click();
  await button(page, '查看 ' + older.name).click();
  page.once('dialog', dialog => dialog.accept());
  await button(page.getByRole('dialog'), '移除上传素材').click();
  await page.getByText('已移除上传素材。', { exact: true }).waitFor();
  assert.equal(removed, true);
  assert.equal(await button(page, '查看 ' + older.name).count(), 0);
  await button(page, '查看 ' + own.name).waitFor();
});

test('a confirmed gallery trash stays removed when Mac lists cannot refresh', async t => {
  const output = { ...job, id: 'gallery-job', label: '要移入废纸篓的作品', output: { ...own, id: 'generated-image' } };
  const view = { uploads: [own], outputs: [output] };
  let attempts = 0, trashed = false, release;
  const pending = new Promise(resolve => { release = resolve; });
  t.after(release);
  const page = await workspace(t, 'jobs', {
    readLibrary: () => view,
    readJobs: () => ({ items: [output], busy: false, queued: 0 })
  });
  await button(page, '查看结果').waitFor();
  await page.route(/\/api\/studio\/jobs(?:\?.*)?$/, async route => {
    if (trashed) return route.fulfill({ status: 503, json: { error: '队列状态暂不可用' } });
    if (!new URL(route.request().url()).search) await pending;
    return route.fulfill({ json: { items: [output], busy: false, queued: 0 } });
  });
  const previousRead = page.waitForRequest(request => request.url().endsWith('/api/studio/jobs'));
  await button(page, '刷新').click();
  const stale = await previousRead;
  await page.locator('.rail [data-nav=library]').click();
  const card = button(page, '查看 ' + output.label);
  await card.waitFor();
  await page.route('**/api/studio/trash', route => {
    assert.deepEqual(route.request().postDataJSON(), { id: output.id });
    if (++attempts === 1) return route.fulfill({ status: 503, json: { error: 'Mac 暂时无法移动作品' } });
    trashed = true;
    return route.fulfill({ json: true });
  });
  await page.route('**/api/studio/library', route => trashed
    ? route.fulfill({ status: 503, json: { error: '素材库暂不可用' } }) : route.fulfill({ json: view }));

  page.once('dialog', dialog => dialog.accept());
  await button(page, '移入废纸篓').click();
  await page.getByText('Mac 暂时无法移动作品', { exact: true }).waitFor();
  assert.equal(await card.isVisible(), true);

  const failedRefresh = page.waitForResponse(response => response.status() === 503 &&
    new URL(response.url()).pathname === '/api/studio/jobs');
  page.once('dialog', dialog => dialog.accept());
  await button(page, '移入废纸篓').click();
  await (await failedRefresh).finished();
  await page.getByText('已移入 Mac 废纸篓。素材库刷新失败。素材库暂不可用', { exact: true }).waitFor();
  release();
  await (await stale.response()).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await card.isVisible(), false);
  assert.equal(await button(page, '查看 ' + own.name).isVisible(), true);
  assert.equal(await page.locator('#queue-text').textContent(), '连接中断');
  assert.equal(attempts, 2);
  await page.locator('.rail [data-nav=jobs]').click();
  const row = page.locator('#job-list li').filter({ hasText: output.label });
  await row.waitFor();
  assert.equal(await button(row, '查看结果').count(), 0);
});

test('a removed upload disappears even when reloading the media list fails', async t => {
  const another = { ...own, id: 'another-upload', name: '其它上传素材' };
  let removed = false;
  const page = await workspace(t, 'library', { uploads: [own, another], removeUpload: ({ id }) => {
    assert.equal(id, own.id);
    removed = true;
  } });
  const card = button(page, '查看 ' + own.name);
  await card.waitFor();
  await page.route('**/api/studio/library', route => removed
    ? route.fulfill({ status: 503, json: { error: '素材库暂不可用' } })
    : route.fulfill({ json: { uploads: [own, another], outputs: [] } }));
  await card.click();
  const failedRefresh = page.waitForResponse(response => response.status() === 503 &&
    new URL(response.url()).pathname === '/api/studio/library');
  page.once('dialog', dialog => dialog.accept());
  await button(page.getByRole('dialog'), '移除上传素材').click();
  await (await failedRefresh).finished();
  await page.getByText('已移除上传素材。素材库刷新失败。素材库暂不可用', { exact: true }).waitFor();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await card.isVisible(), false);
  assert.equal(await button(page, '查看 ' + another.name).isVisible(), true);
});

test('another tab cannot remove an upload that is referenced by the latest saved draft', async t => {
  const context = await browser.newContext();
  t.after(() => context.close());
  let removed = false;
  const editor = await workspace(t, 'create', { context });
  const library = await workspace(t, 'library', { context, removeUpload: () => { removed = true; } });
  await button(library, '查看 ' + own.name).click();
  await button(editor, '修图').click();
  await button(editor, '从素材库选').click();
  await button(editor.getByRole('dialog'), '查看 ' + own.name).click();
  await editor.locator('#create .ref-name').filter({ hasText: own.name }).waitFor();
  library.once('dialog', dialog => dialog.accept());
  await button(library.getByRole('dialog'), '移除上传素材').click();
  await library.getByText('此素材仍被草稿使用。请先在草稿中移除引用。', { exact: true }).waitFor();
  assert.equal(removed, false);
});

for (const destination of ['upscale', 'create']) {
  test('saving a stale ' + destination + ' tab keeps the other draft reference protected', async t => {
    const context = await browser.newContext();
    t.after(() => context.close());
    const upscaler = { id: 'seedvr2-3b', name: 'SeedVR2', kind: 'image', operations: ['image.upscale'],
      width: 512, height: 512, steps: 1, installations: [{ id: 'seedvr2', name: 'SeedVR2', loras: [] }] };
    const options = { context, additionalCatalog: { ...catalog, models: [...catalog.models, upscaler] } };
    const editor = await workspace(t, 'create', options);
    let removed = false;
    const other = await workspace(t, destination, { ...options, removeUpload: () => { removed = true; } });
    const width = other.getByRole('spinbutton', { name: '宽度（px）', exact: true });
    await width.waitFor();
    await button(editor, '修图').click();
    await button(editor, '从素材库选').click();
    await button(editor.getByRole('dialog'), '查看 ' + own.name).click();
    await editor.locator('#create .ref-name').filter({ hasText: own.name }).waitFor();
    await width.fill('640');
    await other.getByRole('link', { name: '素材库', exact: true }).click();
    await button(other, '查看 ' + own.name).click();
    other.once('dialog', dialog => dialog.accept());
    await button(other.getByRole('dialog'), '移除上传素材').click();
    await other.getByText('此素材仍被草稿使用。请先在草稿中移除引用。', { exact: true }).waitFor();
    assert.equal(removed, false);
  });
}

test('finishing an upload does not override a request to switch the library scope', async t => {
  let releaseUpload, releaseHost;
  const upload = new Promise(resolve => { releaseUpload = resolve; });
  const host = new Promise(resolve => { releaseHost = resolve; });
  const page = await workspace(t, 'library', {
    async uploadMedia() { await upload; return own; },
    beforeMacResults: () => host
  });
  const uploaded = page.waitForRequest(request => request.url().endsWith('/api/studio/upload'));
  try {
    await page.getByLabel('导入素材', { exact: true }).setInputFiles({
      name: 'new.png', mimeType: 'image/png', buffer: Buffer.from('fixture')
    });
    await uploaded;
    const opening = page.waitForRequest(request => new URL(request.url()).searchParams.get('scope') === 'host');
    await button(page, '查看 Mac 结果').click();
    await opening;
    releaseUpload();
    await page.getByText('已添加到素材库。', { exact: true }).waitFor();
    releaseHost();
    await button(page, '查看 Mac 样例').waitFor();
  } finally {
    releaseUpload();
    releaseHost();
  }
});

const portrait = { ...own, id: 'portrait', name: '人物原图' };
const jacket = { ...own, id: 'jacket', name: '外套参考' };
const videoModel = { id: 'ltx-2.5-distilled', name: 'LTX 2.5 Distilled', kind: 'video',
  operations: ['video.generate', 'video.image', 'video.keyframes'], width: 512, height: 512, frames: 121, fps: 24, steps: 11,
  installations: [{ id: 'ltx', name: 'LTX', steps: 11, loras: [] }] };
const videoCatalog = { ...catalog, models: [videoModel], preferred: videoModel.id };

test('creation journey: users choose an intent, and image-to-video selects an installed compatible model', async t => {
  const textVideo = { ...videoModel, id: 'text-video', name: '仅文生视频', operations: ['video.generate'],
    installations: [{ id: 'text-video-install', name: '文生视频安装版', steps: 11, loras: [] }] };
  const remoteVideo = { ...videoModel, id: 'remote-video', name: '未安装图生视频', installations: [] };
  const alternative = { ...videoModel, id: 'other-video', name: '另一个图生视频模型',
    installations: [{ id: 'other-install', name: '图生视频安装版', steps: 11, loras: [] }] };
  const page = await workspace(t, 'create', { additionalCatalog: { ...catalog,
    models: [...catalog.models, textVideo, remoteVideo, videoModel, alternative] } });
  await prompt(page).fill('让灯光由暗变亮');
  assert.equal(await button(page, '生图').count(), 1);
  assert.equal(await button(page, '生图').getAttribute('aria-pressed'), 'true');
  await button(page, '修图').click();
  await button(page, '从素材库选').waitFor();
  await button(page, '做视频').click();
  await page.getByRole('combobox', { name: '工作流', exact: true }).selectOption({ label: '图生视频' });
  const models = page.getByRole('combobox', { name: '模型', exact: true });
  assert.equal(await models.inputValue(), videoModel.id);
  assert.deepEqual(await models.locator('option').evaluateAll(options => options.map(option => option.value)),
    [remoteVideo.id, videoModel.id, alternative.id]);
  assert.equal(await prompt(page).inputValue(), '让灯光由暗变亮');
  await models.selectOption(alternative.id);
  await selectUploaded(page, own);
  await page.reload();
  assert.equal(await button(page, '做视频').getAttribute('aria-pressed'), 'true');
  assert.equal(await page.getByRole('combobox', { name: '工作流', exact: true }).inputValue(), 'video.image');
  assert.equal(await models.inputValue(), alternative.id);
  assert.equal(await page.locator('#create .ref-name').textContent(), own.name);
  await page.setViewportSize({ width: 390, height: 844 });
  const choice = await button(page, '做视频').boundingBox();
  const canvas = await page.getByRole('region', { name: '预览' }).boundingBox();
  assert.ok(choice.y + choice.height <= canvas.y, 'The creation choices should come before the canvas on mobile');
});

test('creation journey: image-to-video keeps its workflow while a compatible model is installed', async t => {
  let installed = false, requested;
  const textVideo = { ...videoModel, id: 'text-video', name: '仅文生视频', operations: ['video.generate'] };
  const page = await workspace(t, 'create', {
    readSession: () => ({ state: 'ready', workspace: 'first-video', canManage: false }),
    readCatalog: () => ({ ...catalog, models: [...catalog.models, textVideo, { ...videoModel,
      installations: installed ? [{ ...videoModel.installations[0], id: 'image-video' }] : [],
      variants: [{ id: 'standard', name: '图生视频安装版' }] }] }),
    requestModel: body => { requested = body; return { status: 'pending' }; }
  });
  await button(page, '做视频').click();
  const workflow = page.getByRole('combobox', { name: '工作流', exact: true });
  await workflow.selectOption({ label: '图生视频' });
  await prompt(page).fill('让灯光由暗变亮');
  await selectUploaded(page, own);
  await button(page, '请求 Mac 安装').click();
  await page.getByText(/已向 Mac 发送安装请求/).waitFor();
  const submit = page.locator('#create button[type=submit]');
  assert.equal(await submit.isEnabled(), false);
  assert.deepEqual(requested, { model: videoModel.id });
  installed = true;
  await button(page, '检查安装状态').click();
  const modelInstall = page.getByRole('combobox', { name: '模型安装', exact: true });
  assert.equal(await modelInstall.inputValue(), 'image-video');
  assert.equal(await workflow.inputValue(), 'video.image');
  assert.equal(await prompt(page).inputValue(), '让灯光由暗变亮');
  assert.equal(await page.locator('#create .ref-name').textContent(), own.name);
  assert.equal(await submit.isEnabled(), true);
});

test('creation journey: current submission survives refresh outside the recent job list', async t => {
  const previous = { ...job, id: 'previous', operation: 'image.generate', prompt: '橘猫', output: { ...own, name: '旧的橘猫' } };
  let requestID;
  let current = { ...job, id: 'submitted', operation: 'image.generate', prompt: '灯塔', state: 'queued' };
  const page = await workspace(t, 'create', {
    submitResult: payload => { requestID = payload.requestID; return [current]; },
    readJobs: url => ({
      items: [previous], busy: false, queued: 0,
      submission: requestID && url.searchParams.get('submission') === requestID ? current : null
    })
  });
  const canvas = page.getByRole('region', { name: '预览' });
  await canvas.getByRole('img', { name: '旧的橘猫' }).waitFor();
  assert.equal(await canvas.getByRole('heading', { name: '最近作品', exact: true }).count(), 1);
  await prompt(page).fill('灯塔');
  await page.locator('#create button[type=submit]').click();
  await canvas.getByRole('heading', { name: '本次任务', exact: true }).waitFor();
  await page.reload();
  await canvas.getByRole('heading', { name: '本次任务', exact: true }).waitFor();
  await canvas.getByText('排队中', { exact: true }).first().waitFor();
  current = { ...current, state: 'succeeded', output: { ...own, name: '新生成的灯塔' } };
  await canvas.getByRole('heading', { name: '本次结果', exact: true }).waitFor({ timeout: 5000 });
  await canvas.getByRole('img', { name: '新生成的灯塔' }).waitFor();
  await page.reload();
  await canvas.getByRole('img', { name: '新生成的灯塔' }).waitFor();
  assert.equal(await canvas.getByRole('heading', { name: '本次结果', exact: true }).count(), 1);
  await prompt(page).fill('新的草稿');
  await canvas.getByRole('heading', { name: '最近作品', exact: true }).waitFor();
  await canvas.getByRole('img', { name: '旧的橘猫' }).waitFor();
  assert.equal(await canvas.getByRole('heading', { name: '本次结果', exact: true }).count(), 0);
});

test('creation journey: refreshing before the submit reply still finds the accepted task', async t => {
  let release, requestID;
  const delayedReply = new Promise(resolve => { release = resolve; });
  const current = { ...job, id: 'accepted', operation: 'image.generate', state: 'running', prompt: '雨后街道',
    completed: 1, total: 8 };
  const page = await workspace(t, 'create', {
    submitResult: async payload => { requestID = payload.requestID; await delayedReply; return [current]; },
    readJobs: url => ({ items: [], busy: true, queued: 0,
      submission: requestID && url.searchParams.get('submission') === requestID ? current : null })
  });
  t.after(release);
  await prompt(page).fill(current.prompt);
  const submitted = page.waitForRequest(request => request.url().endsWith('/api/studio/submit'));
  await page.locator('#create button[type=submit]').click();
  await submitted;
  await page.reload();
  const canvas = page.getByRole('region', { name: '预览' });
  await prompt(page).waitFor();
  assert.equal(await canvas.getByRole('heading', { name: '本次任务', exact: true }).count(), 1);
  await canvas.getByText('推理中', { exact: true }).first().waitFor();
  assert.equal(await prompt(page).inputValue(), current.prompt);
  const accepted = requestID;
  release();
  const newRequest = page.waitForRequest(request => request.url().endsWith('/api/studio/submit'));
  await page.locator('#create button[type=submit]').click();
  assert.notEqual((await newRequest).postDataJSON().requestID, accepted);
});

test('creation journey: a rejection after switching pages keeps the error in the rebuilt form', async t => {
  let release;
  const delayedReply = new Promise(resolve => { release = resolve; });
  const page = await workspace(t, 'create');
  await page.route('**/api/studio/submit', async route => {
    await delayedReply;
    await route.fulfill({ status: 409, json: { error: '模型正在切换，请重试。' } });
  });
  try {
    await prompt(page).fill('保留本轮的提示词');
    const original = await page.locator('#create form').elementHandle();
    const submit = page.locator('#create button[type=submit]');
    const sent = page.waitForRequest(request => request.url().endsWith('/api/studio/submit'));
    await submit.click();
    await sent;
    await page.locator('.rail [data-nav=jobs]').click();
    await page.locator('#jobs').waitFor();
    await page.locator('.rail [data-nav=create]').click();
    await page.waitForFunction(form => !form.isConnected, original);
    assert.equal(await submit.isDisabled(), true);
    release();
    await page.waitForFunction(() => !document.querySelector('#create button[type=submit]').disabled);
    assert.equal(await prompt(page).inputValue(), '保留本轮的提示词');
    await page.locator('#create form').getByText('模型正在切换，请重试。', { exact: true }).waitFor();
  } finally { release(); }
});

test('creation journey: reattaching the same file does not revive a result with a broken reference', async t => {
  const current = { ...job, id: 'before-ref-change', output: { ...own, name: '之前的修图结果' } };
  let requestID;
  const page = await workspace(t, 'create', {
    submitResult: payload => { requestID = payload.requestID; return [current]; },
    readJobs: url => ({ items: [], busy: false, queued: 0,
      submission: requestID && url.searchParams.get('submission') === requestID ? current : null })
  });
  await button(page, '修图').click();
  await selectUploaded(page, own);
  await prompt(page).fill('保留[参考图 1]的人脸');
  await page.locator('#create button[type=submit]').click();
  const canvas = page.getByRole('region', { name: '预览' });
  await canvas.getByRole('heading', { name: '本次结果', exact: true }).waitFor();
  await button(page, '移除').click();
  await selectUploaded(page, own);
  await page.getByText(/提示词引用的参考图 1 已缺失/).waitFor();
  assert.equal(await canvas.getByRole('heading', { name: '本次结果', exact: true }).count(), 0);
  await canvas.getByRole('img', { name: own.name }).waitFor();
});

test('creation journey: an unresolved submission can return to the draft preview after refresh', async t => {
  let release, markPosted;
  const delayedReply = new Promise(resolve => { release = resolve; });
  const posted = new Promise(resolve => { markPosted = resolve; });
  const previous = { ...job, id: 'previous', operation: 'image.generate', output: { ...own, name: '之前的生图结果' } };
  const page = await workspace(t, 'create', {
    readJobs: () => ({ items: [previous], busy: false, queued: 0, submission: null })
  });
  await page.route('**/api/studio/submit', async route => {
    markPosted();
    await delayedReply;
    await route.fulfill({ status: 404, json: { error: '模型已移除' } });
  });
  try {
    await prompt(page).fill('保留这次的提示词');
    await page.locator('#create button[type=submit]').click();
    await posted;
    await page.reload();
  } finally { release(); }
  const canvas = page.getByRole('region', { name: '预览' });
  await canvas.getByText('未找到本次任务', { exact: true }).first().waitFor();
  assert.equal(await button(canvas, '返回草稿预览').count(), 1);
  await button(canvas, '返回草稿预览').click();
  await canvas.getByRole('heading', { name: '最近作品', exact: true }).waitFor();
  await page.reload();
  await canvas.getByRole('heading', { name: '最近作品', exact: true }).waitFor();
  assert.equal(await prompt(page).inputValue(), '保留这次的提示词');
});

async function selectUploaded(page, asset, input = page) {
  await button(input, '从素材库选').click();
  await button(page.getByRole('dialog'), '查看 ' + asset.name).click();
}

test('priority: reordered image references keep their prompt binding and send actual input positions', async t => {
  const sent = [];
  const page = await workspace(t, 'create', { uploads: [portrait, jacket], submit: request => sent.push(request) });
  await button(page, '修图').click();
  await selectUploaded(page, portrait);
  await selectUploaded(page, jacket);
  const caption = '印上「图1」和 "image #1\nPrint this exact text"，并写上\'图1\n第二行\'。';
  const instruction = '保留图1的人脸，换成参考图 2 的外套。Keep the pose of image #1. ' + caption;
  await prompt(page).fill(instruction);
  const refs = page.locator('#create .reference');
  await button(refs.first(), '向后移动参考图').click();
  await page.reload();
  assert.equal(await prompt(page).inputValue(), instruction);
  const posted = page.waitForResponse(response => response.url().endsWith('/api/studio/submit'));
  await page.locator('#create button[type=submit]').click();
  await posted;
  assert.deepEqual(sent[0]?.media, [jacket.id, portrait.id]);
  assert.equal(sent[0]?.prompt, '保留图2的人脸，换成参考图 1 的外套。Keep the pose of image #2. ' + caption);
  assert.match(await refs.last().textContent(), /参考图 1/);
});

test('priority: deleting an image keeps its prompt binding unresolved through later additions', async t => {
  const page = await workspace(t, 'create', { uploads: [portrait, jacket, own] });
  await button(page, '修图').click();
  await selectUploaded(page, portrait);
  await selectUploaded(page, jacket);
  await prompt(page).fill('保留[参考图 1]的人脸');
  const refs = page.locator('#create .reference');
  await button(refs.first(), '移除').click();
  await selectUploaded(page, own);
  const submit = page.locator('#create button[type=submit]');
  assert.equal(await submit.isEnabled(), false);
  await page.getByText(/提示词引用的参考图 1 已缺失/).waitFor();
  await prompt(page).fill('保留');
  await button(refs.last(), '插入参考图 3').click();
  assert.equal(await prompt(page).inputValue(), '保留[参考图 3]');
  assert.equal(await submit.isEnabled(), true);
  await prompt(page).fill('给[参考图 3]加上标题“图1”');
  assert.equal(await submit.isEnabled(), true);
});

test('priority: keyframes keep fixed slots when replacing or removing only the opening image', async t => {
  const sent = [];
  const page = await workspace(t, 'create', {
    uploads: [portrait, jacket, own], additionalCatalog: videoCatalog, submit: request => sent.push(request)
  });
  await page.locator('#create select[name="_operation"]').selectOption('video.keyframes');
  await prompt(page).fill('从室内过渡到街景');
  const first = page.locator('#create [data-input-role="first_frame"]');
  const last = page.locator('#create [data-input-role="last_frame"]');
  assert.equal(await first.count(), 1);
  assert.equal(await last.count(), 1);
  await selectUploaded(page, jacket, last);
  await page.getByText('请添加首帧图片。', { exact: true }).waitFor();
  await selectUploaded(page, jacket, first);
  await page.getByText('首帧和尾帧请选择不同的素材。', { exact: true }).waitFor();
  assert.equal(await page.locator('#create button[type=submit]').isEnabled(), false);
  await selectUploaded(page, portrait, first);
  await button(first, '移除').click();
  await page.reload();
  await page.getByText('请添加首帧图片。', { exact: true }).waitFor();
  assert.equal(await last.locator('.ref-name').textContent(), jacket.name);
  await button(page, '前往补充').click();
  assert.equal(await first.evaluate(element => element.contains(document.activeElement)), true);
  await selectUploaded(page, own, first);
  const posted = page.waitForResponse(response => response.url().endsWith('/api/studio/submit'));
  await page.locator('#create button[type=submit]').click();
  await posted;
  assert.deepEqual(sent[0]?.media, [own.id, jacket.id]);
});

test('priority: keyframe settings reuse preserves a surviving tail in its own slot', async t => {
  const previous = { ...job, operation: 'video.keyframes', label: '有缺失的关键帧视频' };
  const page = await workspace(t, 'jobs', {
    additionalCatalog: videoCatalog, readJobs: () => ({ items: [previous] }),
    reuse: { installation: 'ltx', operation: 'video.keyframes', prompt: '保持相机运动',
      media: [portrait.id, jacket.id], referenceAssets: [jacket], missingReferences: [portrait.name],
      width: 512, height: 512, frames: 121, fps: 24, steps: 11 }
  });
  await button(page, '复用设置').click();
  await prompt(page).waitFor();
  assert.equal(await page.locator('#create [data-input-role="last_frame"] .ref-name').count(), 1);
  assert.equal(await page.locator('#create [data-input-role="last_frame"] .ref-name').textContent(), jacket.name);
  await page.getByText('请添加首帧图片。', { exact: true }).waitFor();
});

test('priority: switching video workflows keeps the single source separate from fixed frames', async t => {
  const removed = [];
  const page = await workspace(t, 'create', {
    uploads: [portrait, jacket, own], additionalCatalog: videoCatalog, removeUpload: ({ id }) => removed.push(id)
  });
  const operation = page.locator('#create select[name="_operation"]');
  await operation.selectOption('video.keyframes');
  await prompt(page).fill('镜头平移');
  const first = page.getByRole('group', { name: '首帧', exact: true });
  const last = page.getByRole('group', { name: '尾帧', exact: true });
  await selectUploaded(page, portrait, first);
  await selectUploaded(page, jacket, last);
  await operation.selectOption('video.image');
  await selectUploaded(page, own);
  await operation.selectOption('video.keyframes');
  assert.equal(await first.locator('.ref-name').textContent(), portrait.name);
  assert.equal(await last.locator('.ref-name').textContent(), jacket.name);
  await operation.selectOption('video.image');
  assert.deepEqual(await page.locator('#create .ref-name').allTextContents(), [own.name]);
  assert.equal(await page.locator('#create button[type=submit]').isEnabled(), true);
  await operation.selectOption('video.keyframes');
  await button(first, '移除').click();
  await page.getByRole('link', { name: '素材库', exact: true }).click();
  await button(page, '查看 ' + portrait.name).click();
  page.once('dialog', dialog => dialog.accept());
  await button(page.getByRole('dialog'), '移除上传素材').click();
  await page.getByText('已移除上传素材。', { exact: true }).waitFor();
  assert.deepEqual(removed, [portrait.id]);
});

test('priority: old ordered keyframes migrate to fixed slots and can still be swapped', async t => {
  const page = await workspace(t, 'create', { additionalCatalog: videoCatalog });
  await page.evaluate(({ model, refs }) => {
    localStorage.setItem('turbocider.drafts.client-workflows', JSON.stringify({ create: {
      model, installation: 'ltx', operation: 'video.keyframes', prompt: '灯光渐亮', refs, roles: {},
      params: { width: 512, height: 512, steps: 11, frames: 121, fps: 24 }
    } }));
  }, { model: videoModel.id, refs: [portrait, jacket] });
  await page.reload();
  const first = page.getByRole('group', { name: '首帧', exact: true });
  const last = page.getByRole('group', { name: '尾帧', exact: true });
  assert.equal(await first.locator('.ref-name').textContent(), portrait.name);
  assert.equal(await last.locator('.ref-name').textContent(), jacket.name);
  await button(page, '对调首尾帧').click();
  await page.reload();
  assert.equal(await first.locator('.ref-name').textContent(), jacket.name);
  assert.equal(await last.locator('.ref-name').textContent(), portrait.name);
});

test('priority: partial Mac image history keeps the surviving image number and compiles it on submission', async t => {
  const sent = [];
  const page = await workspace(t, 'jobs', {
    reuse: { installation: 'turbo', operation: 'image.edit', prompt: 'Preserve image 2.',
      media: [jacket.id], referenceOrder: [null, jacket.id], referenceAssets: [jacket], missingReferences: [portrait.name],
      width: 512, height: 512, steps: 8 }, submit: request => sent.push(request)
  });
  await button(page, '复用设置').click();
  assert.match(await page.locator('#create .reference').textContent(), /参考图 2/);
  const posted = page.waitForResponse(response => response.url().endsWith('/api/studio/submit'));
  await page.locator('#create button[type=submit]').click();
  await posted;
  assert.equal(sent[0]?.prompt, 'Preserve image 1.');
  assert.deepEqual(sent[0]?.media, [jacket.id]);
});

async function peopleStudio(t, setup, rig) {
  const miniAppOrigin = 'http://people-studio.test';
  const root = path.resolve(__dirname, '../../assets/mini-apps/people-studio');
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  t.after(() => page.close());
  page.setDefaultTimeout(3500);
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin !== miniAppOrigin) return route.abort();
    if (url.pathname.startsWith('/pose-editor/')) {
      const relative = url.pathname.slice('/pose-editor/'.length);
      const file = relative.endsWith('/pose_studio_makehuman.v2.bin.gz') ? rig : path.join(root, '../pose-studio', relative);
      return route.fulfill({ path: file });
    }
    return route.fulfill({ path: path.join(root, url.pathname === '/' ? 'index.html' : url.pathname) });
  });
  await page.addInitScript(setup);
  await page.goto(miniAppOrigin + '/#studio');
  await page.locator('#wbGo').waitFor();
  return page;
}

test('People Studio attaches library results to the selected reference slot', async t => {
  const page = await peopleStudio(t, () => {
    const storage = () => JSON.parse(localStorage.getItem('library-picker-settings') || '{}');
    window.TurboCiderStorage = storage();
    window.libraryPicks = [];
    window.libraryChoice = [];
    window.TurboCider = {
      platform: 'browser',
      storage: { async set(key, value) {
        localStorage.setItem('library-picker-settings', JSON.stringify({ ...storage(), [key]: value }));
      } },
      media: { async pickFromLibrary(limit) {
        libraryPicks.push(limit);
        return libraryChoice.map(name => ({ id: name, url: '/samples/demo-person.webp', name, width: 96, height: 96 }));
      } },
      call: async () => [],
      jobs: { async list() { return []; } }
    };
  });
  const pick = type => page.locator(`[data-library-pick="${type}"]`);
  const imageFor = (slot, name) => page.waitForFunction(([slot, name]) =>
    WB._W[slot].some(ref => APP.ITEMS[ref.k]?.tcMediaID === name), [slot, name]);
  await page.evaluate(() => { libraryChoice = ['生成的人像']; });
  await pick('portrait').click();
  await imageFor('persons', '生成的人像');
  await pick('portrait').click();
  await page.waitForFunction(() => libraryPicks.length === 2);
  assert.equal(await page.locator('#wbPersons .pp').count(), 1);
  await page.locator('#wbGarmentPick').click();
  await page.evaluate(() => { libraryChoice = ['生成的服装']; });
  await pick('picker').click();
  await imageFor('garments', '生成的服装');
  assert.equal(await page.locator('#pk').isHidden(), true);
  await page.locator('#wbLocalRole').selectOption('scene');
  await page.evaluate(() => { libraryChoice = ['生成的场景']; });
  await pick('local').click();
  await imageFor('extraRefs', '生成的场景');
  await page.evaluate(() => { libraryChoice = []; });
  await pick('pose').click();
  await page.waitForFunction(() => libraryPicks.length === 5);
  assert.deepEqual(await page.evaluate(() => libraryPicks), [3, 2, 2, 8, 6]);
  assert.equal(await page.evaluate(() => WB._W.poses.length), 0);
  await page.reload();
  await imageFor('persons', '生成的人像');
  assert.equal(await page.locator('#wbPersons small').textContent(), '96×96');
  await imageFor('garments', '生成的服装');
  await imageFor('extraRefs', '生成的场景');
});

test('People Studio sizes default to the portrait and retain valid custom geometry', async t => {
  const page = await peopleStudio(t, () => {
    const key = 'geometry-draft';
    const read = () => JSON.parse(localStorage.getItem(key) || '{}');
    window.TurboCiderStorage = read();
    window.TurboCider = {
      platform: 'browser', createRequestID: () => 'geometry',
      storage: { async set(name, value) { localStorage.setItem(key, JSON.stringify({ ...read(), [name]: value })); } },
      call: async () => [], jobs: { async list() { return []; } },
      workflow: { async plan(request) { window.geometry = request.shots[0]; throw Error('Geometry recorded'); } }
    };
  });
  const ratio = page.locator('#wbAR'), size = page.locator('#wbSize'), go = page.locator('#wbGo');
  const dimensions = async text => page.getByText(text + ' 像素', {exact: true}).waitFor();
  assert.equal(await ratio.inputValue(), '1:2');
  await dimensions('384 × 768');
  await size.selectOption('1.5');
  await dimensions('576 × 1152');
  await size.selectOption('2');
  await dimensions('768 × 1536');
  await ratio.selectOption('2:1');
  await dimensions('1536 × 768');
  await ratio.selectOption('1:1');
  await dimensions('1024 × 1024');
  await size.selectOption('custom');
  assert.equal(await ratio.isEnabled(), false);
  await page.locator('#wbPrompt').fill('A fully clothed adult in a photography studio');
  await page.locator('#wbWidth').fill('671');
  assert.equal(await go.isEnabled(), false);
  assert.equal(await page.locator('#wbWidth').getAttribute('aria-invalid'), 'true');
  await page.locator('#wbWidth').fill('672');
  await page.locator('#wbHeight').fill('896');
  await dimensions('672 × 896');
  await page.reload();
  await dimensions('672 × 896');
  await go.click();
  await page.waitForFunction(() => window.geometry?.width === 672 && geometry.height === 896);
  await ratio.evaluate(select => { select.value = 'auto'; });
  await size.selectOption('1.5');
  await go.click();
  await page.waitForFunction(() => window.geometry?.matchReferenceAspect === true && geometry.canvasScale === 1.5);
  await page.setViewportSize({ width: 390, height: 844 });
  await size.selectOption('custom');
  const bounds = await page.locator('#wbCustomSize').boundingBox();
  assert.ok(bounds.x >= 0 && bounds.x + bounds.width <= 390);
});

test('People Studio creates people, round-trips 3D poses and selects the right on-demand LoRAs',
  { skip: !process.env.TURBOCIDER_POSE_STUDIO_TEST_RIG, timeout: 75_000 }, async t => {
  const page = await peopleStudio(t, () => {
    const read = (key, fallback) => JSON.parse(localStorage.getItem(key) || JSON.stringify(fallback));
    const write = (key, value) => localStorage.setItem(key, JSON.stringify(value));
    const append = (key, value) => write(key, [...read(key, []), value]);
    const next = () => { const id = read('sequence', 0) + 1; write('sequence', id); return 'fixture-' + id; };
    const image = (id, name = '创作图片') => ({ id, name, width: 512, height: 512, url: '/samples/demo-person.webp' });
    window.TurboCiderStorage = { adult: 'true', wbNoGarment: 'true', ...read('settings', {}) };
    window.TurboCider = {
      platform: 'browser', createRequestID: next,
      storage: {
        get: async key => read('settings', {})[key] || null,
        set: async (key, value) => write('settings', { ...read('settings', {}), [key]: value })
      },
      call: async (method, payload) => {
        if (method === 'models.list') return [{ id: 'qwen-image-2.1-turbo', installed: true }];
        if (method === 'materials.catalog' || method === 'adapters.list') return [];
        if (method === 'pose.assets.status') {
          const installed = read('installed', []);
          return { canManage: true, editorAvailable: true, assets: {
            mannequin: {phase:'ready'}, adapter: {phase: installed.includes('adapter') ? 'ready' : 'missing'},
            adultAdapter: {phase: installed.includes('adultAdapter') ? 'ready' : 'missing'}
          }};
        }
        if (method === 'pose.assets.download') {
          if (payload.asset === 'adultAdapter' && read('settings', {}).peopleAdultMode !== 'true') throw Error('18+ disabled');
          append('installed', payload.asset);
          return true;
        }
        if (method === 'pose.project.saveReference') { write('project-' + payload.id, payload.project); return image(payload.id); }
        if (method === 'pose.project.reference') {
          const project = read('project-' + payload.id, null);
          if (!project) throw Error('Missing project');
          return { image: image(payload.id, '3D 姿势'), project };
        }
        return [];
      },
      media: { url: id => image(id).url, get: async id => image(id), bundled: async name => image(name),
        import: async (_file, name) => image(next(), name) },
      workflow: { async plan(request) { append('plans', request); return {id:'plan'}; } },
      jobs: { async list() { return []; }, async cancel() {},
        async submit() { return read('plans', []).at(-1).shots.map(shot => {
          const id = next();
          if (read('failFinish', false)) {
            write('failFinish', false);
            return { id, state: 'failed', error: 'Fixture finishing error.' };
          }
          return { id, label: shot.label, state: 'succeeded', output: { ...image(id), width: shot.width ?? 512, height: shot.height ?? 512 },
            createdAt: Date.now(), context: shot.context, prompt: shot.prompt };
        }); } }
    };
  }, process.env.TURBOCIDER_POSE_STUDIO_TEST_RIG);
  const chosen = page.locator('#wbPo .tc-pose-kind');
  const planned = () => page.evaluate(() => JSON.parse(localStorage.getItem('plans') || '[]'));
  const latest = async () => (await planned()).at(-1);
  const installed = () => page.evaluate(() => JSON.parse(localStorage.getItem('installed') || '[]'));
  const review = kind => page.locator(`#wbStageReview[data-kind="${kind}"]`).waitFor();
  const approve = () => page.locator('#wbContinueStage').click();
  const redo = () => page.locator('#wbRedoStage').click();
  const poseLora = 'manifest.org.turbocider.pose-studio-v3@3.0.0';
  const adultLora = 'manifest.org.turbocider.people-studio-adult@1.0.0';
  assert.equal(await page.locator('#adultSw').getAttribute('aria-checked'), 'false');
  assert.equal(await page.locator('#wbNoGarment').count(), 0);
  await page.getByRole('button', { name: /选择服饰/ }).waitFor();
  assert.deepEqual(await installed(), []);
  await page.locator('#wbPo [data-pick="pose"]').click();
  await page.locator('[data-pk-type="depth"][aria-pressed="true"]').waitFor();
  await page.locator('#pkX').click();
  await page.locator('#wbCreatePerson').click();
  assert.equal(await page.locator('#wbComposerAR').inputValue(), '1:2');
  await page.locator('#wbComposerAR').selectOption('16:9');
  await page.locator('#wbComposerSize').selectOption('1.5');
  await page.getByText('1024 × 576 像素', { exact: true }).waitFor();
  await page.locator('#wbComposerPrompt').fill('长期开着摄影棚灯光的成年人物，穿运动服');
  const screenshots = process.env.TURBOCIDER_PEOPLE_STUDIO_TEST_ARTIFACTS;
  if (screenshots) {
    await fs.mkdir(screenshots, { recursive: true });
    await page.screenshot({ path: path.join(screenshots, 'person-canvas.png') });
  }
  await page.locator('#wbComposerApply').click();
  await review('person');
  assert.equal(await page.locator('#wbPersons .pp').count(), 0);
  const firstPerson = await latest();
  await redo();
  await review('person');
  const nextPerson = await latest();
  assert.equal(firstPerson.workflow, 'people.character');
  assert.notEqual(nextPerson.requestID, firstPerson.requestID);
  assert.deepEqual(nextPerson.shots[0].adapters, []);
  assert.deepEqual(nextPerson.shots.map(shot => [shot.width, shot.height]), [[1024, 576]]);
  assert.equal(await page.locator('#wbAR').inputValue(), '1:2');
  await approve();
  await page.locator('#wbPersons .pp').waitFor();
  const personID = await page.evaluate(() => WB._W.persons[0].tcMediaID);
  await page.locator('#wbCreatePerson').click();
  await page.locator('#wbComposerSize').selectOption('custom');
  await page.locator('#wbComposerWidth').fill('401');
  assert.equal(await page.locator('#wbComposerApply').isEnabled(), false);
  await page.locator('#wbComposerWidth').fill('416');
  await page.getByText('416 × 768 像素', { exact: true }).waitFor();
  assert.equal(await page.locator('#wbComposerApply').isEnabled(), true);
  await page.locator('#wbComposerCancel').click();

  await page.locator('#wbCreatePose').click();
  await page.locator('#view[data-ready=true]').waitFor({timeout: 20_000});
  assert.equal(await page.locator('#tab-generate').isVisible(), false);
  await page.locator('[data-pose="seat"]').click();
  await page.locator('#apply-project').click();
  await chosen.waitFor();
  assert.equal(await page.locator('#wbPersons .pp').count(), 1);
  assert.equal(await page.locator('#wbTwoStage').isChecked(), true);
  await page.locator('[data-edit-pose]').click();
  await page.locator('#view[data-ready=true]').waitFor({timeout: 20_000});
  await page.locator('[data-pose="wave"]').click();
  await page.locator('#apply-project').click();
  await chosen.waitFor();
  assert.equal(await chosen.count(), 1);
  await page.locator('#wbSize').selectOption('1.5');
  await page.getByText('576 × 1152 像素', {exact: true}).waitFor();
  await page.locator('#wbGo').click();
  await review('wardrobe');
  assert.equal((await planned()).length, 3);
  const first = await latest();
  assert.deepEqual(first.shots[0].references, [{ role: 'person', mediaID: personID }]);
  assert.deepEqual(first.shots[0].adapters, []);
  assert.equal(first.shots[0].fastDecode, true);
  assert.deepEqual(await installed(), []);
  const oldPreviewID = await page.evaluate(() => WB._W.results[0].tcOutput);
  await redo();
  await review('wardrobe');
  assert.notEqual((await latest()).requestID, first.requestID);
  const previewID = await page.evaluate(() => WB._W.results[0].tcOutput);
  assert.notEqual(previewID, oldPreviewID);
  await page.evaluate(() => localStorage.setItem('failFinish', 'true'));
  await approve();
  await page.locator('#wbErr').getByText(/Fixture finishing error/).waitFor();
  await page.locator('#wbRetry').click();
  await review('pose');
  const pose = (await latest()).shots[0];
  assert.deepEqual(pose.references.map(ref => ref.role), ['pose', 'person']);
  assert.equal(pose.references[1].mediaID, previewID);
  assert.match(pose.prompt, /^Replace the pose of <image 2> with the pose of <image 1>\./);
  assert.deepEqual(pose.adapters.map(item => item.id), [poseLora]);
  assert.equal(pose.fastDecode, undefined);
  assert.deepEqual([pose.width, pose.height], [576, 1152]);
  assert.deepEqual(await installed(), ['adapter']);
  const beforeBack = (await planned()).length;
  await page.locator('#wbFinishHere').click();
  await review('wardrobe');
  assert.equal((await planned()).length, beforeBack);
  assert.equal(await page.evaluate(() => WB._W.results[0].tcOutput), previewID);
  await approve();
  await review('pose');
  const previousPose = await latest();
  await redo();
  await review('pose');
  assert.notEqual((await latest()).requestID, previousPose.requestID);
  assert.equal((await latest()).shots[0].references[1].mediaID, previewID);
  const finalID = await page.evaluate(() => WB._W.results.at(-1).tcOutput);
  await approve();
  await page.getByRole('heading', { name: '第 2 步 · 成图' }).waitFor();
  assert.deepEqual(await page.evaluate(() => JSON.parse(JSON.parse(localStorage.getItem('settings')).wbKeptPreviews)), [personID, finalID]);
  assert.equal(await page.locator('#wbRes [data-ri]').count(), 2);

  await page.locator('#adultSw').click();
  await page.locator('#ageY').click();
  const adultAsset = page.locator('[data-wb-resource="adultAdapter"]');
  await adultAsset.getByText(/尚未下载/).waitFor();
  assert.deepEqual(await installed(), ['adapter']);
  await page.locator('#wbCreatePerson').click();
  await page.locator('#wbComposerAdapterNotice').getByText(/尚未下载/).waitFor();
  assert.equal(await page.locator('#wbComposerAR').inputValue(), '16:9');
  await page.locator('#wbComposerCancel').click();
  await page.locator('#wbTwoStage').uncheck();
  await adultAsset.waitFor({ state: 'hidden' });
  const onePass = (await planned()).length;
  await page.locator('#wbGo').click();
  await page.waitForFunction(n => JSON.parse(localStorage.getItem('plans')).length > n && !WB._W.busy, onePass);
  assert.deepEqual((await latest()).shots[0].adapters.map(item => item.id), [poseLora]);
  assert.equal((await latest()).adultMode, undefined);
  assert.deepEqual(await installed(), ['adapter']);
  await page.locator('#wbTwoStage').check();
  await page.locator('#wbSize').selectOption('2');
  await page.locator('#wbGo').click();
  await review('wardrobe');
  const mature = await latest();
  assert.equal(mature.adultMode, true);
  assert.equal(mature.shots.length, 1);
  assert.doesNotMatch(mature.shots[0].prompt, /nude|remove the clothing/i);
  assert.deepEqual(mature.shots[0].adapters.map(item => item.id), [adultLora]);
  assert.deepEqual([mature.shots[0].width, mature.shots[0].height], [768, 1536]);
  assert.deepEqual(await installed(), ['adapter', 'adultAdapter']);
  await approve();
  await review('pose');
  assert.deepEqual((await latest()).shots[0].adapters.map(item => item.id), [poseLora]);
  assert.equal((await latest()).adultMode, undefined);
  await approve();
  await page.locator('#adultSw').click();
  await page.locator('#wbPo [data-rm="pose"]').click();
  assert.equal(await page.locator('#adultSw').getAttribute('aria-checked'), 'false');

  await page.locator('#wbPo [data-pick="pose"]').click();
  await page.locator('[data-pk-type="depth"][aria-pressed="true"]').waitFor();
  await page.locator('#pkG button[data-k]').first().click();
  await page.locator('#pkDone').click();
  await page.locator('#wbPo [data-type="depth"]').waitFor();
  await page.locator('[data-wb-resource=adapter]').waitFor();
  assert.equal(await page.locator('#wbTwoStage').isChecked(), true);
  await page.locator('#wbFastStage').uncheck();
  await page.locator('#wbTwoStage').uncheck();
  const beforeSingle = (await planned()).length;
  await page.locator('#wbGo').click();
  await page.waitForFunction(n => JSON.parse(localStorage.getItem('plans')).length > n && !WB._W.busy, beforeSingle);
  const singleDepth = await latest();
  assert.equal(singleDepth.adultMode, undefined);
  assert.deepEqual(singleDepth.shots[0].references.map(ref => ref.role), ['depth', 'person']);
  assert.deepEqual(singleDepth.shots[0].adapters.map(item => item.id), [poseLora]);
  assert.equal(singleDepth.shots[0].fastDecode, undefined);

  await page.locator('#wbPersons [data-rmp]').click();
  await page.locator('#wbTwoStage').check();
  await page.locator('#wbGo').click();
  await review('wardrobe');
  const firstDepth = await latest();
  assert.match(firstDepth.shots[0].prompt, /^Create a full-body studio photograph/);
  assert.deepEqual(firstDepth.shots[0].references, []);
  assert.deepEqual(firstDepth.shots[0].adapters, []);
  const depthSource = await page.evaluate(() => WB._W.results[0].tcOutput);
  await approve();
  await review('pose');
  const lastDepth = await latest();
  assert.deepEqual(lastDepth.shots[0].references.map(ref => ref.role), ['depth', 'person']);
  assert.equal(lastDepth.shots[0].references[1].mediaID, depthSource);
  assert.deepEqual(lastDepth.shots[0].adapters.map(item => item.id), [poseLora]);
  await page.locator('#wbFinishHere').click();
  await review('wardrobe');
  await page.locator('#wbFinishHere').click();
  await page.locator('#toast.on').filter({ hasText: '已保留服饰预览' }).waitFor();
});

test('People Studio switches between wardrobe photos and text, and restores the confirmed settings', async t => {
  const page = await peopleStudio(t, () => {
    window.plannedShots = [];
    const read = () => JSON.parse(localStorage.getItem('peopleSettings') || '{}');
    window.TurboCiderStorage = { ...read(), wbTurboAdapters: JSON.stringify([{ id: 'appearance', strength: 0.7 }]) };
    const asset = id => ({ id, name: id, url: '/samples/demo-person.webp', width: 384, height: 768 });
    window.TurboCider = {
      platform: 'browser', createRequestID: () => `job-${plannedShots.length}`,
      storage: { async set(key, value) { localStorage.setItem('peopleSettings', JSON.stringify({ ...read(), [key]: value })); } },
      call: async method => method === 'models.list' ? [{ id: 'qwen-image-2.1-turbo', installed: true }] :
        method === 'pose.assets.status' ? { canManage: true, assets: { adapter: {phase: 'ready'} } } : [],
      media: { bundled: async name => asset(name), get: async id => asset(id), import: async (_file, name) => asset(name) },
      workflow: { async plan(request) { plannedShots.push(request.shots[0]); return { id: request.requestID }; } },
      jobs: { async list() { return []; }, async submit(id) {
        const shot = plannedShots.at(-1);
        return [{ id, state: 'succeeded', output: asset(id), createdAt: Date.now(), context: shot.context, prompt: shot.prompt }];
      } }
    };
  });
  const review = kind => page.locator(`#wbStageReview[data-kind="${kind}"]`).waitFor();
  const confirm = () => page.locator('#wbContinueStage').click();
  await page.locator('#wbExample').click();
  await page.locator('#wbPo .pick').waitFor();
  await page.locator('#wbGo').click();
  await review('wardrobe');
  const first = await page.evaluate(() => plannedShots[0]);
  assert.deepEqual(first.adapters, []);
  assert.deepEqual(first.references.map(ref => ref.role), ['person', 'garment']);
  assert.match(first.prompt, /^Dress the person in the reference garments/);
  assert.doesNotMatch(first.prompt, /pose|posture|姿势/i);
  await confirm();
  await review('pose');
  const finish = await page.evaluate(() => plannedShots[1]);
  assert.deepEqual(finish.adapters.map(adapter => adapter.id), ['manifest.org.turbocider.pose-studio-v3@3.0.0']);
  assert.equal(finish.references.some(ref => ref.role === 'garment'), false);
  assert.equal(finish.references.find(ref => ref.role === 'person').mediaID, 'job-0');
  assert.match(finish.prompt, /pose/i);
  await confirm();

  const description = 'a moss-green linen jacket with a cream shirt';
  const typeWardrobe = async () => {
    await page.locator('#wbCreateGarment').click();
    await page.getByRole('dialog', { name: '创作服饰' }).waitFor();
    await page.locator('#wbComposerPrompt').fill(description);
  };
  const screenshotDir = process.env.TURBOCIDER_PEOPLE_STUDIO_TEST_ARTIFACTS;
  await typeWardrobe();
  if (screenshotDir) {
    await fs.mkdir(screenshotDir, { recursive: true });
    await page.screenshot({ path: path.join(screenshotDir, 'wardrobe-composer.png') });
  }
  await page.locator('#wbComposerApply').click();
  await page.locator('#wbG .tc-wardrobe-text').waitFor();
  assert.equal(await page.locator('#wbG .pick').count(), 0);
  await page.reload();
  await page.locator('#wbG .tc-wardrobe-text').waitFor();
  assert.match(await page.locator('#wbG').textContent(), /moss-green linen/);
  await page.locator('#wbGo').click();
  await review('wardrobe');
  const textShot = await page.evaluate(() => plannedShots[0]);
  assert.deepEqual(textShot.references.map(ref => ref.role), ['person']);
  assert.match(textShot.prompt, /moss-green linen/);
  await confirm();
  await review('pose');
  const poseShot = await page.evaluate(() => plannedShots[1]);
  assert.doesNotMatch(poseShot.prompt, /moss-green linen/);
  if (screenshotDir) await page.screenshot({ path: path.join(screenshotDir, 'pose-review.png') });
  await confirm();
  await page.waitForFunction(() => !WB._W.busy);
  const restored = await page.evaluate(async () => {
    const result = WB._W.results.at(-1);
    return { errors: await WB.restoreRecord(result), wardrobe: WB._W.wardrobeText };
  });
  assert.deepEqual(restored, { errors: [], wardrobe: description });
  await page.locator('#wbGFile').setInputFiles(personFiles('new-jacket.png'));
  await page.locator('#wbG .pick').waitFor();
  assert.equal(await page.locator('#wbG .tc-wardrobe-text').count(), 0);
  await page.setViewportSize({ width: 390, height: 844 });
  await typeWardrobe();
  const composerBounds = await page.locator('#wbComposer').boundingBox();
  assert.ok(composerBounds.x >= 0 && composerBounds.x + composerBounds.width <= 390);
  await page.locator('#wbComposerCancel').click();
  await page.locator('#wbG .pick').waitFor();
});

test('priority: People Studio checks staged task counts before resolving references or planning', async t => {
  const page = await peopleStudio(t, () => {
    window.plannedBatches = [];
    window.boundReferences = 0;
    window.TurboCider = {
      platform: 'browser',
      storage: { async set() {} },
      call: async action => action === 'models.list' ? [{ id: 'qwen-image-2.1-turbo', installed: true }] : [],
      media: { async bundled(name) { window.boundReferences++; return { id: name }; } },
      jobs: { async list() { return []; } },
      createRequestID: () => crypto.randomUUID?.() ?? 'fixture',
      workflow: { async plan(request) { window.plannedBatches.push(request); throw Error('Fixture stops after planning.'); } }
    };
  });
  await page.locator('#wbExample').click();
  await page.locator('#wbAllAng').click();
  await page.locator('#wbN').selectOption('4');
  const staged = page.locator('#wbTwoStage'), go = page.locator('#wbGo');
  await staged.check();
  assert.equal(await go.isEnabled(), false);
  await page.getByText('16 个任务', { exact: true }).waitFor();
  await page.getByText(/单批最多 12 个任务/).waitFor();
  assert.equal(await page.locator('#wbEst').textContent(), '将生成 8 张');
  await page.evaluate(() => document.querySelector('#wbGo').onclick());
  assert.deepEqual(await page.evaluate(() => [boundReferences, plannedBatches.length]), [0, 0]);
  await staged.uncheck();
  assert.equal(await go.isEnabled(), true);
  await page.getByText('8 个任务', { exact: true }).waitFor();
  await staged.check();
  await button(page, '拼一张').click();
  assert.equal(await go.isEnabled(), true);
  await page.getByText('8 个任务', { exact: true }).waitFor();
  await button(page, '分开出').click();
  assert.equal(await go.isEnabled(), false);
  await page.locator('#wbN').selectOption('3');
  await page.getByText('12 个任务', { exact: true }).waitFor();
  await go.click();
  await page.waitForFunction(() => window.plannedBatches.length === 1);
  assert.equal(await page.evaluate(() => plannedBatches[0].shots.length), 6);
});

test('People Studio retry recovers a job when the Mac queued it but the submit response was lost', async t => {
  const page = await peopleStudio(t, () => {
    const planned = new Map(), queued = new Map();
    let nextRequest = 0;
    let loseResponse = true;
    window.failNextGeneration = false;
    window.plannedRequests = [];
    window.queuedIDs = [];
    window.TurboCider = {
      platform: 'browser',
      storage: { async set() {} },
      call: async () => [],
      createRequestID: () => `request-${++nextRequest}`,
      workflow: { async plan(request) {
        plannedRequests.push(request);
        const id = `plan-${plannedRequests.length}`;
        planned.set(id, request.requestID);
        return { id };
      } },
      jobs: {
        async submit(id) {
          const requestID = planned.get(id);
          if (!queued.has(requestID)) {
            const job = { id: `job-${queued.size + 1}`, createdAt: Date.now(),
              model: 'qwen-image-2.1-turbo', prompt: 'A portrait', ...(failNextGeneration
                ? { state: 'failed', error: 'Fixture generation failed.' }
                : { state: 'succeeded', output: { id: 'result', url: '/samples/demo-person.webp' } }) };
            window.failNextGeneration = false;
            queued.set(requestID, job);
            queuedIDs.push(job.id);
          }
          if (loseResponse) {
            loseResponse = false;
            throw new TypeError('The Mac connection was interrupted after queueing.');
          }
          return [queued.get(requestID)];
        },
        async list() { return [...queued.values()]; }
      }
    };
  });
  await page.locator('#wbPrompt').fill('A portrait');
  await page.locator('#wbGo').click();
  await page.locator('#wbRetry').click();
  await page.waitForFunction(() => WB._W.results.length === 1);
  const [first, recovered] = await page.evaluate(() => plannedRequests);
  assert.deepEqual(recovered, first);
  assert.deepEqual(await page.evaluate(() => queuedIDs), ['job-1']);
  assert.equal(await page.evaluate(() => WB._W.results[0].tcID), 'job-1');

  await page.evaluate(() => { window.failNextGeneration = true; });
  await page.locator('#wbGo').click();
  await page.locator('#wbErr').getByText('Fixture generation failed.').waitFor();
  await page.locator('#wbRetry').click();
  await page.waitForFunction(() => WB._W.results[0]?.tcID === 'job-3');
  assert.deepEqual(await page.evaluate(() => plannedRequests.map(request => request.requestID)),
    ['request-1', 'request-1', 'request-2', 'request-3']);
});

async function personImports(t) {
  return peopleStudio(t, () => {
    window.importedNames = [];
    const pending = new Promise(resolve => { window.finishSlowImport = resolve; });
    window.TurboCider = {
      platform: 'browser',
      storage: { async set() {} },
      call: async () => [],
      media: { async import(file, name) {
        window.importedNames.push(name);
        if (name === 'slow.png') await pending;
        return { id: name, url: '/samples/demo-person.webp', width: 96, height: 96, name };
      } },
      jobs: { async list() { return []; } }
    };
  });
}

function personFiles(...names) {
  return names.map(name => ({ name, mimeType: 'image/png', buffer: Buffer.from('isolated fixture') }));
}

test('People Studio keeps its three-portrait limit across overlapping file imports', async t => {
  const page = await personImports(t);
  const input = page.locator('#wbFile'), portraits = page.locator('#wbPersons .pp');
  await input.setInputFiles(personFiles('one.png', 'two.png'));
  await portraits.nth(1).waitFor();
  await input.setInputFiles(personFiles('slow.png'));
  await page.waitForFunction(() => importedNames.includes('slow.png'));
  try {
    await input.setInputFiles(personFiles('four.png'));
    await page.waitForFunction(() => document.querySelectorAll('#wbPersons .pp').length === 3);
  } finally { await page.evaluate(() => finishSlowImport()); }
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await portraits.count(), 3);
});

test('People Studio clearing the board keeps a pending upload out of the new draft', async t => {
  const page = await personImports(t);
  const input = page.locator('#wbFile'), portraits = page.locator('#wbPersons .pp');
  await input.setInputFiles(personFiles('original.png'));
  await portraits.first().waitFor();
  await input.setInputFiles(personFiles('slow.png'));
  await page.waitForFunction(() => importedNames.includes('slow.png'));
  try {
    await page.locator('#wbClearAll').click();
    assert.equal(await portraits.count(), 0);
  } finally { await page.evaluate(() => finishSlowImport()); }
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await portraits.count(), 0);
});
