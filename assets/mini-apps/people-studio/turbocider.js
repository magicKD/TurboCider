'use strict';
(() => {
  const host = window.TurboCider;
  if (!host) return;
  const browser = host.platform === 'browser';
  const settings = Object.assign(Object.create(null), window.TurboCiderStorage || {});
  const get = key => {
    try { return JSON.parse(settings[key] ?? 'null'); } catch { return null; }
  };
  const set = (key, value) => {
    settings[key] = JSON.stringify(value);
    void host.storage.set(key, settings[key]).catch(error => console.error(error.message));
  };
  const turbo = 'qwen-image-2.1-turbo';
  const baseQwen = 'qwen-image-2.1';
  const modelNames = {
    [turbo]: 'Qwen Image 2.1 Turbo · 8 步',
    [baseQwen]: 'Qwen Image 2.1 · BF16 · 40 步',
    'flux2-klein-4b': 'FLUX.2 Klein 4B · 4 步'
  };
  const referenceHelp = {
    [turbo]: '参考图默认按原比例缩放，每次生成共享 512×512 像素预算。',
    [baseQwen]: '参考图默认使用标准 1024 编码，提交时会检查本机内存预算。',
    'flux2-klein-4b': '参考图由 FLUX 按画幅缩放，保留输入顺序。'
  };
  const maxBatchTasks = 12;
  const batchLimitMessage = `单批最多 ${maxBatchTasks} 个任务，请减少每个姿势的出图数量。`;
  const dimensions = {
    '1:2': [384, 768], '2:3': [384, 576], '3:4': [416, 544], '9:16': [384, 672],
    '4:3': [544, 416], '16:9': [672, 384], '2:1': [768, 384]
  };
  const roleByType = { pose: 'pose', depth: 'depth', expr: 'expression', hair: 'hairstyle',
    scene: 'scene', light: 'lighting', prop: 'prop', furn: 'furniture' };
  const blobIDs = new WeakMap();
  const bundled = new Map();
  const cache = new Map();
  const qwenOverrides = new Map();
  const pendingSubmissions = new WeakMap();
  let visibleHistory = [];
  let settingsOpen = false;
  let modelPickerUpdate = null;
  let selectedModel;
  let refreshModelPicker;
  let qwenDialogRequest = 0;

  const isQwen = model => model?.engine === baseQwen || model?.engine === turbo;

  function modelSelection() {
    return selectedModel ? { engine: selectedModel.engine, workbenchInstallationID: selectedModel.id } : { engine: turbo };
  }

  function modelTitle() {
    if (browser) return modelNames[turbo];
    return selectedModel?.title ?? (selectedModel === null ? '未安装兼容的图片模型' : '本机模型');
  }

  const adapterKey = engine => engine === turbo ? 'wbTurboAdapters' : 'wbAdapters-' + engine;

  async function asBlob(value, signal) {
    if (value instanceof Blob) return value;
    const response = await fetch(value, { signal });
    if (!response.ok) throw new Error('无法读取本机图片。');
    return response.blob();
  }

  async function importImage(blob, name) {
    if (blobIDs.has(blob)) return blobIDs.get(blob);
    const value = await host.media.import(blob, name);
    blobIDs.set(blob, value);
    return value;
  }

  async function bind(ref, item) {
    if (ref.tcMediaID || item?.tcMediaID) return ref.tcMediaID || item.tcMediaID;
    if (ref.blob) return (await importImage(ref.blob, ref.name)).id;
    const view = item?.angles?.[ref.ai ?? item.ai];
    const materialID = view?.materialID || item?.materialID;
    if (materialID) return (await host.call('materials.claim', { id: materialID })).id;
    const path = view?.i || item?.i;
    if (!path) throw new Error('有参考图已不可用，请重新选择。');
    if (!bundled.has(path)) bundled.set(path, await host.media.bundled(path.replace(/^\//, '')));
    return bundled.get(path).id;
  }

  function imageURL(id) {
    if (!id) return null;
    return host.media.url?.(id) ?? `tcapp://${location.hostname}/_media/${id}`;
  }

  function shotGroups(batch, job, items) {
    return [
      ['persons', batch.persons, () => 'person'],
      ['garments', batch.garments, () => 'garment'],
      ['poses', job.set, ref => roleByType[items[ref.k]?.type] || 'pose'],
      ['exprs', batch.exprs, () => 'expression'],
      ['extraRefs', batch.extraRefs, ref => roleByType[items[ref.k]?.type] || 'reference']
    ];
  }

  function workflowFor(batch) {
    if (batch.garments.length && batch.jobs.some(job => job.set.length)) return 'people.outfit-pose';
    if (batch.persons.length && batch.garments.length) return 'people.outfit';
    if (batch.jobs.some(job => job.set.length)) return 'people.pose';
    return 'people.compose';
  }

  async function prepareSubmission(batch, items, signal) {
    const count = batch.jobs.reduce((total, job) => total + (job.stages ? 2 : 1), 0);
    if (count > maxBatchTasks) throw new Error(batchLimitMessage);
    const modelError = await (selectedModel === undefined && refreshModelPicker ? refreshModelPicker() : modelPickerUpdate);
    if (modelError) throw modelError;
    signal.throwIfAborted();
    if (selectedModel === null) throw new Error('请在工作台的「模型」中选择已安装的图片模型。');
    const selection = modelSelection();
    const override = qwenOverrides.get(selection.workbenchInstallationID);
    showOptimizationStatus();
    const shots = [];
    const displayIndices = [];
    const [width, height] = dimensions[batch.ar] || [512, 512];
    const canvas = batch.ar === 'auto' ? { matchReferenceAspect: true } : { width, height };
    const adapters = get(adapterKey(selection.engine)) || [];
    const shotSettings = { ...canvas, adapters, ...(selection.engine === turbo ? { referencePixelBudget: 512 * 512 } : {}) };
    const workflow = workflowFor(batch);
    let layered = false;
    for (const job of batch.jobs) {
      const groups = {};
      const inputs = { ar: batch.ar, lang: batch.lang, bm: batch.bm };
      for (const [key, group, role] of shotGroups(batch, job, items)) {
        const references = groups[key] = [];
        inputs[key] = [];
        for (const ref of group) {
          signal.throwIfAborted();
          const item = items[ref.k];
          const mediaID = await bind(ref, item);
          references.push({ role: role(ref), mediaID });
          inputs[key].push({ k: ref.k, ai: ref.ai, name: ref.name, w: ref.w, h: ref.h, mediaID,
            ...(item?.materialSource ? { sourceCollection: item.type, sourceTitle: item.ti || item.zh } : {}) });
        }
      }
      const recipe = { mode: batch.mode, inputs, prompt: job.prompt, orig: job.soft ? job.original : null, neutral: job.soft };
      const canSplit = !!job.stages;
      if (canSplit) {
        layered = true;
        const dependency = shots.length;
        shots.push({
          ...shotSettings,
          references: [...groups.persons, ...groups.poses, ...groups.exprs, ...groups.extraRefs],
          prompt: job.stages.pose + '\nMaintain the clothing from the person reference.',
          label: job.label ? `${job.label} · 姿势与场景` : '姿势与场景',
          context: JSON.stringify({ ...recipe, intermediate: true })
        });
        displayIndices.push(shots.length);
        shots.push({
          ...shotSettings,
          references: [{ role: 'person', shotIndex: dependency }, ...groups.garments],
          prompt: job.stages.garment + '\nKeep the pose, expression, framing and scenery of the first image.',
          label: job.label ? `${job.label} · 换装` : '换装',
          context: JSON.stringify(recipe)
        });
      } else {
        displayIndices.push(shots.length);
        shots.push({ ...shotSettings, prompt: job.prompt, references: Object.values(groups).flat(), label: job.label,
          context: JSON.stringify(recipe) });
      }
    }
    const request = { requestID: host.createRequestID(),
      workflow: layered ? `${workflow}.staged` : workflow, ...selection, shots,
      ...(override ? { qwenOptimizationOverride: override } : {}) };
    return { request, displayIndices };
  }

  async function submit(batch, items, signal) {
    const submission = pendingSubmissions.get(batch) || await prepareSubmission(batch, items, signal);
    const { request, displayIndices } = submission;
    signal.throwIfAborted();
    let plan;
    try {
      plan = await host.workflow.plan(request);
    } catch (error) {
      if (error.code === 'modelMissing' && request.workbenchInstallationID) void refreshModelPicker();
      throw error;
    }
    signal.throwIfAborted();
    const notes = (plan.jobs ?? []).map(job => (job.optimizationNotes ?? []).join('，'));
    showOptimizationStatus(notes.every(note => note === notes[0]) ? notes[0] :
      notes.map((note, index) => note ? `任务 ${index + 1}：${note}。` : '').join(' '));
    // A lost reply can leave the batch queued. Replan the same request on retry to recover its jobs.
    pendingSubmissions.set(batch, submission);
    const jobs = await host.jobs.submit(plan.id);
    pendingSubmissions.delete(batch);
    const cancel = () => Promise.allSettled(jobs.map(job => host.jobs.cancel(job.id)));
    if (signal.aborted) await cancel();
    else signal.addEventListener('abort', cancel, { once: true });
    signal.throwIfAborted();
    return displayIndices.map(index => jobs[index]);
  }

  async function wait(initial, signal, status) {
    let job = initial;
    let delay = browser ? 1050 : 550;
    while (!['succeeded', 'failed', 'cancelled', 'interrupted'].includes(job.state)) {
      signal.throwIfAborted();
      status(job);
      await new Promise(resolve => setTimeout(resolve, delay));
      signal.throwIfAborted();
      try {
        job = await host.jobs.get(job.id);
        delay = browser ? 1050 : 550;
      } catch (error) {
        if (!browser || !(error instanceof TypeError)) throw error;
        delay = Math.min(6000, delay * 2);
      }
    }
    signal.throwIfAborted();
    if (job.state !== 'succeeded' || !job.output) throw new Error(job.error || '本机任务未完成。');
    return job;
  }

  function record(job) {
    let recipe = {};
    try { recipe = JSON.parse(job.context || '{}'); } catch {}
    const inputs = recipe.inputs;
    const source = inputs?.persons?.[0];
    return {
      t: job.createdAt, tcID: job.id, tcOutput: job.output.id, prov: 'local',
      model: modelNames[job.model] ?? modelNames[turbo], mode: recipe.mode || 'gen', label: job.label, prompt: job.prompt,
      orig: recipe.orig || recipe.prompt, neutral: recipe.neutral, inputs, intermediate: !!recipe.intermediate,
      width: job.output.width, height: job.output.height, referencePixels: job.referencePixels,
      before: imageURL(source?.mediaID), after: job.output.url
    };
  }

  async function history() {
    const hidden = new Set(get('wbHiddenJobs') || []);
    visibleHistory = (await host.jobs.list())
      .filter(job => job.state === 'succeeded' && job.output && !hidden.has(job.id))
      .map(job => cache.get(job.id) || record(job))
      .filter(rec => !rec.intermediate);
    return visibleHistory;
  }

  async function transaction(_mode, fn) {
    let result;
    const hide = entries => set('wbHiddenJobs', [...new Set([...(get('wbHiddenJobs') || []), ...entries])].slice(-500));
    const store = {
      getAll: () => { result = history(); },
      delete: t => hide(visibleHistory.filter(item => item.t === t).map(item => item.tcID)),
      put: rec => {
        if (!rec.tcID) return;
        set('wbHiddenJobs', (get('wbHiddenJobs') || []).filter(id => id !== rec.tcID));
      },
      clear: () => hide(visibleHistory.map(item => item.tcID))
    };
    fn(store);
    return result;
  }

  function setupModelPicker() {
    if (browser) return;
    const picker = document.querySelector('#wbTurboModel');
    const status = document.querySelector('#wbTurboModelStatus');
    const adapterHint = document.querySelector('#wbTurboAdapterHint');
    const optimizationButton = document.querySelector('#wbQwenOptimization');
    document.querySelector('#wbLocalModel').hidden = false;
    document.querySelector('#wbCfg').hidden = true;
    document.querySelector('#wbCfg2').hidden = true;
    document.querySelector('#wbLocalSettings').onclick = settingsDialog;
    optimizationButton.onclick = qwenOptimizationDialog;
    let generating = false;

    async function update(choice) {
      status.textContent = '';
      status.hidden = true;
      try {
        if (choice === 'directory') await host.call('models.chooseTurbo');
        const { choices, selected } = choice && choice !== 'directory'
          ? await host.call('models.selectWorkbench', { id: choice })
          : await host.call('models.workbenchChoices');
        const options = choices.map(model => new Option(model.title, model.id));
        if (!options.length) {
          const empty = new Option('未安装兼容的图片模型', '');
          empty.disabled = true;
          options.push(empty);
        }
        picker.replaceChildren(...options, new Option('选择 Turbo 模型目录…', 'directory'));
        selectedModel = choices.find(model => model.id === selected) ?? null;
        optimizationButton.hidden = !isQwen(selectedModel);
        showOptimizationStatus();
        picker.value = selectedModel?.id ?? '';
        picker.title = picker.selectedOptions[0]?.textContent ?? '';
        document.querySelector('#tgProv').textContent = modelTitle();
        adapterHint.hidden = true;
        const selection = modelSelection();
        const active = get(adapterKey(selection.engine)) || [];
        if (selectedModel && active.length) {
          const compatible = new Set((await host.call('adapters.list', selection)).map(item => item.id));
          adapterHint.hidden = active.every(item => compatible.has(item.id));
        }
      } catch (error) {
        picker.value = selectedModel?.id ?? '';
        status.textContent = error.message;
        status.hidden = false;
        return error;
      }
      return null;
    }

    function refresh(choice) {
      if (!modelPickerUpdate) {
        picker.disabled = optimizationButton.disabled = true;
        modelPickerUpdate = update(choice).finally(() => {
          modelPickerUpdate = null;
          picker.disabled = generating;
          optimizationButton.disabled = generating;
        });
      }
      return modelPickerUpdate;
    }

    picker.onchange = () => { void refresh(picker.value); };
    refreshModelPicker = refresh;
    void refresh();
    return {
      refresh,
      setBusy(busy) {
        generating = busy;
        picker.disabled = busy || !!modelPickerUpdate;
        optimizationButton.disabled = picker.disabled;
      }
    };
  }

  function showOptimizationStatus(message = '') {
    if (!isQwen(selectedModel)) message = '';
    const status = document.querySelector('#wbQwenOptimizationStatus');
    status.textContent = message || (qwenOverrides.has(selectedModel?.id) ? '当前模型使用临时覆盖' : '');
    status.hidden = !status.textContent;
  }

  async function qwenOptimizationDialog() {
    const model = selectedModel;
    const dialog = document.querySelector('#tcQwenOptimization');
    if (!isQwen(model) || dialog.open) return;
    const request = ++qwenDialogRequest;
    const isCurrent = () => request === qwenDialogRequest && dialog.open && selectedModel?.id === model.id;
    const source = document.querySelector('#tcQwenOptimizationSource');
    const mode = document.querySelector('#tcQwenOptimizationMode');
    const ditCache = document.querySelector('#tcQwenDiTCache');
    const refSize = document.querySelector('#tcQwenReferenceSize');
    const weight = document.querySelector('#tcQwenWeightCache');
    const unavailable = document.querySelector('#tcQwenUnavailable');
    const save = document.querySelector('#tcSaveQwenOptimization');
    document.querySelector('#tcCloseQwenOptimization').onclick = () => dialog.close();
    document.querySelector('#tcQwenOptimizationModel').textContent = model.title;
    source.textContent = '正在读取图片编辑配置…';
    unavailable.hidden = true;
    mode.disabled = ditCache.disabled = refSize.disabled = weight.disabled = save.disabled = true;
    dialog.showModal();
    try {
      const { inherited, supportsWeightStreaming } = await host.call('models.qwenOptimization', {
        workbenchInstallationID: model.id
      });
      if (!isCurrent()) return;
      const turboModel = model.engine === turbo;
      const previous = qwenOverrides.get(model.id);
      const defaults = { ditCache: 'off', referenceSize: 1024, weightCacheMiB: 0 };
      const following = { ...defaults, ...inherited };
      let temporary = { ...following, ...previous };
      mode.value = previous ? 'temporary' : 'follow';
      refSize.options[0].textContent = turboModel ? '共享 512×512 像素预算' : '标准 1024';
      document.querySelector('#tcQwenDiTHelp').textContent = turboModel
        ? 'Turbo 的八步配方不支持复用中间计算。'
        : '实验选项，可能改变细节。需要 512×512 画布，最多三张参考图和一个普通 LoRA。';
      document.querySelector('#tcQwenReferenceHelp').textContent = supportsWeightStreaming
        ? '快速 512 需要 512×512 画布和分阶段加载。流式任务继续使用 Turbo 的共享预算。'
        : '快速 512 需要 512×512 画布，并可能减少参考图细节。';
      document.querySelector('#tcQwenWeightSettings').hidden = !turboModel && !following.weightCacheMiB;
      document.querySelector('#tcQwenWeightHelp').textContent = supportsWeightStreaming
        ? '跟随同一权重的模型加载设置。仅用于无 LoRA 的 ConvRot 流式任务。0 为默认，可填 1024–16384。'
        : '此安装没有工作台所需的 Turbo ConvRot 流式路线，无法应用流式权重缓存。';
      const reasons = (inherited?.unavailable ?? []).map(reason => {
        const li = document.createElement('li');
        li.textContent = reason;
        return li;
      });
      unavailable.replaceChildren(...reasons);
      unavailable.hidden = reasons.length === 0;

      function render() {
        const overriding = mode.value === 'temporary';
        const values = overriding ? temporary : following;
        source.textContent = overriding ? '以下选项仅应用到当前权重的工作台任务。' :
          inherited ? '已读取创作页中同一安装的配置。' : '图片编辑尚未保存此安装的配置，使用工作台默认值。';
        ditCache.value = turboModel ? 'off' : values.ditCache;
        refSize.value = values.referenceSize;
        weight.value = values.weightCacheMiB;
        ditCache.disabled = !overriding || turboModel;
        refSize.disabled = !overriding;
        weight.disabled = !overriding || !supportsWeightStreaming;
      }

      mode.onchange = () => {
        if (mode.value === 'follow' && (!supportsWeightStreaming || weight.checkValidity())) {
          temporary = { ditCache: ditCache.value, referenceSize: Number(refSize.value), weightCacheMiB: weight.valueAsNumber };
        }
        render();
      };
      save.onclick = () => {
        if (!isCurrent()) return;
        if (mode.value === 'follow') {
          qwenOverrides.delete(model.id);
        } else {
          const value = weight.valueAsNumber;
          if (supportsWeightStreaming && (!Number.isInteger(value) || value !== 0 && (value < 1024 || value > 16384))) {
            source.textContent = '请输入 0 或 1024–16384 之间的整数。';
            weight.focus();
            return;
          }
          qwenOverrides.set(model.id, { referenceSize: Number(refSize.value),
            ...(!turboModel ? { ditCache: ditCache.value } : {}),
            ...(supportsWeightStreaming ? { weightCacheMiB: value } : {}) });
        }
        showOptimizationStatus();
        dialog.close();
      };
      render();
      mode.disabled = save.disabled = false;
    } catch (error) { if (isCurrent()) source.textContent = error.message; }
  }

  async function settingsDialog() {
    if (settingsOpen) return;
    settingsOpen = true;
    const dialog = document.querySelector('#tcSettings');
    const status = document.querySelector('#tcModelStatus');
    const references = document.querySelector('#tcReferenceInfo');
    const list = document.querySelector('#tcAdapters');
    const save = document.querySelector('#tcSaveAdapters');
    dialog.showModal();
    const update = async () => {
      list.replaceChildren();
      try {
        await (selectedModel === undefined && refreshModelPicker ? refreshModelPicker() : modelPickerUpdate);
        const selection = modelSelection();
        const installed = browser ? (await host.call('models.list')).find(item => item.id === turbo)?.installed : !!selectedModel;
        status.textContent = installed ? selectedModel?.title ?? modelNames[turbo]
          : browser ? '请在 Mac 的 TurboCider 中选择 Qwen Image 2.1 Turbo 模型目录。' : '请在工作台的「模型」中选择已安装的图片模型。';
        references.textContent = installed ? referenceHelp[selection.engine] : '';
        if (!installed) return;
        const adapters = await host.call('adapters.list', selection);
        if (!adapters.length) {
          const empty = document.createElement('p');
          empty.textContent = '在 TurboCider 的「模型」中导入 LoRA 后，兼容项会显示在这里。';
          list.append(empty);
        }
        const key = adapterKey(selection.engine);
        const active = new Map((get(key) || []).map(adapter => [adapter.id, adapter.strength]));
        const selections = [];
        for (const item of adapters) {
          const label = document.createElement('label');
          const check = document.createElement('input');
          const strength = document.createElement('input');
          check.type = 'checkbox';
          check.checked = active.has(item.id);
          strength.type = 'number'; strength.min = -8; strength.max = 8; strength.step = 0.1;
          strength.value = active.get(item.id) ?? item.strength;
          strength.setAttribute('aria-label', item.name + ' 强度');
          label.append(check, document.createTextNode(item.name));
          const row = document.createElement('div');
          row.className = 'tc-adapter';
          row.append(label, strength);
          list.append(row);
          selections.push({ item, check, strength });
        }
        save.onclick = () => {
          const chosen = selections.filter(row => row.check.checked);
          if (chosen.length > 8 || chosen.some(row => !row.strength.checkValidity() || !row.strength.value)) {
            status.textContent = '最多选择 8 项。强度须在 −8 到 8 之间。';
            return;
          }
          set(key, chosen.map(row => ({ id: row.item.id, strength: Number(row.strength.value) })));
          document.querySelector('#wbTurboAdapterHint').hidden = true;
          dialog.close();
        };
      } catch (error) { status.textContent = error.message; }
    };
    document.querySelector('#tcCloseSettings').onclick = () => dialog.close();
    save.onclick = () => dialog.close();
    dialog.addEventListener('close', () => { settingsOpen = false; }, { once: true });
    await update();
  }

  function remember(rec) {
    if (rec.tcID) {
      cache.set(rec.tcID, rec);
      if (cache.size > 12) cache.delete(cache.keys().next().value);
    }
  }

  const materialCollections = new Set(['pose', 'depth', 'costume', 'anime', 'portrait', 'expr', 'hair', 'dyn', 'scene', 'light', 'prop', 'furn']);
  const materials = {
    catalog: collection => materialCollections.has(collection) ? host.call('materials.catalog', { collection }) : [],
    status: () => host.call('materials.status'),
    refresh: () => host.call('materials.refresh'),
    enable: enabled => host.call('materials.online', { enabled }),
    download: collection => host.call('materials.download', { collection }),
    cancel: collection => host.call('materials.cancel', { collection }),
    async openSource(source) {
      if (!browser) return host.call('materials.openSource', { source });
      const page = window.open('about:blank', '_blank');
      if (page) page.opener = null;
      try {
        const url = await host.call('materials.openSource', { source });
        (page || window).location.assign(url);
      } catch (error) {
        page?.close();
        throw error;
      }
    }
  };
  window.PeopleStudioNative = { get model() { return modelTitle(); },
    browser, maxBatchTasks, batchLimitMessage, get, set, asBlob, importImage, imageURL, submit, wait, record, remember,
    transaction, setupModelPicker, settingsDialog, materials };
})();
