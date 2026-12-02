'use strict';
(() => {
  const { $, terminal, states, operations, phases, api, node, icon, button, link, toast, action, createID, preference,
    upload, getSession } = TC;
  const base = '/api/studio/';
  const studio = (path, body) => api(base + path, body);
  const host = (name, payload = {}) => studio('host', { action: name, ...payload });
  const labels = {
    create: ['创作', '从文字、参考图或首尾帧开始。'], upscale: ['超分', '提升图片清晰度，或恢复视频细节。']
  };
  const presets = [['正方形', 512, 512], ['竖图', 352, 704], ['横图', 704, 352],
    ['长竖图', 384, 768], ['宽横图', 768, 384]];
  const amberPrompt = '暖橘色摄影棚里，琥珀色竖纹玻璃圆盘斜倚在浅杏色石台上，前方是一颗透明玻璃球。午后硬光从左上方穿过玻璃，在台面投下条纹与长阴影。低机位静物摄影，轻微胶片颗粒。';
  const imagePrep = [['original', '恢复原图'], ['automatic', '自动缩小'], ['fit512', '适合 512×512'],
    ['portrait512', '适合 512×768'], ['landscape512', '适合 768×512']];
  const mediaOperations = new Set(['image.edit', 'image.transform', 'image.upscale', 'video.image',
    'video.keyframes', 'video.reference', 'video.upscale']);
  const creationIntents = [
    { id: 'generate', title: '生图', operations: ['image.generate'] },
    { id: 'edit', title: '修图', operations: ['image.edit', 'image.transform'] },
    { id: 'video', title: '做视频', operations: ['video.generate', 'video.image', 'video.keyframes', 'video.reference'] }
  ];
  const composerPages = ['create', 'upscale', 'template'];
  const keyframeSlots = [['first_frame', '首帧'], ['last_frame', '尾帧']];
  const controls = {
    residency: [['', '模型默认'], ['resident', '常驻内存'], ['component_staged', '分阶段加载'], ['streamed', 'Streaming']],
    execution: [['gpu', 'GPU'], ['auto', '自动加速'], ['gpu_ane', 'GPU ＋ ANE']],
    reference: [['budget', '共享 512² 像素预算'], ['fast', '快速 512 编码'], ['standard', '标准编码']],
    ltxBackend: [['auto', '自动'], ['c_metal', 'C / Metal'], ['cpp_mlx', 'C++ / MLX']],
    ltxSpeed: [['quality', '画质优先'], ['sol', 'Sol 近似'], ['fast_approx', '快速近似']]
  };
  let catalog, jobs = [], library = { uploads: [], outputs: [] }, devices;
  let drafts = {}, page = 'create', templateID, activeDraft, form, canvasTask, previewKey, hideRecentPreview = false;
  let refreshComposerSubmission;
  const savedDraftVersions = new Map();
  const unsavedDrafts = new Map();
  const draftReuses = new Map();
  let jobFilter = 'all', jobScope = 'own', libraryScope = 'own';
  let jobTabsKey, jobOptionsKey, jobEmptyKey;
  const jobRows = new Map();
  const pendingCancellations = new Map();
  let jobRequest = 0, queueReply = 0, jobReply = 0;
  let appsRequest = 0;
  let libraryFilters = { own: 'all', host: 'all' }, libraryScopeVersion = 0, libraryRequest = 0;
  let pickerVersion = 0;
  let timer, queuePoll, busyToken, catalogPromise, catalogWorkspace, scopeVersion = 0;
  const panelPolls = new Map();
  let updateSettings, deviceRequest = 0, deviceReply = 0;
  let nextInstallationCheck = 0;
  const referenceUpdates = new WeakMap();

  function setChildren(target, children) { target.replaceChildren(...children.filter(Boolean)); }
  function message(text) { return node('p', text, 'empty'); }
  function emptyState(symbol, title, detail, control) {
    const box = node('div', null, 'empty-state');
    const mark = node('span', null, 'empty-mark'); mark.append(icon(symbol));
    box.append(mark, node('strong', title));
    if (detail) box.append(node('p', detail));
    if (control) box.append(control);
    return box;
  }
  function picture(url, description = '') {
    const img = node('img'); img.src = url; img.alt = description; img.decoding = 'async';
    return img;
  }
  function actions(...items) {
    const row = node('div', null, 'actions');
    setChildren(row, items);
    return row;
  }
  function heading(title, detail, ...items) {
    const row = node('div', null, 'page-heading');
    const copy = node('div');
    copy.append(node('h1', title));
    if (detail) copy.append(node('p', detail));
    row.append(copy);
    if (items.length) row.append(actions(...items));
    return row;
  }
  function buildFileInput(title, accept, onSelect, multiple = false) {
    const label = node('label', title, 'file-button');
    const input = node('input');
    input.type = 'file'; input.accept = accept; input.multiple = multiple;
    input.setAttribute('aria-label', title);
    input.addEventListener('change', () => {
      const files = [...input.files]; input.value = '';
      if (files.length) Promise.resolve(onSelect(files)).catch(error => toast(error.message, true));
    });
    label.prepend(icon('upload'));
    label.append(input);
    return label;
  }
  function select(name, entries, current, change) {
    const input = node('select');
    input.name = name;
    for (const [value, label, disabled] of entries) {
      const item = node('option', label);
      item.value = value; item.disabled = !!disabled; input.append(item);
    }
    if (current !== undefined && [...input.options].some(item => item.value === String(current))) input.value = current;
    if (change) input.addEventListener('change', change);
    return input;
  }
  function field(label, input, full = false, hint) {
    const wrapper = node('label', label, full ? 'field full' : 'field');
    wrapper.append(input);
    if (hint) wrapper.append(node('small', hint));
    return wrapper;
  }
  function fieldSelect(label, name, entries, current, full = false, change, hint) {
    return field(label, select(name, entries, current, change), full, hint);
  }
  function fieldNumber(label, name, value, min, max, step = 1) {
    const input = node('input');
    input.type = 'number'; input.name = name; input.value = value ?? ''; input.min = min; input.max = max; input.step = step;
    return field(label, input);
  }
  function check(label, name, state) {
    const wrapper = node('label', null, 'check');
    const input = node('input');
    input.type = 'checkbox'; input.name = name; input.checked = !!state;
    wrapper.append(input, node('span', label));
    return wrapper;
  }
  function setTabs(target, options, current, use) {
    const focused = target.contains(document.activeElement) ? document.activeElement.dataset.filter : null;
    target.setAttribute('role', 'group');
    setChildren(target, options.map(([id, title, inactive, count]) => {
      const item = button(title, () => use(id));
      item.dataset.filter = id;
      item.setAttribute('aria-pressed', id === current);
      item.disabled = !!inactive;
      if (count !== undefined) item.append(node('small', String(count), 'count'));
      return item;
    }));
    if (focused) [...target.children].find(item => item.dataset.filter === focused)?.focus({ preventScroll: true });
  }
  function selectedTemplate() { return catalog?.templates.find(entry => entry.id === templateID); }
  function models() {
    if (!catalog) return [];
    if (page === 'template') return catalog.models.filter(model => model.id === 'qwen-image-2.1');
    const upside = page === 'upscale';
    return catalog.models.filter(model => model.operations.some(operation => operation.endsWith('.upscale') === upside));
  }
  function modelOperations(model) {
    if (!model) return [];
    return model.operations.filter(value => value.endsWith('.upscale') === (page === 'upscale'));
  }
  function creationIntent(operation) {
    return creationIntents.find(intent => intent.operations.includes(operation));
  }
  function compatibleModels(operation) {
    return catalog.models.filter(model => model.operations.includes(operation));
  }
  function modelForOperation(operation, currentID) {
    const options = compatibleModels(operation);
    const installed = options.filter(model => model.installations.length);
    return installed.find(model => model.id === currentID)
      || installed.find(model => model.id === catalog.preferred) || installed[0]
      || options.find(model => model.id === currentID)
      || options.find(model => model.variants?.some(variant => variant.runnable !== false)) || options[0];
  }
  function key() { return page === 'template' ? 'template/' + templateID : page; }
  function draftStorageKey(workspace) { return 'turbocider.drafts.' + workspace; }
  function draftSlot(workspace, target) { return draftStorageKey(workspace) + '/' + target; }
  function readStoredDrafts(workspace) {
    const base = draftStorageKey(workspace), prefix = base + '/';
    const stored = preference(base) || {};
    try {
      for (let index = 0; index < localStorage.length; index++) {
        const name = localStorage.key(index);
        if (!name?.startsWith(prefix)) continue;
        const target = name.slice(prefix.length), entry = preference(name);
        if (!entry?.active) continue;
        stored[target] = entry.active;
        (stored.preserved ??= {})[target] = entry.preserved || [];
      }
    } catch { /* The current tab can still keep a draft in memory. */ }
    return stored;
  }
  function protectUnsavedDrafts(event) {
    event.preventDefault();
    event.returnValue = '';
  }
  function refreshDraftSaveNotice(target) {
    if (!composerPages.includes(page) || target !== key()) return;
    const notice = $(page).querySelector('.draft-save-notice');
    if (notice?.dataset.draft === target) {
      notice.hidden = !unsavedDrafts.has(draftSlot(getSession()?.workspace, target));
    }
  }
  function saveDraft(target = key(), archive, restoring = false) {
    const workspace = getSession()?.workspace;
    const active = drafts[target];
    if (!workspace || !active) return;
    const slot = draftSlot(workspace, target), pending = unsavedDrafts.get(slot);
    const saved = preference(slot), legacy = saved ? null : preference(draftStorageKey(workspace));
    const previous = saved?.active ?? legacy?.[target];
    const activeVersion = JSON.stringify(active), previousVersion = JSON.stringify(previous);
    const storedArchives = saved?.preserved ?? legacy?.preserved?.[target];
    const archived = pending?.preserved ?? storedArchives ?? drafts.preserved?.[target] ?? [];
    const preserved = restoring ? archived.filter(draft => JSON.stringify(draft) !== activeVersion) : [...archived];
    // If two tabs edit the same draft, keep the other tab's newer version.
    const concurrent = previousVersion !== savedDraftVersions.get(target) ? previous : null;
    for (const draft of [...(pending ? storedArchives ?? [] : []), concurrent, archive]) {
      if (!draft) continue;
      const version = JSON.stringify(draft);
      if (version !== activeVersion && !preserved.some(item => JSON.stringify(item) === version)) preserved.unshift(draft);
    }
    (drafts.preserved ??= {})[target] = preserved;
    if (preference(slot, { active, preserved })) {
      savedDraftVersions.set(target, activeVersion);
      unsavedDrafts.delete(slot);
    } else {
      unsavedDrafts.set(slot, { active, preserved, savedVersion: savedDraftVersions.get(target) });
    }
    if (unsavedDrafts.size) window.addEventListener('beforeunload', protectUnsavedDrafts);
    else window.removeEventListener('beforeunload', protectUnsavedDrafts);
    refreshDraftSaveNotice(target);
  }
  function openDraft(target, draft, preserveCurrent, navigate = true, restoring = false) {
    const archive = preserveCurrent ? drafts[target] : null;
    drafts[target] = draft;
    if (navigate || location.hash === '#' + target) hideRecentPreview = false;
    saveDraft(target, archive, restoring);
    if (location.hash === '#' + target) renderComposer();
    else if (navigate) location.hash = '#' + target;
  }
  function offerDraftReuse(target, loadDraft) {
    const workspace = getSession()?.workspace, route = location.hash;
    const slot = draftSlot(workspace, target);
    const dialog = $('media-dialog');
    let choices, status;
    const apply = async preserve => {
      if (getSession()?.workspace !== workspace) return;
      const request = Symbol();
      draftReuses.set(target, request);
      const isCurrent = () => getSession()?.workspace === workspace && draftReuses.get(target) === request;
      const content = dialog.open ? $('dialog-content').firstElementChild : null;
      const buttons = choices ? [dialog.querySelector('.dialog-head button'), ...choices.children] : [];
      const preventDismissal = event => event.preventDefault();
      let waiting = buttons.length > 0;
      const unlock = () => {
        if (!waiting) return;
        waiting = false;
        dialog.removeEventListener('cancel', preventDismissal);
        dialog.removeEventListener('close', unlock);
        dialog.removeAttribute('aria-busy');
        status.hidden = true;
        for (const button of buttons) button.disabled = false;
      };
      for (const button of buttons) button.disabled = true;
      if (waiting) {
        dialog.setAttribute('aria-busy', 'true');
        status.hidden = false;
        dialog.addEventListener('cancel', preventDismissal);
        dialog.addEventListener('close', unlock);
      }
      try {
        const draft = await loadDraft(isCurrent);
        if (!isCurrent()) return;
        if (!choices && (savedDraftVersions.has(target) || unsavedDrafts.has(slot) ||
            referenceUpdates.get(drafts[target])?.size || preference(slot)?.active)) {
          throw new Error('草稿已有新改动。请重新选择复用方式。');
        }
        if (dialog.open && content?.isConnected) dialog.close();
        openDraft(target, draft, preserve, location.hash === route);
      } catch (error) {
        if (isCurrent()) throw error;
      } finally {
        if (draftReuses.get(target) === request) draftReuses.delete(target);
        unlock();
      }
    };
    if (!drafts[target] && !preference(slot)?.active) return apply(true);
    const keep = button('保留当前草稿并继续', action(() => apply(true)), 'primary');
    choices = actions(keep, button('替换草稿', action(() => apply(false))));
    status = node('p', '正在复用…');
    status.setAttribute('role', 'status');
    status.hidden = true;
    showDialog('已有草稿', [choices, status]);
    keep.focus();
  }
  function showPreservedDrafts(target) {
    const workspace = getSession()?.workspace;
    const stored = readStoredDrafts(workspace);
    const pending = unsavedDrafts.get(draftSlot(workspace, target));
    const preserved = pending?.preserved ?? stored.preserved?.[target] ?? drafts.preserved[target];
    showDialog('保留的草稿', preserved.map(draft => {
      const title = draft.prompt?.trim().slice(0, 80) || operations[draft.operation] || '草稿';
      return actions(button(title, () => {
        $('media-dialog').close();
        openDraft(target, draft, true, true, true);
      }));
    }));
  }
  function draftDefaults(model, installation, operation) {
    return { model: model?.id || '', installation: installation?.id || '', operation: operation || modelOperations(model)[0] || 'image.generate',
      prompt: page === 'template' ? selectedTemplate()?.instruction || '' : '',
      refs: [], roles: {}, params: { width: installation?.width || model?.width || 512,
        height: installation?.height || model?.height || 512, steps: installation?.steps || model?.steps || 1,
        frames: installation?.frames || model?.frames || 1, fps: model?.fps || 1, audio: model?.defaultAudio || false, dynamicText: true,
        expansion: 1.5 } };
  }
  function inputAssets(draft) {
    if (draft.operation === 'video.keyframes' && draft.keyframes) {
      return keyframeSlots.map(([role]) => draft.keyframes[role]).filter(Boolean);
    }
    return draft.refs;
  }
  function keyframesFrom([first, last]) {
    return { first_frame: first, last_frame: last };
  }
  function setDraftOperation(draft, operation) {
    draft.operation = operation;
    if (operation === 'video.keyframes' && !draft.keyframes) {
      draft.keyframes = keyframesFrom(draft.refs.filter(asset => asset.kind === 'image'));
    }
  }
  function initializeInputs(draft) {
    if (draft.operation === 'video.keyframes' && !draft.keyframes) {
      draft.keyframes = keyframesFrom(draft.refs);
      draft.refs = draft.refs.slice(2);
    }
    if (draft.operation === 'image.edit') {
      // Newly attached images get fresh numbers. Reordering or preparing one
      // does not let a different image inherit an existing prompt reference.
      let next = Math.max(draft.nextReferenceNumber || 1, ...draft.refs.map(asset => (asset.referenceNumber || 0) + 1));
      draft.refs = draft.refs.map(asset => asset.referenceNumber ? asset : { ...asset, referenceNumber: next++ });
      draft.nextReferenceNumber = next;
    }
  }
  function resolveInstructions(draft, template) {
    if (template || draft.operation !== 'image.edit') return { prompt: draft.prompt, missing: [] };
    const positions = new Map(draft.refs.map((asset, index) => [asset.referenceNumber, index + 1]));
    const missing = new Set();
    const quotedText = /("(?:[^"\\]|\\[\s\S])*"|(?:^|[^A-Za-z0-9])'(?:[^'\\]|\\[\s\S])*'(?![A-Za-z0-9])|“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』)/g;
    const references = /\[参考图 ([1-9]\d*)\]|((?:参考图(?:片)?|图(?:片)?)[ \t]*|\b(?:reference image|image)[ \t]+#?[ \t]*)([1-9]\d*)(?![\w张幅份款个]|[.．]\d|[ \t]*(?:[x×*]|by)[ \t]*\d)/gi;
    const rewrite = (match, inserted, prefix, typed) => {
      const number = Number(inserted || typed);
      const position = positions.get(number);
      if (position !== undefined) return (inserted ? '参考图 ' : prefix) + position;
      if (inserted || number < draft.nextReferenceNumber) missing.add(number);
      return match;
    };
    const prompt = draft.prompt.split(quotedText).map((part, index) =>
      index % 2 ? part : part.replace(references, rewrite)).join('');
    return { prompt, missing: [...missing] };
  }
  function bindDraft() {
    const options = models();
    const existing = drafts[key()];
    let workflow = existing?.operation;
    if (page === 'upscale' && workflow?.endsWith('.upscale')) {
      const kind = existing.refs?.length === 1 ? existing.refs[0]?.kind : undefined;
      // Older drafts could switch workflows without changing the saved source.
      if (kind === 'image' || kind === 'video') workflow = kind + '.upscale';
    } else if (page !== 'create' || !creationIntent(workflow)) workflow = undefined;
    let model = options.find(item => item.id === existing?.model);
    if (workflow && !model?.operations.includes(workflow)) model = modelForOperation(workflow);
    if (!workflow && !model) {
      model = options.find(item => item.id === catalog.preferred && item.installations.length)
        || options.find(item => item.operations.includes('image.generate') && item.installations.length)
        || options.find(item => item.installations.length) || options[0];
    }
    const install = model?.installations.find(item => item.id === existing?.installation) || model?.installations[0];
    const draft = existing || draftDefaults(model, install);
    if (!draft.installation && install?.turbo) draft.params.steps = install.steps ?? 8;
    draft.model = model?.id ?? ''; draft.installation = install?.id ?? '';
    if (workflow && draft.operation !== workflow) setDraftOperation(draft, workflow);
    initializeInputs(draft);
    if (!workflow && !modelOperations(model).includes(draft.operation) && page !== 'template' && (page !== 'create' || model)) {
      setDraftOperation(draft, modelOperations(model)[0] || '');
      initializeInputs(draft);
    }
    if (model?.id === 'ltx-2.5-distilled') {
      draft.params.steps = model.steps ?? 11;
      draft.params.fps = model.fps ?? 24;
    }
    drafts[key()] = activeDraft = draft;
    return [model, install];
  }
  function draftForModel(model, installation, operation) {
    const next = draftDefaults(model, installation, operation);
    next.prompt = activeDraft.prompt;
    const input = next.operation === 'video.upscale' ? 'video' : 'image';
    next.refs = activeDraft.refs.filter(asset => asset.kind === input);
    next.roles = activeDraft.roles;
    if (activeDraft.keyframes) next.keyframes = { ...activeDraft.keyframes };
    next.nextReferenceNumber = activeDraft.nextReferenceNumber;
    return next;
  }
  function switchModel(model, installation = model?.installations[0]) {
    if (!model) return;
    const operation = modelOperations(model).includes(activeDraft.operation) ? activeDraft.operation : undefined;
    const next = draftForModel(model, installation, operation);
    setDraftOperation(next, next.operation);
    drafts[key()] = next;
    hideRecentPreview = true; saveDraft(); renderComposer();
  }
  function switchOperation(operation) {
    if (activeDraft.operation === operation) return;
    const current = activeDraft;
    const model = page === 'create' ? modelForOperation(operation, current.model)
      : models().find(item => item.id === current.model);
    const draft = (model?.id || '') === current.model ? current : draftForModel(model, model?.installations[0], operation);
    referenceUpdates.get(current)?.clear();
    setDraftOperation(draft, operation);
    const input = operation === 'video.upscale' ? 'video' : 'image';
    draft.refs = draft.refs.filter(item => item.kind === input);
    if (model?.id === 'relayvsr-2x' && operation === 'video.upscale') draft.params.audio = true;
    if (operation === 'image.edit' && draft.params.matchAspect === undefined) draft.params.matchAspect = true;
    if (operation === 'video.keyframes') Object.assign(draft.params,
      { strength: 1, ltxBackend: 'c_metal', ltxSpeed: 'quality', streaming: 'off' });
    drafts[key()] = draft;
    hideRecentPreview = false; saveDraft(); renderComposer();
  }
  function renderCreationChoices(draft) {
    const choices = node('div', null, 'creation-choices');
    const intent = creationIntent(draft.operation) || creationIntents[0];
    const tabs = node('div', null, 'tabs');
    tabs.setAttribute('aria-label', '创作类型');
    setTabs(tabs, creationIntents.map(({ id, title }) => [id, title]), intent.id, id => {
      if (id === intent.id) return;
      const { operations } = creationIntents.find(entry => entry.id === id);
      const available = operations.filter(value => compatibleModels(value).length);
      const installed = available.find(value => compatibleModels(value).some(model => model.installations.length));
      switchOperation(installed || available[0] || operations[0]);
      $('create').querySelector('.creation-choices [aria-pressed="true"]')?.focus({ preventScroll: true });
    });
    choices.append(tabs);
    const available = intent.operations.filter(value => value === draft.operation || compatibleModels(value).length);
    if (available.length > 1) choices.append(fieldSelect('工作流', '_operation',
      available.map(value => [value, operations[value]]), draft.operation, false, event => {
        switchOperation(event.target.value);
        $('create').querySelector('[name="_operation"]')?.focus({ preventScroll: true });
      }));
    else if (intent.id === 'video') choices.append(node('span', operations[draft.operation], 'inline-note'));
    return choices;
  }

  function starterChoice(editing) {
    const operations = editing ? ['image.edit', 'image.transform'] : ['image.generate'];
    const models = catalog.models.filter(model => operations.some(operation => model.operations.includes(operation)));
    const model = models.find(model => model.installations.length)
      || models.find(model => model.id === 'flux2-klein-4b' && model.variants?.length)
      || models.find(model => model.variants?.some(variant => variant.runnable !== false));
    if (model) return { model, operation: operations.find(operation => model.operations.includes(operation)) };
  }

  function startStillImage(choice, editing) {
    const { model, operation } = choice;
    const draft = activeDraft;
    const next = model.id === draft.model ? draft : draftDefaults(model, model.installations[0], operation);
    next.operation = operation;
    next.prompt = draft.prompt.trim() ? draft.prompt
      : editing ? '保留主体和构图，改善自然光与色彩。' : '窗边的一杯咖啡，柔和晨光，暖色静物摄影。';
    next.refs = draft.refs.filter(asset => asset.kind === 'image');
    if (next !== draft && draft.keyframes) next.keyframes = { ...draft.keyframes };
    next.nextReferenceNumber = draft.nextReferenceNumber;
    referenceUpdates.get(draft)?.clear();
    drafts[key()] = next;
    hideRecentPreview = true; saveDraft(); renderComposer();
  }

  function missingModelSetup(model, draft) {
    const box = node('div', null, 'field full');
    box.dataset.setup = '';
    if (page === 'create' && creationIntent(draft.operation)?.id !== 'video') {
      const generate = starterChoice(false), edit = starterChoice(true);
      if (generate || edit) box.append(actions(
        generate && button('先做一张图', () => startStillImage(generate, false)),
        edit && button('先修一张图', () => startStillImage(edit, true))));
    }
    if (!model) { box.append(link('前往模型中心', '#models', 'button')); return box; }
    const session = getSession();
    const status = catalog.modelRequests?.[model.id];
    const text = status === 'pending' ? '已向 Mac 发送安装请求。安装完成后可继续此草稿。'
      : status === 'reviewing' ? 'Mac 已查看请求，等待安装完成。'
      : status === 'declined' ? 'Mac 主人拒绝了此请求。' : 'Mac 尚未安装 ' + model.name + '。';
    const message = node('p', text, 'inline-note');
    message.setAttribute('role', 'status');
    box.append(message);
    const route = key(), workspace = session?.workspace;
    const current = () => workspace && getSession()?.workspace === workspace && key() === route &&
      drafts[route] === draft && draft.model === model.id;
    const refresh = async () => { await loadCatalog(true); if (current()) renderComposer(); };
    const paired = session && !session.direct;
    const requestable = paired && !session.canManage && model.variants?.some(variant => variant.runnable !== false);
    box.append(actions(requestable && !['pending', 'reviewing'].includes(status) ? button('请求 Mac 安装', action(async () => {
      if (!current()) return;
      const reply = await studio('model-request', { model: model.id });
      if (!current()) return;
      if (reply.status === 'installed') { await refresh(); return; }
      catalog.modelRequests = { ...catalog.modelRequests, [model.id]: reply.status };
      nextInstallationCheck = 0;
      renderComposer();
    }), 'primary') : null,
    (!requestable || status === 'declined') && link('前往模型中心', '#models/' + model.id, 'button'),
    button('检查安装状态', action(refresh))));
    return box;
  }

  function blockingRequirement(draft, model, installation, template, instructions) {
    if (!installation) return ['请先准备当前工作流可用的模型。', '[data-setup]'];
    if (new TextEncoder().encode(instructions.prompt).length > 12000) {
      return ['提示词超过 12,000 字节，请缩短后提交。', 'textarea[name=prompt]'];
    }
    if (template) {
      const missing = template.roles.find(role => role.required && !draft.roles[role.id]);
      return missing && ['请添加' + missing.title + '参考图。', '[data-input-role="' + missing.id + '"]'];
    }
    const operation = draft.operation;
    const refs = draft.refs;
    const upload = '[data-input-role="main"]';
    if (!operation.endsWith('.upscale') && !draft.prompt.trim()) return ['请填写提示词。', 'textarea[name=prompt]'];
    if (operation === 'image.edit' || operation === 'video.reference') {
      if (!refs.length) return ['请添加至少一张参考图。', upload];
      if (refs.length > maxReferences(model, operation)) return ['参考图超出当前模型支持的数量。', upload];
    }
    if (instructions.missing.length) {
      return ['提示词引用的参考图 ' + instructions.missing.join('、') + ' 已缺失，请修改引用。', 'textarea[name=prompt]'];
    }
    if (operation === 'video.keyframes') {
      const { first_frame: first, last_frame: last } = draft.keyframes;
      if (!first) return [last ? '请添加首帧图片。' : '请添加首帧和尾帧图片。', '[data-input-role="first_frame"]'];
      if (!last) return ['请添加尾帧图片。', '[data-input-role="last_frame"]'];
      if (first.id === last.id) return ['首帧和尾帧请选择不同的素材。', '[data-input-role="last_frame"]'];
    }
    if ((operation.endsWith('.upscale') || operation === 'image.transform' || operation === 'video.image') && refs.length !== 1) {
      return [operation === 'video.upscale' ? '请选择一段源视频。' : '请添加一张源图片。', upload];
    }
    return null;
  }

  function plannedOutput(draft, model, template) {
    const { operation, params } = draft;
    const source = inputAssets(draft)[0];
    let dimensions = params.width && params.height ? params.width + ' × ' + params.height : '';
    if (params.matchAspect && (template || mediaOperations.has(operation)) && !operation.endsWith('.upscale')) {
      dimensions = '按参考图比例确定尺寸';
    }
    if (model?.coreML || model?.id === 'relayvsr-2x') {
      const scale = model.id === 'real-esrgan-x4plus' ? 4 : 2;
      dimensions = source?.width && source?.height ? (source.width * scale) + ' × ' + (source.height * scale) : '源尺寸 ×' + scale;
    } else if (model?.id === 'seedvr2-3b' && params.seedVR2Size !== 'manual') {
      dimensions = '按超分尺寸预设输出';
    }
    const output = [dimensions];
    if (operation.startsWith('video.')) {
      const frames = operation === 'video.upscale' ? source?.frames : params.frames;
      const fps = operation === 'video.upscale' ? source?.fps : params.fps;
      const durationFrames = model?.id === 'ltx-2.5-distilled' ? frames - 1 : frames;
      if (frames > 1 && fps > 0) output.push('约 ' + Number((durationFrames / fps).toFixed(1)) + ' 秒', fps + ' FPS');
      if (operation === 'video.upscale') output.push(model?.id === 'relayvsr-2x' && (params.audio ?? true) ? '保留源音轨（如有）' : '无音轨');
      else output.push(params.audio ? '含生成音频' : '无音轨');
    }
    return output.filter(Boolean).join(' · ');
  }
  function updateForm() {
    if (!form || !form.isConnected || form.dataset.draft !== key()) return;
    for (const input of form.elements) {
      if (!input.name || input.disabled || !['INPUT', 'SELECT', 'TEXTAREA'].includes(input.tagName) || input.type === 'file') continue;
      if (input.name === 'prompt') { activeDraft.prompt = input.value; continue; }
      if (input.name.startsWith('_')) continue;
      if (input.dataset.tinyDefault !== undefined) {
        input.checked = input.dataset.tinyDefault === 'true' && (form.elements.streaming?.value ?? 'off') === 'off';
        continue;
      }
      if (input.dataset.qwenReferenceDefault !== undefined) {
        input.value = defaultTurboReference(form.elements.residency?.value, form.elements.execution?.value,
          form.elements.anePartition?.value);
        continue;
      }
      const value = input.type === 'checkbox' ? input.checked : input.type === 'number' ?
        (input.value === '' ? undefined : Number(input.value)) : input.value || undefined;
      activeDraft.params[input.name] = value;
    }
    saveDraft();
  }
  function defaultTurboReference(residency, execution, partition) {
    return residency === 'resident' || execution === 'gpu_ane' || partition ? 'standard' : 'budget';
  }
  function maxReferences(model, operation) {
    if (operation === 'video.keyframes') return 2;
    if (['image.edit', 'video.reference'].includes(operation)) return Math.min(10, model?.maxImages ?? 10);
    return 1;
  }
  function renderComposer() {
    if (!catalog || !['create', 'upscale', 'template'].includes(page)) return;
    if (page === 'template' && !selectedTemplate()) { location.hash = '#apps'; return; }
    const target = $(page);
    const [model, installation] = bindDraft();
    const draft = activeDraft;
    const template = selectedTemplate();
    const isTemplate = page === 'template', upside = page === 'upscale', video = draft.operation?.startsWith('video.');
    const advancedOpen = !!target.querySelector('.advanced[open]');
    const [title, detail] = isTemplate ? [template.name, template.detail] : labels[page];
    const draftKey = key();
    const navAction = isTemplate
      ? link('所有应用', '#apps', 'button')
      : button('新建' + (upside ? '超分' : '创作'), () => {
        drafts[key()] = draftDefaults(model, installation, page === 'create' ? draft.operation : undefined);
        hideRecentPreview = true; saveDraft(); renderComposer();
      });
    navAction.prepend(icon(isTemplate ? 'apps' : 'plus'));
    const header = heading(title, detail, navAction, drafts.preserved?.[draftKey]?.length
      ? button('保留的草稿', () => showPreservedDrafts(draftKey)) : null);
    const grid = node('div', null, 'composer-grid'), panel = node('section', null, 'card canvas');
    panel.setAttribute('aria-label', '预览');
    panel.dataset.preview = page;
    grid.append(panel);
    form = node('form', null, 'card composer');
    form.dataset.draft = key();
    const setup = node('div', null, 'form-grid model-fields');
    const options = page === 'create' ? compatibleModels(draft.operation) : models();
    if (options.length) setup.append(fieldSelect('模型', '_model', options.map(item =>
      [item.id, item.name + (item.installations.length ? '' : ' · 未安装')]), model?.id, true, event => {
      switchModel(options.find(item => item.id === event.target.value));
    }));
    if (model?.installations.length) {
      setup.append(fieldSelect('模型安装', '_installation', model.installations.map(item =>
        [item.id, item.turbo ? '8 步 Turbo · ' + item.name : item.name]), installation?.id, true, event => {
        switchModel(model, model.installations.find(item => item.id === event.target.value));
      }));
    } else setup.append(missingModelSetup(model, draft));
    if (upside) {
      setup.append(fieldSelect('工作流', '_operation', modelOperations(model).map(value => [value, operations[value] || value]),
        draft.operation, true, event => switchOperation(event.target.value)));
    }
    if (isTemplate || !upside) {
      const input = node('textarea');
      input.name = 'prompt'; input.rows = 3; input.value = draft.prompt; input.maxLength = 6000;
      input.placeholder = isTemplate ? '描述附加要求' : '描述想生成的画面，或希望如何修改参考图…';
      const promptField = field(isTemplate ? '指令' : '提示词', input, true);
      promptField.classList.add('prompt');
      form.append(promptField);
    }
    form.append(setup);
    if (draft.missingReferences?.length) {
      const note = node('p', '复用时找不到 ' + draft.missingReferences.join('、') + '。可以重新添加。', 'form-message');
      note.setAttribute('role', 'status');
      form.append(note, actions(button('关闭提示', () => {
        delete draft.missingReferences; saveDraft(); renderComposer();
      })));
    }
    if (isTemplate) {
      const groups = node('div', null, 'input-zone');
      for (const role of template.roles) {
        groups.append(renderInputs(draft, model, role.title + (role.required ? ' · 必填' : ' · 可选'), 'image', role.id));
      }
      form.append(groups);
    } else if (draft.operation === 'video.keyframes') {
      const groups = node('div', null, 'input-zone');
      const slots = draft.keyframes;
      for (const [role, title] of keyframeSlots) groups.append(renderInputs(draft, model, title, 'image', role));
      if (slots.first_frame && slots.last_frame) {
        groups.append(actions(button('对调首尾帧', () => {
          referenceUpdates.get(draft)?.clear();
          [slots.first_frame, slots.last_frame] = [slots.last_frame, slots.first_frame];
          saveDraft(); renderComposer();
        })));
      }
      form.append(groups);
    } else if (mediaOperations.has(draft.operation)) {
      form.append(renderInputs(draft, model, upside ? '源素材' : '参考素材',
        draft.operation === 'video.upscale' ? 'video' : 'image'));
    }
    if (!model?.coreML && model?.id !== 'relayvsr-2x') form.append(renderShape(draft, model, installation, video));
    if (model?.id === 'relayvsr-2x' && video) form.append(check('保留原音轨', 'audio', draft.params.audio ?? true));
    const advanced = node('details', null, 'advanced'); advanced.open = advancedOpen;
    const advancedTitle = node('summary', '高级参数');
    advancedTitle.prepend(icon('settings')); advancedTitle.append(icon('chevron'));
    advanced.append(advancedTitle, renderAdvanced(draft, model, installation, video));
    form.append(advanced);
    const run = node('div', null, 'run-row');
    const submitLabel = isTemplate ? '运行模板 ↗' : upside ? '提交超分 ↗' : '开始生成 ↗';
    const submit = node('button', submitLabel, 'primary');
    submit.type = 'submit';
    const resultMessage = node('p', null, 'form-message submission-feedback');
    resultMessage.setAttribute('role', 'status'); resultMessage.hidden = true;
    const storageMessage = node('p', '浏览器未能保存草稿。关闭或重新加载页面可能丢失当前改动。', 'form-message');
    storageMessage.setAttribute('role', 'status');
    const storageNotice = actions(storageMessage, button('重试保存草稿', () => saveDraft(draftKey)));
    storageNotice.classList.add('draft-save-notice');
    storageNotice.dataset.draft = draftKey;
    storageNotice.hidden = true;
    const requirement = node('p', null, 'form-message'); requirement.setAttribute('role', 'status');
    const output = node('p', null, 'inline-note');
    const currentForm = form;
    let issue;
    const focusRequired = button('前往补充', () => {
      const target = issue && currentForm.querySelector(issue[1]);
      const control = target?.matches('textarea') ? target : target?.querySelector('button:not([disabled]), input[type=file], a');
      target?.scrollIntoView({ block: 'center' }); control?.focus({ preventScroll: true });
    });
    const guidance = actions(requirement, focusRequired);
    const refreshSubmission = refreshComposerSubmission = () => {
      const instructions = resolveInstructions(draft, template);
      const processingMedia = referenceUpdates.get(draft)?.size > 0;
      issue = blockingRequirement(draft, model, installation, template, instructions);
      guidance.hidden = !issue;
      const message = issue?.[0] ?? '';
      if (requirement.textContent !== message) requirement.textContent = message;
      const estimate = plannedOutput(draft, model, template);
      if (output.textContent !== estimate) output.textContent = estimate;
      output.hidden = !estimate;
      submit.disabled = Boolean(issue || busyToken || processingMedia);
      const label = busyToken ? '正在提交…' : processingMedia ? '正在处理素材…' : submitLabel;
      if (submit.textContent !== label) submit.textContent = label;
      return issue || processingMedia ? null : instructions.prompt;
    };
    run.append(submit, link('查看队列', '#jobs', 'button'));
    form.append(storageNotice, guidance, output, run, resultMessage);
    form.addEventListener('input', event => {
      updateForm();
      if (['width', 'height', 'matchAspect', 'residency', 'tinyDecoder'].includes(event.target.name)) syncShapes();
      if (event.target.name === 'frames') syncDurationPresets();
      refreshSubmission();
      renderPreview();
    });
    form.addEventListener('submit', event => {
      event.preventDefault();
      updateForm();
      const instruction = refreshSubmission();
      if (instruction !== null) submitDraft(event.currentTarget, resultMessage, instruction);
    });
    grid.append(form);
    setChildren(target, [header, page === 'create' && renderCreationChoices(draft), grid]);
    refreshDraftSaveNotice(draftKey);
    syncShapes();
    syncDurationPresets();
    refreshSubmission();
    previewKey = null;
    renderPreview();
  }

  function renderShape(draft, model, installation, video) {
    const parameters = node('div', null, 'form-grid');
    if (page === 'upscale') {
      parameters.append(fieldSelect('输出尺寸', 'seedVR2Size',
        [['manual', '手动设置'], ['scale2', '2×'], ['scale4', '4×'], ['long512', '长边 512'], ['long1024', '长边 1024']],
        draft.params.seedVR2Size || 'scale2', true));
    } else {
      const shapes = node('div', null, 'shape-options');
      shapes.setAttribute('aria-label', '输出画幅');
      shapes.setAttribute('role', 'group');
      const options = video ? [['正方形', 512, 512], ['竖屏', 384, 640], ['横屏', 640, 384], ['宽屏', 768, 448]] : [...presets];
      if (page === 'create' && draft.operation === 'image.generate' && model?.id === 'qwen-image-2.1' &&
          installation?.turbo && installation?.convrot && installation?.tinyVAEDefault) {
        options.push(['1024 × 1024', 1024, 1024]);
      }
      for (const [name, width, height] of options) {
        const choice = button(name, () => {
          draft.params.width = width; draft.params.height = height; draft.params.matchAspect = false;
          form.elements.width.value = width; form.elements.height.value = height;
          if (form.elements.matchAspect) form.elements.matchAspect.checked = false;
          form.elements.width.dispatchEvent(new Event('input', { bubbles: true }));
        });
        choice.dataset.width = width; choice.dataset.height = height;
        if (width === 1024 && height === 1024) choice.dataset.tinyCanvas = 'true';
        const frame = node('span', null, 'shape-glyph');
        frame.style.setProperty('--w', Math.round(16 * Math.min(1, width / height)) + 'px');
        frame.style.setProperty('--h', Math.round(16 * Math.min(1, height / width)) + 'px');
        frame.setAttribute('aria-hidden', 'true'); choice.prepend(frame);
        choice.title = width + ' × ' + height;
        shapes.append(choice);
      }
      const wrapper = node('div', null, 'field full'); wrapper.append(node('strong', '输出画幅'), shapes); parameters.append(wrapper);
    }
    parameters.append(fieldNumber('宽度（px）', 'width', draft.params.width, 64, model?.id === 'qwen-image-2.1' ? 4096 : 2048),
      fieldNumber('高度（px）', 'height', draft.params.height, 64, model?.id === 'qwen-image-2.1' ? 4096 : 2048));
    if (page !== 'upscale' && (mediaOperations.has(draft.operation) || page === 'template')) {
      parameters.append(check('按第一张参考图匹配比例', 'matchAspect', draft.params.matchAspect));
    }
    if (video && page !== 'upscale') {
      if (model?.id === 'ltx-2.5-distilled') {
        const durations = node('div', null, 'tabs'), fps = draft.params.fps;
        durations.setAttribute('role', 'group'); durations.setAttribute('aria-label', '视频时长预设');
        for (const seconds of [1, 2, 3, 4, 5]) {
          const frames = seconds * fps + 1;
          const preset = button(seconds + ' 秒', () => {
            form.elements.frames.value = frames; form.elements.frames.dispatchEvent(new Event('input', { bubbles: true }));
          });
          preset.dataset.frames = frames; durations.append(preset);
        }
        const durationField = node('div', null, 'field full');
        durationField.append(node('strong', '时长预设'), durations);
        const frames = fieldNumber('帧数', 'frames', draft.params.frames, 9, 361, 8);
        const rate = fieldNumber('帧率', 'fps', fps, fps, fps);
        frames.lastElementChild.required = true;
        frames.lastElementChild.setAttribute('aria-describedby', 'ltx-frame-rule');
        rate.lastElementChild.readOnly = true;
        const hint = node('small', '帧数为 9–361，须满足 8n+1。帧率固定为 ' + fps + ' FPS。', 'inline-note full');
        hint.id = 'ltx-frame-rule';
        parameters.append(durationField, frames, rate, hint);
      } else {
        parameters.append(fieldNumber('帧数', 'frames', draft.params.frames, 1, 4097),
          fieldNumber('帧率', 'fps', draft.params.fps, 1, 120));
      }
    }
    if (video && model?.audio) parameters.append(check('输出音频', 'audio', draft.params.audio));
    return parameters;
  }

  function syncShapes() {
    if (!form) return;
    const { width, height, matchAspect } = form.elements;
    for (const choice of form.querySelectorAll('.shape-options button')) {
      if (choice.dataset.tinyCanvas) {
        const residency = form.elements.residency?.value;
        choice.disabled = !form.elements.tinyDecoder?.checked && !['resident', 'component_staged'].includes(residency);
      }
      const selected = !matchAspect?.checked && choice.dataset.width === width?.value && choice.dataset.height === height?.value;
      choice.setAttribute('aria-pressed', String(selected));
    }
  }

  function syncDurationPresets() {
    for (const preset of form.querySelectorAll('button[data-frames]')) {
      preset.setAttribute('aria-pressed', String(preset.dataset.frames === form.elements.frames.value));
    }
  }

  function renderAdvanced(draft, model, installation, video) {
    const grid = node('div', null, 'form-grid');
    const params = draft.params;
    const selectRow = (title, name, options, initial = '', full = false) => fieldSelect(title, name, options, params[name] ?? initial, full);
    if (model?.coreML) {
      grid.append(selectRow('计算设备', 'execution', [['gpu', 'GPU'], ['ane', 'ANE 优先']], 'gpu', true));
      return grid;
    }
    if (page !== 'upscale') {
      const steps = fieldNumber('采样步数', 'steps', params.steps, 1, 50);
      if (installation?.turbo || model?.id === 'ltx-2.5-distilled') steps.lastElementChild.readOnly = true;
      grid.append(steps, fieldNumber('种子（留空为随机）', 'seed', params.seed, 0, 2147483647));
      if (['image.transform', 'video.image', 'video.keyframes'].includes(draft.operation)) {
        grid.append(fieldNumber('输入强度', 'strength', params.strength, 0, 1, .05));
      }
      grid.append(check('动态文本长度', 'dynamicText', params.dynamicText));
    }
    if (model?.id !== 'relayvsr-2x') {
      const residency = model?.id?.startsWith('flux2-klein-') ? [
        ['', installation?.residency === 'streamed' ? '模型默认 · 分块流式加载' : '模型默认'],
        ...controls.residency.slice(1, 3), ['streamed', '分块流式加载']
      ] : controls.residency;
      grid.append(selectRow('权重加载方式', 'residency', residency));
    }
    if (model?.supportsANE) {
      grid.append(selectRow('计算设备', 'execution', controls.execution, 'gpu'),
        selectRow('ANE 分区', 'anePartition', [['', '自动选择'], ...catalog.ane.filter(item => item.model === model.id).map(item => [item.id, item.name])]));
    }
    if (model?.id?.startsWith('flux2-')) grid.append(check('编译 GPU 计算块', 'compileGPU', params.compileGPU));
    if (['flux2-klein-4b', 'z-image-turbo', 'ltx-2.5-distilled'].includes(model?.id)) {
      const supportedOperation = draft.operation === 'image.generate' || draft.operation === 'video.generate';
      if (installation?.publicStreaming === false || !supportedOperation) {
        if (params.streaming && params.streaming !== 'off') {
          grid.append(selectRow('公共流式内存档位', 'streaming', [['off', '关闭'], [params.streaming, '旧档位（当前不可用）', true]], 'off'));
        }
        const reason = supportedOperation ? installation.publicStreamingMessage || '当前模型安装不支持公共流式内存档位。'
          : '当前工作流不支持公共校准内存档位。请使用上方的权重加载方式。';
        grid.append(node('p', reason, 'inline-note full'));
      } else {
        grid.append(selectRow('公共流式内存档位', 'streaming', [['off', '关闭'], ...[8, 10, 12, 16, 20].map(value => ['tier' + value, value + ' GiB'])], 'off'));
      }
    }
    if (model?.id === 'z-image-turbo') {
      const budgets = installation?.zImageBudgets ?? [0, 6, 8, 10, 12];
      const options = budgets.map(value => [value, value === 0 ? '自动' : value + ' GiB']);
      const saved = Number(params.zImageBudget);
      if (params.zImageBudget != null && !budgets.includes(saved)) {
        options.push([saved, saved + ' GiB（当前不可用）', true]);
      }
      grid.append(selectRow('Z-Image 流式预算', 'zImageBudget', options, 0));
    }
    if (model?.id === 'qwen-image-2.1') {
      if (draft.operation === 'image.edit' || page === 'template') {
        const initial = installation?.turbo ? defaultTurboReference(params.residency, params.execution, params.anePartition) : 'standard';
        const reference = selectRow('参考图编码', 'qwenReference',
          controls.reference.filter(([value]) => value !== 'budget' || installation?.turbo), initial, true);
        if (installation?.turbo && params.qwenReference == null) {
          const input = reference.querySelector('select');
          input.dataset.qwenReferenceDefault = 'true';
          input.addEventListener('input', () => delete input.dataset.qwenReferenceDefault);
        }
        grid.append(reference);
      }
      if (!installation?.turbo && !installation?.convrot) {
        grid.append(selectRow('DiT 缓存', 'qwenCache',
          [['off', '关闭'], ['conservative', '保守'], ['balanced', '均衡'], ['fast', '快速']], 'off'),
          check('增强提示词', 'promptEnhance', params.promptEnhance), check('允许增强编辑提示词', 'promptEnhanceEdit', params.promptEnhanceEdit),
          check('DiT W8A8 离线缓存', 'qwenDiTW8A8', params.qwenDiTW8A8), check('DiT SmoothQuant ＋ ConvRot', 'qwenSmoothQuant', params.qwenSmoothQuant));
      }
      if (installation?.convrot) {
        grid.append(selectRow('流式权重缓存预算', 'qwenWeightCache',
          [['minimum', '按层读取'], ...[1, 2, 4, 6, 8].map(value => ['gib' + value, value + ' GiB']), ['custom', '自定义 MiB']], 'minimum'),
          fieldNumber('自定义预算（MiB）', 'qwenWeightCacheMiB', params.qwenWeightCacheMiB, 1024, 16384));
      }
    }
    if (model?.id === 'ltx-2.5-distilled') {
      grid.append(selectRow('LTX 后端', 'ltxBackend', controls.ltxBackend, draft.operation === 'video.keyframes' ? 'c_metal' : 'auto'),
        selectRow('视频 VAE', 'ltxVAE', [['conv', '原版'], ['prunavaed', 'PrunaVAED', !installation?.pruna]], 'conv'),
        selectRow('LTX 加速', 'ltxSpeed', controls.ltxSpeed, 'quality'),
        check('Fast AV', 'ltxFastAV', params.ltxFastAV ?? true), check('批量视频注意力', 'ltxBatch', params.ltxBatch));
    }
    if (model?.id === 'seedvr2-3b') {
      const vae = draft.params.seedVR2VAE || {};
      const track = (control, name, convert = value => value) => {
        const input = control.querySelector('input, select');
        input.addEventListener('change', () => {
          const value = input.type === 'checkbox' ? input.checked : input.value;
          draft.params.seedVR2VAE = { ...draft.params.seedVR2VAE, [name]: convert(value) };
          saveDraft(); renderPreview();
        });
        grid.append(control);
      };
      const vaeSelect = (label, id, options, fallback) => track(
        fieldSelect(label, '_' + id, options, vae[id] ?? fallback), id);
      if (video) {
        const mode = [['buffered', '缓冲'], ['streaming', '流式逐帧']];
        vaeSelect('VAE 编码', 'encoder', mode, 'buffered');
        vaeSelect('VAE 解码', 'decoder', mode, 'buffered');
      }
      vaeSelect('VAE 卷积', 'convolution',
        [['singleton2d', 'Singleton 2D'], ['conv3d', '原生 3D'], ['mixed3d', '混合 3D'], ['tiled3d', '瓦片 3D']], 'singleton2d');
      vaeSelect('时序历史缓存', 'history', [['compact', '紧凑'], ['frames', '帧缓存']], 'compact');
      const budget = vae.allocator_cache_bytes ? vae.allocator_cache_bytes / 1024 ** 3 : 4;
      track(fieldNumber('VAE 分配缓存（GiB）', '_allocatorCache', budget, 0, 16), 'allocator_cache_bytes',
        value => Number(value) * 1024 ** 3);
    }
    if (page !== 'upscale' && !video) {
      const hasTinyDefault = installation?.tinyVAEDefault === true;
      const useTinyDefault = hasTinyDefault && (params.streaming ?? 'off') === 'off';
      grid.append(check('Tiny VAE 编码', 'tinyEncoder', params.tinyEncoder));
      for (const [label, name] of [['Tiny VAE 解码', 'tinyDecoder'], ['实时采样预览', 'tinyPreview']]) {
        const control = check(label, name, params[name] ?? useTinyDefault);
        if (params[name] == null) {
          const input = control.querySelector('input');
          input.dataset.tinyDefault = String(hasTinyDefault);
          input.addEventListener('input', () => delete input.dataset.tinyDefault);
        }
        grid.append(control);
      }
      grid.append(fieldNumber('预览步间隔', 'tinyPreviewInterval', params.tinyPreviewInterval, 1, 16));
      if (page !== 'template') {
        const upscalers = catalog.models.filter(item => item.coreML).flatMap(item => item.installations.map(entry => [entry.id, item.name]));
        if (upscalers.length) grid.append(selectRow('生成后自动超分', 'autoUpscale', [['', '关闭'], ...upscalers], '', true));
      }
    }
    if (page === 'template' && templateID === 'outpaint') grid.append(selectRow('扩图倍率', 'expansion', [[1.25, '1.25×'], [1.5, '1.5×'], [2, '2×']], 1.5));
    const loras = installation?.loras || [];
    if (loras.length) {
      grid.append(selectRow('LoRA 应用策略', 'loraStrategy', [['auto', '自动'], ...model.strategies.filter(value => value !== 'auto').map(value =>
        [value, ({ inference_time: '运行时加载', disk_premerge: '预合并到磁盘', in_memory_merge: '内存合并' })[value] || value])], 'auto', true));
      const picked = draft.params.adapters || [];
      for (const lora of loras) {
        const previous = picked.find(row => row.id === lora.id);
        const toggle = check(lora.name, '_lora', !!previous);
        const strength = fieldNumber('强度', '_strength', previous?.strength ?? lora.strength, -8, 8, .05);
        const checked = toggle.querySelector('input'), value = strength.querySelector('input');
        value.disabled = !previous;
        const change = () => {
          value.disabled = !checked.checked;
          const next = (draft.params.adapters || []).filter(row => row.id !== lora.id);
          if (checked.checked) next.push({ id: lora.id, strength: Number(value.value) });
          draft.params.adapters = next; saveDraft(); renderPreview();
        };
        checked.addEventListener('change', change); value.addEventListener('input', change);
        grid.append(toggle, strength);
      }
    }
    return grid;
  }

  function renderInputs(draft, model, name, kind, role) {
    const group = node('div', null, 'input-zone'), box = node('div', null, 'drop-zone'), list = node('div', null, 'reference-list');
    const slots = draft.operation === 'video.keyframes' ? draft.keyframes : draft.roles;
    const refs = role ? (slots[role] ? [slots[role]] : []) : draft.refs;
    const numbered = !role && draft.operation === 'image.edit';
    const limit = role ? 1 : maxReferences(model, draft.operation);
    const session = getSession()?.workspace;
    const targetPage = key();
    const operation = draft.operation;
    const binding = asset => role ? 'role:' + role : 'asset:' + asset.id;
    const updates = referenceUpdates.get(draft) ?? new Map();
    referenceUpdates.set(draft, updates);
    const sameDraft = () => getSession()?.workspace === session && drafts[targetPage] === draft && draft.operation === operation;
    const refreshPending = () => {
      if (sameDraft() && key() === targetPage && activeDraft === draft) refreshComposerSubmission();
    };
    const trackUpdate = (slot = Symbol()) => {
      const token = Symbol();
      updates.set(slot, token);
      refreshPending();
      return {
        isCurrent: () => sameDraft() && updates.get(slot) === token,
        finish() {
          if (updates.get(slot) !== token) return;
          updates.delete(slot);
          refreshPending();
        }
      };
    };
    const uploadSlot = limit === 1 ? (role ? 'upload:role:' + role : 'upload:source') : undefined;
    const add = async (files, existing) => {
      if (!sameDraft()) return;
      if (refs.length + (existing ? 1 : files.length) > limit && limit !== 1) throw new Error('此工作流最多接受 ' + limit + ' 个素材。');
      const { isCurrent, finish } = trackUpdate(uploadSlot);
      try {
        const items = [];
        let uploadFailure;
        if (existing) items.push(existing);
        else for (const file of limit === 1 ? files.slice(0, 1) : files) {
          if (!isCurrent()) return;
          try { items.push(await upload(file, kind)); }
          catch (error) { uploadFailure = error; break; }
        }
        if (!isCurrent()) return;
        if (items.length) {
          if (role) {
            updates.delete(binding(items[0]));
            slots[role] = items[0];
          } else if (limit === 1) {
            if (draft.refs[0]) updates.delete(binding(draft.refs[0]));
            draft.refs = items;
          } else draft.refs = [...draft.refs, ...items].filter((item, index, all) => all.findIndex(row => row.id === item.id) === index).slice(0, limit);
          initializeInputs(draft);
          saveDraft(targetPage);
          if (targetPage === key()) { hideRecentPreview = true; renderComposer(); }
        }
        if (uploadFailure) throw uploadFailure;
      } catch (error) {
        if (isCurrent()) throw error;
      } finally { finish(); }
    };
    const mediaType = kind === 'video' ? '.mp4,.mov,.m4v,video/mp4,video/quicktime' : 'image/*,.heic,.heif';
    box.append(node('strong', name), actions(buildFileInput(kind === 'video' ? '上传视频' : '上传图片', mediaType, add, limit > 1),
      button('从素材库选', action(() => pickMedia(kind, item => add([], item), () => sameDraft() && key() === targetPage)))));
    box.addEventListener('dragover', event => { event.preventDefault(); box.classList.add('is-over'); });
    box.addEventListener('dragleave', () => box.classList.remove('is-over'));
    box.addEventListener('drop', async event => {
      event.preventDefault(); box.classList.remove('is-over');
      try { await add([...event.dataTransfer.files]); } catch (error) { toast(error.message, true); }
    });
    if (numbered && refs.length) box.append(node('small', '用卡片图号引用素材。可直接把图号插入提示词。'));
    group.dataset.inputRole = role || 'main';
    if (role && slots === draft.keyframes) {
      group.setAttribute('role', 'group');
      group.setAttribute('aria-label', name);
    }
    group.append(box);
    for (const [index, ref] of refs.entries()) {
      const entry = node('div', null, 'reference'), info = node('div');
      const ordinal = numbered ? '参考图 ' + ref.referenceNumber : limit > 1 ? '参考图 ' + (index + 1) : '';
      info.append(node('strong', ref.name, 'ref-name'), node('small', [ordinal, sizeLabel(ref)].filter(Boolean).join(' · ')));
      const thumb = ref.kind === 'image' ? mediaElement(ref, true) : node('span', '▷', 'media-icon');
      entry.append(thumb, info);
      const swap = offset => {
        const at = index + offset;
        [draft.refs[index], draft.refs[at]] = [draft.refs[at], draft.refs[index]]; saveDraft(); renderComposer();
      };
      const up = button('↑', () => swap(-1)), down = button('↓', () => swap(1));
      up.setAttribute('aria-label', '向前移动参考图'); down.setAttribute('aria-label', '向后移动参考图');
      up.disabled = index === 0; down.disabled = index === refs.length - 1;
      const beginUpdate = () => {
        const tracked = trackUpdate(binding(ref));
        const position = () => role ? (slots[role]?.id === ref.id ? 0 : -1)
          : draft.refs.findIndex(item => item.id === ref.id);
        const isCurrent = () => tracked.isCurrent() && position() >= 0;
        const apply = (updated, append = false) => {
          if (!isCurrent()) return;
          if (append) {
            if (!mediaOperations.has(draft.operation) || draft.refs.length >= maxReferences(model, draft.operation)) {
              throw new Error('当前工作流没有新的蒙版参考位。');
            }
            draft.refs.push(updated);
          } else if (role) slots[role] = updated;
          else draft.refs.splice(position(), 1, { ...updated, referenceNumber: ref.referenceNumber });
          initializeInputs(draft);
          saveDraft(targetPage);
          if (key() === targetPage) renderComposer();
        };
        return { apply, isCurrent, finish: tracked.finish };
      };
      const prepare = ref.kind === 'image' ? select('_prepare', [['', '缩放参考图'], ...imagePrep], '', action(async event => {
        const input = event.target, preset = input.value;
        if (!preset) return;
        const { apply, isCurrent, finish } = beginUpdate();
        try { if (isCurrent()) apply(await studio('prepare', { id: ref.id, preset })); }
        catch (error) { if (isCurrent()) throw error; }
        finally { finish(); input.value = ''; }
      })) : null;
      prepare?.setAttribute('aria-label', '处理参考图片尺寸');
      const insert = numbered ? button('插入' + ordinal, () => {
        const input = form.elements.prompt;
        if (!input) return;
        const text = '[' + ordinal + ']';
        if (input.value.length - (input.selectionEnd - input.selectionStart) + text.length > input.maxLength) {
          toast('提示词已达长度上限。', true); return;
        }
        input.setRangeText(text, input.selectionStart, input.selectionEnd, 'end');
        input.focus();
        input.dispatchEvent(new Event('input', { bubbles: true }));
      }) : null;
      entry.append(actions(button('预览', () => inspect(ref)), !role && limit > 1 ? up : null, !role && limit > 1 ? down : null, prepare,
        ref.kind === 'image' && model?.id === 'qwen-image-2.1' ? button('标注', () => annotate(ref, beginUpdate)) : null,
        insert,
        button('移除', () => {
          updates.delete(binding(ref));
          if (uploadSlot) updates.delete(uploadSlot);
          if (role) delete slots[role]; else draft.refs.splice(index, 1);
          saveDraft(); renderComposer();
        })));
      list.append(entry);
    }
    group.append(list);
    return group;
  }

  function composerRequest(draft, prompt) {
    const isTemplate = page === 'template';
    const media = mediaOperations.has(draft.operation) && !isTemplate ? inputAssets(draft).map(item => item.id) : [];
    const payload = { ...draft.params, installation: draft.installation,
      operation: isTemplate ? 'image.edit' : draft.operation, prompt, media };
    if (payload.seedVR2Size === 'manual') delete payload.seedVR2Size;
    if (isTemplate) {
      payload.template = templateID;
      payload.roles = Object.fromEntries(Object.keys(draft.roles).sort().map(role => [role, draft.roles[role].id]));
    }
    if (payload.expansion !== undefined) payload.expansion = Number(payload.expansion);
    if (payload.zImageBudget !== undefined) payload.zImageBudget = Number(payload.zImageBudget);
    return payload;
  }
  function submittedInputs(payload) {
    return JSON.stringify(Object.fromEntries(Object.keys(payload).sort().map(name => [name, payload[name]])));
  }
  function currentSubmission() {
    const draft = composerPages.includes(page) ? drafts[key()] : null;
    const submission = draft?.submission;
    if (!submission?.requestID) return null;
    const { prompt, missing } = resolveInstructions(draft, page === 'template');
    return !missing.length && submission.inputs === submittedInputs(composerRequest(draft, prompt)) ? submission : null;
  }
  function acknowledgeSubmission(target, submission) {
    const workspace = getSession()?.workspace, draft = drafts[target];
    if (!workspace || !submission.awaitingReceipt || draft?.submission !== submission) return;
    const stored = preference(draftStorageKey(workspace) + '/' + target);
    const stillSaved = JSON.stringify(stored?.active) === JSON.stringify(draft);
    delete submission.awaitingReceipt;
    // A background receipt must leave a newer draft from another tab active.
    if (stillSaved) saveDraft(target);
  }
  async function submitDraft(target, error, instruction) {
    if (busyToken || target !== form || !activeDraft.installation) return;
    const draftKey = key(), current = activeDraft;
    const payload = composerRequest(current, instruction), inputs = submittedInputs(payload);
    const previous = current.submission;
    const submission = previous?.awaitingReceipt && previous.inputs === inputs ? previous
      : { requestID: createID(), inputs, awaitingReceipt: true };
    const { requestID } = submission;
    const workspace = getSession()?.workspace;
    const token = { requestID };
    busyToken = token;
    const currentConnection = () => busyToken === token && getSession()?.workspace === workspace;
    refreshComposerSubmission();
    error.hidden = true;
    current.submission = submission;
    // The Mac can accept the request before the browser gets the response.
    saveDraft(draftKey);
    renderPreview();
    try {
      let created;
      const request = { ...payload, requestID };
      try { created = await studio('submit', request); }
      catch (error) {
        if (!(error instanceof TypeError) || !currentConnection()) throw error;
        created = await studio('submit', request);
      }
      if (!currentConnection()) return;
      acknowledgeSubmission(draftKey, submission);
      if (currentSubmission() === submission && !(canvasTask?.requestID === requestID && canvasTask.job)) {
        canvasTask = { requestID, job: created[0] };
      }
      // An older poll may still be waiting for its response without the new job.
      jobReply = jobRequest;
      if (page !== 'jobs' || jobScope !== 'host') {
        jobs = [...created.filter(entry => !jobs.some(job => job.id === entry.id)), ...jobs];
        renderJobs();
      }
      renderPreview();
      if (window.matchMedia('(max-width: 720px)').matches && currentSubmission() === submission) {
        const behavior = matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth';
        $(page).querySelector('.canvas')?.scrollIntoView({ block: 'start', behavior });
      }
      toast(created.length > 1 ? '已提交创作与后续超分。' : '已提交到 Mac 的任务队列。');
      refreshJobs().catch(() => {});
    } catch (failure) {
      if (!currentConnection() || !submission.awaitingReceipt) return;
      const feedback = currentSubmission() === submission ? form.querySelector('.submission-feedback') : null;
      if (failure.status >= 400 && failure.status < 500 && drafts[draftKey] === current && current.submission === submission) {
        current.submission = previous === submission ? undefined : previous;
        saveDraft(draftKey);
      }
      const message = failure.message || '任务提交失败。';
      if (feedback) { feedback.textContent = message; feedback.hidden = false; }
      toast(message, true);
    } finally {
      if (busyToken === token) busyToken = null;
      if (getSession()?.workspace === workspace && composerPages.includes(page)) {
        refreshComposerSubmission?.();
        renderPreview();
      }
    }
  }

  function mediaElement(item, mini = false) {
    const media = node(item.kind === 'video' ? 'video' : 'img');
    if (item.kind === 'video') {
      media.src = item.url; media.preload = mini ? 'none' : 'metadata';
      media.playsInline = true; media.controls = !mini;
    } else {
      media.alt = mini ? '' : item.name || '图片预览';
      media.src = mini && item.preview?.endsWith('/preview') ? item.preview + '?size=320'
        : item.full ? item.url : item.preview || item.url;
      if (mini) { media.loading = 'lazy'; media.decoding = 'async'; }
    }
    return media;
  }
  function sizeLabel(asset) { return asset?.width && asset?.height ? asset.width + ' × ' + asset.height : ''; }
  function downloaded(item) {
    const anchor = link('下载', item.url + '?download=1', 'button');
    anchor.download = '';
    return anchor;
  }
  function showDialog(title, children) {
    $('dialog-title').textContent = title;
    setChildren($('dialog-content'), children);
    if (!$('media-dialog').open) $('media-dialog').showModal();
  }
  function sampleCaption() {
    const row = node('div', null, 'sample-caption'), copy = node('div');
    copy.append(node('h3', '琥珀折光'), node('p', '竖纹玻璃、暖色硬光与长阴影。'));
    const use = button('使用示例提示词', () => {
      const input = form.elements.prompt;
      const existing = input.value.trimEnd();
      const next = !existing ? amberPrompt : existing.includes(amberPrompt) ? existing : existing + '\n' + amberPrompt;
      if (next.length > input.maxLength) { toast('提示词已接近长度上限，无法添加示例。', true); return; }
      input.value = next; updateForm(); input.focus(); input.setSelectionRange(next.length, next.length);
    });
    use.title = '将示例添加到当前提示词';
    use.append(icon('arrow'));
    row.append(copy, use);
    return row;
  }
  function jobProgress(job) {
    const meter = node('progress');
    meter.setAttribute('aria-label', '任务进度');
    updateJobProgress(meter, job);
    return meter;
  }
  function updateJobProgress(meter, job) {
    const max = job.total > 0 ? job.total : 1;
    if (meter.max !== max) meter.max = max;
    const value = job.total > 0 && job.completed >= 0 ? Math.min(job.total, job.completed) : null;
    if (value === null) meter.removeAttribute('value');
    else if (!meter.hasAttribute('value') || meter.value !== value) meter.value = value;
  }
  function renderPreview() {
    if (!composerPages.includes(page)) return;
    const panel = $(page).querySelector('[data-preview]');
    if (!panel || !activeDraft || activeDraft !== drafts[key()]) return;
    const ref = page === 'template' ? Object.values(activeDraft.roles)[0]
      : mediaOperations.has(activeDraft.operation) ? inputAssets(activeDraft)[0] : null;
    const requestID = currentSubmission()?.requestID;
    const inScope = job => page === 'template' ? job.template === templateID
      : !job.template && job.operation === activeDraft.operation;
    const recent = requestID || ref || hideRecentPreview ? null
      : jobs.find(job => job.state === 'succeeded' && job.output && inScope(job));
    const matched = canvasTask?.requestID === requestID ? canvasTask?.job : undefined;
    const selected = requestID ? matched : recent;
    const waiting = requestID && !selected;
    const submitting = waiting && busyToken?.requestID === requestID;
    const unavailable = waiting && matched === null && !submitting;
    const waitingStatus = waiting && (submitting ? '正在提交…' : unavailable ? '未找到本次任务' : '正在查询本次任务…');
    const hash = JSON.stringify([requestID, waitingStatus, selected?.id, selected?.state, selected?.position,
      selected?.completed, selected?.total, selected?.phase, selected?.livePreview, selected?.output?.url, selected?.error,
      ref?.id, pendingCancellations.has(selected?.id)]);
    if (hash === previewKey) return;
    previewKey = hash;
    const sample = !requestID && !selected && !ref && page === 'create' && activeDraft.operation === 'image.generate';
    const title = node('div', null, 'canvas-title');
    const name = node('h2', requestID ? (selected?.output ? '本次结果' : '本次任务') : recent ? '最近作品' : '画布预览');
    name.prepend(icon('frame'));
    const status = selected ? states[selected.state] : waiting ? waitingStatus : sample ? '提示词示例' : ref ? '输入素材'
      : form.querySelector('input[type=file]') ? '等待素材' : '待生成';
    title.append(name, node('small', status));
    const canvas = node('div', null, 'preview');
    if (selected?.output) canvas.append(mediaElement(selected.output));
    else if (selected?.livePreview) canvas.append(mediaElement({ url: selected.livePreview, kind: 'image', name: '实时采样预览' }));
    else if (ref && !waiting) canvas.append(mediaElement(ref));
    else if (sample) {
      canvas.classList.add('sample-photo');
      canvas.append(picture('/amber-study.webp', '琥珀色竖纹玻璃在石台上投下折射光影'));
    }
    else {
      const input = form.querySelector('input[type=file]'), video = activeDraft.operation.startsWith('video.');
      const add = !requestID && !selected && input ? button('选择' + (activeDraft.operation === 'video.upscale' ? '视频' : '图片'), () => input.click()) : null;
      const back = unavailable ? button('返回草稿预览', () => {
        if (currentSubmission()?.requestID !== requestID) return;
        delete activeDraft.submission;
        hideRecentPreview = false;
        saveDraft(); renderPreview();
      }) : null;
      const heading = selected ? states[selected.state] : waiting ? waitingStatus : input ? '添加第一份素材' : '等待生成';
      const detail = selected ? progressText(selected) : waiting ? '任务进入 Mac 队列后，进度会显示在这里。'
        : input ? '在画布中查看源素材和生成结果。' : '填写提示词并提交后，可在此查看进度和结果。';
      canvas.append(emptyState(video ? 'video' : 'image', heading, detail, back || add));
    }
    const buttons = selected?.output ? actions(button('查看详情', () => inspect(selected.output, selected)),
      downloaded(selected.output), button('继续使用', () => reuseMedia(selected.output))) : selected && !terminal.has(selected.state) ?
      actions(button('查看进度', () => { location.hash = '#jobs'; }),
        canCancelJob(selected) ? cancelTaskButton(selected, '取消任务') : null) : null;
    const error = selected?.error ? node('p', selected.error, 'form-message') : null;
    setChildren(panel, [title, canvas, sample && sampleCaption(),
      selected && !terminal.has(selected.state) && jobProgress(selected), buttons, error]);
  }

  function useInComposer(item, target) {
    const chosenPage = target.endsWith('.upscale') ? 'upscale' : 'create';
    return offerDraftReuse(chosenPage, async () => {
      await loadCatalog();
      const model = modelForOperation(target, drafts[chosenPage]?.model);
      return { ...draftDefaults(model, model?.installations[0], target), prompt: '', refs: [item] };
    });
  }
  function reuseMedia(item) {
    const buttons = item.kind === 'video' ? [['视频超分', 'video.upscale']] :
      [['继续编辑', 'image.edit'], ['图生视频', 'video.image'], ['图片超分', 'image.upscale']];
    const options = buttons.map(([title, operation]) => button(title, action(() => useInComposer(item, operation))));
    showDialog('使用此素材', [actions(...options)]);
  }
  function inspect(item, job, removeUpload) {
    const view = node('div', null, 'media-large');
    const output = item.kind === 'image' && item.url.endsWith(item.id) && job?.output
      ? { ...item, full: true } : item;
    const show = media => { view.replaceChildren(mediaElement(media)); };
    show(output);
    const controls = actions(downloaded(item), button('用作素材', () => reuseMedia(item)));
    if (removeUpload) controls.append(button('移除上传素材', action(() => removeUpload(view)), 'ghost'));
    if (job?.comparison) {
      controls.prepend(button('查看原始输入', () => show({ ...job.comparison, name: '原始输入' })));
      if (job.lastFrame) controls.prepend(button('查看尾帧', () => show({ url: job.lastFrame, kind: 'image', name: '尾帧' })));
      controls.prepend(button('查看输出', () => show(output)));
      if (job.comparison.kind === output.kind) {
        controls.prepend(button('拖动对比', () => view.replaceChildren(comparison(output, job.comparison))));
      }
    }
    const details = [sizeLabel(item), item.frames > 1 ? item.frames + ' 帧' : '', item.fps > 1 ? item.fps + ' FPS' : '',
      job?.route, job ? '种子 ' + job.seed : '', job?.prompt].filter(Boolean);
    showDialog(jobTitle(job) || item.name, [view, controls, node('p', details.join('\n'), 'media-details')]);
  }
  function comparison(output, source) {
    const stage = node('div', null, 'comparison');
    const stack = node('div', null, 'comparison-stack');
    const result = mediaElement(output);
    const original = mediaElement({ ...source, name: '原始素材' });
    original.classList.add('comparison-original');
    const divider = node('div', null, 'comparison-divider');
    divider.setAttribute('aria-hidden', 'true');
    stack.append(result, original, divider);
    const range = node('input');
    range.type = 'range'; range.min = '0'; range.max = '100'; range.value = '50';
    range.setAttribute('aria-label', '原始素材与输出对比分界线');
    const position = () => stack.style.setProperty('--split', range.value + '%');
    range.addEventListener('input', position); position();
    const labels = node('div', null, 'comparison-labels');
    labels.append(node('span', '原始'), node('span', '输出'));
    if (output.kind === 'video') {
      original.muted = true; original.controls = false;
      const sync = () => {
        if (original.readyState && Math.abs(original.currentTime - result.currentTime) > .08) original.currentTime = result.currentTime;
      };
      result.addEventListener('play', () => { sync(); void original.play().catch(() => {}); });
      result.addEventListener('pause', () => original.pause());
      result.addEventListener('seeked', sync);
      result.addEventListener('timeupdate', sync);
      original.addEventListener('loadedmetadata', sync);
    }
    stage.append(stack, labels, range);
    return stage;
  }
  function galleryCard(item, title, callback) {
    const card = node('article', null, 'gallery-card'), control = button('', callback);
    control.setAttribute('aria-label', '查看 ' + title);
    if (item.kind === 'video') {
      const mark = node('span', '视频', 'video-thumb'); mark.prepend(icon('video')); control.append(mark);
    } else control.append(mediaElement(item, true));
    card.append(control, node('strong', title), node('small', sizeLabel(item)));
    return card;
  }
  async function pickMedia(kind, onPick, isCurrent) {
    const version = ++pickerVersion;
    const current = () => version === pickerVersion && isCurrent();
    const first = await fetchLibraryPage('own');
    if (!current()) return;
    const gallery = node('div', null, 'gallery'), controls = actions();
    const visible = new Map();
    const append = page => {
      for (const item of [...page.outputs.map(row => row.output), ...page.uploads]) {
        if (item?.kind !== kind || visible.has(item.id)) continue;
        visible.set(item.id, galleryCard(item, item.name, action(async () => {
          if (!current()) return;
          await onPick(item);
          if (gallery.isConnected && current()) $('media-dialog').close();
        })));
      }
      setChildren(gallery, visible.size ? [...visible.values()] : [message('这个分类暂时没有素材。')]);
      setChildren(controls, [page.nextCursor ? button('加载更多', action(async () => {
        let next;
        try { next = await fetchLibraryPage('own', page.nextCursor); }
        catch (error) {
          if (!gallery.isConnected || !current()) return;
          if (error.status !== 409) throw error;
          next = await fetchLibraryPage('own');
          visible.clear();
          if (gallery.isConnected && current()) toast('素材库已变化，已重新加载。');
        }
        if (gallery.isConnected && current()) append(next);
      })) : null]);
    };
    append(first);
    showDialog('选择素材', [gallery, controls]);
  }
  function annotate(ref, beginUpdate) {
    const board = node('div', null, 'paint-board'), image = mediaElement(ref), canvas = node('canvas');
    const context = canvas.getContext('2d'), points = [];
    let stroke;
    const brush = (event, start) => {
      const rect = canvas.getBoundingClientRect();
      const point = [Math.max(0, Math.min(canvas.width, (event.clientX - rect.left) * canvas.width / rect.width)),
        Math.max(0, Math.min(canvas.height, (event.clientY - rect.top) * canvas.height / rect.height))];
      if (start) { stroke = []; points.push(stroke); }
      stroke.push(point);
      draw(context, '#ff4b4b');
    };
    const draw = (target, color) => {
      target.strokeStyle = target.fillStyle = color;
      target.lineWidth = Math.max(4, Math.min(canvas.width, canvas.height) * .026);
      target.lineCap = target.lineJoin = 'round';
      for (const trail of points) {
        target.beginPath(); target.moveTo(...trail[0]);
        if (trail.length === 1) target.lineTo(trail[0][0] + .01, trail[0][1]);
        else for (const p of trail.slice(1)) target.lineTo(...p);
        target.stroke();
      }
    };
    image.addEventListener('load', () => { canvas.width = image.naturalWidth; canvas.height = image.naturalHeight; });
    canvas.addEventListener('pointerdown', event => { canvas.setPointerCapture(event.pointerId); brush(event, true); });
    canvas.addEventListener('pointermove', event => { if (stroke) brush(event, false); });
    for (const end of ['pointerup', 'pointercancel']) canvas.addEventListener(end, () => { stroke = null; });
    board.append(image, canvas);
    const save = mask => action(async () => {
      if (!points.length || !image.naturalWidth) throw new Error('请先在图上画出编辑区域。');
      const { apply, isCurrent, finish } = beginUpdate();
      const out = node('canvas'); out.width = canvas.width; out.height = canvas.height;
      const target = out.getContext('2d');
      if (mask) { target.fillStyle = '#000'; target.fillRect(0, 0, out.width, out.height); }
      else target.drawImage(image, 0, 0);
      draw(target, mask ? '#fff' : '#ff4b4b');
      try {
        const blob = await new Promise(resolve => out.toBlob(resolve, 'image/png'));
        if (!isCurrent()) return;
        if (!blob) throw new Error('无法生成标注。');
        const stored = await upload(new File([blob], mask ? '蒙版.png' : '标注.png', { type: 'image/png' }), 'image');
        apply(stored, mask);
        if (board.isConnected && $('media-dialog').open) $('media-dialog').close();
      } catch (error) {
        if (isCurrent()) throw error;
      } finally { finish(); }
    });
    showDialog('标注参考图', [board, actions(button('撤销笔画', () => {
      points.pop(); context.clearRect(0, 0, canvas.width, canvas.height); draw(context, '#ff4b4b');
    }), page !== 'template' ? button('添加蒙版', save(true)) : null, button('保存标注', save(false), 'primary'))]);
  }

  function progressText(job) {
    const count = job.total > 0 && job.completed > 0 ? job.completed + ' / ' + job.total : '';
    return [states[job.state], job.position ? '队列第 ' + job.position + ' 位' : '',
      !terminal.has(job.state) ? phases[job.phase] || '' : '', count].filter(Boolean).join(' · ');
  }
  function jobTitle(job) { return job ? job.label || operations[job.operation] || '任务' : ''; }
  function canCancelJob(job) {
    return !terminal.has(job.state) && !['cancelling', 'cleanup_pending'].includes(job.state);
  }
  function cancelTaskButton(job, label, classes) {
    const control = button(label, () => cancelJob(job), classes);
    control.disabled = pendingCancellations.has(job.id);
    return control;
  }
  function confirmCancellationRead(id, read) {
    const confirmedAfter = pendingCancellations.get(id)?.confirmedAfter;
    if (confirmedAfter !== undefined && read > confirmedAfter) pendingCancellations.delete(id);
  }
  async function cancelJob(job) {
    if (!canCancelJob(job) || pendingCancellations.has(job.id)) return;
    const workspace = getSession()?.workspace, request = {};
    const isCurrent = () => pendingCancellations.get(job.id) === request && getSession()?.workspace === workspace;
    pendingCancellations.set(job.id, request);
    renderJobs(); renderPreview();
    try { await studio('cancel', { id: job.id }); }
    catch (error) {
      if (!isCurrent()) return;
      pendingCancellations.delete(job.id);
      renderJobs(); renderPreview();
      toast(error.message || '无法取消任务。', true);
      return;
    }
    if (!isCurrent()) return;
    // A read started before the acknowledgment cannot settle the cancellation lock.
    request.confirmedAfter = jobRequest;
    toast('已请求取消任务。');
    try { await refreshJobs(); }
    catch { /* Queue status already reports the refresh failure. */ }
  }
  async function mutateJob(path, job, ask) {
    if (ask && !confirm(ask)) return;
    const workspace = getSession()?.workspace;
    await studio(path, { id: job.id });
    if (getSession()?.workspace !== workspace) return;
    if (path === 'delete') {
      // Queue replies started before the confirmed deletion can still contain the record.
      jobReply = jobRequest;
      jobs = jobs.filter(row => row.id !== job.id);
      if (canvasTask?.job?.id === job.id) canvasTask.job = null;
      renderJobs(); renderPreview();
      toast('已删除任务记录。');
      try { await refreshJobs(); }
      catch { /* Queue status already reports the refresh failure. */ }
      return;
    }
    if (path === 'trash') {
      const withoutOutput = row => row.id === job.id ? { ...row, output: undefined } : row;
      // A queue reply started before the confirmed trash can still contain the file.
      jobReply = jobRequest;
      jobs = jobs.map(withoutOutput);
      if (canvasTask?.job?.id === job.id) canvasTask.job = withoutOutput(canvasTask.job);
      renderJobs(); renderPreview();
      await Promise.allSettled([discardGalleryItem('outputs', job.id, '已移入 Mac 废纸篓。'), refreshJobs()]);
      return;
    }
  }
  function reuseJob(job) {
    const target = job.template ? 'template/' + job.template : job.operation.endsWith('.upscale') ? 'upscale' : 'create';
    return offerDraftReuse(target, async isCurrent => {
      const modelCatalog = await loadCatalog();
      if (!isCurrent()) return;
      const { installation, operation, prompt, media, roles, template, referenceAssets = [], referenceOrder, missingReferences, ...params } =
        await studio('reuse', { id: job.id });
      const byID = new Map(referenceAssets.map(asset => [asset.id.toLowerCase(), asset]));
      const find = id => typeof id === 'string' ? byID.get(id.toLowerCase()) : undefined;
      const model = modelCatalog.models.find(row => row.installations.some(item => item.id === installation));
      const inputs = (referenceOrder ?? media ?? []).map(find);
      const keyframes = operation === 'video.keyframes'
        ? Object.fromEntries(keyframeSlots.map(([role], index) => [role, inputs[index]])) : undefined;
      const numbered = !template && operation === 'image.edit';
      const refs = keyframes ? [] : inputs.flatMap((asset, index) =>
        asset ? [numbered ? { ...asset, referenceNumber: index + 1 } : asset] : []);
      return { model: model?.id || '', installation, operation, prompt, params, missingReferences,
        refs, keyframes, nextReferenceNumber: numbered ? inputs.length + 1 : undefined,
        roles: Object.fromEntries(Object.entries(roles || {}).map(([role, id]) => [role, find(id)]).filter(([, item]) => item)) };
    });
  }
  function renderJobs() {
    if (page !== 'jobs') return;
    const manager = getSession()?.canManage === true;
    let selected = jobs;
    if (jobFilter === 'active') selected = selected.filter(job => !terminal.has(job.state));
    if (jobFilter === 'done') selected = selected.filter(job => job.state === 'succeeded');
    if (jobFilter === 'failed') selected = selected.filter(job => ['failed', 'cancelled', 'interrupted'].includes(job.state));
    const active = jobs.filter(job => !terminal.has(job.state)).length;
    const done = jobs.filter(job => job.state === 'succeeded').length;
    const tabsKey = JSON.stringify([jobFilter, jobs.length, active, done]);
    if (tabsKey !== jobTabsKey) {
      jobTabsKey = tabsKey;
      setTabs($('job-filters'), [['all', '全部', false, jobs.length], ['active', '进行中', false, active],
        ['done', '已完成', false, done], ['failed', '已停止', false, jobs.length - active - done]], jobFilter, filter => {
        jobFilter = filter; renderJobs();
      });
    }
    const optionsKey = JSON.stringify([manager, jobScope]);
    if (optionsKey !== jobOptionsKey) {
      jobOptionsKey = optionsKey;
      const scope = manager ? button(jobScope === 'own' ? '查看 Mac / API 任务' : '返回此浏览器任务', action(async () => {
        jobScope = jobScope === 'own' ? 'host' : 'own'; scopeVersion++; jobs = []; renderJobs();
        await refreshJobs();
      })) : null;
      setChildren($('job-options'), [scope, $('refresh')]);
    }
    $('job-status').hidden = selected.length > 0;
    const emptyKey = selected.length ? null : JSON.stringify([jobFilter, jobScope, jobs.length]);
    if (emptyKey && emptyKey !== jobEmptyKey) {
      const own = jobScope === 'own';
      $('job-status').replaceChildren(jobs.length
        ? emptyState('jobs', '没有符合此筛选的任务', '', button('查看全部任务', () => { jobFilter = 'all'; renderJobs(); }))
        : emptyState('jobs', '队列中还没有任务', own ? '提交创作后，可以在这里查看进度、下载和复用结果。' : 'Mac 与本地 API 的任务会显示在这里。',
          own ? link('去创作', '#create', 'button') : null));
    }
    jobEmptyKey = emptyKey;
    const list = $('job-list'), focused = document.activeElement;
    const selectedIDs = new Set(selected.map(job => job.id));
    for (const [id, row] of jobRows) {
      if (!selectedIDs.has(id)) { row.element.remove(); jobRows.delete(id); }
    }
    let restoreFocus = list.contains(focused) ? focused : null;
    for (const [index, job] of selected.entries()) {
      let row = jobRows.get(job.id);
      const signature = JSON.stringify([job.state, jobTitle(job), job.source, job.model, job.created, job.operation,
        job.width, job.height, job.state === 'succeeded' ? job.elapsed : null, job.route, job.error, job.output,
        job.canDelete, job.deleteBlockedReason]);
      if (row?.signature !== signature) {
        const replacement = buildJobRow(job);
        if (row?.element.contains(focused)) {
          restoreFocus = [...replacement.element.querySelectorAll('button, a')].find(item => item.textContent === focused.textContent);
        }
        row?.element.remove();
        row = replacement; row.signature = signature;
        jobRows.set(job.id, row);
      }
      row.job = job;
      if (row.cancel) row.cancel.disabled = pendingCancellations.has(job.id);
      if (row.meter) {
        const detail = progressText(job);
        if (row.detail.textContent !== detail) row.detail.textContent = detail;
        updateJobProgress(row.meter, job);
      }
      if (list.children[index] !== row.element) list.insertBefore(row.element, list.children[index] ?? null);
    }
    if (restoreFocus?.isConnected && document.activeElement !== restoreFocus) restoreFocus.focus({ preventScroll: true });
  }

  function buildJobRow(job) {
    const row = { job, element: node('li', null, 'card') };
    const left = node('div', null, 'job-info');
    const time = new Date(job.created).toLocaleString('zh-CN', { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit' });
    const stateTag = node('span', states[job.state] || job.state, 'tag');
    stateTag.dataset.state = job.state;
    left.append(node('h3', jobTitle(job)), actions(stateTag, node('small', [job.source, job.model, time].filter(Boolean).join(' · '))));
    if (!terminal.has(job.state)) {
      row.detail = node('p');
      row.meter = jobProgress(job);
      left.append(row.detail, row.meter);
    } else if (job.state === 'succeeded') {
      left.append(node('p', [sizeLabel(job), job.elapsed > 0 ? job.elapsed.toFixed(1) + ' 秒' : '', job.route].filter(Boolean).join(' · ')));
    }
    if (job.error) left.append(node('p', job.error, 'job-error'));
    const buttons = actions(job.output ? button('查看结果', () => inspect(row.job.output, row.job)) : null,
      job.output && downloaded(job.output));
    if (terminal.has(job.state)) {
      const remove = button('删除记录', action(() => mutateJob('delete', row.job, '删除这项任务记录？')), 'ghost');
      remove.disabled = job.canDelete === false;
      if (remove.disabled && job.deleteBlockedReason) left.append(node('small', job.deleteBlockedReason));
      buttons.append(button('复用设置', action(() => reuseJob(row.job))), remove);
    } else if (canCancelJob(job)) {
      row.cancel = cancelTaskButton(job, '取消', 'action-danger');
      buttons.append(row.cancel);
    }
    const thumb = node('div', null, 'job-thumb');
    thumb.append(job.output?.kind === 'image' ? mediaElement(job.output, true) : icon(job.operation.startsWith('video.') ? 'video' : 'image'));
    row.element.append(thumb, left, buttons);
    return row;
  }

  function fetchLibraryPage(scope, cursor) {
    const query = new URLSearchParams();
    if (scope === 'host') query.set('scope', 'host');
    if (cursor) query.set('cursor', cursor);
    const parameters = query.toString();
    return studio('library' + (parameters ? '?' + parameters : ''));
  }
  async function renderLibrary(scope = libraryScope, cursor) {
    const workspace = getSession()?.workspace;
    const previousScope = libraryScope;
    const switching = scope !== previousScope;
    const version = switching ? ++libraryScopeVersion : libraryScopeVersion;
    const request = ++libraryRequest;
    const isCurrent = () => page === 'library' && getSession()?.workspace === workspace &&
      version === libraryScopeVersion && previousScope === libraryScope && (switching || request === libraryRequest);
    let append = Boolean(cursor);
    let view;
    try { view = await fetchLibraryPage(scope, cursor); }
    catch (error) {
      if (!isCurrent()) return;
      if (!cursor || error.status !== 409) throw error;
      view = await fetchLibraryPage(scope);
      append = false;
      if (isCurrent()) toast('素材库已变化，已重新加载。');
    }
    if (!isCurrent()) return;
    libraryScope = scope;
    if (append) {
      const join = (current, next) => [...new Map([...current, ...next].map(item => [item.id, item])).values()];
      library = { outputs: join(library.outputs, view.outputs), uploads: join(library.uploads, view.uploads), nextCursor: view.nextCursor };
    } else library = view;
    renderGallery();
  }
  async function discardGalleryItem(collection, id, notice) {
    library[collection] = library[collection].filter(item => item.id !== id);
    toast(notice);
    if (page !== 'library') return;
    const workspace = getSession()?.workspace, version = libraryScopeVersion;
    renderGallery();
    try { await renderLibrary(); }
    catch (error) {
      if (page === 'library' && getSession()?.workspace === workspace && libraryScopeVersion === version) {
        toast(notice + '素材库刷新失败。' + (error.message || '请稍后重试。'), true);
      }
    }
  }
  function draftUsesUpload(collection, id) {
    const { preserved, ...current } = collection;
    return [...Object.values(current), ...Object.values(preserved || {}).flat()].some(draft =>
      (draft.refs || []).some(reference => reference.id === id) ||
      Object.values(draft.keyframes || {}).some(reference => reference?.id === id) ||
      Object.values(draft.roles || {}).some(reference => reference?.id === id));
  }
  function renderGallery() {
    const session = getSession();
    const manager = session?.canManage === true;
    const scope = libraryScope;
    const isOwn = scope === 'own';
    const libraryFilter = libraryFilters[scope];
    const add = buildFileInput('导入素材', 'image/*,.heic,.heif,video/mp4,video/quicktime,.mov,.m4v,.mp4', async files => {
      const current = () => session && getSession()?.workspace === session.workspace;
      try {
        for (const file of files) {
          if (!current()) return;
          await upload(file, /\.(mov|m4v|mp4)$/i.test(file.name) ? 'video' : 'image');
        }
        if (!current()) return;
        if (page === 'library') await renderLibrary();
        if (current()) toast('已添加到素材库。');
      } catch (error) {
        if (current()) throw error;
      }
    }, true);
    setChildren($('library-options'), [manager ? button(isOwn ? '查看 Mac 结果' : '返回我的素材',
      action(() => renderLibrary(isOwn ? 'host' : 'own'))) : null, isOwn ? add : null]);
    setTabs($('library-filters'), [['all', '全部'], ['image', '图片'], ['video', '视频'], ['uploads', '已上传', !isOwn]],
      libraryFilter, filter => {
        if (libraryScope !== scope) return;
        libraryFilters[scope] = filter;
        renderGallery();
      });
    const items = [];
    if (libraryFilter !== 'uploads') {
      for (const job of library.outputs) {
        if (libraryFilter !== 'all' && libraryFilter !== job.output?.kind) continue;
        if (!job.output) continue;
        const tile = galleryCard(job.output, jobTitle(job), () => inspect(job.output, job));
        tile.append(actions(downloaded(job.output), button('移入废纸篓', action(() => mutateJob('trash', job, '将这张作品移入 Mac 废纸篓？')), 'ghost')));
        items.push(tile);
      }
    }
    for (const asset of library.uploads) {
      if (!['all', 'uploads', asset.kind].includes(libraryFilter)) continue;
      const workspace = getSession()?.workspace;
      items.push(galleryCard(asset, asset.name, () => inspect(asset, null, async view => {
        if (getSession()?.workspace !== workspace) return;
        const checkUnused = () => {
          const saved = readStoredDrafts(workspace);
          if (draftUsesUpload(drafts, asset.id) || draftUsesUpload(saved, asset.id)) {
            throw new Error('此素材仍被草稿使用。请先在草稿中移除引用。');
          }
        };
        checkUnused();
        if (!confirm('移除这份上传素材？仍被任务使用的素材会保留。')) return;
        checkUnused();
        await studio('remove-upload', { id: asset.id });
        if (getSession()?.workspace !== workspace) return;
        if (view.isConnected && $('media-dialog').open) $('media-dialog').close();
        await discardGalleryItem('uploads', asset.id, '已移除上传素材。');
      })));
    }
    const empty = () => emptyState('library', libraryFilter === 'all' ? '素材库还是空的' : '这个分类还没有素材',
      isOwn ? '导入图片或视频，生成的作品也会保存在这里。' : 'Mac 和本地 API 的创作结果会出现在这里。',
      isOwn ? button('导入素材', () => add.querySelector('input').click()) : null);
    setChildren($('library-list'), items.length ? items : [empty()]);
    setChildren($('library-more'), [library.nextCursor ? button('加载更多', action(() => renderLibrary(scope, library.nextCursor))) : null]);
  }

  function posewearShowcase(app) {
    const hero = node('article', null, 'app-hero'), copy = node('div', null, 'app-hero-copy');
    const samples = app.url + 'samples/';
    const brand = node('span', 'PoseWear', 'app-wordmark'); brand.lang = 'en';
    copy.append(brand, node('h2', app.name), node('p', '选人物、服装与姿势，在同一张图上完成换装与造型。'),
      link('打开人物工作室 ↗', app.url, 'button primary'));

    const book = node('div', null, 'lookbook'), plates = node('div', null, 'look-plates');
    const figure = (source, label, classes) => {
      const item = node('figure', null, classes);
      item.append(picture(source), node('figcaption', label)); return item;
    };
    const person = figure(samples + 'demo-person.webp', '人物', 'look-input look-person');
    const reference = figure(samples + 'demo-outfit.webp', '服装', 'look-input look-ref');
    const result = figure('/look-outfit.webp', '换装结果', 'look-result');
    result.firstChild.alt = '同一人物换上参考图中的牛仔套装';
    plates.append(person, reference, result);
    const controls = node('div', null, 'look-controls');
    const picker = node('div', null, 'look-picker');
    picker.setAttribute('role', 'group'); picker.setAttribute('aria-label', 'PoseWear 样片');
    for (const [mode, title] of [['outfit', '换装'], ['pose', '换姿势']]) {
      const choice = button(title, () => {
        const pose = mode === 'pose';
        reference.firstChild.src = samples + (pose ? 'demo-pose-front.webp' : 'demo-outfit.webp');
        reference.lastChild.textContent = pose ? '姿势' : '服装';
        result.firstChild.src = pose ? '/look-pose.webp' : '/look-outfit.webp';
        result.firstChild.alt = pose ? '同一人物按姿势参考抬起手臂' : '同一人物换上参考图中的牛仔套装';
        result.lastChild.textContent = title + '结果';
        for (const item of picker.children) item.setAttribute('aria-pressed', String(item === choice));
      });
      choice.setAttribute('aria-pressed', String(mode === 'outfit')); picker.append(choice);
    }
    controls.append(node('span', '样片预览'), picker);
    book.append(plates, controls); hero.append(copy, book);
    return hero;
  }

  function templateCard(template, samples) {
    const tile = link(null, '#template/' + template.id, 'template-card');
    tile.setAttribute('aria-label', '打开模板 · ' + template.name);
    const art = node('div', null, 'template-art'); art.dataset.template = template.id;
    art.setAttribute('aria-hidden', 'true');
    const shots = {
      outfit: [samples + 'demo-outfit.webp'], identity: ['/cover.webp', '/look-outfit.webp'],
      face: ['/cover.webp'], outpaint: ['/amber-study.webp'], transparent: ['/template-cutout.webp']
    };
    if (samples && shots[template.id]) art.append(...shots[template.id].map(src => picture(src)));
    else art.append(icon('apps'));
    const head = node('div', null, 'template-title');
    head.append(node('h3', template.name), icon('arrow'));
    const detail = node('p', template.detail);
    detail.id = 'detail-' + template.id; tile.setAttribute('aria-describedby', detail.id);
    tile.append(art, head, detail); return tile;
  }

  async function renderAppTemplates(samples, isCurrent) {
    if (!isCurrent()) return;
    const target = $('template-list');
    if (!catalog) target.replaceChildren(message('正在读取创作模板…'));
    try {
      const modelCatalog = await loadCatalog();
      if (isCurrent()) setChildren(target, modelCatalog.templates.map(template => templateCard(template, samples)));
    } catch (error) {
      if (!isCurrent()) return;
      target.replaceChildren(emptyState('apps', '暂时无法读取创作模板', error.message,
        button('重试加载模板', () => renderAppTemplates(samples, isCurrent))));
    }
  }

  async function removeApp(id) {
    if (!confirm('从 Mac 移除此应用包？')) return;
    const session = getSession();
    await host('uninstallApp', { id });
    if (getSession() !== session) return;
    appsRequest++;
    const appList = $('app-list');
    [...appList.children].find(card => card.dataset.appId === id)?.remove();
    const notice = '已移除应用。';
    toast(notice);
    if (page !== 'apps') return;
    try { await renderApps(); }
    catch (error) {
      if (getSession() === session && page === 'apps') {
        toast(notice + '应用列表刷新失败。' + (error.message || '请稍后重试。'), true);
      }
    }
  }

  async function renderApps() {
    const workspace = getSession()?.workspace, request = ++appsRequest;
    const isCurrent = () => page === 'apps' && getSession()?.workspace === workspace && request === appsRequest;
    let apps;
    try { apps = await api('/api/apps'); }
    catch (error) {
      if (isCurrent()) throw error;
      return;
    }
    if (!isCurrent()) return;
    const admin = getSession()?.canManage === true;
    setChildren($('app-admin'), [admin ? buildFileInput('安装 .tcapp', '.tcapp', async ([file]) => {
      await upload(file, 'app', base + 'host/upload'); await renderApps(); toast('应用已安装。');
    }) : null]);
    const peopleStudio = apps.find(app => app.id === 'org.turbocider.people-studio');
    setChildren($('app-list'), apps.map(app => {
      if (app === peopleStudio) return posewearShowcase(app);
      const card = node('article', null, 'card tile');
      card.dataset.appId = app.id;
      const foot = actions();
      foot.append(link(app.official ? `打开 ${app.name} ↗` : '打开应用 ↗', app.url, 'button'));
      if (admin && !app.official) foot.append(button('移除', action(() => removeApp(app.id))));
      card.append(icon('apps'), node('h3', app.name), node('p', app.description),
        node('small', app.permissions.join('、')), foot);
      return card;
    }));
    void renderAppTemplates(peopleStudio ? peopleStudio.url + 'samples/' : null, isCurrent);
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return '—';
    return bytes >= 1024 ** 3 ? (bytes / 1024 ** 3).toFixed(1) + ' GiB' : (bytes / 1024 ** 2).toFixed(1) + ' MiB';
  }
  function selectInstallation(model, installation, upside) {
    const target = upside ? 'upscale' : 'create';
    const operation = model.operations.find(item => item.endsWith('.upscale') === upside);
    return offerDraftReuse(target, () => draftDefaults(model, installation, operation));
  }
  async function modelCommand(name, payload, notice) {
    await host(name, payload);
    if (notice) toast(notice);
    await refreshDevices();
  }
  function showModels(requestedModel) {
    if (page !== 'models') return;
    const target = $('models'), currentOpen = new Set([...target.querySelectorAll('details[open]')].map(row => row.dataset.id));
    const admin = getSession()?.canManage === true;
    const refresh = button('刷新模型列表', action(async () => { await loadCatalog(true); showModels(); }));
    const intro = heading('模型中心', '选择 Mac 已安装的模型与 LoRA，或查看可下载版本。', refresh);
    const rows = node('div', null, 'models-section');
    const status = node('div', null, 'card device-card'); status.id = 'download-status'; status.hidden = true;
    const search = node('input');
    search.type = 'search'; search.placeholder = '按名称、版本或安装搜索';
    search.setAttribute('aria-label', '搜索模型');
    const searchBox = node('div', null, 'model-search'); searchBox.append(icon('search'), search);
    const term = target.querySelector('input[type=search]')?.value || '';
    search.value = term;
    const noMatches = emptyState('search', '没有匹配的模型', '可以换一个名称，或清除搜索查看整个目录。',
      button('清除搜索', () => { search.value = ''; filterModels(); search.focus(); }));
    const filterModels = () => {
      const query = search.value.trim().toLocaleLowerCase();
      for (const entry of rows.children) entry.hidden = !entry.textContent.toLocaleLowerCase().includes(query);
      noMatches.hidden = [...rows.children].some(entry => !entry.hidden);
    };
    search.addEventListener('input', filterModels);
    target.replaceChildren(intro, status, searchBox, rows, noMatches);
    const installedFirst = [...catalog.models].sort((a, b) => Number(!!b.installations.length) - Number(!!a.installations.length));
    for (const model of installedFirst) {
      const details = node('details'); details.dataset.id = model.id;
      details.open = model.id === requestedModel || currentOpen.has(model.id);
      const summary = node('summary', null, 'model-summary');
      const state = node('small', model.installations.length ? model.installations.length + ' 个安装' : '未安装');
      if (model.installations.length) state.className = 'installed';
      summary.append(icon(model.kind === 'video' ? 'video' : 'models'), node('strong', model.name), state, icon('chevron'));
      details.append(summary);
      for (const installation of model.installations) {
        const row = node('div', null, 'model-row');
        row.append(node('div', installation.name + (installation.turbo ? ' · Turbo 8 步' : '')), actions(
          button(model.operations.every(value => value.endsWith('.upscale')) ? '用于超分' : '用于创作',
            action(() => selectInstallation(model, installation, model.operations.every(value => value.endsWith('.upscale'))))),
          admin ? button('预加载', action(() => modelCommand('preload', { id: installation.id }, '模型已加载。'))) : null,
          admin ? button('设为 Mac 默认', action(() => modelCommand('selectModel', { id: installation.id }, '已在 Mac 上选定。'))) : null,
          admin && !installation.id.startsWith('configured-') ? button('取消登记', action(async () => {
            if (confirm('从模型中心取消登记？权重文件保留。')) await modelCommand('unregisterModel', { id: installation.id });
          }), 'ghost') : null));
        details.append(row);
      }
      for (const variant of model.variants) {
        const row = node('div', null, 'model-row'), copy = node('div');
        copy.append(node('strong', variant.name), node('p', variant.preparation, 'inline-note'));
        const providers = variant.provider ? [[variant.provider, variant.provider === 'modelscope' ? 'ModelScope' : 'Hugging Face']]
          : [['modelscope', 'ModelScope'], ['huggingface', 'Hugging Face']];
        const source = select('_provider', providers, providers[0][0]);
        source.setAttribute('aria-label', '下载源');
        const download = payload => ({ model: model.id, variant: variant.id, provider: source.value, ...payload });
        row.append(copy, admin ? actions(source, button('查看下载大小', action(async () => {
          const plan = await host('planDownload', download()); toast(plan.files + ' 个文件 · 需下载 ' + formatBytes(plan.bytes));
        })), button('下载到 Mac', action(async () => {
          if (confirm('在 Mac 上下载 ' + variant.name + '？')) await modelCommand('download', download(), '已开始下载。');
        }), 'primary')) : null);
        details.append(row);
      }
      if (model.download) {
        const source = link('获取 Core ML 模型 ↗', model.download, 'button');
        source.target = '_blank'; source.rel = 'noopener noreferrer';
        details.append(actions(source));
      }
      if (admin) {
        details.append(actions(button('在 Mac 上选择模型文件', action(() => modelCommand('pickModel', { model: model.id })))));
        if (model.supportsLoRA) details.append(actions(buildFileInput('上传 LoRA', '.safetensors', async ([file]) => {
          await upload(file, 'lora', base + 'host/upload', { 'X-TurboCider-Model': model.id });
          await loadCatalog(true); showModels(); toast('LoRA 已登记。');
        })));
      }
      rows.append(details);
    }
    if (admin) {
      const extras = node('details'); extras.dataset.id = 'extras'; extras.open = currentOpen.has('extras');
      extras.append(node('summary', 'LoRA、VAE 与 ANE'));
      for (const adapter of catalog.registeredLoRAs || []) {
        extras.append(settingRow(adapter.name, adapter.models.join('、'), button('取消登记', action(async () => {
          if (confirm('取消登记此 LoRA？原始权重保留。')) await modelCommand('unregisterLoRA', { id: adapter.id });
        }))));
      }
      for (const vae of catalog.tinyVAE) {
        extras.append(settingRow(vae.name, vae.installed ? '已安装' : '可下载',
          button('下载', action(() => modelCommand('tinyVAE', { id: vae.id })))));
      }
      extras.append(settingRow('PrunaVAED', catalog.pruna ? '已安装' : 'LTX 视频解码器',
        button('下载', action(() => modelCommand('pruna')))));
      for (const part of catalog.ane) {
        extras.append(settingRow(part.name, part.model, button('编译', action(() => modelCommand('compileANE', { id: part.id }))),
          button('取消登记', action(async () => {
            if (confirm('取消登记此 ANE 分区？')) await modelCommand('removeANE', { id: part.id });
          }))));
      }
      const aneModel = select('_aneModel', catalog.models.filter(item => item.supportsANE).map(item => [item.id, item.name]), catalog.preferred);
      aneModel.setAttribute('aria-label', 'ANE 分区适用模型');
      extras.append(actions(button('在 Mac 上导入 LoRA 配置', action(() => modelCommand('pickLoRA'))),
        aneModel, button('在 Mac 上导入 ANE 分区', action(() => modelCommand('pickANE', { model: aneModel.value }))),
        button('在 Mac 上导入模型配置', action(() => modelCommand('pickConfiguration'))),
        button('在 Mac 上更改模型库目录', action(() => modelCommand('pickModelRoot')))));
      rows.append(extras);
    }
    filterModels();
    showDownload();
    if (requestedModel) [...rows.children].find(row => row.dataset.id === requestedModel)?.scrollIntoView({ block: 'nearest' });
  }
  function settingRow(title, detail, ...options) {
    const row = node('div', null, 'model-row');
    const copy = node('div');
    copy.append(node('strong', title), node('p', detail, 'inline-note'));
    row.append(copy, actions(...options));
    return row;
  }
  function showDownload() {
    const target = $('download-status');
    if (!target || !devices) return;
    const current = devices.transfer;
    target.hidden = !devices.download && !devices.downloadMessage;
    const next = node('div', null, 'subhead');
    next.append(node('h2', devices.download ? 'Mac 正在处理模型' : '最近的模型操作'));
    if (devices.download && getSession()?.canManage) next.append(button('取消下载', action(() => modelCommand('cancelDownload'))));
    const meter = node('progress');
    meter.setAttribute('aria-label', '模型下载进度');
    if (current?.total > 0) { meter.max = current.total; meter.value = current.completed; }
    setChildren(target, [next, devices.download && meter,
      node('p', current?.total > 0 ? formatBytes(current.completed) + ' / ' + formatBytes(current.total) : devices.downloadMessage, 'inline-note')]);
  }

  function showSettings() {
    if (page !== 'settings') return;
    const session = getSession(), admin = session?.canManage === true;
    const panel = node('div', null, 'models-section');
    const summary = node('section', null, 'card device-card');
    const metrics = node('div', null, 'metrics');
    const values = ['Mac CPU', 'Mac GPU', 'App 驻留内存', '物理内存'].map(label => {
      const tile = node('div', null, 'metric');
      const value = node('b');
      tile.append(node('small', label), value);
      metrics.append(tile);
      return value;
    });
    const runState = node('p', null, 'inline-note');
    summary.append(node('h2', '运行状态'), metrics, runState);
    let release, releasing = false;
    if (admin) {
      const unload = action(() => modelCommand('unload'));
      release = button('释放模型内存', async event => {
        releasing = true;
        try { await unload(event); }
        finally { releasing = false; release.disabled = !devices?.canUnload; }
      });
      summary.append(actions(release, button('释放超分模型', action(() => modelCommand('releaseUpscaler')))));
    }
    const services = node('section', null, 'card device-card');
    const serviceState = node('p', null, 'inline-note');
    services.append(node('h2', '本地 API'), serviceState);
    const apiControl = admin ? button('', action(() => modelCommand(devices?.apiRunning ? 'stopAPI' : 'startAPI'))) : null;
    if (apiControl) services.append(actions(apiControl));
    const identity = node('section', null, 'card device-card');
    identity.append(node('h2', '当前连接'), node('p', (session?.name || '浏览器') +
      (session?.direct ? ' · 局域网直连' : admin ? ' · 已授权管理 Mac' : ' · 已配对'), 'inline-note'));
    if (!session?.direct) {
      const logout = button('解除配对', action(async () => {
        if (!confirm('解除此浏览器的配对？')) return;
        await api('/api/logout', {}); location.replace('/');
      }));
      logout.id = 'logout'; identity.append(actions(logout));
    }
    panel.append(summary, services, identity);
    let days, cacheSize, cacheWarning, cacheMessage, editVersion = 0, savedVersion = 0;
    if (admin) {
      const cache = node('section', null, 'card device-card');
      days = select('_days', [0, 7, 14, 30, 60, 90].map(value => [value, value ? value + ' 天' : '关闭自动清理']), 0);
      days.addEventListener('change', () => { editVersion++; });
      days.setAttribute('aria-label', '张量缓存保留期限');
      cacheSize = node('p', null, 'inline-note'); cacheMessage = node('p', null, 'inline-note');
      cacheWarning = node('p', null, 'inline-note');
      cache.append(node('h2', '张量缓存'), cacheSize, cacheWarning,
        actions(days, button('读取统计', action(() => modelCommand('cacheRefresh'))),
          button('保存保留期限', action(async () => {
            const chosen = Number(days.value), version = editVersion;
            await modelCommand('cacheRetention', { days: chosen });
            if (devices?.cacheDays === chosen && editVersion === version) savedVersion = version;
          })),
          button('清理缓存', action(async () => {
            if (confirm('清理 Mac 已登记的张量缓存？')) await modelCommand('cachePrune', { days: Number(days.value) });
          })), button('清除计算编译缓存', action(() => modelCommand('clearRuntimeCache')))),
        actions(button('登记 Mac 的张量目录', action(() => modelCommand('pickDiagnosticFolder')))),
        cacheMessage);
      panel.append(cache);
    }
    updateSettings = status => {
      const percent = value => typeof value === 'number' ? Math.round(value) + '%' : '—';
      [percent(status.cpu), percent(status.gpu), formatBytes(status.resident), formatBytes(status.memory)]
        .forEach((value, index) => { values[index].textContent = value; });
      runState.textContent = (status.busy ? '推理中' : '队列空闲') + ' · ' + (status.queue || 0) + ' 项等待' +
        (status.loadedModel ? ' · ' + status.loadedModel : '');
      serviceState.textContent = status.apiRunning
        ? '已在 Mac 的 127.0.0.1:' + status.apiPort + ' 上运行，与网页共用任务队列。'
        : 'Mac 上的脚本或 ComfyUI 可以通过本地 API 提交任务。';
      if (release) release.disabled = releasing || !status.canUnload;
      if (apiControl) {
        apiControl.hidden = !status.apiAvailable;
        apiControl.textContent = status.apiRunning ? '停止本地 API' : '启动本地 API';
      }
      if (days) {
        const saved = status.cacheDays ?? 0;
        if (editVersion === savedVersion) days.value = saved;
        cacheSize.textContent = (status.cacheEntries ?? '—') + ' 项 · ' + formatBytes(status.cacheBytes);
        const unavailable = status.cacheUnavailableRoots ?? 0;
        cacheWarning.hidden = unavailable === 0;
        cacheWarning.textContent = unavailable ? '已跳过 ' + unavailable + ' 个失效的缓存路径。' : '';
        cacheMessage.textContent = status.cacheMessage || '';
      }
    };
    $('settings').replaceChildren(heading('设置', '查看当前 Mac 的资源与服务状态。', button('刷新状态', action(refreshDevices))), panel);
    updateSettings(devices || {});
  }

  async function loadCatalog(force = false) {
    const session = getSession(), workspace = session?.workspace;
    if (catalog && catalogWorkspace === workspace && !force) return catalog;
    if (catalogPromise && catalogPromise.session === session) return catalogPromise.value;
    const value = studio('catalog');
    const pending = { value, session };
    catalogPromise = pending;
    try {
      const data = await value;
      if (getSession() === session && catalogPromise === pending) { catalog = data; catalogWorkspace = workspace; }
      return data;
    } finally { if (catalogPromise === pending) catalogPromise = null; }
  }
  async function refreshRequestedInstallation() {
    if (!['create', 'upscale', 'template'].includes(page) || !activeDraft || activeDraft.installation) return;
    const draft = activeDraft, target = key(), workspace = getSession()?.workspace, model = draft.model;
    const state = catalog?.modelRequests?.[model];
    if (!['pending', 'reviewing'].includes(state) || Date.now() < nextInstallationCheck) return;
    nextInstallationCheck = Date.now() + 4000;
    const updated = await loadCatalog(true);
    if (getSession()?.workspace !== workspace || key() !== target || drafts[target] !== draft || draft.model !== model) return;
    if (updated.models.some(row => row.id === model && row.installations.length) || updated.modelRequests?.[model] !== state) {
      renderComposer(); saveDraft();
    }
  }
  async function refreshJobs() {
    const workspace = getSession()?.workspace, version = scopeVersion;
    if (!workspace) return;
    const summary = page !== 'jobs' && !composerPages.includes(page);
    const requestID = currentSubmission()?.requestID;
    const query = summary ? '?summary=1' : requestID ? '?submission=' + encodeURIComponent(requestID)
      : page === 'jobs' && jobScope === 'host' ? '?scope=host' : '';
    const request = ++jobRequest;
    const isCurrent = () => getSession()?.workspace === workspace && scopeVersion === version;
    let reply;
    try { reply = await studio('jobs' + query); }
    catch (error) {
      if (!isCurrent() || request <= queueReply) return;
      queueReply = request;
      $('queue-text').textContent = '连接中断';
      $('queue').classList.remove('is-busy');
      $('queue').classList.add('is-offline');
      throw error;
    }
    if (!isCurrent()) return;
    if (request > queueReply) {
      queueReply = request;
      $('job-count').textContent = reply.queued;
      $('job-count').hidden = reply.queued === 0;
      $('queue').classList.toggle('is-busy', reply.busy);
      $('queue').classList.remove('is-offline');
      $('queue-text').textContent = reply.queued ? '排队 ' + reply.queued : reply.busy ? 'Mac 推理中' : 'Mac 已连接';
    }
    if (!summary && request > jobReply) {
      jobReply = request;
      jobs = reply.items;
      for (const job of jobs) confirmCancellationRead(job.id, request);
      if (requestID && reply.submission !== undefined) {
        const matched = currentSubmission();
        if (matched?.requestID === requestID) {
          canvasTask = { requestID, job: reply.submission };
          if (reply.submission) {
            confirmCancellationRead(reply.submission.id, request);
            acknowledgeSubmission(key(), matched);
          }
        }
      }
      renderJobs(); renderPreview();
    }
  }
  async function refreshDevices() {
    const workspace = getSession()?.workspace;
    if (!workspace) return;
    const request = ++deviceRequest;
    const current = await studio('device');
    if (getSession()?.workspace !== workspace || request < deviceReply) return;
    deviceReply = request;
    const previous = devices;
    devices = current;
    if (previous?.download && !devices.download) {
      await loadCatalog(true);
      if (page === 'models') showModels();
    }
    if (page === 'settings') updateSettings?.(devices);
    if (page === 'models') showDownload();
  }
  async function poll() {
    const session = getSession(), version = scopeVersion;
    if (queuePoll?.version === version || !session || document.hidden) return;
    const request = { version };
    queuePoll = request;
    try { await refreshJobs(); }
    catch { return; }
    finally { if (queuePoll === request) queuePoll = null; }

    const refresh = ['models', 'settings'].includes(page) ? refreshDevices : refreshRequestedInstallation;
    if (getSession() !== session || scopeVersion !== version || panelPolls.has(refresh)) return;
    const panelRequest = refresh();
    panelPolls.set(refresh, panelRequest);
    try { await panelRequest; }
    catch { /* Keep the last panel values after a background read fails. */ }
    finally { if (panelPolls.get(refresh) === panelRequest) panelPolls.delete(refresh); }
  }

  async function openPage({ name, parameter }) {
    const session = getSession();
    const previousScope = page === 'jobs' ? jobScope : 'own';
    if (page !== name || (name === 'template' && templateID !== parameter)) hideRecentPreview = false;
    if (page === 'library' && name !== 'library') libraryScopeVersion++;
    page = name; templateID = name === 'template' ? parameter : undefined;
    if ((name === 'jobs' ? jobScope : 'own') !== previousScope) { jobs = []; scopeVersion++; }
    try {
      const composer = composerPages.includes(name);
      if (composer || name === 'models') {
        if (!catalog) $(name).replaceChildren(message('正在读取 Mac 的模型…'));
        await loadCatalog();
        if (page !== name || getSession() !== session) return;
      }
      if (composer) { renderComposer(); await refreshJobs(); }
      else if (name === 'apps') await renderApps();
      else if (name === 'jobs') { renderJobs(); await refreshJobs(); }
      else if (name === 'library') await renderLibrary();
      else if (name === 'models') { showModels(parameter); await refreshDevices(); }
      else if (name === 'settings') { showSettings(); await refreshDevices(); }
    } catch (error) {
      if (session && getSession() === session && page === name) toast(error.message || '无法加载工作台。', true);
    }
  }

  window.addEventListener('tc-session', ({ detail }) => {
    drafts = readStoredDrafts(detail.workspace);
    draftReuses.clear();
    pendingCancellations.clear();
    savedDraftVersions.clear();
    for (const [target, draft] of Object.entries(drafts)) {
      if (target !== 'preserved') savedDraftVersions.set(target, JSON.stringify(draft));
    }
    const prefix = draftStorageKey(detail.workspace) + '/';
    for (const [slot, pending] of unsavedDrafts) {
      if (!slot.startsWith(prefix)) continue;
      const target = slot.slice(prefix.length);
      pending.active = structuredClone(pending.active);
      drafts[target] = pending.active;
      (drafts.preserved ??= {})[target] = pending.preserved;
      savedDraftVersions.set(target, pending.savedVersion);
    }
    jobs = []; devices = null; catalog = catalogPromise = null; canvasTask = null; hideRecentPreview = false; busyToken = null;
    jobScope = libraryScope = 'own'; jobFilter = 'all'; scopeVersion++;
    appsRequest++;
    jobRows.clear(); $('job-list').replaceChildren();
    jobTabsKey = jobOptionsKey = jobEmptyKey = null; updateSettings = null;
    libraryFilters = { own: 'all', host: 'all' };
    libraryScopeVersion++;
    library = { uploads: [], outputs: [] };
    for (const id of ['library-options', 'library-filters', 'library-list', 'library-more']) $(id).replaceChildren();
    pickerVersion++; nextInstallationCheck = 0;
    queuePoll = null; panelPolls.clear();
    clearInterval(timer); timer = setInterval(poll, 2100);
  });
  window.addEventListener('tc-disconnect', () => {
    clearInterval(timer);
    if ($('media-dialog').open) $('media-dialog').close();
  });
  window.addEventListener('tc-route', ({ detail }) => openPage(detail));
  document.addEventListener('visibilitychange', () => { if (!document.hidden) poll(); });
  $('refresh').addEventListener('click', action(refreshJobs));
  document.addEventListener('paste', event => {
    if (!['create', 'upscale', 'template'].includes(page) || !activeDraft || !event.clipboardData?.files.length) return;
    const file = [...event.clipboardData.files].find(value => value.type.startsWith('image/'));
    const input = form?.querySelector('input[type=file][accept^="image"]');
    if (!file || !input) return;
    event.preventDefault();
    const transfer = new DataTransfer();
    transfer.items.add(file); input.files = transfer.files;
    input.dispatchEvent(new Event('change'));
  });
})();
