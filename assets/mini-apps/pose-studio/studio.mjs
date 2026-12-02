import { Mannequin } from './viewport.mjs';
import { HAND_PRESETS } from './pose_studio/hand_presets.js';
import { generationOutput, generationSizes, importScene, outputSize, poseReferenceSize, poseRequest, poseState,
  sceneState, shapeDefaults, turbo, validGenerationSize } from './scene.mjs';

const host = window.TurboCider;
const node = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const sceneKey = 'scene.v1';
const activePhases = ['downloading', 'verifying', 'cancelling'];
const terminal = ['succeeded', 'failed', 'cancelled', 'interrupted'];
const poseWorkflow = 'org.turbocider.pose-studio.transfer';
const editorMode = location.pathname.endsWith('/pose-editor/index.html');
const editReference = editorMode ? new URLSearchParams(location.search).get('reference') : null;

if (editorMode) {
  document.documentElement.dataset.poseEditor = '';
  node('return-to-people').hidden = false;
  node('apply-project').hidden = false;
  for (const id of ['save-project', 'tab-generate']) node(id).hidden = true;
}

let scene = sceneState();
let rig = null;
let ready = false;
let booting = false;
let rigError = null;
let disposed = false;
let morphing = null;
let shapeRevision = 0;
let appliedShapeRevision = 0;
let renderedShape = { ...shapeDefaults };
let activePreset = 'neutral';
let applyingPreset = false;
let currentTool = 'ik';
let activeTab = 'body';
let assets = {};
let canManage = false;
let adapterID = null;
let supportedAdapter = false;
let hasEngine = false;
let character = null;
let characterRevision = 0;
let job = null;
let startingJob = false;
let stoppingJob = false;
let watch = null;
let pollTimer;
let saveTimer;
let previewTimer;
let previewRevision = 0;
let previewURL = null;
const field = (key, label, min, max, step = 1) => ({ key, label, min, max, step });
const boneNames = {
  Root: '根骨骼', pelvis: '骨盆', spine_01: '腰部', spine_02: '下背', spine_03: '胸椎',
  neck_01: '颈部', head: '头部',
  clavicle_l: '左锁骨', clavicle_r: '右锁骨', upperarm_l: '左上臂', upperarm_r: '右上臂',
  lowerarm_l: '左前臂', lowerarm_r: '右前臂', hand_l: '左手腕', hand_r: '右手腕',
  thigh_l: '左大腿', thigh_r: '右大腿', calf_l: '左小腿', calf_r: '右小腿',
  foot_l: '左脚踝', foot_r: '右脚踝', ball_l: '左前脚掌', ball_r: '右前脚掌'
};
const fingerNames = { thumb: '拇指', index: '食指', middle: '中指', ring: '无名指', pinky: '小指' };
const lighting = {
  studio: [{ type: 'ambient', color: '#e8e4ff', intensity: 1.05 },
    { type: 'directional', color: '#fff3eb', intensity: 2.05, x: 5, y: 9, z: 10 },
    { type: 'directional', color: '#c9b2ff', intensity: 1, x: -4, y: 4, z: -5 }],
  flat: [{ type: 'ambient', color: '#ffffff', intensity: 2.2 }],
  side: [{ type: 'ambient', color: '#e0dcff', intensity: .8 },
    { type: 'directional', color: '#fff1dd', intensity: 2.5, x: -10, y: 4, z: 3 }]
};

function status(message, error = false) {
  node('status').textContent = message || '';
  node('status').dataset.error = String(error);
}

async function withFeedback(work) {
  try { await work(); } catch (error) { if (!disposed) status(error.message, true); }
}

function makeSliders(root, specs, change, format) {
  const entries = specs.map(spec => {
    const row = document.createElement('label');
    row.className = 'slider';
    const label = document.createElement('span');
    label.textContent = spec.label;
    const input = document.createElement('input');
    input.type = 'range';
    input.id = root + '-' + spec.key;
    Object.assign(input, { min: spec.min, max: spec.max, step: spec.step, disabled: true });
    const result = document.createElement('output');
    result.htmlFor = input.id;
    result.setAttribute('aria-hidden', 'true');
    let editing = false;
    input.addEventListener('input', () => {
      if (!editing) { rig?.viewer.recordState(); editing = true; }
      const value = Number(input.value);
      result.value = format(spec.key, value);
      change(spec.key, value);
      updateHistory();
    });
    for (const event of ['change', 'blur']) input.addEventListener(event, () => { editing = false; });
    row.append(label, input, result);
    node(root).append(row);
    return [spec.key, { input, result }];
  });
  const fields = Object.fromEntries(entries);
  return {
    update(values, enabled) {
      for (const [key, { input, result }] of Object.entries(fields)) {
        input.disabled = !enabled;
        const value = values[key] ?? 0;
        if (document.activeElement !== input || Math.abs(Number(input.value) - value) > Number(input.step)) input.value = value;
        result.value = format(key, value);
      }
    }
  };
}

const shapeFields = makeSliders('shape-fields',
  [field('age', '年龄', 18, 75), field('height', '身高', 0, 100), field('weight', '体重', 0, 100),
    field('muscle', '肌肉', 0, 100), field('gender', '体型倾向', 0, 100)], (key, value) => {
    scene.shape[key] = key === 'age' ? value : value / 100;
    requestShape();
    scheduleSave();
  }, (key, value) => key === 'age' ? String(value) : value + '%');

const jointFields = makeSliders('joint-fields', ['x', 'y', 'z'].map(axis => field(axis, axis.toUpperCase() + ' 轴', -180, 180)),
  (axis, value) => {
    rig.rotateJoint(node('joint').value, axis, value);
    activePreset = null;
    updatePresets();
    sceneChanged();
  }, (_, value) => value + '°');

const cameraFields = makeSliders('camera-fields',
  [field('yaw', '水平角', -180, 180), field('pitch', '俯仰角', -70, 70), field('fov', '视场角', 15, 75),
    field('zoom', '缩放', .25, 6, .05), field('distance', '距离', 10, 250, .25)],
  (key, value) => {
    scene.camera[key] = value;
    if (scene.camera.view && (key === 'yaw' || key === 'pitch')) {
      scene.camera.view = rig.viewer.rotateCaptureView(scene.camera.view, scene.camera.yaw, scene.camera.pitch);
    }
    updateCamera(true);
    sceneChanged();
  }, (key, value) => key === 'zoom' ? value.toFixed(2) + '×' :
    key === 'distance' ? String(Math.round(value)) : Math.round(value) + '°');

function updateHistory() {
  node('undo').disabled = !ready || !rig?.viewer.history.length;
  node('redo').disabled = !ready || !rig?.viewer.future.length;
}

function updatePresets() {
  for (const button of all('[data-pose]')) button.setAttribute('aria-pressed', String(button.dataset.pose === activePreset));
}

function updateJoint() {
  const name = node('joint').value;
  const bone = rig?.viewer.bones[name];
  const rotation = {};
  if (bone) for (const axis of ['x', 'y', 'z']) {
    rotation[axis] = Math.round(rig.viewer.THREE.MathUtils.radToDeg(bone.rotation[axis]));
  }
  jointFields.update(rotation, ready && !!bone);
}

function updateControls() {
  node('view').dataset.ready = String(ready);
  node('empty-view').hidden = ready;
  for (const control of all('.needs-rig')) control.disabled = !ready;
  node('export-png').disabled = !ready || !!morphing;
  node('capture-preview').disabled = !ready || !!morphing;
  updateHistory();
  updatePresets();
  updateJoint();
  refreshGenerate();
}

function showControls() {
  shapeFields.update(Object.fromEntries(Object.entries(scene.shape).map(([key, value]) =>
    [key, key === 'age' ? value : Math.round(value * 100)])), ready);
  cameraFields.update(scene.camera, ready);
  node('aspect').value = scene.render.aspect;
  node('resolution').value = scene.render.resolution;
  node('transparent').checked = scene.render.transparent;
  node('show-frame').checked = scene.render.frame;
  node('lighting').value = scene.render.lighting;
  const custom = scene.generationScale === 'custom';
  node('generation-resolution').value = scene.generationScale;
  node('generation-custom').hidden = !custom;
  if (custom) {
    node('generation-width').value = scene.generationCustom.width;
    node('generation-height').value = scene.generationCustom.height;
  }
  for (const button of all('[data-generation-size]')) {
    button.setAttribute('aria-pressed', String(!custom && button.dataset.generationSize === scene.generationSize));
    const { width, height } = generationOutput({ generationSize: button.dataset.generationSize,
      generationScale: custom ? '1' : scene.generationScale });
    button.querySelector('small').textContent = `${width} × ${height}`;
  }
  checkGenerationSize();
  showFrame();
}

function frameSize() {
  if (activeTab === 'generate') {
    const { width, height } = generationOutput(scene);
    return [width, height];
  }
  return outputSize(scene.render);
}

function showFrame() {
  const isGenerating = activeTab === 'generate';
  const label = isGenerating ? '生成构图' : '出图预览';
  node('capture-preview').textContent = label;
  node('view-mode').textContent = node('preview-layer').hidden ? '观察相机' : label;
  node('dimensions').textContent = (isGenerating ? '生成' : 'PNG') + ' · ' + frameSize().join(' × ');
}

function updateCamera(snap = false) {
  if (!ready) return;
  const [width, height] = frameSize();
  rig.updateCamera(scene.camera, width, height, { snap, frame: scene.render.frame });
}

function capture(width, height, transparent) {
  const png = rig.capture(scene.camera, width, height, transparent);
  updateCamera();
  return png;
}

function snapshot() {
  return sceneState({ ...scene, pose: ready ? rig.viewer.getPose() : scene.pose });
}

function scheduleSave() {
  if (!host || disposed || editorMode) return;
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    host.storage.set(sceneKey, JSON.stringify(snapshot())).catch(error => status('草稿保存失败。' + error.message, true));
  }, 180);
}

function sceneChanged() {
  scheduleSave();
  if (!node('preview-layer').hidden) queuePreview();
}

function resize() {
  if (!rig?.viewer.initialized) return;
  const view = node('view');
  if (view.clientWidth < 2 || view.clientHeight < 2) return;
  rig.viewer.resize(view.clientWidth, view.clientHeight);
  updateCamera();
}

const resizeObserver = new ResizeObserver(resize);
resizeObserver.observe(node('view'));

function setTool(tool) {
  currentTool = tool;
  for (const button of all('[data-tool]')) button.setAttribute('aria-pressed', String(button.dataset.tool === tool));
  rig?.viewer.setIKMode(tool === 'ik');
  node('view-hint').textContent = tool === 'ik' ? '拖动手脚摆姿势 · 右键环绕 · 滚轮缩放' : '点选关节后拖动旋转环 · 右键环绕 · 滚轮缩放';
}

function onPoseChange() {
  if (!ready || applyingPreset) return;
  activePreset = null;
  updatePresets();
  updateHistory();
  updateJoint();
  sceneChanged();
}

function historyRestore(previous) {
  if (!previous.editorState) { onPoseChange(); return; }
  scene = sceneState({ ...previous.editorState, pose: previous });
  requestShape();
  rig.viewer.updateLights(lighting[scene.render.lighting]);
  updateCamera();
  showControls();
  onPoseChange();
}

function boneLabel(name) {
  if (Object.hasOwn(boneNames, name)) return boneNames[name];
  const finger = /^(thumb|index|middle|ring|pinky)_0([1-3])_([lr])$/.exec(name);
  if (!finger) return name;
  const [, digit, joint, side] = finger;
  return (side === 'l' ? '左' : '右') + fingerNames[digit] + ' · 第 ' + joint + ' 节';
}

function fillJoints(bones) {
  for (const bone of bones) node('joint').add(new Option(boneLabel(bone.name), bone.name));
  for (const id of ['left-hand', 'right-hand']) {
    for (const [name, label] of [['OPEN', '张开'], ['FIST', '握拳'], ['CHOP', '并指']]) {
      node(id).add(new Option(label, name));
    }
  }
}

async function openRig() {
  if (ready || booting || disposed) return;
  booting = true;
  rigError = null;
  showAssets();
  try {
    rig = new Mannequin(node('rig-canvas'), {
      onPoseChange, onInteractionEnd: onPoseChange, onHistoryRestore: historyRestore,
      captureHistoryContext: () => ({ shape: { ...scene.shape }, camera: structuredClone(scene.camera),
        render: { ...scene.render }, generationSize: scene.generationSize, generationScale: scene.generationScale,
        generationCustom: scene.generationCustom }),
      onBoneSelectionChange: ({ boneName }) => {
        node('joint').value = boneName || '';
        node('selection-label').textContent = boneName ? boneLabel(boneName) : '人偶';
        updateJoint();
      },
      onError: error => status(error.message, true)
    });
    const bones = await rig.load(scene.shape);
    if (disposed) return;
    renderedShape = { ...scene.shape };
    fillJoints(bones);
    resize();
    if (scene.pose) {
      rig.applyPose(scene.pose);
      activePreset = null;
    } else {
      rig.applyPreset('neutral');
    }
    ready = true;
    const [width, height] = frameSize();
    if (!scene.camera.center && !scene.camera.view) scene.camera = rig.fit(scene.camera, width / height);
    rig.viewer.updateLights(lighting[scene.render.lighting]);
    setTool(currentTool);
    updateCamera(true);
    updateControls();
    showControls();
    status('人偶已载入');
  } catch (error) {
    rig?.dispose();
    rig = null;
    ready = false;
    rigError = error.message;
    updateControls();
  } finally {
    booting = false;
    showAssets();
  }
}

function requestShape() {
  if (!rig || !ready) return Promise.resolve();
  shapeRevision++;
  if (morphing) return morphing;
  morphing = (async () => {
    while (!disposed && appliedShapeRevision !== shapeRevision) {
      const requested = shapeRevision;
      const pendingShape = { ...scene.shape };
      const result = await rig.solve(pendingShape);
      if (disposed || requested !== shapeRevision) continue;
      rig.applyShape(result);
      renderedShape = pendingShape;
      appliedShapeRevision = requested;
      updateCamera();
    }
  })().catch(error => {
    if (disposed) return;
    scene.shape = { ...renderedShape };
    appliedShapeRevision = shapeRevision;
    showControls();
    status(error.message, true);
  }).finally(() => {
    morphing = null;
    if (!disposed) { updateControls(); sceneChanged(); }
  });
  updateControls();
  return morphing;
}

function updateProgress(id, state) {
  const bar = node(id);
  bar.hidden = !state || !activePhases.includes(state.phase);
  bar.value = state?.total ? Math.round(100 * state.bytes / state.total) : 0;
}

function showAssets() {
  const mannequin = assets.mannequin;
  const adapter = assets.adapter;
  const state = mannequin?.phase;
  const adapterState = adapter?.phase;
  let message = '下载一次 MakeHuman 人偶资产，之后就能离线摆姿势、设计镜头和导出。';
  let title = '下载人偶 · 36 MiB';
  let disabled = !mannequin || !canManage;
  if (state === 'ready') {
    message = rigError || '正在加载人偶网格和骨骼…';
    title = rigError ? '重试加载' : '加载中';
    disabled = !rigError;
  } else if (state === 'downloading') {
    message = '正在下载人偶资产…';
    title = '取消下载';
    disabled = !canManage;
  } else if (state === 'verifying' || state === 'cancelling') {
    message = state === 'verifying' ? '正在校验人偶资产…' : '正在停止下载…';
    title = '请稍候';
    disabled = true;
  } else if (state === 'failed') {
    message = mannequin.error || '人偶下载未完成。';
    title = '重试下载';
  }
  if (mannequin && !canManage && state !== 'ready' && !activePhases.includes(state)) {
    message = '请在 Mac 或已授权的网页管理端下载人偶资产。';
  }
  node('rig-message').textContent = message;
  node('rig-action').textContent = title;
  node('rig-action').disabled = disabled || booting;
  node('open-project').disabled = booting;
  node('asset-badge').textContent = state === 'ready' ? '人偶已安装 · 可离线使用' : '人偶资产未安装';
  updateProgress('rig-progress', mannequin);

  const adapterButton = node('adapter-action');
  adapterButton.hidden = adapterState === 'ready';
  adapterButton.textContent = adapterState === 'downloading' ? '取消 V3 下载' :
    adapterState === 'verifying' ? '正在校验 V3' : adapterState === 'cancelling' ? '正在停止下载' :
    adapterState === 'failed' ? '重试 V3 下载' : '下载 V3 · 152 MiB';
  adapterButton.disabled = !adapter || !canManage || ['verifying', 'cancelling'].includes(adapterState);
  updateProgress('adapter-progress', adapter);
  refreshGenerate();
}

async function refreshAssets() {
  const previous = assets.adapter?.phase;
  clearTimeout(pollTimer);
  const value = await host.call('pose.assets.status');
  if (disposed) return;
  ({ assets, canManage, adapterID } = value);
  showAssets();
  if (assets.mannequin?.phase === 'ready' && !rigError) void openRig();
  if (Object.values(assets).some(item => activePhases.includes(item.phase))) {
    pollTimer = setTimeout(() => withFeedback(refreshAssets), 350);
  }
  if (!editorMode && assets.adapter?.phase === 'ready' && previous !== 'ready') await refreshEngine();
}

async function assetAction(asset) {
  if (asset === 'mannequin' && assets.mannequin?.phase === 'ready') return openRig();
  const action = assets[asset]?.phase === 'downloading' ? 'cancel' : 'download';
  await host.call('pose.assets.' + action, { asset });
  await refreshAssets();
}

async function refreshEngine() {
  const engines = await host.call('models.list');
  hasEngine = engines.some(engine => engine.id === turbo && engine.installed);
  supportedAdapter = false;
  if (hasEngine && assets.adapter?.phase === 'ready') {
    const adapters = await host.call('adapters.list', { engine: turbo });
    supportedAdapter = adapters.some(item => item.id === adapterID);
  }
  refreshGenerate();
}

function refreshGenerate() {
  const engine = node('engine-status');
  engine.textContent = hasEngine ? '已就绪' : '未就绪';
  engine.dataset.ready = String(hasEngine);
  const adapter = node('adapter-status');
  adapter.textContent = assets.adapter?.phase === 'ready' ? '已安装' :
    assets.adapter?.phase === 'failed' ? '下载失败' : '未安装';
  adapter.dataset.ready = String(supportedAdapter);
  const busy = startingJob || (job && !terminal.includes(job.state));
  node('generate').disabled = !ready || !!morphing || !supportedAdapter || !character || !!busy || !node('generation-size-error').hidden;
  node('generate-hint').textContent = assets.adapter?.error ||
    (!hasEngine ? '在模型中心安装或登记 Turbo INT8 ConvRot 后点刷新。' :
      !canManage && assets.adapter?.phase !== 'ready' ? '请在 Mac 或已授权的网页管理端下载 V3。' :
      assets.adapter?.phase === 'ready' && !supportedAdapter ? 'V3 与当前模型不匹配，请检查已登记的 Turbo INT8。' :
      'Turbo 原生 8 步。');
}

function urlOf(image) { return image.url || host.media.url?.(image.id); }

function showCharacter(image) {
  character = image;
  const photo = node('character-image');
  photo.src = urlOf(image);
  photo.hidden = false;
  node('character-label').textContent = image.name || '更换角色图片';
  refreshGenerate();
}

function showJob(value) {
  job = value;
  node('job-panel').hidden = false;
  const done = terminal.includes(value.state);
  node('cancel-job').hidden = done;
  node('cancel-job').disabled = stoppingJob || value.state === 'cancelling';
  node('job-progress').value = value.state === 'succeeded' ? 100 : Math.round(value.total ? 100 * value.completed / value.total : 0);
  const labels = { queued: '等待生成', preparing: '准备参考图', running: '正在生成角色', finalizing: '正在保存', cancelling: '正在取消',
    cleanup_pending: '正在清理', succeeded: '生成完成', cancelled: '已取消', failed: '生成失败', interrupted: '任务已中断' };
  const resultSize = value.output?.width && value.output?.height ? ` · ${value.output.width} × ${value.output.height}` : '';
  const renderSize = value.renderWidth && value.renderHeight ? ` · ${value.renderWidth} × ${value.renderHeight} 生成后缩放` : '';
  node('job-phase').textContent = value.error || (labels[value.state] || value.state) + resultSize + renderSize;
  const result = node('job-image');
  if (value.output) result.src = urlOf(value.output);
  else result.removeAttribute('src');
  result.hidden = !value.output;
  node('save-result').hidden = !value.output;
  if (done) stoppingJob = false;
  refreshGenerate();
}

function observeJob(value) {
  showJob(value);
  watch?.abort();
  if (terminal.includes(value.state)) return;
  const signal = (watch = new AbortController()).signal;
  void (async () => {
    try {
      for await (const update of host.jobs.watch(value.id, { signal })) {
        if (disposed || signal.aborted) break;
        showJob(update);
      }
    } catch (error) {
      if (!signal.aborted && !disposed) status('暂时无法更新任务。' + error.message, true);
    }
  })();
}

async function generate() {
  if (node('generate').disabled) return;
  startingJob = true;
  refreshGenerate();
  try {
    const source = character.id;
    const adapter = adapterID;
    const prompt = node('prompt').value;
    // Capture before the first bridge call so later viewport edits cannot change the queued pose.
    const { width, height } = generationOutput(scene);
    const [referenceWidth, referenceHeight] = poseReferenceSize(width, height);
    const blob = await capture(referenceWidth, referenceHeight, false);
    const pose = await host.media.import(blob, 'pose-reference.png');
    const plan = await host.workflow.plan(poseRequest({ requestID: host.createRequestID(), pose: pose.id, person: source,
      adapterID: adapter, prompt, width, height }));
    const [value] = await host.jobs.submit(plan.id);
    if (!value) throw new Error('宿主未返回生成任务。');
    observeJob(value);
  } finally {
    startingJob = false;
    refreshGenerate();
  }
}

function queuePreview() {
  clearTimeout(previewTimer);
  const sequence = ++previewRevision;
  previewTimer = setTimeout(() => withFeedback(async () => {
    if (disposed || !ready || morphing || node('preview-layer').hidden) return;
    const isGenerating = activeTab === 'generate';
    const [width, height] = isGenerating ? poseReferenceSize(...frameSize()) :
      outputSize({ ...scene.render, resolution: Math.min(1024, scene.render.resolution) });
    const blob = await capture(width, height, !isGenerating && scene.render.transparent);
    if (disposed || sequence !== previewRevision || node('preview-layer').hidden) return;
    if (previewURL) URL.revokeObjectURL(previewURL);
    previewURL = URL.createObjectURL(blob);
    node('preview-image').src = previewURL;
  }), 80);
}

function switchTab(tab, focus = false) {
  activeTab = tab;
  for (const button of all('[data-tab]')) {
    const selected = button.dataset.tab === tab;
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
    node('panel-' + button.dataset.tab).hidden = !selected;
    if (selected && focus) button.focus();
  }
  showFrame();
  updateCamera();
  if (!node('preview-layer').hidden) queuePreview();
}

function enteredGenerationSize() {
  return { width: node('generation-width').valueAsNumber, height: node('generation-height').valueAsNumber };
}

function checkGenerationSize() {
  const invalid = scene.generationScale === 'custom' && !validGenerationSize(enteredGenerationSize());
  node('generation-size-error').hidden = !invalid;
  for (const axis of ['width', 'height']) node('generation-' + axis).setAttribute('aria-invalid', String(invalid));
  refreshGenerate();
  return !invalid;
}

function updateGenerationSettings(changes) {
  rig?.viewer.recordState();
  Object.assign(scene, changes);
  showControls(); updateCamera(); updateHistory(); sceneChanged();
}

for (const [name, { label }] of Object.entries(generationSizes)) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'size-option';
  button.dataset.generationSize = name;
  const shape = document.createElement('span');
  shape.className = 'size-shape';
  shape.setAttribute('aria-hidden', 'true');
  const size = document.createElement('small');
  button.append(shape, label, size);
  button.onclick = () => {
    const generationScale = scene.generationScale === 'custom' ? '1' : scene.generationScale;
    if (scene.generationSize === name && scene.generationScale === generationScale) return;
    updateGenerationSettings({ generationSize: name, generationScale });
  };
  node('generation-sizes').append(button);
}
node('generation-resolution').onchange = event => {
  const generationScale = event.target.value;
  const generationCustom = scene.generationCustom ?? (generationScale === 'custom' ? generationOutput(scene) : null);
  updateGenerationSettings({ generationScale, generationCustom });
};
for (const axis of ['width', 'height']) {
  const field = node('generation-' + axis);
  field.oninput = checkGenerationSize;
  field.onchange = () => {
    if (checkGenerationSize()) updateGenerationSettings({ generationCustom: enteredGenerationSize() });
  };
}

for (const button of all('[data-tab]')) {
  button.addEventListener('click', () => switchTab(button.dataset.tab));
  button.addEventListener('keydown', event => {
    const tabs = all('[data-tab]:not([hidden])').map(tab => tab.dataset.tab);
    const current = tabs.indexOf(button.dataset.tab);
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      const step = event.key === 'ArrowLeft' ? -1 : 1;
      switchTab(tabs[(current + step + tabs.length) % tabs.length], true);
    }
  });
}
for (const button of all('[data-tool]')) button.addEventListener('click', () => setTool(button.dataset.tool));

for (const button of all('[data-pose]')) button.addEventListener('click', () => {
  rig.viewer.recordState();
  applyingPreset = true;
  try { rig.applyPreset(button.dataset.pose); } finally { applyingPreset = false; }
  activePreset = button.dataset.pose;
  updateControls();
  sceneChanged();
});

for (const button of all('[data-yaw]')) button.addEventListener('click', () => {
  rig.viewer.recordState();
  scene.camera = { ...scene.camera, view: null, yaw: Number(button.dataset.yaw), pitch: 0 };
  const [width, height] = outputSize(scene.render);
  scene.camera = rig.fit(scene.camera, width / height);
  updateCamera(true);
  showControls();
  updateHistory();
  sceneChanged();
});

function fitCurrentFrame() {
  rig.viewer.recordState();
  const [width, height] = frameSize();
  scene.camera = rig.fit(scene.camera, width / height);
  updateCamera(true); showControls(); updateHistory(); sceneChanged();
}

node('fit-camera').onclick = fitCurrentFrame;
node('fit-generation').onclick = fitCurrentFrame;

node('align-camera').onclick = () => {
  rig.viewer.recordState();
  const [width, height] = outputSize(scene.render);
  const lens = rig.viewer.computeCaptureViewFromEditor(width / height);
  const angles = rig.viewer.captureViewAngles(lens.view);
  scene.camera = { ...scene.camera, fov: lens.fov_deg, distance: lens.distance, zoom: 1, view: lens.view,
    yaw: angles.yaw_deg, pitch: angles.pitch_deg };
  updateCamera(); showControls(); updateHistory(); sceneChanged();
  status('出图相机已采用当前观察视角');
};

node('capture-preview').onclick = () => {
  const opening = node('preview-layer').hidden;
  node('preview-layer').hidden = !opening;
  node('capture-preview').setAttribute('aria-pressed', String(opening));
  showFrame();
  if (opening) queuePreview();
  else {
    previewRevision++;
    clearTimeout(previewTimer);
    if (previewURL) URL.revokeObjectURL(previewURL);
    previewURL = null;
    node('preview-image').removeAttribute('src');
  }
};

for (const [id, key] of [['aspect', 'aspect'], ['resolution', 'resolution'], ['transparent', 'transparent'],
  ['show-frame', 'frame'], ['lighting', 'lighting']]) {
  node(id).onchange = event => {
    const control = event.currentTarget;
    rig?.viewer.recordState();
    scene.render[key] = control.type === 'checkbox' ? control.checked : key === 'resolution' ? Number(control.value) : control.value;
    if (ready && key === 'lighting') rig.viewer.updateLights(lighting[scene.render.lighting]);
    updateCamera();
    showControls(); updateHistory(); sceneChanged();
  };
}

node('joint').onchange = event => {
  setTool('fk');
  rig.viewer.selectBoneByName(event.currentTarget.value);
  updateJoint();
};
for (const [id, side] of [['left-hand', 'l'], ['right-hand', 'r']]) node(id).onchange = event => {
  const input = event.currentTarget, preset = HAND_PRESETS[input.value];
  if (preset) {
    rig.viewer.recordState();
    rig.viewer.applyHandPreset(side, preset);
    onPoseChange();
  }
  input.selectedIndex = 0;
};

node('reset-shape').onclick = () => {
  rig.viewer.recordState();
  scene.shape = { ...shapeDefaults }; showControls(); requestShape(); updateHistory();
};
node('undo').onclick = () => { rig.viewer.undo(); updateHistory(); };
node('redo').onclick = () => { rig.viewer.redo(); updateHistory(); };
window.addEventListener('keydown', event => {
  const editing = event.target instanceof HTMLElement && ['INPUT', 'SELECT', 'TEXTAREA'].includes(event.target.tagName);
  if (!ready || editing || !(event.metaKey || event.ctrlKey) || event.key.toLowerCase() !== 'z') return;
  event.preventDefault();
  if (event.shiftKey) rig.viewer.redo(); else rig.viewer.undo();
  updateHistory();
});

node('rig-action').onclick = () => withFeedback(() => assetAction('mannequin'));
node('adapter-action').onclick = () => withFeedback(() => assetAction('adapter'));
node('refresh-engine').onclick = () => withFeedback(async () => { await refreshAssets(); await refreshEngine(); });
node('export-png').onclick = () => withFeedback(async () => {
  const [width, height] = outputSize(scene.render);
  const blob = await capture(width, height, scene.render.transparent);
  if (await host.media.saveBlob(blob, 'pose-' + width + 'x' + height + '.png')) status('PNG 已导出');
});

async function loadProject(text, name) {
  const project = importScene(JSON.parse(text));
  if (ready) rig.viewer.recordState();
  scene = project;
  activePreset = null;
  if (ready) {
    await requestShape();
    rig.applyPose(scene.pose);
    const [width, height] = frameSize();
    if (!scene.camera.center && !scene.camera.view) scene.camera = rig.fit(scene.camera, width / height);
    rig.viewer.updateLights(lighting[scene.render.lighting]);
    updateCamera(true);
  }
  updateControls(); showControls(); sceneChanged();
  status('已打开 ' + name);
}

node('open-project').onclick = () => withFeedback(async () => {
  if (!host || document.documentElement.dataset.tcWeb === 'true') {
    node('project-file').click();
    return;
  }
  const file = await host.call('pose.project.open');
  if (file) await loadProject(file.text, file.name);
});
node('project-file').onchange = event => withFeedback(async () => {
  const input = event.currentTarget, file = input.files[0];
  input.value = '';
  if (!file) return;
  if (file.size > 512 * 1024) throw new Error('姿势文件超过 512 KiB。');
  await loadProject(await file.text(), file.name);
});

node('save-project').onclick = () => withFeedback(async () => {
  const document = { kind: 'turbocider.pose-studio', ...snapshot() };
  const blob = new Blob([JSON.stringify(document, null, 2)], { type: 'application/json' });
  if (await host.media.saveBlob(blob, 'pose-studio.json')) status('姿势已保存');
});

function returnToPeople(id) {
  const target = new URL('../index.html#studio', location.href);
  if (id) {
    target.searchParams.set('pose-result', id);
    if (editReference) target.searchParams.set('pose-replace', editReference);
  }
  location.assign(target.href);
}

node('return-to-people').onclick = () => returnToPeople();
node('apply-project').onclick = () => withFeedback(async () => {
  const button = node('apply-project');
  if (button.disabled) return;
  button.disabled = true;
  try {
    const project = JSON.stringify({ kind: 'turbocider.pose-studio', ...snapshot() });
    const [width, height] = outputSize({ ...scene.render, resolution: 768 });
    const blob = await capture(width, height, false);
    const image = await host.media.import(blob, '姿势工作室 · 3D 姿势.png');
    await host.call('pose.project.saveReference', { id: image.id, project });
    returnToPeople(image.id);
  } finally { if (!disposed) button.disabled = false; }
});

async function selectCharacter(image, revision) {
  if (!image || disposed || revision !== characterRevision) return;
  showCharacter(image);
  await host.storage.set('character.v1', image.id);
}

node('pick-character').onclick = () => node('character-file').click();
node('character-file').onchange = event => withFeedback(async () => {
  const input = event.currentTarget, file = input.files[0];
  input.value = '';
  if (!file) return;
  const revision = ++characterRevision;
  const image = await host.media.import(file, file.name);
  await selectCharacter(image, revision);
});
const libraryButton = node('pick-character-library');
if (!editorMode && host?.media?.pickFromLibrary) {
  libraryButton.hidden = false;
  libraryButton.onclick = () => withFeedback(async () => {
    const revision = ++characterRevision;
    libraryButton.disabled = true;
    try {
      const [image] = await host.media.pickFromLibrary();
      await selectCharacter(image, revision);
    } finally {
      if (!disposed) libraryButton.disabled = false;
    }
  });
}

node('generate').onclick = () => withFeedback(generate);
node('cancel-job').onclick = () => withFeedback(async () => {
  if (!job || stoppingJob) return;
  stoppingJob = true;
  node('cancel-job').disabled = true;
  try {
    const id = job.id;
    await host.jobs.cancel(id);
    if (job?.id === id) showJob(await host.jobs.get(id));
  } catch (error) {
    stoppingJob = false;
    node('cancel-job').disabled = false;
    throw error;
  }
});
node('save-result').onclick = () => withFeedback(() => host.media.save(job.output.id));

window.addEventListener('pagehide', () => {
  disposed = true;
  clearTimeout(pollTimer); clearTimeout(saveTimer); clearTimeout(previewTimer);
  watch?.abort(); resizeObserver.disconnect(); rig?.dispose();
  if (previewURL) URL.revokeObjectURL(previewURL);
}, { once: true });

async function start() {
  showControls();
  if (!host) {
    node('rig-message').textContent = '请从 TurboCider 的「应用」打开姿势工作室。';
    return;
  }
  if (editorMode) {
    if (editReference) {
      const saved = await host.call('pose.project.reference', { id: editReference });
      scene = importScene(JSON.parse(saved.project));
      showControls();
    }
    await refreshAssets();
    return;
  }
  const stored = await host.storage.get(sceneKey);
  if (stored) {
    try { scene = sceneState(JSON.parse(stored)); }
    catch { status('无法读取上次的姿势，将使用默认场景。', true); }
  }
  showControls();
  await Promise.all([refreshAssets(), refreshEngine()]);
  const [person, jobs] = await Promise.all([host.storage.get('character.v1'), host.jobs.list()]);
  if (person) {
    const image = await host.media.get(person).catch(() => null);
    if (image && !disposed && characterRevision === 0) showCharacter(image);
  }
  const latest = jobs.find(item => item.workflow === poseWorkflow);
  if (latest) observeJob(latest);
}

void withFeedback(start);
