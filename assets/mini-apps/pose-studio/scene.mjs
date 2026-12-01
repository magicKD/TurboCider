export const turbo = 'qwen-image-2.1-turbo';
export const generationSizes = {
  square: { label: '方形', width: 512, height: 512 },
  landscape: { label: '横屏', width: 768, height: 384 },
  portrait: { label: '竖屏', width: 384, height: 768 }
};
export const generationScales = ['1', '1.5', '2', 'custom'];
const maximumGenerationPixels = 768 * 1536;
const maximumPoseReferencePixels = 768 * 384;
export const shapeDefaults = { age: 25, gender: 0.5, height: 0.5, weight: 0.5, muscle: 0.5 };
export const cameraDefaults = { yaw: 0, pitch: 0, zoom: 1, fov: 30, distance: 36, center: null, view: null };
const renderDefaults = { aspect: '1:1', resolution: 1024, transparent: false, frame: true, lighting: 'studio' };

const bounded = (value, fallback, min, max) =>
  typeof value === 'number' && Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : fallback;

function vector(value, length, limit) {
  return Array.isArray(value) && value.length === length &&
    value.every(x => typeof x === 'number' && Number.isFinite(x) && Math.abs(x) <= limit) ? [...value] : null;
}

function vectors(source, limit) {
  if (!source || typeof source !== 'object') return {};
  return Object.fromEntries(Object.entries(source).slice(0, 100).flatMap(([name, data]) => {
    const coordinates = vector(data, 3, limit);
    return /^[a-z][a-z_0-9]{0,63}$/i.test(name) && name !== 'constructor' && coordinates ? [[name, coordinates]] : [];
  }));
}

export function poseState(value = {}) {
  if (!value || typeof value !== 'object') value = {};
  return {
    bones: vectors(value.bones, 1080),
    bonePositions: vectors(value.bonePositions, 200),
    modelRotation: vector(value.modelRotation, 3, 1080) ?? [0, 0, 0],
    hipBonePosition: vectors(value.hipBonePosition, 200),
    ikEffectorPositions: vectors(value.ikEffectorPositions, 200),
    poleTargetPositions: vectors(value.poleTargetPositions, 200)
  };
}

export function sceneState(value = {}) {
  if (!value || typeof value !== 'object') value = {};
  const inputShape = value.shape || {};
  const shape = Object.fromEntries(Object.entries(shapeDefaults).map(([key, fallback]) => [
    key, key === 'age' ? bounded(inputShape[key], fallback, 18, 75) : bounded(inputShape[key], fallback, 0, 1)
  ]));
  const inputCamera = value.camera || {};
  const sourceView = inputCamera.view;
  let view = null;
  if (sourceView) {
    const position = vector(sourceView.position, 3, 600);
    const target = vector(sourceView.target, 3, 600);
    const quaternion = vector(sourceView.quaternion, 4, 1.001);
    const norm = quaternion ? Math.hypot(...quaternion) : 0;
    if (position && target && norm > 0.99 && norm < 1.01 && position.some((p, i) => p !== target[i])) {
      view = { position, target, quaternion, zoom: bounded(sourceView.zoom, 1, 0.1, 12) };
    }
  }
  const camera = {
    yaw: bounded(inputCamera.yaw, 0, -180, 180),
    pitch: bounded(inputCamera.pitch, 0, -70, 70),
    zoom: bounded(inputCamera.zoom, 1, 0.25, 6),
    fov: bounded(inputCamera.fov, 30, 15, 75),
    distance: bounded(inputCamera.distance, 36, 10, 250),
    center: vector(inputCamera.center, 3, 200), view
  };
  const render = { ...renderDefaults };
  if (['1:1', '2:3', '3:2'].includes(value.render?.aspect)) render.aspect = value.render.aspect;
  if ([512, 1024, 1536, 2048].includes(value.render?.resolution)) render.resolution = value.render.resolution;
  if (['studio', 'flat', 'side'].includes(value.render?.lighting)) render.lighting = value.render.lighting;
  for (const field of ['transparent', 'frame']) {
    if (typeof value.render?.[field] === 'boolean') render[field] = value.render[field];
  }
  const generationSize = typeof value.generationSize === 'string' && Object.hasOwn(generationSizes, value.generationSize)
    ? value.generationSize : 'square';
  const generationCustom = validGenerationSize(value.generationCustom)
    ? { width: value.generationCustom.width, height: value.generationCustom.height } : null;
  const generationScale = generationScales.includes(value.generationScale) && (value.generationScale !== 'custom' || generationCustom)
    ? value.generationScale : '1';
  return { schemaVersion: 1, shape, camera, render, generationSize, generationScale, generationCustom,
    pose: value.pose ? poseState(value.pose) : null };
}

export function validGenerationSize(size) {
  if (!size) return false;
  const { width, height } = size;
  return [width, height].every(side => Number.isInteger(side) && side >= 256 && side <= 2048 && side % 32 === 0) &&
    width * height <= maximumGenerationPixels;
}

export function generationOutput({ generationSize, generationScale, generationCustom }) {
  if (generationScale === 'custom') return generationCustom;
  const { width, height } = generationSizes[generationSize];
  const scale = Number(generationScale);
  return { width: width * scale, height: height * scale };
}

export function poseReferenceSize(width, height) {
  const scale = Math.min(1, Math.sqrt(maximumPoseReferencePixels / (width * height)));
  return [Math.floor(width * scale), Math.floor(height * scale)];
}

export function importScene(document) {
  if (!document || typeof document !== 'object' || Array.isArray(document)) throw new Error('无法读取姿势文件。');
  if (document.kind === 'turbocider.pose-studio') {
    if (document.schemaVersion !== 1 || !document.pose || typeof document.pose !== 'object') {
      throw new Error('此版本无法读取该姿势文件。');
    }
    return sceneState(document);
  }
  const source = document.characters?.[0]?.poses?.[0] ?? document.poses?.[0] ?? document;
  if (!source?.bones || typeof source.bones !== 'object' || Array.isArray(source.bones)) {
    throw new Error('请选择姿势工作室或 VNCCS 导出的姿势 JSON。');
  }
  const parameters = source.cameraParams || {};
  return sceneState({
    pose: source,
    camera: { yaw: parameters.yaw_deg, pitch: parameters.pitch_deg, zoom: parameters.zoom }
  });
}

export function outputSize({ aspect, resolution }) {
  const [width, height] = aspect.split(':').map(Number);
  const long = Math.max(width, height);
  return [Math.round(resolution * width / long), Math.round(resolution * height / long)];
}

export function poseRequest({ requestID, pose, person, adapterID, prompt, width, height, seed }) {
  return {
    requestID, engine: turbo, workflow: 'org.turbocider.pose-studio.transfer',
    shots: [{
      label: '应用 3D 姿势', width, height, referencePixelBudget: 262144,
      prompt: [
        'Use the pose, camera angle and composition of <image1> for the person in <image2>. Keep the face, hair and clothing of <image2>.',
        prompt.trim()
      ].filter(Boolean).join('\n'),
      references: [{ mediaID: pose, role: 'pose' }, { mediaID: person, role: 'person' }],
      adapters: [{ id: adapterID, strength: 1 }],
      ...(seed === undefined ? {} : { seed })
    }]
  };
}
