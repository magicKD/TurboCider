import { PoseViewerCore } from './pose_studio/core.js';
import { poseState } from './scene.mjs';

export class Mannequin {
  #worker;
  #pending = null;
  #seq = 0;

  constructor(canvas, callbacks) {
    this.viewer = new PoseViewerCore(canvas, {
      ...callbacks,
      syncMode: 'end',
      transparentBackground: true,
      showCaptureFrame: true,
      showSkeletonHelper: false,
      showReferenceImage: false,
      enableTextureSkinning: false
    });
    this.#worker = new Worker(new URL('./pose_studio/morph_worker.js', import.meta.url), { type: 'module' });
    this.#worker.addEventListener('message', ({ data }) => {
      if (!this.#pending || data.seq !== this.#pending.seq) return;
      if (data.type === 'result') this.#complete(null, data);
      if (data.type === 'error') this.#complete(new Error('人偶资产无法读取。' + (data.message || '')));
    });
    this.#worker.addEventListener('error', () => this.#complete(new Error('无法启动人偶计算，请重新打开姿势工作室。')));
    this.#worker.addEventListener('messageerror', () => this.#complete(new Error('人偶计算返回的数据无效。')));
  }

  #complete(error, value) {
    const pending = this.#pending;
    if (!pending) return;
    this.#pending = null;
    clearTimeout(pending.timeout);
    if (error) pending.reject(error); else pending.resolve(value);
  }

  solve(shape, includeStatic = false) {
    if (this.#pending) throw new Error('已有一个人偶计算请求。');
    const seq = ++this.#seq;
    return new Promise((resolve, reject) => {
      const timeout = setTimeout(() => this.#complete(new Error('加载人偶超时，请重试。')), 30_000);
      this.#pending = { seq, resolve, reject, timeout };
      try {
        this.#worker.postMessage({ type: 'solve', seq, clientId: 'studio', params: shape, includeStatic });
      } catch (error) { this.#complete(error); }
    });
  }

  async load(shape) {
    const viewer = this.viewer;
    const [model] = await Promise.all([this.solve(shape, true), viewer.init()]);
    if (!viewer.initialized) throw viewer.initializationError || new Error('无法初始化 3D 视口。');
    const { vertices, bonePositions, landmarks, landmarkIndices, staticData } = model;
    if (!staticData || !vertices || !bonePositions) throw new Error('缺少人偶网格或骨骼。');
    const bones = staticData.bones.map((bone, index) => {
      const offset = index * 6;
      const headPos = Array.from(bonePositions.subarray(offset, offset + 3));
      const tailPos = Array.from(bonePositions.subarray(offset + 3, offset + 6));
      return { name: bone.name, parent: bone.parent || null, headPos, tailPos,
        length: Math.hypot(...tailPos.map((value, axis) => value - headPos[axis])) };
    });
    viewer.loadData({ ...staticData, vertices, bones, landmarks, landmark_indices: landmarkIndices });
    viewer.setDirectionalSkydomeVisible(false);
    viewer.setActiveCharacterAppearance({ color: '#baafcd' });
    viewer.setIKMode(true);
    return bones;
  }

  applyShape(model) {
    const { vertices, bonePositions, landmarks, landmarkIndices, indices } = model;
    if (!this.viewer.updateBodyVertices(vertices, bonePositions, landmarks, landmarkIndices, indices)) {
      throw new Error('体型无法应用到当前人偶。');
    }
  }

  applyPose(pose) {
    const viewer = this.viewer;
    const clean = poseState(pose);
    for (const field of ['bones', 'bonePositions']) {
      clean[field] = Object.fromEntries(Object.entries(clean[field]).filter(([name]) => Object.hasOwn(viewer.bones, name)));
    }
    viewer.setPose(clean, true);
  }

  applyPreset(name) {
    const viewer = this.viewer;
    const { THREE, bones } = viewer;
    viewer.resetPose();
    const aim = (joint, next, direction) => {
      const bone = bones[joint], child = bones[next];
      if (!bone || !child || !bone.parent) return;
      viewer.skinnedMesh.updateMatrixWorld(true);
      const from = new THREE.Vector3().subVectors(child.getWorldPosition(new THREE.Vector3()), bone.getWorldPosition(new THREE.Vector3())).normalize();
      if (from.lengthSq() === 0) return;
      const to = new THREE.Vector3(...direction).normalize();
      const delta = new THREE.Quaternion().setFromUnitVectors(from, to);
      const world = bone.getWorldQuaternion(new THREE.Quaternion()).premultiply(delta);
      bone.quaternion.copy(bone.parent.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(world));
      bone.updateMatrixWorld(true);
    };
    for (const side of ['l', 'r']) {
      const arm = 'upperarm_' + side, elbow = 'lowerarm_' + side, wrist = 'hand_' + side;
      const thigh = 'thigh_' + side, knee = 'calf_' + side, foot = 'foot_' + side;
      const sign = Math.sign(bones[wrist]?.getWorldPosition(new THREE.Vector3()).x ?? 0) || (side === 'l' ? 1 : -1);
      const raised = name === 'wave' && side === 'r';
      const marching = name === 'stride' ? sign : 0;
      aim(arm, elbow, raised ? [sign, 0.25, 0.15] : [sign * 0.22, -1, marching * -0.35]);
      aim(elbow, wrist, raised ? [sign * 0.10, 1, 0.15] : [sign * 0.11, -1, marching * -0.4 + 0.08]);
      aim(thigh, knee, name === 'seat' ? [sign * 0.10, -0.1, 1] : [sign * 0.07, -1, marching * 0.38]);
      aim(knee, foot, name === 'seat' ? [0, -1, -0.13] : [0, -1, marching * 0.31 - 0.12]);
      if (name === 'seat') aim(foot, 'ball_' + side, [sign * 0.08, -0.28, 1]);
    }
    viewer.updateIKEffectorPositions();
    viewer.updateMarkers();
    viewer.requestRender();
  }

  rotateJoint(name, axis, degrees) {
    const viewer = this.viewer;
    const bone = viewer.bones[name];
    if (!bone) return;
    bone.rotation[axis] = viewer.THREE.MathUtils.degToRad(degrees);
    bone.updateMatrixWorld(true);
    viewer.updateIKEffectorPositions();
    viewer.updateMarkers();
    viewer.requestRender();
  }

  fit(camera, aspect) {
    const viewer = this.viewer;
    const { THREE, skinnedMesh: mesh } = viewer;
    mesh.updateMatrixWorld(true);
    const orientation = new THREE.Quaternion().setFromEuler(new THREE.Euler(
      THREE.MathUtils.degToRad(camera.pitch), THREE.MathUtils.degToRad(camera.yaw), 0, 'YXZ'));
    const inverse = orientation.clone().invert();
    const box = new THREE.Box3();
    const position = new THREE.Vector3();
    // Unused topology vertices are excluded. They need not lie on the rendered surface.
    const indices = new Set(mesh.geometry.index.array);
    for (const index of indices) {
      mesh.getVertexPosition(index, position).applyMatrix4(mesh.matrixWorld).applyQuaternion(inverse);
      box.expandByPoint(position);
    }
    const center = box.getCenter(new THREE.Vector3()).applyQuaternion(orientation);
    const size = box.getSize(new THREE.Vector3());
    const visibleSpan = Math.max(size.y, size.x / aspect, 0.1);
    const distance = Math.max(10, Math.min(250, visibleSpan / (2 * Math.tan(camera.fov * Math.PI / 360) * 0.78) + size.z / 2));
    return { ...camera, center: center.toArray(), view: null, distance, zoom: 1 };
  }

  updateCamera(camera, width, height, { snap = false, frame = true } = {}) {
    const viewer = this.viewer;
    if (camera.center) viewer.sceneCameraTarget = new viewer.THREE.Vector3().fromArray(camera.center);
    viewer.setCaptureLens({ fov_deg: camera.fov, distance: camera.distance, view: camera.view });
    const args = [width, height, camera.zoom, 0, 0, camera.yaw, camera.pitch];
    if (snap) viewer.snapToCaptureCamera(...args);
    else viewer.updateCaptureCamera(...args);
    if (viewer.captureFrame) viewer.captureFrame.visible = frame;
    viewer.requestRender();
  }

  capture(camera, width, height, transparent) {
    this.updateCamera(camera, width, height, { frame: this.viewer.captureFrame?.visible ?? false });
    const canvas = document.createElement('canvas');
    const rendered = this.viewer.capture(width, height, camera.zoom, [255, 255, 255], 0, 0, camera.yaw, camera.pitch,
      { targetCanvas: canvas, transparent, hideReference: true });
    if (!rendered) return Promise.reject(new Error('无法捕获当前相机。'));
    return new Promise((resolve, reject) => rendered.toBlob(blob => {
      if (blob?.size > 0) resolve(blob); else reject(new Error('无法编码 PNG。'));
    }, 'image/png'));
  }

  dispose() {
    this.#worker.terminate();
    this.#complete(new Error('视口已关闭。'));
    this.viewer.dispose();
  }
}
