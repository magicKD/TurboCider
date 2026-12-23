import SwiftUI
import AppKit

struct ModelAccelerationSheet: View {
    @ObservedObject var store: NativeJobStore
    @ObservedObject var studio: StudioState
    @ObservedObject var library: ModelLibraryController
    let submitting: Bool
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let model = studio.models.first { $0.id == studio.draft.modelID }
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("高级加速与缓存配置").font(.title2.weight(.semibold))
                    Text(studio.draft.hasQwen21TurboCheckpoint ? Qwen21Installation.turboName :
                            model?.displayName ?? studio.draft.modelID)
                        .foregroundStyle(.secondary).accessibilityIdentifier("accelerationModelName")
                }
                Spacer()
                Button("完成") { dismiss() }.keyboardShortcut(.defaultAction)
            }
            ScrollView {
                AccelerationView(store: store, studio: studio, library: library, submitting: submitting)
            }
            if let message = studio.message {
                Label(message, systemImage: "info.circle")
                    .font(.caption).textSelection(.enabled)
                    .accessibilityIdentifier("accelerationStatusMessage")
            }
        }.padding(22).frame(width: 660, height: 610)
            .task { library.refresh(studio: studio) }
    }
}

private enum AccelerationEvidence: Equatable {
    case experimental, verified
    var title: String { self == .verified ? "已验证优化" : "实验性质" }
    var color: Color { self == .verified ? .green : .orange }
}

private struct Qwen21DiTCacheView: View {
    @ObservedObject var studio: StudioState
    let locked: Bool

    var body: some View {
        let reason = studio.draft.qwen21DiTCacheUnavailableReason
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("DiT 计算缓存").font(.subheadline.weight(.medium))
                AccelerationOptionHelp(option: "DiT 计算缓存", evidence: .experimental,
                    effect: "近似复用部分采样步骤，可能改变结构或细节。快速适合预览，保守更重视细节。与编辑参考图前缀缓存互斥。")
            }
            Picker("缓存档位", selection: $studio.draft.qwen21DiTCache) {
                ForEach(Qwen21DiTCacheMode.allCases) { mode in Text(mode.title).tag(mode.rawValue) }
            }.disabled(locked || reason != nil).accessibilityIdentifier("qwen21DiTCacheMode")
            if let reason {
                Text(reason).font(.caption2).foregroundStyle(.secondary).accessibilityIdentifier("qwen21DiTCacheUnavailable")
                if studio.draft.qwen21DiTCache != "off" {
                    Button("关闭 DiT 缓存") { studio.draft.qwen21DiTCache = "off" }
                        .font(.caption).disabled(locked).accessibilityIdentifier("disableQwen21DiTCache")
                }
            }
            if let mode = Qwen21DiTCacheMode(rawValue: studio.draft.qwen21DiTCache) {
                Text(mode.detail).font(.caption2).foregroundStyle(.secondary)
            } else {
                Button("恢复默认关闭") { studio.draft.qwen21DiTCache = "off" }.font(.caption).disabled(locked)
            }
        }
    }
}

private struct Qwen21WeightCacheView: View {
    @ObservedObject var studio: StudioState
    let locked: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Picker("权重缓存预算", selection: $studio.draft.qwen21WeightCacheBudget) {
                    ForEach(Qwen21WeightCacheBudget.allCases, id: \.rawValue) { budget in
                        Text(budget.title).tag(budget.rawValue)
                    }
                }.disabled(locked).accessibilityIdentifier("qwenWeightCacheBudget")
                AccelerationOptionHelp(option: "权重缓存预算", evidence: .verified,
                    effect: "增加预算可保留更多同精度 DiT 权重，减少重复读取，不改变计算精度。采样后释放；该预算不包含激活、预览或 VAE。")
            }
            if studio.draft.qwen21WeightCacheBudget == Qwen21WeightCacheBudget.custom.rawValue {
                HStack {
                    Text("自定义预算")
                    Spacer()
                    TextField("MiB", value: $studio.draft.qwen21WeightCacheCustomMiB, format: .number)
                        .frame(width: 85).accessibilityLabel("自定义权重缓存预算（MiB）")
                        .accessibilityIdentifier("qwenWeightCacheCustomMiB")
                        .help("1024–16384 MiB（1–16 GiB）")
                    Text("MiB")
                }.accessibilityElement(children: .contain).disabled(locked)
            }
        }
    }
}

private struct AccelerationOptionHelp: View {
    let option: String
    let evidence: AccelerationEvidence
    let effect: String
    @State private var showingHelp = false

    var body: some View {
        HStack(spacing: 6) {
            Text(evidence.title).font(.caption2.weight(.medium))
                .padding(.horizontal, 6).padding(.vertical, 3)
                .foregroundStyle(evidence.color)
                .background(evidence.color.opacity(0.12), in: Capsule())
            Button { showingHelp.toggle() } label: { Image(systemName: "questionmark.circle") }
                .buttonStyle(.borderless).help(effect)
                .accessibilityLabel("\(option)的效果说明")
                .popover(isPresented: $showingHelp) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(option).font(.headline)
                        Text(effect).font(.callout).fixedSize(horizontal: false, vertical: true)
                    }.frame(width: 280, alignment: .leading).padding(14)
                }
        }
    }
}

struct AccelerationView: View {
    @ObservedObject var store: NativeJobStore
    @ObservedObject var studio: StudioState
    @ObservedObject var library: ModelLibraryController
    var submitting = false
    private var model: StudioModel? { studio.models.first { $0.id == studio.draft.modelID } }
    private var draftControlsLocked: Bool {
        store.busy || submitting || studio.imageInputsBusy
    }
    private var resourceControlsLocked: Bool {
        draftControlsLocked || store.externalServiceActive || store.resolvingAcceleration
    }
    private var qwenLoRAUsesGPU: Bool {
        studio.draft.modelID == "qwen-image-2.1" && !studio.draft.activeLoRAs.isEmpty && !studio.draft.usesRuntimeANE
    }
    private var supportsGPUANE: Bool {
        model?.supports_gpu_ane == true && !studio.draft.usesQwen21InstalledRecipe
    }
    private var canToggleGPUANE: Bool {
        supportsGPUANE && !qwenLoRAUsesGPU && studio.draft.zImageVariant?.id != "nvfp4" &&
            !(studio.draft.modelID == "ltx-2.5-distilled" && studio.draft.operation == "video.keyframes")
    }
    private var supportsAutomaticGPUANE: Bool {
        studio.draft.modelID == "flux2-klein-4b" || studio.draft.modelID == "z-image-turbo"
    }
    private var automaticBucket: Int? {
        AccelerationDiscovery.automaticBucket(
            modelID: studio.draft.modelID, operation: studio.draft.operation,
            width: studio.draft.width, height: studio.draft.height,
            steps: studio.draft.steps, residency: studio.draft.residency,
            hasInputs: !studio.draft.activeAssets.isEmpty)
    }
    private var discoveryID: String {
        let adapters = studio.draft.activeLoRAs.map { "\($0.path):\($0.strength):\($0.role)" }.joined(separator: "|")
        return "\(config.policy)|\(studio.draft.modelID)|\(studio.draft.modelPath)|\(studio.draft.operation)|\(studio.draft.width)x\(studio.draft.height)|\(studio.draft.steps)|\(studio.draft.residency)|\(adapters)"
    }
    private var config: StudioAcceleration { studio.draft.acceleration ?? StudioAcceleration(policy: studio.draft.profilePath.isEmpty ? "gpu" : "profile") }
    @State private var registeredManifests: [LibraryANEPartition] = []
    private var registeredManifestQuery: String {
        "\(studio.draft.modelID)|\(studio.draft.modelPath)|\(library.installationGeneration)"
    }
    private func loadRegisteredManifests() async {
        let query = registeredManifestQuery
        let modelID = studio.draft.modelID, modelPath = studio.draft.modelPath
        let partitions = library.anePartitions
        registeredManifests = []
        let matches = await Task.detached(priority: .utility) {
            AccelerationDiscovery.registeredCompiled(partitions, modelID: modelID, modelPath: modelPath)
        }.value
        guard !Task.isCancelled, query == registeredManifestQuery else { return }
        registeredManifests = matches
    }
    private var manifestPresets: [ANEManifestPreset] {
        ANEManifestPreset.available(for: library.accelerationHardware, modelID: studio.draft.modelID)
    }
    private var usesVerifiedManifestPreset: Bool {
        guard let selected = registeredManifests.first(where: { $0.path == config.manifest }) else { return false }
        return manifestPresets.contains { $0.configurationIssue(studio.draft) == nil && $0.matches(selected) }
    }
    private var manifestSelectionDisabled: Bool {
        library.busy || resourceControlsLocked
    }
    @State private var zImageBucket: Int?
    @State private var seedvr2TemporaryFreeBytes: UInt64?
    @State private var seedvr2ResourceRevision = 0
    @State private var qwenLowMemoryANEAvailable = false
    @State private var runtimeANEAvailable = false
    private var zImageCapacity: String? {
        guard studio.draft.modelID == "z-image-turbo", let zImageBucket else { return nil }
        let imageRows = ((studio.draft.width / 16) * (studio.draft.height / 16) + 31) / 32 * 32
        let textRows = min(512, max(0, (zImageBucket - imageRows) / 32 * 32))
        return textRows == 0
            ? "此分区无法容纳当前尺寸和提示词，请选择更大的分区或使用 GPU。"
            : "当前尺寸可容纳最多 \(textRows) 个编码后的文本 token；更长的提示词需要更大分区或使用 GPU。"
    }
    @State private var discoveryMessage = "正在检测本机分区…"
    private func update(_ change: (inout StudioAcceleration) -> Void) { var value = config; change(&value); value.automaticVersion = 1; studio.draft.acceleration = value }
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("推理加速与准备").font(.title2)
            Text(library.accelerationHardware?.title ?? "未识别当前 Mac 配置")
                .font(.caption).foregroundStyle(.secondary).accessibilityIdentifier("manifestPresetHardware")
            if studio.draft.usesImageAccelerationSettings { imageExecutionControls }
            if studio.draft.modelID == "seedvr2-3b" { seedvr2VAEControls }
            Toggle("GPU", isOn: .constant(true)).toggleStyle(.checkbox).disabled(true)
            HStack {
                Toggle("额外启用 ANE", isOn: Binding(get: { studio.draft.usesANE && !qwenLoRAUsesGPU },
                                                    set: { studio.setANEEnabled($0) }))
                    .toggleStyle(.checkbox).disabled(draftControlsLocked || !canToggleGPUANE).accessibilityIdentifier("enableANE")
                AccelerationOptionHelp(option: "GPU ＋ ANE", evidence: .experimental,
                    effect: studio.draft.modelID == "seedvr2-3b"
                        ? "合格分区使用原始 FP16 权重，不增加量化。不同设备的浮点运算可能有细微差异，首次加载也可能更慢。"
                        : "手动分区的精度由 manifest 决定。量化分区可能改变图像细节，首张通常有额外准备成本。速度取决于模型、画幅和芯片。")
            }
            Text(studio.draft.modelID == "seedvr2-3b"
                 ? "默认只使用 GPU。手动混合模式需选择通过校验的原始 FP16 已编译分区；不自动编译或替换分区。"
                 : "默认只使用 GPU；普通 ANE 使用匹配的冻结分区，本机 Runtime 实验使用独立进程。")
                .font(.caption).foregroundStyle(.secondary)
            Text("本次执行设备：\(studio.draft.executionDeviceLabel)").font(.caption)
                .accessibilityIdentifier("accelerationExecutionDevice")
            if let notice = studio.draft.aneConfigurationNotice {
                Text(notice).font(.caption).foregroundStyle(.orange).accessibilityIdentifier("accelerationLoRANotice")
            } else if qwenLoRAUsesGPU {
                Text("App 中 Qwen LoRA 使用纯 GPU，基础模型的 ANE 分区不包含适配器。")
                    .font(.caption).foregroundStyle(.secondary)
            } else if studio.draft.usesQwen21InstalledRecipe {
                Text("此 Qwen 安装使用 GPU。").font(.caption).foregroundStyle(.secondary)
            }
            if studio.draft.profilePath.isEmpty && (studio.draft.aneConfigurationNotice != nil ||
                (studio.draft.modelID == "qwen-image-2.1" && config.policy != "gpu")) {
                Button("改用纯 GPU") { studio.setANEEnabled(false) }
                    .disabled(draftControlsLocked).accessibilityIdentifier("accelerationLoRAUseGPU")
            }
            if studio.draft.usesImageAccelerationSettings {
                ModelAccelerationProfileControls(studio: studio, locked: draftControlsLocked)
            }
            if studio.draft.usesANE, let status = store.accelerationStatus { Text(status).font(.caption).foregroundStyle(.secondary) }
            if ["z-image-turbo", "qwen-image-2.1"].contains(studio.draft.modelID), !studio.draft.usesQwen21InstalledRecipe {
                runtimeANEControls
            }
            if config.policy == "auto" {
                Text(discoveryMessage).font(.caption).foregroundStyle(.secondary)
                Text(supportsAutomaticGPUANE
                     ? "只有机型、任务、尺寸、步数、token 容量和分区几何都命中实测案例时才使用混合路线；其余情况回退 GPU。实际 ANE 驻留由系统决定。"
                     : "当前模型尚无通过端到端性能门禁的自动 GPU + ANE 配置，自动模式使用稳定路径。")
                    .font(.caption).foregroundStyle(.secondary)
                if supportsAutomaticGPUANE { Button("重新检测本机加速") { Task { await discover() } }.disabled(draftControlsLocked) }
            }
            if config.policy == "gpu_ane" && !studio.draft.usesRuntimeANE {
                if studio.draft.modelID == "qwen-image-2.1" {
                    HStack {
                        Toggle("GPU 4 位权重缓存", isOn: Binding(
                            get: { config.qwen21W8A8 ?? false },
                            set: { value in
                                guard !value || qwenLowMemoryANEAvailable else { return }
                                update { $0.qwen21W8A8 = value }
                                if value { studio.draft.residency = "component_staged" }
                            }))
                            .disabled(draftControlsLocked || (!qwenLowMemoryANEAvailable && config.qwen21W8A8 != true))
                            .accessibilityIdentifier("qwenLowMemoryANE")
                        AccelerationOptionHelp(option: "GPU 4 位权重缓存",
                            evidence: usesVerifiedManifestPreset && studio.draft.qualifiedQwen21StagedANECache() ? .verified : .experimental,
                            effect: "量化 GPU 注意力与 FFN 补充分支，减少权重读取，画面细节可能变化。关闭后停止这项 4 位量化。单独开启的 DiT W8A8 和 ANE 分区仍使用各自精度。")
                    }
                } else if studio.draft.modelID == "seedvr2-3b" {
                    Text("GPU 处理 attention、文本 FFN、VAE 与视频 FFN 的剩余通道；Core ML CPU+NE 处理原始 FP16 前缀，不量化权重。固定行数分批保留完整视频，实际 ANE 驻留由系统决定。")
                        .font(.caption).foregroundStyle(.secondary)
                } else {
                    Text("GPU 处理 attention，Core ML 处理量化 MLP；结果可能与纯 GPU 略有不同。实际 ANE 驻留由系统决定。Z-Image 512 画布支持将长文本的 FFN 分块执行，不截断提示词；其他任务仍需匹配完整 token 容量。").font(.caption).foregroundStyle(.secondary)
                }
                if (studio.draft.modelID.hasPrefix("flux2-") || studio.draft.modelID == "z-image-turbo") && !studio.draft.activeLoRAs.isEmpty && !studio.draft.aneLoRARequiresGPU {
                    Text("带 LoRA 的 ANE 加速需要匹配同一文件与强度的分区。没有匹配缓存时会提示选择对应分区，或关闭 ANE 使用 GPU。")
                        .font(.caption).foregroundStyle(.orange)
                }
                if studio.draft.modelID == "seedvr2-3b" {
                    // SeedVR2 keeps its original-FP16 manifest ABI and native
                    // validation; it does not use the quantized registry.
                    Button(config.manifest.isEmpty ? "选择已编译分区 manifest…" : "更换已编译分区 manifest…") { choose(compiled: true) }
                        .disabled(manifestSelectionDisabled)
                    if !config.manifest.isEmpty { Text(URL(fileURLWithPath: config.manifest).lastPathComponent).font(.caption).textSelection(.enabled) }
                }
                if let zImageCapacity { Text(zImageCapacity).font(.caption).foregroundStyle(.secondary) }
            }
            if !studio.draft.usesRuntimeANE && studio.draft.modelID != "seedvr2-3b" &&
                (config.policy == "gpu_ane" || supportsGPUANE) {
                manifestPicker
            }
            if studio.draft.modelID == "qwen-image-2.1" {
                if studio.draft.operation == "image.edit" {
                    Qwen21ReferenceEncodingSettings(draft: studio.draft, locked: draftControlsLocked || store.externalServiceActive,
                                                    showsSharedBudget: studio.draft.hasQwen21TurboCheckpoint) { size in
                        if size == 0 { studio.enableQwen21SharedReferenceBudget() }
                        else { studio.setQwen21ReferenceSize(size) }
                    }
                }
                if !studio.draft.usesQwen21InstalledRecipe {
                    Qwen21DiTCacheView(studio: studio, locked: draftControlsLocked)
                }
            }
            if studio.draft.modelID == "qwen-image-2.1",
               !studio.draft.usesQwen21InstalledRecipe || studio.draft.qwen21DiTW8A8 || studio.draft.qwen21DiTSmoothQuantConvRot {
                qwen21QuantizationControls
            }
            if config.policy == "gpu" {
                if studio.draft.modelID.hasPrefix("flux2-") {
                    HStack {
                        Toggle("编译融合单流计算块", isOn: Binding(
                            get: { config.compileGPU ?? (studio.draft.modelID == "flux2-klein-4b" &&
                                    ProcessInfo.processInfo.environment["TURBOCIDER_FLUX_EAGER_BLOCKS"] == nil) },
                            set: { value in update { $0.compileGPU = value } }
                        ))
                            .disabled(draftControlsLocked).accessibilityIdentifier("compileGPU")
                        AccelerationOptionHelp(option: "GPU 编译融合", evidence: .experimental,
                            effect: "减少计算块调度，不量化权重。首个新尺寸要编译，可先预热。不同尺寸的速度及浮点差异需要分别验证。")
                    }
                } else {
                    Text("当前模型使用自身的 native Metal/MLX 图与 pipeline cache；没有可单独开启的 FLUX 单块编译选项。")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            HStack {
                Button(studio.draft.usesRuntimeANE ? "准备实验描述" : "加载当前配置") { prepare(warmup: false) }.accessibilityIdentifier("prepareModel")
                Button("预热当前任务") { prepare(warmup: true) }.disabled(studio.draft.usesRuntimeANE).accessibilityIdentifier("warmupModel")
                Button("卸载模型") { Task { do { try await store.unload() } catch { studio.message = error.localizedDescription } } }.disabled(!store.canUnload).accessibilityIdentifier("unloadModel")
            }.disabled(resourceControlsLocked || studio.draft.modelPath.isEmpty)
            if !studio.draft.usesRuntimeANE { Text("预热使用当前提示词、输入图、尺寸和模式，实际运行一次但不保存结果；更换这些条件后可能需要重新准备。").font(.caption).foregroundStyle(.secondary) }
            Divider()
            if !studio.draft.usesRuntimeANE && (studio.draft.modelID == "flux2-klein-4b" || studio.draft.modelID == "z-image-turbo") {
                Button("选择已有 Core ML 源分区…") { choose(compiled: false) }.disabled(manifestSelectionDisabled)
                CoreMLStorageView(store: store, studio: studio)
            }
        }.task(id: discoveryID) { await discover() }
            .task { qwenLowMemoryANEAvailable = Qwen21LowMemoryANEHardware.isEligible(); runtimeANEAvailable = RuntimeImageWorker.hardwareEligible() }
            .task(id: registeredManifestQuery) { await loadRegisteredManifests() }
            .task(id: "\(studio.draft.modelID)|\(config.manifest)") { await readZImageBucket() }
            .task(id: seedvr2ResourceCheckID) { await readSeedVR2ScratchSpace() }
            .padding(20).background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 12))
    }
    @ViewBuilder private var imageExecutionControls: some View {
        VStack(alignment: .leading, spacing: 5) {
            Button("还原所有优化") {
                studio.restoreOriginalGPU(installations: library.installations)
            }
            .disabled(resourceControlsLocked || library.busy)
            .accessibilityIdentifier("restoreOriginalGPU")
            Text("使用原始权重和纯 GPU，关闭流式加载、缓存与其他可配置加速。常驻会占用更多统一内存。")
                .font(.caption).foregroundStyle(.secondary)
        }
        DisclosureGroup("提示词处理") {
            VStack(alignment: .leading, spacing: 6) {
                Toggle("动态文本长度", isOn: $studio.draft.dynamicText)
                    .accessibilityIdentifier("dynamicTextLength")
                Text("支持动态长度的模型按实际提示词长度安排计算。关闭后按该模型的固定长度处理。")
                    .font(.caption).foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.top, 8).disabled(draftControlsLocked)
        }
        DisclosureGroup("模型加载与内存") {
            ModelLoadingSettings(studio: studio, locked: draftControlsLocked) { EmptyView() }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.top, 8)
        }
    }
    @ViewBuilder private var runtimeANEControls: some View {
        HStack {
            Toggle("Runtime · Hadamard W8A8 数据路径", isOn: Binding(
                get: { studio.draft.usesRuntimeANE },
                set: { enabled in
                    guard !enabled || runtimeANEAvailable else { return }
                    update {
                        $0.runtimeAneProfileID = enabled ? RuntimeImageWorker.profileID : nil
                        $0.runtimeDescriptor = nil
                        $0.policy = enabled ? "gpu_ane" : "gpu"
                        if enabled { $0.qwen21W8A8 = false; $0.compileGPU = false }
                    }
                    studio.draft.profilePath = ""
                }))
                .disabled(draftControlsLocked || (!runtimeANEAvailable && !studio.draft.usesRuntimeANE))
                .accessibilityIdentifier("runtimeANEExperiment")
            AccelerationOptionHelp(option: "Runtime W8A8", evidence: .experimental,
                effect: "用 INT8 量化权重与激活，像素和细节可能变化。首次编译可能更慢，速度与质量仍需复验。")
        }
        Text("本机实验仅限 Apple M4 Pro / 48 GiB：Z-Image BF16 8 步，Qwen 基础 20 步或 Viggle r128 6 步、强度 1。固定 512 输出；Qwen 最多 2 张参考图、标准 1024 编码。当前版本待图像性能与质量复验，不保证更快；实际回退会显示在结果中。")
        Text("分区按实际 token 行数选择：Qwen 的 512 输出使用 1024 行；Z-Image 将图像与文本行数合并后选择容量，长文本分块处理。首次使用新容量需要编译，缓存可在此清理。")
            .font(.caption).foregroundStyle(.secondary)
        if studio.draft.usesRuntimeANE {
            Button("应用实验设置") {
                studio.draft.width = 512; studio.draft.height = 512; studio.draft.frames = 1; studio.draft.audio = false; studio.draft.fps = 24
                studio.draft.steps = studio.draft.modelID == "z-image-turbo" ? 8 : studio.draft.activeLoRAs.isEmpty ? 20 : 6
                studio.draft.residency = studio.draft.modelID == "z-image-turbo" ? "resident" : "component_staged"
                studio.draft.dynamicText = true; studio.draft.promptEnhance = false
                studio.draft.promptEnhanceEditExperimental = false; studio.draft.qwen21DiTCache = "off"
                studio.draft.qwen21ReferenceSize = 1024; studio.draft.streaming = StudioStreamingState()
                studio.draft.loraStrategy = "inference_time"
            }.disabled(draftControlsLocked).accessibilityIdentifier("runtimeANEQualifiedSettings")
            Text("仅生成很小的形状描述，不导出完整权重。独立进程结束后释放模型；首次编译可能更慢。清理只删除 App 程序源缓存，系统缓存保留，不等于冷启动。")
                .font(.caption).foregroundStyle(.secondary)
            Button("清理 App 程序源缓存") {
                Task {
                    do { try await store.clearRuntimeProgramCache() } catch { studio.message = error.localizedDescription }
                }
            }.disabled(resourceControlsLocked)
                .accessibilityIdentifier("runtimeANEClearCache")
        }
        if !runtimeANEAvailable {
            Text("当前设备尚未验收此实验；可关闭已有选择并继续使用 GPU。")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
    @ViewBuilder private var qwen21QuantizationControls: some View {
        let w8a8Issue = studio.draft.qwen21DiTW8A8Issue()
        HStack {
            Toggle("DiT W8A8＋离线缓存", isOn: $studio.draft.qwen21DiTW8A8)
                .disabled(draftControlsLocked || (w8a8Issue != nil && !studio.draft.qwen21DiTW8A8))
                .accessibilityIdentifier("qwenDiTW8A8")
            AccelerationOptionHelp(option: "DiT W8A8＋离线缓存",
                evidence: usesVerifiedManifestPreset && w8a8Issue == nil ? .verified : .experimental,
                effect: "首次生成约 11 GiB 磁盘缓存，后续复用。DiT 权重与激活改用 8 位，图像细节可能变化；文本编码器和 VAE 保持原精度。速度已在适用配置下实测。")
        }
        HStack {
            Toggle("SmoothQuant＋ConvRot", isOn: $studio.draft.qwen21DiTSmoothQuantConvRot)
                .disabled(draftControlsLocked || (studio.draft.qwen21DiTSmoothQuantConvRotIssue() != nil && !studio.draft.qwen21DiTSmoothQuantConvRot))
                .accessibilityIdentifier("qwenDiTSmoothQuantConvRot")
            AccelerationOptionHelp(option: "SmoothQuant＋ConvRot", evidence: .experimental,
                effect: "用独立约 11 GiB 的量化缓存。小样本比原 W8A8 更接近浮点参考，仍可能改变画面细节，也可能变慢。")
        }
        if let reason = studio.draft.qwen21DiTSmoothQuantConvRotIssue() {
            Text(reason).font(.caption).foregroundStyle(.secondary)
        }
        if let reason = w8a8Issue {
            Text(reason).font(.caption).foregroundStyle(.secondary)
        }
    }
    private var manifestPicker: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("编译分区 manifest").font(.headline)
            ForEach(manifestPresets) { preset in
                HStack {
                    Button("使用 \(preset.title)") { library.applyANEManifestPreset(preset, studio: studio, store: store) }
                        .disabled(manifestSelectionDisabled || preset.configurationIssue(studio.draft) != nil)
                        .accessibilityIdentifier("aneManifestPreset-\(preset.id)")
                    AccelerationOptionHelp(option: "本机分区预设", evidence: .verified,
                        effect: "\(preset.workload)。复用匹配的分区，生成时再核对权重校验和与输入容量。分区使用量化权重，图像细节可能与纯 GPU 不同。")
                }
                Text(preset.configurationIssue(studio.draft) ?? preset.workload)
                    .font(.caption).foregroundStyle(.secondary)
            }
            if manifestPresets.isEmpty {
                Text("当前机型与模型暂无内置预设，可使用已登记分区或从文件添加。")
                    .font(.caption).foregroundStyle(.secondary)
            }
            HStack {
                Menu("已登记分区（\(registeredManifests.count)）") {
                    ForEach(registeredManifests) { item in
                        Button {
                            selectManifest(URL(fileURLWithPath: item.path))
                        } label: {
                            Label(manifestLabel(item), systemImage: config.manifest == item.path ? "checkmark.circle.fill" : "doc")
                        }
                    }
                }
                .disabled(registeredManifests.isEmpty)
                .accessibilityIdentifier("registeredANEManifests")
                Button("从文件添加…") { choose(compiled: true) }
                    .accessibilityIdentifier("chooseANEManifest")
                if studio.draft.usesANE && !config.manifest.isEmpty {
                    Button("重新检查") { selectManifest(URL(fileURLWithPath: config.manifest)) }
                        .help("重新读取 manifest 并检查分区文件，成功后保留为当前选择。")
                        .accessibilityIdentifier("recheckANEManifest")
                }
            }.disabled(manifestSelectionDisabled)
            if registeredManifests.isEmpty {
                Text("首次从文件添加后会自动登记，以后可在这里直接选择。")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                Text("仅显示匹配当前模型权重的编译分区；选择时重新检查文件，生成时核对容量与 LoRA。")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if !config.manifest.isEmpty {
                if let item = registeredManifests.first(where: { $0.path == config.manifest }) {
                    Text("已选分区 · \(item.capacity) · \(item.partitionCount) 层")
                        .font(.caption).accessibilityIdentifier("selectedANEManifestSummary")
                }
                Text(config.manifest).font(.caption2).foregroundStyle(.secondary)
                    .lineLimit(2).truncationMode(.middle).textSelection(.enabled)
                    .help(config.manifest).accessibilityIdentifier("selectedANEManifestPath")
            }
            if let message = library.message {
                Text(message).font(.caption).foregroundStyle(.secondary)
                    .accessibilityIdentifier("aneManifestMessage")
            }
        }
    }
    private func manifestLabel(_ item: LibraryANEPartition) -> String {
        let file = URL(fileURLWithPath: item.path)
        let adapters = item.loras.isEmpty ? "基础模型" : "LoRA × \(item.loras.count)"
        return "\(item.capacity) · \(item.partitionCount) 层 · \(adapters) — \(file.deletingLastPathComponent().lastPathComponent)/\(file.lastPathComponent)"
    }
    private func selectManifest(_ url: URL) {
        guard !manifestSelectionDisabled else { return }
        library.registerANE(url, modelID: studio.draft.modelID, studio: studio, select: true)
    }
    private var seedvr2Config: NativeSeedVR2VAEConfig { studio.draft.seedvr2VAE ?? NativeSeedVR2VAEConfig() }
    private var seedvr2ResourceCheckID: String {
        "\(studio.draft.modelID)|\(studio.draft.operation)|\(seedvr2Config.spatial)|\(seedvr2Config.encoder_spatial)|\(seedvr2ResourceRevision)"
    }
    private var seedvr2Notices: [SeedVR2ResourceAdvice.Notice] {
        SeedVR2ResourceAdvice.notices(operation: studio.draft.operation, width: studio.draft.width, height: studio.draft.height,
            sourceFrames: studio.draft.activeAssets.first(where: { $0.mediaKind == "video" })?.frames,
            configuredFrames: studio.draft.frames, physicalMemory: ProcessInfo.processInfo.physicalMemory,
            options: seedvr2Config, temporaryFreeBytes: seedvr2TemporaryFreeBytes)
    }
    private func readSeedVR2ScratchSpace() async {
        guard studio.draft.modelID == "seedvr2-3b" else { seedvr2TemporaryFreeBytes = nil; return }
        let key = seedvr2ResourceCheckID
        let bytes = await Task.detached(priority: .utility) { () -> UInt64? in
            // Filesystem queries may block. Never perform this work while
            // rendering the SwiftUI body or assume a failed query means zero.
            guard let values = try? FileManager.default.attributesOfFileSystem(forPath: FileManager.default.temporaryDirectory.path),
                  let free = values[.systemFreeSize] as? NSNumber else { return nil }
            return free.uint64Value
        }.value
        guard !Task.isCancelled, key == seedvr2ResourceCheckID else { return }
        seedvr2TemporaryFreeBytes = bytes
    }
    private func updateSeedVR2(_ change: (inout NativeSeedVR2VAEConfig) -> Void) {
        var config = seedvr2Config; change(&config); studio.draft.seedvr2VAE = config; studio.save()
    }
    @ViewBuilder private var seedvr2VAEControls: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("SeedVR2 VAE / 内存").font(.headline)
            Picker("编码空间阶段", selection: Binding(get: { seedvr2Config.encoder_spatial }, set: { value in updateSeedVR2 {
                $0.encoder_spatial = value
                if value == "file_rows" && !["singleton2d", "conv3d"].contains($0.convolution) { $0.convolution = "singleton2d" }
            } })) {
                Text("完整编码（原有路径）").tag("full")
                Text("全局统计编码 head 行带（视频较慢）").tag("file_rows")
            }.disabled(store.busy).accessibilityIdentifier("seedvr2VAEEncoderSpatial")
            Picker("解码空间阶段", selection: Binding(get: { seedvr2Config.spatial }, set: { value in updateSeedVR2 {
                $0.spatial = value
                if value != "full" { $0.share_upscale_history = false }
                if value == "file_rows" && !["singleton2d", "conv3d"].contains($0.convolution) { $0.convolution = "singleton2d" }
            } })) {
                Text("完整帧（原有路径）").tag("full")
                Text("全局统计行带 / 临时历史文件（较慢）").tag("file_rows")
            }.disabled(store.busy).accessibilityIdentifier("seedvr2VAESpatial")
            if seedvr2Config.spatial == "file_rows" || seedvr2Config.encoder_spatial == "file_rows" {
                Picker("空间行带高度", selection: Binding(get: { seedvr2Config.spatial_rows }, set: { value in updateSeedVR2 { $0.spatial_rows = value } })) {
                    Text("32 行").tag(32); Text("64 行").tag(64); Text("128 行").tag(128)
                }.disabled(store.busy).accessibilityIdentifier("seedvr2VAESpatialRows")
                Text("只调度高分辨率编码 head / 解码阶段，保留全帧统计/完整 attention 与时间降采样。当前仅支持 ≤1024 画布；当前临时文件配额 \(SeedVR2ResourceAdvice.gib(seedvr2Config.spatial_disk_budget_bytes))，视频累计 I/O 会很大。卷积拆分可能改变 FP16 末位，不是硬 RAM 预算或 16 GB 可用性保证。")
                    .font(.caption).foregroundStyle(.orange)
                HStack {
                    Text(seedvr2TemporaryFreeBytes.map { "临时卷可用空间快照 \(SeedVR2ResourceAdvice.gib($0))" } ?? "临时卷空间待确认")
                        .font(.caption).foregroundStyle(.secondary)
                    Button("刷新空间") { seedvr2ResourceRevision += 1 }.disabled(store.busy)
                }
            }
            Picker("视频输入驻留", selection: Binding(get: { seedvr2Config.encoder }, set: { value in updateSeedVR2 { $0.encoder = value } })) {
                Text("整段导入（原有路径）").tag("buffered")
                Text("逐帧导入编码（减少 RGB 驻留）").tag("streaming")
            }.disabled(store.busy || studio.draft.operation != "video.upscale")
                .accessibilityIdentifier("seedvr2VAEEncoder")
            Picker("视频输出驻留", selection: Binding(get: { seedvr2Config.decoder }, set: { value in updateSeedVR2 { $0.decoder = value } })) {
                Text("整段缓存（原有路径）").tag("buffered")
                Text("逐帧导出（降低输出驻留）").tag("streaming")
            }.disabled(store.busy || studio.draft.operation != "video.upscale")
                .accessibilityIdentifier("seedvr2VAEDecoder")
            Picker("卷积工作区", selection: Binding(get: { seedvr2Config.convolution }, set: { value in updateSeedVR2 {
                $0.convolution = value
                if value != "singleton2d" { $0.share_upscale_history = false }
            } })) {
                Text("速度优先 · singleton2d").tag("singleton2d")
                if seedvr2Config.spatial == "full" && seedvr2Config.encoder_spatial == "full" {
                    Text("大卷积分块 · mixed3d（较慢）").tag("mixed3d")
                    Text("全部卷积分块 · tiled3d（更慢）").tag("tiled3d")
                }
            }.disabled(store.busy).accessibilityIdentifier("seedvr2VAEConvolution")
            Picker("因果历史缓存", selection: Binding(get: { seedvr2Config.history }, set: { value in updateSeedVR2 {
                $0.history = value
                if value != "frames" { $0.share_upscale_history = false }
            } })) {
                Text("紧凑历史 · compact（原有默认）").tag("compact")
                Text("独立帧引用 · frames（减少复制）").tag("frames")
            }.disabled(store.busy).accessibilityIdentifier("seedvr2VAEHistory")
            Toggle("共享空间上采样历史（减少帧副本）", isOn: Binding(get: { seedvr2Config.share_upscale_history }, set: { value in updateSeedVR2 {
                $0.share_upscale_history = value
                if value { $0.history = "frames" }
            } })).disabled(store.busy || seedvr2Config.spatial != "full" || seedvr2Config.convolution != "singleton2d")
                .accessibilityIdentifier("seedvr2VAEShareUpscaleHistory")
            if seedvr2Config.share_upscale_history {
                Text("仅复用已独立生成的空间上采样单帧，保留原有时间阶段和 FP16 数值。需要 frames + singleton2d + 完整解码；图像不保留无用历史。减少副本不等于整段峰值同比下降，也不是硬内存预算。")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Picker("临时分配器缓存", selection: Binding(get: { seedvr2Config.allocator_cache_bytes }, set: { value in updateSeedVR2 { $0.allocator_cache_bytes = value } })) {
                Text("4 GiB（速度优先）").tag(UInt64(4) << 30)
                Text("1 GiB（减少缓存）").tag(UInt64(1) << 30)
                Text("不保留空闲缓存（较慢）").tag(UInt64(0))
            }.disabled(store.busy).accessibilityIdentifier("seedvr2VAECache")
            Text("逐帧导入按原有 5/4 帧分段编码；分块仅限制卷积工作区，不是整套 VAE 的空间 tiling，也不是硬内存上限。输入/输出流式仍保留完整条件/DiT latent；当前源视频上限仍为 121 帧。")
                .font(.caption).foregroundStyle(.secondary)
            ForEach(seedvr2Notices) { notice in
                Text(notice.message).font(.caption).foregroundStyle(.orange)
                    .accessibilityIdentifier("seedvr2Advice-\(notice.id)")
            }
            if !seedvr2Notices.isEmpty || studio.draft.frames >= 65 || ProcessInfo.processInfo.physicalMemory <= (UInt64(32) << 30) {
                Button("应用省内存建议") {
                    studio.applySeedVR2MemoryAdvice()
                }.disabled(store.busy).accessibilityIdentifier("seedvr2ApplyMemoryAdvice")
            }
        }
    }
    private func readZImageBucket() async {
        zImageBucket = nil
        guard studio.draft.modelID == "z-image-turbo", !config.manifest.isEmpty else { return }
        let path = config.manifest
        // File access may wait for macOS permissions; never do it during rendering.
        let bucket = await Task.detached(priority: .utility) { () -> Int? in
            guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
                  let manifest = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  let shape = manifest["shape"] as? [String: Any],
                  let buckets = shape["buckets"] as? [Int], !buckets.isEmpty else { return nil }
            return buckets.max()
        }.value
        guard !Task.isCancelled else { return }
        zImageBucket = bucket
    }
    private func discover() async {
        guard config.policy == "auto", !studio.draft.usesRuntimeANE else { return }
        let query = discoveryID
        guard supportsAutomaticGPUANE else {
            discoveryMessage = supportsGPUANE
                ? "当前模型的 GPU + ANE 仍为显式实验配置；自动模式不会启用。"
                : "当前模型使用稳定 GPU 路径。"
            return
        }
        guard let requiredRows = automaticBucket else {
            discoveryMessage = "当前操作、尺寸、步数或驻留模式没有实测混合案例，自动模式使用 GPU。"
            return
        }
        let path = studio.draft.modelPath, preferred = config.manifest
        let minimumRows = (studio.draft.width / 16) * (studio.draft.height / 16) + 1
        let selectedCache = config.coreMLCache.map { URL(fileURLWithPath: $0) }
        let modelID = studio.draft.modelID
        let loras = studio.draft.activeLoRAs
        let result = await Task.detached {
            AccelerationDiscovery.find(modelPath: path, preferred: preferred,
                                       cache: selectedCache, minimumRows: minimumRows,
                                       requiredRows: requiredRows,
                                       enforceAutomaticPolicy: true,
                                       modelID: modelID, loras: loras)
        }.value
        guard !Task.isCancelled, query == discoveryID else { return }
        if let result {
            discoveryMessage = "已发现本机可用分区 · \(result.rows) token · ANE MLP \(result.aneMLPEnd - result.aneMLPStart)/\(result.mlpWidth)；生成时按实际输入复核。"
            update { $0.manifest = result.manifest; $0.sourceManifest = result.source }
        } else { discoveryMessage = "未发现匹配当前权重的完整编译分区，自动模式使用 GPU。可先预编译或指定本地分区。" }
    }
    private func choose(compiled: Bool) {
        guard !manifestSelectionDisabled else { return }
        let panel = NSOpenPanel(); panel.allowedContentTypes = [.json]
        let currentPath = compiled ? config.manifest : config.sourceManifest
        let rememberedPath = currentPath.isEmpty ? registeredManifests.first?.path ?? "" : currentPath
        if !rememberedPath.isEmpty {
            panel.directoryURL = URL(fileURLWithPath: rememberedPath).deletingLastPathComponent()
        }
        panel.message = compiled ? "选择引用 .mlmodelc 的分区 manifest" : "选择引用 .mlpackage 的源分区 manifest"
        if panel.runModal() == .OK, let url = panel.url {
            if studio.draft.modelID == "seedvr2-3b" {
                // SeedVR2 uses its exact original-FP16 prefix-bank ABI, not
                // the generic quantized library manifest schema. Native plan
                // and load perform the qualified-manifest/tree checks.
                update { $0.manifest = url.path; $0.sourceManifest = ""; $0.policy = "gpu_ane" }
                studio.message = nil; studio.save()
            } else {
                library.registerANE(url, modelID: studio.draft.modelID, studio: studio, select: true)
            }
        }
    }
    private func prepare(warmup: Bool) {
        guard !store.externalServiceActive else { studio.message = "请先停止本地 API。"; return }
        let snapshot = studio.draft
        studio.message = nil
        Task { do {
            let resolved = try await store.resolveAcceleration(snapshot)
            studio.rememberAcceleration(resolved, from: snapshot)
            if resolved.usesRuntimeANE { studio.message = "实验描述已准备，生成时由独立进程加载并显示实际路线。"; return }
            let output = store.directory.appendingPathComponent("unused-warmup.png")
            let request = try await Task.detached { try resolved.request(output: output) }.value
            try await store.prepare(modelURL: URL(fileURLWithPath: resolved.modelPath), request: request, warmup: warmup)
        } catch { studio.message = error is CancellationError ? "准备已取消" : error.localizedDescription } }
    }
}

struct ModelLoadingSettings<Supplemental: View>: View {
    @ObservedObject var studio: StudioState
    let locked: Bool
    @ViewBuilder let supplemental: () -> Supplemental

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            streamingControls
            supplemental()
            loadingControls
        }
    }

    @ViewBuilder private func loadingPicker<Selection: Hashable, Options: View>(
        _ title: String, selection: Binding<Selection>, identifier: String, @ViewBuilder options: () -> Options
    ) -> some View {
        let picker = Picker(title, selection: selection, content: options)
            .accessibilityIdentifier(identifier)
        if studio.draft.usesImageAccelerationSettings {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(title).accessibilityHidden(true)
                picker.labelsHidden().fixedSize(horizontal: true, vertical: false)
            }
        } else {
            picker
        }
    }

    @ViewBuilder private var streamingControls: some View {
        if let issue = studio.selectedStreamingTargetIssue, !studio.streamingOptionsLoading {
            Text(issue).font(.caption2).foregroundStyle(.orange)
            Button("关闭校准档位") { studio.setStreamingSelection(.off) }
                .disabled(locked)
                .accessibilityIdentifier("disableUnavailableStreamingTarget")
        }
        if studio.draft.publicStreamingModel && studio.hasPublicStreamingPresets {
            loadingPicker(studio.draft.modelID == "ltx-2.5-distilled" ? "校准内存预设（可选）" : "流式内存档位", selection: Binding(
                get: { studio.draft.streaming.selection },
                set: { studio.setStreamingSelection($0) }), identifier: "publicStreamingSelection") {
                ForEach(StudioStreamingSelection.allCases) { value in
                    let option = studio.streamingOption(for: value)
                    let unavailable = value != .off && option?.status != "available"
                    Text(value.label + (option?.status == "candidate" ? "（待验证）" : unavailable ? "（不可用）" : option?.release_channel == "public-calibrated" ? "（已校准）" : ""))
                        .tag(value)
                        .disabled(unavailable)
                }
            }
            .disabled(locked ||
                      (studio.draft.modelID == "ltx-2.5-distilled" && studio.draft.operation == "video.keyframes"))
            if studio.draft.modelID == "ltx-2.5-distilled", studio.draft.operation == "video.keyframes" {
                Text("首尾帧使用下方的 GPU 加载方式，暂不支持校准内存档位。")
                    .font(.caption2).foregroundStyle(.secondary)
            } else if studio.streamingOptionsLoading {
                Text("正在检查当前模型与本机物理内存的可用档位…")
                    .font(.caption2).foregroundStyle(.secondary)
            } else if studio.draft.streaming.selection != .off,
                      let option = studio.streamingOption(for: studio.draft.streaming.selection) {
                let selection = studio.draft.streaming.selection
                let detail = option.status == "available"
                    ? "已校验本地模型，生成前会再次确认。"
                    : option.status == "candidate"
                        ? "请先选择本地模型，完成档位验证。"
                        : "当前模型或任务尚无匹配的已验证档位。"
                Text("\(selection.label)：\(detail)")
                    .font(.caption2)
                    .foregroundStyle(option.status == "available" ? .green : .orange)
                if studio.draft.modelID == "z-image-turbo", option.status != "available" {
                    Button("恢复常驻加载，保留当前设置") { studio.useZImageResidentLoading() }
                        .disabled(locked)
                        .accessibilityIdentifier("recoverUnavailableStreamingTarget")
                }
                if option.release_channel == "public-calibrated" {
                    Text("此档位已针对匹配的模型、设备和任务校准内存用量；预算不是内存硬上限，也不保证没有交换或一定更快。")
                        .font(.caption2).foregroundStyle(.secondary)
                }
            } else if studio.draft.streaming.selection == .off {
                let recommendation = studio.recommendedStreamingSelection
                if studio.draft.modelID == "ltx-2.5-distilled", studio.draft.residency == "streamed" {
                    Text("分块流式加载已开启；这里的关闭仅指未选择额外的校准预设。")
                        .font(.caption2).foregroundStyle(.secondary)
                } else if studio.draft.modelID == "z-image-turbo", studio.draft.residency == "streamed" {
                    Text("当前使用下方的实验流式设置；未启用校准档位。")
                        .font(.caption2).foregroundStyle(.secondary)
                } else if recommendation != .off {
                    Text("当前可用档位：\(recommendation.label)；未选择档位时使用下方加载方式。")
                        .font(.caption2).foregroundStyle(.secondary)
                } else {
                    Text(studio.streamingOptions?.targets.contains(where: { $0.status == "candidate" }) == true
                         ? "已有候选档位，请先选择本地模型完成验证。"
                         : "暂无经过验证的流式档位，使用下方加载方式。")
                        .font(.caption2).foregroundStyle(.secondary)
                }
            }
            if let error = studio.streamingOptionsError {
                Text(error).font(.caption2).foregroundStyle(.orange)
            }
        } else if studio.draft.publicStreamingModel, studio.draft.streaming.selection == .off {
            Text("当前版本暂无公共校准内存档位。请使用下方的模型加载设置。")
                .font(.caption2).foregroundStyle(.secondary)
        }
    }

    @ViewBuilder private var loadingControls: some View {
        if studio.draft.modelID == "z-image-turbo", let profile = StudioLocalStreamingProfile.bundled {
            Button("应用本机实验流式配置（512×512 · 9 步）") {
                studio.applyLocalStreamingProfile(profile)
            }
            .disabled(locked || profile.conflict(draft: studio.draft) != nil)
            .accessibilityIdentifier("localExperimentalStreamingProfile")
            Text(profile.conflict(draft: studio.draft)
                 ?? "仅本机实验：M4 Pro / 48 GiB、BF16、纯 GPU、无 LoRA。采样预算 10 GiB，不是应用内存上限；尚未通过正式容量认证。")
                .font(.caption2).foregroundStyle(.secondary)
        }
        if studio.draft.modelID == "z-image-turbo", studio.draft.zImageRequiresResident, !studio.draft.usesPublicStreaming {
            LabeledContent("模型加载方式", value: "常驻")
            Text("此权重版本使用常驻加载。Comfy BF16 和 INT8 ConvRot 权重支持 GPU 流式加载。")
                .font(.caption2).foregroundStyle(.secondary)
        } else if studio.draft.modelID == "z-image-turbo" && !studio.draft.usesPublicStreaming {
            loadingPicker("模型加载方式", selection: Binding(get: { studio.draft.residency }, set: { value in
                studio.setZImageResidency(value)
            }), identifier: "zImageResidency") {
                Text("常驻").tag("resident")
                Text("流式加载（实验）").tag("streamed")
            }.disabled(locked)
            if studio.draft.residency == "streamed" {
                loadingPicker("采样内存预算", selection: $studio.draft.zImageStreamingBudgetGiB, identifier: "zImageStreamingBudget") {
                    ForEach(studio.draft.zImageStreamingBudgets(), id: \.self) { budget in
                        Text(budget == 0 ? "自动" : "\(budget) GiB").tag(budget)
                    }
                }.disabled(locked)
                Text(AccelerationDiscovery.optimizationEnabled("z_image_suffix_streaming")
                     ? "支持 Comfy BF16 / INT8 ConvRot，不支持 LoRA。本机已启用 M5 ANE 流式优化：只加载 GPU 负责的 MLP 权重，首次准备需要整理权重。预算不包含 ANE，也不是整个应用的内存硬上限。"
                     : "支持 Comfy BF16 / INT8 ConvRot、纯 GPU、不使用 LoRA。提前读取下一层以降低内存占用；速度取决于磁盘。预算用于采样阶段规划，并非整个应用的内存硬上限。")
                    .font(.caption2).foregroundStyle(.secondary)
                if studio.draft.zImageVariant?.id == "int8-convrot" {
                    Text("INT8 权重能全部放入预算时会自动保留，避免重复读取。")
                        .font(.caption2).foregroundStyle(.secondary)
                }
            }
        } else if studio.draft.hasQwen21TurboCheckpoint && studio.draft.operation == "image.edit" {
            loadingPicker("模型加载方式", selection: Binding(get: { studio.draft.residency }, set: {
                studio.setQwen21TurboEditResidency($0)
            }), identifier: "qwenTurboEditResidency") {
                Text("分阶段释放").tag("component_staged")
                Text("常驻").tag("resident")
                if studio.draft.hasQwen21ConvrotStreamingSources || studio.draft.residency == "streamed" {
                    Text("流式加载").tag("streamed")
                        .disabled(!studio.draft.activeLoRAs.isEmpty && !studio.draft.supportsQwen21StreamedEditLoRA)
                }
            }.disabled(locked)
            if studio.draft.residency == "streamed" {
                Qwen21WeightCacheView(studio: studio, locked: locked)
                Text(studio.draft.sharedQwen21CanvasHint(limit: StudioDraft.qwen21StreamedReferenceCanvasPixels))
                    .font(.caption2).foregroundStyle(.secondary)
            }
        } else if studio.draft.supportsQwen21ConvrotStreaming {
            loadingPicker("模型加载方式", selection: $studio.draft.residency, identifier: "qwenConvrotResidency") {
                Text("流式加载").tag("streamed")
                Text("常驻").tag("resident")
            }.disabled(locked)
            if studio.draft.residency == "streamed" {
                Qwen21WeightCacheView(studio: studio, locked: locked)
                let maxSide = studio.draft.qwen21ConvrotStreamingMaxSide
                Text("按层读取编码器和 DiT，当前设置支持最大 \(maxSide)×\(maxSide) 的文生图。M5 及更新芯片在 macOS 26.4 或更新版本使用 W8A8。")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        } else if studio.draft.modelID == "z-image-turbo-gguf" {
            LabeledContent("模型加载方式", value: "常驻")
                .font(.caption)
        } else if studio.draft.modelID == "ltx-2.5-distilled" && !studio.draft.usesPublicStreaming {
            Picker("模型加载", selection: Binding(get: { studio.draft.residency }, set: { studio.setLTXResidency($0) })) {
                Text("分块流式 · \(studio.draft.ltxStreamingBudgetGiB()) GiB（默认）").tag("streamed")
                Text("常驻").tag("resident")
                Text("分阶段释放").tag("component_staged")
            }.disabled(locked).accessibilityIdentifier("ltxResidency")
            if studio.draft.residency == "streamed" {
                Text("按预算保留部分权重并预取后续块。采样预算之外，文本编码、VAE 和系统也需要内存。任务使用独立进程，结束或取消后释放资源。")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        } else if studio.draft.modelID == "seedvr2-3b" {
            Picker("模型加载方式", selection: $studio.draft.residency) {
                Text("常驻（速度优先）").tag("resident")
                Text("分阶段（降低活跃内存）").tag("component_staged")
            }.disabled(locked).accessibilityIdentifier("seedvr2Residency")
            if studio.draft.residency == "component_staged" {
                Text("VAE 阶段释放 DiT，采样时重新加载；会增加加载耗时。峰值以实际任务报告为准，并非应用或系统的内存硬上限。")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        } else if !studio.draft.usesPublicStreaming {
            loadingPicker("模型加载方式", selection: $studio.draft.residency, identifier: "imageModelResidency") {
                Text("保留图像权重").tag("resident")
                Text("分阶段释放").tag("component_staged")
                if studio.draft.isFlux { Text("分块流式加载").tag("streamed") }
            }.disabled(locked)
            if studio.draft.isFlux && studio.draft.residency == "streamed" {
                Text("逐块读取 BF16 权重。支持纯 GPU 文生图、单图修改和参考编辑。画幅和参考图会增加内存用量。")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        }
    }
}

struct ModelAccelerationProfileControls: View {
    @ObservedObject var studio: StudioState
    let locked: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if !studio.draft.usesQwen21InstalledRecipe {
                Button(studio.draft.profilePath.isEmpty ? "选择设备配置…" : "更换设备配置…", action: chooseProfile)
            }
            if !studio.draft.profilePath.isEmpty {
                Text(URL(fileURLWithPath: studio.draft.profilePath).lastPathComponent)
                    .font(.caption2).foregroundStyle(.secondary)
                Button("恢复默认 GPU") { studio.setANEEnabled(false) }
            }
        }.disabled(locked)
    }

    private func chooseProfile() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        studio.draft.profilePath = url.path
        var acceleration = studio.draft.acceleration ?? StudioAcceleration()
        acceleration.policy = "profile"
        studio.draft.acceleration = acceleration
    }
}
