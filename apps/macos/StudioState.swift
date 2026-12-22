import AppKit
import Combine
import ImageIO
import UniformTypeIdentifiers
import AVFoundation

enum Qwen21LowMemoryANEHardware {
    private struct Hardware: Decodable {
        let gpu: String
        let physical_memory_bytes: UInt64
    }

    static func isEligible(systemJSON: String = NativeEngine.system()) -> Bool {
        guard let hardware = try? JSONDecoder().decode(Hardware.self, from: Data(systemJSON.utf8)) else {
            return false
        }
        return hardware.gpu == "Apple M5 Pro" && hardware.physical_memory_bytes == 24 << 30
    }
}

/// A local convenience preset, separate from the calibrated native catalog.
struct StudioLocalStreamingProfile: Decodable {
    let schemaVersion: Int
    let experimental: Bool
    let memoryGuarantee: Bool
    let gpu: String
    let physicalMemoryBytes: UInt64
    let width: Int
    let height: Int
    let steps: Int
    let samplingBudgetGiB: Int

    static func load(from url: URL) throws -> Self {
        let profile = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        guard profile.schemaVersion == 1, profile.experimental, !profile.memoryGuarantee,
              profile.gpu == "Apple M4 Pro", profile.physicalMemoryBytes == 48 << 30,
              profile.width == 512, profile.height == 512, profile.steps == 9,
              profile.samplingBudgetGiB == 10 else {
            throw NativeFailure(message: "本机实验流式配置与已检查的参数不符。")
        }
        return profile
    }
    static let bundled: Self? = Bundle.main.url(forResource: "local-streaming-profile", withExtension: "json")
        .flatMap { try? load(from: $0) }

    func conflict(draft: StudioDraft, systemJSON: String = NativeEngine.system()) -> String? {
        let hardware = (try? JSONSerialization.jsonObject(with: Data(systemJSON.utf8))) as? [String: Any]
        guard hardware?["gpu"] as? String == gpu,
              (hardware?["physical_memory_bytes"] as? NSNumber)?.uint64Value == physicalMemoryBytes else {
            return "此本机实验配置仅适用于 Apple M4 Pro、48 GiB 内存。"
        }
        guard draft.modelID == "z-image-turbo", draft.zImageVariant?.id == "bf16",
              draft.operation == "image.generate" else {
            return "请先选择 Z-Image Turbo 的 BF16 模型和文生图。"
        }
        guard draft.profilePath.isEmpty, (draft.acceleration?.policy ?? "gpu") == "gpu",
              draft.activeLoRAs.isEmpty else {
            return "请先选择纯 GPU 并关闭 LoRA，再应用本机实验配置。"
        }
        return nil
    }
}

struct StudioModel: Decodable, Identifiable {
    let id: String
    let name: String
    let executor: Bool
    let output: String
    let operations: [String]
    let default_steps: Int
    let default_frames: Int
    let default_width: Int
    let default_height: Int
    var default_fps: Int? = nil
    var default_audio: Bool? = nil
    var audio_output: Bool? = nil
    var default_residency: String? = nil
    var executor_operations: [String]? = nil
    var inputs: [String]? = nil
    var max_images: Int? = nil
    var supports_lora: Bool? = nil
    var runtime_lora: Bool? = nil
    var supports_gpu_ane: Bool? = nil
    var lora_mode: String? = nil
    var lora_strategies: [String]? = nil
    var default_lora_strategy: String? = nil
    var isExperimental: Bool { name.hasSuffix(" (experimental)") }
    var displayName: String { isExperimental ? String(name.dropLast(" (experimental)".count)) : name }
    var isVideo: Bool { output == "video" }
    // Legacy H3 exposes audio through its executable default; newer modules
    // also report audio_output independently from upstream candidate support.
    var canGenerateAudio: Bool { executor && isVideo && (audio_output == true || default_audio == true) }
    var availableOperations: [String] { executor ? (executor_operations ?? operations) : [] }
    var acceptsImageInputs: Bool {
        inputs?.contains("image") != false && (max_images ?? 8) > 0 &&
        availableOperations.contains { $0 != "image.generate" && $0 != "video.generate" }
    }
    func matchesLibrarySearch(_ query: String, path: String) -> Bool {
        let words = query.split(whereSeparator: { $0.isWhitespace })
        let fields = ([name, id, output, path, isVideo ? "视频 video" : "图像 image",
                       acceptsImageInputs ? "图片输入 image input" : "文字输入 text input"] + availableOperations).joined(separator: " ")
        return words.allSatisfy { fields.localizedCaseInsensitiveContains(String($0)) }
    }
    func supports(_ operation: String) -> Bool {
        executor && (executor_operations ?? operations).contains(operation)
    }
    static func catalog() -> [StudioModel] {
        struct Registry: Decodable { var models: [StudioModel] }
        return (try? JSONDecoder().decode(Registry.self, from: Data(NativeEngine.models().utf8)).models) ?? []
    }
}

struct StudioLoRA: Codable, Sendable, Identifiable, Equatable {
    var id = UUID()
    var path: String
    var strength: Double = 1.0
    var role: String = "transformer"
    var enabled: Bool = true
    var registration: LibraryLoRA?
    init(id: UUID = UUID(), path: String, strength: Double = 1.0, role: String = "transformer",
         enabled: Bool = true, registration: LibraryLoRA? = nil) {
        self.id = id; self.path = path; self.strength = strength; self.role = role; self.enabled = enabled
        self.registration = registration
    }
    private enum CodingKeys: String, CodingKey { case id, path, strength, role, enabled, registration }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decodeIfPresent(UUID.self, forKey: .id) ?? UUID()
        path = try c.decode(String.self, forKey: .path)
        strength = try c.decodeIfPresent(Double.self, forKey: .strength) ?? 1.0
        role = try c.decodeIfPresent(String.self, forKey: .role) ?? "transformer"
        enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? true
        registration = try c.decodeIfPresent(LibraryLoRA.self, forKey: .registration)
    }
}

struct StudioAssetOriginal: Codable, Equatable, Sendable {
    var path: String
    var name: String
    var width: Int
    var height: Int
}
struct StudioAsset: Codable, Identifiable, Equatable, Sendable {
    var id = UUID()
    var path: String
    var name: String
    var width: Int
    var height: Int
    var kind: String? = nil
    var frames: Int? = nil
    var fps: Int? = nil
    var mediaKind: String { kind ?? "image" }
    // Optional fields preserve compatibility with existing drafts. An old
    // asset's current file becomes its original baseline on first preparation.
    var original: StudioAssetOriginal? = nil
    var preparation: ReferenceImagePreparation? = nil
    var originalImage: StudioAssetOriginal {
        original ?? StudioAssetOriginal(path: path, name: name, width: width, height: height)
    }
    var hasDerivative: Bool { path != originalImage.path }
}

/// Product-facing streaming choices.  The native runtime owns the layout
/// (blocks, slots, retention and I/O); the App only sends a memory target.
enum StudioStreamingSelection: String, Codable, Sendable, CaseIterable, Identifiable {
    case off
    case tier8
    case tier10
    case tier12
    case tier16
    case tier20

    var id: String { rawValue }
    var targetBytes: UInt64? {
        switch self {
        case .off: return nil
        case .tier8: return 8 << 30
        case .tier10: return 10 << 30
        case .tier12: return 12 << 30
        case .tier16: return 16 << 30
        case .tier20: return 20 << 30
        }
    }
    var gib: Int? {
        switch self {
        case .off: return nil
        case .tier8: return 8
        case .tier10: return 10
        case .tier12: return 12
        case .tier16: return 16
        case .tier20: return 20
        }
    }
    var label: String { gib.map { "\($0) GiB" } ?? "不使用档位（默认）" }
    static func from(targetBytes: UInt64) -> Self? {
        allCases.first { $0.targetBytes == targetBytes }
    }
}

struct StudioStreamingState: Codable, Sendable, Equatable {
    var selection: StudioStreamingSelection = .off
    var catalogRevision: String?
    var requestDigest: String?
    var status: String = "unknown"
    var userSelected = false

    private enum CodingKeys: String, CodingKey {
        case selection, catalogRevision, requestDigest, status, userSelected
    }
    init() {}
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        selection = try c.decodeIfPresent(StudioStreamingSelection.self,
                                          forKey: .selection) ?? .off
        catalogRevision = try c.decodeIfPresent(String.self,
                                                forKey: .catalogRevision)
        requestDigest = try c.decodeIfPresent(String.self,
                                              forKey: .requestDigest)
        status = try c.decodeIfPresent(String.self, forKey: .status) ?? "unknown"
        userSelected = try c.decodeIfPresent(Bool.self,
                                             forKey: .userSelected) ?? false
    }
}

struct StudioAcceleration: Codable, Equatable, Sendable {
    var policy = "gpu"
    var automaticVersion: Int? = 1
    var manifest = ""
    var sourceManifest = ""
    var knownManifests: [String]?
    var compileGPU: Bool?
    // Legacy persisted key: optional GPU fast preset, independent of manifest precision.
    var qwen21W8A8: Bool?
    var coreMLStorage: String?
    var coreMLCache: String?
    var exportPython: String?
    var exportPythonPath: String?
    var exportProfile: String?
    var runtimeAneProfileID: String?
    var runtimeDescriptor: String?
}
enum Qwen21DiTCacheMode: String, CaseIterable, Identifiable, Codable {
    case off, conservative, balanced, fast
    var id: String { rawValue }
    var title: String {
        switch self {
        case .off: return "关闭（默认）"
        case .conservative: return "保守"
        case .balanced: return "均衡"
        case .fast: return "快速"
        }
    }
    var detail: String {
        switch self {
        case .off: return "每一步完整计算，不复用近似中间层。"
        case .conservative: return "阈值 0.15，最多连续复用 1 步。"
        case .balanced: return "阈值 0.25，最多连续复用 2 步。"
        case .fast: return "阈值 0.25，最多连续复用 4 步；细节变化风险更高。"
        }
    }
}

struct QwenEditOptimization: Codable, Equatable {
    var ditCache = "off"
    var referenceSize = 1024
    var referencePixelBudget: Int?
    var editResidency: String?
    var weightCacheMiB = 0
    var unavailable: [String] = []

    init() {}

    init(draft: StudioDraft) {
        ditCache = Qwen21DiTCacheMode(rawValue: draft.qwen21DiTCache)?.rawValue ?? "off"
        referenceSize = draft.qwen21ReferenceSize == 512 ? 512 : 1024
        if draft.hasQwen21TurboCheckpoint && draft.operation == "image.edit" {
            referencePixelBudget = draft.qwen21ReferencePixelBudget
            editResidency = draft.residency
        }
        weightCacheMiB = Int((try? draft.qwen21WeightCacheBytes()) ?? 0) >> 20
        if draft.usesANE {
            unavailable.append("ANE 编译分区和 Runtime ANE 需要匹配任务路线，人物工作室的 Qwen 编辑使用 GPU。")
        }
        if !draft.profilePath.isEmpty || draft.acceleration?.policy == "profile" {
            unavailable.append("设备配置可能指定固定画幅或采样方式，工作台按任务和所选权重安排执行。")
        }
        if draft.qwen21DiTW8A8 || draft.qwen21DiTSmoothQuantConvRot || draft.acceleration?.qwen21W8A8 == true {
            unavailable.append("图片编辑的 DiT 量化实验需要特定文生图或 ANE 路线，当前工作台 GPU 编辑不支持。")
        }
        if draft.residency == "streamed" || draft.streaming.selection != .off {
            unavailable.append("创作页的模型加载档位仅用于该页；工作台按权重与 LoRA 选择加载方式。")
        }
        if draft.promptEnhance {
            unavailable.append("工作台已按参考图角色编排提示词，图片编辑的提示词增强不参与。")
        }
        if draft.tinyVAEEncoder == "tiny" || draft.tinyPreview {
            unavailable.append("工作台使用原始 VAE 编码参考图，在有 Tiny VAE 权重时用它解码成图。逐步预览在创作页使用。")
        }
    }

    mutating func recordChanges(from old: Self, to current: Self) {
        if old.ditCache != current.ditCache { ditCache = current.ditCache }
        if old.referenceSize != current.referenceSize { referenceSize = current.referenceSize }
        if old.referencePixelBudget != current.referencePixelBudget { referencePixelBudget = current.referencePixelBudget }
        if old.editResidency != current.editResidency { editResidency = current.editResidency }
        if old.weightCacheMiB != current.weightCacheMiB { weightCacheMiB = current.weightCacheMiB }
        if old.unavailable != current.unavailable { unavailable = current.unavailable }
    }
}

enum StudioKeyframeRole: String, CaseIterable {
    case first, last
    var title: String { self == .first ? "首帧" : "尾帧" }
}

struct StudioDraft: Codable, Sendable {
    static let ltxSteps = 11
    static let ltxFPS = 24
    static func prefersCompactStarter(physicalMemory: UInt64) -> Bool { physicalMemory < (16 << 30) }
    static func compactStarterSide(physicalMemory: UInt64) -> Int { physicalMemory < (12 << 30) ? 384 : 512 }

    var modelID = "flux2-klein-4b"
    var modelPaths: [String: String] = [:]
    var operation = "image.generate"
    var prompt = "日落时分的山间湖泊，暖金色的光线落在山脊上，宁静的水面，电影感构图。"
    var width = 512
    var height = 512
    var steps = 4
    var frames = 1
    var fps = 24
    var audio = false
    var ltxBackend = "auto"
    var ltxVideoVAE = "conv"
    var ltxPrunaVAEPath = ""
    var ltxFastAV = true
    var ltxVideoAttentionBatch = false
    var ltxAccelerationMode = "quality"
    var ltxStreamingDefaultVersion = 1
    var seedText = "42"
    var randomSeed = false
    var strength = 0.75
    var dynamicText = true
    // Public add-on selector.  Legacy residency/budget fields below remain
    // Codable for old drafts and private/experimental routes.
    var streaming = StudioStreamingState()
    var upscaleAfterGeneration = false
    var upscaleModelPath = ""
    var upscaleCompute = UpscaleCompute.gpu
    var upscaleVariant = UpscaleVariant.x4plus
    var upscaleModelPaths: [String: String] = [:]
    var upscaleAutoPreload = true
    var promptEnhance = false
    var promptEnhanceEditExperimental = false
    var promptEnhancerPath = ""
    var qwen21DiTCache = "off"
    var qwen21WeightCacheBudget = "minimum"
    var qwen21WeightCacheCustomMiB = 3072
    var qwen21DiTW8A8 = false
    var qwen21DiTSmoothQuantConvRot = false
    // Editing preference; text-to-image always requests standard encoding.
    var qwen21ReferenceSize = 1024
    // Optional approximate encoding for authored Turbo edit requests.
    var qwen21ReferencePixelBudget: Int?
    var tinyVAEPaths: [String: String] = [:]
    var tinyVAEEncoder = "original"
    private var tinyVAEDecoderOverride: String?
    private var tinyPreviewOverride: Bool?
    var tinyVAEDecoder: String {
        get { tinyVAEDecoderOverride ?? (usesDefaultTinyVAE ? "tiny" : "original") }
        set { tinyVAEDecoderOverride = newValue }
    }
    var tinyPreview: Bool {
        get { tinyPreviewOverride ?? usesDefaultTinyVAE }
        set { tinyPreviewOverride = newValue }
    }
    var tinyPreviewInterval = 2
    var residency = "resident"
    var seedvr2VAE: NativeSeedVR2VAEConfig?
    var zImageStreamingBudgetGiB = 0
    var profilePath = ""
    var acceleration: StudioAcceleration?
    var loraStrategy = "auto"
    var assets: [StudioAsset] = []
    var loras: [StudioLoRA] = []
    var modelLoRAs: [String: [StudioLoRA]] = [:]
    var initImageID: UUID?
    var lastImageID: UUID?
    var keyframeBindingsVersion = 1
    init() {}
    private enum CodingKeys: String, CodingKey {
        case modelID, modelPaths, operation, prompt, width, height, steps, frames, fps, audio, ltxBackend, ltxFastAV, ltxVideoAttentionBatch, ltxAccelerationMode
        case ltxVideoVAE, ltxPrunaVAEPath, ltxStreamingDefaultVersion
        case seedText, randomSeed, strength, dynamicText, streaming, promptEnhance, promptEnhanceEditExperimental, promptEnhancerPath, residency, zImageStreamingBudgetGiB, profilePath, acceleration
        case assets, loras, initImageID, lastImageID, keyframeBindingsVersion, loraStrategy, modelLoRAs, seedvr2VAE, upscaleAfterGeneration, upscaleModelPath, upscaleCompute, upscaleVariant, upscaleModelPaths, upscaleAutoPreload
        case qwen21DiTCache, qwen21DiTW8A8, qwen21DiTSmoothQuantConvRot, qwen21ReferenceSize, qwen21ReferencePixelBudget
        case qwen21WeightCacheBudget, qwen21WeightCacheCustomMiB
        case tinyVAEPaths, tinyVAEEncoder, tinyPreviewInterval
        case tinyVAEDecoderOverride = "tinyVAEDecoder", tinyPreviewOverride = "tinyPreview"
    }
    init(from decoder: Decoder) throws {
        self.init()
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelID = try c.decodeIfPresent(String.self, forKey: .modelID) ?? modelID
        modelPaths = try c.decodeIfPresent([String: String].self, forKey: .modelPaths) ?? modelPaths
        operation = try c.decodeIfPresent(String.self, forKey: .operation) ?? operation
        prompt = try c.decodeIfPresent(String.self, forKey: .prompt) ?? prompt
        width = try c.decodeIfPresent(Int.self, forKey: .width) ?? width
        height = try c.decodeIfPresent(Int.self, forKey: .height) ?? height
        steps = try c.decodeIfPresent(Int.self, forKey: .steps) ?? steps
        frames = try c.decodeIfPresent(Int.self, forKey: .frames) ?? frames
        fps = try c.decodeIfPresent(Int.self, forKey: .fps) ?? fps
        audio = try c.decodeIfPresent(Bool.self, forKey: .audio) ?? audio
        ltxBackend = try c.decodeIfPresent(String.self, forKey: .ltxBackend) ?? ltxBackend
        ltxVideoVAE = try c.decodeIfPresent(String.self, forKey: .ltxVideoVAE) ?? "conv"
        ltxPrunaVAEPath = try c.decodeIfPresent(String.self, forKey: .ltxPrunaVAEPath) ?? ""
        ltxFastAV = try c.decodeIfPresent(Bool.self, forKey: .ltxFastAV) ?? ltxFastAV
        ltxVideoAttentionBatch = try c.decodeIfPresent(
            Bool.self, forKey: .ltxVideoAttentionBatch) ?? ltxVideoAttentionBatch
        ltxAccelerationMode = try c.decodeIfPresent(
            String.self, forKey: .ltxAccelerationMode) ?? ltxAccelerationMode
        seedText = try c.decodeIfPresent(String.self, forKey: .seedText) ?? seedText
        randomSeed = try c.decodeIfPresent(Bool.self, forKey: .randomSeed) ?? randomSeed
        strength = try c.decodeIfPresent(Double.self, forKey: .strength) ?? strength
        dynamicText = try c.decodeIfPresent(Bool.self, forKey: .dynamicText) ?? dynamicText
        if let value = try c.decodeIfPresent(StudioStreamingState.self, forKey: .streaming) {
            streaming = value
        }
        upscaleAfterGeneration = try c.decodeIfPresent(Bool.self, forKey: .upscaleAfterGeneration) ?? false
        upscaleModelPath = try c.decodeIfPresent(String.self, forKey: .upscaleModelPath) ?? ""
        upscaleCompute = try c.decodeIfPresent(UpscaleCompute.self, forKey: .upscaleCompute) ?? .gpu
        upscaleVariant = try c.decodeIfPresent(UpscaleVariant.self, forKey: .upscaleVariant) ?? .x4plus
        upscaleModelPaths = try c.decodeIfPresent([String: String].self, forKey: .upscaleModelPaths) ?? [:]
        upscaleAutoPreload = try c.decodeIfPresent(Bool.self, forKey: .upscaleAutoPreload) ?? true
        promptEnhance = try c.decodeIfPresent(Bool.self, forKey: .promptEnhance) ?? promptEnhance
        promptEnhanceEditExperimental = try c.decodeIfPresent(Bool.self, forKey: .promptEnhanceEditExperimental) ?? false
        promptEnhancerPath = try c.decodeIfPresent(String.self, forKey: .promptEnhancerPath) ?? promptEnhancerPath
        qwen21DiTCache = try c.decodeIfPresent(String.self, forKey: .qwen21DiTCache) ?? "off"
        qwen21WeightCacheBudget = try c.decodeIfPresent(String.self, forKey: .qwen21WeightCacheBudget) ?? "minimum"
        qwen21WeightCacheCustomMiB = try c.decodeIfPresent(Int.self, forKey: .qwen21WeightCacheCustomMiB) ?? 3072
        qwen21DiTW8A8 = try c.decodeIfPresent(Bool.self, forKey: .qwen21DiTW8A8) ?? false
        qwen21DiTSmoothQuantConvRot = try c.decodeIfPresent(Bool.self, forKey: .qwen21DiTSmoothQuantConvRot) ?? false
        qwen21ReferenceSize = try c.decodeIfPresent(Int.self, forKey: .qwen21ReferenceSize) ?? 1024
        qwen21ReferencePixelBudget = try c.decodeIfPresent(Int.self, forKey: .qwen21ReferencePixelBudget)
        tinyVAEPaths = try c.decodeIfPresent([String: String].self, forKey: .tinyVAEPaths) ?? [:]
        tinyVAEEncoder = try c.decodeIfPresent(String.self, forKey: .tinyVAEEncoder) ?? "original"
        tinyVAEDecoderOverride = try c.decodeIfPresent(String.self, forKey: .tinyVAEDecoderOverride)
        tinyPreviewOverride = try c.decodeIfPresent(Bool.self, forKey: .tinyPreviewOverride)
        tinyPreviewInterval = try c.decodeIfPresent(Int.self, forKey: .tinyPreviewInterval) ?? 2
        residency = try c.decodeIfPresent(String.self, forKey: .residency) ?? residency
        seedvr2VAE = try c.decodeIfPresent(NativeSeedVR2VAEConfig.self, forKey: .seedvr2VAE)
        zImageStreamingBudgetGiB = try c.decodeIfPresent(Int.self, forKey: .zImageStreamingBudgetGiB) ?? 0
        profilePath = try c.decodeIfPresent(String.self, forKey: .profilePath) ?? profilePath
        acceleration = try c.decodeIfPresent(StudioAcceleration.self, forKey: .acceleration)
        loraStrategy = try c.decodeIfPresent(String.self, forKey: .loraStrategy) ?? loraStrategy
        assets = try c.decodeIfPresent([StudioAsset].self, forKey: .assets) ?? assets
        loras = try c.decodeIfPresent([StudioLoRA].self, forKey: .loras) ?? loras
        modelLoRAs = try c.decodeIfPresent([String: [StudioLoRA]].self, forKey: .modelLoRAs) ?? [:]
        initImageID = try c.decodeIfPresent(UUID.self, forKey: .initImageID)
        lastImageID = try c.decodeIfPresent(UUID.self, forKey: .lastImageID)
        if operation == "video.keyframes", try c.decodeIfPresent(Int.self, forKey: .keyframeBindingsVersion) == nil {
            let images = assets.filter { $0.mediaKind == "image" }
            initImageID = images.first?.id; lastImageID = images.dropFirst().first?.id
        }
        ltxStreamingDefaultVersion = try c.decodeIfPresent(Int.self, forKey: .ltxStreamingDefaultVersion) ?? 0
        if ltxStreamingDefaultVersion < 1 {
            applyLTXStreamingDefault()
        }
        // Sampling budgets are separate from calibrated full-request targets.
        // Keep public preset selection explicit while enabling LTX block streaming.
    }
    mutating func applyLTXStreamingDefault() {
        guard modelID == "ltx-2.5-distilled", !usesPublicStreaming,
              profilePath.isEmpty, ["gpu", "auto"].contains(acceleration?.policy ?? "gpu") else { return }
        residency = "streamed"
        ltxStreamingDefaultVersion = 1
    }
    func ltxStreamingBudgetGiB(physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) -> Int {
        switch physicalMemory >> 30 {
        case ...13: return 8
        case 14...15: return 9
        case 16...17: return 10
        default: return 12
        }
    }
    private static func ltxPhysicalMemory(systemJSON: String?) -> UInt64 {
        struct DeviceMemory: Decodable { let physical_memory_bytes: UInt64 }
        if let systemJSON,
           let device = try? JSONDecoder().decode(DeviceMemory.self, from: Data(systemJSON.utf8)),
           device.physical_memory_bytes > 0 {
            return device.physical_memory_bytes
        }
        return ProcessInfo.processInfo.physicalMemory
    }
    var ltxGPUControlsAvailable: Bool {
        let policy = acceleration?.policy ?? (profilePath.isEmpty ? "gpu" : "profile")
        return ["auto", "c_metal"].contains(ltxBackend) && profilePath.isEmpty && ["gpu", "auto"].contains(policy)
    }
    var ltxBatchAvailable: Bool { ltxGPUControlsAvailable && ltxAccelerationMode == "quality" }
    private var ltxPublicStreamingIssue: String? {
        guard modelID == "ltx-2.5-distilled" else { return nil }
        guard ltxGPUControlsAvailable, ltxAccelerationMode == "quality", ltxVideoVAE == "conv" else {
            return "LTX 校准内存档位需要 C/Metal、画质优先和原始 Conv VAE。"
        }
        guard ltxFastAV, !ltxVideoAttentionBatch else {
            return "LTX 校准内存档位需要开启 GPU 快速 A/V 调度，并关闭 Video Attention 批处理。"
        }
        return nil
    }
    fileprivate mutating func normalizeLTXTiming() {
        guard modelID == "ltx-2.5-distilled" else { return }
        steps = Self.ltxSteps; fps = Self.ltxFPS
    }
    mutating func applyModelDefaults(_ model: StudioModel,
                                     physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) {
        modelID = model.id
        operation = model.availableOperations.first ?? (model.isVideo ? "video.generate" : "image.generate")
        let square = !model.isVideo || modelID == "ltx-2.5-distilled"
        width = square ? 512 : model.default_width
        height = square ? 512 : model.default_height
        steps = model.default_steps; frames = model.default_frames
        fps = model.default_fps ?? (model.isVideo ? 24 : 1)
        normalizeLTXTiming()
        audio = model.default_audio ?? false
        ltxBackend = "auto"; ltxFastAV = true
        ltxVideoAttentionBatch = false; ltxAccelerationMode = "quality"
        streaming = StudioStreamingState()
        qwen21DiTCache = "off"; qwen21DiTW8A8 = false
        qwen21DiTSmoothQuantConvRot = false; qwen21ReferenceSize = 1024
        qwen21ReferencePixelBudget = nil
        residency = model.default_residency ?? "resident"
        if modelID == "ltx-2.5-distilled" {
            residency = "streamed"; ltxStreamingDefaultVersion = 1
            if (12...16).contains(physicalMemory >> 30) { frames = min(frames, 49) }
        }
        profilePath = ""; acceleration = StudioAcceleration(policy: "gpu")
        applyLowMemoryLoadingDefault(physicalMemory: physicalMemory)
    }
    var isFlux: Bool { modelID == "flux2-klein-4b" || modelID == "flux2-klein-9b" }
    mutating func applyLowMemoryLoadingDefault(physicalMemory: UInt64) {
        guard residency == "resident", streaming.selection == .off, profilePath.isEmpty,
              (acceleration?.policy ?? "gpu") == "gpu", activeLoRAs.isEmpty else { return }
        let gib: UInt64 = 1 << 30
        if (modelID == "flux2-klein-4b" && physicalMemory >= 16 * gib && physicalMemory < 18 * gib) ||
           (modelID == "flux2-klein-9b" && physicalMemory >= 24 * gib && physicalMemory < 35 * gib) {
            residency = "streamed"
            if modelID == "flux2-klein-9b", physicalMemory < 26 * gib {
                width = min(width, 384); height = min(height, 384)
            }
        }
        if modelID == "z-image-turbo", physicalMemory <= 16 * gib,
           let variant = zImageVariant, !ZImageInstallation.requiresResident(variantID: variant.id) {
            residency = "streamed"
            zImageStreamingBudgetGiB = 0
        }
    }
    var activeLoRAs: [StudioLoRA] { loras.filter(\.enabled) }
    func qwen21WeightCacheBytes() throws -> UInt64 {
        guard let selection=Qwen21WeightCacheBudget(rawValue:qwen21WeightCacheBudget) else {
            throw NativeFailure(message:"权重缓存预算档位无效，请重新选择。")
        }
        let mib=selection == .custom ? qwen21WeightCacheCustomMiB : selection.fixedMiB
        guard selection == .minimum || (1024...16384).contains(mib) else {
            throw NativeFailure(message:"自定义权重缓存预算需为 1024–16384 MiB（1–16 GiB）。")
        }
        return UInt64(mib)<<20
    }
    var qwen21CheckpointName: String? {
        guard modelID == "qwen-image-2.1", !modelPath.isEmpty else { return nil }
        return Qwen21Installation.checkpointName(at: modelPath)
    }
    var hasQwen21TurboCheckpoint: Bool { qwen21CheckpointName?.hasPrefix("qwen_image_2.1_turbo_") == true }
    private var qwen21EncoderCheckpointName: String? {
        guard modelID == "qwen-image-2.1", !modelPath.isEmpty else { return nil }
        let root = URL(fileURLWithPath: modelPath).appendingPathComponent("text_encoders")
        return ["qwen3vl_8b_bf16.safetensors", "qwen3vl_8b_int8_convrot.safetensors", "Qwen3-VL-8B-Instruct-Q4_K_M.gguf"].first {
            Qwen21Installation.isRegularFile(root.appendingPathComponent($0))
        }
    }
    var hasQwen21ConvrotCheckpoint: Bool {
        qwen21CheckpointName?.contains("int8_convrot") == true || qwen21EncoderCheckpointName?.contains("int8_convrot") == true
    }
    var usesQwen21InstalledRecipe: Bool { hasQwen21TurboCheckpoint || hasQwen21ConvrotCheckpoint }
    var blocksOrdinaryQwenLoRA: Bool { hasQwen21ConvrotCheckpoint && !hasQwen21TurboCheckpoint }
    func canUseLoRA(_ path: String) -> Bool {
        !blocksOrdinaryQwenLoRA && !(hasQwen21TurboCheckpoint &&
            Self.qwen21TurboAdapterNames.contains(URL(fileURLWithPath: path).lastPathComponent))
    }
    func canUseLoRA(_ item: LibraryLoRA) -> Bool {
        let variant: String?
        let format: String?
        if modelID == Qwen21Installation.modelID {
            guard item.component == nil || item.component == "transformer" else { return false }
            variant = hasQwen21TurboCheckpoint ? Qwen21Installation.turboID : Qwen21Installation.modelID
            format = qwen21CheckpointName.map { $0.contains("int8_convrot") ? "int8-convrot" : ($0.hasSuffix(".gguf") ? "gguf" : "bf16") }
        } else {
            variant = zImageVariant?.id
            format = zImageVariant?.id
        }
        return canUseLoRA(item.path) && item.isCompatible(modelID: modelID, variant: variant, weightFormat: format)
    }
    func canUseLoRA(_ lora: StudioLoRA) -> Bool {
        guard canUseLoRA(lora.path) else { return false }
        return lora.registration.map { canUseLoRA($0) } ?? true
    }
    var hasQwen21ConvrotStreamingSources: Bool {
        hasQwen21ConvrotCheckpoint &&
            qwen21CheckpointName?.hasSuffix(".safetensors") == true && qwen21EncoderCheckpointName?.hasSuffix(".safetensors") == true
    }
    var supportsQwen21ConvrotStreaming: Bool {
        (operation == "image.generate" || (hasQwen21TurboCheckpoint && usesQwen21SharedReferenceBudget)) &&
            hasQwen21ConvrotStreamingSources
    }
    var usesQwen21SharedReferenceBudget: Bool {
        modelID == Qwen21Installation.modelID && operation == "image.edit" && qwen21ReferencePixelBudget != nil
    }
    static let qwen21DefaultSharedReferenceBudget = 512 * 512
    static let qwen21StreamedReferenceCanvasPixels = 768 * 512

    // Match the native streamed People Studio allowlist. Replayed jobs may
    // omit registration. The engine verifies the opened file's SHA and rank.
    var supportsQwen21StreamedEditLoRA: Bool {
        guard modelID == Qwen21Installation.modelID, hasQwen21TurboCheckpoint,
              operation == "image.edit", activeAssets.count == 1, activeLoRAs.count == 1,
              let adapter = activeLoRAs.first, adapter.role == "transformer", canUseLoRA(adapter),
              adapter.strength.isFinite, (-8...8).contains(adapter.strength),
              ["auto", "inference_time"].contains(loraStrategy) else { return false }
        let url = URL(fileURLWithPath: adapter.path).standardizedFileURL
        return [PoseStudioAssets.Asset.adapter, .adultAdapter].contains { asset in
            guard url.lastPathComponent == asset.filename else { return false }
            guard let item = adapter.registration else { return true }
            return item.id == asset.libraryID && item.artifactSHA256 == asset.sha256 &&
                URL(fileURLWithPath: item.path).standardizedFileURL == url
        }
    }

    // Only the square 1024 canvas has been qualified above the usual limit.
    // The native planner checks both ConvRot components and Metal W8A8 again.
    private func supportsQwen21Edit1024(systemJSON: String? = nil) -> Bool {
        guard modelID == Qwen21Installation.modelID, operation == "image.edit", steps == 8,
              frames == 1, !audio, (1...3).contains(activeAssets.count),
              activeLoRAs.isEmpty || supportsQwen21StreamedEditLoRA,
              (acceleration?.policy ?? "gpu") == "gpu", profilePath.isEmpty, !usesRuntimeANE,
              acceleration?.manifest.isEmpty != false, acceleration?.sourceManifest.isEmpty != false,
              !usesPublicStreaming, !promptEnhance, !promptEnhanceEditExperimental, qwen21DiTCache == "off",
              !qwen21DiTW8A8, !qwen21DiTSmoothQuantConvRot, qwen21ReferenceSize == 1024,
              qwen21WeightCacheBudget == Qwen21WeightCacheBudget.minimum.rawValue,
              tinyVAEDecoder == "tiny", !tinyPreview, availableTinyVAEPath != nil else { return false }
        if let systemJSON {
            return Qwen21Installation.supportsM5Streaming(at: modelPath, hardware: AccelerationHardware(systemJSON: systemJSON))
        }
        return Qwen21Installation.supportsM5Streaming(at: modelPath)
    }

    func canStreamQwen21EditLoRA(width: Int, height: Int) -> Bool {
        width == 1024 && height == 1024 && ["streamed", "component_staged"].contains(residency) &&
            !activeLoRAs.isEmpty && supportsQwen21Edit1024()
    }

    // Resolve the desktop fallback on a copy. Other canvases, text generation
    // and the user's saved reference settings keep their original recipe.
    func resolvingQwen21Edit(systemJSON: String? = nil) -> StudioDraft {
        guard width == 1024, height == 1024, residency == "component_staged",
              supportsQwen21Edit1024(systemJSON: systemJSON) else { return self }
        var resolved = self
        resolved.residency = "streamed"
        resolved.qwen21ReferencePixelBudget = qwen21ReferencePixelBudget ?? Self.qwen21DefaultSharedReferenceBudget
        return resolved
    }

    var qwen21EditStreamingNotice: String? {
        guard width == 1024, height == 1024, modelID == Qwen21Installation.modelID, operation == "image.edit",
              ["streamed", "component_staged"].contains(residency) else { return nil }
        if tinyPreview {
            var candidate = self
            candidate.tinyPreview = false
            return candidate.supportsQwen21Edit1024() ? "关闭 Tiny VAE 实时预览后，本机可使用 1024×1024 流式编辑。" : nil
        }
        guard supportsQwen21Edit1024() else { return nil }
        let pixels = qwen21ReferencePixelBudget ?? Self.qwen21DefaultSharedReferenceBudget
        return "本次使用 M5 流式加载，输出 1024×1024。参考图共用 \(pixels.formatted()) 像素，细节可能减少。"
    }

    func sharedQwen21CanvasHint(limit: Int) -> String {
        if residency == "streamed", Qwen21Installation.supportsM5Streaming(at: modelPath) {
            return "1024×1024 需 1–3 张参考图、GPU、Tiny VAE 最终解码和最低权重占用，关闭预览。单图可用一个已支持的 People Studio LoRA。其他画幅最多 \(limit.formatted()) 像素，单边不超过 2048。"
        }
        return "共享参考图预算下，画布最多 \(limit.formatted()) 像素，单边不超过 2048。"
    }

    func allowsQwen21SharedCanvas(width: Int, height: Int, systemJSON: String? = nil) -> Bool {
        guard let maximum = qwen21SharedReferenceCanvasPixelLimit,
              (64...2048).contains(width), (64...2048).contains(height) else { return false }
        return (width * height <= maximum && (residency != "streamed" || activeLoRAs.isEmpty)) ||
            (residency == "streamed" && width == 1024 && height == 1024 && supportsQwen21Edit1024(systemJSON: systemJSON))
    }

    var qwen21SharedReferenceCanvasPixelLimit: Int? {
        switch residency {
        case "streamed": return Self.qwen21StreamedReferenceCanvasPixels
        case "component_staged": return 768 * 1536
        default: return nil
        }
    }
    mutating func normalizeQwen21CheckpointRecipe(preferStreaming: Bool = true) {
        for index in loras.indices where !canUseLoRA(loras[index]) { loras[index].enabled = false }
        guard usesQwen21InstalledRecipe else { return }
        if hasQwen21TurboCheckpoint { steps = 8 }
        streaming = StudioStreamingState()
        let maxSide = qwen21ConvrotStreamingMaxSide
        let streamingCanvas = supportsQwen21ConvrotStreaming && width <= maxSide && height <= maxSide
        if operation == "image.edit" {
            if residency == "streamed", !supportsQwen21ConvrotStreaming {
                residency = "component_staged"
            }
        } else {
            residency = streamingCanvas && (preferStreaming || residency != "resident") ? "streamed" : "resident"
        }
        profilePath = ""; promptEnhance = false
        qwen21DiTCache = "off"; qwen21DiTW8A8 = false; qwen21DiTSmoothQuantConvRot = false
        var config = acceleration ?? StudioAcceleration()
        config.policy = "gpu"; config.manifest = ""; config.sourceManifest = ""
        config.runtimeAneProfileID = nil; config.runtimeDescriptor = nil
        config.qwen21W8A8 = nil; config.compileGPU = nil
        acceleration = config
        if hasQwen21TurboCheckpoint && operation != "image.edit" && !activeLoRAs.isEmpty && residency == "streamed" {
            residency = "component_staged"
        }
    }
    static let qwen21TurboAdapterNames: Set<String> = [
        "Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r128.safetensors",
        "Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r256.safetensors"
    ]
    var hasQwen21TurboAdapter: Bool {
        modelID == "qwen-image-2.1" && activeLoRAs.contains { Self.qwen21TurboAdapterNames.contains(URL(fileURLWithPath: $0.path).lastPathComponent) }
    }
    /// Only known six-step adapters receive the Turbo schedule. Ordinary GPU
    /// LoRAs retain the base schedule and their editable strengths.
    var qwen21TurboLoRA: StudioLoRA? {
        guard modelID == "qwen-image-2.1", activeLoRAs.count == 1,
              let adapter = activeLoRAs.first,
              Self.qwen21TurboAdapterNames.contains(URL(fileURLWithPath: adapter.path).lastPathComponent) else { return nil }
        return adapter
    }
    var effectiveQwen21ReferenceSize: Int { operation == "image.edit" ? qwen21ReferenceSize : 1024 }
    var usesQwen21FastReferenceEncoding: Bool {
        modelID == "qwen-image-2.1" && operation == "image.edit" && qwen21ReferenceSize == 512
    }
    var qwen21FastReferenceUnavailableReason: String? {
        guard modelID == "qwen-image-2.1", operation == "image.edit" else { return "快速 512 仅用于 Qwen 图片编辑。" }
        if (acceleration?.policy ?? (profilePath.isEmpty ? "gpu" : "profile")) != "gpu" || !profilePath.isEmpty {
            return "快速 512 仅支持明确的纯 GPU 设置，不与 ANE 或设备配置联动。"
        }
        if width != 512 || height != 512 { return "快速 512 当前需要 512×512 输出画布。" }
        let maxReferences = hasQwen21TurboCheckpoint && activeLoRAs.isEmpty ? 10 : 3
        if !(1...maxReferences).contains(activeAssets.count) { return "快速 512 当前支持 1–\(maxReferences) 张参考图。" }
        if promptEnhance { return "快速 512 暂不与提示词增强组合使用。" }
        if usesPublicStreaming { return "快速 512 暂不支持流式内存档位。" }
        let validSteps = hasQwen21TurboCheckpoint ? steps == 8 : (20...40).contains(steps)
        if activeLoRAs.isEmpty {
            return validSteps ? nil : "请使用当前 Qwen 模型的采样步数。"
        }
        if !hasQwen21TurboAdapter {
            guard activeLoRAs.allSatisfy({ $0.role == "transformer" && $0.strength.isFinite && (-8...8).contains($0.strength) }),
                  ["auto", "inference_time"].contains(loraStrategy), validSteps else {
                return "快速 512 需要 Transformer 适配器、强度 −8 到 8、运行时加载与当前模型的采样步数。"
            }
            return nil
        }
        guard let adapter = qwen21TurboLoRA else { return "快速 512 的六步 Turbo 需要单独启用一个 r128 适配器。" }
        if qwen21DiTCache != "off" { return "六步 Viggle Turbo 不支持 DiT 缓存，请保持关闭。" }
        guard URL(fileURLWithPath: adapter.path).lastPathComponent == "Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r128.safetensors" else {
            return "此 Viggle 适配器的快速 512 尚未开放，请使用标准 1024。"
        }
        guard steps == 6, adapter.role == "transformer", adapter.strength == 1,
              ["auto", "inference_time"].contains(loraStrategy) else {
            return "r128 快速 512 需要六步、Transformer 角色、强度 1 与运行时加载策略。"
        }
        return nil
    }
    var qwen21ReferenceSizeIssue: String? {
        guard modelID == "qwen-image-2.1", operation == "image.edit" else { return nil }
        guard [1024, 512].contains(qwen21ReferenceSize) else { return "模型参考编码设置无效，请恢复标准 1024。" }
        return qwen21ReferenceSize == 512 ? qwen21FastReferenceUnavailableReason : nil
    }
    func qualifiedQwen21StagedANECache(systemJSON: String? = nil) -> Bool {
        guard modelID == "qwen-image-2.1", operation == "image.generate",
              acceleration?.policy == "gpu_ane",
              acceleration?.manifest.isEmpty == false, !usesRuntimeANE,
              (try? AccelerationDiscovery.qwen21ManifestUsesW8A8(acceleration?.manifest ?? "")) == true,
              acceleration?.compileGPU != true, profilePath.isEmpty,
              width == 512, height == 512, frames == 1, !audio, (20...40).contains(steps),
              residency == "component_staged", streaming.selection == .off,
              activeAssets.isEmpty, activeLoRAs.isEmpty, !promptEnhance,
              !promptEnhanceEditExperimental, promptEnhancerPath.isEmpty else { return false }
        return Qwen21LowMemoryANEHardware.isEligible(systemJSON: systemJSON ?? NativeEngine.system())
    }
    func qwen21DiTSmoothQuantConvRotIssue(systemJSON: String? = nil) -> String? {
        if !qwen21DiTW8A8 { return "SmoothQuant＋ConvRot 需要先开启 DiT W8A8＋离线缓存。" }
        return qwen21DiTW8A8Issue(systemJSON: systemJSON)
    }
    func qwen21DiTW8A8Issue(systemJSON: String? = nil) -> String? {
        qualifiedQwen21StagedANECache(systemJSON: systemJSON) ? nil :
            "DiT W8A8 仅支持 Apple M5 Pro / 24 GiB：512×512 文生图、20–40 步、固定量化 ANE 分区及分阶段加载，并关闭 LoRA、参考图、提示词增强和设备配置。"
    }
    var qwen21DiTCacheUnavailableReason: String? { qwen21DiTCacheIssue() }
    func qwen21DiTCacheIssue(systemJSON: String? = nil) -> String? {
        guard modelID == "qwen-image-2.1", ["image.generate", "image.edit"].contains(operation) else { return "DiT 缓存仅支持 Qwen 2.1 生图或图片编辑。" }
        if hasQwen21TurboAdapter { return "六步 Viggle Turbo 不支持 DiT 缓存，请保持关闭。" }
        if ![1024, 512].contains(effectiveQwen21ReferenceSize) { return "DiT 缓存支持标准 1024 或快速 512 参考编码。" }
        if qualifiedQwen21StagedANECache(systemJSON: systemJSON) { return nil }
        if (acceleration?.policy ?? (profilePath.isEmpty ? "gpu" : "profile")) != "gpu" || !profilePath.isEmpty {
            return "DiT 缓存支持纯 GPU，或 Apple M5 Pro / 24 GiB 的固定量化分区：512×512 文生图、20–40 步、分阶段加载，并关闭参考图、LoRA、提示词增强与设备配置。"
        }
        if !(20...40).contains(steps) { return "DiT 缓存需要 20–40 步；请自行调整采样步数。" }
        if width != 512 || height != 512 { return "DiT 缓存目前仅支持 512×512 画布。" }
        if activeAssets.count > 3 { return "DiT 缓存最多支持 3 张参考图，可选择标准 1024 或快速 512 编码。" }
        if !activeLoRAs.isEmpty {
            if activeLoRAs.count != 1 { return "DiT 缓存当前支持基础模型或单个普通 LoRA。" }
            if activeLoRAs.contains(where: { $0.role != "transformer" || !$0.strength.isFinite || !(-8...8).contains($0.strength) }) {
                return "普通 LoRA 需使用 Transformer 角色，强度为 −8 到 8。"
            }
            if !["auto", "inference_time"].contains(loraStrategy) { return "普通 LoRA 的 DiT 缓存需要运行时加载策略。" }
        }
        if promptEnhance { return "DiT 缓存与提示词增强暂不组合使用。" }
        return nil
    }
    var qwen21TurboConfigurationIssues: [String] {
        guard let adapter = qwen21TurboLoRA else { return [] }
        var issues: [String] = []
        if steps != 6 { issues.append("当前采样为 \(steps) 步，六步 LoRA 需要 6 步") }
        if width != 512 || height != 512 { issues.append("当前画布为 \(width)×\(height)，App 的 Turbo 快速模式当前支持 512×512") }
        if adapter.role != "transformer" { issues.append("当前 LoRA 角色为 \(adapter.role)，六步 LoRA 需要 transformer") }
        if adapter.strength != 1 { issues.append("当前 LoRA 强度为 \(String(format: "%g", adapter.strength))，六步 LoRA 需要强度 1") }
        if loraStrategy != "auto" && loraStrategy != "inference_time" {
            issues.append("当前 LoRA 策略为 \(loraStrategy)，六步 LoRA 需要推理时加载")
        }
        return issues
    }
    var qwen21TurboSummary: String? {
        guard qwen21TurboLoRA != nil else { return nil }
        return qwen21TurboConfigurationIssues.isEmpty ? "Turbo · 6 步" : "Turbo · 待配置"
    }
    var usesANE: Bool { acceleration?.policy == "gpu_ane" }
    var usesRuntimeANE: Bool { usesANE && acceleration?.runtimeAneProfileID != nil }
    var runtimeANEIssue: String? {
        guard usesRuntimeANE else { return nil }
        guard acceleration?.runtimeAneProfileID == RuntimeImageWorker.profileID else { return "实验配置版本未识别，请关闭并重新选择。" }
        guard ["z-image-turbo", "qwen-image-2.1"].contains(modelID), width == 512, height == 512, frames == 1, !audio else {
            return "本机 Runtime 实验仅验收 Z-Image 与 Qwen Image 2.1 的 512×512 单图。"
        }
        guard !usesPublicStreaming, profilePath.isEmpty, !promptEnhance, dynamicText, qwen21DiTCache == "off",
              acceleration?.compileGPU != true, acceleration?.qwen21W8A8 != true else {
            return "Runtime 实验需开启变长文本，关闭流式加载、设备配置、提示词增强、DiT 缓存与冻结量化实验。"
        }
        guard activeLoRAs.allSatisfy({ $0.role == "transformer" }),
              activeLoRAs.isEmpty || ["auto", "inference_time"].contains(loraStrategy) else {
            return "Runtime 实验的 LoRA 需要 Transformer 角色与自动或运行时加载策略。"
        }
        if modelID == "z-image-turbo" {
            guard zImageVariant == nil || zImageVariant?.id == "bf16" else { return "Z-Image Runtime 实验只验收本地 BF16 权重。" }
            guard operation == "image.generate", activeAssets.isEmpty, residency == "resident", steps == 8 else {
                return "Z-Image Runtime 实验固定为文生图、常驻加载、8 步；其他组合尚未验收。"
            }
        } else {
            guard residency == "component_staged", activeAssets.count <= 2,
                  operation == (activeAssets.isEmpty ? "image.generate" : "image.edit"), effectiveQwen21ReferenceSize == 1024 else {
                return "Qwen Runtime 实验需要分阶段加载、标准 1024 参考编码，支持文生图或 1–2 张参考图编辑。"
            }
            if activeLoRAs.isEmpty {
                guard steps == 20 else { return "Qwen 基础模型 Runtime 实验固定为 20 步；其他步数尚未验收。" }
            } else {
                guard activeLoRAs.count == 1,
                      URL(fileURLWithPath: activeLoRAs[0].path).lastPathComponent == "Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r128.safetensors",
                      activeLoRAs[0].strength == 1, steps == 6 else {
                    return "Qwen Runtime LoRA 仅验收单个 Viggle r128、6 步、强度 1。"
                }
            }
        }
        return nil
    }
    func runtimeOptions(store: URL) throws -> RuntimeImageWorker.Options? {
        guard usesRuntimeANE else { return nil }
        if let issue = runtimeANEIssue { throw NativeFailure(message: issue) }
        guard let descriptor = acceleration?.runtimeDescriptor, !descriptor.isEmpty else { throw NativeFailure(message: "请先准备本机 Runtime 实验配置。") }
        return RuntimeImageWorker.Options(profile_id: RuntimeImageWorker.profileID, descriptor_path: descriptor,
                                          cache_dir: RuntimeImageWorker.programCache(store: store).path)
    }
    // These App routes forward adapter deltas separately and therefore use GPU.
    // A frozen ANE partition is eligible only through the existing manifest
    // binding checks; runtime/private ANE admission remains a native decision.
    var aneLoRARequiresGPU: Bool {
        guard !activeLoRAs.isEmpty else { return false }
        if usesRuntimeANE && runtimeANEIssue == nil { return false }
        if modelID == "qwen-image-2.1" { return true }
        return loraStrategy == "inference_time" &&
            (modelID.hasPrefix("flux2-") || ["z-image-turbo", "z-image-turbo-gguf"].contains(modelID))
    }
    var executionDeviceLabel: String {
        if usesRuntimeANE { return "GPU + Private ANE（本机实验，实际以回执为准）" }
        if qwen21TurboLoRA != nil { return "GPU" }
        if !profilePath.isEmpty || acceleration?.policy == "profile" { return "设备配置" }
        return usesANE && !aneLoRARequiresGPU ? "GPU + Core ML" : "GPU"
    }
    var aneConfigurationNotice: String? {
        if usesRuntimeANE { return runtimeANEIssue ?? "Hadamard W8A8 数据路径；若容量或执行条件不满足会退回 GPU，生成后显示实际路线。" }
        guard usesANE, aneLoRARequiresGPU else { return nil }
        if qwen21TurboLoRA != nil {
            return "当前六步 Qwen LoRA 使用 GPU 运行时加载；已选 ANE 分区不会参与本次生成。"
        }
        if modelID == "qwen-image-2.1" {
            return "当前 App 中普通 Qwen LoRA 需要纯 GPU，请关闭 ANE 后生成。"
        }
        return "当前 LoRA 采用运行时加载，生成时使用 GPU。冻结 ANE 分区需要与 LoRA 文件和强度匹配，并采用支持的合并策略。"
    }
    var usesPublicStreaming: Bool { publicStreamingModel && streaming.selection.targetBytes != nil }
    var modelPath: String { modelPaths[modelID] ?? "" }
    static func hasReadableModelInstallation(at path: String?) -> Bool {
        guard let path, path.hasPrefix("/") else { return false }
        return FileManager.default.isReadableFile(atPath: path)
    }
    var hasReadableModelInstallation: Bool { Self.hasReadableModelInstallation(at: modelPath) }
    var unsupportedPublicStreamingSelection: String? {
        guard streaming.selection != .off, !publicStreamingModel else { return nil }
        return "当前模型安装不支持已选的公共校准内存档位。请关闭该档位，或切换到兼容的安装。"
    }
    var zImageVariant: ZImageVariant? {
        modelID == "z-image-turbo" && !modelPath.isEmpty
            ? ZImageInstallation.variant(URL(fileURLWithPath: modelPath)) : nil
    }
    var zImageRequiresResident: Bool {
        if let variant = zImageVariant { return ZImageInstallation.requiresResident(variantID: variant.id) }
        return !modelPath.isEmpty && FileManager.default.fileExists(atPath: modelPath + "/transformer")
    }
    func zImageStreamingBudgets(systemJSON: String = NativeEngine.system()) -> [Int] {
        let pinnedInt8 = zImageVariant?.id == "int8-convrot" &&
            AccelerationDiscovery.optimizationEnabled("z_image_int8_streaming", systemJSON: systemJSON) &&
            !AccelerationDiscovery.optimizationEnabled("z_image_suffix_streaming", systemJSON: systemJSON)
        let system = (try? JSONSerialization.jsonObject(with: Data(systemJSON.utf8))) as? [String: Any]
        let installed = (system?["physical_memory_bytes"] as? NSNumber)?.uint64Value ?? ProcessInfo.processInfo.physicalMemory
        let availableGiB = max(0, Int(installed >> 30) - 3)
        return (pinnedInt8 ? [0, 6, 8] : [0, 6, 8, 10, 12]).filter { $0 <= availableGiB }
    }
    // Keep the UI and request validation on the same capability check. These
    // conflicts depend on settings, so editing the prompt cannot resolve them.
    func zImageStreamingConflict(systemJSON: String = NativeEngine.system()) -> String? {
        guard modelID == "z-image-turbo", residency == "streamed" || usesPublicStreaming else { return nil }
        if usesPublicStreaming, let variant = zImageVariant, variant.id != "bf16" {
            return "当前流式档位仅支持 BF16 权重。切换常驻加载即可继续使用当前权重。"
        }
        if zImageRequiresResident {
            return "当前权重版本仅支持常驻加载。流式加载需要 Comfy BF16 或 INT8 ConvRot 权重。"
        }
        if !activeLoRAs.isEmpty {
            return "已启用 LoRA，无法使用流式加载。切换常驻加载即可保留并使用这些 LoRA。"
        }
        if !profilePath.isEmpty || !["gpu", "gpu_ane"].contains(acceleration?.policy ?? "gpu") {
            return "当前加速配置不支持流式加载。请切换常驻加载，或清除加速配置并明确选择 GPU。"
        }
        if usesANE && (usesPublicStreaming || !AccelerationDiscovery.optimizationEnabled("z_image_suffix_streaming", systemJSON: systemJSON)) {
            return "当前设备不支持 ANE 流式加载。请切换常驻加载，或关闭 ANE 使用 GPU 流式加载。"
        }
        return nil
    }
    @discardableResult
    mutating func normalizeZImageResidency() -> Bool {
        guard modelID == "z-image-turbo", residency == "streamed", zImageRequiresResident else { return false }
        residency = "resident"
        return true
    }
    var accelerationHint: String {
        if usesRuntimeANE { return "Runtime · Hadamard W8A8 数据路径（本机实验）· 实际路线以回执为准" }
        if qwen21TurboLoRA != nil { return "GPU · BF16 · LoRA 运行时加载" }
        if usesANE, aneLoRARequiresGPU { return "GPU · LoRA 运行时加载" }
        let policy = acceleration?.policy ?? (profilePath.isEmpty ? "gpu" : "profile")
        if modelID == "ltx-2.5-distilled", ["gpu", "auto"].contains(policy) {
            if usesPublicStreaming { return "GPU · 校准内存预设 · \(streaming.selection.label)" }
            if residency == "streamed" { return "GPU · 分块流式加载已开启 · \(ltxStreamingBudgetGiB()) GiB 采样预算" }
            if residency == "component_staged" { return "GPU · 分阶段加载 · 采样时仍加载完整权重" }
            return "GPU · 常驻加载 · 较高内存占用"
        }
        if isFlux, residency == "streamed" { return "GPU · BF16 · 分块流式加载" }
        if policy == "gpu", hasQwen21ConvrotCheckpoint {
            return residency == "streamed" ? "GPU · ConvRot · 流式加载" : "GPU · ConvRot"
        }
        if policy == "gpu", let variant = zImageVariant, variant.id != "bf16" {
            return "GPU · \(variant.title)"
        }
        if policy == "gpu" { return "GPU · BF16，按所选融合设置运行" }
        if policy == "profile" { return "设备配置 · 运行时校验" }
        if policy == "gpu_ane" { return "手动混合 · 需匹配实际 token 容量，可能不比 GPU 快" }
        if modelID == "flux2-klein-4b", operation == "image.generate", width == height, [512, 1024].contains(width), steps == 4, residency == "resident" {
            return "\(width) 文生图 · 候选 GPU + Core ML；最终按机型、文本长度与 \(width == 512 ? 1088 : 4160) 分区复核"
        }
        if modelID == "z-image-turbo", operation == "image.generate",
           width == 512, height == 512, steps == 9 {
            return "512 文生图 · 自动使用 GPU；可导入本机验证过的 GPU + ANE 生成配置"
        }
        if modelID == "z-image-turbo", operation == "image.generate",
           width == 1024, height == 1024, steps == 9, residency == "resident" {
            return "1024 文生图 · M4 Max 64 GB 候选 a4096 / 4128-token GPU + Core ML 路线"
        }
        return "当前任务 · GPU；尚无匹配此尺寸、操作与步数的混合收益验证"
    }
    var publicStreamingModel: Bool {
        // The public catalog currently accepts Z-Image BF16 only. INT8 ConvRot
        // uses the device-qualified GPU residency route below instead.
        if modelID == "z-image-turbo", zImageRequiresResident ||
            (zImageVariant != nil && zImageVariant?.id != "bf16") { return false }
        return ["ltx-2.5-distilled", "minimax-h3-turbo", "z-image-turbo", "flux2-klein-9b", "flux2-klein-4b"].contains(modelID)
    }
    func publicStreamingRequest(output: URL,
                                random: () -> Int = { Int.random(in: 0...2147483647) }) throws -> (legacy: NativeRequest, v2: NativeRequestV2?) {
        guard usesPublicStreaming, let target = streaming.selection.targetBytes else {
            return (try request(output: output, random: random), nil)
        }
        try validate()
        // Public v1 is GPU-only and request-scoped.  Normalize legacy fields
        // on the copy used to build the V2 intent so old residency settings
        // cannot leak into the selector path.
        var normalized = self
        normalized.residency = "resident"
        normalized.zImageStreamingBudgetGiB = 10
        normalized.profilePath = ""
        normalized.acceleration = StudioAcceleration(policy: "gpu")
        let legacy = try normalized.request(output: output, random: random)
        var v2 = NativeRequestV2(legacy: legacy, targetBytes: target)
        v2.execution.policy = "gpu"
        v2.execution.profile = nil
        v2.execution.ane_manifest = nil
        v2.execution.encoder_ane_manifest = nil
        v2.execution.allow_approximation = false
        v2.execution.quantized_cache = nil
        return (legacy, v2)
    }
    func streamingQueryRequest() throws -> NativeRequestV2 {
        guard publicStreamingModel else {
            throw NativeFailure(message: "当前模型没有 public 流式加载档位。")
        }
        guard activeAssets.isEmpty, activeLoRAs.isEmpty, !audio,
              (acceleration?.policy ?? (profilePath.isEmpty ? "gpu" : "profile")) == "gpu",
              acceleration?.compileGPU != true, profilePath.isEmpty else {
            throw NativeFailure(message: "当前输入、LoRA 或加速模式不支持公共流式档位。")
        }
        if let issue = ltxPublicStreamingIssue { throw NativeFailure(message: issue) }
        // Discovery is cheap; installed-model resolution validates metadata.
        // Use a valid public target even when the UI is currently Off so the
        // native query can return all five target statuses.
        var base = NativeRequest(prompt: prompt, output: "/tmp/turbocider-streaming-options.png")
        base.model = modelID
        base.operation = operation
        base.width = width; base.height = height; base.steps = steps
        base.frames = frames; base.fps = fps; base.audio = audio
        base.execution = "gpu"
        base.dynamic_text = dynamicText
        if modelID == "ltx-2.5-distilled" {
            base.ltx_backend = ltxBackend
            base.ltx_fast_av = ltxFastAV
            base.ltx_video_attention_batch = ltxVideoAttentionBatch
        }
        return NativeRequestV2(legacy: base,
                               targetBytes: streaming.selection.targetBytes ?? (8 << 30))
    }
    func coreMLResourceRequest(_ action: String, kind: String? = nil) -> [String: Any] {
        let config = acceleration ?? StudioAcceleration()
        var result: [String: Any] = ["action": action, "model": modelID,
                                     "model_root": modelPath]
        for (key, value) in [("manifest", config.manifest), ("source_manifest", config.sourceManifest),
                             ("storage", config.coreMLStorage ?? ""), ("cache", config.coreMLCache ?? "")] where !value.isEmpty {
            result[key] = value
        }
        // Runtime resource operations never forward developer toolchain settings.
        if let kind { result["kind"] = kind }
        return result
    }
    var firstKeyframe: StudioAsset? { assets.first { $0.id == initImageID && $0.mediaKind == "image" } }
    var lastKeyframe: StudioAsset? { assets.first { $0.id == lastImageID && $0.id != initImageID && $0.mediaKind == "image" } }
    func keyframe(_ role: StudioKeyframeRole) -> StudioAsset? { role == .first ? firstKeyframe : lastKeyframe }
    var activeAssets: [StudioAsset] {
        switch operation {
        case "image.upscale": return assets.filter { $0.id == initImageID && $0.mediaKind == "image" }
        case "video.upscale": return assets.filter { $0.id == initImageID && $0.mediaKind == "video" }
        case "image.transform": return assets.filter { $0.id == initImageID && $0.mediaKind == "image" }
        case "image.edit": return assets.filter { $0.mediaKind == "image" }
        case "video.image": return assets.filter { $0.id == initImageID && $0.mediaKind == "image" }
        case "video.keyframes": return [firstKeyframe, lastKeyframe].compactMap { $0 }
        case "video.reference": return assets.filter { $0.mediaKind == "image" }
        default: return []
        }
    }
    func validate(models: [StudioModel] = StudioModel.catalog()) throws {
        guard let model = models.first(where: { $0.id == modelID }), model.supports(operation) else {
            throw NativeFailure(message: "当前模型不支持此创作方式，请重新选择模型或操作。")
        }
        try validate(model: model)
    }
    var isRelayVSR: Bool { modelID == UpscaleModelChoice.relayVSR.rawValue }
    var isNativeUpscale: Bool { UpscaleModelChoice(rawValue: modelID)?.supportsVideo == true }
    var usesImageAccelerationSettings: Bool {
        ["image.generate", "image.edit", "image.transform"].contains(operation)
    }

    func originalGPUDraft(installations: [LibraryInstallation], models: [StudioModel]) throws -> StudioDraft {
        let originalID = modelID == "z-image-turbo-gguf" ? "z-image-turbo" : modelID
        guard usesImageAccelerationSettings,
              let model = models.first(where: { $0.id == originalID && $0.supports(operation) }) else {
            throw NativeFailure(message: "当前创作方式没有可用的原模型 GPU 配置。")
        }
        let paths = [modelPaths[originalID]].compactMap { $0 } +
            installations.filter { $0.modelID == originalID }.map(\.path)
        guard let path = paths.first(where: { Self.hasOriginalImageInstallation(modelID: originalID, path: $0) }) else {
            throw NativeFailure(message: "请先在模型中心安装或绑定 \(model.displayName) 的完整原始权重。")
        }

        var result = self
        if originalID != modelID {
            result.modelLoRAs[modelID] = loras
            result.loras = modelLoRAs[originalID] ?? []
        }
        result.modelID = originalID
        result.modelPaths[originalID] = path
        if hasQwen21TurboCheckpoint || hasQwen21TurboAdapter {
            result.steps = model.default_steps
        }
        for index in result.loras.indices { result.loras[index].enabled = false }
        result.modelLoRAs[originalID] = result.loras
        result.loraStrategy = "auto"

        var execution = acceleration ?? StudioAcceleration()
        if !execution.manifest.isEmpty {
            execution.knownManifests = Array(Set((execution.knownManifests ?? []) + [execution.manifest])).sorted()
        }
        execution.policy = "gpu"
        execution.automaticVersion = 1
        execution.manifest = ""; execution.sourceManifest = ""
        execution.compileGPU = false; execution.qwen21W8A8 = false
        execution.runtimeAneProfileID = nil; execution.runtimeDescriptor = nil
        result.acceleration = execution
        result.profilePath = ""
        result.streaming = StudioStreamingState()
        result.streaming.userSelected = true
        result.streaming.status = "off"
        result.residency = "resident"
        result.dynamicText = false
        result.promptEnhance = false; result.promptEnhanceEditExperimental = false
        result.qwen21DiTCache = "off"; result.qwen21DiTW8A8 = false
        result.qwen21DiTSmoothQuantConvRot = false; result.qwen21ReferenceSize = 1024
        result.qwen21ReferencePixelBudget = nil
        result.tinyVAEEncoder = "original"; result.tinyVAEDecoder = "original"
        result.tinyPreview = false; result.tinyPreviewInterval = 2
        result.upscaleAfterGeneration = false
        return result
    }

    private static func hasOriginalImageInstallation(modelID: String, path: String) -> Bool {
        guard path.hasPrefix("/") else { return false }
        let root = URL(fileURLWithPath: path)
        let fm = FileManager.default
        func readableFile(_ relative: String) -> Bool {
            let url = root.appendingPathComponent(relative)
            var isDirectory: ObjCBool = false
            return fm.fileExists(atPath: url.path, isDirectory: &isDirectory) &&
                !isDirectory.boolValue && fm.isReadableFile(atPath: url.path)
        }
        if modelID == Qwen21Installation.modelID {
            guard readableFile("diffusion_models/qwen_image_2.1_bf16.safetensors"),
                  readableFile("text_encoders/qwen3vl_8b_bf16.safetensors") else { return false }
        }
        if modelID == "z-image-turbo", readableFile("split_files/vae/ae.safetensors"),
           let split = ZImageVariant.all.first(where: { readableFile($0.path) }),
           split.id != "bf16" {
            return false
        }
        return InstallationInspection.inspect(modelID: modelID, root: root, originalWeightsOnly: true).issues.isEmpty
    }

    private func validateInputFile(_ asset: StudioAsset) throws {
        let url = URL(fileURLWithPath: asset.path).resolvingSymlinksInPath()
        guard !asset.path.isEmpty, FileManager.default.isReadableFile(atPath: url.path),
              (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else {
            throw NativeFailure(message: "素材不可用：\(asset.name)。请重新添加可读取的文件。")
        }
    }

    func validate(model: StudioModel, systemJSON: String? = nil) throws {
        guard !modelPath.isEmpty else { throw NativeFailure(message: "请先在模型中心选择模型文件夹。") }
        if let issue = unsupportedPublicStreamingSelection { throw NativeFailure(message: issue) }
        guard isNativeUpscale || !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw NativeFailure(message: "请输入描述画面或修改方式的提示词。") }
        if isRelayVSR {
            let kind = operation == "video.upscale" ? "video" : "image"
            guard model.supports(operation), activeAssets.count == 1,
                  let source = activeAssets.first, source.mediaKind == kind else {
                throw NativeFailure(message: "请选择一份用于 RelayVSR 2× 超分的源媒体。")
            }
            try validateInputFile(source)
            guard (1...2048).contains(source.width), (1...2048).contains(source.height) else {
                throw NativeFailure(message: "RelayVSR 2× 支持宽高各不超过 2048 像素的源媒体。")
            }
            return
        }
        if let issue = runtimeANEIssue { throw NativeFailure(message: issue) }
        guard model.supports(operation) else { throw NativeFailure(message: "当前模型不支持“\(operation)”操作。") }
        // Bound user-entered integers before any model-specific token/latent
        // arithmetic, including LTX's Stage-2 row product below.
        let maxDimension = modelID == "qwen-image-2.1" ? 4096 : 2048
        let dimensionMultiple = modelID == "qwen-image-2.1" ? 32 : 16
        guard (64...maxDimension).contains(width), (64...maxDimension).contains(height), width % dimensionMultiple == 0, height % dimensionMultiple == 0 else { throw NativeFailure(message: "宽高需为 64–\(maxDimension) 之间的 \(dimensionMultiple) 倍数。") }
        guard frames >= 1 && frames <= 362 else { throw NativeFailure(message: "帧数超出支持范围。") }
        if isFlux, residency == "streamed", !usesPublicStreaming {
            guard ["image.generate", "image.edit", "image.transform"].contains(operation), activeLoRAs.isEmpty,
                  ["gpu", "auto"].contains(acceleration?.policy ?? "gpu"), acceleration?.compileGPU != true,
                  profilePath.isEmpty else {
                throw NativeFailure(message: "FLUX 分块流式加载支持 GPU 文生图、单图修改和参考编辑。请关闭 LoRA、GPU 编译与 ANE，或使用常驻加载。")
            }
        }
        if modelID == "qwen-image-2.1", width * height > 8_388_608 {
            throw NativeFailure(message: "Qwen Image 2.1 当前画布上限为 8 百万像素。")
        }
        if usesQwen21SharedReferenceBudget {
            guard let budget = qwen21ReferencePixelBudget, qwen21ReferenceSize == 1024, budget > 0,
                  budget <= Self.qwen21DefaultSharedReferenceBudget, budget % 1024 == 0,
                  budget / 1024 >= activeAssets.count else {
                throw NativeFailure(message: "共享参考图预算无效。请重新选择参考图编码方式。")
            }
            guard hasQwen21TurboCheckpoint,
                  ["gpu", "auto"].contains(acceleration?.policy ?? "gpu"), profilePath.isEmpty,
                  acceleration?.manifest.isEmpty != false, acceleration?.sourceManifest.isEmpty != false,
                  let maximum = qwen21SharedReferenceCanvasPixelLimit else {
                throw NativeFailure(message: "共享参考图预算需要八步 Turbo 的 GPU 分阶段或流式加载。")
            }
            guard allowsQwen21SharedCanvas(width: width, height: height, systemJSON: systemJSON) else {
                if residency == "streamed", width == 1024, height == 1024 {
                    throw NativeFailure(message: "1024×1024 流式编辑需要 M5 16 GB、双 INT8 ConvRot、1–3 张参考图、Tiny VAE 最终解码和最低权重占用。请关闭预览。使用 LoRA 时限单图和一个已支持的 People Studio 适配器。")
                }
                throw NativeFailure(message: "当前 Turbo 加载方式的共享参考图预算要求宽高各不超过 2048 像素，总画布不超过 \(maximum) 像素。")
            }
        }
        if modelID == "qwen-image-2.1", residency == "streamed" {
            _ = try qwen21WeightCacheBytes()
            let maxSide = qwen21ConvrotStreamingMaxSide
            if operation == "image.edit", !supportsQwen21ConvrotStreaming {
                throw NativeFailure(message: "Qwen 流式编辑需要八步 Turbo ConvRot 权重与共享参考图预算。")
            }
            guard supportsQwen21ConvrotStreaming,
                  usesQwen21SharedReferenceBudget || (activeAssets.isEmpty && width <= maxSide && height <= maxSide) else {
                let guidance = hasQwen21TurboCheckpoint && maxSide == 512
                    ? "启用 Tiny VAE 最终解码后可使用 1024×1024。" : "请调整尺寸或切换常驻加载。"
                throw NativeFailure(message: "当前 Qwen ConvRot 流式文生图最高支持 \(maxSide)×\(maxSide)。" + guidance)
            }
            guard !usesANE, profilePath.isEmpty, activeLoRAs.isEmpty || supportsQwen21StreamedEditLoRA,
                  !promptEnhance, qwen21DiTCache == "off",
                  !qwen21DiTW8A8, !qwen21DiTSmoothQuantConvRot else {
                throw NativeFailure(message: "Qwen ConvRot 流式加载使用 GPU，请关闭 ANE、提示词增强和额外的 DiT 缓存。LoRA 仅支持 1024×1024 单图编辑中的一个 People Studio 适配器。")
            }
        }
        if usesPublicStreaming {
            guard publicStreamingModel else {
                throw NativeFailure(message: "当前模型尚未加入 public 流式加载目录，请选择 Off。")
            }
            guard activeLoRAs.isEmpty else {
                throw NativeFailure(message: "public 流式加载首版暂不支持 LoRA，请选择 Off 或移除 LoRA。")
            }
            guard (acceleration?.policy ?? (profilePath.isEmpty ? "gpu" : "profile")) == "gpu",
                  acceleration?.compileGPU != true, profilePath.isEmpty else {
                throw NativeFailure(message: "public 流式加载首版仅支持纯 GPU；ANE 请先选择 Off。")
            }
            if let issue = ltxPublicStreamingIssue { throw NativeFailure(message: issue) }
            guard activeAssets.isEmpty, !audio else {
                throw NativeFailure(message: "public 流式加载首版仅支持无输入、无音频的固定文生图/文生视频工作负载。")
            }
        }
        if modelID == "ltx-2.5-distilled" {
            guard ["auto", "c_metal", "cpp_mlx"].contains(ltxBackend) else {
                throw NativeFailure(message: "LTX 后端选择无效。")
            }
            try validateLTXVideoVAE()
            guard ["quality", "sol", "fast_approx"].contains(ltxAccelerationMode) else {
                throw NativeFailure(message: "LTX 加速模式无效。")
            }
            guard width % 64 == 0, height % 64 == 0 else {
                throw NativeFailure(message: "LTX 2.5 的宽高必须是 64 的倍数。")
            }
            guard steps == Self.ltxSteps else {
                throw NativeFailure(message: "LTX 2.5 Distilled 固定使用 8+3，共 11 步。")
            }
            guard frames >= 9, frames % 8 == 1 else {
                throw NativeFailure(message: "LTX 2.5 帧数必须满足 8n+1，例如 97 或 121 帧。")
            }
            guard fps == Self.ltxFPS else {
                throw NativeFailure(message: "LTX 2.5 Distilled 当前固定使用 24 FPS。")
            }
            if ltxBackend == "cpp_mlx" && operation == "video.image" {
                throw NativeFailure(message: "LTX C++/MLX 当前只支持文生视频；图生视频请选择 C/Metal。")
            }
            if ltxBackend == "cpp_mlx" && acceleration?.policy == "gpu_ane" {
                throw NativeFailure(message: "LTX C++/MLX 当前使用纯 GPU；启用 ANE 前请选择 C/Metal。")
            }
            if residency == "streamed", !usesPublicStreaming, profilePath.isEmpty {
                let physical = Self.ltxPhysicalMemory(systemJSON: systemJSON)
                guard physical > UInt64(8) << 30 else {
                    throw NativeFailure(message: "LTX 分块加载最低需要 8 GiB 采样预算，文本编码、VAE 和系统还需要额外空间。当前内存不足，请选择其他模型。")
                }
                let budget = UInt64(ltxStreamingBudgetGiB(physicalMemory: physical)) << 30
                let samplingFrames = frames + (operation == "video.keyframes" ? 8 : 0)
                let activationReservation = (UInt64(4) << 30) + UInt64(width * height * samplingFrames) * 128
                guard ltxBackend == "cpp_mlx" || activationReservation < budget else {
                    throw NativeFailure(message: "当前尺寸和帧数的 LTX 采样预算不足，请减小画幅或缩短视频。")
                }
            }
            if operation == "video.keyframes" {
                guard firstKeyframe != nil, lastKeyframe != nil else {
                    throw NativeFailure(message: "首尾帧视频需要分别选择一张首帧和一张尾帧图片。")
                }
                guard ltxBackend != "cpp_mlx", ltxAccelerationMode == "quality", !usesPublicStreaming,
                      profilePath.isEmpty, (acceleration?.policy ?? "gpu") == "gpu" else {
                    throw NativeFailure(message: "LTX 首尾帧当前使用 GPU、C/Metal 和画质优先设置；请关闭公共流式档位与 ANE。")
                }
            }
            if ltxAccelerationMode != "quality" {
                guard ltxBackend != "cpp_mlx" else {
                    throw NativeFailure(message: "LTX Sol 近似加速当前只支持 C/Metal。")
                }
                let latentFrames = (frames - 1) / 8 + 1
                let stage2Rows = latentFrames * (width / 32) * (height / 32)
                guard stage2Rows <= 4096 else {
                    throw NativeFailure(message: "LTX Sol 近似加速当前最多支持 4096 个 Stage-2 视频 token；720p 请使用画质优先模式。")
                }
            }
        }
        guard !audio || model.canGenerateAudio else { throw NativeFailure(message: "当前执行器尚未开放音频输出，请关闭音频。") }
        guard (1...50).contains(steps) else { throw NativeFailure(message: "采样步数需为 1–50，当前模型默认 \(model.default_steps) 步。") }
        if ["z-image-turbo", "z-image-turbo-gguf"].contains(modelID) {
            guard (residency == "resident" || (modelID == "z-image-turbo" && residency == "streamed")), frames == 1, !audio else {
                throw NativeFailure(message: "Z-Image-Turbo 支持常驻或 BF16 / INT8 流式加载，每次生成单张图片。")
            }
            if residency == "streamed" {
                if let conflict = zImageStreamingConflict() { throw NativeFailure(message: conflict) }
                let budgets = zImageStreamingBudgets(systemJSON: systemJSON ?? NativeEngine.system())
                guard budgets.contains(zImageStreamingBudgetGiB) else {
                    let choices = budgets.dropFirst().map(String.init).joined(separator: "、")
                    throw NativeFailure(message: "请选择自动预算，或选择 \(choices) GiB。")
                }
            }
            guard activeLoRAs.allSatisfy({ $0.role == "transformer" }) else {
                throw NativeFailure(message: "Z-Image LoRA 仅支持 transformer 角色。")
            }
        }
        if modelID == "seedvr2-3b" {
            guard steps == 1, ["resident", "component_staged"].contains(residency), !audio else {
                throw NativeFailure(message: "SeedVR2 固定使用单步 GPU 超分，可选常驻或分阶段驻留；当前不保留音轨。")
            }
            guard activeAssets.count == 1 else { throw NativeFailure(message: "请选择一份参与超分的源图片或源视频。") }
            if operation == "image.upscale" {
                guard frames == 1, activeAssets[0].mediaKind == "image" else { throw NativeFailure(message: "图像超分需要一张源图片。") }
            } else {
                guard (2...121).contains(frames), activeAssets[0].mediaKind == "video" else { throw NativeFailure(message: "视频超分需要 2–121 帧的源视频。") }
                if let sourceFrames = activeAssets[0].frames, sourceFrames != frames { throw NativeFailure(message: "请使用完整源帧数 \(sourceFrames)，不会自动截帧。") }
                if let sourceFPS = activeAssets[0].fps, sourceFPS != fps { throw NativeFailure(message: "请使用源 FPS \(sourceFPS)，不会自动改变帧率。") }
            }
        }
        guard (1...120).contains(fps) else { throw NativeFailure(message: "帧率超出支持范围。") }
        if !randomSeed { _ = try fixedSeed() }
        guard strength.isFinite, (0...1).contains(strength) else { throw NativeFailure(message: "图像强度需为 0–1。") }
        if operation == "image.transform" && activeAssets.count != 1 { throw NativeFailure(message: "请选择一张原图。") }
        let editLimit = model.max_images ?? 8
        if operation == "image.edit" && (activeAssets.isEmpty || activeAssets.count > editLimit) {
            throw NativeFailure(message: "参考编辑需要 1–\(editLimit) 张有序参考图。")
        }
        if operation == "video.image" && activeAssets.count != 1 { throw NativeFailure(message: "视频首帧模式需要一张首帧图片。") }
        if operation == "video.keyframes" && !(1...2).contains(activeAssets.count) { throw NativeFailure(message: "关键帧模式需要一张首帧，或首尾两张图片。") }
        if operation == "video.keyframes", firstKeyframe == nil { throw NativeFailure(message: "请先选择首帧图片。") }
        if activeAssets.contains(where: { $0.mediaKind == "image" }) {
            guard model.inputs?.contains("image") != false else {
                throw NativeFailure(message: "当前模型不支持图片输入。")
            }
        }
        if let max = model.max_images, activeAssets.count > max { throw NativeFailure(message: "当前模型最多接受 \(max) 张输入图片。") }
        if !activeLoRAs.isEmpty && model.supports_lora != true { throw NativeFailure(message: "当前模型不支持 LoRA。") }
        if !activeLoRAs.allSatisfy(canUseLoRA) { throw NativeFailure(message: "存在与当前模型安装不兼容的 LoRA。") }
        if hasQwen21TurboCheckpoint {
            guard steps == 8, !hasQwen21TurboAdapter, !promptEnhance, qwen21DiTCache == "off" else {
                throw NativeFailure(message: "Qwen Image 2.1 Turbo 使用固定 8 步，需关闭六步 Viggle、提示词增强和 DiT 缓存。")
            }
        }
        if modelID == "qwen-image-2.1", !activeLoRAs.isEmpty {
            if hasQwen21TurboAdapter {
                guard qwen21TurboLoRA != nil else { throw NativeFailure(message: "六步 Viggle 需单独启用一个适配器，不能与其他 LoRA 混用。") }
                let issues = qwen21TurboConfigurationIssues
                guard issues.isEmpty else { throw NativeFailure(message: issues.joined(separator: "；") + "。请应用 Turbo 快速设置。") }
                guard operation != "image.edit" || activeAssets.count <= 3 else { throw NativeFailure(message: "Qwen 2.1 六步 LoRA 编辑最多支持 3 张参考图；更多参考图请关闭 LoRA。") }
            } else {
                guard !blocksOrdinaryQwenLoRA, activeLoRAs.count <= 8 else {
                    throw NativeFailure(message: "当前 Qwen 安装或适配器数量不支持普通 LoRA。")
                }
                guard hasQwen21TurboCheckpoint ? steps == 8 : (20...40).contains(steps) else {
                    throw NativeFailure(message: "普通 Qwen LoRA 需沿用当前模型的采样步数。")
                }
                // Shared canvases and the streamed adapter policy were validated above.
                guard (width == 512 && height == 512) || usesQwen21SharedReferenceBudget else {
                    throw NativeFailure(message: "普通 Qwen LoRA 需要 512×512 画布。")
                }
                if qwen21DiTCache != "off" || promptEnhance || residency == "streamed" {
                    guard activeLoRAs.count == 1, activeAssets.count <= 3 else {
                        throw NativeFailure(message: "多 LoRA 或四张以上参考图需要纯 GPU、关闭额外缓存和提示词增强，并使用标准参考编码。")
                    }
                }
                guard ["auto", "inference_time"].contains(loraStrategy) else { throw NativeFailure(message: "普通 Qwen LoRA 使用运行时加载，请选择自动或运行时加载。") }
                guard (acceleration?.policy ?? (profilePath.isEmpty ? "gpu" : "profile")) == "gpu", profilePath.isEmpty else {
                    throw NativeFailure(message: "普通 Qwen LoRA 当前仅支持纯 GPU，请关闭 ANE 与设备配置。")
                }
            }
            guard activeLoRAs.allSatisfy({ $0.role == "transformer" }) else {
                throw NativeFailure(message: "Qwen LoRA 仅支持 Transformer 角色。")
            }
        }
        if let reason = qwen21ReferenceSizeIssue { throw NativeFailure(message: reason + " 可一键恢复标准 1024，其他参数保持不变。") }
        if qwen21DiTSmoothQuantConvRot, let reason = qwen21DiTSmoothQuantConvRotIssue(systemJSON: systemJSON) { throw NativeFailure(message: reason) }
        if qwen21DiTW8A8, let reason = qwen21DiTW8A8Issue(systemJSON: systemJSON) { throw NativeFailure(message: reason) }
        guard Qwen21DiTCacheMode(rawValue: qwen21DiTCache) != nil else { throw NativeFailure(message: "DiT 缓存档位无效，请选择关闭、保守、均衡或快速。") }
        if qwen21DiTCache != "off", let reason = qwen21DiTCacheIssue(systemJSON: systemJSON) { throw NativeFailure(message: reason) }
        if modelID == "z-image-turbo-gguf" && residency != "resident" {
            throw NativeFailure(message: "GGUF 当前只支持原生 MLX 常驻模式，请将模型驻留改为 resident。")
        }
        guard ["auto", "disk_premerge", "in_memory_merge", "inference_time"].contains(loraStrategy) else {
            throw NativeFailure(message: "不支持的 LoRA 执行策略：\(loraStrategy)")
        }
        if !activeLoRAs.isEmpty, let supported = model.lora_strategies,
           loraStrategy != "auto" && !supported.contains(loraStrategy) {
            throw NativeFailure(message: "当前模型不支持 LoRA 执行策略：\(loraStrategy)")
        }
        for lora in activeLoRAs {
            guard FileManager.default.fileExists(atPath: lora.path) else { throw NativeFailure(message: "找不到 LoRA 文件：\(lora.path)") }
            guard lora.strength.isFinite, (-8...8).contains(lora.strength) else { throw NativeFailure(message: "LoRA 强度需为 -8–8。") }
            guard ["transformer", "text_encoder", "refiner"].contains(lora.role) else { throw NativeFailure(message: "不支持的 LoRA 角色。") }
        }
        for asset in activeAssets { try validateInputFile(asset) }
        if modelID == "qwen-image-2.1" && promptEnhance {
            guard operation == "image.generate" || (operation == "image.edit" && promptEnhanceEditExperimental) else {
                throw NativeFailure(message: "PE-I2I 需要显式开启实验性 FP32 视觉；编辑质量尚未通过验收。")
            }
            guard FileManager.default.fileExists(atPath: URL(fileURLWithPath: promptEnhancerPath).appendingPathComponent("system_prompt.txt").path),
                  FileManager.default.fileExists(atPath: URL(fileURLWithPath: promptEnhancerPath).appendingPathComponent("tokenizer.json").path) else {
                throw NativeFailure(message: operation == "image.edit"
                    ? "请选择完整的 Qwen-Image-2.1 PE-I2I 模型安装目录。"
                    : "请选择完整的 Qwen-Image-2.1 PE-T2I 模型安装目录。")
            }
        }
    }
    func fixedSeed() throws -> Int {
        guard let value = Int(seedText), (0...2147483647).contains(value) else { throw NativeFailure(message: "种子需为 0–2147483647 的整数。") }
        return value
    }
    func request(output: URL, systemJSON: String? = nil,
                 random: () -> Int = { Int.random(in: 0...2147483647) }) throws -> NativeRequest {
        let model = StudioModel.catalog().first { $0.id == modelID }
        guard let model, model.executor else { throw NativeFailure(message: "当前模型没有可用执行器。") }
        try validate(model: model, systemJSON: systemJSON)
        if isRelayVSR, let source = activeAssets.first {
            let video = operation == "video.upscale"
            var request = NativeRequest(prompt: "", output: output.path)
            request.model = modelID
            request.operation = operation
            request.width = source.width * 2
            request.height = source.height * 2
            request.frames = video ? 0 : 1
            request.fps = 0
            request.steps = 1
            request.seed = 42
            request.audio = video && audio
            request.residency = "streamed"
            request.inputs = [NativeInput(kind: source.mediaKind, role: "source", path: source.path, strength: nil)]
            return request
        }
        var request = NativeRequest(prompt: modelID == "seedvr2-3b" ? "" : prompt, output: output.path)
        request.model = modelID; request.operation = operation
        if hasQwen21TurboCheckpoint { request.model_variant = "qwen-image-2.1-turbo" }
        request.width = width; request.height = height; request.steps = steps
        request.seed = randomSeed ? random() : try fixedSeed()
        request.frames = frames; request.fps = fps; request.audio = audio
        if modelID == "ltx-2.5-distilled" {
            request.ltx_backend = ltxBackend
            request.ltx_video_vae = ltxVideoVAE
            if ltxVideoVAE == "prunavaed" {
                try validateLTXVideoVAE()
                request.ltx_video_vae_path = resolvedPrunaVAEPath
                request.allow_approximation = true
            }
            if residency == "streamed" {
                request.memory_budget_bytes = UInt64(ltxStreamingBudgetGiB(
                    physicalMemory: Self.ltxPhysicalMemory(systemJSON: systemJSON))) << 30
            }
            request.ltx_fast_av = ltxBackend != "cpp_mlx" && acceleration?.policy != "gpu_ane" && ltxFastAV
            request.ltx_video_attention_batch = ltxBatchAvailable && ltxVideoAttentionBatch
            if ltxAccelerationMode != "quality" {
                request.allow_approximation = true
                request.ltx_sol_stage2 = true
                request.ltx_sol_tau = 1.0
                request.ltx_sol_dense_edge_blocks = 1
                request.ltx_sol_dense_edge_steps = 0
                if ltxAccelerationMode == "fast_approx" {
                    request.ltx_stage2_text_rows = 256
                }
            }
        }
        request.dynamic_text = dynamicText; request.residency = residency
        if modelID == "seedvr2-3b", var config = seedvr2VAE {
            // The decoder sink writes video frames. Still-image export keeps
            // the established alpha-preserving PNG path.
            if operation == "image.upscale" { config.decoder = "buffered"; config.encoder = "buffered" }
            request.seedvr2_vae = config
        }
        request.prompt_enhance = modelID == "qwen-image-2.1" && promptEnhance
        request.prompt_enhance_edit_experimental = modelID == "qwen-image-2.1" &&
            operation == "image.edit" && promptEnhance && promptEnhanceEditExperimental
        request.prompt_enhancer_path = modelID == "qwen-image-2.1" && !promptEnhancerPath.isEmpty ? promptEnhancerPath : nil
        request.qwen21_dit_cache = modelID == "qwen-image-2.1" ? qwen21DiTCache : nil
        if supportsQwen21ConvrotStreaming && residency == "streamed" {
            let budget=try qwen21WeightCacheBytes()
            request.qwen21_stream_weight_budget_bytes = budget > 0 ? budget : nil
        }
        // Omit the inactive extension so the existing Runtime ANE worker wire stays compatible.
        request.qwen21_dit_w8a8 = modelID == "qwen-image-2.1" && qwen21DiTW8A8 ? true : nil
        request.qwen21_dit_smoothquant_convrot = modelID == "qwen-image-2.1" && qwen21DiTSmoothQuantConvRot ? true : nil
        if modelID == Qwen21Installation.modelID {
            if usesQwen21SharedReferenceBudget {
                request.qwen21_reference_pixel_budget = qwen21ReferencePixelBudget
            } else {
                request.qwen21_reference_size = effectiveQwen21ReferenceSize
            }
        }
        if hasQwen21ConvrotCheckpoint || usesQwen21SharedReferenceBudget { request.allow_approximation = true }
        request.tiny_vae = try tinyVAEConfiguration()
        if request.tiny_vae?.encoder == "tiny" || request.tiny_vae?.decoder == "tiny" { request.allow_approximation = true }
        if usesQwen21FastReferenceEncoding { request.allow_approximation = true }
        if qwen21DiTCache != "off" { request.allow_approximation = true }
        if modelID == "z-image-turbo", residency == "streamed", zImageStreamingBudgetGiB > 0 {
            request.memory_budget_bytes = UInt64(zImageStreamingBudgetGiB) << 30
        }
        request.lora_strategy = activeLoRAs.isEmpty ? "auto" : loraStrategy
        request.profile = profilePath.isEmpty ? nil : profilePath
        let acceleration = self.acceleration ?? (profilePath.isEmpty ? StudioAcceleration() : StudioAcceleration(policy: "profile"))
        if acceleration.policy == "gpu",
           modelID.hasPrefix("flux2-") || (usesImageAccelerationSettings && acceleration.compileGPU == false) {
            request.compile_gpu = acceleration.compileGPU
        }
        if acceleration.policy == "profile" {
            if request.profile != nil {
                request.execution = "profile"
                request.residency = nil
                request.memory_budget_bytes = nil
            }
        } else {
            request.profile = nil
            request.execution = acceleration.policy == "gpu_ane" && model.supports_gpu_ane != true
                ? "gpu" : acceleration.policy
            if acceleration.policy == "auto" {
                let requiredRows = AccelerationDiscovery.automaticBucket(
                    modelID: modelID, operation: operation, width: width, height: height,
                    steps: steps, residency: residency, hasInputs: !activeAssets.isEmpty)
                request.ane_manifest = requiredRows.flatMap {
                    AccelerationDiscovery.find(
                        modelPath: modelPath, preferred: acceleration.manifest,
                        cache: acceleration.coreMLCache.map { URL(fileURLWithPath: $0) },
                        minimumRows: (width / 16) * (height / 16) + 1,
                        requiredRows: $0, enforceAutomaticPolicy: true,
                        modelID: modelID, loras: activeLoRAs)?.manifest
                }
                request.allow_approximation = true
            }
            let imageLoRA = !activeLoRAs.isEmpty &&
                (modelID.hasPrefix("flux2-") || modelID == "z-image-turbo" ||
                 modelID == "z-image-turbo-gguf" || modelID == "qwen-image-2.1")
            // Automatic/profile selection must not guess that a base artifact
            // contains the active adapter. Explicit GPU+ANE is allowed only if
            // the selected manifest declares this exact adapter set; native
            // loading then verifies SHA-256 in addition to this App preflight.
            let loraManifestMatches = imageLoRA && loraStrategy != "inference_time" &&
                acceleration.policy == "gpu_ane" &&
                AccelerationDiscovery.manifestBinds(manifest: acceleration.manifest,
                                                    loras: activeLoRAs)
            let loraRequiresBaseGPU = imageLoRA && !usesRuntimeANE && (!loraManifestMatches || modelID == "qwen-image-2.1")
            if acceleration.policy == "gpu_ane" && model.supports_gpu_ane == true && !loraRequiresBaseGPU && !usesRuntimeANE {
                guard !acceleration.manifest.isEmpty else { throw NativeFailure(message: "请在模型中心选择已编译的分区 manifest，或先预编译本地源分区。") }
                request.ane_manifest = acceleration.manifest; request.allow_approximation = true
                if modelID == "qwen-image-2.1",
                   try AccelerationDiscovery.qwen21ManifestUsesW8A8(acceleration.manifest) {
                    guard Qwen21LowMemoryANEHardware.isEligible(systemJSON: systemJSON ?? NativeEngine.system()) else {
                        throw NativeFailure(message: "Qwen 低内存 ANE 实验仅适用于 Apple M5 Pro、24 GiB 内存；请关闭此实验选项。")
                    }
                    guard operation == "image.generate", activeAssets.isEmpty,
                          width == 512, height == 512, steps >= 2,
                          residency == "component_staged", activeLoRAs.isEmpty,
                          !promptEnhance,
                          qwen21DiTCache == "off" || qualifiedQwen21StagedANECache(systemJSON: systemJSON) else {
                        throw NativeFailure(message: "Qwen 低内存 ANE 仅支持 512×512 文生图、至少 2 步和分阶段加载；请关闭参考图、LoRA与提示词增强。DiT 缓存另需 20–40 步并关闭设备配置。")
                    }
                    request.qwen21_w8a8 = true
                    request.qwen21_staged_fast = acceleration.qwen21W8A8 == true
                    request.hybrid_mlp_mode = "base_fused"
                }
            }
            // A base Core ML artifact does not contain an active LoRA delta.
            // Keep App requests safe and usable by selecting the native GPU path
            // before the manifest guard; direct native gpu_ane requests remain
            // fail-closed in the model executor.
            if loraRequiresBaseGPU {
                request.execution = "gpu"
                request.ane_manifest = nil
            }
        }
        request.inputs = activeAssets.map { asset in
            let role: String
            switch operation {
            case "image.upscale", "video.upscale": role = "source"
            case "image.transform": role = "init_image"
            case "video.image": role = "first_frame"
            case "video.keyframes": role = asset.id == initImageID ? "first_frame" : "last_frame"
            default: role = "reference"
            }
            return NativeInput(kind: asset.mediaKind, role: role, path: asset.path,
                               strength: (operation == "image.transform" || operation == "video.image" ||
                                   (modelID == "ltx-2.5-distilled" && operation == "video.keyframes")) ? strength : nil)
        }
        request.loras = activeLoRAs.isEmpty ? nil : activeLoRAs.map { NativeLoRA(path: $0.path, strength: $0.strength, role: $0.role) }
        if modelID == "qwen-image-2.1", !activeLoRAs.isEmpty { request.lora_strategy = "inference_time" }
        if qwen21TurboLoRA != nil && !usesRuntimeANE {
            // The qualified six-step schedule is explicitly approximate. Base
            // Qwen ANE partitions do not include the adapter's weight delta.
            request.execution = "gpu"; request.profile = nil; request.ane_manifest = nil
            request.allow_approximation = true
            request.lora_strategy = "inference_time"
        }
        if modelID == "wan2.1-1.3b-qad" && !activeLoRAs.isEmpty { request.execution = "gpu" }
        if usesRuntimeANE {
            guard RuntimeImageWorker.hardwareEligible(systemJSON: systemJSON ?? NativeEngine.system()) else {
                throw NativeFailure(message: "Runtime 实验当前仅验收 Apple M4 Pro、48 GiB 内存，请改用 GPU。")
            }
            guard let descriptor = acceleration.runtimeDescriptor, !descriptor.isEmpty else {
                throw NativeFailure(message: "请先准备本机 Runtime 实验描述。")
            }
            request.execution = "gpu_ane"; request.profile = nil
            request.ane_manifest = descriptor; request.allow_approximation = true
            request.hybrid_mlp_mode = "runtime"; request.qwen21_w8a8 = false
            request.fps = 24
            request.lora_strategy = activeLoRAs.isEmpty ? "auto" : "inference_time"
        }
        return request
    }
}

/// Serial import keeps provider order stable. Source files are never removed;
/// a draft removes bindings only, so jobs and their original-image snapshots
/// keep immutable inputs even after a draft is cleared, resized or reordered.
actor StudioAssetImporter {
    struct Preparation: Sendable {
        var asset: StudioAsset
        var createdDerivative: URL?
    }
    let directory: URL
    init(directory: URL) { self.directory = directory }
    func importFile(_ url: URL) throws -> StudioAsset {
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        let sourceURL = url.resolvingSymlinksInPath()
        guard let source = CGImageSourceCreateWithURL(sourceURL as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary) else { throw NativeFailure(message: "无法读取图片：\(url.lastPathComponent)") }
        return try stage(source: source, name: url.lastPathComponent, sourceURL: sourceURL, data: nil)
    }
    func importData(_ data: Data) throws -> StudioAsset {
        guard let source = CGImageSourceCreateWithData(data as CFData, [kCGImageSourceShouldCache: false] as CFDictionary) else { throw NativeFailure(message: "剪贴板不包含可解码的图片。") }
        return try stage(source: source, name: "粘贴图片", sourceURL: nil, data: data)
    }
    func importVideoFile(_ url: URL, preserveTiming: Bool = false, selfContained: Bool = false) async throws -> StudioAsset {
        guard url.isFileURL else { throw NativeFailure(message: "请选择或拖入本地视频文件。") }
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        let sourceURL = url.resolvingSymlinksInPath()
        let restrictions: [String: Any]? = selfContained
            ? [AVURLAssetReferenceRestrictionsKey: NSNumber(value: AVAssetReferenceRestrictions.forbidAll.rawValue)] : nil
        let asset = AVURLAsset(url: sourceURL, options: restrictions)
        if selfContained {
            for track in try await asset.load(.tracks) {
                guard try await track.load(.isSelfContained) else {
                    throw NativeFailure(message: "请上传包含完整音视频轨道的文件。")
                }
            }
        }
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw NativeFailure(message: "视频文件中没有视频轨：\(url.lastPathComponent)")
        }
        let naturalSize = try await track.load(.naturalSize)
        let transform = try await track.load(.preferredTransform)
        let rate = try await track.load(.nominalFrameRate)
        // Another track, such as audio, can extend beyond the last video frame.
        let duration = try await track.load(.timeRange).duration
        var size = naturalSize
        if preserveTiming, let format = try await track.load(.formatDescriptions).first {
            let coded = CMVideoFormatDescriptionGetDimensions(format)
            if coded.width > 0, coded.height > 0 {
                size = CGSize(width: Int(coded.width), height: Int(coded.height))
            }
        }
        let oriented = CGRect(origin: .zero, size: size).applying(transform)
        let seconds = CMTimeGetSeconds(duration)
        guard rate.isFinite, seconds.isFinite, seconds > 0,
              oriented.width.isFinite, oriented.height.isFinite,
              abs(oriented.width) <= 16_777_216, abs(oriented.height) <= 16_777_216 else {
            throw NativeFailure(message: "视频帧率、时长或尺寸元数据无效。")
        }
        let width = Int(abs(oriented.width).rounded()), height = Int(abs(oriented.height).rounded())
        let frameEstimate = seconds * Double(rate)
        if preserveTiming {
            guard (1...2048).contains(width), (1...2048).contains(height) else {
                throw NativeFailure(message: "RelayVSR 2× 支持宽高各不超过 2048 像素的源视频。")
            }
        } else {
            guard width > 0, height > 0, width * height <= 16_777_216, rate >= 1, rate <= 120,
                  abs(Double(rate) - Double(rate.rounded())) < 0.0001,
                  (2.0...121.0).contains(frameEstimate.rounded()) else {
                throw NativeFailure(message: "SeedVR2 视频超分需要 2–121 帧、整数源 FPS 的短视频。")
            }
        }
        let fps = rate > 0 && rate <= 120 ? Int(rate.rounded()) : nil
        let frameCount = frameEstimate >= 1 && frameEstimate < Double(Int32.max) ? Int(frameEstimate.rounded()) : nil
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let ext = sourceURL.pathExtension.isEmpty ? "mp4" : sourceURL.pathExtension
        let target = directory.appendingPathComponent("\(UUID().uuidString).\(ext)")
        do {
            try Task.checkCancellation()
            try FileManager.default.copyItem(at: sourceURL, to: target)
            try Task.checkCancellation()
        } catch {
            try? FileManager.default.removeItem(at: target)
            throw error
        }
        return StudioAsset(path: target.path, name: url.lastPathComponent, width: width, height: height,
                           kind: "video", frames: frameCount, fps: fps)
    }
    func prepare(asset: StudioAsset, preset: ReferenceImagePreparation) throws -> Preparation {
        try Task.checkCancellation()
        let original = asset.originalImage
        let rendered = try ReferenceImagePreparationRenderer.render(source: URL(fileURLWithPath: original.path), preset: preset)
        var prepared = asset
        prepared.original = StudioAssetOriginal(path: original.path, name: original.name,
            width: rendered.originalWidth, height: rendered.originalHeight)
        prepared.preparation = preset
        prepared.width = rendered.width; prepared.height = rendered.height
        if let data = rendered.png {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let target = directory.appendingPathComponent("\(UUID().uuidString).png")
            do {
                // A fresh immutable path leaves earlier in-flight inputs and
                // undo snapshots intact. Never overwrite the original file.
                try data.write(to: target, options: .atomic)
                try Task.checkCancellation()
                prepared.path = target.path
                return Preparation(asset: prepared, createdDerivative: target)
            } catch {
                try? FileManager.default.removeItem(at: target)
                throw error
            }
        }
        prepared.path = original.path; prepared.name = original.name
        return Preparation(asset: prepared, createdDerivative: nil)
    }
    func discardPreparations(_ preparations: [Preparation]) {
        for preparation in preparations {
            guard let url = preparation.createdDerivative,
                  url.deletingLastPathComponent().standardizedFileURL == directory.standardizedFileURL else { continue }
            try? FileManager.default.removeItem(at: url)
        }
    }
    func discard(_ assets: [StudioAsset]) {
        for asset in assets where URL(fileURLWithPath: asset.path).deletingLastPathComponent().standardizedFileURL == directory.standardizedFileURL {
            try? FileManager.default.removeItem(atPath: asset.path)
        }
    }
    private func stage(source: CGImageSource, name: String, sourceURL: URL?, data: Data?) throws -> StudioAsset {
        guard CGImageSourceGetCount(source) == 1 else { throw NativeFailure(message: "\(name)：请先导出动画或多页图片中的单帧。") }
        guard let info = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = info[kCGImagePropertyPixelWidth] as? Int, let height = info[kCGImagePropertyPixelHeight] as? Int,
              width > 0, height > 0, Double(width) * Double(height) <= 80_000_000 else { throw NativeFailure(message: "图片过大或尺寸无效；首版导入上限为 8000 万像素。") }
        guard CGImageSourceCreateThumbnailAtIndex(source, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: 128] as CFDictionary) != nil else { throw NativeFailure(message: "图片已损坏：\(name)") }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let ext = CGImageSourceGetType(source).flatMap { UTType($0 as String)?.preferredFilenameExtension } ?? "img"
        let target = directory.appendingPathComponent("\(UUID().uuidString).\(ext)")
        if let sourceURL { try FileManager.default.copyItem(at: sourceURL, to: target) }
        else if let data { try data.write(to: target, options: .atomic) }
        let orientation = info[kCGImagePropertyOrientation] as? Int ?? 1
        let displayedWidth = (5...8).contains(orientation) ? height : width
        let displayedHeight = (5...8).contains(orientation) ? width : height
        return StudioAsset(path: target.path, name: name, width: displayedWidth, height: displayedHeight,
            original: StudioAssetOriginal(path: target.path, name: name, width: displayedWidth, height: displayedHeight),
            preparation: .original)
    }
}

enum Qwen21AnnotationTool: String, CaseIterable, Sendable { case ellipse, brush }
enum Qwen21AnnotationOutput: String, Sendable { case annotatedImage, separateMask }
struct Qwen21AnnotationStroke: Sendable {
    var tool: Qwen21AnnotationTool
    // Coordinates are normalized to the displayed image, top-left origin.
    var points: [CGPoint]
    var width: Double = 0.012
}
enum Qwen21AnnotationRenderer {
    static func render(source: URL, strokes: [Qwen21AnnotationStroke],
                       output: Qwen21AnnotationOutput = .annotatedImage) throws -> Data {
        guard !strokes.isEmpty, strokes.count <= 100,
              strokes.allSatisfy({ stroke in
                  (1...4096).contains(stroke.points.count) && stroke.width.isFinite &&
                  (0.002...0.1).contains(stroke.width) &&
                  (stroke.tool != .ellipse || (stroke.points.count >= 2 &&
                    stroke.points.first!.x != stroke.points.last!.x && stroke.points.first!.y != stroke.points.last!.y)) &&
                  stroke.points.allSatisfy { $0.x.isFinite && $0.y.isFinite && (0...1).contains($0.x) && (0...1).contains($0.y) }
              }) else { throw NativeFailure(message: "无效或过多的标注，请减少笔画后重试。") }
        guard let source = CGImageSourceCreateWithURL(source as CFURL, nil),
              CGImageSourceGetCount(source) == 1,
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: 2048
              ] as CFDictionary),
              let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: image.width, height: image.height,
                bitsPerComponent: 8, bytesPerRow: image.width * 4, space: space,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
        else { throw NativeFailure(message: "无法读取标注原图。") }
        let w = CGFloat(image.width), h = CGFloat(image.height)
        let bounds = CGRect(x: 0, y: 0, width: w, height: h)
        if output == .separateMask {
            // A mask is an opaque visual reference, never the source's alpha.
            context.setFillColor(CGColor(colorSpace: space, components: [0, 0, 0, 1])!)
            context.fill(bounds)
        } else { context.draw(image, in: bounds) }
        let ink = CGColor(colorSpace: space, components: output == .separateMask ? [1, 1, 1, 1] : [1, 0, 0, 1])!
        context.setStrokeColor(ink)
        context.setFillColor(ink)
        context.setLineCap(.round); context.setLineJoin(.round)
        for stroke in strokes {
            let points = stroke.points.map { CGPoint(x: $0.x * w, y: (1 - $0.y) * h) }
            let thickness = CGFloat(stroke.width) * min(w, h)
            context.setLineWidth(thickness)
            if stroke.tool == .ellipse {
                guard let a = points.first, let b = points.last, a != b else { continue }
                let rect = CGRect(x: min(a.x, b.x), y: min(a.y, b.y),
                                  width: abs(a.x-b.x), height: abs(a.y-b.y))
                if output == .separateMask { context.fillEllipse(in: rect) }
                else { context.strokeEllipse(in: rect) }
            } else if points.allSatisfy({ $0 == points[0] }) {
                context.fillEllipse(in: CGRect(x: points[0].x-thickness/2, y: points[0].y-thickness/2,
                                               width: thickness, height: thickness))
            } else {
                context.beginPath(); context.addLines(between: points); context.strokePath()
            }
        }
        let data = NSMutableData()
        guard let result = context.makeImage(),
              let destination = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil)
        else { throw NativeFailure(message: "无法创建标注 PNG。") }
        CGImageDestinationAddImage(destination, result, nil)
        guard CGImageDestinationFinalize(destination) else { throw NativeFailure(message: "保存标注失败。") }
        return data as Data
    }
}

struct Qwen21CanvasPreset: Identifiable {
    let id: String
    let width: Int
    let height: Int
    var title: String { "\(id) · \(width) × \(height)" }
    // Exact aligned sizes recommended by the official Qwen-Image-2.1 README.
    static let recommended: [Qwen21CanvasPreset] = [
        .init(id: "1:1", width: 2048, height: 2048),
        .init(id: "4:3", width: 2400, height: 1792),
        .init(id: "3:4", width: 1792, height: 2400),
        .init(id: "3:2", width: 2528, height: 1696),
        .init(id: "2:3", width: 1696, height: 2528),
        .init(id: "16:9", width: 2752, height: 1536),
        .init(id: "9:16", width: 1536, height: 2752)
    ]
}

enum Qwen21PromptExample: String, CaseIterable {
    case transparent, extraction, rgbaEdit, maskEdit, annotatedEdit
    var title: String {
        switch self {
        case .transparent: return "透明文生图"
        case .extraction: return "提取主体（透明背景）"
        case .rgbaEdit: return "RGBA 图编辑"
        case .maskEdit: return "单独蒙版引导编辑"
        case .annotatedEdit: return "圈选 / 涂抹引导编辑"
        }
    }
    var referenceCount: Int { self == .transparent ? 0 : (self == .maskEdit ? 2 : 1) }
    var prompt: String {
        switch self {
        case .transparent:
            return "This is an RGBA image with transparency. A cute cartoon dragon sticker. The image has alpha channel and the background is transparent."
        case .extraction:
            return "Extract the main foreground subject from <image1>. Preserve its appearance and details. Remove the background and output an RGBA image with a transparent background."
        case .rgbaEdit:
            return "Change the foreground subject in <image1> to cobalt blue. Preserve its shape and details. Keep the transparent background and output an RGBA image with an alpha channel."
        case .maskEdit:
            return "Use <image2> as a spatial mask for <image1>: white marks the area to edit and black marks the area to preserve. Change the object inside the white region to matte red. Keep the rest of <image1> unchanged. Do not include the mask in the output."
        case .annotatedEdit:
            return "Change the object marked by the circle or painted annotation in <image1> to matte red. Remove the annotation from the final image. Keep the unmarked objects and background unchanged."
        }
    }
}

struct PreservedHistoryDraft: Codable, Identifiable {
    let id: UUID
    let draft: StudioDraft
    let imageUpscaleSource: String?

    init(draft: StudioDraft, imageUpscaleSource: String?) {
        id = UUID()
        self.draft = draft
        self.imageUpscaleSource = imageUpscaleSource
    }
}

@MainActor
final class StudioState: ObservableObject {
    @Published var draft = StudioDraft() {
        didSet {
            recordQwenEditOptimization(previous: oldValue)
            scheduleSave()
        }
    }
    @Published var message: String?
    @Published private(set) var streamingOptions: NativeStreamingOptions?
    @Published private(set) var streamingOptionsLoading = false
    @Published private(set) var streamingOptionsError: String?
    @Published private(set) var streamingInstallationGeneration: UInt64 = 0
    let hasPublicStreamingPresets = NativeEngine.publicStreamingCatalogHasRecords
    private var streamingQueryGeneration: UInt64 = 0
    private var streamingOptionsTask: Task<NativeStreamingOptions, Error>?
    typealias StreamingOptionsProvider = @Sendable (NativeRequestV2, URL?) async throws -> NativeStreamingOptions
    private let streamingOptionsProvider: StreamingOptionsProvider
    @Published var importing = false
    @Published private(set) var imageImportTask: Task<Void, Never>?
    @Published private(set) var cancellingImageImport = false
    var imageInputsBusy: Bool { importing || imageImportTask != nil }
    @Published private(set) var workspaceResetID = UUID()
    @Published private(set) var preservedHistoryDrafts: [PreservedHistoryDraft] = []
    @Published var saved = true
    private(set) var hasUnsavedEdits = false
    @Published var lastSeed: Int?
    let models: [StudioModel]
    let importer: StudioAssetImporter
    private let file: URL
    private let creationFile: URL
    private let qwenEditOptimizationsFile: URL
    private let preservedHistoryFile: URL
    private var preservedHistoryReadError: Error?
    private var creationDraft: StudioDraft?
    private var unreadableDrafts: Set<URL> = []
    private var qwenEditOptimizations: [String: QwenEditOptimization] = [:]
    private var qwenEditOptimizationsDirty = false
    private var changingInstallation = false
    private var saveTask: Task<Void, Never>?
    private var saveFailure: String?
    private struct AssetUndo {
        let assets: [StudioAsset]
        let initial: UUID?
        let last: UUID?
        let seedVR2Size: (operation: String, width: Int, height: Int)?
    }
    private var undoAssets: [AssetUndo] = []
    /// Importing may suspend while a provider or disk is slow. Only inputs that
    /// change the destination editing context invalidate a staged copy; typing
    /// a prompt or adjusting sampling settings remains safe during that wait.
    private struct AssetImportContext: Equatable {
        var workspaceResetID: UUID
        var modelID: String
        var modelPath: String
        var operation: String
        var assets: [StudioAsset]
        var initImageID: UUID?
        var lastImageID: UUID?
    }
    private var assetImportContext: AssetImportContext {
        AssetImportContext(workspaceResetID: workspaceResetID, modelID: draft.modelID, modelPath: draft.modelPath,
                           operation: draft.operation, assets: draft.assets, initImageID: draft.initImageID, lastImageID: draft.lastImageID)
    }
    private func validateAssetImportContext(_ context: AssetImportContext, additionalImages: Int = 0) throws {
        try Task.checkCancellation()
        guard context == assetImportContext else {
            throw NativeFailure(message: context.operation == "video.upscale"
                ? "超分设置或源视频已改变，请重新选择视频。"
                : "草稿的模型、编辑方式或参考图已改变，本次导入已取消。请重新选择图片。")
        }
        if additionalImages > 0, draft.assets.count + additionalImages > imageImportLimit {
            throw NativeFailure(message: "当前设置最多保留 \(imageImportLimit) 张输入图片，本次未导入。")
        }
    }
    init(directory: URL, models: [StudioModel] = StudioModel.catalog(), streamingOptionsProvider: StreamingOptionsProvider? = nil) {
        self.streamingOptionsProvider = streamingOptionsProvider ?? { request, modelURL in
            if ["z-image-turbo", "flux2-klein-4b"].contains(request.model) {
                return try await PublicImageQueries.options(request, modelURL: modelURL)
            }
            return try await NativeEngine.streamingOptions(request, modelURL: modelURL)
        }
        self.models = models
        file = directory.appendingPathComponent("studio-draft.json")
        creationFile = directory.appendingPathComponent("creation-draft.json")
        qwenEditOptimizationsFile = directory.appendingPathComponent("qwen-edit-optimizations.json")
        preservedHistoryFile = directory.appendingPathComponent("preserved-history-drafts.json")
        importer = StudioAssetImporter(directory: directory.appendingPathComponent("inputs"))
        if FileManager.default.fileExists(atPath: preservedHistoryFile.path) {
            do { preservedHistoryDrafts = try JSONDecoder().decode([PreservedHistoryDraft].self, from: Data(contentsOf: preservedHistoryFile)) }
            catch { preservedHistoryReadError = error; message = "无法读取保留的草稿。\(error.localizedDescription)" }
        }
        creationDraft = readState(StudioDraft.self, at: creationFile)
        creationDraft?.normalizeLTXTiming()
        if let active = readState(StudioDraft.self, at: file) {
            draft = active
        } else if let creationDraft, isCreationDraft(creationDraft) {
            draft = creationDraft
        } else if StudioDraft.prefersCompactStarter(physicalMemory: physicalMemoryBytes),
                  let compact = models.first(where: { $0.id == Qwen21Installation.modelID && $0.executor }) {
            draft.applyModelDefaults(compact)
            draft.width = StudioDraft.compactStarterSide(physicalMemory: physicalMemoryBytes)
            draft.height = draft.width
        } else {
            draft.applyLowMemoryLoadingDefault(physicalMemory: physicalMemoryBytes)
        }
        if let records = readState([String: QwenEditOptimization].self, at: qwenEditOptimizationsFile) {
            qwenEditOptimizations = records
        } else {
            // Migrate preferences from the last editor draft on existing installs.
            for legacy in [creationDraft, draft].compactMap({ $0 }) where legacy.modelID == Qwen21Installation.modelID {
                guard let key = Qwen21Installation.editOptimizationKey(at: legacy.modelPath) else { continue }
                if legacy.operation == "image.edit" {
                    qwenEditOptimizations[key] = QwenEditOptimization(draft: legacy)
                } else if legacy.operation == "image.generate" {
                    // Old drafts kept the editing-only encoding while composing text-to-image.
                    if legacy.qwen21ReferenceSize == 512 {
                        qwenEditOptimizations[key, default: QwenEditOptimization()].referenceSize = 512
                    }
                    if legacy.supportsQwen21ConvrotStreaming && legacy.hasQwen21TurboCheckpoint,
                       let bytes = try? legacy.qwen21WeightCacheBytes(), bytes > 0 {
                        qwenEditOptimizations[key, default: QwenEditOptimization()].weightCacheMiB = Int(bytes >> 20)
                    }
                }
            }
            qwenEditOptimizationsDirty = !qwenEditOptimizations.isEmpty
        }
        draft.normalizeLTXTiming()
        if draft.profilePath.isEmpty, draft.acceleration == nil || draft.acceleration?.policy == "auto" {
            var configuration = draft.acceleration ?? StudioAcceleration()
            configuration.policy = "gpu"; configuration.automaticVersion = 1; draft.acceleration = configuration
        }
        if draft.ltxStreamingDefaultVersion < 1 { draft.applyLTXStreamingDefault() }
        if draft.modelPaths["flux2-klein-4b"] == nil {
            draft.modelPaths["flux2-klein-4b"] = ProcessInfo.processInfo.environment["TURBOCIDER_FLUX_MODEL"]
                ?? UserDefaults.standard.string(forKey: "modelPath.flux2-klein-4b")
                ?? UserDefaults.standard.string(forKey: "TurboCiderNativeModelPath")
        }
        if draft.normalizeZImageResidency() {
            message = "此设备未启用当前权重的流式加载，已恢复常驻。"
            save()
        } else if draft.modelID == "z-image-turbo", draft.residency == "streamed",
                  !draft.zImageStreamingBudgets().contains(draft.zImageStreamingBudgetGiB) {
            draft.zImageStreamingBudgetGiB = 0
            message = "已改用自动采样预算，以匹配本机内存和当前权重。"
            save()
        }
        draft.normalizeQwen21CheckpointRecipe(preferStreaming: false)
    }
    var streamingQueryKey: String {
        // Include installation, prompt/token policy and every route input.
        // Exclude returned streaming state so publishing options cannot retrigger
        // the query indefinitely. This key remains local and is never logged.
        var value = draft
        value.streaming = StudioStreamingState()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let container = ["z-image-turbo", "flux2-klein-4b"].contains(draft.modelID) ? "cli_worker" : "embedded_app"
        let prefix = "\(NativeEngine.runtimeBuildIdentity())|\(container)|\(streamingInstallationGeneration)|"
        return prefix + ((try? encoder.encode(value)).map { String(decoding: $0, as: UTF8.self) } ?? "invalid")
    }
    var physicalMemoryBytes: UInt64 { ProcessInfo.processInfo.physicalMemory }
    var recommendedStreamingSelection: StudioStreamingSelection {
        let physical = streamingOptions?.device.physical_memory_bytes ?? physicalMemoryBytes
        let raw: StudioStreamingSelection
        switch physical / (1 << 30) {
        case ..<8: raw = .off
        case ..<10: raw = .tier8
        case ..<12: raw = .tier10
        case ..<16: raw = .tier12
        case ..<20: raw = .tier16
        default: raw = .tier20
        }
        guard let options = streamingOptions else { return .off }
        let eligible = options.targets.compactMap { item -> StudioStreamingSelection? in
            guard item.status == "available",
                  item.target_request_memory_bytes <= raw.targetBytes ?? 0 else { return nil }
            return StudioStreamingSelection.from(targetBytes: item.target_request_memory_bytes)
        }
        return eligible.max { ($0.targetBytes ?? 0) < ($1.targetBytes ?? 0) } ?? .off
    }
    func streamingOption(for selection: StudioStreamingSelection) -> NativeStreamingTargetOption? {
        guard let bytes = selection.targetBytes else { return nil }
        return streamingOptions?.targets.first { $0.target_request_memory_bytes == bytes }
    }
    var selectedStreamingTargetAvailable: Bool {
        selectedStreamingTargetIssue == nil
    }
    var selectedStreamingTargetIssue: String? {
        let selection = draft.streaming.selection
        guard selection != .off else { return nil }
        if let issue = draft.unsupportedPublicStreamingSelection { return issue }
        if streamingOption(for: selection)?.status == "available" { return nil }
        if streamingOptions?.query_status == "catalog_empty" || !hasPublicStreamingPresets {
            return "当前版本没有可选的公共校准内存档位。请关闭已选档位后继续。"
        }
        if streamingOptionsLoading { return "正在检查 \(selection.label) 是否可用。" }
        return "当前安装、设备或任务无法使用 \(selection.label)。请选择可用档位，或关闭该档位后继续。"
    }
    func invalidateStreamingInstallation() {
        streamingInstallationGeneration &+= 1
        streamingOptionsTask?.cancel()
        streamingOptions = nil; streamingOptionsError = nil; streamingOptionsLoading = false
    }
    func refreshStreamingOptions() async {
        streamingQueryGeneration &+= 1
        streamingOptionsTask?.cancel()
        let generation = streamingQueryGeneration
        let key = streamingQueryKey
        streamingOptions = nil
        streamingOptionsError = nil
        streamingOptionsLoading = false
        defer {
            if generation == streamingQueryGeneration { streamingOptionsLoading = false; streamingOptionsTask = nil }
        }
        guard draft.publicStreamingModel else {
            streamingOptions = nil
            streamingOptionsError = nil
            return
        }
        do {
            let request = try draft.streamingQueryRequest()
            streamingOptionsLoading = true
            streamingOptionsError = nil
            let modelURL = draft.modelPath.isEmpty ? nil : URL(fileURLWithPath: draft.modelPath)
            let provider = streamingOptionsProvider
            let task = Task { try await provider(request, modelURL) }
            streamingOptionsTask = task
            let options = try await withTaskCancellationHandler {
                try await task.value
            } onCancel: { task.cancel() }
            try Task.checkCancellation()
            guard generation == streamingQueryGeneration, key == streamingQueryKey else { return }
            streamingOptions = options
            draft.streaming.catalogRevision = options.catalog_revision
            draft.streaming.status = options.query_status
            if !draft.streaming.userSelected {
                // An available streaming card is not evidence that resident
                // execution needs streaming. Keep first use explicitly Off.
                draft.streaming.selection = .off
            }
        } catch is CancellationError {
            // A cancelled query must not publish availability for an old draft.
        } catch {
            guard generation == streamingQueryGeneration, key == streamingQueryKey else { return }
            streamingOptionsError = error.localizedDescription
        }
    }
    func setStreamingSelection(_ selection: StudioStreamingSelection) {
        draft.streaming.selection = selection
        draft.streaming.userSelected = true
        draft.streaming.catalogRevision = streamingOptions?.catalog_revision
        if selection == .off {
            draft.streaming.status = "off"
        } else if let option = streamingOption(for: selection) {
            draft.streaming.status = option.status == "available"
                ? "available" : (option.reason_code ?? option.status)
        } else {
            draft.streaming.status = "unknown"
        }
    }
    func setZImageResidency(_ value: String) {
        draft.residency = value
        guard value == "streamed", draft.modelID == "z-image-turbo",
              draft.zImageVariant?.id == "int8-convrot" else { return }
        // A saved public tier cannot execute INT8 and must not shadow the
        // device-qualified residency route when the user selects it.
        if draft.streaming.selection != .off { setStreamingSelection(.off) }
        if !draft.zImageStreamingBudgets().contains(draft.zImageStreamingBudgetGiB) {
            draft.zImageStreamingBudgetGiB = 0
        }
    }
    func setLTXResidency(_ value: String) {
        guard draft.modelID == "ltx-2.5-distilled",
              ["streamed", "resident", "component_staged"].contains(value) else { return }
        draft.ltxStreamingDefaultVersion = 1
        draft.residency = value
        if value == "streamed" {
            draft.streaming = StudioStreamingState()
            draft.profilePath = ""
            var config = draft.acceleration ?? StudioAcceleration()
            config.policy = "gpu"; draft.acceleration = config
            message = "已开启分块流式加载，采样预算 \(draft.ltxStreamingBudgetGiB()) GiB。"
        }
        save()
    }
    private func scheduleSave() {
        hasUnsavedEdits = true
        saved = false; saveTask?.cancel()
        saveTask = Task { [weak self] in
            do { try await Task.sleep(for: .milliseconds(350)) } catch { return }
            self?.save()
        }
    }
    func qwenEditOptimization(for modelPath: String) -> QwenEditOptimization? {
        Qwen21Installation.editOptimizationKey(at: modelPath).flatMap { qwenEditOptimizations[$0] }
    }
    private func rememberQwenEditOptimization() {
        guard draft.modelID == Qwen21Installation.modelID,
              let key = Qwen21Installation.editOptimizationKey(at: draft.modelPath) else { return }
        var value = qwenEditOptimizations[key] ?? QwenEditOptimization()
        if draft.operation == "image.edit" {
            value = QwenEditOptimization(draft: draft)
        } else if draft.residency == "streamed", draft.supportsQwen21ConvrotStreaming, draft.hasQwen21TurboCheckpoint {
            value.weightCacheMiB = Int((try? draft.qwen21WeightCacheBytes()) ?? 0) >> 20
        } else {
            return
        }
        guard qwenEditOptimizations[key] != value else { return }
        qwenEditOptimizations[key] = value
        qwenEditOptimizationsDirty = true
    }
    private func recordQwenEditOptimization(previous: StudioDraft) {
        // Installation switching can carry controls over or normalize them.
        // Only an edit setting changed while this installation is active belongs to it.
        guard !changingInstallation, draft.modelID == Qwen21Installation.modelID,
              previous.operation == draft.operation, previous.modelID == draft.modelID, previous.modelPath == draft.modelPath else { return }
        if draft.operation != "image.edit" {
            guard draft.qwen21WeightCacheBudget != previous.qwen21WeightCacheBudget ||
                    draft.qwen21WeightCacheCustomMiB != previous.qwen21WeightCacheCustomMiB,
                  draft.supportsQwen21ConvrotStreaming, draft.hasQwen21TurboCheckpoint,
                  let key = Qwen21Installation.editOptimizationKey(at: draft.modelPath) else { return }
            qwenEditOptimizations[key, default: QwenEditOptimization()].weightCacheMiB = Int((try? draft.qwen21WeightCacheBytes()) ?? 0) >> 20
            qwenEditOptimizationsDirty = true
            return
        }
        let old = QwenEditOptimization(draft: previous)
        let current = QwenEditOptimization(draft: draft)
        guard old != current, let key = Qwen21Installation.editOptimizationKey(at: draft.modelPath) else { return }
        qwenEditOptimizations[key, default: QwenEditOptimization()].recordChanges(from: old, to: current)
        qwenEditOptimizationsDirty = true
    }
    private func restoreQwenEditOptimization(in value: inout StudioDraft) {
        guard value.modelID == Qwen21Installation.modelID,
              let key = Qwen21Installation.editOptimizationKey(at: value.modelPath) else { return }
        let saved = qwenEditOptimizations[key] ?? QwenEditOptimization()
        if value.operation == "image.edit" {
            value.qwen21ReferenceSize = saved.referenceSize
            value.qwen21DiTCache = value.usesQwen21InstalledRecipe ? "off" : saved.ditCache
            value.qwen21ReferencePixelBudget = value.hasQwen21TurboCheckpoint ? saved.referencePixelBudget : nil
            if value.hasQwen21TurboCheckpoint, let residency = saved.editResidency {
                value.residency = residency
            } else if value.hasQwen21ConvrotCheckpoint {
                value.residency = "component_staged"
            }
            if value.residency == "streamed", !value.supportsQwen21ConvrotStreaming {
                value.residency = "component_staged"
            }
        }
        if value.hasQwen21TurboCheckpoint && value.hasQwen21ConvrotCheckpoint {
            Self.applyQwenWeightCacheBudget(saved.weightCacheMiB, to: &value)
        }
    }
    private func restoreActiveQwenEditOptimization() {
        guard draft.modelID == Qwen21Installation.modelID else { return }
        let wasChanging = changingInstallation
        changingInstallation = true
        defer { changingInstallation = wasChanging }
        var restored = draft
        restoreQwenEditOptimization(in: &restored)
        draft = restored
    }
    private static func applyQwenWeightCacheBudget(_ miB: Int, to value: inout StudioDraft) {
        let preset = Qwen21WeightCacheBudget.allCases.first { $0 != .custom && $0.fixedMiB == miB }
        value.qwen21WeightCacheBudget = (preset ?? .custom).rawValue
        if preset == nil { value.qwen21WeightCacheCustomMiB = miB }
    }
    private func readState<Value: Decodable>(_ type: Value.Type, at url: URL) -> Value? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        do {
            return try JSONDecoder().decode(type, from: Data(contentsOf: url))
        } catch {
            unreadableDrafts.insert(url)
            saved = false
            message = "无法读取 \(url.lastPathComponent)：\(error.localizedDescription)"
            return nil
        }
    }
    private func writeState(_ value: some Encodable, to url: URL) throws {
        let data = try JSONEncoder().encode(value)
        if unreadableDrafts.contains(url) {
            if FileManager.default.fileExists(atPath: url.path) {
                let backup = url.deletingLastPathComponent().appendingPathComponent(
                    "\(url.deletingPathExtension().lastPathComponent)-recovery-\(UUID().uuidString).json")
                try Data(contentsOf: url, options: .mappedIfSafe).write(to: backup, options: .atomic)
                message = "已保留无法读取的文件副本 \(backup.lastPathComponent)。"
            }
            unreadableDrafts.remove(url)
        } else if let previous = try? Data(contentsOf: url) {
            if previous == data { return }
            if let previousJSON = try? JSONSerialization.jsonObject(with: previous),
               let nextJSON = try? JSONSerialization.jsonObject(with: data),
               let canonical = try? JSONSerialization.data(withJSONObject: previousJSON, options: [.sortedKeys]),
               canonical == (try? JSONSerialization.data(withJSONObject: nextJSON, options: [.sortedKeys])) {
                return
            }
        }
        try data.write(to: url, options: .atomic)
    }
    private func reportSaveFailure(_ detail: String) {
        saved = false
        saveFailure = detail
        message = detail
    }
    func save() {
        saveTask?.cancel()
        if isCreationDraft(draft) { creationDraft = draft }
        do {
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            if let creationDraft { try writeState(creationDraft, to: creationFile) }
            try writeState(draft, to: file)
        } catch {
            reportSaveFailure("草稿保存失败：\(error.localizedDescription)")
            return
        }
        if qwenEditOptimizationsDirty {
            do {
                try writeState(qwenEditOptimizations, to: qwenEditOptimizationsFile)
                qwenEditOptimizationsDirty = false
            } catch {
                reportSaveFailure("Qwen 图片编辑配置同步失败。\(error.localizedDescription)")
                return
            }
        }
        if let saveFailure, message == saveFailure { message = nil }
        saveFailure = nil
        hasUnsavedEdits = false
        saved = true
    }
    func applySeedVR2MemoryAdvice() {
        guard draft.modelID == "seedvr2-3b" else { return }
        var options = draft.seedvr2VAE ?? NativeSeedVR2VAEConfig()
        let video = draft.operation == "video.upscale"
        draft.residency = "component_staged"
        options.encoder = video ? "streaming" : "buffered"
        options.decoder = video ? "streaming" : "buffered"
        options.allocator_cache_bytes = UInt64(1) << 30
        options.history = "frames"
        options.share_upscale_history = video && options.convolution == "singleton2d" && options.spatial == "full"
        // Preserve explicit row/workspace choices; this is advice applied by
        // the user, not a lowered admission estimate or physical RAM promise.
        draft.seedvr2VAE = options
        save()
    }
    func applySeedVR2SpeedSettings() {
        guard draft.modelID == "seedvr2-3b" else { return }
        draft.residency = "resident"
        // Qualified frame histories avoid repeated concatenation; no spatial
        // approximation, file spill or model reload is needed on this route.
        draft.seedvr2VAE = NativeSeedVR2VAEConfig(history: "frames")
        message = "已选择常驻权重、完整空间计算、4 GiB 缓存及分帧历史，不降低恢复分辨率。省内存设置并不保证更快。"
        save()
    }
    func installZImage(model: URL, sharedText: URL?) throws {
        let installed = try ZImageInstallation.install(model: model, sharedText: sharedText,
            directory: LibrarySettings.resolvedModelRoot().appendingPathComponent("bindings"))
        selectModel("z-image-turbo")
        draft.modelPaths["z-image-turbo"] = installed.path
        save()
    }
    func importConfiguration(from url: URL) throws {
        guard !imageInputsBusy else { throw NativeFailure(message: "请等待图片导入完成，或先取消导入。") }
        let data = try Data(contentsOf: url)
        guard let fields = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              fields["modelID"] is String, fields["modelPaths"] is [String: String] else {
            throw NativeFailure(message: "请选择含 modelID 和 modelPaths 的 App 生成配置。")
        }
        let imported = try JSONDecoder().decode(StudioDraft.self, from: data)
        try imported.validate(models: models)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: imported.modelPath, isDirectory: &isDirectory), isDirectory.boolValue else {
            throw NativeFailure(message: "配置中的模型目录不存在，请先选择本地模型。")
        }
        // Preserve registrations for other models; replace only this creation draft.
        var selected = imported
        selected.modelPaths = draft.modelPaths.merging(imported.modelPaths.filter { !$0.value.isEmpty }) { _, incoming in incoming }
        draft = selected
        rememberQwenEditOptimization()
        undoAssets = []
        message = nil
        save()
        workspaceResetID = UUID()
    }
    func setANEEnabled(_ enabled: Bool) {
        guard !enabled || draft.modelID != "ltx-2.5-distilled" || draft.operation != "video.keyframes" else {
            message = "LTX 首尾帧当前仅支持 GPU 分块流式加载。"; return
        }
        guard !enabled || !draft.usesQwen21InstalledRecipe else {
            message = "此 Qwen 安装使用 GPU，当前 App 没有适用的 ANE 配置。"
            return
        }
        guard !enabled || draft.modelID != "ltx-2.5-distilled" || draft.ltxBackend != "cpp_mlx" else {
            message = "LTX C++/MLX 使用纯 GPU，启用 ANE 前请选择 C/Metal。"; return
        }
        var config = draft.acceleration ?? StudioAcceleration()
        config.policy = enabled ? "gpu_ane" : "gpu"
        if !enabled { config.runtimeAneProfileID = nil; config.runtimeDescriptor = nil }
        config.automaticVersion = 1
        draft.profilePath = ""
        draft.acceleration = config
        if draft.modelID == "ltx-2.5-distilled" {
            if enabled, draft.residency == "streamed" || draft.usesPublicStreaming {
                draft.streaming = StudioStreamingState()
                draft.residency = "component_staged"
                message = "LTX 的 ANE 配置暂不支持分块流式加载，已切换为分阶段加载，内存占用可能增加。"
            } else if !enabled { draft.applyLTXStreamingDefault() }
        }
    }
    @discardableResult func setQwen21ReferenceSize(_ size: Int) -> Bool {
        guard !imageInputsBusy, [1024, 512].contains(size) else { return false }
        if size == 512, let reason = draft.qwen21FastReferenceUnavailableReason {
            message = reason; return false
        }
        var updated = draft
        updated.qwen21ReferenceSize = size
        if updated.usesQwen21SharedReferenceBudget && updated.residency == "streamed" {
            updated.residency = "component_staged"
            message = "已改用分阶段加载。流式编辑需要共享参考图预算。"
        }
        updated.qwen21ReferencePixelBudget = nil
        draft = updated
        save()
        return true
    }
    func enableQwen21SharedReferenceBudget() {
        guard !imageInputsBusy, draft.hasQwen21TurboCheckpoint, draft.operation == "image.edit" else { return }
        var updated = draft
        updated.qwen21ReferenceSize = 1024
        updated.qwen21ReferencePixelBudget = StudioDraft.qwen21DefaultSharedReferenceBudget
        if updated.residency == "resident" {
            updated.residency = "component_staged"
            message = "共享参考图预算使用分阶段或流式加载，已切换为分阶段。"
        }
        draft = updated
        save()
    }
    func setQwen21TurboEditResidency(_ residency: String) {
        guard !imageInputsBusy, draft.hasQwen21TurboCheckpoint, draft.operation == "image.edit",
              ["resident", "component_staged", "streamed"].contains(residency) else { return }
        var updated = draft
        if residency == "streamed" {
            guard updated.hasQwen21ConvrotStreamingSources,
                  updated.activeLoRAs.isEmpty || updated.supportsQwen21StreamedEditLoRA else {
                message = "流式编辑需要 ConvRot 权重。使用 LoRA 时限 1024×1024 单图和一个已支持的 People Studio 适配器。"
                return
            }
            updated.qwen21ReferenceSize = 1024
            updated.qwen21ReferencePixelBudget = updated.qwen21ReferencePixelBudget ?? StudioDraft.qwen21DefaultSharedReferenceBudget
        } else if residency == "resident", updated.usesQwen21SharedReferenceBudget {
            updated.qwen21ReferencePixelBudget = nil
            message = "常驻编辑已恢复标准参考图编码。"
        }
        updated.residency = residency
        draft = updated
        save()
    }
    func useZImageResidentLoading() {
        guard draft.modelID == "z-image-turbo", draft.residency == "streamed" || draft.usesPublicStreaming else { return }
        setStreamingSelection(.off)
        draft.residency = "resident"
        message = "已切换常驻加载，提示词、LoRA 和加速设置已保留。常驻加载会使用更多内存。"
        save()
    }
    func restoreOriginalGPU(installations: [LibraryInstallation]) {
        guard !imageInputsBusy else { return }
        do {
            let restored = try draft.originalGPUDraft(installations: installations, models: models)
            var preflight = restored
            // A user may reset the execution settings before composing the job.
            if preflight.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                preflight.prompt = "A blue teapot"
            }
            preflight.seedText = "42"
            if preflight.activeAssets.isEmpty { preflight.operation = "image.generate" }
            let request = try preflight.request(output: file.deletingLastPathComponent().appendingPathComponent("preflight.png"))
            let plan = try NativeEngine.plan(request)
            // Mirror the resident budget enforced by these executors. Z-Image's
            // advisory estimate is not an admission gate and overestimates the
            // observed resident BF16 working set on M5 Pro 24 GiB.
            if ["flux2-klein-4b", "flux2-klein-9b", "llada-image-turbo", Qwen21Installation.modelID].contains(restored.modelID) {
                struct MemoryEstimate: Decodable { let memory_estimate_bytes: UInt64 }
                let estimate = try JSONDecoder().decode(MemoryEstimate.self, from: plan)
                let required = estimate.memory_estimate_bytes + (UInt64(4) << 30)
                if required > physicalMemoryBytes {
                    let needed = ByteCountFormatter.string(fromByteCount: Int64(clamping: required), countStyle: .memory)
                    let available = ByteCountFormatter.string(fromByteCount: Int64(clamping: physicalMemoryBytes), countStyle: .memory)
                    throw NativeFailure(message: "当前画幅的原模型常驻预计需要 \(needed) 统一内存（含系统预留），本机有 \(available)。")
                }
            }
            if restored.modelID == Qwen21Installation.modelID {
                _ = try NativeEngine.plan(request, installation: URL(fileURLWithPath: restored.modelPath))
            }
            draft = restored
            rememberQwenEditOptimization()
            message = "已切换原始权重与纯 GPU，关闭流式加载与其他可配置优化。"
            save()
        } catch {
            message = "\(error.localizedDescription) 已保留当前设置。"
        }
    }
    func applyLocalStreamingProfile(_ profile: StudioLocalStreamingProfile,
                                    systemJSON: String = NativeEngine.system()) {
        if let conflict = profile.conflict(draft: draft, systemJSON: systemJSON) {
            message = conflict
            return
        }
        setStreamingSelection(.off)
        draft.residency = "streamed"
        draft.zImageStreamingBudgetGiB = profile.samplingBudgetGiB
        draft.width = profile.width
        draft.height = profile.height
        draft.steps = profile.steps
        draft.frames = 1
        draft.audio = false
        draft.dynamicText = true
        message = "已应用本机实验流式配置：512×512、9 步。采样预算 10 GiB，不承诺应用内存上限。"
        save()
    }
    func rememberAcceleration(_ resolved: StudioDraft, from snapshot: StudioDraft) {
        guard draft.modelID == snapshot.modelID, draft.modelPath == snapshot.modelPath,
              draft.acceleration == snapshot.acceleration, draft.profilePath == snapshot.profilePath,
              draft.operation == snapshot.operation, draft.residency == snapshot.residency,
              draft.width == snapshot.width, draft.height == snapshot.height, draft.steps == snapshot.steps,
              draft.prompt == snapshot.prompt, draft.activeLoRAs == snapshot.activeLoRAs,
              draft.activeAssets == snapshot.activeAssets, draft.streaming.selection == snapshot.streaming.selection else { return }
        draft.acceleration = resolved.acceleration
        save()
    }
    func preparationRequest(modelID: String, output: URL) throws -> NativeRequest {
        if draft.modelID != modelID { selectModel(modelID) }
        return try draft.resolvingQwen21Edit().request(output: output)
    }
    func changeModel(_ id: String) {
        guard !imageInputsBusy, let model = models.first(where: { $0.id == id }), model.executor else { return }
        if draft.modelID != id {
            let operation = draft.operation
            selectModel(id)
            if model.supports(operation) { draft.operation = operation }
            else if let sameKind = model.availableOperations.first(where: { $0.hasPrefix(operation.hasPrefix("video.") ? "video." : "image.") }) {
                draft.operation = sameKind
            }
            draft.normalizeQwen21CheckpointRecipe()
            restoreActiveQwenEditOptimization()
            synchronizeUpscaleSource()
            return
        }
        if !model.supports(draft.operation) {
            draft.operation = (model.executor_operations ?? model.operations).first ?? ""
        }
        message = nil
    }
    var creationKind: String { draft.operation.hasPrefix("video.") ? "video" : "image" }
    private func isCreationDraft(_ value: StudioDraft) -> Bool {
        !value.operation.hasSuffix(".upscale") && models.contains { $0.id == value.modelID && $0.supports(value.operation) }
    }
    /// Upscaling temporarily owns the active draft. Returning to creation must
    /// restore the original model, editing inputs and sampling settings, even
    /// after an App restart or a detour through the model library.
    @discardableResult func activateCreation() -> Bool {
        guard !imageInputsBusy else { message = "请等待素材导入完成。"; return false }
        if isCreationDraft(draft) { return true }
        if var restored = creationDraft, isCreationDraft(restored) {
            let parkedModelPath = restored.modelPath
            // Registrations and auxiliary-upscaler preferences may have changed
            // while the creation draft was parked. Keep those shared settings.
            restored.modelPaths = draft.modelPaths
            restored.modelLoRAs = draft.modelLoRAs
            restored.tinyVAEPaths = draft.tinyVAEPaths
            restored.ltxPrunaVAEPath = draft.ltxPrunaVAEPath
            restored.upscaleModelPaths = draft.upscaleModelPaths
            restored.upscaleModelPath = draft.upscaleModelPath
            restored.upscaleVariant = draft.upscaleVariant
            restored.upscaleCompute = draft.upscaleCompute
            restored.upscaleAutoPreload = draft.upscaleAutoPreload
            restored.seedvr2VAE = draft.seedvr2VAE
            restored.promptEnhancerPath = draft.promptEnhancerPath
            restored.normalizeQwen21CheckpointRecipe(preferStreaming: false)
            if restored.modelPath != parkedModelPath { restoreQwenEditOptimization(in: &restored) }
            draft = restored
        } else {
            // Older versions saved only the SeedVR2 draft. Recover a usable
            // creation route without requiring a download or losing the text.
            let operation = creationKind + ".generate"
            let candidates = models.filter { $0.supports(operation) }
            guard let model = candidates.first(where: { !(draft.modelPaths[$0.id] ?? "").isEmpty }) ?? candidates.first else {
                message = "暂时没有可用的创作执行器，请前往模型中心查看。"; return false
            }
            let assets = draft.assets, input = draft.initImageID
            applyModel(model)
            draft.operation = operation; draft.assets = assets; draft.initImageID = input
        }
        undoAssets = []; message = nil
        save()
        return true
    }
    @discardableResult func activateSeedVR2Upscaling(kind: String? = nil) -> Bool {
        activateNativeUpscaling(.seedvr2, kind: kind)
    }
    @discardableResult func activateNativeUpscaling(_ choice: UpscaleModelChoice, kind: String? = nil) -> Bool {
        guard !imageInputsBusy else { message = "请等待素材导入完成。"; return false }
        let media = kind ?? creationKind
        guard choice.supportsVideo, ["image", "video"].contains(media),
              let model = models.first(where: { $0.id == choice.rawValue }),
              model.supports(media + ".upscale") else {
            message = "当前引擎没有可用的 \(choice.pickerTitle) 超分。"; return false
        }
        let changedModel = draft.modelID != model.id
        if changedModel {
            let comingFromCreation = isCreationDraft(draft)
            selectModel(model.id)
            if comingFromCreation {
                let selected = draft.assets.first { $0.id == draft.initImageID && $0.mediaKind == media }
                    ?? draft.assets.first { $0.mediaKind == media }
                let otherMedia = draft.assets.first { $0.mediaKind != media }
                draft.assets = [selected, otherMedia].compactMap { $0 }
                draft.initImageID = selected?.id
            }
        }
        changeOperation(media + ".upscale")
        if changedModel { synchronizeUpscaleSource(resetSeedSize: true) }
        save()
        return true
    }
    func applySeedVR2OutputPreset(_ preset: SeedVR2OutputPreset) {
        guard draft.modelID == "seedvr2-3b", !imageInputsBusy,
              let source = draft.activeAssets.first else {
            message = "请先选择一份参与超分的源图片或视频。"; return
        }
        do {
            let size = try preset.dimensions(source: source)
            draft.width = size.width; draft.height = size.height
            message = nil; save()
        } catch { message = error.localizedDescription }
    }
    var creationModels: [StudioModel] {
        models.filter { model in model.availableOperations.contains { $0.hasPrefix(creationKind + ".") && !$0.hasSuffix(".upscale") } }
    }
    var creationOperations: [String] {
        let operations = models.flatMap(\.availableOperations)
            .filter { $0.hasPrefix(creationKind + ".") }
        let preferred = ["image.generate", "image.transform", "image.edit", "image.upscale", "video.generate", "video.image", "video.keyframes", "video.reference", "video.upscale"]
        return preferred.filter { operations.contains($0) } + Set(operations).subtracting(preferred).sorted()
    }
    func changeCreationKind(_ kind: String) {
        guard ["image", "video"].contains(kind), kind != creationKind else { return }
        if draft.isNativeUpscale { changeOperation(kind + ".upscale") }
        else { changeOperation(kind + ".generate") }
    }
    func changeOperation(_ operation: String) {
        guard !imageInputsBusy else { return }
        var switchedModel: StudioModel? = nil
        if models.first(where: { $0.id == draft.modelID })?.supports(operation) != true {
            let candidates = models.filter { $0.supports(operation) }
            guard let candidate = candidates.first(where: { !(draft.modelPaths[$0.id] ?? "").isEmpty }) ?? candidates.first else {
                message = "暂时没有支持此创作方式的执行器，请前往模型中心查看。"; return
            }
            let assets = draft.assets
            let initImageID = draft.initImageID
            selectModel(candidate.id)
            draft.assets = assets
            draft.initImageID = initImageID
            switchedModel = candidate
        }
        message = switchedModel.map { "已切换至 \($0.name)，模型参数与加速配置已重置，已恢复该模型的 LoRA 选择。" + (draft.modelPath.isEmpty ? "请在模型中心配置模型文件。" : "请核对生成参数。") }
        let operationChanged = draft.operation != operation
        draft.operation = operation
        if operationChanged {
            if draft.isRelayVSR { draft.audio = operation == "video.upscale" }
            draft.normalizeQwen21CheckpointRecipe()
            if operation == "image.edit" { restoreActiveQwenEditOptimization() }
            if draft.modelID == "ltx-2.5-distilled", operation == "video.image",
               draft.usesPublicStreaming || draft.ltxBackend == "cpp_mlx" {
                if draft.usesPublicStreaming { setStreamingSelection(.off) }
                draft.ltxBackend = "c_metal"
                message = "LTX 图生视频使用 C/Metal 和普通模型加载。"
            }
        }
        if draft.initImageID == nil { draft.initImageID = draft.assets.first?.id }
        if operation == "video.keyframes" {
            let images = draft.assets.filter { $0.mediaKind == "image" }
            if draft.firstKeyframe == nil { draft.initImageID = images.first?.id }
            if draft.lastKeyframe == nil { draft.lastImageID = images.first { $0.id != draft.initImageID }?.id }
            if operationChanged, draft.modelID == "ltx-2.5-distilled" { draft.strength = 1.0 }
            if draft.modelID == "ltx-2.5-distilled" {
                let wasPublic = draft.usesPublicStreaming
                draft.streaming = StudioStreamingState(); draft.profilePath = ""
                var acceleration = draft.acceleration ?? StudioAcceleration()
                acceleration.policy = "gpu"; draft.acceleration = acceleration
                draft.ltxBackend = "c_metal"; draft.ltxAccelerationMode = "quality"
                if operationChanged || wasPublic { draft.residency = "streamed" }
            }
        }
        synchronizeUpscaleSource(resetSeedSize: operationChanged)
    }
    func selectInstallation(modelID: String, path: String) {
        guard !imageInputsBusy, !path.isEmpty else { return }
        if draft.modelID != modelID { selectModel(modelID) }
        guard draft.modelID == modelID, draft.modelPath != path else { return }
        changingInstallation = true
        defer { changingInstallation = false }
        let wasQwenTurbo = draft.hasQwen21TurboCheckpoint
        let isFirstInstallation = draft.modelPath.isEmpty
        draft.modelPaths[modelID] = path
        draft.profilePath = ""
        var config = draft.acceleration ?? StudioAcceleration()
        // Keep candidates for switching back; resolution checks the new checkpoint
        // and active LoRAs before accepting any previous or registered partition.
        config.knownManifests = Array(Set((config.knownManifests ?? []) +
            [config.manifest, config.sourceManifest])).filter { !$0.isEmpty }.sorted()
        config.manifest = ""; config.sourceManifest = ""; config.compileGPU = nil
        if config.policy == "profile" || draft.zImageVariant?.id == "nvfp4" { config.policy = "gpu" }
        draft.acceleration = config
        draft.normalizeZImageResidency()
        if isFirstInstallation { draft.applyLowMemoryLoadingDefault(physicalMemory: physicalMemoryBytes) }
        if modelID == "z-image-turbo", draft.residency == "streamed",
           !draft.zImageStreamingBudgets().contains(draft.zImageStreamingBudgetGiB) {
            draft.zImageStreamingBudgetGiB = 0
        }
        if modelID == "qwen-image-2.1", let model = models.first(where: { $0.id == modelID }) {
            if wasQwenTurbo && !draft.hasQwen21TurboCheckpoint { draft.steps = model.default_steps }
            if draft.residency == "streamed", !draft.supportsQwen21ConvrotStreaming {
                draft.residency = model.default_residency ?? "resident"
            }
        }
        draft.normalizeQwen21CheckpointRecipe()
        restoreActiveQwenEditOptimization()
        let title = draft.hasQwen21TurboCheckpoint ? "Qwen Image 2.1 Turbo（8 步）" : draft.zImageVariant?.title ?? "所选安装"
        message = "已切换至 \(title)。" + (draft.usesANE ? "生成时自动匹配此版本的 ANE 分区。" : "")
        save()
    }
    func selectModel(_ id: String) {
        guard !imageInputsBusy, let model = models.first(where: { $0.id == id }), model.executor else { return }
        applyModel(model)
    }
    private func applyModel(_ model: StudioModel) {
        if isCreationDraft(draft), !model.availableOperations.contains(where: { !$0.hasSuffix(".upscale") }) { save() }
        let id = model.id
        message = nil
        draft.modelLoRAs[draft.modelID] = draft.loras
        draft.loras = draft.modelLoRAs[id] ?? []
        draft.applyModelDefaults(model)
        draft.loraStrategy = "auto"
        if draft.qwen21TurboLoRA != nil { configureQwen21TurboPreset() }
        draft.normalizeQwen21CheckpointRecipe()
        if !model.operations.contains(where: { $0 != "image.generate" && $0 != "video.generate" }) {
            draft.assets.removeAll(); draft.initImageID = nil
        }
    }
    func rememberAssets() {
        let size = draft.modelID == UpscaleModelChoice.seedvr2.rawValue ? (draft.operation, draft.width, draft.height) : nil
        undoAssets.append(AssetUndo(assets: draft.assets, initial: draft.initImageID,
                                   last: draft.lastImageID, seedVR2Size: size))
        undoAssets = Array(undoAssets.suffix(20))
    }
    func remove(_ id: UUID) {
        guard !imageInputsBusy, draft.assets.contains(where: { $0.id == id }) else { return }
        rememberAssets(); draft.assets.removeAll { $0.id == id }
        if draft.initImageID == id {
            if draft.isNativeUpscale {
                draft.initImageID = nil
                synchronizeUpscaleSource(resetSeedSize: true)
            } else {
                draft.initImageID = draft.operation == "video.keyframes" ? nil : draft.assets.first?.id
            }
        }
        if draft.lastImageID == id { draft.lastImageID = nil }
    }
    func move(_ id: UUID, offset: Int) {
        guard !imageInputsBusy, offset != 0, let index = draft.assets.firstIndex(where: { $0.id == id }), draft.assets.indices.contains(index + offset) else { return }
        rememberAssets(); draft.assets.swapAt(index, index + offset)
        message = "参考图顺序已更新，请核对提示词中的图片编号。"
    }
    func reorderAsset(_ id: UUID, to targetID: UUID) {
        guard !imageInputsBusy, id != targetID,
              let source = draft.assets.firstIndex(where: { $0.id == id }),
              let target = draft.assets.firstIndex(where: { $0.id == targetID }) else { return }
        rememberAssets()
        let asset = draft.assets.remove(at: source)
        draft.assets.insert(asset, at: target)
        message = "参考图顺序已更新，请核对提示词中的图片编号。"
    }
    @discardableResult
    func prepareAsset(id: UUID, preset: ReferenceImagePreparation) async -> Bool {
        await prepareAssets(ids: [id], preset: preset)
    }
    @discardableResult
    func prepareAssets(ids: Set<UUID>, preset: ReferenceImagePreparation) async -> Bool {
        guard !imageInputsBusy, !ids.isEmpty else { return false }
        let assets = draft.assets.filter { ids.contains($0.id) }
        guard assets.count == ids.count, Set(assets.map(\.id)).count == assets.count else {
            message = "部分参考图已不存在或编号重复，请重新选择。"; return false
        }
        let context = assetImportContext
        importing = true; defer { importing = false }
        var staged: [StudioAssetImporter.Preparation] = []
        do {
            // Preserve draft order, even when the caller supplies an unordered
            // set. Nothing is published until the whole batch succeeds.
            for asset in assets {
                try Task.checkCancellation()
                let prepared = try await importer.prepare(asset: asset, preset: preset)
                staged.append(prepared)
                try validateAssetImportContext(context)
            }
            try validateAssetImportContext(context)
            let replacements = Dictionary(uniqueKeysWithValues: staged.map { ($0.asset.id, $0.asset) })
            let updated = draft.assets.map { replacements[$0.id] ?? $0 }
            if updated != draft.assets {
                rememberAssets()
                draft.assets = updated
            }
            message = preset == .original ? "已恢复 \(assets.count) 张原始副本，编号与原图选择已保留，可撤销。"
                : "已处理 \(assets.count) 张参考图：\(preset.title)，保持比例、不裁剪、不放大。原始副本、编号与原图选择已保留，可撤销。"
            save()
            return true
        } catch {
            await importer.discardPreparations(staged)
            message = error is CancellationError ? "参考图处理已取消，原始副本与草稿已保留。" : error.localizedDescription
            return false
        }
    }
    var canUndoAssets: Bool { !undoAssets.isEmpty }
    func undoAssetChange() {
        guard !imageInputsBusy else { return }
        if let previous = undoAssets.popLast() {
            let currentSource = draft.activeAssets.first
            draft.assets = previous.assets; draft.initImageID = previous.initial; draft.lastImageID = previous.last
            if draft.isNativeUpscale {
                let sourceChanged = currentSource != draft.activeAssets.first
                synchronizeUpscaleSource(resetSeedSize: sourceChanged)
                if sourceChanged, draft.modelID == UpscaleModelChoice.seedvr2.rawValue,
                   let size = previous.seedVR2Size, size.operation == draft.operation, !draft.activeAssets.isEmpty {
                    draft.width = size.width; draft.height = size.height
                }
                message = "已撤销超分源更改。"
            } else { message = "已撤销素材修改，恢复之前的图片顺序与原图选择。" }
        }
    }
    func acceptsLoRA(_ item: LibraryLoRA, modelID: String? = nil) -> Bool {
        var target = draft
        if let modelID { target.modelID = modelID }
        return target.canUseLoRA(item)
    }
    func addLoRA(_ item: LibraryLoRA) {
        addLoRA(item.path, strength: item.defaultStrength ?? 1, role: item.component ?? "transformer",
                registration: item.manifestID == nil ? nil : item)
    }
    func addLoRA(_ path: String, strength: Double = 1, role: String = "transformer", registration: LibraryLoRA? = nil) {
        guard !imageInputsBusy, !path.isEmpty else { return }
        guard draft.canUseLoRA(path), registration.map({ draft.canUseLoRA($0) }) ?? true else {
            message = "此 LoRA 与所选模型安装不兼容。"
            return
        }
        let normalized = URL(fileURLWithPath: path).standardizedFileURL.path
        guard !draft.loras.contains(where: { URL(fileURLWithPath: $0.path).standardizedFileURL.path == normalized }) else {
            message = "此 LoRA 已添加，可使用开关启用。"; return
        }
        guard draft.loras.count < 8 else { message = "最多可配置 8 个 LoRA 文件。"; return }
        let wasTurbo = draft.qwen21TurboLoRA != nil
        if draft.modelID == Qwen21Installation.modelID,
           StudioDraft.qwen21TurboAdapterNames.contains(URL(fileURLWithPath: normalized).lastPathComponent) || draft.hasQwen21TurboAdapter {
            for index in draft.loras.indices { draft.loras[index].enabled = false }
        }
        draft.loras.append(StudioLoRA(path: normalized, strength: strength, role: role, registration: registration))
        synchronizeQwen21TurboSettings(wasTurbo: wasTurbo)
        save()
    }
    func setLoRAEnabled(_ id: UUID, enabled: Bool) {
        guard !imageInputsBusy, let index = draft.loras.firstIndex(where: { $0.id == id }), draft.loras[index].enabled != enabled else { return }
        guard !enabled || draft.canUseLoRA(draft.loras[index]) else {
            message = "此 Qwen 安装的采样方案尚未支持 LoRA。"
            return
        }
        let wasTurbo = draft.qwen21TurboLoRA != nil
        if enabled, draft.modelID == Qwen21Installation.modelID,
           StudioDraft.qwen21TurboAdapterNames.contains(URL(fileURLWithPath: draft.loras[index].path).lastPathComponent) || draft.hasQwen21TurboAdapter {
            for other in draft.loras.indices where other != index { draft.loras[other].enabled = false }
        }
        draft.loras[index].enabled = enabled
        synchronizeQwen21TurboSettings(wasTurbo: wasTurbo)
        save()
    }
    func removeLoRA(_ id: UUID) {
        guard !imageInputsBusy, draft.loras.contains(where: { $0.id == id }) else { return }
        let wasTurbo = draft.qwen21TurboLoRA != nil
        draft.loras.removeAll { $0.id == id }
        synchronizeQwen21TurboSettings(wasTurbo: wasTurbo)
        save()
    }
    private func synchronizeQwen21TurboSettings(wasTurbo: Bool) {
        guard draft.modelID == "qwen-image-2.1" else { return }
        if draft.qwen21TurboLoRA != nil { configureQwen21TurboPreset() }
        else if draft.hasQwen21TurboCheckpoint { draft.normalizeQwen21CheckpointRecipe(preferStreaming: false) }
        else {
            if wasTurbo, draft.steps == 6 { draft.steps = 40 }
            message = wasTurbo && draft.activeLoRAs.isEmpty
                ? "已关闭六步 Turbo，基础 Qwen 使用 \(draft.steps) 步；提示词与参考图已保留。" : nil
        }
    }
    /// Qwen uses reference editing for both one and multiple images. Do not ask
    /// changeOperation to find another model just to edit a single reference.
    func useOnlyAssetForEditing(_ id: UUID) {
        guard !imageInputsBusy, let asset = draft.assets.first(where: { $0.id == id }),
              let model = models.first(where: { $0.id == draft.modelID }) else { return }
        let operation = model.supports("image.transform") ? "image.transform"
            : model.supports("image.edit") ? "image.edit"
            : model.supports("video.image") ? "video.image" : nil
        guard let operation else { message = "当前模型不支持编辑图片。"; return }
        let operationChanged = draft.operation != operation
        rememberAssets()
        if operation == "image.edit" { draft.assets = [asset] }
        draft.operation = operation; draft.initImageID = asset.id
        draft.normalizeQwen21CheckpointRecipe(preferStreaming: false)
        if operationChanged { restoreActiveQwenEditOptimization() }
        message = operation == "image.edit" ? "已使用这张图片进行单图编辑，其他参考图可撤销恢复。" : nil
    }
    private func readableHistoryModelPath(_ path: String?) -> String? {
        guard let path, !path.isEmpty, FileManager.default.isReadableFile(atPath: path) else { return nil }
        return path
    }

    @discardableResult
    func editResult(_ job: NativeJob) async -> Bool {
        guard !imageInputsBusy, job.hasOutput else { return false }
        func editingOperation(_ model: StudioModel) -> String? {
            model.supports("image.transform") ? "image.transform"
                : model.supports("image.edit") ? "image.edit" : nil
        }
        let sourceModel = models.first { $0.id == job.request.model && editingOperation($0) != nil }
        let currentModel = models.first { $0.id == draft.modelID && editingOperation($0) != nil }
        guard let model = sourceModel ?? currentModel, let operation = editingOperation(model) else {
            message = "请先选择支持图片编辑的模型，再编辑此结果。"
            return false
        }
        let context = assetImportContext, previousPrompt = draft.prompt
        importing = true; defer { importing = false }
        var staged: [StudioAsset] = []
        do {
            // Import first: an unreadable/deleted result leaves the current
            // draft intact, and this result never consumes a ninth input slot.
            try Task.checkCancellation()
            let asset = try await importer.importFile(URL(fileURLWithPath: job.request.output))
            staged = [asset]
            try validateAssetImportContext(context)
            rememberAssets()
            if draft.modelID != model.id { applyModel(model) }
            if model.id == job.request.model, let path = readableHistoryModelPath(job.modelPath) {
                draft.modelPaths[model.id] = path
            }
            draft.assets = [asset]; draft.initImageID = asset.id; draft.operation = operation
            draft.normalizeQwen21CheckpointRecipe(preferStreaming: false)
            if context.operation != operation || context.modelID != draft.modelID || context.modelPath != draft.modelPath {
                restoreActiveQwenEditOptimization()
            }
            if draft.prompt == previousPrompt { draft.prompt = "" }
            message = "已将结果副本设为编辑原图，请输入修改要求。原结果已保留，参考图替换可撤销。"
            save()
            return true
        } catch {
            await importer.discard(staged)
            message = error.localizedDescription
            return false
        }
    }
    /// Stage a private copy before switching workflows. Failed/cancelled imports
    /// must leave the current model, references and prompt intact.
    @discardableResult
    func useResultForVideo(_ job: NativeJob) async -> Bool {
        // Like addFiles, this also runs inside the already-latched import task.
        guard !importing, job.hasOutput, job.outputMediaKind == .image else { return false }
        let candidates = models.filter { $0.supports("video.image") }
        guard let model = candidates.first(where: { $0.id == draft.modelID })
                ?? candidates.first(where: { !(draft.modelPaths[$0.id] ?? "").isEmpty })
                ?? candidates.first else {
            message = "当前引擎没有可用的图生视频执行器，请前往模型中心查看。"
            return false
        }
        let context = assetImportContext, previousPrompt = draft.prompt
        let fromImage = creationKind != "video"
        importing = true; defer { importing = false }
        var staged: [StudioAsset] = []
        do {
            try Task.checkCancellation()
            let asset = try await importer.importFile(URL(fileURLWithPath: job.request.output))
            staged = [asset]
            try validateAssetImportContext(context)
            rememberAssets()
            if draft.modelID != model.id { applyModel(model) }
            // Public streaming tiers accept text-only workloads. LTX's MLX
            // backend also lacks first-frame encoding; keep the handoff runnable.
            let wasPublicStreaming = draft.usesPublicStreaming
            let needsVideoSettings = wasPublicStreaming || (model.id == "ltx-2.5-distilled" && draft.ltxBackend == "cpp_mlx")
            draft.streaming = StudioStreamingState()
            if model.id == "ltx-2.5-distilled" {
                if draft.ltxBackend == "cpp_mlx" { draft.ltxBackend = "c_metal" }
                draft.applyLTXStreamingDefault()
            }
            draft.assets = [asset]; draft.initImageID = asset.id; draft.lastImageID = nil
            draft.operation = "video.image"
            if fromImage, draft.prompt == previousPrompt { draft.prompt = "" }
            message = "已将图片副本设为视频首帧，请描述动作与镜头。原结果已保留，素材替换可撤销。"
                + (needsVideoSettings ? "已切换为支持首帧的生成设置。" : "")
                + (draft.modelPath.isEmpty ? "请先在模型中心配置视频模型。" : "")
            save()
            return true
        } catch {
            await importer.discard(staged)
            message = imageImportErrorMessage(error)
            return false
        }
    }
    @discardableResult
    func beginVideoFromResult(_ job: NativeJob, completion: @escaping @MainActor () -> Void) -> Bool {
        beginImageImport {
            if await self.useResultForVideo(job) { completion() }
        }
    }
    func selectKeyframeAsset(_ id: UUID, role: StudioKeyframeRole) {
        guard !imageInputsBusy, draft.operation == "video.keyframes",
              draft.assets.contains(where: { $0.id == id && $0.mediaKind == "image" }) else { return }
        let other = role == .first ? draft.lastImageID : draft.initImageID
        guard id != other else { message = "同一素材不能同时占据两个槽位，请导入另一份副本，或交换首尾帧。"; return }
        rememberAssets()
        if role == .first { draft.initImageID = id } else { draft.lastImageID = id }
        message = nil; save()
    }
    func swapKeyframes() {
        guard !imageInputsBusy, draft.operation == "video.keyframes",
              let first = draft.firstKeyframe, let last = draft.lastKeyframe else { return }
        rememberAssets()
        draft.initImageID = last.id; draft.lastImageID = first.id
        message = "已交换首尾帧，请核对画面过渡方向。"; save()
    }
    func removeKeyframe(_ role: StudioKeyframeRole) {
        guard let asset = draft.keyframe(role) else { return }
        remove(asset.id); save()
    }
    @discardableResult
    func importKeyframe(_ url: URL, role: StudioKeyframeRole) async -> Bool {
        guard !importing, draft.operation == "video.keyframes", supportsImageInputs else { return false }
        let context = assetImportContext
        importing = true; defer { importing = false }
        var staged: [StudioAsset] = []
        do {
            try Task.checkCancellation()
            let asset = try await importer.importFile(url)
            staged = [asset]
            try validateAssetImportContext(context)
            rememberAssets()
            if let old = draft.keyframe(role), let index = draft.assets.firstIndex(where: { $0.id == old.id }) {
                draft.assets[index] = asset
            } else { draft.assets.append(asset) }
            if role == .first { draft.initImageID = asset.id } else { draft.lastImageID = asset.id }
            message = "已设置\(role.title)图片副本，另一帧与生成参数已保留，可撤销。"
            save(); return true
        } catch {
            await importer.discard(staged)
            message = imageImportErrorMessage(error); return false
        }
    }
    @discardableResult
    func beginKeyframeImport(_ url: URL, role: StudioKeyframeRole, completion: @escaping @MainActor () -> Void) -> Bool {
        beginImageImport { if await self.importKeyframe(url, role: role) { completion() } }
    }
    var supportsImageInputs: Bool {
        guard let model = models.first(where: { $0.id == draft.modelID }), model.executor, model.inputs?.contains("image") != false, (model.max_images ?? 8) > 0 else { return false }
        return (model.executor_operations ?? model.operations).contains {
            ["image.transform", "image.edit", "image.upscale", "video.image", "video.reference", "video.keyframes"].contains($0)
        }
    }
    var supportsVideoInputs: Bool {
        draft.operation == "video.upscale" && models.first(where: { $0.id == draft.modelID })?.supports("video.upscale") == true
    }
    func selectSourceAsset(_ id: UUID) {
        guard !importing, draft.assets.contains(where: { $0.id == id }) else { return }
        let changedSource = draft.initImageID != id
        draft.initImageID = id
        synchronizeUpscaleSource(resetSeedSize: changedSource)
    }
    private func synchronizeUpscaleSource(resetSeedSize: Bool = false) {
        guard draft.isNativeUpscale else { return }
        draft.steps = 1
        if !draft.isRelayVSR || draft.operation == "image.upscale" { draft.audio = false }
        let kind = draft.operation == "video.upscale" ? "video" : "image"
        let previousID = draft.initImageID
        if !draft.assets.contains(where: { $0.id == draft.initImageID && $0.mediaKind == kind }) {
            draft.initImageID = draft.assets.first(where: { $0.mediaKind == kind })?.id
        }
        if let source = draft.activeAssets.first {
            if draft.isRelayVSR, (1...2048).contains(source.width), (1...2048).contains(source.height) {
                draft.width = source.width * 2
                draft.height = source.height * 2
            } else if !draft.isRelayVSR, resetSeedSize || draft.initImageID != previousID {
                let size = (try? SeedVR2OutputPreset.scale2.dimensions(source: source))
                    ?? (try? SeedVR2OutputPreset.long1024.dimensions(source: source))
                if let size {
                    draft.width = size.width
                    draft.height = size.height
                }
            }
        }
        if kind == "image" { draft.frames = 1 }
        else if let source = draft.activeAssets.first {
            if let frames = source.frames { draft.frames = frames }
            if let fps = source.fps { draft.fps = fps }
        } else if draft.frames < 2 || draft.frames > 121 { draft.frames = 17 }
    }
    // Keep the existing eight-asset staging area for smaller-input models,
    // while allowing the complete ten-reference Qwen21 input contract.
    var imageImportLimit: Int {
        if draft.operation == "video.keyframes" { return draft.assets.count + 2 - draft.activeAssets.count }
        if draft.modelID == "qwen-image-2.1",
           draft.hasQwen21TurboAdapter || draft.qwen21DiTCache != "off" ||
           (draft.usesQwen21FastReferenceEncoding && (!draft.hasQwen21TurboCheckpoint || !draft.activeLoRAs.isEmpty)) { return 3 }
        return max(8, models.first(where: { $0.id == draft.modelID })?.max_images ?? 8)
    }
    func applyQwen21Example(_ example: Qwen21PromptExample) {
        guard draft.modelID == "qwen-image-2.1", !imageInputsBusy else { return }
        guard draft.assets.count >= example.referenceCount else {
            message = "请先添加至少 \(example.referenceCount) 张图片；蒙版示例中第一张为原图、第二张为白色编辑区蒙版。"
            return
        }
        // Output canvas is independent of the native reference encoding size.
        // Keep examples inside the maintained 512-square regression scope.
        let size = (512, 512)
        let operation = example.referenceCount == 0 ? "image.generate" : "image.edit"
        let operationChanged = draft.operation != operation
        draft.operation = operation
        draft.prompt = example.prompt
        let steps = draft.hasQwen21TurboCheckpoint ? 8 : draft.qwen21TurboLoRA != nil ? 6 : 40
        draft.width = size.0; draft.height = size.1; draft.steps = steps
        draft.profilePath = ""
        var acceleration = draft.acceleration ?? StudioAcceleration()
        acceleration.policy = "gpu"
        draft.acceleration = acceleration
        draft.normalizeQwen21CheckpointRecipe(preferStreaming: operationChanged)
        if operationChanged && operation == "image.edit" { restoreActiveQwenEditOptimization() }
        message = "已替换为可编辑的示例提示词，使用 GPU / \(steps) 步 / \(size.0)×\(size.1)。这不是模型提示词重写；蒙版与标注作为视觉参考，不保证逐像素锁定未编辑区。"
    }
    func applyQwen21TurboPreset() {
        guard !imageInputsBusy else { message = "请等待素材导入完成。"; return }
        configureQwen21TurboPreset()
    }
    private func configureQwen21TurboPreset() {
        guard let adapter = draft.qwen21TurboLoRA,
              let index = draft.loras.firstIndex(where: { $0.id == adapter.id }) else {
            message = "请先启用单个 Qwen 2.1 Viggle 六步 r128 / r256 LoRA。"
            return
        }
        draft.width = 512; draft.height = 512; draft.steps = 6
        draft.frames = 1; draft.audio = false
        draft.loras[index].role = "transformer"; draft.loras[index].strength = 1
        draft.loraStrategy = "inference_time"
        draft.profilePath = ""; draft.acceleration = StudioAcceleration(policy: "gpu")
        draft.streaming = StudioStreamingState()
        draft.qwen21DiTCache = "off"
        draft.qwen21DiTW8A8 = false
        draft.qwen21DiTSmoothQuantConvRot = false
        message = "已应用六步 LoRA 预设：512×512、6 步、纯 GPU、强度 1。编辑支持 1–3 张参考图；此加速采样为近似模式。"
        save()
    }
    func annotateQwen21Asset(_ id: UUID, strokes: [Qwen21AnnotationStroke],
                            output: Qwen21AnnotationOutput = .annotatedImage) async -> Bool {
        guard draft.modelID == "qwen-image-2.1", !imageInputsBusy,
              let original = draft.assets.first(where: { $0.id == id }) else { return false }
        if output == .separateMask && draft.assets.count >= imageImportLimit {
            message = "独立蒙版需要一个参考图位置；请先移除一张图片（最多 \(imageImportLimit) 张，包含蒙版）。"
            return false
        }
        let context = assetImportContext
        importing = true; defer { importing = false }
        var staged: [StudioAsset] = []
        do {
            let render = Task.detached(priority: .userInitiated) {
                try Task.checkCancellation()
                return try Qwen21AnnotationRenderer.render(source: URL(fileURLWithPath: original.path), strokes: strokes, output: output)
            }
            let data = try await withTaskCancellationHandler {
                try await render.value
            } onCancel: { render.cancel() }
            try validateAssetImportContext(context)
            var annotated = try await importer.importData(data)
            staged = [annotated]
            try validateAssetImportContext(context)
            guard draft.modelID == "qwen-image-2.1", let index = draft.assets.firstIndex(where: { $0.id == id }),
                  output != .separateMask || draft.assets.count < imageImportLimit else {
                await importer.discard([annotated]); return false
            }
            annotated.name = original.name + (output == .separateMask ? " · 黑白蒙版" : " · 标注")
            rememberAssets()
            if output == .separateMask {
                // Append, don't insert: existing <imageN> references stay valid.
                draft.assets.append(annotated)
                message = "已添加 <image\(draft.assets.count)> 作为 <image\(index + 1)> 的黑白蒙版：白色编辑、黑色保留。请在提示词中引用这两个编号；属于视觉引导，不保证逐像素锁定。原图与提示词未修改，可撤销。"
            } else {
                annotated.id = original.id
                // The baked annotation is the new preparation baseline. Undo
                // retains the previous asset; later resizing must keep ink.
                draft.assets[index] = annotated
                message = "已在参考 \(index + 1) 使用标注副本；原文件未改动，可撤销。请在提示词中说明圈选 / 涂抹区域的修改，并要求移除标注。"
            }
            draft.operation = "image.edit"
            draft.normalizeQwen21CheckpointRecipe(preferStreaming: false)
            if context.operation != draft.operation { restoreActiveQwenEditOptimization() }
            return true
        } catch {
            await importer.discard(staged)
            message = error.localizedDescription
            return false
        }
    }
    private func validateImageImport() -> Bool {
        guard supportsImageInputs else { message = "当前模型未开放图片输入。已有素材会继续保留。"; return false }
        return true
    }
    @discardableResult func beginImageImportFiles(_ urls: [URL], videoName: String? = nil) -> Bool {
        guard !urls.isEmpty else { return false }
        return beginImageImport { await self.addFiles(urls, videoName: videoName) }
    }
    @discardableResult func beginImageImportProviders(_ providers: [NSItemProvider]) -> Bool {
        guard !providers.isEmpty else { return false }
        return beginImageImport { await self.importProviders(providers) }
    }
    @discardableResult func beginPasteImage(from board: NSPasteboard = .general) -> Bool {
        beginImageImport { await self.pasteImage(from: board) }
    }
    private func beginImageImport(_ operation: @escaping @MainActor () async -> Void) -> Bool {
        guard !importing, imageImportTask == nil else { return false }
        message = nil
        imageImportTask = Task {
            defer { imageImportTask = nil; cancellingImageImport = false }
            await operation()
        }
        return true
    }
    func cancelImageImport() {
        guard let task = imageImportTask, !cancellingImageImport else { return }
        cancellingImageImport = true
        task.cancel()
        // Keep the operation locked until its rollback finishes. A cancelled
        // provider wait resumes immediately, without waiting for its callback.
    }
    private func imageImportErrorMessage(_ error: Error) -> String {
        error is CancellationError ? "图片导入已取消，之前的参考图已保留。" : error.localizedDescription
    }
    private func mediaImportErrorMessage(_ error: Error, video: Bool) -> String {
        guard video else { return imageImportErrorMessage(error) }
        if error is CancellationError { return "视频导入已取消。" }
        if let failure = error as? NativeFailure { return failure.localizedDescription }
        return "无法导入视频。\(error.localizedDescription)"
    }
    func addFiles(_ urls: [URL], videoName: String? = nil) async {
        guard !urls.isEmpty else { return }
        let video = supportsVideoInputs
        guard video || validateImageImport() else { return }
        guard !importing else { return }
        let context = assetImportContext
        importing = true; defer { importing = false }
        var staged: [StudioAsset] = []
        do {
            if video {
                guard urls.count == 1 else { throw NativeFailure(message: "请选择一个视频作为超分源。") }
            } else {
                guard draft.assets.count + urls.count <= imageImportLimit else { throw NativeFailure(message: "最多保留 \(imageImportLimit) 张输入图片。本次未导入任何图片，请减少选择后重试。") }
            }
            for url in urls {
                try Task.checkCancellation()
                if video {
                    var asset = try await importer.importVideoFile(url, preserveTiming: context.modelID == UpscaleModelChoice.relayVSR.rawValue)
                    if let videoName { asset.name = videoName }
                    staged.append(asset)
                } else { staged.append(try await importer.importFile(url)) }
            }
            try validateAssetImportContext(context, additionalImages: video ? 0 : staged.count)
            attach(staged)
        } catch { await importer.discard(staged); message = mediaImportErrorMessage(error, video: video) }
    }
    func pasteImage(from board: NSPasteboard = .general) async {
        guard !supportsVideoInputs else { message = "请点「选择视频…」或从 Finder 拖入源视频。"; return }
        guard validateImageImport() else { return }
        let urls = (board.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL]) ?? []
        if !urls.isEmpty { await addFiles(urls); return }
        // One representation per pasteboard item, even when TIFF and PNG coexist.
        // Some pasteboards expose item-level data only through the board-level
        // accessor (notably unique/headless boards), so preserve that single
        // image as a fallback without importing both representations.
        let itemImages = (board.pasteboardItems ?? []).compactMap {
            $0.data(forType: .png) ?? $0.data(forType: .tiff)
        }
        var images = itemImages
        if images.isEmpty, let image = board.readObjects(forClasses: [NSImage.self], options: nil)?.first as? NSImage,
           let data = image.tiffRepresentation {
            images = [data]
        }
        if images.isEmpty, let data = board.data(forType: .png) ?? board.data(forType: .tiff) {
            images = [data]
        }
        guard !images.isEmpty else { message = "剪贴板中没有图片。可复制图片或 Finder 中的图片文件后粘贴。"; return }
        guard !importing else { return }
        let context = assetImportContext
        importing = true; defer { importing = false }
        var staged: [StudioAsset] = []
        do {
            guard draft.assets.count + images.count <= imageImportLimit else { throw NativeFailure(message: "粘贴后超过 \(imageImportLimit) 张图片，本次未导入。") }
            for image in images { try Task.checkCancellation(); staged.append(try await importer.importData(image)) }
            try validateAssetImportContext(context, additionalImages: staged.count)
            attach(staged)
        } catch { await importer.discard(staged); message = imageImportErrorMessage(error) }
    }
    func importProviders(_ providers: [NSItemProvider]) async {
        guard !providers.isEmpty else { return }
        let video = supportsVideoInputs
        guard video || validateImageImport() else { return }
        guard !importing else { return }
        let context = assetImportContext
        importing = true; defer { importing = false }
        var staged: [StudioAsset] = []
        do {
            if video {
                guard providers.count == 1 else { throw NativeFailure(message: "请拖入一个视频作为超分源。") }
            } else {
                guard draft.assets.count + providers.count <= imageImportLimit else { throw NativeFailure(message: "最多 \(imageImportLimit) 张图片，请减少选择后重试。") }
            }
            for provider in providers {
                try Task.checkCancellation()
                if video {
                    guard provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) else {
                        throw NativeFailure(message: "请从 Finder 拖入一个视频文件。")
                    }
                    let url = try await ItemProviderDataLoader.loadLocalFileURL(
                        provider: provider, invalidPathMessage: "无法读取拖入的视频文件路径。")
                    staged.append(try await importer.importVideoFile(url, preserveTiming: context.modelID == UpscaleModelChoice.relayVSR.rawValue))
                } else {
                    staged.append(try await ItemProviderDataLoader.loadImageAsset(provider: provider, importer: importer))
                }
            }
            try validateAssetImportContext(context, additionalImages: video ? 0 : staged.count)
            attach(staged)
        } catch { await importer.discard(staged); message = mediaImportErrorMessage(error, video: video) }
    }
    private func attach(_ assets: [StudioAsset]) {
        rememberAssets()
        if assets.first?.mediaKind == "video" { draft.assets.removeAll { $0.mediaKind == "video" } }
        draft.assets.append(contentsOf: assets)
        if draft.operation == "video.keyframes" {
            for asset in assets where asset.mediaKind == "image" {
                if draft.firstKeyframe == nil { draft.initImageID = asset.id }
                else if draft.lastKeyframe == nil && asset.id != draft.initImageID { draft.lastImageID = asset.id }
            }
        } else if draft.initImageID == nil { draft.initImageID = assets.first?.id }
        if draft.isNativeUpscale, let source = assets.last {
            draft.initImageID = source.id
            synchronizeUpscaleSource(resetSeedSize: true)
        }
        message = draft.operation == "image.generate"
            ? (draft.modelID == "qwen-image-2.1"
                ? "图片已保留。请选择「图片编辑」让它们参与生成。"
                 : "图片已保留。请选择「单图修改」或「参考编辑」让它们参与生成。") : nil
    }
    private func replacedDrafts(for job: NativeJob) -> [StudioDraft] {
        let operation = job.request.operation ?? "image.generate"
        if operation == "image.upscale", UpscaleVariant.from(modelID: job.request.model) != nil { return [draft] }
        if operation.hasSuffix(".upscale") { return isCreationDraft(draft) ? [] : [draft] }
        if isCreationDraft(draft) { return [draft] }
        return [draft] + [creationDraft].compactMap { $0 }
    }

    func historyReuseReplacesDraft(_ job: NativeJob) -> Bool { !replacedDrafts(for: job).isEmpty }

    private func historySnapshots(_ drafts: [StudioDraft], imageUpscaleSource: String?) -> [PreservedHistoryDraft] {
        drafts.enumerated().map { index, draft in
            PreservedHistoryDraft(draft: draft, imageUpscaleSource: index == 0 ? imageUpscaleSource : nil)
        }
    }

    @discardableResult private func writePreservedHistory(_ entries: [PreservedHistoryDraft]) -> Bool {
        do {
            if let preservedHistoryReadError { throw preservedHistoryReadError }
            try FileManager.default.createDirectory(at: preservedHistoryFile.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONEncoder().encode(entries).write(to: preservedHistoryFile, options: .atomic)
            preservedHistoryDrafts = entries
            return true
        } catch {
            message = "无法保存保留的草稿。\(error.localizedDescription)"
            return false
        }
    }

    @discardableResult func restorePreservedHistoryDraft(_ id: UUID, imageUpscaleSource: String? = nil) -> Bool {
        guard !imageInputsBusy, let entry = preservedHistoryDrafts.first(where: { $0.id == id }) else { return false }
        var restored = entry.draft
        var replaced = [draft]
        if !isCreationDraft(draft), isCreationDraft(restored), let creationDraft { replaced.append(creationDraft) }
        let retained = historySnapshots(replaced, imageUpscaleSource: imageUpscaleSource) + preservedHistoryDrafts
        guard writePreservedHistory(retained) else { return false }

        let savedInstallation = readableHistoryModelPath(restored.modelPath)
        restored.modelPaths = draft.modelPaths
        if let savedInstallation {
            restored.modelPaths[restored.modelID] = savedInstallation
        }
        restored.modelLoRAs = draft.modelLoRAs
        restored.modelLoRAs[restored.modelID] = restored.loras
        restored.tinyVAEPaths = draft.tinyVAEPaths
        restored.ltxPrunaVAEPath = draft.ltxPrunaVAEPath
        restored.promptEnhancerPath = draft.promptEnhancerPath
        let savedUpscaleModel = readableHistoryModelPath(restored.upscaleModelPath)
        restored.upscaleModelPaths = draft.upscaleModelPaths
        if !draft.upscaleModelPath.isEmpty { restored.upscaleModelPaths[draft.upscaleVariant.rawValue] = draft.upscaleModelPath }
        if let savedUpscaleModel {
            restored.upscaleModelPaths[restored.upscaleVariant.rawValue] = savedUpscaleModel
        }
        restored.upscaleModelPath = restored.upscaleModelPaths[restored.upscaleVariant.rawValue] ?? ""
        restored.normalizeLTXTiming()
        restored.normalizeQwen21CheckpointRecipe(preferStreaming: false)
        if isCreationDraft(draft), !isCreationDraft(restored) { creationDraft = draft }
        draft = restored
        rememberQwenEditOptimization()
        undoAssets = []; lastSeed = nil
        message = "已恢复保留的草稿。"
        save()
        if saved { writePreservedHistory(retained.filter { $0.id != id }) }
        workspaceResetID = UUID()
        return true
    }

    private struct VideoHistoryReceipt: Decodable {
        let schema_version: Int
        let model: String
        let operation: String
        let output: String
        var width: Int?
        var height: Int?
        var source_width: Int?
        var source_height: Int?
        var frames: Int?
        var fps: Double?
    }

    private func recoveredVideoSource(_ job: NativeJob) -> (width: Int, height: Int, frames: Int?, fps: Int?) {
        let request = job.request
        let receipt = job.resultJSON.flatMap { json -> VideoHistoryReceipt? in
            guard let value = try? JSONDecoder().decode(VideoHistoryReceipt.self, from: Data(json.utf8)),
                  value.schema_version == 1, value.model == request.model, value.operation == request.operation,
                  value.output == request.output else { return nil }
            return value
        }
        var dimensions = (0, 0)
        if request.operation == "video.upscale" {
            switch UpscaleModelChoice(rawValue: request.model) {
            case .relayVSR:
                // RelayVSR produces exactly 2× the oriented source size.
                let candidates = [(receipt?.width ?? 0, receipt?.height ?? 0), (request.width, request.height)]
                if let (width, height) = candidates.first(where: { width, height in
                    (2...4096).contains(width) && (2...4096).contains(height) && width % 2 == 0 && height % 2 == 0
                }) {
                    dimensions = (width / 2, height / 2)
                }
            case .seedvr2:
                if let width = receipt?.source_width, let height = receipt?.source_height,
                   width > 0, height > 0, Double(width) * Double(height) <= 80_000_000 {
                    dimensions = (width, height)
                }
            default: break
            }
        }
        let frames = [request.frames, receipt?.frames ?? 0].first { $0 > 0 }
        let recordedFPS = receipt?.fps.flatMap { rate in
            (1...120).contains(rate) ? Int(rate.rounded()) : nil
        }
        let fps = request.fps.flatMap { $0 > 0 ? $0 : nil } ?? recordedFPS
        return (dimensions.0, dimensions.1, frames, fps)
    }

    @discardableResult func reuse(_ job: NativeJob, preservingCurrentDraft: Bool = true, imageUpscaleSource: String? = nil) -> Bool {
        guard !imageInputsBusy else { message = "请等待素材导入完成。"; return false }
        if preservingCurrentDraft {
            var replaced = replacedDrafts(for: job)
            if replaced.isEmpty, imageUpscaleSource != nil { replaced.append(draft) }
            let snapshots = historySnapshots(replaced, imageUpscaleSource: imageUpscaleSource)
            if !snapshots.isEmpty, !writePreservedHistory(snapshots + preservedHistoryDrafts) {
                return false
            }
        }
        let request = job.request
        let recordedModelPath = readableHistoryModelPath(job.modelPath)
        let modelPathNotice = job.modelPath?.isEmpty == false && recordedModelPath == nil
            ? "原模型位置不可用，请核对当前模型配置。" : ""
        if request.operation?.hasSuffix(".upscale") == true, isCreationDraft(draft) { save() }
        if let variant = UpscaleVariant.from(modelID: request.model), request.operation == "image.upscale" {
            draft.upscaleModelPaths[draft.upscaleVariant.rawValue] = draft.upscaleModelPath
            draft.upscaleVariant = variant
            if let recordedModelPath { draft.upscaleModelPaths[variant.rawValue] = recordedModelPath }
            draft.upscaleModelPath = draft.upscaleModelPaths[variant.rawValue] ?? ""
            draft.upscaleCompute = UpscaleCompute(rawValue: request.execution) ?? .gpu
            message = "已恢复超分设置，可以重新选择原图。" + modelPathNotice
            save(); workspaceResetID = UUID(); return true
        }
        changingInstallation = true
        defer { changingInstallation = false }
        draft.modelLoRAs[draft.modelID] = draft.loras
        draft.modelID = request.model
        if let recordedModelPath { draft.modelPaths[request.model] = recordedModelPath }
        draft.prompt = request.prompt; draft.width = request.width; draft.height = request.height
        draft.steps = request.steps; draft.frames = request.frames; draft.fps = request.fps ?? 24
        draft.normalizeLTXTiming()
        draft.audio = request.audio ?? false; draft.seedText = String(request.seed); draft.randomSeed = false
        draft.operation = request.operation ?? "image.generate"
        draft.streaming = StudioStreamingState()
        if let target = job.publicStreamingTargetBytes,
           let selection = StudioStreamingSelection.from(targetBytes: target) {
            draft.streaming.selection = selection
            draft.streaming.userSelected = true
            // Historical resolution is display data. The next run must query
            // and validate the installation again before binding this intent.
            draft.streaming.status = "unknown"
        }
        draft.ltxBackend = request.ltx_backend ?? "auto"
        draft.ltxVideoVAE = request.ltx_video_vae ?? "conv"
        if let path = request.ltx_video_vae_path { draft.ltxPrunaVAEPath = path }
        draft.ltxFastAV = request.ltx_fast_av ?? true
        draft.ltxVideoAttentionBatch = request.ltx_video_attention_batch ?? false
        draft.ltxAccelerationMode = request.ltx_sol_stage2 == true
            ? (request.ltx_stage2_text_rows == 256 ? "fast_approx" : "sol") : "quality"
        draft.residency = request.residency ?? "resident"; draft.profilePath = request.profile ?? ""
        draft.seedvr2VAE = request.seedvr2_vae
        if request.model == "z-image-turbo" {
            draft.zImageStreamingBudgetGiB = Int(min((request.memory_budget_bytes ?? 0) >> 30, 12))
        }
        draft.acceleration = StudioAcceleration(policy: request.profile == nil ? request.execution : "profile", manifest: request.ane_manifest ?? "", compileGPU: request.compile_gpu, qwen21W8A8: request.qwen21_staged_fast ?? request.qwen21_w8a8)
        if let options = job.runtimeOptions {
            draft.acceleration?.runtimeAneProfileID = options.profile_id
            draft.acceleration?.runtimeDescriptor = options.descriptor_path
            draft.acceleration?.manifest = ""
        }
        draft.dynamicText = request.dynamic_text
        draft.promptEnhance = request.prompt_enhance ?? false
        draft.promptEnhanceEditExperimental = request.prompt_enhance_edit_experimental ?? false
        draft.promptEnhancerPath = request.prompt_enhancer_path ?? ""
        draft.qwen21DiTCache = request.qwen21_dit_cache ?? "off"
        let cacheMiB: Int
        if request.model == Qwen21Installation.modelID, request.residency != "streamed" {
            cacheMiB = qwenEditOptimization(for: draft.modelPath)?.weightCacheMiB ?? 0
        } else {
            cacheMiB = Int(min((request.qwen21_stream_weight_budget_bytes ?? 0) >> 20, 16384))
        }
        Self.applyQwenWeightCacheBudget(cacheMiB, to: &draft)
        draft.qwen21DiTW8A8 = request.qwen21_dit_w8a8 ?? false
        draft.qwen21DiTSmoothQuantConvRot = request.qwen21_dit_smoothquant_convrot ?? false
        draft.tinyVAEEncoder = request.tiny_vae?.encoder ?? "original"
        draft.tinyVAEDecoder = request.tiny_vae?.decoder ?? "original"
        draft.tinyPreview = request.tiny_vae?.preview ?? false
        draft.tinyPreviewInterval = request.tiny_vae?.interval ?? 2
        if let tiny = request.tiny_vae { draft.tinyVAEPaths[draft.tinyArchitecture] = tiny.path }
        // A generated image's standard request does not describe the user's
        // editing preference. Restore that field only for editing histories.
        if request.model != "qwen-image-2.1" || draft.operation == "image.edit" {
            draft.qwen21ReferenceSize = request.qwen21_reference_size ?? 1024
            draft.qwen21ReferencePixelBudget = request.qwen21_reference_pixel_budget
        }
        // A snapshot is all-or-nothing: mismatched paths/order must not attach
        // another input's original baseline. Older histories retain the fallback.
        let savedAssets = job.reusableInputAssets
        let videoSource = savedAssets == nil && (request.inputs ?? []).contains { $0.kind == "video" }
            ? recoveredVideoSource(job) : nil
        draft.assets = savedAssets ?? (request.inputs ?? []).map { input in
            let url = URL(fileURLWithPath: input.path)
            if input.kind == "video", let videoSource {
                return StudioAsset(path: input.path, name: url.lastPathComponent,
                                   width: videoSource.width, height: videoSource.height, kind: input.kind,
                                   frames: videoSource.frames, fps: videoSource.fps)
            }
            let source = CGImageSourceCreateWithURL(url as CFURL, nil)
            let info = source.flatMap { CGImageSourceCopyPropertiesAtIndex($0, 0, nil) as? [CFString: Any] }
            let width = info?[kCGImagePropertyPixelWidth] as? Int ?? 0
            let height = info?[kCGImagePropertyPixelHeight] as? Int ?? 0
            let rotated = (info?[kCGImagePropertyOrientation] as? Int ?? 1) >= 5
            return StudioAsset(path: input.path, name: url.lastPathComponent,
                               width: rotated ? height : width, height: rotated ? width : height,
                               kind: input.kind)
        }
        draft.loras = (request.loras ?? []).map { StudioLoRA(path: $0.path, strength: $0.strength, role: $0.role) }
        draft.modelLoRAs[request.model] = draft.loras
        draft.loraStrategy = request.lora_strategy ?? "auto"
        draft.initImageID = draft.assets.first?.id
        draft.lastImageID = nil
        if draft.operation == "video.keyframes", let inputs = request.inputs {
            draft.initImageID = zip(inputs, draft.assets).first { $0.0.role == "first_frame" }?.1.id
            draft.lastImageID = zip(inputs, draft.assets).first { $0.0.role == "last_frame" }?.1.id
        }
        draft.strength = request.inputs?.first?.strength ?? 0.75
        draft.applyLTXStreamingDefault()
        draft.normalizeQwen21CheckpointRecipe(preferStreaming: false)
        rememberQwenEditOptimization()
        undoAssets = []
        message = "已恢复此任务的模型、输入顺序与生成参数，请核对后重新生成。" + modelPathNotice
        if request.model == "ltx-2.5-distilled", draft.residency == "streamed",
           request.residency != "streamed", !draft.usesPublicStreaming {
            message = (message ?? "") + "已按当前默认设置启用分块流式加载，避免恢复旧的常驻内存策略。"
        }
        save()
        workspaceResetID = UUID()
        return true
    }
    func selectUpscaleVariant(_ variant: UpscaleVariant) {
        draft.upscaleModelPaths[draft.upscaleVariant.rawValue] = draft.upscaleModelPath
        draft.upscaleVariant = variant
        draft.upscaleModelPath = draft.upscaleModelPaths[variant.rawValue] ?? ""
        save()
    }
    var generationUpscaleVariant: UpscaleVariant? {
        draft.upscaleAfterGeneration ? draft.upscaleVariant : nil
    }
    /// Generation engines and auxiliary upscalers share the library index, but not the engine picker.
    var libraryModelPaths: [String: String] {
        var paths = draft.modelPaths
        for variant in UpscaleVariant.allCases {
            let path = variant == draft.upscaleVariant ? draft.upscaleModelPath : draft.upscaleModelPaths[variant.rawValue] ?? ""
            if !path.isEmpty { paths[variant.modelID] = path }
        }
        return paths
    }
    func applyLibraryInstallation(_ item: LibraryInstallation, replace: Bool) {
        if let variant = UpscaleVariant.from(modelID: item.modelID) {
            guard replace || !StudioDraft.hasReadableModelInstallation(at: libraryModelPaths[item.modelID]) else { return }
            draft.upscaleModelPaths[variant.rawValue] = item.path
            if draft.upscaleVariant == variant { draft.upscaleModelPath = item.path }
        } else if replace || !StudioDraft.hasReadableModelInstallation(at: draft.modelPaths[item.modelID]) {
            if draft.modelID == item.modelID {
                selectInstallation(modelID: item.modelID, path: item.path)
                return
            }
            draft.modelPaths[item.modelID] = item.path
        }
        save()
    }
    func selectGenerationUpscale(_ variant: UpscaleVariant?) {
        if let variant { selectUpscaleVariant(variant) }
        draft.upscaleAfterGeneration = variant != nil
        message = nil
        save()
    }
    func rememberUpscaleModel(_ info: UpscaleModelInfo) {
        guard draft.upscaleModelPath == info.path, draft.upscaleCompute == info.compute else { return }
        let variant: UpscaleVariant = info.scale == 2 ? .x2plus : .x4plus
        draft.upscaleVariant = variant; draft.upscaleModelPaths[variant.rawValue] = info.path
        save()
    }
    func newDraft() {
        guard !imageInputsBusy else { message = "请等待素材导入完成。"; return }
        guard activateCreation() else { return }
        var model = models.first { $0.id == draft.modelID && $0.executor }
        if model == nil {
            model = models.first { $0.executor && !(draft.modelPaths[$0.id] ?? "").isEmpty }
                ?? models.first { $0.executor }
            if let model { applyModel(model) }
        }
        if let model {
            let operation = model.isVideo ? "video.generate" : "image.generate"
            let wasEditing = draft.operation == "image.edit"
            draft.operation = model.supports(operation) ? operation : model.availableOperations.first ?? operation
            draft.normalizeQwen21CheckpointRecipe(preferStreaming: wasEditing)
        }
        draft.prompt = ""; draft.assets = []; draft.initImageID = nil; draft.lastImageID = nil
        undoAssets = []; lastSeed = nil
        message = nil
        workspaceResetID = UUID()
    }
}
