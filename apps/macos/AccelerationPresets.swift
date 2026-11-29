import Foundation
import Darwin

struct AccelerationHardware: Equatable, Sendable {
    let chip: String
    let memoryBytes: UInt64

    init(chip: String, memoryGiB: UInt64) {
        self.chip = chip
        self.memoryBytes = memoryGiB << 30
    }

    init?(systemJSON: String, cpuFallback: @autoclosure () -> String? = nil) {
        struct Report: Decodable {
            let gpu: String
            let physical_memory_bytes: UInt64
        }
        guard let report = try? JSONDecoder().decode(Report.self, from: Data(systemJSON.utf8)),
              report.physical_memory_bytes > 0 else { return nil }
        let name = report.gpu.hasPrefix("Apple ") ? report.gpu : cpuFallback()
        guard let name, name.hasPrefix("Apple ") else { return nil }
        chip = name
        memoryBytes = report.physical_memory_bytes
    }

    static let current = Self(systemJSON: NativeEngine.system(), cpuFallback: cpuBrand())
    private static func cpuBrand() -> String? {
        var size = 0
        guard sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0) == 0,
              size > 1, size < 256 else { return nil }
        var bytes = [CChar](repeating: 0, count: size)
        guard sysctlbyname("machdep.cpu.brand_string", &bytes, &size, nil, 0) == 0 else { return nil }
        return String(cString: bytes)
    }
    static let m5Pro24 = Self(chip: "Apple M5 Pro", memoryGiB: 24)

    var title: String {
        "\(chip) · \(ByteCountFormatter.string(fromByteCount: Int64(clamping: memoryBytes), countStyle: .memory))"
    }
}

/// Only measured hardware/workload combinations belong here. Presets locate
/// local compiled artifacts; they never compile or change the request's shape.
struct ANEManifestPreset: Identifiable, Sendable {
    let id: String
    let hardware: AccelerationHardware
    let modelID: String
    let title: String
    let rows: Int
    let mlpWidth: Int
    let aneChannels: Int
    let activationPrecision: String
    let steps: ClosedRange<Int>
    let residency: String
    let residencyTitle: String
    let checkpointNames: Set<String>
    var enumeratedRows: [Int]? = nil

    private static let catalog = [
        // docs/status/qwen21-m5-24gb-2026-10-16/04-dbcache.md
        Self(id: "m5pro24-qwen-w8a8", hardware: .m5Pro24, modelID: "qwen-image-2.1",
             title: "W8A8 · 1024 行 / 6144 通道", rows: 1024, mlpWidth: 12288, aneChannels: 6144,
             activationPrecision: "int8", steps: 20...40, residency: "component_staged", residencyTitle: "分阶段加载",
             checkpointNames: ["qwen_image_2.1_bf16.safetensors"]),
        // docs/experiments/m5/m5-ane-adaptation.md and z-image-int8-streaming-2026-09-20.md
        Self(id: "m5pro24-z-image-w8a16", hardware: .m5Pro24, modelID: "z-image-turbo",
             title: "W8A16 · 1120 行 / 4096 通道", rows: 1120, mlpWidth: 10240, aneChannels: 4096,
             activationPrecision: "fp16", steps: 8...8, residency: "streamed", residencyTitle: "流式加载",
             checkpointNames: ["z_image_turbo_bf16.safetensors", "z_image_turbo_int8_convrot.safetensors"],
             enumeratedRows: Array(stride(from: 1056, through: 1536, by: 32))),
        // docs/public/FLUX_PREPARATION.md, the qualified 512² automatic case
        Self(id: "m5pro24-flux4-w8a16", hardware: .m5Pro24, modelID: "flux2-klein-4b",
             title: "W8A16 · 1088 行 / 6144 通道", rows: 1088, mlpWidth: 9216, aneChannels: 6144,
             activationPrecision: "fp16", steps: 4...4, residency: "resident", residencyTitle: "常驻",
             checkpointNames: ["diffusion_pytorch_model.safetensors"])
    ]

    static func available(for hardware: AccelerationHardware?, modelID: String) -> [Self] {
        catalog.filter { $0.hardware == hardware && $0.modelID == modelID }
    }

    var workload: String {
        let stepCount = steps.lowerBound == steps.upperBound ? String(steps.lowerBound) : "\(steps.lowerBound)–\(steps.upperBound)"
        let textLimit = modelID == "flux2-klein-4b" ? " · 动态短文本" : ""
        return "512×512 文生图 · \(stepCount) 步 · \(residencyTitle) · 无 LoRA" + textLimit
    }

    func configurationIssue(_ draft: StudioDraft) -> String? {
        guard draft.modelID == modelID, draft.operation == "image.generate",
              draft.width == 512, draft.height == 512, steps.contains(draft.steps),
              draft.residency == residency, draft.activeAssets.isEmpty, draft.activeLoRAs.isEmpty,
              !draft.usesPublicStreaming, !draft.usesRuntimeANE,
              !draft.promptEnhance, !draft.promptEnhanceEditExperimental,
              modelID != "qwen-image-2.1" || draft.promptEnhancerPath.isEmpty && !draft.usesQwen21InstalledRecipe,
              modelID != "z-image-turbo" || draft.zImageVariant?.id != "nvfp4" else {
            return "此预设适用于\(workload)。请先调整当前草稿。"
        }
        if modelID == "flux2-klein-4b", !draft.dynamicText {
            return "此固定分区需要开启动态文本。关闭时输入会填充到 1536 行。"
        }
        return draft.modelPath.isEmpty ? "请先配置当前模型的权重。" : nil
    }

    func matches(_ partition: LibraryANEPartition) -> Bool {
        guard let geometry = partition.geometry else { return false }
        let matchingRows = (partition.inputMode == "fixed" && partition.buckets == [rows]) ||
            (partition.inputMode == "enumerated" && partition.buckets == enumeratedRows)
        return partition.modelID == modelID && partition.kind == "compiled" &&
            matchingRows && partition.loras.isEmpty &&
            geometry.mlpWidth == mlpWidth && geometry.startChannel == 0 && geometry.endChannel == aneChannels &&
            geometry.variant == "int8_pc" && geometry.activationPrecision == activationPrecision && !geometry.specialized &&
            (modelID != "qwen-image-2.1" || geometry.hasQwenStagedGraphIdentity == true) &&
            checkpointNames.contains(URL(fileURLWithPath: partition.checkpoint).lastPathComponent)
    }

    func resolve(modelPath: String, preferred: String, partitions: [LibraryANEPartition], cache: URL) throws -> URL {
        let localCache = (try? FileManager.default.contentsOfDirectory(at: cache, includingPropertiesForKeys: nil)) ?? []
        let cached = localCache.filter { $0.lastPathComponent.hasPrefix("manifest-") && $0.pathExtension == "json" }.map(\.path)
        let registered = AccelerationDiscovery.registeredCompiled(partitions, modelID: modelID, modelPath: modelPath)
        let paths = [preferred] + registered.map(\.path) + cached.sorted()
        var checked = Set<String>()
        for path in paths where !path.isEmpty && checked.insert(path).inserted {
            try Task.checkCancellation()
            let url = URL(fileURLWithPath: path)
            guard let item = try? LibraryANEPartition.inspect(modelID: modelID, manifest: url, compiledGPU: hardware.chip),
                  matches(item),
                  !AccelerationDiscovery.registeredCompiled([item], modelID: modelID, modelPath: modelPath).isEmpty
            else { continue }
            return URL(fileURLWithPath: item.path)
        }
        throw NativeFailure(message: "未找到匹配当前权重与系统的编译分区。请先从文件添加，或编译并登记匹配的源分区。")
    }
}
