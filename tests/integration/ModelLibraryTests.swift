import Foundation
import Darwin

@main struct ModelLibraryTests {
    @MainActor static func main() async throws {
        func check(_ value: Bool, _ message: String) throws {
            if !value { throw NativeFailure(message: message) }
        }
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("tc-model-switch-\(UUID())")
        defer { try? FileManager.default.removeItem(at: directory) }
        let restoredPaths = directory.appendingPathComponent("model-path-restore")
        try FileManager.default.createDirectory(at: restoredPaths, withIntermediateDirectories: true)
        let savedPath = restoredPaths.appendingPathComponent("studio-draft.json")
        let legacyPath = directory.appendingPathComponent("legacy-flux").path
        let fluxPath = directory.appendingPathComponent("registered-flux").path
        let previousFlux = getenv("TURBOCIDER_FLUX_MODEL").map { String(cString: $0) }
        setenv("TURBOCIDER_FLUX_MODEL", legacyPath, 1)
        defer {
            if let previousFlux { setenv("TURBOCIDER_FLUX_MODEL", previousFlux, 1) }
            else { unsetenv("TURBOCIDER_FLUX_MODEL") }
        }
        var savedDraft = StudioDraft()
        savedDraft.modelID = "z-image-turbo"
        savedDraft.modelPaths["flux2-klein-4b"] = fluxPath
        try JSONEncoder().encode(savedDraft).write(to: savedPath)
        try check(StudioState(directory: restoredPaths, models: []).draft.modelPaths["flux2-klein-4b"] == fluxPath,
                  "Relaunch with an unconfigured active model replaced the saved FLUX installation")
        savedDraft.modelPaths["flux2-klein-4b"] = ""
        try JSONEncoder().encode(savedDraft).write(to: savedPath)
        try check(StudioState(directory: restoredPaths, models: []).draft.modelPaths["flux2-klein-4b"] == "",
                  "Relaunch restored a removed FLUX installation from legacy settings")
        savedDraft.modelPaths["flux2-klein-4b"] = nil
        savedDraft.modelPaths["z-image-turbo"] = directory.appendingPathComponent("registered-z-image").path
        try JSONEncoder().encode(savedDraft).write(to: savedPath)
        try check(StudioState(directory: restoredPaths, models: []).draft.modelPaths["flux2-klein-4b"] == legacyPath,
                  "Legacy FLUX installation was not migrated when another model was configured")
        print("PASS: persisted model path, explicit removal and legacy migration across relaunch")
        let accelerationStudio = StudioState(directory: directory.appendingPathComponent("acceleration-settings"), models: [])
        var beforeResolution = StudioDraft()
        beforeResolution.modelID = "z-image-turbo"
        beforeResolution.modelPaths[beforeResolution.modelID] = "/fixture/old-installation"
        beforeResolution.acceleration = StudioAcceleration(policy: "gpu_ane", sourceManifest: "/fixture/source.json")
        beforeResolution.prompt = "Clouds above a mountain"
        var resolved = beforeResolution
        resolved.acceleration?.manifest = "/fixture/compiled.json"
        let changes: [(String, (inout StudioDraft) -> Void)] = [
            ("path", { $0.modelPaths[$0.modelID] = "/fixture/new-installation" }),
            ("manifest", { $0.acceleration?.manifest = "/fixture/new-selection.json" }),
            ("cache", { $0.acceleration?.coreMLCache = "/fixture/new-cache" }),
            ("prompt", { $0.prompt = "Different prompt and token count" })
        ]
        let settingsEncoder = JSONEncoder(); settingsEncoder.outputFormatting = [.sortedKeys]
        for (name, change) in changes {
            accelerationStudio.draft = beforeResolution
            change(&accelerationStudio.draft)
            let expected = try settingsEncoder.encode(accelerationStudio.draft)
            accelerationStudio.rememberAcceleration(resolved, from: beforeResolution)
            try check(try settingsEncoder.encode(accelerationStudio.draft) == expected,
                      "Delayed acceleration resolution overwrote changed \(name)")
        }
        accelerationStudio.draft = beforeResolution
        accelerationStudio.rememberAcceleration(resolved, from: beforeResolution)
        try check(accelerationStudio.draft.acceleration?.manifest == resolved.acceleration?.manifest,
                  "Current acceleration resolution did not publish its result")
        print("PASS: delayed acceleration settings preserve a newer model installation, manifest, cache or prompt")
        try await ModelLibraryRegistrationRegression.run(directory: directory)
        let scanRoot = directory.appendingPathComponent("scan-fixture")
        for (index, folder) in ["lora", "loras", "split_files/lora", "models/loras"].enumerated() {
            let path = scanRoot.appendingPathComponent(folder)
            try FileManager.default.createDirectory(at: path, withIntermediateDirectories: true)
            try Data("tiny adapter fixture".utf8).write(to: path.appendingPathComponent("adapter-\(index).safetensors"))
            try Data().write(to: path.appendingPathComponent("ignore.txt"))
        }
        try FileManager.default.createDirectory(at: scanRoot.appendingPathComponent("lora/not-a-file.safetensors"), withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: scanRoot.appendingPathComponent("loras/duplicate.safetensors"), withDestinationURL: scanRoot.appendingPathComponent("lora/adapter-0.safetensors"))
        let linkedSource = scanRoot.appendingPathComponent("external-adapter.safetensors")
        try Data([1]).write(to: linkedSource)
        try FileManager.default.createSymbolicLink(at: scanRoot.appendingPathComponent("lora/linked.safetensors"), withDestinationURL: linkedSource)
        let scanned = try ModelLibraryController.discoverLoRAFiles(in: scanRoot)
        try check(scanned.count == 5, "Local lora/loras scan missed a folder or linked file, duplicated a link, or accepted non-files")
        let studio = StudioState(directory: directory)
        studio.selectModel("z-image-turbo")
        studio.draft.loras = [StudioLoRA(path: "/fixture/z.safetensors", strength: 0.6)]
        studio.selectModel("flux2-klein-4b")
        try check(studio.draft.loras.isEmpty, "Z-Image LoRA leaked into FLUX")
        studio.selectModel("z-image-turbo")
        try check(studio.draft.loras.first?.strength == 0.6, "Model switch lost LoRA settings")
        studio.save()
        let restored = StudioState(directory: directory)
        restored.selectModel("flux2-klein-4b")
        restored.selectModel("z-image-turbo")
        try check(restored.draft.loras.first?.path == "/fixture/z.safetensors", "LoRA association did not survive restart")
        let fm = FileManager.default
        let source = directory.appendingPathComponent("source")
        for folder in ["models/diffusion_models", "models/vae", "text_encoder", "tokenizer"] {
            try fm.createDirectory(at: source.appendingPathComponent(folder), withIntermediateDirectories: true)
        }
        for file in ["models/diffusion_models/z_image_turbo_bf16.safetensors", "models/vae/ae.safetensors", "text_encoder/model.safetensors", "tokenizer/tokenizer.json"] {
            try Data("fixture".utf8).write(to: source.appendingPathComponent(file))
        }
        let oldParent = directory.appendingPathComponent("old-output")
        let old = try ZImageInstallation.install(model: source, sharedText: nil, directory: oldParent)
        let migrated = try ZImageInstallation.install(model: old, sharedText: nil, directory: directory.appendingPathComponent("library/bindings"))
        try fm.removeItem(at: oldParent)
        try check(ZImageInstallation.splitDirectory(migrated) != nil && ZImageInstallation.hasSharedText(migrated), "Migrated binding still depends on old output")
        try fm.removeItem(at: source.appendingPathComponent("models/diffusion_models/z_image_turbo_bf16.safetensors"))
        let inspection = InstallationInspection.inspect(modelID: "z-image-turbo", root: migrated)
        try check(!inspection.issues.isEmpty, "Broken weight link was not diagnosed")
        let catalog = StudioModel.catalog()
        guard let ltx = catalog.first(where: { $0.id == "ltx-2.5-distilled" }),
              let z = catalog.first(where: { $0.id == "z-image-turbo" }),
              let flux = catalog.first(where: { $0.id == "flux2-klein-4b" }),
              let h3 = catalog.first(where: { $0.id == "minimax-h3-turbo" }) else {
            throw NativeFailure(message: "Native catalog is incomplete")
        }
        try check(ltx.acceptsImageInputs &&
                  ltx.availableOperations == ["video.generate", "video.image", "video.keyframes"],
                  "LTX browser did not expose image-to-video and endpoint keyframes")
        try check(!z.acceptsImageInputs && z.availableOperations == ["image.generate"], "Z-Image browser accepts images")
        try check(flux.acceptsImageInputs && h3.acceptsImageInputs, "Validated reference inputs are hidden")
        try check(ltx.canGenerateAudio && !z.canGenerateAudio &&
                  !flux.canGenerateAudio && h3.canGenerateAudio,
                  "Audio gate differs from executable model capabilities")
        try check(z.matchesLibrarySearch("Z-IMAGE turbo", path: ""), "Case-insensitive model search failed")
        try check(z.matchesLibrarySearch("文字", path: ""), "Capability search failed")
        try check(ltx.matchesLibrarySearch("视频", path: ""), "Video search failed")
        try check(z.matchesLibrarySearch("external Models", path: "/external/Models/z"), "Path search failed")
        try check(!z.matchesLibrarySearch("Z-Image nonexistent", path: ""), "Search words were not intersected")
        try check(catalog.allSatisfy { $0.matchesLibrarySearch(" \n ", path: "") }, "Blank search should show all entries")
        let unavailable = StudioModel(id: "fixture", name: "Fixture", executor: false, output: "video", operations: ["video.image"], default_steps: 1, default_frames: 1, default_width: 64, default_height: 64)
        try check(!unavailable.acceptsImageInputs && unavailable.availableOperations.isEmpty, "Disabled executor advertised operations")
        try checkOriginalGPUReset(in: directory, models: catalog)
        print("PASS: catalog capability gates, text/image distinction, name/path/multilingual search")
    }

    @MainActor private static func checkOriginalGPUReset(in directory: URL, models: [StudioModel]) throws {
        func check(_ value: Bool, _ message: String) throws {
            if !value { throw NativeFailure(message: message) }
        }
        func install(_ name: String, modelID: String, files: [String]) throws -> LibraryInstallation {
            let root = directory.appendingPathComponent(name)
            for file in files {
                let target = root.appendingPathComponent(file)
                try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
                if file.hasSuffix(".safetensors") {
                    let header = Data(#"{"weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#.utf8)
                    var length = UInt64(header.count).littleEndian
                    var bytes = withUnsafeBytes(of: &length) { Data($0) }
                    bytes.append(header)
                    bytes.append(contentsOf: [0, 0])
                    try bytes.write(to: target)
                } else {
                    try Data(#"{"model":"fixture"}"#.utf8).write(to: target)
                }
            }
            return LibraryInstallation(id: name, modelID: modelID, name: name, path: root.path, managed: false,
                                       components: [:], createdAt: Date())
        }
        let qwenID = "qwen-image-2.1"
        let qwenSupport = ["vae/qwen_image_2.1_vae_bf16.safetensors", "processor/tokenizer.json"]
        let qwenInput = try install("qwen-turbo", modelID: qwenID, files: qwenSupport + [
            "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
            "text_encoders/qwen3vl_8b_int8_convrot.safetensors"])
        let mixed = try install("qwen-mixed", modelID: qwenID, files: qwenSupport + [
            "diffusion_models/qwen_image_2.1_bf16.safetensors", "text_encoders/qwen3vl_8b_int8_convrot.safetensors"])
        let qwenBase = try install("qwen-base", modelID: qwenID, files: qwenSupport + [
            "diffusion_models/qwen_image_2.1_bf16.safetensors", "text_encoders/qwen3vl_8b_bf16.safetensors"])
        let truncated = try install("qwen-truncated", modelID: qwenID, files: qwenSupport + [
            "diffusion_models/qwen_image_2.1_bf16.safetensors", "text_encoders/qwen3vl_8b_bf16.safetensors"])
        try Data([1]).write(to: URL(fileURLWithPath: truncated.path).appendingPathComponent("diffusion_models/qwen_image_2.1_bf16.safetensors"))

        var draft = StudioDraft()
        draft.modelID = qwenID
        draft.modelPaths[qwenID] = qwenInput.path
        draft.operation = "image.edit"
        draft.prompt = "Keep the original input"
        draft.width = 512; draft.height = 768; draft.steps = 8; draft.seedText = "17"
        let reference = directory.appendingPathComponent("fixture-reference.png")
        try Data([1]).write(to: reference)
        draft.assets = [StudioAsset(path: reference.path, name: "reference", width: 512, height: 768)]
        draft.initImageID = draft.assets[0].id
        draft.loras = [StudioLoRA(path: "/fixture/example.safetensors", strength: 0.7)]
        draft.dynamicText = true; draft.residency = "streamed"; draft.streaming.selection = .tier16
        draft.profilePath = "/fixture/profile.json"
        draft.acceleration = StudioAcceleration(policy: "gpu_ane", manifest: "/fixture/partition.json",
            compileGPU: true, qwen21W8A8: true, runtimeAneProfileID: "experiment", runtimeDescriptor: "descriptor")
        draft.qwen21DiTCache = "fast"; draft.qwen21DiTW8A8 = true
        draft.qwen21DiTSmoothQuantConvRot = true; draft.qwen21ReferenceSize = 512
        draft.promptEnhance = true; draft.promptEnhanceEditExperimental = true; draft.upscaleAfterGeneration = true
        draft.tinyVAEEncoder = "tiny"; draft.tinyVAEDecoder = "tiny"; draft.tinyPreview = true
        draft.tinyVAEPaths["taeqi2_1"] = "/fixture/tiny.safetensors"

        let baseline = try draft.originalGPUDraft(installations: [mixed, truncated, qwenBase], models: models)
        try check(baseline.modelPath == qwenBase.path && baseline.steps == 40 &&
                  baseline.operation == draft.operation && baseline.prompt == draft.prompt &&
                  baseline.width == draft.width && baseline.height == draft.height && baseline.seedText == draft.seedText &&
                  baseline.assets == draft.assets && baseline.initImageID == draft.initImageID,
                  "Restore did not select original Qwen weights or lost edit inputs")
        let pair = try baseline.publicStreamingRequest(output: directory.appendingPathComponent("unused.png"))
        let request = pair.legacy
        try check(pair.v2 == nil && request.execution == "gpu" && request.residency == "resident" &&
                  request.ane_manifest == nil && request.profile == nil && request.allow_approximation != true &&
                  request.qwen21_dit_cache == "off" && request.qwen21_dit_w8a8 != true &&
                  request.qwen21_dit_smoothquant_convrot != true && request.qwen21_reference_size == 1024 &&
                  !request.dynamic_text && request.compile_gpu == false && request.prompt_enhance != true && request.tiny_vae == nil &&
                  request.loras == nil && !baseline.upscaleAfterGeneration,
                  "Original GPU request still enables a draft optimization")
        try check(baseline.loras.count == 1 && baseline.activeLoRAs.isEmpty &&
                  baseline.tinyVAEPaths == draft.tinyVAEPaths &&
                  baseline.acceleration?.knownManifests?.contains("/fixture/partition.json") == true,
                  "Restore lost the user's configured optimization resources")

        let studio = StudioState(directory: directory.appendingPathComponent("original-gpu"))
        studio.draft = draft
        studio.restoreOriginalGPU(installations: [mixed, truncated])
        try check(studio.draft.modelPath == qwenInput.path && studio.draft.streaming.selection == .tier16 &&
                  studio.message?.contains("原始权重") == true, "Missing original weights partially reset the draft")

        let z = try install("z-base", modelID: "z-image-turbo", files: [
            "split_files/diffusion_models/z_image_turbo_bf16.safetensors", "split_files/vae/ae.safetensors",
            "split_files/text_encoders/qwen_3_4b.safetensors", "tokenizer/tokenizer.json"])
        try FileManager.default.createDirectory(at: URL(fileURLWithPath: z.path).appendingPathComponent("text_encoder"),
                                                withIntermediateDirectories: false)
        draft.modelID = "z-image-turbo-gguf"; draft.operation = "image.generate"
        draft.height = 512; draft.steps = 8
        let zBaseline = try draft.originalGPUDraft(installations: [z], models: models)
        try check(zBaseline.modelID == "z-image-turbo" && zBaseline.modelPath == z.path &&
                  zBaseline.zImageVariant?.id == "bf16" && zBaseline.residency == "resident",
                  "GGUF did not switch to the local Z-Image BF16 installation")

        let lladaID = "llada-image-turbo"
        let lladaFiles = ["text_encoder", "queryformer", "text_projection", "transformer", "vae"]
            .map { $0 + "/weights.safetensors" } + ["tokenizer/tokenizer.json"]
        let linked = try install("llada-linked", modelID: lladaID, files: lladaFiles)
        let lladaBase = try install("llada-base", modelID: lladaID, files: lladaFiles)
        let transformer = "transformer/weights.safetensors"
        let shard = URL(fileURLWithPath: linked.path).appendingPathComponent(transformer)
        try FileManager.default.removeItem(at: shard)
        try FileManager.default.createSymbolicLink(at: shard,
            withDestinationURL: URL(fileURLWithPath: lladaBase.path).appendingPathComponent(transformer))
        draft.modelID = lladaID
        let lladaBaseline = try draft.originalGPUDraft(installations: [linked, lladaBase], models: models)
        try check(lladaBaseline.modelPath == lladaBase.path, "Restore chose a linked LLaDA shard skipped by MLX")
        print("PASS: original GPU restore, source precision, draft and request options, missing weights and GGUF switching")
    }
}

/// The controller talks to a suspended metadata fixture. ANE cases inspect tiny
/// local manifest fixtures; no helper process, user registry, weights or inference
/// is used by these cases.
@MainActor private enum ModelLibraryRegistrationRegression {
    @MainActor private final class Helper {
        var calls: [[String]] = []
        var indexes: [String: LibraryIndex] = [:]
        var holdCommand: String?
        var failInspection = false
        var incompletePaths = Set<String>()
        var unsupportedPaths = Set<String>()
        var failComponentPaths = Set<String>()
        var failPaths = Set<String>()
        var failListOnce = false
        var maximumConcurrentCalls = 0
        private var concurrentCalls = 0
        private var held: CheckedContinuation<Void, Error>?
        var isHeld: Bool { held != nil }

        func release() { let continuation = held; held = nil; continuation?.resume(returning: ()) }
        private func response<T: Encodable>(_ result: T) throws -> Data {
            let value = try JSONSerialization.jsonObject(with: JSONEncoder().encode(result))
            return try JSONSerialization.data(withJSONObject: ["ok": true, "result": value])
        }
        func run(_ arguments: [String]) async throws -> Data {
            calls.append(arguments)
            concurrentCalls += 1; maximumConcurrentCalls = max(maximumConcurrentCalls, concurrentCalls)
            defer { concurrentCalls -= 1 }
            if arguments.first == holdCommand {
                holdCommand = nil
                try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in held = continuation }
            }
            try Task.checkCancellation()
            switch arguments[0] {
            case "components":
                if failComponentPaths.contains(arguments[2]) { throw NativeFailure(message: "fixture component scan failed") }
                return try response(LibraryComponentInventory(modelID: arguments[1], path: arguments[2], supported: true, detail: "fixture", components: []))
            case "inspect":
                if failInspection { throw NativeFailure(message: "fixture inspection failed") }
                var report = InstallationInspection(modelID: arguments[1], path: URL(fileURLWithPath: arguments[2]).standardizedFileURL.path)
                if incompletePaths.contains(arguments[2]) {
                    report.issues = [.init(code: "missing_component", path: "fake.safetensors", message: "fixture model file missing")]
                } else if unsupportedPaths.contains(arguments[2]) {
                    report.issues = [.init(code: "unsupported_model", path: arguments[1], message: "fixture has no inspection rules")]
                }
                return try response(report)
            case "configure":
                return try response(["root": arguments[1]])
            case "import":
                guard arguments.contains("--validate-installations") else {
                    throw NativeFailure(message: "Model path import bypassed validation")
                }
                struct ImportedPaths: Encodable {
                    let installations: [LibraryInstallation]
                    let errors: [String: String] = [:]
                }
                return try response(ImportedPaths(installations: indexes[arguments[4]]?.installations ?? []))
            case "register-lora":
                let modelID = arguments[1], path = arguments[2], root = arguments[4]
                if failPaths.contains(path) { throw NativeFailure(message: "fixture registration failed") }
                var index = indexes[root] ?? LibraryIndex()
                let item = index.loras?.first { $0.modelID == modelID && $0.path == path }
                    ?? LibraryLoRA(id: UUID().uuidString, modelID: modelID, path: path, name: URL(fileURLWithPath: path).lastPathComponent)
                if !(index.loras ?? []).contains(where: { $0.id == item.id }) { index.loras = (index.loras ?? []) + [item] }
                indexes[root] = index
                return try response(item)
            case "register-ane":
                let modelID = arguments[1], path = arguments[2], root = arguments[4]
                var item = try LibraryANEPartition.inspect(modelID: modelID, manifest: URL(fileURLWithPath: path))
                var index = indexes[root] ?? LibraryIndex()
                var items = index.anePartitions ?? []
                if let position = items.firstIndex(where: { $0.modelID == item.modelID && $0.path == item.path }) {
                    item.id = items[position].id; items[position] = item
                } else { items.append(item) }
                index.anePartitions = items; indexes[root] = index
                return try response(item)
            case "list":
                if failListOnce { failListOnce = false; throw NativeFailure(message: "fixture index read failed") }
                return try response(indexes[arguments[2]] ?? LibraryIndex())
            default: throw NativeFailure(message: "Unexpected fixture command: \(arguments)")
            }
        }
    }
    private static func check(_ value: Bool, _ message: String) throws {
        if !value { throw NativeFailure(message: message) }
    }
    private static func wait(_ label: String, timeout: Duration = .seconds(3), until predicate: () -> Bool) async throws {
        let deadline = ContinuousClock.now.advanced(by: timeout)
        while !predicate() {
            guard ContinuousClock.now < deadline else { throw NativeFailure(message: "Controller fixture timed out: \(label)") }
            try await Task.sleep(for: .milliseconds(1))
        }
    }
    private static func pinnedVAERepairUsesLatest(directory: URL) async throws {
        let root = directory.appendingPathComponent("repaired-vaes")
        let studioDirectory = directory.appendingPathComponent("repaired-vae-studio")
        let studio = StudioState(directory: studioDirectory, models: [])
        let tiny = TinyVAEAsset.all[0], pruna = PrunaVAEAsset.model
        let helper = Helper()
        var index = LibraryIndex()
        func add(_ asset: some PinnedVAEAsset, label: String, size: Int64? = nil) throws -> URL {
            let folder = root.appendingPathComponent(label)
            let file = folder.appendingPathComponent(asset.filename)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try Data().write(to: file)
            let handle = try FileHandle(forWritingTo: file)
            try handle.truncate(atOffset: UInt64(size ?? asset.size))
            try handle.close()
            index.installations.append(LibraryInstallation(id: UUID().uuidString, modelID: asset.installationModelID,
                name: label, path: folder.path, managed: true, revision: asset.revision, components: [:], createdAt: Date()))
            return file
        }
        let oldTiny = try add(tiny, label: "old-tiny"), oldPruna = try add(pruna, label: "old-pruna")
        let newTiny = try add(tiny, label: "new-tiny"), newPruna = try add(pruna, label: "new-pruna")
        _ = try add(tiny, label: "truncated-tiny", size: 1)
        _ = try add(pruna, label: "truncated-pruna", size: 1)
        helper.indexes[root.path] = index
        let controller = ModelLibraryController(root: root, metadataRunner: helper.run)
        controller.configure(root: root, studio: studio)
        try await wait("reload repaired VAE registrations") { !controller.busy }
        try check(controller.tinyVAEPath(tiny) == newTiny.path && controller.prunaVAEPath == newPruna.path,
                  "New VAE registrations were shadowed by older snapshots or truncated files")
        controller.useTinyVAE(tiny, studio: studio)
        controller.usePrunaVAE(studio: studio)
        let restored = StudioState(directory: studioDirectory, models: [])
        try check(restored.draft.tinyVAEPaths[tiny.id] == newTiny.path && restored.draft.ltxPrunaVAEPath == newPruna.path,
                  "The App did not persist selection of the repaired VAE paths")
        try FileManager.default.removeItem(at: newTiny)
        try FileManager.default.removeItem(at: newPruna)
        try check(controller.tinyVAEPath(tiny) == oldTiny.path && controller.prunaVAEPath == oldPruna.path,
                  "A missing latest VAE hid an older on-disk candidate")
        print("PASS: repaired Tiny and Pruna VAE paths take precedence, persist through App selection, and fall back when missing")
    }

    private static func refreshSkipsUnavailableInstallations(directory: URL) async throws {
        let root = directory.appendingPathComponent("moved-installations")
        let store = try LibraryStore(root: root)
        let modelID = "seedvr2-3b"
        let fm = FileManager.default
        let header = Data(#"{"weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#.utf8)
        var length = UInt64(header.count).littleEndian
        var tensor = withUnsafeBytes(of: &length) { Data($0) }
        tensor.append(header)
        tensor.append(contentsOf: [0, 0])
        func register(_ name: String) throws -> LibraryInstallation {
            let folder = directory.appendingPathComponent(name)
            for path in ["diffusion_models/seedvr2_3b_fp16.safetensors", "vae/seedvr2_ema_vae_fp16.safetensors"] {
                let file = folder.appendingPathComponent(path)
                try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
                try tensor.write(to: file)
            }
            return try store.register(modelID: modelID, path: folder, validateFiles: true)
        }
        let missing = try register("removed-seedvr2-path")
        let replaced = try register("replaced-seedvr2-path")
        let movedCopy = directory.appendingPathComponent("offline-seedvr2-copy")
        try fm.moveItem(at: URL(fileURLWithPath: missing.path), to: movedCopy)
        let relocated = directory.appendingPathComponent("relocated-seedvr2")
        let oldFile = URL(fileURLWithPath: replaced.path)
        try fm.moveItem(at: oldFile, to: relocated)
        let userFile = Data("A file at a former model path".utf8)
        try userFile.write(to: oldFile)
        let ready = try store.register(modelID: modelID, path: relocated, validateFiles: true)

        let previous = getenv("TURBOCIDER_MODEL_LIBRARY").map { String(cString: $0) }
        setenv("TURBOCIDER_MODEL_LIBRARY", store.root.path, 1)
        defer {
            if let previous { setenv("TURBOCIDER_MODEL_LIBRARY", previous, 1) }
            else { unsetenv("TURBOCIDER_MODEL_LIBRARY") }
        }
        let studioDirectory = directory.appendingPathComponent("fresh-moved-model-studio")
        let studio = StudioState(directory: studioDirectory, models: [])
        studio.draft.modelPaths[modelID] = nil
        let controller = ModelLibraryController(root: store.root)
        controller.refresh(studio: studio)
        try await wait("refresh registered paths after moving a model", timeout: .seconds(10)) { !controller.busy }
        try check(studio.draft.modelPaths[modelID] == ready.path &&
                  StudioState(directory: studioDirectory, models: []).draft.modelPaths[modelID] == ready.path,
                  "A stale registered location shadowed a relocated model on the first refresh")
        try check(controller.installations.map(\.id) == [missing.id, replaced.id, ready.id] && Data(contentsOf: oldFile) == userFile,
                  "Refresh changed existing registrations or the file at the former model location")
        studio.draft.modelPaths[modelID] = missing.path
        controller.refresh(studio: studio)
        try await wait("refresh without overwriting explicit model selection", timeout: .seconds(10)) { !controller.busy }
        try check(studio.draft.modelPaths[modelID] == missing.path, "Refresh overrode an explicit model selection")
        studio.draft.prompt = "preserve the open draft"
        studio.applyLibraryInstallation(ready, replace: false)
        try check(studio.draft.modelPaths[modelID] == ready.path && studio.draft.prompt == "preserve the open draft",
                  "Finishing a usable installation could not replace a missing model binding")
        print("PASS: first refresh skips unavailable registrations, persists the reachable model, and preserves explicit selections")

        studio.draft.modelPaths[modelID] = ready.path
        func useOldRegistration() {
            controller.useInstallation(modelID: modelID, path: missing.path, studio: studio) {
                studio.applyLibraryInstallation(missing, replace: true)
            }
        }
        useOldRegistration()
        try await wait("validate the moved external registration before selecting it") { !controller.busy }
        try check(studio.draft.modelPaths[modelID] == ready.path && controller.message?.contains("已移动") == true,
                  "Explicitly using a missing external registration replaced the healthy model path")

        let oldPath = URL(fileURLWithPath: missing.path)
        try fm.moveItem(at: movedCopy, to: oldPath)
        let requiredWeight = oldPath.appendingPathComponent("vae/seedvr2_ema_vae_fp16.safetensors")
        try fm.removeItem(at: requiredWeight)
        useOldRegistration()
        try await wait("validate a partly restored external model") { !controller.busy }
        try check(studio.draft.modelPaths[modelID] == ready.path &&
                  controller.message?.contains("vae/seedvr2_ema_vae_fp16.safetensors") == true,
                  "A partially restored registration replaced the healthy model path")
        try tensor.write(to: requiredWeight)
        useOldRegistration()
        try await wait("retry selection after restoring the required model file") { !controller.busy }
        try check(studio.draft.modelPaths[modelID] == missing.path &&
                  StudioState(directory: studioDirectory, models: []).draft.modelPaths[modelID] == missing.path &&
                  controller.message == nil, "A repaired external registration could not be picked and persisted")
        print("PASS: explicit selection checks externally registered files and permits retry after repair")
    }

    static func run(directory: URL) async throws {
        try await refreshSkipsUnavailableInstallations(directory: directory)
        try await pinnedVAERepairUsesLatest(directory: directory)
        try await compositionSurvivesIndexFailure(directory: directory)
        try await removingAliasedRegistrationsSurvivesRelaunch(directory: directory)
        try await failedComponentRefreshClearsStaleFiles(directory: directory)
        let root = directory.appendingPathComponent("fixture-library")
        let a = URL(fileURLWithPath: "/fixture/a.safetensors"), b = URL(fileURLWithPath: "/fixture/b.safetensors")
        // A failed inspection must still drain additions, without concurrent writes.
        let helper = Helper(); helper.holdCommand = "inspect"; helper.failInspection = true
        defer { helper.release() }
        let controller = ModelLibraryController(root: root, metadataRunner: helper.run)
        controller.inspect(modelID: "qwen-image-2.1", path: "/fixture/model")
        try await wait("held inspection") { helper.isHeld }
        controller.registerLoRA(a, modelID: "qwen-image-2.1")
        controller.registerLoRA(URL(fileURLWithPath: "/fixture/sub/../a.safetensors"), modelID: "qwen-image-2.1")
        controller.registerLoRA(a, modelID: "flux2-klein-4b")
        controller.registerLoRA(b, modelID: "qwen-image-2.1")
        try check(helper.calls.count == 1 && controller.loras.isEmpty, "Busy controller dispatched or optimistically published a registration")
        helper.release()
        try await wait("inspection failure queue drain") { !controller.busy }
        let registrations = helper.calls.filter { $0.first == "register-lora" }
        try check(registrations.map { Array($0[1...2]) } == [
            ["qwen-image-2.1", a.path], ["flux2-klein-4b", a.path], ["qwen-image-2.1", b.path]
        ], "FIFO registration lost a model/path or failed to coalesce pending duplicates")
        try check(controller.loras.count == 3 && helper.calls.filter { $0.first == "list" }.count == 3 && helper.maximumConcurrentCalls == 1,
                  "Queued registrations were not serially published after index reads")
        let previousIDs = Set(controller.loras.map(\.id))
        controller.registerLoRA(a, modelID: "qwen-image-2.1")
        try await wait("already registered adapter") { !controller.busy }
        try check(Set(controller.loras.map(\.id)) == previousIDs, "Re-registering an existing adapter created duplicate metadata")

        // An active duplicate is coalesced too; failed register/list work cannot
        // prevent a later item from publishing or conceal the earlier error.
        let failures = Helper(); failures.holdCommand = "register-lora"; failures.failPaths = [a.path]; failures.failListOnce = true
        defer { failures.release() }
        let failedController = ModelLibraryController(root: root, metadataRunner: failures.run)
        failedController.registerLoRA(a, modelID: "qwen-image-2.1")
        try await wait("held registration") { failures.isHeld }
        failedController.registerLoRA(a, modelID: "qwen-image-2.1")
        failedController.registerLoRA(b, modelID: "qwen-image-2.1")
        let c = URL(fileURLWithPath: "/fixture/c.safetensors")
        failedController.registerLoRA(c, modelID: "qwen-image-2.1")
        failures.release()
        try await wait("failed registration/index queue drain") { !failedController.busy }
        try check(failures.calls.filter { $0.first == "register-lora" }.count == 3 && failedController.loras.count == 2,
                  "Active duplicate or failed queue item blocked later registrations")
        try check(failedController.message?.contains("fixture registration failed") == true && failedController.message?.contains("fixture index read failed") == true,
                  "A later success concealed registration or index failure")

        // Additions during configure follow its resulting root, never the old root.
        let switching = Helper(); switching.holdCommand = "configure"
        defer { switching.release() }
        let switchedController = ModelLibraryController(root: root, metadataRunner: switching.run)
        let studio = StudioState(directory: directory.appendingPathComponent("isolated-draft"), models: [])
        let nextRoot = directory.appendingPathComponent("next-library")
        switchedController.configure(root: nextRoot, studio: studio)
        try await wait("held configure") { switching.isHeld }
        switchedController.registerLoRA(a, modelID: "qwen-image-2.1")
        switching.release()
        try await wait("configure and registration") { !switchedController.busy }
        try check(switchedController.root == nextRoot.path && switchedController.loras.count == 1 && switching.indexes[root.path] == nil,
                  "Queued registration used the previous library after configure")
        try check(switching.calls.filter { $0.first == "register-lora" || $0.first == "list" }.allSatisfy { $0.last == nextRoot.path },
                  "Registration/index reads were split between library roots")

        // Cancel removes queued writes and the interrupted active write. Already
        // completed metadata remains; a fresh addition after cancellation works.
        let cancelling = Helper()
        defer { cancelling.release() }
        let cancelledController = ModelLibraryController(root: root, metadataRunner: cancelling.run)
        cancelledController.registerLoRA(c, modelID: "qwen-image-2.1")
        try await wait("initial completed registration") { !cancelledController.busy }
        cancelling.holdCommand = "register-lora"
        cancelledController.registerLoRA(a, modelID: "qwen-image-2.1")
        try await wait("held cancellable registration") { cancelling.isHeld }
        cancelledController.registerLoRA(b, modelID: "qwen-image-2.1")
        cancelledController.cancel(); cancelling.release()
        try await wait("cancelled registration") { !cancelledController.busy }
        try check(cancelledController.loras.map(\.path) == [c.path] && cancelling.calls.filter { $0.first == "register-lora" }.count == 2,
                  "Cancel dispatched pending additions or removed completed metadata")
        try check(cancelledController.message?.contains("待处理的 LoRA 登记") == true, "Cancelled queue did not explain unfinished registrations")
        cancelledController.registerLoRA(b, modelID: "qwen-image-2.1")
        try await wait("retry after cancellation") { !cancelledController.busy }
        try check(Set(cancelledController.loras.map(\.path)) == [b.path, c.path], "New registration after cancellation did not recover")
        // The view retries uncached component inspection when busy becomes false.
        // A cancelled inspection must remember its state until a manual retry.
        let componentHelper = Helper(); componentHelper.holdCommand = "components"
        defer { componentHelper.release() }
        let componentController = ModelLibraryController(root: root, metadataRunner: componentHelper.run)
        componentController.inspectComponents(modelID: "qwen-image-2.1", path: "/fixture/qwen")
        try await wait("held component inspection") { componentHelper.isHeld }
        componentController.cancel(); componentHelper.release()
        try await wait("cancelled component inspection") { !componentController.busy }
        componentController.inspectComponents(modelID: "qwen-image-2.1", path: "/fixture/qwen")
        try check(!componentController.busy && componentHelper.calls.count == 1 && componentController.componentError(modelID: "qwen-image-2.1", path: "/fixture/qwen") != nil,
                  "Cancelled component inspection was immediately retried by the view")
        componentController.inspectComponents(modelID: "qwen-image-2.1", path: "/fixture/qwen", force: true)
        try await wait("manual component retry") { !componentController.busy }
        try check(componentController.components(modelID: "qwen-image-2.1", path: "/fixture/qwen")?.supported == true && componentController.componentError(modelID: "qwen-image-2.1", path: "/fixture/qwen") == nil,
                  "Manual component retry did not clear cancellation state")
        componentHelper.holdCommand = "components"
        componentController.inspectComponents(modelID: "qwen-image-2.1", path: "/fixture/qwen", force: true)
        try await wait("hold another component scan after a successful check") { componentHelper.isHeld }
        componentController.cancel(); componentHelper.release()
        try await wait("cancel component refresh with an existing inventory") { !componentController.busy }
        try check(componentController.components(modelID: "qwen-image-2.1", path: "/fixture/qwen")?.supported == true,
                  "User cancellation discarded the last completed component inventory")
        try await managedInstallationSelection(directory: directory)
        try await aneSelection(directory: directory)
        try await switchingRootAfterIndexFailure(directory: directory)
        try await switchingRootInvalidatesInspectionState(directory: directory)
        try await importingPathsChecksInstallations(directory: directory)
        print("PASS: queued LoRA registration FIFO, duplicate/model identity, failure/index visibility, root switching and cancellation")
    }

    private static func failedComponentRefreshClearsStaleFiles(directory: URL) async throws {
        let fm = FileManager.default
        let modelID = "qwen-image-2.1"
        let model = directory.appendingPathComponent("components-before-move")
        let moved = directory.appendingPathComponent("components-after-move")
        let previousDiT = "diffusion_models/qwen_image_2.1_bf16.safetensors"
        let newerDiT = "diffusion_models/qwen_image_2.1_turbo_bf16.safetensors"
        for relative in [previousDiT, "text_encoders/qwen3vl_8b_bf16.safetensors", "vae/qwen_image_2.1_vae_bf16.safetensors"] {
            let file = model.appendingPathComponent(relative)
            try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("component metadata fixture".utf8).write(to: file)
        }
        let controller = ModelLibraryController(root: directory.appendingPathComponent("components-library"))
        controller.inspectComponents(modelID: modelID, path: model.path)
        try await wait("read original component paths") { !controller.busy }
        try check(controller.components(modelID: modelID, path: model.path)?.components.first(where: { $0.kind == "dit" })?.path ==
                  model.appendingPathComponent(previousDiT).path, "Original component inventory fixture did not load")

        try fm.moveItem(at: model, to: moved)
        controller.inspectComponents(modelID: modelID, path: model.path, force: true)
        try await wait("refresh component inventory after the model folder moved") { !controller.busy }
        try check(controller.componentError(modelID: modelID, path: model.path)?.contains("组件不存在") == true,
                  "Component refresh did not report the actual missing folder")
        try check(controller.components(modelID: modelID, path: model.path) == nil,
                  "A failed component refresh kept unavailable files marked as found")
        controller.inspectComponents(modelID: modelID, path: model.path)
        try check(!controller.busy, "A failed refresh immediately restarted itself")

        try fm.moveItem(at: moved.appendingPathComponent(previousDiT), to: moved.appendingPathComponent(newerDiT))
        try fm.moveItem(at: moved, to: model)
        controller.inspectComponents(modelID: modelID, path: model.path, force: true)
        try await wait("retry component refresh after restoring changed files") { !controller.busy }
        try check(controller.componentError(modelID: modelID, path: model.path) == nil &&
                  controller.components(modelID: modelID, path: model.path)?.components.first(where: { $0.kind == "dit" })?.path ==
                  model.appendingPathComponent(newerDiT).path, "A successful retry did not show the restored component path")
        print("PASS: failed component refresh hides stale files and retry discovers the restored path")
    }

    private static func removingAliasedRegistrationsSurvivesRelaunch(directory: URL) async throws {
        let fm = FileManager.default
        let store = try LibraryStore(root: directory.appendingPathComponent("alias-removal-library"))
        let modelPath = directory.appendingPathComponent("alias-source-model")
        let modelAlias = directory.appendingPathComponent("selected-model-link")
        let modelID = "seedvr2-3b"
        try fm.createDirectory(at: modelPath, withIntermediateDirectories: true)
        let modelFile = modelPath.appendingPathComponent("original.bin")
        let bytes = Data("local model path fixture".utf8)
        try bytes.write(to: modelFile)
        try fm.createSymbolicLink(at: modelAlias, withDestinationURL: modelPath)
        let upscale = UpscaleVariant.x2plus
        let upscaleFile = directory.appendingPathComponent("external-coreml.mlmodel")
        let upscaleAlias = directory.appendingPathComponent("selected-coreml.mlmodel")
        try bytes.write(to: upscaleFile)
        try fm.createSymbolicLink(at: upscaleAlias, withDestinationURL: upscaleFile)

        let previous = getenv("TURBOCIDER_MODEL_LIBRARY").map { String(cString: $0) }
        setenv("TURBOCIDER_MODEL_LIBRARY", store.root.path, 1)
        defer {
            if let previous { setenv("TURBOCIDER_MODEL_LIBRARY", previous, 1) }
            else { unsetenv("TURBOCIDER_MODEL_LIBRARY") }
        }
        let studioDirectory = directory.appendingPathComponent("alias-removal-studio")
        let studio = StudioState(directory: studioDirectory, models: [])
        studio.draft.modelPaths[modelID] = modelAlias.path
        studio.draft.upscaleVariant = upscale
        studio.draft.upscaleModelPath = upscaleAlias.path
        studio.draft.upscaleModelPaths[upscale.rawValue] = nil
        studio.save()
        let controller = ModelLibraryController(root: store.root)
        controller.refresh(studio: studio, migrate: true)
        try await wait("register aliased model and legacy Core ML paths", timeout: .seconds(10)) { !controller.busy }
        let initial = try store.read().installations
        guard let model = initial.first(where: { $0.modelID == modelID }),
              let coreML = initial.first(where: { $0.modelID == upscale.modelID }),
              model.path == modelPath.resolvingSymlinksInPath().path,
              coreML.path == upscaleFile.resolvingSymlinksInPath().path else {
            throw NativeFailure(message: "Alias fixture did not register its canonical source paths")
        }
        for item in [model, coreML] {
            controller.remove(item, studio: studio)
            try await wait("remove the aliased model registration") { !controller.busy }
        }
        try check(try store.read().installations.isEmpty, "Model removal did not reach the saved index")

        let reopened = StudioState(directory: studioDirectory, models: [])
        let freshController = ModelLibraryController(root: store.root)
        freshController.refresh(studio: reopened, migrate: true)
        try await wait("sync paths after reopening the App", timeout: .seconds(10)) { !freshController.busy }
        try check(try store.read().installations.isEmpty,
                  "Startup sync restored a removed registration because the draft retained an aliased path")
        try check(reopened.draft.modelPaths[modelID] == "" && reopened.draft.upscaleModelPath.isEmpty &&
                  reopened.draft.upscaleModelPaths[upscale.rawValue] == nil,
                  "Removed model bindings remained in the reopened draft")
        try check(try Data(contentsOf: modelFile) == bytes && Data(contentsOf: upscaleFile) == bytes &&
                  fm.destinationOfSymbolicLink(atPath: modelAlias.path) == modelPath.path &&
                  fm.destinationOfSymbolicLink(atPath: upscaleAlias.path) == upscaleFile.path,
                  "Removing an aliased registration modified original model files or their links")
        print("PASS: removing a symlink-selected model or legacy upscaler stays removed after real startup path sync")
    }

    private static func compositionSurvivesIndexFailure(directory: URL) async throws {
        let fm = FileManager.default
        let base = directory.appendingPathComponent("composition-source")
        let modelID = "qwen-image-2.1"
        func writeHeader(_ relative: String, _ shapes: [String: [UInt64]]) throws {
            var header: [String: Any] = [:]
            var offset: UInt64 = 0
            for (key, shape) in shapes.sorted(by: { $0.key < $1.key }) {
                let size = shape.reduce(2, *)
                header[key] = ["dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + size]]
                offset += size
            }
            let metadata = try JSONSerialization.data(withJSONObject: header)
            var length = UInt64(metadata.count).littleEndian
            var data = withUnsafeBytes(of: &length) { Data($0) }
            data.append(metadata)
            let file = base.appendingPathComponent(relative)
            try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: file)
            let handle = try FileHandle(forWritingTo: file)
            defer { try? handle.close() }
            try handle.truncate(atOffset: UInt64(data.count) + offset)
        }
        try writeHeader("diffusion_models/qwen_image_2.1_bf16.safetensors", [
            "img_in.weight": [4096, 64], "txt_in.in_layer.weight": [4096, 4096],
            "transformer_blocks.31.attn.norm_k.weight": [128], "proj_out.weight": [64, 4096],
        ])
        try writeHeader("text_encoders/qwen3vl_8b_bf16.safetensors", [
            "model.embed_tokens.weight": [151936, 4096], "model.layers.35.self_attn.q_proj.weight": [4096, 4096],
            "model.visual.patch_embed.proj.weight": [1152, 3, 2, 16, 16],
        ])
        try writeHeader("vae/qwen_image_2.1_vae_bf16.safetensors", [
            "conv2.weight": [64, 64, 1, 1, 1], "decoder.conv1.weight": [1152, 64, 1, 3, 3],
        ])
        let tokenizer = base.appendingPathComponent("processor/tokenizer.json")
        try fm.createDirectory(at: tokenizer.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(#"{"model":{"type":"BPE"}}"#.utf8).write(to: tokenizer)

        for cancel in [false, true] {
            let root = directory.appendingPathComponent(cancel ? "cancelled-composition" : "composition-refresh-error")
            let helper = Helper()
            helper.holdCommand = "list"
            helper.failListOnce = true
            defer { helper.release() }
            let controller = ModelLibraryController(root: root, metadataRunner: helper.run)
            let studio = StudioState(directory: root.appendingPathComponent("studio"), models: [])
            studio.draft.modelID = modelID
            studio.draft.modelPaths[modelID] = base.path
            var completed = false
            controller.composeComponents(.init(modelID: modelID, basePath: base.path), studio: studio) { completed = true }
            try await wait("hold refresh after helper composed an installation", timeout: .seconds(10)) { helper.isHeld || !controller.busy }
            try check(helper.isHeld, "Composition helper did not commit the fixture: \(controller.message ?? "unknown error")")
            let saved = try LibraryStore(root: root).read().installations
            try check(saved.count == 1 && saved[0].provider == "local-components", "Fixture composition was not durably registered")
            let nextPath = directory.appendingPathComponent("newer-draft-model").path
            if cancel {
                studio.draft.modelPaths[modelID] = nextPath
                controller.cancel()
            }
            helper.release()
            try await wait("reconcile a committed composition after refresh failed or was cancelled") { !controller.busy }
            try check(controller.installations.map(\.id) == saved.map(\.id) && completed,
                      "A committed component composition disappeared when the index refresh failed or was cancelled")
            try check(studio.draft.modelPaths[modelID] == (cancel ? nextPath : base.path) &&
                      controller.message?.contains(cancel ? "已取消" : "fixture index read failed") == true,
                      "Composition reconciliation changed the wrong draft or lost the refresh outcome")
        }
        print("PASS: committed component composition remains visible after a failed or cancelled index refresh")
    }

    private static func switchingRootInvalidatesInspectionState(directory: URL) async throws {
        let oldRoot = directory.appendingPathComponent("old-inspection-library")
        let newRoot = directory.appendingPathComponent("new-inspection-library")
        let available = directory.appendingPathComponent("same-component-path")
        let pending = directory.appendingPathComponent("same-readiness-path")
        for path in [available, pending] {
            try FileManager.default.createDirectory(at: path, withIntermediateDirectories: true)
        }
        let modelID = "qwen-image-2.1"
        let old = Helper(), new = Helper()
        defer { old.release(); new.release() }
        old.incompletePaths.insert(available.path)
        old.failComponentPaths.insert(pending.path)
        let controller = ModelLibraryController(root: oldRoot, metadataRunner: { arguments in
            let helper = arguments.last == newRoot.path ? new : old
            return try await helper.run(arguments)
        })
        let studio = StudioState(directory: directory.appendingPathComponent("inspection-switch-draft"), models: [])
        controller.inspect(modelID: modelID, path: available.path)
        try await wait("record old installation inspection") { !controller.busy }
        controller.inspectComponents(modelID: modelID, path: available.path)
        try await wait("record old component inventory") { !controller.busy }
        controller.inspectComponents(modelID: modelID, path: pending.path)
        try await wait("record old component error") { !controller.busy }
        try check(controller.inspection(modelID: modelID, path: available.path)?.status == "incomplete" &&
                  controller.components(modelID: modelID, path: available.path) != nil &&
                  controller.componentError(modelID: modelID, path: pending.path) != nil,
                  "Old installation inspection fixture did not publish cached state")
        old.holdCommand = "inspect"
        let pendingCheck = Task { await controller.canUseForCreation(modelID: modelID, path: pending.path, downloaded: true) }
        try await wait("hold readiness check in previous library") { old.isHeld }

        controller.configure(root: newRoot, studio: studio)
        try await wait("switch libraries while readiness is pending") { !controller.busy }
        try check(controller.inspection(modelID: modelID, path: available.path) == nil &&
                  controller.components(modelID: modelID, path: available.path) == nil &&
                  controller.componentError(modelID: modelID, path: pending.path) == nil,
                  "Switching the library retained old inspection results or blocked automatic component retry")
        controller.inspectComponents(modelID: modelID, path: pending.path)
        try await wait("automatically retry previously failed component inspection") { !controller.busy }
        try check(controller.components(modelID: modelID, path: pending.path) != nil,
                  "Previously failed components did not retry in the new library")

        new.holdCommand = "inspect"
        let nextCheck = Task { await controller.canUseForCreation(modelID: modelID, path: pending.path, downloaded: true) }
        try await wait("start independent readiness check for the same path in the new library") { new.isHeld }
        old.release()
        try check(await pendingCheck.value == false && controller.inspection(modelID: modelID, path: pending.path) == nil,
                  "Late readiness from the old library published into the new library")
        var joined = false
        let coalesced = Task {
            joined = true
            return await controller.canUseForCreation(modelID: modelID, path: pending.path, downloaded: true)
        }
        try await wait("join the new readiness check after the previous check ends") { joined }
        try check(new.calls.filter { $0.first == "inspect" }.count == 1, "Old readiness cleanup discarded the active new check")
        new.release()
        let ready = await nextCheck.value, joinedReady = await coalesced.value
        try check(ready && joinedReady && controller.inspection(modelID: modelID, path: pending.path)?.status == "files_present",
                  "Fresh inspection did not recover readiness in the new library")
        print("PASS: root switch invalidates component and readiness caches, retries, and separates late previous checks")
    }

    private static func switchingRootAfterIndexFailure(directory: URL) async throws {
        let oldRoot = directory.appendingPathComponent("previous-index")
        let newRoot = directory.appendingPathComponent("unreadable-index")
        let previous = LibraryInstallation(id: "old-installation", modelID: "flux2-klein-4b", name: "Old",
            path: oldRoot.path, managed: false, components: [:], createdAt: Date())
        let previousLoRA = LibraryLoRA(id: "old-lora", modelID: previous.modelID, path: oldRoot.appendingPathComponent("old.safetensors").path, name: "Old LoRA")
        let next = LibraryInstallation(id: "new-installation", modelID: "qwen-image-2.1", name: "New",
            path: newRoot.path, managed: false, components: [:], createdAt: Date())
        let helper = Helper()
        helper.indexes[oldRoot.path] = LibraryIndex(installations: [previous], loras: [previousLoRA])
        helper.indexes[newRoot.path] = LibraryIndex(installations: [next])
        let controller = ModelLibraryController(root: oldRoot, metadataRunner: helper.run)
        let studio = StudioState(directory: directory.appendingPathComponent("root-switch-draft"), models: [])
        controller.configure(root: oldRoot, studio: studio)
        try await wait("load previous catalog") { !controller.busy }
        try check(controller.installations.first?.id == previous.id && controller.loras.first?.id == previousLoRA.id,
                  "Previous catalog fixture did not load")
        helper.failListOnce = true
        controller.configure(root: newRoot, studio: studio)
        try await wait("failed catalog read after directory switch") { !controller.busy }
        try check(controller.root == newRoot.path && controller.message?.contains("fixture index read failed") == true,
                  "Directory switch did not expose the new root and its read failure")
        try check(controller.installations.isEmpty && controller.loras.isEmpty,
                  "Failed catalog read exposed previous library entries under the new root")
        controller.configure(root: newRoot, studio: studio)
        try await wait("retry catalog read after directory switch") { !controller.busy }
        try check(controller.installations.map(\.id) == [next.id] && controller.loras.isEmpty,
                  "Directory switch retry did not recover the new catalog")
        print("PASS: a failed index read cannot expose old model and LoRA entries after changing libraries")
    }

    private static func importingPathsChecksInstallations(directory: URL) async throws {
        let root = directory.appendingPathComponent("import-library")
        let previousPath = directory.appendingPathComponent("previous-model")
        let incomplete = directory.appendingPathComponent("empty-imported-flux")
        let ready = directory.appendingPathComponent("ready-imported-qwen")
        let fm = FileManager.default
        for path in [previousPath, incomplete, ready] { try fm.createDirectory(at: path, withIntermediateDirectories: true) }
        let flux = "flux2-klein-4b", qwen = "qwen-image-2.1"
        func write(_ path: String, _ data: Data) throws {
            let file = ready.appendingPathComponent(path)
            try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: file)
        }
        try write("processor/tokenizer.json", Data(#"{"model":{"type":"BPE"}}"#.utf8))
        guard let recipe = LibraryRecipe.all.first(where: { $0.modelID == qwen }) else {
            throw NativeFailure(message: "Qwen model fixture recipe unavailable")
        }
        let header = Data(#"{"weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#.utf8)
        var length = UInt64(header.count).littleEndian
        var tensor = withUnsafeBytes(of: &length) { Data($0) }
        tensor.append(header); tensor.append(contentsOf: [0, 0])
        for path in recipe.include where path.hasSuffix(".safetensors") { try write(path, tensor) }
        let config = directory.appendingPathComponent("imported-model-paths.json")
        try JSONEncoder().encode(["modelPaths": [flux: incomplete.path, qwen: ready.path]]).write(to: config)
        let studio = StudioState(directory: directory.appendingPathComponent("model-path-import-draft"), models: [])
        studio.draft.modelPaths[flux] = previousPath.path
        studio.draft.prompt = "Keep this draft"
        let controller = ModelLibraryController(root: root)
        controller.importPaths(config, studio: studio)
        try await wait("validate models from path configuration") { !controller.busy }
        try check(studio.draft.modelPaths[flux] == previousPath.path,
                  "An incomplete imported path replaced the user's configured model")
        try check(studio.draft.modelPaths[qwen] == ready.resolvingSymlinksInPath().path && studio.draft.prompt == "Keep this draft",
                  "Invalid entry prevented a valid model or modified unrelated draft inputs")
        try check(controller.message?.contains(flux) == true && controller.message?.contains("tokenizer/tokenizer.json") == true,
                  "Model path import omitted the model and the component that needs repair")
        let persisted = try LibraryStore(root: root).read()
        try check(persisted.installations.map(\.modelID) == [qwen],
                  "An invalid import left a registration the App could select after restarting")

        let delayed = Helper()
        defer { delayed.release() }
        delayed.indexes[root.path] = persisted
        delayed.holdCommand = "list"
        let delayedController = ModelLibraryController(root: root, metadataRunner: delayed.run)
        delayedController.importPaths(config, studio: studio)
        try await wait("hold import before applying draft paths") { delayed.isHeld }
        studio.draft.modelPaths[qwen] = previousPath.path
        delayed.release()
        try await wait("finish import after changing the current model") { !delayedController.busy }
        try check(studio.draft.modelPaths[qwen] == previousPath.path &&
                  delayedController.installations.map(\.modelID) == [qwen] &&
                  delayedController.message?.contains("创作配置已变化") == true,
                  "A delayed import overrode the new draft selection or lost the validated registration")

        let failedIndex = Helper()
        failedIndex.indexes[root.path] = persisted
        failedIndex.failListOnce = true
        let recovery = ModelLibraryController(root: root, metadataRunner: failedIndex.run)
        recovery.importPaths(config, studio: studio)
        try await wait("recover committed entries after an import index failure") { !recovery.busy }
        try check(recovery.installations.map(\.modelID) == [qwen] &&
                  recovery.message?.contains("fixture index read failed") == true &&
                  studio.draft.modelPaths[qwen] == previousPath.path,
                  "A failed import index refresh hid committed entries or changed the draft")

        let cancelledRoot = directory.appendingPathComponent("cancelled-import-library")
        let staged = directory.appendingPathComponent("partially-registered.marker")
        let helper = Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent("turbocider-library")
        let slowImport = directory.appendingPathComponent("interrupted-import-helper")
        try """
        #!/bin/sh
        TURBOCIDER_LIBRARY_PARENT_PID=$$ "$6" "$1" "$2" "$3" "$4" "$5" > /dev/null || exit 1
        : > "$7"
        exec /bin/sleep 30
        """.write(to: slowImport, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: slowImport.path)
        let cancelling = ModelLibraryController(root: cancelledRoot, metadataRunner: { arguments in
            if arguments.first == "import" {
                return try await LibraryTool.run(arguments + [helper.path, staged.path], executable: slowImport)
            }
            return try await LibraryTool.run(arguments)
        })
        defer { cancelling.cancel() }
        cancelling.importPaths(config, studio: studio)
        try await wait("wait until the import helper has written an index", timeout: .seconds(10)) {
            fm.fileExists(atPath: staged.path) || !cancelling.busy
        }
        try check(fm.fileExists(atPath: staged.path), "Import helper exited before writing the index: \(cancelling.message ?? "unknown failure")")
        cancelling.cancel()
        try await wait("refresh the index after cancelling the import", timeout: .seconds(10)) { !cancelling.busy }
        try check(cancelling.installations.map(\.modelID) == [qwen] &&
                  cancelling.message?.contains("已取消导入") == true &&
                  studio.draft.modelPaths[qwen] == previousPath.path,
                  "Cancelled import hid committed registrations or overwrote the newer draft selection")
        print("PASS: model-path import rejects invalid entries and preserves valid registrations, existing paths and newer draft choices")
        print("PASS: failed or cancelled model-path import reloads committed registrations without activating them")
    }

    private static func managedInstallationSelection(directory: URL) async throws {
        let modelID = "qwen-image-2.1"
        let root = directory.appendingPathComponent("managed-selection-library")
        let path = root.appendingPathComponent("fixture-installation").path
        let installation = LibraryInstallation(id: "fixture", modelID: modelID, name: "Fixture", path: path,
            managed: true, repository: "fixture/model", components: [:], createdAt: Date())
        let helper = Helper()
        defer { helper.release() }
        helper.indexes[root.path] = LibraryIndex(installations: [installation])
        helper.incompletePaths.insert(path)
        let studio = StudioState(directory: directory.appendingPathComponent("managed-selection-draft"), models: [])
        let controller = ModelLibraryController(root: root, metadataRunner: helper.run)
        controller.configure(root: root, studio: studio)
        try await wait("load managed registrations") { !controller.busy }
        try check(controller.inspection(modelID: modelID, path: path) == nil, "Reopened library fixture already has an inspection")
        var selected = false
        controller.useInstallation(modelID: modelID, path: path, studio: studio) { selected = true }
        try await wait("inspect managed installation") { !controller.busy }
        try check(!selected && controller.message?.contains("fixture model file missing") == true,
                  "A partial download was selectable without a cached inspection after reopening the library")

        helper.incompletePaths.remove(path)
        helper.holdCommand = "inspect"
        controller.useInstallation(modelID: modelID, path: path, studio: studio) { selected = true }
        try await wait("hold managed reinspection") { helper.isHeld }
        controller.cancel(); helper.release()
        try await wait("cancel managed reinspection") { !controller.busy }
        try check(!selected, "Cancelled installation inspection changed the active selection")

        helper.holdCommand = "inspect"
        controller.useInstallation(modelID: modelID, path: path, studio: studio) { selected = true }
        try await wait("hold installation reinspection for model switch") { helper.isHeld }
        studio.draft.modelID = "z-image-turbo"
        helper.release()
        try await wait("discard stale installation selection") { !controller.busy }
        try check(!selected && controller.message?.contains("已变化") == true,
                  "Late inspection selected a model after the user changed the creation context")

        controller.useInstallation(modelID: modelID, path: path, studio: studio) { selected = true }
        try await wait("select repaired managed installation") { !controller.busy }
        try check(selected && controller.inspection(modelID: modelID, path: path)?.status == "files_present",
                  "Manual retry after repairing files did not select the installation")
        let chosenPath = directory.appendingPathComponent("newly-chosen-folder").path
        helper.incompletePaths.insert(chosenPath)
        selected = false
        controller.useInstallation(modelID: "flux2-klein-4b", path: chosenPath, studio: studio, checkSelectedFolder: true) { selected = true }
        try await wait("inspect manually selected directory") { !controller.busy }
        try check(!selected && controller.message?.contains("fake.safetensors") == true,
                  "An independently chosen model folder was accepted with missing files")
        helper.incompletePaths.remove(chosenPath)
        controller.useInstallation(modelID: "flux2-klein-4b", path: chosenPath, studio: studio, checkSelectedFolder: true) { selected = true }
        try await wait("select repaired local directory") { !controller.busy }
        try check(selected, "Repaired local directory could not be selected")
        selected = false
        helper.unsupportedPaths.insert(chosenPath)
        controller.useInstallation(modelID: "llada-image-turbo", path: chosenPath, studio: studio, checkSelectedFolder: true) { selected = true }
        try await wait("select local model without specific inspection rules") { !controller.busy }
        try check(selected && controller.inspection(modelID: "llada-image-turbo", path: chosenPath) == nil,
                  "An unknown inspection status blocked a manually configured model")
        print("PASS: managed installation activation reinspects partial and repaired files, handles cancellation and preserves a newer model selection")
    }

    private static func aneSelection(directory: URL) async throws {
        let fm = FileManager.default
        let base = directory.appendingPathComponent("ane-selection").resolvingSymlinksInPath()
        let partitions = base.appendingPathComponent("partitions")
        var artifacts: [String: [String: String]] = [:]
        for block in 0..<32 {
            let name = "block\(block).mlmodelc"
            try fm.createDirectory(at: partitions.appendingPathComponent(name), withIntermediateDirectories: true)
            artifacts[String(block)] = ["int8_pc": name]
        }
        let manifest = partitions.appendingPathComponent("manifest.json")
        let raw: [String: Any] = ["schema_version": 2,
            "shape": ["K": 4096, "N": 4096, "mlp_width": 12288, "buckets": [1024]],
            "source": ["checkpoint": base.appendingPathComponent("qwen.safetensors").path,
                       "checkpoint_bytes": 16, "blocks": Array(0..<32)],
            "export_identity": ["owner": "turbocider.qwen21.dit.coreml.v1", "tensor_layout": "qwen21"],
            "artifacts": artifacts]
        let manifestData = try JSONSerialization.data(withJSONObject: raw)
        try manifestData.write(to: manifest)
        func makeState(_ name: String) throws -> StudioState {
            let stateDirectory = base.appendingPathComponent(name)
            try fm.createDirectory(at: stateDirectory, withIntermediateDirectories: true)
            var draft = StudioDraft()
            draft.modelID = "qwen-image-2.1"
            draft.modelPaths = ["qwen-image-2.1": base.appendingPathComponent("qwen").path,
                                "flux2-klein-4b": base.appendingPathComponent("flux").path]
            draft.acceleration = StudioAcceleration(policy: "gpu_ane", manifest: "/fixture/previous.json")
            draft.prompt = "Keep the user's current prompt."
            try JSONEncoder().encode(draft).write(to: stateDirectory.appendingPathComponent("studio-draft.json"))
            return StudioState(directory: stateDirectory, models: [])
        }

        let helper = Helper()
        defer { helper.release() }
        let controller = ModelLibraryController(root: base.appendingPathComponent("library"), metadataRunner: helper.run)
        let studio = try makeState("success")
        let previous = studio.draft.acceleration?.manifest
        helper.holdCommand = "register-ane"
        controller.registerANE(manifest, modelID: studio.draft.modelID, studio: studio, select: true)
        try await wait("held ANE selection") { helper.isHeld }
        try check(studio.draft.acceleration?.manifest == previous, "ANE selection changed before manifest validation completed")
        helper.release()
        try await wait("validated ANE selection") { !controller.busy }
        try check(studio.draft.acceleration?.manifest == manifest.path && studio.draft.acceleration?.policy == "gpu_ane" &&
                  controller.anePartitions.count == 1 && studio.draft.prompt == "Keep the user's current prompt.",
                  "Validated ANE selection did not publish the manifest or changed unrelated draft data")
        let saved = StudioState(directory: base.appendingPathComponent("success"), models: [])
        try check(saved.draft.acceleration?.manifest == manifest.path, "Validated ANE selection was not persisted")

        // Reusing an existing entry must inspect files again, rather than trust
        // its previous metadata. Both missing manifests and partial bundles fail.
        studio.draft.acceleration?.manifest = previous ?? ""
        try fm.removeItem(at: partitions.appendingPathComponent("block0.mlmodelc"))
        controller.registerANE(manifest, modelID: studio.draft.modelID, studio: studio, select: true)
        try await wait("incomplete ANE selection") { !controller.busy }
        try check(studio.draft.acceleration?.manifest == previous && controller.message != nil,
                  "Incomplete registered ANE partition replaced the previous selection")
        try fm.createDirectory(at: partitions.appendingPathComponent("block0.mlmodelc"), withIntermediateDirectories: true)
        try fm.removeItem(at: manifest)
        controller.registerANE(manifest, modelID: studio.draft.modelID, studio: studio, select: true)
        try await wait("missing ANE selection") { !controller.busy }
        try check(studio.draft.acceleration?.manifest == previous && controller.message != nil,
                  "Missing registered ANE manifest cleared the previous selection")
        try manifestData.write(to: manifest)

        let mutations: [(String, (StudioState) -> Void)] = [
            ("model", { $0.draft.modelID = "flux2-klein-4b" }),
            ("path", { $0.draft.modelPaths["qwen-image-2.1"] = "/fixture/replacement-model" }),
            ("policy", { $0.setANEEnabled(false) }),
            ("runtime", { $0.draft.acceleration?.runtimeAneProfileID = "new-runtime-profile" }),
            ("quantization", { $0.draft.acceleration?.qwen21W8A8 = true }),
            ("GPU compilation", { $0.draft.acceleration?.compileGPU = true }),
            ("selection", { $0.draft.acceleration?.manifest = "/fixture/newer-selection.json" })
        ]
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        for (name, change) in mutations {
            let changed = try makeState(name)
            // Pause after registration, during the asynchronous index refresh,
            // to cover changes throughout the complete operation.
            helper.holdCommand = "list"
            controller.registerANE(manifest, modelID: changed.draft.modelID, studio: changed, select: true)
            try await wait("held ANE index refresh \(name)") { helper.isHeld }
            change(changed)
            let expected = try encoder.encode(changed.draft)
            helper.release()
            try await wait("stale ANE completion \(name)") { !controller.busy }
            try check(try encoder.encode(changed.draft) == expected && controller.message?.contains("已变化") == true,
                      "Late ANE registration overwrote the changed \(name) context")
        }
        helper.failListOnce = true
        controller.registerANE(manifest, modelID: studio.draft.modelID, studio: studio, select: true)
        try await wait("failed ANE index refresh") { !controller.busy }
        try check(studio.draft.acceleration?.manifest == previous && controller.message?.contains("fixture index read failed") == true,
                  "Failed index refresh replaced the previous ANE selection")
        print("PASS: ANE revalidation, persistent selection, missing/incomplete artifacts, stale model/path/route/selection protection and index failure")
    }
}
