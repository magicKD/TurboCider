import Foundation

@main struct StudioVariantTests {
    @MainActor static func main() throws {
        func check(_ value: Bool, _ message: String) throws {
            if !value { throw NativeFailure(message: message) }
        }
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("tc-studio-variants-\(UUID())").resolvingSymlinksInPath()
        let previous = getenv("TURBOCIDER_MODEL_LIBRARY").map { String(cString: $0) }
        setenv("TURBOCIDER_MODEL_LIBRARY", root.appendingPathComponent("library").path, 1)
        defer {
            if let previous { setenv("TURBOCIDER_MODEL_LIBRARY", previous, 1) }
            else { unsetenv("TURBOCIDER_MODEL_LIBRARY") }
            try? fm.removeItem(at: root)
        }
        func installation(_ id: String, filename: String) throws -> LibraryInstallation {
            let model = root.appendingPathComponent(id)
            let file = model.appendingPathComponent("split_files/diffusion_models/" + filename)
            try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(repeating: 1, count: 16).write(to: file)
            return LibraryInstallation(id: id, modelID: "z-image-turbo", name: "Comfy-Org/z_image_turbo", path: model.path,
                                       managed: false, components: [:], createdAt: Date())
        }
        let bf16 = try installation("bf16", filename: "z_image_turbo_bf16.safetensors")
        let int8 = try installation("int8", filename: "z_image_turbo_int8_convrot.safetensors")
        var migrated = StudioDraft()
        migrated.modelID = "z-image-turbo"
        migrated.modelPaths["z-image-turbo"] = int8.path
        migrated.residency = "streamed"
        migrated.prompt = "keep this prompt"
        try check(!migrated.normalizeZImageResidency() && migrated.residency == "streamed" &&
                  migrated.prompt == "keep this prompt", "Moving a ConvRot draft lost its GPU streaming settings")
        let m5Base = #"{"physical_memory_bytes":17179869184,"optimization_profile":{"z_image_int8_streaming":true,"z_image_suffix_streaming":false}}"#
        try check(migrated.zImageStreamingBudgets(systemJSON: m5Base) == [0, 6, 8],
                  "M5 16 GiB ConvRot should retain its qualified budgets")
        migrated.modelPaths["z-image-turbo"] = bf16.path
        migrated.residency = "streamed"
        try check(!migrated.normalizeZImageResidency() && migrated.residency == "streamed",
                  "Draft normalization disabled legacy BF16 streaming")
        try check(migrated.zImageStreamingBudgets(systemJSON: m5Base) == [0, 6, 8, 10, 12],
                  "M5 16 GiB incorrectly applies ConvRot budget limits to BF16")
        try check(migrated.zImageStreamingBudgets(systemJSON: #"{"physical_memory_bytes":8589934592}"#) == [0],
                  "8 GiB host offered manual budgets without room for macOS")
        var basic = StudioDraft()
        basic.applyLowMemoryLoadingDefault(physicalMemory: 16 << 30)
        try check(basic.residency == "streamed" && basic.width == 512,
                  "A 16 GiB FLUX starter did not switch to streaming")
        try check(StudioDraft.prefersCompactStarter(physicalMemory: 8 << 30) &&
                  !StudioDraft.prefersCompactStarter(physicalMemory: 16 << 30) &&
                  StudioDraft.compactStarterSide(physicalMemory: 8 << 30) == 384 &&
                  StudioDraft.compactStarterSide(physicalMemory: 12 << 30) == 512,
                  "The starter policy did not distinguish the minimum FLUX and compact routes")
        var flux = basic
        flux.operation = "image.transform"
        flux.prompt = "use this source image"
        flux.modelPaths[flux.modelID] = root.path
        let input = root.appendingPathComponent("source.png")
        try Data("readable image fixture".utf8).write(to: input)
        let asset = StudioAsset(path: input.path, name: input.lastPathComponent, width: 512, height: 512)
        flux.assets = [asset]; flux.initImageID = asset.id
        for strength in [0.0, 0.75, 1.0] {
            flux.strength = strength
            let request = try flux.request(output: root.appendingPathComponent("flux-transform.png"))
            try check(request.residency == "streamed" && request.operation == "image.transform" &&
                      request.inputs?.count == 1 && request.inputs?.first?.role == "init_image" &&
                      request.inputs?.first?.strength == strength, "FLUX transform lost streaming or source strength")
        }
        flux.acceleration = StudioAcceleration(policy: "gpu", compileGPU: true)
        do {
            _ = try flux.request(output: root.appendingPathComponent("flux-transform.png"))
            throw NativeFailure(message: "FLUX transform streamed with compiled blocks")
        } catch { try check(error.localizedDescription.contains("GPU 编译"), "FLUX transform gave an unrelated compilation error") }
        let alias = root.appendingPathComponent("current-int8")
        try fm.createSymbolicLink(at: alias, withDestinationURL: URL(fileURLWithPath: int8.path))
        var other = bf16; other.modelID = "flux2-klein-4b"; other.path = root.appendingPathComponent("flux").path
        let options = ZImageInstallation.choices([bf16, int8, other], currentPath: alias.path)
        try check(options.count == 2 && options[0].title.hasPrefix("BF16") && options[1].title.hasPrefix("INT8"), "Installed versions were not labeled by their weights")
        try check(options[1].path == alias.path, "Current binding was duplicated or lost from the picker")
        let external = ZImageInstallation.choices([], currentPath: int8.path)
        try check(external.count == 1 && external[0].title.hasPrefix("INT8"), "Unregistered current installation disappeared")
        let secondBF16 = try installation("bf16-copy", filename: "z_image_turbo_bf16.safetensors")
        let copies = ZImageInstallation.choices([bf16, secondBF16], currentPath: bf16.path)
        try check(copies.count == 2 && copies[0].title != copies[1].title, "Duplicate versions cannot be distinguished")

        let library = try LibraryStore()
        func partition(_ installation: LibraryInstallation, filename: String) throws -> String {
            let directory = root.appendingPathComponent("partitions-" + installation.id)
            var artifacts: [String: [String: String]] = [:]
            for block in 0..<32 {
                let name = "block\(block).mlmodelc"
                try fm.createDirectory(at: directory.appendingPathComponent(name), withIntermediateDirectories: true)
                artifacts[String(block)] = ["int8_pc": name]
            }
            let raw: [String: Any] = ["schema_version": 2,
                "shape": ["K":3840, "N":3840, "input_mode":"enumerated", "buckets":[1056,1120,1536]],
                "source": ["checkpoint": installation.path + "/split_files/diffusion_models/" + filename, "checkpoint_bytes":16],
                "artifacts": artifacts]
            let manifest = directory.appendingPathComponent("manifest.json")
            try JSONSerialization.data(withJSONObject: raw).write(to: manifest)
            try library.registerANE(modelID: "z-image-turbo", manifest: manifest)
            return manifest.path
        }
        let bf16Manifest = try partition(bf16, filename: "z_image_turbo_bf16.safetensors")
        let int8Manifest = try partition(int8, filename: "z_image_turbo_int8_convrot.safetensors")
        let studio = StudioState(directory: root.appendingPathComponent("studio"))
        studio.selectModel("z-image-turbo")
        studio.draft.modelPaths["z-image-turbo"] = bf16.path
        studio.draft.prompt = "preserve this prompt"; studio.draft.steps = 8
        studio.draft.width = 768; studio.draft.height = 512
        studio.draft.seedText = "123"; studio.draft.randomSeed = false
        studio.draft.residency = "streamed"; studio.draft.zImageStreamingBudgetGiB = 10
        studio.draft.loras = [StudioLoRA(path: "/test/adapter.safetensors", strength: 0.5)]
        studio.draft.acceleration = StudioAcceleration(policy: "gpu_ane", manifest: bf16Manifest)
        studio.selectInstallation(modelID: "z-image-turbo", path: int8.path)
        try check(studio.draft.modelPath == int8.path && studio.draft.residency == "streamed",
                  "Changing weights lost ordinary GPU stream support")
        try check(studio.draft.prompt == "preserve this prompt" && studio.draft.steps == 8 && studio.draft.width == 768 && studio.draft.height == 512 && studio.draft.seedText == "123" && !studio.draft.randomSeed, "Version switching reset generation parameters")
        try check(studio.draft.loras.count == 1 && studio.draft.loras[0].strength == 0.5, "Version switching lost LoRA settings")
        try check(studio.draft.usesANE && studio.draft.acceleration?.manifest.isEmpty == true && studio.draft.acceleration?.knownManifests?.contains(bf16Manifest) == true, "Version switching reused the previous checkpoint's selected partition")
        let restored = StudioState(directory: root.appendingPathComponent("studio"))
        try check(restored.draft.modelPath == int8.path && restored.draft.steps == 8 && restored.draft.usesANE, "Selected version did not persist")
        studio.draft.loras = []
        func match() -> AccelerationDiscovery.Match? {
            AccelerationDiscovery.find(modelPath: studio.draft.modelPath, preferred: studio.draft.acceleration?.manifest ?? "",
                minimumRows: 1120, modelID: "z-image-turbo", knownManifests: studio.draft.acceleration?.knownManifests ?? [])
        }
        try check(match()?.manifest == int8Manifest, "INT8 did not discover its own registered ANE partition")
        studio.draft.acceleration?.manifest = int8Manifest
        studio.selectInstallation(modelID: "z-image-turbo", path: bf16.path)
        try check(match()?.manifest == bf16Manifest && studio.draft.steps == 8, "Switching back did not select BF16's partition and retain steps")
        studio.draft.acceleration?.policy = "gpu"
        studio.selectInstallation(modelID: "z-image-turbo", path: int8.path)
        try check(!studio.draft.usesANE && studio.draft.accelerationHint.contains("INT8"), "GPU preference or INT8 label was lost")
        studio.draft.streaming.selection = .tier8
        studio.draft.streaming.userSelected = true
        try check(!studio.draft.publicStreamingModel && !studio.draft.usesPublicStreaming,
                  "Unsupported public INT8 tier hid the GPU residency picker")
        try check(studio.selectedStreamingTargetIssue?.contains("不支持") == true,
                  "Current installation did not report its stale calibration selection")
        do {
            _ = try studio.draft.publicStreamingRequest(output: root.appendingPathComponent("streamed.png"))
            throw NativeFailure(message: "Unsupported calibration choice silently fell back to ordinary streaming")
        } catch { try check(error.localizedDescription.contains("公共校准"), "Unsupported tier gave the wrong error") }
        studio.setZImageResidency("streamed")
        try check(studio.draft.streaming.selection == .off,
                  "Selecting INT8 GPU streaming retained a stale public tier")
        let pair = try studio.draft.publicStreamingRequest(output: root.appendingPathComponent("streamed.png"))
        try check(pair.v2 == nil, "INT8 GPU streaming was incorrectly sent to the public BF16 selector")
        try check(pair.legacy.residency == "streamed", "INT8 streaming request was not preserved")
        let nvfp4 = try installation("nvfp4", filename: "z_image_turbo_nvfp4.safetensors")
        var unsupported = studio.draft
        unsupported.modelPaths["z-image-turbo"] = nvfp4.path
        do {
            _ = try unsupported.request(output: root.appendingPathComponent("nvfp4.png"))
            throw NativeFailure(message: "NVFP4 accepted unsupported streaming")
        } catch { try check(error.localizedDescription.contains("仅支持常驻"), "Wrong NVFP4 residency validation") }
        studio.draft.residency = "resident"
        let request = try studio.draft.request(output: root.appendingPathComponent("output.png"))
        var inactiveBudget = studio.draft
        inactiveBudget.qwen21WeightCacheBudget = "custom"; inactiveBudget.qwen21WeightCacheCustomMiB = -1
        try check(try inactiveBudget.request(output: root.appendingPathComponent("other.png")).qwen21_stream_weight_budget_bytes == nil,
            "Qwen cache settings affected another model")
        let result = #"{"checkpoint":"z_image_turbo_int8_convrot.safetensors","plan":{"execution":"gpu"}}"#
        let job = NativeJob(id: UUID(), createdAt: Date(), request: request, state: "succeeded", phase: "export",
                            completed: 1, total: 1, elapsed: 1, resultJSON: result, modelPath: int8.path)
        try check(job.routeSummary == "GPU · INT8 ConvRot", "INT8 result was mislabeled as BF16")
        let qwen = root.appendingPathComponent("qwen-turbo-convrot")
        for leaf in ["diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
                     "text_encoders/qwen3vl_8b_int8_convrot.safetensors"] {
            let file = qwen.appendingPathComponent(leaf)
            try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(repeating: 0, count: 16).write(to: file)
        }
        studio.selectModel("qwen-image-2.1")
        studio.draft.prompt = "preserve Qwen prompt"
        studio.draft.steps = 40; studio.draft.promptEnhance = true
        studio.draft.residency = "component_staged"; studio.draft.qwen21DiTCache = "conservative"
        let baseAdapter = LibraryLoRA(id: "qwen-base-only", modelID: Qwen21Installation.modelID,
            path: "/test/base-adapter.safetensors", name: "Qwen base only",
            targets: [.init(modelID: Qwen21Installation.modelID, variants: [Qwen21Installation.modelID], weightFormats: ["bf16"])])
        studio.draft.loras = [StudioLoRA(path: baseAdapter.path, registration: baseAdapter)]
        studio.draft.acceleration = StudioAcceleration(policy: "gpu_ane", manifest: "/test/base.json")
        let turboInstall = LibraryInstallation(id: "turbo", modelID: "qwen-image-2.1", name: "Turbo INT8",
            path: qwen.path, managed: true, components: [:], createdAt: Date())
        studio.applyLibraryInstallation(turboInstall, replace: false)
        try check(studio.draft.hasQwen21TurboCheckpoint && studio.draft.hasQwen21ConvrotCheckpoint &&
            studio.draft.steps == 8 && studio.draft.residency == "streamed" && !studio.draft.usesANE &&
            !studio.draft.promptEnhance && studio.draft.qwen21DiTCache == "off",
            "A model download did not activate Turbo's eight-step streamed GPU recipe in the open draft")
        try check(studio.draft.prompt == "preserve Qwen prompt" && studio.draft.loras.count == 1 &&
            studio.draft.activeLoRAs.isEmpty, "Turbo selection lost prompt/adapter choices instead of disabling incompatible LoRA")
        if let adapter = studio.draft.loras.first {
            studio.setLoRAEnabled(adapter.id, enabled: true)
            try check(studio.draft.activeLoRAs.isEmpty, "Turbo draft accepted enabling a saved base adapter")
        }
        let qwenRequest = try studio.draft.request(output: root.appendingPathComponent("qwen.png"))
        try check(qwenRequest.model == "qwen-image-2.1" && qwenRequest.steps == 8 && qwenRequest.allow_approximation == true && qwenRequest.execution == "gpu" &&
            qwenRequest.residency == "streamed" && qwenRequest.qwen21_stream_weight_budget_bytes == nil,
            "ConvRot App request omitted approximate execution or authored Turbo steps")
        let oldDraft = try JSONDecoder().decode(StudioDraft.self, from: Data("{}".utf8))
        try check(oldDraft.qwen21WeightCacheBudget == "minimum" && oldDraft.qwen21WeightCacheCustomMiB == 3072,
            "A saved draft without cache settings lost the minimum-residency default")
        for preset in Qwen21WeightCacheBudget.allCases where preset != .custom {
            var cached = studio.draft; cached.qwen21WeightCacheBudget = preset.rawValue
            let request = try cached.request(output: root.appendingPathComponent("cached.png"))
            let expected = UInt64(preset.fixedMiB) << 20
            try check(request.qwen21_stream_weight_budget_bytes == (expected == 0 ? nil : expected),
                "A weight budget preset did not survive the App request")
            let v2 = NativeRequestV2(legacy: request)
            let roundTrip = try JSONDecoder().decode(NativeRequestV2.self, from: JSONEncoder().encode(v2))
            try check(roundTrip.execution.qwen21_stream_weight_budget_bytes == request.qwen21_stream_weight_budget_bytes,
                "V2 execution lost the streamed weight budget")
            try check(expected == 0 || roundTrip.execution.residency == "streamed",
                "V2 dropped the residency required by a positive cache budget")
        }
        var custom = studio.draft; custom.qwen21WeightCacheBudget = "custom"
        custom.qwen21WeightCacheCustomMiB = 3584
        let customRequest = try custom.request(output: root.appendingPathComponent("custom.png"))
        try check(customRequest.qwen21_stream_weight_budget_bytes == 3584 << 20,
            "Custom MiB budget was not converted exactly")
        let historyStudio = StudioState(directory: root.appendingPathComponent("history-studio"))
        let cacheJob = NativeJob(id: UUID(), createdAt: Date(), request: customRequest, state: "succeeded", phase: "complete",
            completed: 8, total: 8, elapsed: 1, resultJSON: "{}", modelPath: qwen.path)
        historyStudio.reuse(cacheJob)
        try check(historyStudio.draft.qwen21WeightCacheBudget == "custom" && historyStudio.draft.qwen21WeightCacheCustomMiB == 3584,
            "Reusing a historical job did not restore its custom cache budget")
        var minimumRequest = customRequest; minimumRequest.qwen21_stream_weight_budget_bytes = nil
        let minimumJob = NativeJob(id: UUID(), createdAt: Date(), request: minimumRequest, state: "succeeded", phase: "complete",
            completed: 8, total: 8, elapsed: 1, resultJSON: "{}", modelPath: qwen.path)
        historyStudio.reuse(minimumJob)
        try check(historyStudio.draft.qwen21WeightCacheBudget == "minimum", "A legacy job inherited a later job's cache budget")
        for invalid in [-1, 0, 1023, 16385, Int.max] {
            custom.qwen21WeightCacheCustomMiB = invalid
            do {
                _ = try custom.request(output: root.appendingPathComponent("invalid.png"))
                throw NativeFailure(message: "An invalid custom cache budget was accepted")
            } catch { try check(error.localizedDescription.contains("1024–16384"), "Wrong custom-budget validation") }
        }
        custom.qwen21WeightCacheBudget = "unknown"
        do {
            _ = try custom.request(output: root.appendingPathComponent("invalid.png"))
            throw NativeFailure(message: "An unknown cache preset was accepted")
        } catch { try check(error.localizedDescription.contains("档位无效"), "Wrong cache-preset validation") }
        custom.residency = "resident"
        try check(try custom.request(output: root.appendingPathComponent("resident.png")).qwen21_stream_weight_budget_bytes == nil,
            "An inactive streaming cache budget leaked into a resident request")
        studio.draft.qwen21WeightCacheBudget = "custom"; studio.draft.qwen21WeightCacheCustomMiB = 3584
        var wrongSteps = studio.draft; wrongSteps.steps = 40
        do {
            _ = try wrongSteps.request(output: root.appendingPathComponent("wrong.png"))
            throw NativeFailure(message: "Turbo checkpoint accepted base sampling steps")
        } catch { try check(error.localizedDescription.contains("固定 8 步"), "Wrong Turbo step validation") }
        var oversized = studio.draft; oversized.width = 768
        do {
            _ = try oversized.request(output: root.appendingPathComponent("large.png"))
            throw NativeFailure(message: "ConvRot streaming accepted an oversized canvas")
        } catch { try check(error.localizedDescription.contains("512×512"), "Wrong streaming canvas validation") }
        studio.draft.steps = 40
        studio.draft.residency = "component_staged"
        studio.draft.acceleration = StudioAcceleration(policy: "gpu_ane", manifest: "/test/stale.json")
        studio.save()
        let restoredTurbo = StudioState(directory: root.appendingPathComponent("studio"))
        try check(restoredTurbo.draft.steps == 8 && restoredTurbo.draft.residency == "streamed" &&
            !restoredTurbo.draft.usesANE && restoredTurbo.draft.prompt == "preserve Qwen prompt" &&
            restoredTurbo.draft.qwen21WeightCacheBudget == "custom" && restoredTurbo.draft.qwen21WeightCacheCustomMiB == 3584,
            "Restored Turbo draft kept incompatible base settings")
        restoredTurbo.changeOperation("image.edit")
        try check(restoredTurbo.draft.residency == "component_staged", "Image editing must release encoder/DiT weights between stages")
        restoredTurbo.changeOperation("image.generate")
        try check(restoredTurbo.draft.residency == "streamed", "Returning to text generation did not restore streaming")
        let base = root.appendingPathComponent("qwen-base")
        let baseDiT = base.appendingPathComponent("diffusion_models/qwen_image_2.1_bf16.safetensors")
        try fm.createDirectory(at: baseDiT.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(repeating: 0, count: 16).write(to: baseDiT)
        let baseInstall = LibraryInstallation(id: "base", modelID: "qwen-image-2.1", name: "Base BF16",
            path: base.path, managed: false, components: [:], createdAt: Date())
        let qwenChoices = Qwen21Installation.choices([baseInstall, turboInstall], currentPath: qwen.path)
        try check(qwenChoices.count == 2 && qwenChoices.contains { $0.path == qwen.path && $0.title.contains("Turbo") && $0.title.contains("8 步") } &&
            Qwen21Installation.displayName(at: qwen.path) == "Qwen Image 2.1 Turbo" &&
            Qwen21Installation.displayName(at: base.path) == "Qwen Image 2.1",
            "Creation version picker lost Turbo/base identity")
        restoredTurbo.applyLibraryInstallation(baseInstall, replace: true)
        try check(!restoredTurbo.draft.hasQwen21TurboCheckpoint && restoredTurbo.draft.steps == 40 &&
            restoredTurbo.draft.residency == "component_staged" && restoredTurbo.draft.prompt == "preserve Qwen prompt",
            "Changing from a streamed Turbo draft to base retained its incompatible settings")
        let streamedRoute = #"{"plan":{"execution":"gpu","residency":"streamed"},"qwen_convrot_w8a8":{"encoder_enabled":true,"dit_enabled":true}}"#
        var qwenJob = NativeJob(id: UUID(), createdAt: Date(), request: qwenRequest, state: "succeeded", phase: "complete",
            completed: 8, total: 8, elapsed: 1, resultJSON: streamedRoute, modelPath: qwen.path)
        try check(qwenJob.routeSummary == "GPU · W8A8 ConvRot · 流式加载", "App mislabeled the measured W8A8 route")
        qwenJob.resultJSON = streamedRoute.replacingOccurrences(of: "true", with: "false")
        try check(qwenJob.routeSummary == "GPU · INT8 ConvRot · 浮点激活 · 流式加载", "App mislabeled float activation ConvRot")
        var ltxRequest = qwenRequest
        ltxRequest.model = "ltx-2.5-distilled"
        var ltxJob = NativeJob(id: UUID(), createdAt: Date(), request: ltxRequest, state: "succeeded", phase: "complete",
            completed: 11, total: 11, elapsed: 1,
            resultJSON: #"{"model":"ltx-2.5-distilled","plan":{"execution":"gpu","residency":"streamed"},"convrot_compute_recipe":"original-i8-f32-scale-w8a8-rne127-bf16-io-v1"}"#, modelPath: qwen.path)
        try check(ltxJob.routeSummary == "GPU · INT8 ConvRot · W8A8 · 流式加载", "LTX route ignored the native precision receipt")
        ltxJob.resultJSON = #"{"model":"ltx-2.5-distilled","plan":{"execution":"gpu","residency":"streamed"},"convrot_compute_recipe":"convrot-w8-bf16-activations-v1"}"#
        try check(ltxJob.routeSummary == "GPU · INT8 ConvRot · BF16 激活 · 流式加载", "LTX BF16 fallback mislabeled as W8A8")
        var ltxDraft = StudioDraft()
        ltxDraft.modelID = "ltx-2.5-distilled"; ltxDraft.operation = "video.generate"
        ltxDraft.width = 704; ltxDraft.height = 448; ltxDraft.frames = 97; ltxDraft.steps = 11; ltxDraft.fps = 24
        ltxDraft.modelPaths[ltxDraft.modelID] = root.path; ltxDraft.prompt = "keep LTX prompt"
        ltxDraft.residency = "streamed"
        func ltxSystem(_ gib: UInt64) -> String {
            "{\"physical_memory_bytes\":\(gib << 30)}"
        }
        let ltxDescriptor = StudioModel.catalog().first { $0.id == ltxDraft.modelID }!
        let ltxDefaults: [(UInt64, Int, Int)] = [(12, 8, 49), (14, 9, 49), (16, 10, 49), (24, 12, 97)]
        for (physical, budget, frames) in ltxDefaults {
            var fresh = ltxDraft
            fresh.applyModelDefaults(ltxDescriptor, physicalMemory: physical << 30)
            let request = try fresh.request(output: root.appendingPathComponent("ltx-adaptive.mp4"),
                                            systemJSON: ltxSystem(physical))
            try check(request.width == 512 && request.height == 512 && request.frames == frames &&
                      request.memory_budget_bytes == UInt64(budget) << 30,
                      "LTX device-specific defaults or sampling budget did not reach the request")
            _ = try NativeEngine.plan(request)
        }
        let ltxStreamedRequest = try ltxDraft.request(output: root.appendingPathComponent("ltx.mp4"),
                                                     systemJSON: ltxSystem(24))
        try check(ltxStreamedRequest.memory_budget_bytes == UInt64(12) << 30 &&
                  ltxStreamedRequest.residency == "streamed" && ltxStreamedRequest.prompt == "keep LTX prompt" && LTXWorker.accepts(ltxStreamedRequest),
                  "App LTX budget or isolated-worker routing missing")
        var legacy = ltxDraft
        legacy.width = 512; legacy.height = 512
        let kept = try legacy.request(output: root.appendingPathComponent("ltx-legacy.mp4"),
                                      systemJSON: ltxSystem(12))
        try check(kept.frames == 97 && kept.memory_budget_bytes == UInt64(8) << 30,
                  "Applying the sampling budget must preserve explicit geometry in existing drafts")
        for (physical, width, height, expected) in [(UInt64(8), 512, 512, "额外空间"), (UInt64(12), 1280, 704, "采样预算不足")] {
            var unsupported = legacy
            unsupported.width = width; unsupported.height = height
            do {
                _ = try unsupported.request(output: root.appendingPathComponent("ltx-invalid.mp4"),
                                            systemJSON: ltxSystem(physical))
                throw NativeFailure(message: "LTX accepted an impossible sampling budget")
            } catch {
                try check(error.localizedDescription.contains(expected), "LTX did not explain the sampling budget conflict")
            }
        }
        var mlx = legacy
        mlx.ltxBackend = "cpp_mlx"; mlx.ltxFastAV = true; mlx.ltxVideoAttentionBatch = true
        let mlxRequest = try mlx.request(output: root.appendingPathComponent("ltx-mlx.mp4"),
                                         systemJSON: ltxSystem(24))
        try check(mlxRequest.ltx_fast_av == false && mlxRequest.ltx_video_attention_batch == false &&
                    mlx.ltxFastAV && mlx.ltxVideoAttentionBatch,
                  "GPU C/Metal scheduling controls leaked into the C++/MLX request")
        for (fast, batch) in [(false, false), (true, true)] {
            var publicLTX = legacy
            publicLTX.streaming.selection = .tier8
            publicLTX.ltxFastAV = fast; publicLTX.ltxVideoAttentionBatch = batch
            for validate in [
                { _ = try publicLTX.streamingQueryRequest() },
                { try publicLTX.validate(model: ltxDescriptor, systemJSON: ltxSystem(24)) }
            ] {
                do {
                    try validate()
                    throw NativeFailure(message: "LTX public route accepted unsupported scheduling")
                } catch {
                    try check(error.localizedDescription.contains("快速 A/V"), "LTX public scheduling conflict went unnoticed")
                }
            }
        }
        ltxDraft.audio = true
        try ltxDraft.validate(model: ltxDescriptor, systemJSON: ltxSystem(24))
        let ltxAVRequest = try ltxDraft.request(output: root.appendingPathComponent("ltx-av.mp4"),
                                               systemJSON: ltxSystem(24))
        try check(ltxAVRequest.audio == true && ltxAVRequest.residency == "streamed" &&
                  ltxAVRequest.memory_budget_bytes == UInt64(12) << 30 && LTXWorker.accepts(ltxAVRequest),
                  "App LTX streamed audio/video request was blocked or lost audio")
        let firstFrame = StudioAsset(path: root.appendingPathComponent("first-frame.png").path,
                                     name: "First frame", width: 1, height: 1)
        try Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jWZkAAAAASUVORK5CYII=")!
            .write(to: URL(fileURLWithPath: firstFrame.path))
        ltxDraft.operation = "video.image"
        ltxDraft.assets = [firstFrame]; ltxDraft.initImageID = firstFrame.id
        ltxDraft.ltxBackend = "c_metal"; ltxDraft.strength = 0.65
        for audio in [false, true] {
            ltxDraft.audio = audio
            // Restored drafts must work as well as freshly selected workflows.
            let restored = try JSONDecoder().decode(StudioDraft.self, from: JSONEncoder().encode(ltxDraft))
            try restored.validate(model: ltxDescriptor, systemJSON: ltxSystem(24))
            let request = try restored.request(output: root.appendingPathComponent("ltx-image.mp4"),
                                               systemJSON: ltxSystem(24))
            try check(request.operation == "video.image" && request.audio == audio &&
                      request.residency == "streamed" && request.memory_budget_bytes == UInt64(12) << 30 &&
                      request.inputs?.count == 1 && request.inputs?.first?.role == "first_frame" &&
                      request.inputs?.first?.path == firstFrame.path && request.inputs?.first?.strength == 0.65 &&
                      LTXWorker.accepts(request), "Streamed first-frame request lost its image, strength, budget or audio")
        }
        try Data(repeating: 0, count: 16).write(to: qwen.appendingPathComponent("diffusion_models/qwen_image_2.1_bf16.safetensors"))
        try check(!studio.draft.hasQwen21TurboCheckpoint && studio.draft.hasQwen21ConvrotCheckpoint,
            "App source priority differs from native when base and Turbo coexist")
        try check(!Qwen21Installation.isTurbo(at: qwen.path), "Turbo discovery ignores native checkpoint priority")
        print("PASS: version labels, aliases, external selection, parameter/LoRA persistence, BF16/INT8 ANE switching, residency validation and result precision")
    }
}
