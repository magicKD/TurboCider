import AppKit
import Foundation
import UniformTypeIdentifiers
import ImageIO

// CPU-only App contract tests. No model weights or generation-quality claim.
@main struct Qwen21WorkflowTests {
    @MainActor static func main() async throws {
        func check(_ value: @autoclosure () throws -> Bool, _ reason: String) throws {
            if try !value() { throw NativeFailure(message: reason) }
        }
        // Export reproducible fixtures through the SAME renderer as the App.
        // This mode performs no inference and never overwrites existing files.
        if CommandLine.arguments.count == 4 && CommandLine.arguments[1] == "--export-guidance-fixtures" {
            let source = URL(fileURLWithPath: CommandLine.arguments[2])
            let directory = URL(fileURLWithPath: CommandLine.arguments[3])
            let targets = [directory.appendingPathComponent("lid-annotation.png"),
                           directory.appendingPathComponent("lid-mask.png")]
            try check(targets.allSatisfy { !FileManager.default.fileExists(atPath: $0.path) }, "Guidance fixtures already exist")
            let lid = Qwen21AnnotationStroke(tool: .ellipse,
                points: [CGPoint(x: 0.16, y: 0.055), CGPoint(x: 0.69, y: 0.425)], width: 0.012)
            let annotated = try Qwen21AnnotationRenderer.render(source: source, strokes: [lid])
            let mask = try Qwen21AnnotationRenderer.render(source: source, strokes: [lid], output: .separateMask)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try annotated.write(to: targets[0], options: .withoutOverwriting)
            try mask.write(to: targets[1], options: .withoutOverwriting)
            print("Exported App-rendered lid annotation and separate mask to \(directory.path)")
            return
        }
        try check(CommandLine.arguments.count == 1, "Usage: [--export-guidance-fixtures source output-directory]")
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("tc-qwen21-workflows-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 64, pixelsHigh: 32,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        memset(bitmap.bitmapData!, 255, bitmap.bytesPerRow * bitmap.pixelsHigh)
        bitmap.setColor(NSColor(deviceRed: 0, green: 0, blue: 0, alpha: 0), atX: 0, y: 0)
        bitmap.setColor(NSColor(deviceRed: 0, green: 0, blue: 0, alpha: 1), atX: 8, y: 8)
        let data = bitmap.representation(using: .png, properties: [:])!
        let fixture = root.appendingPathComponent("fixture.png")
        try data.write(to: fixture)
        let studio = StudioState(directory: root.appendingPathComponent("state"))
        studio.selectModel("qwen-image-2.1")
        try check(studio.draft.width == 512 && studio.draft.height == 512,
                  "Qwen21 default left the maintained 512-square scope")
        studio.draft.modelPaths["qwen-image-2.1"] = root.path
        studio.draft.prompt = "Arrange these ten reference subjects in order."
        studio.changeOperation("image.edit")
        try check(studio.imageImportLimit == 10, "Qwen21 App still has an eight-image import cap")
        await studio.addFiles(Array(repeating: fixture, count: 10))
        try check(studio.draft.assets.count == 10, "Ten-image file import failed")
        let original = studio.draft.assets
        let output = root.appendingPathComponent("unused.png")
        // Explicit low-memory ANE opt-in must survive persistence and history,
        // while unsupported configurations fail before model allocation.
        let eligibleHardware = #"{"gpu":"Apple M5 Pro","physical_memory_bytes":25769803776}"#
        try check(Qwen21LowMemoryANEHardware.isEligible(systemJSON: eligibleHardware),
                  "M5 Pro with exactly 24 GiB was rejected")
        let unsupportedHardware = [
            #"{"gpu":"Apple M5","physical_memory_bytes":25769803776}"#,
            #"{"gpu":"Apple M5 Max","physical_memory_bytes":25769803776}"#,
            #"{"gpu":"Apple M4 Pro","physical_memory_bytes":25769803776}"#,
            #"{"gpu":"Apple M5 Pro","physical_memory_bytes":17179869184}"#,
            #"{"gpu":"Apple M5 Pro","physical_memory_bytes":34359738368}"#,
            #"{"gpu":"Apple M5 Pro","physical_memory_bytes":51539607552}"#,
            #"{"gpu":"Apple M5 Pro","physical_memory_bytes":25769803775}"#,
            #"{"gpu":"Apple M5 Pro","physical_memory_bytes":25769803777}"#,
            #"{"gpu":"Apple M5 Pro"}"#,
            #"{"physical_memory_bytes":25769803776}"#,
            #"{"gpu":"Apple M5 Pro","physical_memory_bytes":"25769803776"}"#,
            #"{"gpu":"Apple M5 Pro","physical_memory_bytes":25769803776.5}"#,
            "{}", "invalid JSON"
        ]
        func qwenManifest(_ name: String, w8a8: Bool) throws -> String {
            let path = root.appendingPathComponent(name + ".json")
            try JSONSerialization.data(withJSONObject: ["schema_version": 2,
                "export_identity": ["owner": "turbocider.qwen21.dit.coreml.v1", "tensor_layout": "qwen21",
                    "variant": w8a8 ? "int8_pc" : "fp16", "activation_precision": w8a8 ? "int8" : "fp16"]])
                .write(to: path)
            return path.path
        }
        let fp16Manifest = try qwenManifest("fp16", w8a8: false)
        let w8Manifest = try qwenManifest("w8a8", w8a8: true)
        var aneDraft = studio.draft
        aneDraft.operation = "image.generate"; aneDraft.assets = []
        aneDraft.acceleration = StudioAcceleration(policy: "gpu_ane", manifest: fp16Manifest)
        try check(try aneDraft.request(output: output, systemJSON: "{}").qwen21_w8a8 == nil,
                  "Existing FP16 ANE selection silently enabled W8A8")
        aneDraft.acceleration?.manifest = w8Manifest
        aneDraft.acceleration?.qwen21W8A8 = true
        let aneRequest = try aneDraft.request(output: output, systemJSON: eligibleHardware)
        let savedANE = try JSONDecoder().decode(StudioDraft.self, from: JSONEncoder().encode(aneDraft))
        let savedRequest = try JSONDecoder().decode(NativeRequest.self, from: JSONEncoder().encode(aneRequest))
        try check(savedANE.acceleration?.qwen21W8A8 == true && savedRequest.qwen21_w8a8 == true &&
                  aneRequest.hybrid_mlp_mode == "base_fused" && savedRequest.hybrid_mlp_mode == "base_fused" &&
                  aneRequest.qwen21_dit_cache == "off" && savedRequest.qwen21_dit_cache == "off" &&
                  aneRequest.residency == "component_staged" && aneRequest.allow_approximation == true,
                  "Low-memory ANE opt-in was not forwarded or persisted")
        for systemJSON in unsupportedHardware {
            try check(!Qwen21LowMemoryANEHardware.isEligible(systemJSON: systemJSON),
                      "Unsupported or unknown hardware passed the low-memory ANE gate")
            var rejected = false
            do { _ = try savedANE.request(output: output, systemJSON: systemJSON) }
            catch { rejected = error.localizedDescription.contains("Apple M5 Pro") }
            try check(rejected, "A migrated low-memory ANE draft bypassed the hardware gate")
            var ordinaryANE = savedANE; ordinaryANE.acceleration?.qwen21W8A8 = false
            ordinaryANE.acceleration?.manifest = fp16Manifest
            let ordinaryRequest = try ordinaryANE.request(output: output, systemJSON: systemJSON)
            try check(ordinaryRequest.execution == "gpu_ane" && ordinaryRequest.qwen21_w8a8 == nil &&
                      ordinaryRequest.hybrid_mlp_mode == nil,
                      "Hardware gate disabled the existing ordinary Qwen ANE path")
        }
        let invalidANEChanges: [(inout StudioDraft) -> Void] = [
            { $0.width = 1024 }, { $0.steps = 1 }, { $0.residency = "resident" },
            { $0.operation = "image.edit"; $0.assets = Array(original.prefix(1)) },
            { $0.promptEnhance = true },
            { $0.loras = [StudioLoRA(path: fixture.path)] }
        ]
        for change in invalidANEChanges {
            var invalid = aneDraft; change(&invalid)
            var rejected = false
            do { _ = try invalid.request(output: output, systemJSON: eligibleHardware) } catch { rejected = true }
            try check(rejected, "Unsupported low-memory ANE configuration accepted")
        }
        var gpuDraft = aneDraft; gpuDraft.acceleration?.policy = "gpu"
        try check(try gpuDraft.request(output: output, systemJSON: "{}").qwen21_w8a8 == nil,
                  "Disabling ANE retained its approximation flag")
        let reuseStudio = StudioState(directory: root.appendingPathComponent("ane-reuse"))
        reuseStudio.reuse(NativeJob(id: UUID(), createdAt: Date(), request: aneRequest,
            state: "succeeded", phase: "done", completed: 40, total: 40, elapsed: 0, modelPath: root.path))
        try check(reuseStudio.draft.acceleration?.qwen21W8A8 == true &&
                  (try reuseStudio.draft.request(output: output, systemJSON: eligibleHardware)).qwen21_w8a8 == true,
                  "History reuse lost the ANE mode")
        for oldMode in ["auto", "lora_fused", "lora_gate_up", "lora_suffix", "runtime", "runtime_qkv"] {
            var historical = aneRequest; historical.hybrid_mlp_mode = oldMode
            let restored = try JSONDecoder().decode(NativeRequest.self, from: JSONEncoder().encode(historical))
            try check(restored.hybrid_mlp_mode == oldMode, "Native request roundtrip changed an existing MLP mode")
            reuseStudio.reuse(NativeJob(id: UUID(), createdAt: Date(), request: restored,
                state: "succeeded", phase: "done", completed: 40, total: 40, elapsed: 0, modelPath: root.path))
            let submitted = try reuseStudio.draft.request(output: output, systemJSON: eligibleHardware)
            try check(submitted.qwen21_w8a8 == true && submitted.hybrid_mlp_mode == "base_fused",
                      "Low-memory ANE history retained an unqualified MLP mode")
        }
        for cacheMode in Qwen21DiTCacheMode.allCases {
            var cachedANE = aneDraft; cachedANE.qwen21DiTCache = cacheMode.rawValue
            let migrated = try JSONDecoder().decode(StudioDraft.self, from: JSONEncoder().encode(cachedANE))
            try check(migrated.qwen21DiTCache == cacheMode.rawValue &&
                      migrated.acceleration?.qwen21W8A8 == true,
                      "Draft migration silently changed cache or ANE selection")
            try check(migrated.qwen21DiTCacheIssue(systemJSON: eligibleHardware) == nil,
                      "Qualified low-memory ANE cache remains unavailable in the picker")
            for steps in [20, 25, 40] {
                var configured = migrated; configured.steps = steps
                let request = try configured.request(output: output, systemJSON: eligibleHardware)
                try check(configured.qualifiedQwen21StagedANECache(systemJSON: eligibleHardware) &&
                          request.execution == "gpu_ane" && request.qwen21_w8a8 == true &&
                          request.hybrid_mlp_mode == "base_fused" && request.qwen21_dit_cache == cacheMode.rawValue &&
                          request.allow_approximation == true && request.residency == "component_staged" &&
                          request.profile == nil && request.steps == steps,
                          "Qualified low-memory ANE cache was not forwarded unchanged")
                let roundtrip = try JSONDecoder().decode(NativeRequest.self, from: JSONEncoder().encode(request))
                try check(roundtrip.qwen21_dit_cache == cacheMode.rawValue && roundtrip.qwen21_w8a8 == true,
                          "Low-memory ANE request roundtrip lost cache or precision selection")
            }

            var historical = aneRequest; historical.qwen21_dit_cache = cacheMode.rawValue
            reuseStudio.reuse(NativeJob(id: UUID(), createdAt: Date(), request: historical,
                state: "succeeded", phase: "done", completed: 40, total: 40, elapsed: 0, modelPath: root.path))
            let reused = try reuseStudio.draft.request(output: output, systemJSON: eligibleHardware)
            try check(reused.qwen21_dit_cache == cacheMode.rawValue && reused.qwen21_w8a8 == true &&
                      reused.hybrid_mlp_mode == "base_fused",
                      "History reuse changed the selected low-memory ANE cache")

            for systemJSON in unsupportedHardware {
                try check(!migrated.qualifiedQwen21StagedANECache(systemJSON: systemJSON) &&
                          migrated.qwen21DiTCacheIssue(systemJSON: systemJSON) != nil,
                          "Unsupported hardware enabled the low-memory ANE cache picker")
                var rejected = false
                do { _ = try migrated.request(output: output, systemJSON: systemJSON) } catch { rejected = true }
                try check(rejected, "Low-memory ANE cache bypassed its exact hardware gate")
            }

            cachedANE.acceleration?.policy = "gpu"
            let gpuCacheRequest = try cachedANE.request(output: output, systemJSON: "{}")
            try check(gpuCacheRequest.qwen21_dit_cache == cacheMode.rawValue &&
                      (gpuCacheRequest.allow_approximation == true) == (cacheMode != .off) &&
                      gpuCacheRequest.qwen21_w8a8 == nil && gpuCacheRequest.hybrid_mlp_mode == nil,
                      "Switching to GPU lost its selected cache or retained ANE flags")
        }
        try check(!aneDraft.qwen21DiTW8A8 && aneRequest.qwen21_dit_w8a8 == nil &&
                  NativeRequestV2(legacy: aneRequest).execution.qwen21_dit_w8a8 == nil,
                  "Inactive DiT extension must stay absent for existing worker protocols")
        var aneOnly = aneDraft
        aneOnly.acceleration?.qwen21W8A8 = false
        let isolated = try aneOnly.request(output: output, systemJSON: eligibleHardware)
        try check(isolated.qwen21_w8a8 == true && isolated.qwen21_staged_fast == false &&
                  isolated.qwen21_dit_w8a8 == nil && isolated.qwen21_dit_smoothquant_convrot == nil &&
                  isolated.qwen21_dit_cache == "off" && isolated.residency == "component_staged",
                  "ANE-only request lost artifact precision or enabled GPU/cache approximations")
        try check(NativeRequestV2(legacy: isolated).execution.qwen21_staged_fast == false,
                  "V2 request lost the explicit GPU preset opt-out")
        reuseStudio.reuse(NativeJob(id: UUID(), createdAt: Date(), request: isolated,
            state: "succeeded", phase: "done", completed: 40, total: 40, elapsed: 0, modelPath: root.path))
        try check(reuseStudio.draft.acceleration?.qwen21W8A8 == false &&
                  (try reuseStudio.draft.request(output: output, systemJSON: eligibleHardware)).qwen21_staged_fast == false,
                  "History silently enabled GPU optimizations for ANE-only work")
        aneOnly.qwen21DiTW8A8 = true
        let independentDiT = try aneOnly.request(output: output, systemJSON: eligibleHardware)
        try check(independentDiT.qwen21_dit_w8a8 == true && independentDiT.qwen21_staged_fast == false,
                  "DiT W8A8 incorrectly depends on the separate GPU 4-bit preset")
        var missingManifest = aneDraft; missingManifest.acceleration?.manifest = root.appendingPathComponent("missing.json").path
        var missingRejected = false
        do { _ = try missingManifest.request(output: output, systemJSON: eligibleHardware) }
        catch { missingRejected = error.localizedDescription.contains("manifest") }
        try check(missingRejected, "Missing ANE artifact did not report an actionable manifest error")
        var int8Draft = aneDraft; int8Draft.qwen21DiTW8A8 = true
        let int8Request = try int8Draft.request(output: output, systemJSON: eligibleHardware)
        let savedInt8 = try JSONDecoder().decode(StudioDraft.self, from: JSONEncoder().encode(int8Draft))
        try check(savedInt8.qwen21DiTW8A8 && int8Request.qwen21_dit_w8a8 == true,
                  "DiT W8A8 opt-in lost across draft or request persistence")
        let int8V2 = NativeRequestV2(legacy: int8Request)
        let int8V2JSON = try JSONSerialization.jsonObject(with: JSONEncoder().encode(int8V2)) as! [String: Any]
        try check((int8V2JSON["execution"] as? [String: Any])?["qwen21_dit_w8a8"] as? Bool == true,
                  "V2 execution dropped DiT W8A8")
        reuseStudio.reuse(NativeJob(id: UUID(), createdAt: Date(), request: int8Request,
            state: "succeeded", phase: "done", completed: 40, total: 40, elapsed: 0, modelPath: root.path))
        try check(reuseStudio.draft.qwen21DiTW8A8, "History dropped DiT W8A8")
        reuseStudio.selectModel("z-image-turbo")
        try check(!reuseStudio.draft.qwen21DiTW8A8, "Model change retained DiT W8A8")
        for hardware in unsupportedHardware {
            try check(int8Draft.qwen21DiTW8A8Issue(systemJSON: hardware) != nil, "DiT W8A8 hardware gate bypass")
        }
        try check(!int8Draft.qwen21DiTSmoothQuantConvRot && int8Request.qwen21_dit_smoothquant_convrot == nil,
                  "Existing W8A8 must remain the default")
        var combinedDraft = int8Draft; combinedDraft.qwen21DiTSmoothQuantConvRot = true
        let combinedRequest = try combinedDraft.request(output: output, systemJSON: eligibleHardware)
        let savedCombined = try JSONDecoder().decode(StudioDraft.self, from: JSONEncoder().encode(combinedDraft))
        try check(savedCombined.qwen21DiTSmoothQuantConvRot && combinedRequest.qwen21_dit_smoothquant_convrot == true &&
                  NativeRequestV2(legacy: combinedRequest).execution.qwen21_dit_smoothquant_convrot == true,
                  "Combined quantization lost across draft, v1 or v2")
        reuseStudio.reuse(NativeJob(id: UUID(), createdAt: Date(), request: combinedRequest,
            state: "succeeded", phase: "done", completed: 40, total: 40, elapsed: 0, modelPath: root.path))
        try check(reuseStudio.draft.qwen21DiTSmoothQuantConvRot, "History dropped combination")
        reuseStudio.selectModel("z-image-turbo")
        try check(!reuseStudio.draft.qwen21DiTSmoothQuantConvRot, "Model switch retained combination")
        var missingW8 = combinedDraft; missingW8.qwen21DiTW8A8 = false
        var rejectedCombined = false
        do { _ = try missingW8.request(output: output, systemJSON: eligibleHardware) } catch { rejectedCombined = true }
        try check(rejectedCombined, "Combination without W8A8 accepted")
        for hardware in unsupportedHardware {
            try check(combinedDraft.qwen21DiTSmoothQuantConvRotIssue(systemJSON: hardware) != nil,
                      "Combination bypassed hardware gate")
        }
        let invalidANECacheChanges: [(String, (inout StudioDraft) -> Void)] = [
            ("short schedule", { $0.steps = 19 }), ("long schedule", { $0.steps = 41 }),
            ("resident", { $0.residency = "resident" }), ("canvas", { $0.height = 1024 }),
            ("reference", { $0.operation = "image.edit"; $0.assets = Array(original.prefix(1)) }),
            ("LoRA", { $0.loras = [StudioLoRA(path: fixture.path)] }),
            ("PE", { $0.promptEnhance = true }),
            ("PE edit", { $0.promptEnhanceEditExperimental = true }),
            ("PE path", { $0.promptEnhancerPath = root.path }),
            ("profile", { $0.profilePath = "/test/device-profile.json" }),
            ("ordinary ANE", { $0.acceleration?.manifest = fp16Manifest }),
            ("automatic ANE", { $0.acceleration?.policy = "auto" }),
            ("runtime ANE", { $0.acceleration?.runtimeAneProfileID = RuntimeImageWorker.profileID }),
            ("compile GPU", { $0.acceleration?.compileGPU = true }),
            ("missing manifest", { $0.acceleration?.manifest = "" }),
            ("public streaming", { $0.streaming.selection = .tier16 })
        ]
        for cacheMode in Qwen21DiTCacheMode.allCases where cacheMode != .off {
            for (name, change) in invalidANECacheChanges {
                var invalidInt8 = combinedDraft; change(&invalidInt8)
                var rejectedInt8 = false
                do { _ = try invalidInt8.request(output: output, systemJSON: eligibleHardware) } catch { rejectedInt8 = true }
                try check(rejectedInt8, "DiT W8A8 accepted invalid configuration: \(name)")
                var invalid = aneDraft; invalid.qwen21DiTCache = cacheMode.rawValue; change(&invalid)
                try check(!invalid.qualifiedQwen21StagedANECache(systemJSON: eligibleHardware) &&
                          invalid.qwen21DiTCacheIssue(systemJSON: eligibleHardware) != nil,
                          "Unqualified ANE cache capability accepted: \(name)")
                var rejected = false
                do { _ = try invalid.request(output: output, systemJSON: eligibleHardware) } catch { rejected = true }
                try check(rejected, "Unqualified ANE cache request accepted: \(name)")
            }
        }
        for steps in [2, 19, 41] {
            var baseline = aneDraft; baseline.steps = steps; baseline.qwen21DiTCache = "off"
            let request = try baseline.request(output: output, systemJSON: eligibleHardware)
            try check(request.qwen21_w8a8 == true && request.qwen21_dit_cache == "off" && request.steps == steps,
                      "Cache integration changed the existing uncached 2+-step low-memory ANE route")
        }
        try await verifyTurboAndEditing(root: root, fixture: fixture, assets: original)
        try verifyTurboSharedReferenceLoading(root: root, asset: original[0])
        try verifyDiTCacheAndOrdinaryLoRA(root: root, fixture: fixture, assets: original)
        let expectedCanvases = [(2048, 2048), (2400, 1792), (1792, 2400),
                                (2528, 1696), (1696, 2528), (2752, 1536), (1536, 2752)]
        try check(Qwen21CanvasPreset.recommended.count == expectedCanvases.count,
                  "Official Qwen21 canvas presets missing")
        for (preset, expected) in zip(Qwen21CanvasPreset.recommended, expectedCanvases) {
            try check(preset.width == expected.0 && preset.height == expected.1,
                      "Qwen21 preset differs from official aligned dimensions")
            var draft = studio.draft
            draft.operation = "image.generate"; draft.acceleration = StudioAcceleration(policy: "gpu")
            draft.width = preset.width; draft.height = preset.height
            let request = try draft.request(output: output)
            try check(request.width == preset.width && request.height == preset.height,
                      "App altered Qwen21 canvas preset")
            _ = try NativeEngine.plan(request)
        }
        var peDraft = studio.draft
        peDraft.operation = "image.generate"
        peDraft.promptEnhance = true
        peDraft.promptEnhancerPath = root.appendingPathComponent("pe-fixture").path
        let peDirectory = URL(fileURLWithPath: peDraft.promptEnhancerPath)
        try FileManager.default.createDirectory(at: peDirectory, withIntermediateDirectories: true)
        try Data("system".utf8).write(to: peDirectory.appendingPathComponent("system_prompt.txt"))
        try Data("{}".utf8).write(to: peDirectory.appendingPathComponent("tokenizer.json"))
        let peRequest = try peDraft.request(output: output)
        try check(peRequest.prompt_enhance_edit_experimental == false,
                  "Text-only PE accidentally enabled experimental image route")
        try check(peRequest.prompt_enhance == true && peRequest.prompt_enhancer_path == peDraft.promptEnhancerPath,
                  "PE request lost installation/enable fields")
        _ = try NativeEngine.plan(peRequest)
        let savedPEDraft = try JSONDecoder().decode(StudioDraft.self, from: JSONEncoder().encode(peDraft))
        try check(savedPEDraft.promptEnhance && savedPEDraft.promptEnhancerPath == peDraft.promptEnhancerPath,
                  "PE draft fields were not persisted")
        peDraft.operation = "image.edit"
        var editPERejected = false
        do { _ = try peDraft.request(output: output) } catch { editPERejected = true }
        try check(editPERejected, "Visual PE accepted without explicit experimental opt-in")
        peDraft.promptEnhanceEditExperimental = true
        let editPERequest = try peDraft.request(output: output)
        try check(editPERequest.prompt_enhance == true && editPERequest.prompt_enhance_edit_experimental == true &&
                  editPERequest.inputs?.map(\.path) == original.map(\.path),
                  "Experimental PE-I2I lost flags or ten-reference order")
        _ = try NativeEngine.plan(editPERequest)
        let savedEditPE = try JSONDecoder().decode(StudioDraft.self, from: JSONEncoder().encode(peDraft))
        try check(savedEditPE.promptEnhanceEditExperimental, "Experimental edit PE opt-in was not persisted")
        let legacyPEDraft = try JSONDecoder().decode(StudioDraft.self, from: Data("{}".utf8))
        try check(!legacyPEDraft.promptEnhanceEditExperimental, "Legacy draft defaulted to experimental edit PE")
        peDraft.operation = "image.generate"
        try check(try peDraft.request(output: output).prompt_enhance_edit_experimental == false,
                  "Switching to T2I retained edit-only flag")
        peDraft.operation = "image.edit"; peDraft.promptEnhance = false
        try check(try peDraft.request(output: output).prompt_enhance_edit_experimental == false,
                  "Disabled PE retained experimental edit flag")
        let request = try studio.draft.request(output: output)
        try check(request.inputs?.map(\.path) == original.map(\.path), "Ten-reference order was not preserved")
        _ = try NativeEngine.plan(request)
        await studio.addFiles([fixture])
        try check(studio.draft.assets == original, "Overflow file import changed the draft")
        studio.draft.assets.append(original[0])
        var rejected = false
        do { _ = try studio.draft.request(output: output) } catch { rejected = true }
        try check(rejected, "Eleven-reference request was accepted")
        studio.draft.assets = original
        studio.move(original[9].id, offset: -1)
        try check(studio.draft.assets[8].id == original[9].id, "Tenth reference cannot be reordered")
        studio.undoAssetChange()
        try check(studio.draft.assets == original, "Reference reorder undo failed")
        studio.save()
        let restored = StudioState(directory: root.appendingPathComponent("state"))
        try check(restored.draft.assets == original, "Ten references were not persisted")

        studio.draft.assets = Array(original.prefix(9))
        let board = NSPasteboard.withUniqueName()
        defer { board.releaseGlobally() }
        board.setData(data, forType: .png)
        await studio.pasteImage(from: board)
        try check(studio.draft.assets.count == 10, "Pasting the tenth reference failed")
        let pasted = studio.draft.assets
        await studio.pasteImage(from: board)
        try check(studio.draft.assets == pasted, "Overflow paste changed the draft")

        studio.draft.assets = []
        let providers = (0..<10).map { _ in NSItemProvider(item: data as NSData, typeIdentifier: UTType.png.identifier) }
        await studio.importProviders(providers)
        try check(studio.draft.assets.count == 10, "Ten-image provider import failed")
        let dropped = studio.draft.assets
        await studio.importProviders([providers[0]])
        try check(studio.draft.assets == dropped, "Overflow provider import changed the draft")

        studio.draft.assets = []
        let before = studio.draft.prompt
        studio.applyQwen21Example(.maskEdit)
        try check(studio.draft.prompt == before, "Missing mask references changed the prompt")
        studio.draft.assets = Array(original.prefix(2))
        let dot = Qwen21AnnotationStroke(tool: .brush, points: [CGPoint(x: 0.75, y: 0.25)], width: 0.1)
        let annotatedData = try Qwen21AnnotationRenderer.render(source: fixture, strokes: [dot])
        let annotated = NSBitmapImageRep(data: annotatedData)!
        func rgba(_ image: NSBitmapImageRep, _ x: Int, _ y: Int) -> NSColor {
            image.colorAt(x: x, y: y)!.usingColorSpace(.sRGB)!
        }
        // A 3.2-pixel round brush is antialiased; test red dominance/location,
        // not exact byte equality at a subpixel curved boundary.
        try check(rgba(annotated, 48, 8).redComponent > 0.95 && rgba(annotated, 48, 8).greenComponent < 0.2,
                  "Annotation geometry \(annotated.pixelsWide)x\(annotated.pixelsHigh): top \(rgba(annotated, 48, 8)), bottom \(rgba(annotated, 48, 24))")
        try check(rgba(annotated, 48, 24).greenComponent > 0.95, "Annotation appeared in the wrong vertical location")
        try check(rgba(annotated, 8, 8).redComponent < 0.05 && rgba(annotated, 0, 0).alphaComponent < 0.05,
                  "Annotation renderer changed source orientation or transparency")
        let ellipse = Qwen21AnnotationStroke(tool: .ellipse,
            points: [CGPoint(x: 0.25, y: 0.25), CGPoint(x: 0.75, y: 0.75)], width: 0.1)
        let circled = NSBitmapImageRep(data: try Qwen21AnnotationRenderer.render(source: fixture, strokes: [ellipse]))!
        try check(rgba(circled, 32, 8).greenComponent < 0.2 && rgba(circled, 32, 16).greenComponent > 0.95,
                  "Ellipse is missing or filled instead of outlined")
        let rotated = root.appendingPathComponent("rotated.tiff")
        let destination = CGImageDestinationCreateWithURL(rotated as CFURL, UTType.tiff.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(destination, bitmap.cgImage!, [kCGImagePropertyOrientation: 6] as CFDictionary)
        try check(CGImageDestinationFinalize(destination), "Cannot save EXIF orientation fixture")
        let oriented = NSBitmapImageRep(data: try Qwen21AnnotationRenderer.render(source: rotated, strokes: [dot]))!
        try check(oriented.pixelsWide == 32 && oriented.pixelsHigh == 64, "Annotation lost EXIF orientation")
        let maskData = try Qwen21AnnotationRenderer.render(source: fixture, strokes: [ellipse], output: .separateMask)
        let mask = NSBitmapImageRep(data: maskData)!
        try check(rgba(mask, 32, 16).redComponent > 0.99 && rgba(mask, 32, 16).blueComponent > 0.99,
                  "Mask ellipse must be filled white, not outlined or colored")
        try check(rgba(mask, 0, 0).redComponent < 0.01 && rgba(mask, 0, 0).alphaComponent > 0.99,
                  "Mask must have opaque black background even over transparent source pixels")
        let brushMask = NSBitmapImageRep(data: try Qwen21AnnotationRenderer.render(source: fixture, strokes: [dot], output: .separateMask))!
        try check(rgba(brushMask, 48, 8).redComponent > 0.8 && rgba(brushMask, 48, 24).redComponent < 0.01,
                  "Mask brush coordinate or white ink incorrect")
        let orientedMask = NSBitmapImageRep(data: try Qwen21AnnotationRenderer.render(source: rotated, strokes: [dot], output: .separateMask))!
        try check(orientedMask.pixelsWide == 32 && orientedMask.pixelsHigh == 64, "Mask lost EXIF orientation")
        for invalid in [[], [Qwen21AnnotationStroke(tool: .ellipse, points: [.zero])],
                        [Qwen21AnnotationStroke(tool: .brush, points: [CGPoint(x: -1, y: 0)])]] as [[Qwen21AnnotationStroke]] {
            var rejected = false
            do { _ = try Qwen21AnnotationRenderer.render(source: fixture, strokes: invalid) } catch { rejected = true }
            try check(rejected, "Invalid annotation was accepted")
        }
        let annotatedOK = await studio.annotateQwen21Asset(original[0].id, strokes: [ellipse])
        try check(annotatedOK && studio.draft.assets.count == 2 && studio.draft.assets[0].path != original[0].path,
                  "Annotation did not replace its reference binding with a new copy")
        try check(try Data(contentsOf: fixture) == data, "Annotation overwrote the original file")
        try check(studio.draft.assets[1] == original[1], "Annotation reordered other references")
        studio.undoAssetChange()
        try check(studio.draft.assets == Array(original.prefix(2)), "Annotation binding undo failed")
        let maskPrompt = studio.draft.prompt
        let maskOK = await studio.annotateQwen21Asset(original[0].id, strokes: [ellipse], output: .separateMask)
        try check(maskOK && studio.draft.assets.count == 3, "Separate mask was not appended")
        try check(Array(studio.draft.assets.prefix(2)) == Array(original.prefix(2)) && studio.draft.prompt == maskPrompt,
                  "Separate mask changed existing image indices or prompt")
        try check(studio.message?.contains("<image3>") == true && studio.message?.contains("<image1>") == true,
                  "Mask did not explain source/mask image indices")
        let maskRequest = try studio.draft.request(output: output)
        try check(maskRequest.inputs?.map(\.path) == studio.draft.assets.map(\.path), "Mask absent from native request")
        _ = try NativeEngine.plan(maskRequest)
        try check(try Data(contentsOf: URL(fileURLWithPath: studio.draft.assets[2].path)) == maskData,
                  "Importer changed mask pixels")
        studio.undoAssetChange()
        try check(studio.draft.assets == Array(original.prefix(2)), "Separate mask undo failed")
        studio.draft.assets = original
        let overflowMask = await studio.annotateQwen21Asset(original[0].id, strokes: [ellipse], output: .separateMask)
        try check(!overflowMask && studio.draft.assets == original, "Mask bypassed ten-reference limit")
        studio.draft.assets = Array(original.prefix(2))
        for example in Qwen21PromptExample.allCases {
            studio.applyQwen21Example(example)
            let r = try studio.draft.request(output: output)
            try check(r.prompt == example.prompt && r.execution == "gpu" && r.steps == 40 &&
                      r.width == 512 && r.height == 512,
                      "Example request did not use its visible prompt/GPU/steps")
            try check(r.operation == (example.referenceCount == 0 ? "image.generate" : "image.edit"),
                      "Example selected the wrong operation")
            if example.referenceCount == 0 {
                try check(r.inputs?.isEmpty != false, "Transparent text-to-image forwarded stored references")
            } else {
                try check(r.inputs?.map(\.path) == Array(original.prefix(2)).map(\.path), "Example reordered reference/mask")
            }
            _ = try NativeEngine.plan(r)
        }
        studio.selectModel("flux2-klein-4b")
        try check(studio.imageImportLimit == 8, "Qwen21 change altered existing eight-image models")
        studio.draft.assets = Array(original.prefix(8))
        await studio.addFiles([fixture])
        try check(studio.draft.assets.count == 8, "Existing model overflow behavior changed")
        print("PASS Qwen21 ten-reference import/request contracts, annotation/mask rendering/orientation/alpha/copy/order/undo/limits, prompt examples (no inference quality)")
    }

    @MainActor static func verifyDiTCacheAndOrdinaryLoRA(root: URL, fixture: URL, assets: [StudioAsset]) throws {
        func check(_ ok: @autoclosure () throws -> Bool, _ message: String) throws {
            if try !ok() { throw NativeFailure(message: message) }
        }
        func rejects(_ draft: StudioDraft, _ message: String) throws {
            do { _ = try draft.request(output: root.appendingPathComponent("unused-cache.png")) }
            catch { return }
            throw NativeFailure(message: message)
        }
        let stateRoot = root.appendingPathComponent("dit-cache-state")
        let studio = StudioState(directory: stateRoot)
        studio.selectModel("qwen-image-2.1")
        studio.draft.modelPaths[studio.draft.modelID] = root.path
        studio.draft.prompt = "A ceramic teapot."
        studio.draft.steps = 25
        let base = studio.draft, output = root.appendingPathComponent("unused-cache.png")
        try check(base.qwen21DiTCache == "off" && base.qwen21DiTCacheUnavailableReason == nil, "Cache default or base capability changed")
        for mode in Qwen21DiTCacheMode.allCases {
            var draft = base; draft.qwen21DiTCache = mode.rawValue
            let request = try draft.request(output: output)
            let data = try JSONEncoder().encode(request)
            let json = try JSONSerialization.jsonObject(with: data) as! [String: Any]
            try check(json["qwen21_dit_cache"] as? String == mode.rawValue, "Legacy request dropped selected cache mode")
            let decoded = try JSONDecoder().decode(NativeRequest.self, from: data)
            try check(decoded.qwen21_dit_cache == mode.rawValue, "Request cache roundtrip failed")
            try check((request.allow_approximation == true) == (mode != .off), "Approximation opt-in differs from cache selection")
            let v2 = NativeRequestV2(legacy: request)
            let v2JSON = try JSONSerialization.jsonObject(with: JSONEncoder().encode(v2)) as! [String: Any]
            try check((v2JSON["execution"] as? [String: Any])?["qwen21_dit_cache"] as? String == mode.rawValue,
                      "V2 execution dropped cache mode")
            for planData in [try NativeEngine.plan(request), try NativeEngine.plan(v2)] {
                let plan = try JSONSerialization.jsonObject(with: planData) as! [String: Any]
                try check(plan["qwen21_dit_cache"] as? String == mode.rawValue, "Native plan lost explicit DiT cache mode")
            }
            let restored = try JSONDecoder().decode(StudioDraft.self, from: JSONEncoder().encode(draft))
            try check(restored.qwen21DiTCache == mode.rawValue && restored.steps == 25, "Draft roundtrip lost mode or silently changed steps")
        }
        var cached = base; cached.qwen21DiTCache = "balanced"
        for count in 1...3 {
            var edit = cached; edit.operation = "image.edit"; edit.assets = Array(assets.prefix(count))
            try check(try edit.request(output: output).inputs?.map(\.path) == edit.assets.map(\.path), "Cached editing changed ordered references")
        }
        let invalid: [(String, (inout StudioDraft) -> Void)] = [
            ("low steps", { $0.steps = 19 }), ("high steps", { $0.steps = 41 }),
            ("canvas", { $0.width = 1024 }),
            ("ANE", { $0.acceleration = StudioAcceleration(policy: "gpu_ane") }),
            ("profile", { $0.profilePath = "/tmp/profile.json" }),
            ("PE", { $0.promptEnhance = true }), ("upscale operation", { $0.operation = "image.upscale" }),
            ("references", { $0.operation = "image.edit"; $0.assets = Array(assets.prefix(4)) })
        ]
        for (name, mutate) in invalid {
            var draft = cached; mutate(&draft)
            try check(draft.qwen21DiTCacheUnavailableReason != nil, "Unavailable cache capability not reported: \(name)")
            try rejects(draft, "Invalid cache request accepted: \(name)")
        }
        var followedByUpscale = cached; followedByUpscale.upscaleAfterGeneration = true
        try check(followedByUpscale.qwen21DiTCacheUnavailableReason == nil, "Sequential post-generation upscale incorrectly disables DiT cache")
        let upscaleGeneration = try followedByUpscale.request(output: output)
        try check(upscaleGeneration.operation == "image.generate" && upscaleGeneration.qwen21_dit_cache == "balanced" &&
                  upscaleGeneration.width == 512 && upscaleGeneration.height == 512,
                  "Post-generation upscale changed the preceding Qwen request or dropped its cache mode")
        var unknown = base; unknown.qwen21DiTCache = "future-mode"
        try rejects(unknown, "Unknown cache mode silently normalized")
        var legacyFields = try JSONSerialization.jsonObject(with: JSONEncoder().encode(cached)) as! [String: Any]
        legacyFields.removeValue(forKey: "qwen21DiTCache")
        let legacyDraft = try JSONDecoder().decode(StudioDraft.self, from: JSONSerialization.data(withJSONObject: legacyFields))
        try check(legacyDraft.qwen21DiTCache == "off" && legacyDraft.steps == 25, "Old draft enabled approximation or lost its schedule")

        let ordinary = root.appendingPathComponent("ordinary-style-lora.safetensors")
        try Data([0]).write(to: ordinary)
        studio.draft = cached; studio.addLoRA(ordinary.path)
        try check(studio.draft.qwen21TurboLoRA == nil && studio.draft.steps == 25 && studio.draft.qwen21DiTCache == "balanced" &&
                  studio.draft.loras[0].strength == 1, "Ordinary LoRA was converted into Turbo or lost explicit cache selection")
        try check(studio.imageImportLimit == 3, "Ordinary LoRA exposes more references than its request contract")
        for steps in [20, 25, 40] {
            for strength in [-8.0, 1.0, 8.0] {
                var draft = studio.draft; draft.steps = steps; draft.loras[0].strength = strength
                let request = try draft.request(output: output)
                try check(request.steps == steps && request.loras?.first?.strength == strength && request.lora_strategy == "inference_time",
                          "Ordinary LoRA schedule/strength/strategy lost")
                _ = try NativeEngine.plan(request)
            }
        }
        var invalidLoRA = studio.draft; invalidLoRA.steps = 6; invalidLoRA.qwen21DiTCache = "off"
        try rejects(invalidLoRA, "Ordinary LoRA accepted a Turbo six-step schedule")
        invalidLoRA = studio.draft; invalidLoRA.loras[0].strength = 8.01
        try rejects(invalidLoRA, "LoRA strength exceeds native contract")
        invalidLoRA = studio.draft; invalidLoRA.loras.append(StudioLoRA(path: ordinary.path))
        try check(invalidLoRA.qwen21DiTCacheUnavailableReason != nil, "Cache picker remains available for multiple adapters")
        try rejects(invalidLoRA, "Multiple ordinary adapters accepted")
        invalidLoRA = studio.draft; invalidLoRA.loras[0].role = "text_encoder"
        try check(invalidLoRA.qwen21DiTCacheUnavailableReason != nil, "Cache picker accepts unsupported LoRA role")
        try rejects(invalidLoRA, "Ordinary Qwen LoRA accepted text-encoder role")
        invalidLoRA = studio.draft; invalidLoRA.loraStrategy = "in_memory_merge"
        try check(invalidLoRA.qwen21DiTCacheUnavailableReason != nil, "Cache picker accepts unsupported merge strategy")
        try rejects(invalidLoRA, "Ordinary Qwen LoRA accepted merge strategy")
        for rank in [128, 256] {
            let file = root.appendingPathComponent("Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r\(rank).safetensors")
            try Data([0]).write(to: file)
            var turbo = cached; turbo.steps = 6; turbo.loras = [StudioLoRA(path: file.path)]
            try check(turbo.qwen21TurboLoRA != nil && turbo.qwen21DiTCacheUnavailableReason != nil, "Known Viggle not distinguished from ordinary LoRA")
            try rejects(turbo, "Viggle accepted DiT cache")
            turbo.qwen21DiTCache = "off"
            try check(try turbo.request(output: output).steps == 6, "Existing GPU Turbo contract changed")
            turbo.loras.append(StudioLoRA(path: ordinary.path))
            try rejects(turbo, "Viggle mixed with ordinary LoRA")
        }
        studio.save()
        let reloaded = StudioState(directory: stateRoot)
        try check(reloaded.draft.qwen21DiTCache == "balanced", "Persisted cache mode was not loaded")
        let configuration = root.appendingPathComponent("cache-configuration.json")
        try JSONEncoder().encode(studio.draft).write(to: configuration)
        studio.draft.qwen21DiTCache = "off"
        try studio.importConfiguration(from: configuration)
        try check(studio.draft.qwen21DiTCache == "balanced" && studio.draft.steps == 25, "Configuration import lost explicit cache mode or schedule")
        let request = try studio.draft.request(output: fixture)
        let job = NativeJob(id: UUID(), createdAt: Date(), request: request, state: "succeeded", phase: "complete",
                            completed: 25, total: 25, elapsed: 1, modelPath: root.path)
        let savedJob = try JSONDecoder().decode(NativeJob.self, from: JSONEncoder().encode(job))
        studio.selectModel("flux2-klein-4b")
        try check(studio.draft.qwen21DiTCache == "off", "Changing models retained Qwen cache mode")
        studio.draft.modelPaths[studio.draft.modelID] = root.path
        let fluxRequest = try studio.draft.request(output: output)
        let fluxFields = try JSONSerialization.jsonObject(with: JSONEncoder().encode(fluxRequest)) as! [String: Any]
        try check(fluxFields["qwen21_dit_cache"] == nil, "Unrelated model serialized Qwen-specific cache field")
        studio.reuse(savedJob)
        try check(studio.draft.qwen21DiTCache == "balanced" && studio.draft.steps == 25 && studio.draft.qwen21TurboLoRA == nil,
                  "History reuse lost cache mode or converted ordinary LoRA to Turbo")
        var oldRequestFields = try JSONSerialization.jsonObject(with: JSONEncoder().encode(request)) as! [String: Any]
        oldRequestFields.removeValue(forKey: "qwen21_dit_cache")
        let oldRequest = try JSONDecoder().decode(NativeRequest.self, from: JSONSerialization.data(withJSONObject: oldRequestFields))
        let oldJob = NativeJob(id: UUID(), createdAt: Date(), request: oldRequest, state: "succeeded", phase: "complete",
                               completed: 25, total: 25, elapsed: 1, modelPath: root.path)
        studio.reuse(oldJob)
        try check(studio.draft.qwen21DiTCache == "off", "Old history reused stale cache approximation")
        print("PASS Qwen DiT mode serialization/persistence/history/capabilities and ordinary-vs-Viggle LoRA (CPU only)")
    }

    @MainActor static func verifyTurboSharedReferenceLoading(root: URL, asset: StudioAsset) throws {
        let installation = root.appendingPathComponent("shared-reference-turbo")
        for path in ["diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
                     "text_encoders/qwen3vl_8b_int8_convrot.safetensors"] {
            let target = installation.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data([0]).write(to: target)
        }
        let state = root.appendingPathComponent("shared-reference-state")
        let studio = StudioState(directory: state)
        studio.selectInstallation(modelID: Qwen21Installation.modelID, path: installation.path)
        studio.changeOperation("image.edit")
        studio.draft.prompt = "Change the background."
        studio.draft.assets = [asset]
        studio.setQwen21TurboEditResidency("streamed")
        let output = root.appendingPathComponent("shared-reference-unused.png")
        let streamed = try studio.draft.request(output: output)
        guard streamed.residency == "streamed", streamed.qwen21_reference_pixel_budget == 512 * 512,
              streamed.qwen21_reference_size == nil, streamed.allow_approximation == true else {
            throw NativeFailure(message: "Turbo streamed edit lost its shared reference budget")
        }
        try verifyM5TurboEdit(studio.draft, asset: asset, output: output)
        studio.changeOperation("image.generate")
        studio.changeOperation("image.edit")
        guard studio.draft.residency == "streamed", studio.draft.usesQwen21SharedReferenceBudget else {
            throw NativeFailure(message: "Switching operations lost the explicit Turbo edit route")
        }
        studio.save()
        let reopened = StudioState(directory: state)
        guard reopened.draft.residency == "streamed", reopened.draft.usesQwen21SharedReferenceBudget else {
            throw NativeFailure(message: "Restoring the draft lost the explicit Turbo edit route")
        }
        studio.draft.width = 640; studio.draft.height = 640
        do {
            _ = try studio.draft.request(output: output)
            throw NativeFailure(message: "Streamed edit accepted a canvas above its limit")
        } catch let error as NativeFailure {
            guard error.message.contains("393216") else { throw error }
        }
        studio.setQwen21TurboEditResidency("component_staged")
        let staged = try studio.draft.request(output: output)
        guard staged.residency == "component_staged", staged.qwen21_reference_pixel_budget == 512 * 512 else {
            throw NativeFailure(message: "Staged edit lost its larger shared-budget canvas")
        }
        studio.setQwen21TurboEditResidency("resident")
        let resident = try studio.draft.request(output: output)
        guard resident.residency == "resident", resident.qwen21_reference_pixel_budget == nil,
              resident.qwen21_reference_size == 1024 else {
            throw NativeFailure(message: "Resident edit kept a shared reference budget it cannot execute")
        }
        let history = NativeJob(id: UUID(), createdAt: Date(), request: streamed,
            state: "failed", phase: "complete", completed: 0, total: 8, elapsed: 0, modelPath: installation.path)
        guard studio.reuse(history), studio.draft.residency == "streamed", studio.draft.usesQwen21SharedReferenceBudget else {
            throw NativeFailure(message: "History reuse lost the executed Turbo streamed edit settings")
        }
    }

    @MainActor static func verifyM5TurboEdit(_ source: StudioDraft, asset: StudioAsset, output: URL) throws {
        let m5 = #"{"gpu":"Apple M5","physical_memory_bytes":17179869184}"#
        let tiny = output.deletingLastPathComponent().appendingPathComponent("taeqi2_1.safetensors")
        try Data([0]).write(to: tiny)
        var edit = source
        edit.width = 1024; edit.height = 1024
        edit.residency = "component_staged"
        edit.qwen21ReferencePixelBudget = nil
        edit.tinyVAEPaths["taeqi2_1"] = tiny.path
        edit.tinyVAEDecoder = "tiny"; edit.tinyPreview = false
        func unchanged(_ change: (inout StudioDraft) -> Void, system: String = m5) throws {
            var other = edit
            change(&other)
            let resolved = other.resolvingQwen21Edit(systemJSON: system)
            guard resolved.residency == other.residency,
                  resolved.qwen21ReferencePixelBudget == other.qwen21ReferencePixelBudget else {
                throw NativeFailure(message: "M5 Turbo fallback changed an ineligible edit")
            }
        }
        for system in ["{}", #"{"gpu":"Apple M5 Pro","physical_memory_bytes":17179869184}"#,
                       #"{"gpu":"Apple M5","physical_memory_bytes":25769803776}"#] {
            try unchanged({ _ in }, system: system)
        }
        try unchanged { $0.width = 768 }
        try unchanged { $0.height = 768 }
        try unchanged { $0.residency = "resident" }
        try unchanged { $0.assets = [] }
        try unchanged { $0.assets = Array(repeating: asset, count: 4) }
        try unchanged { $0.tinyPreview = true }
        try unchanged { $0.tinyVAEDecoder = "original" }
        try unchanged { $0.tinyVAEPaths["taeqi2_1"] = output.path }
        try unchanged { $0.qwen21WeightCacheBudget = "custom"; $0.qwen21WeightCacheCustomMiB = 1024 }
        try unchanged { $0.loras = [StudioLoRA(path: "style.safetensors")] }
        try unchanged { $0.acceleration = StudioAcceleration(policy: "gpu_ane") }
        guard #available(macOS 26.4, *) else {
            try unchanged { _ in }
            return
        }
        let adapterURL = output.deletingLastPathComponent().appendingPathComponent(PoseStudioAssets.Asset.adapter.filename)
        try Data([0]).write(to: adapterURL)
        let pose = StudioLoRA(path: adapterURL.path, strength: 0.75)
        try unchanged { $0.loras = [pose, pose] }
        try unchanged { $0.loras = [pose]; $0.assets = [asset, asset] }
        try unchanged { $0.loras = [pose]; $0.loraStrategy = "merge" }
        try unchanged { $0.loras = [pose]; $0.loras[0].role = "text_encoder" }
        try unchanged { $0.loras = [pose]; $0.acceleration = StudioAcceleration(policy: "gpu_ane") }
        var adapted = edit
        adapted.assets = [asset]
        adapted.loras = [pose, StudioLoRA(path: "disabled.safetensors", enabled: false)]
        let streamed = adapted.resolvingQwen21Edit(systemJSON: m5)
        let adaptedRequest = try streamed.request(output: output, systemJSON: m5)
        guard adapted.residency == "component_staged", adaptedRequest.residency == "streamed",
              adaptedRequest.execution == "gpu", adaptedRequest.lora_strategy == "inference_time",
              adaptedRequest.steps == 8, adaptedRequest.loras?.count == 1,
              adaptedRequest.loras?.first?.path == pose.path, adaptedRequest.loras?.first?.strength == pose.strength,
              !streamed.allowsQwen21SharedCanvas(width: 512, height: 512, systemJSON: m5) else {
            throw NativeFailure(message: "M5 Turbo edit did not preserve the single runtime adapter")
        }
        for count in 1...3 {
            edit.assets = Array(repeating: asset, count: count)
            let resolved = edit.resolvingQwen21Edit(systemJSON: m5)
            let request = try resolved.request(output: output, systemJSON: m5)
            guard edit.residency == "component_staged", edit.qwen21ReferencePixelBudget == nil,
                  request.residency == "streamed", request.qwen21_reference_pixel_budget == 512 * 512,
                  request.qwen21_reference_size == nil, request.inputs?.count == count,
                  request.width == 1024, request.height == 1024, request.steps == 8,
                  request.tiny_vae?.decoder == "tiny", request.tiny_vae?.preview == false,
                  request.tiny_vae?.encoder == "original", request.qwen21_stream_weight_budget_bytes == nil,
                  !resolved.allowsQwen21SharedCanvas(width: 1024, height: 768, systemJSON: m5) else {
                throw NativeFailure(message: "M5 Turbo edit failed to resolve the single qualified 1024 square")
            }
        }
        edit.qwen21ReferencePixelBudget = 256 * 256
        let smaller = edit.resolvingQwen21Edit(systemJSON: m5)
        guard smaller.residency == "streamed", smaller.qwen21ReferencePixelBudget == 256 * 256 else {
            throw NativeFailure(message: "M5 Turbo edit overwrote a smaller reference budget")
        }
        let bf16 = URL(fileURLWithPath: edit.modelPath).appendingPathComponent("text_encoders/qwen3vl_8b_bf16.safetensors")
        try Data([0]).write(to: bf16)
        defer { try? FileManager.default.removeItem(at: bf16) }
        try unchanged { _ in }
        print("PASS M5 16 GiB Turbo 1024 edit routing and exclusions (CPU only)")
    }

    @MainActor static func verifyTurboAndEditing(root: URL, fixture: URL, assets: [StudioAsset]) async throws {
        func check(_ condition: @autoclosure () throws -> Bool, _ reason: String) throws {
            if try !condition() { throw NativeFailure(message: reason) }
        }
        func rejects(_ work: () throws -> Void, _ reason: String) throws {
            do { try work() } catch { return }
            throw NativeFailure(message: reason)
        }
        let studio = StudioState(directory: root.appendingPathComponent("turbo-state"))
        studio.selectModel("qwen-image-2.1")
        studio.draft.modelPaths[studio.draft.modelID] = root.path
        studio.draft.assets = assets
        let output = root.appendingPathComponent("turbo-unused.png")
        for rank in [128, 256] {
            let adapter = root.appendingPathComponent("Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r\(rank).safetensors")
            // Plans verify the request contract only, never load these bytes.
            try Data([0]).write(to: adapter)
            studio.draft.loras = [StudioLoRA(path: adapter.path, strength: 0.5, role: "text_encoder")]
            studio.applyQwen21TurboPreset()
            try check(studio.draft.steps == 6 && studio.draft.width == 512 && studio.draft.height == 512 &&
                      studio.draft.loras[0].strength == 1 && studio.draft.loras[0].role == "transformer",
                      "Qwen six-step preset failed for rank \(rank)")
            studio.draft.operation = "image.generate"
            studio.draft.acceleration = StudioAcceleration(policy: "gpu_ane")
            let text = try studio.draft.request(output: output)
            try check(text.execution == "gpu" && text.ane_manifest == nil && text.profile == nil &&
                      text.allow_approximation == true && text.lora_strategy == "inference_time" && text.inputs?.isEmpty != false,
                      "Qwen Turbo request lost GPU/approximation/strategy or used stored inputs")
            _ = try NativeEngine.plan(text)
            studio.changeOperation("image.edit")
            for count in 1...3 {
                studio.draft.assets = Array(assets.prefix(count))
                let edit = try studio.draft.request(output: output)
                try check(edit.inputs?.map(\.path) == Array(assets.prefix(count)).map(\.path) &&
                          edit.inputs?.allSatisfy { $0.role == "reference" && $0.strength == nil } == true,
                          "Qwen Turbo lost ordered \(count)-reference editing inputs")
                _ = try NativeEngine.plan(edit)
            }
            studio.draft.assets = Array(assets.prefix(4))
            try rejects({ _ = try studio.draft.request(output: output) }, "Four-reference Turbo edit accepted")
            studio.draft.assets = Array(assets.prefix(3))
            studio.applyQwen21Example(.rgbaEdit)
            try check(try studio.draft.request(output: output).steps == 6,
                      "Applying a prompt example changed the active Turbo adapter to the base schedule")
            studio.draft.loras[0].strength = 0.8
            try rejects({ _ = try studio.draft.request(output: output) }, "Unsupported Turbo strength accepted")
            studio.applyQwen21TurboPreset()
            studio.draft.steps = 40
            try rejects({ _ = try studio.draft.request(output: output) }, "Base schedule accepted for Turbo LoRA")
            studio.applyQwen21TurboPreset()
            studio.draft.loras.append(StudioLoRA(path: adapter.path))
            try rejects({ _ = try studio.draft.request(output: output) }, "Multiple Turbo adapters accepted")
            studio.draft.loras.removeLast()
            let request = try studio.draft.request(output: output)
            let job = NativeJob(id: UUID(), createdAt: Date(), request: request, state: "succeeded", phase: "complete",
                                completed: 6, total: 6, elapsed: 1, modelPath: root.path)
            studio.draft.streaming.selection = .tier20
            studio.draft.ltxBackend = "cpp_mlx"; studio.draft.ltxAccelerationMode = "fast_approx"
            studio.reuse(job)
            let reused = try studio.draft.request(output: output)
            try check(studio.draft.streaming.selection == .off && studio.draft.ltxBackend == "auto" &&
                      studio.draft.ltxAccelerationMode == "quality" && reused.inputs?.map(\.path) == request.inputs?.map(\.path) &&
                      reused.loras?.map(\.path) == request.loras?.map(\.path),
                      "History reuse leaked streaming/LTX state or lost Qwen inputs/LoRA")
            try check(studio.draft.assets.allSatisfy { $0.width == 64 && $0.height == 32 },
                      "History reuse lost reference geometry needed for correctly aligned annotations")
            studio.draft.loras[0].enabled = false
            studio.draft.acceleration = StudioAcceleration(policy: "gpu")
            let disabled = try studio.draft.request(output: output)
            try check(disabled.loras == nil && disabled.allow_approximation != true && disabled.lora_strategy == "auto",
                      "Disabled Turbo LoRA still changed the request")
            studio.draft.loras = []
            _ = try studio.draft.request(output: output)
        }
        var historyRequest = try studio.draft.request(output: output)
        historyRequest.loras = [NativeLoRA(path: root.appendingPathComponent("Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r128.safetensors").path)]
        let historyJob = NativeJob(id: UUID(), createdAt: Date(), request: historyRequest, state: "succeeded", phase: "complete",
                                   completed: 6, total: 6, elapsed: 1, modelPath: root.path)
        studio.selectModel("flux2-klein-4b")
        let fluxLoRA = StudioLoRA(path: fixture.path, strength: 0.6, enabled: false)
        studio.draft.loras = [fluxLoRA]
        studio.reuse(historyJob)
        studio.selectModel("flux2-klein-4b")
        try check(studio.draft.loras == [fluxLoRA], "History reuse discarded the outgoing model's LoRA selection")
        studio.selectModel("qwen-image-2.1")
        try check(studio.draft.loras.map(\.path) == historyRequest.loras?.map(\.path),
                  "Switching models lost the adapter restored from history")
        let streamed = NativeJob(id: UUID(), createdAt: Date(), request: NativeRequest(prompt: "streaming history", output: output.path),
                                 state: "succeeded", phase: "complete", completed: 4, total: 4, elapsed: 1,
                                 publicStreamingTargetBytes: 16 << 30)
        studio.reuse(streamed)
        try check(studio.draft.streaming.selection == .tier16 && studio.draft.streaming.userSelected &&
                  studio.draft.streaming.status == "unknown" && studio.draft.streaming.requestDigest == nil,
                  "History did not restore streaming intent without reusing old authority")
        var ltxRequest = NativeRequest(prompt: "LTX history", output: output.path)
        ltxRequest.model = "ltx-2.5-distilled"; ltxRequest.operation = "video.generate"
        ltxRequest.steps = 11; ltxRequest.frames = 97; ltxRequest.fps = 24
        ltxRequest.ltx_backend = "c_metal"; ltxRequest.ltx_fast_av = false
        ltxRequest.ltx_sol_stage2 = true; ltxRequest.ltx_stage2_text_rows = 256
        let ltxJob = NativeJob(id: UUID(), createdAt: Date(), request: ltxRequest, state: "succeeded", phase: "complete",
                               completed: 11, total: 11, elapsed: 1)
        studio.reuse(ltxJob)
        try check(studio.draft.ltxBackend == "c_metal" && !studio.draft.ltxFastAV &&
                  studio.draft.ltxAccelerationMode == "fast_approx", "History did not restore LTX execution controls")
        studio.reuse(historyJob)
        try check(studio.draft.streaming.selection == .off && studio.draft.ltxAccelerationMode == "quality",
                  "Qwen history retained unrelated streaming/LTX execution controls")
        studio.draft.loras = []
        studio.draft.assets = assets
        studio.useOnlyAssetForEditing(assets[2].id)
        try check(studio.draft.modelID == "qwen-image-2.1" && studio.draft.operation == "image.edit" &&
                  studio.draft.assets == [assets[2]], "Selecting one Qwen image switched to another model")
        studio.undoAssetChange()
        try check(studio.draft.assets == assets, "Selecting one Qwen image cannot restore references")
        var resultRequest = try studio.draft.request(output: fixture)
        resultRequest.operation = "image.generate"; resultRequest.inputs = []
        let result = NativeJob(id: UUID(), createdAt: Date(), request: resultRequest, state: "succeeded", phase: "complete",
                               completed: 6, total: 6, elapsed: 1, modelPath: root.path)
        let imported = await studio.editResult(result)
        try check(imported && studio.draft.modelID == "qwen-image-2.1" && studio.draft.operation == "image.edit" &&
                  studio.draft.assets.count == 1 && studio.draft.assets[0].path != fixture.path,
                  "Edit result failed with a full input tray or switched Qwen to FLUX")
        try check(try Data(contentsOf: URL(fileURLWithPath: studio.draft.assets[0].path)) == Data(contentsOf: fixture),
                  "Edit result changed source image bytes")
        studio.undoAssetChange()
        try check(studio.draft.assets == assets, "Edit result cannot restore old references")
        var missingRequest = resultRequest; missingRequest.output = root.appendingPathComponent("missing-result.png").path
        let missing = NativeJob(id: UUID(), createdAt: Date(), request: missingRequest, state: "succeeded", phase: "complete",
                                completed: 6, total: 6, elapsed: 1)
        let rejectedMissing = await studio.editResult(missing)
        try check(!rejectedMissing && studio.draft.assets == assets, "Missing result changed the editing draft")
    }
}
