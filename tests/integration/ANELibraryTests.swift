import Foundation

@main struct ANELibraryTests {
    @MainActor static func main() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("tc-ane-library-\(UUID())").resolvingSymlinksInPath()
        defer { try? fm.removeItem(at: root) }
        let previous = getenv("TURBOCIDER_MODEL_LIBRARY").map { String(cString: $0) }
        setenv("TURBOCIDER_MODEL_LIBRARY", root.appendingPathComponent("library").path, 1)
        defer { if let previous { setenv("TURBOCIDER_MODEL_LIBRARY", previous, 1) } else { unsetenv("TURBOCIDER_MODEL_LIBRARY") } }
        func check(_ value: Bool, _ message: String) throws { if !value { throw NativeFailure(message: message) } }
        func rejects(_ work: () throws -> Void) throws {
            do { try work() } catch { return }
            throw NativeFailure(message: "Expected invalid ANE registration to fail")
        }
        let model = root.appendingPathComponent("model")
        let checkpoint = model.appendingPathComponent("split_files/diffusion_models/z_image_turbo_bf16.safetensors")
        try fm.createDirectory(at: checkpoint.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(repeating: 0, count: 16).write(to: checkpoint)
        let directory = root.appendingPathComponent("external-partitions")
        var artifacts: [String: [String: String]] = [:]
        for i in 0..<32 {
            let name = "block\(i).mlpackage"
            try fm.createDirectory(at: directory.appendingPathComponent(name), withIntermediateDirectories: true)
            artifacts[String(i)] = ["int8_pc": name]
        }
        let manifest = directory.appendingPathComponent("manifest.json")
        var raw: [String: Any] = ["schema_version": 2,
            "shape": ["K": 3840, "N": 3840, "input_mode": "enumerated", "buckets": [1056,1088,1536]],
            "source": ["checkpoint": checkpoint.path, "checkpoint_bytes": 16], "artifacts": artifacts]
        func write() throws { try JSONSerialization.data(withJSONObject: raw).write(to: manifest) }
        try write()
        let store = try LibraryStore()
        let item = try store.registerANE(modelID: "z-image-turbo", manifest: manifest)
        let alias = root.appendingPathComponent("alias.json")
        try fm.createSymbolicLink(at: alias, withDestinationURL: manifest)
        try check(try store.registerANE(modelID: "auto", manifest: alias).id == item.id, "Manifest alias was duplicated")
        let match = AccelerationDiscovery.find(modelPath: model.path, minimumRows: 1088, modelID: "z-image-turbo", requireCompiled: false)
        try check(match?.manifest == manifest.path && match?.rows == 1088, "Registered variable source was not discovered without draft paths")
        try verifyDamagedSettings(root: root, library: store.root, model: model, manifest: manifest)
        try check(AccelerationDiscovery.find(modelPath: model.path, minimumRows: 1568, modelID: "z-image-turbo", requireCompiled: false) == nil, "Capacity overflow accepted")
        try check(AccelerationDiscovery.find(modelPath: model.path, minimumRows: 1088, modelID: "z-image-turbo", loras: [StudioLoRA(path: "/missing.safetensors")], requireCompiled: false) == nil, "Base source accepted active LoRA")
        let int8 = checkpoint.deletingLastPathComponent().appendingPathComponent("z_image_turbo_int8_convrot.safetensors")
        try Data(repeating: 1, count: 16).write(to: int8)
        raw["source"] = ["checkpoint": int8.path, "checkpoint_bytes": 16]
        try write()
        try check(AccelerationDiscovery.find(modelPath: model.path, minimumRows: 1088, modelID: "z-image-turbo", requireCompiled: false) == nil, "INT8 partition matched while the engine selects BF16")
        let savedBF16 = root.appendingPathComponent("saved-bf16.safetensors")
        try fm.moveItem(at: checkpoint, to: savedBF16)
        let int8Match = AccelerationDiscovery.find(modelPath: model.path, minimumRows: 1088, modelID: "z-image-turbo", requireCompiled: false)
        try check(int8Match?.manifest == manifest.path && int8Match?.rows == 1088, "INT8 ConvRot partition was not discovered")
        raw["source"] = ["checkpoint": savedBF16.path, "checkpoint_bytes": 16]
        try write()
        try check(AccelerationDiscovery.find(modelPath: model.path, minimumRows: 1088, modelID: "z-image-turbo", requireCompiled: false) == nil, "BF16 partition matched an INT8 installation of the same size")
        try fm.moveItem(at: savedBF16, to: checkpoint)
        raw["source"] = ["checkpoint": checkpoint.path, "checkpoint_bytes": 16]
        try write()
        try rejects { _ = try store.registerANE(modelID: "flux2-klein-4b", manifest: manifest) }
        raw["shape"] = ["K":3840,"N":3840,"input_mode":"fixed","buckets":[1056,1088]]
        try write(); try rejects { _ = try store.registerANE(modelID: "z-image-turbo", manifest: manifest) }
        raw["shape"] = ["K":3840,"N":3840,"input_mode":"range","buckets":[1056,1088,1536]]
        try write(); let refreshed = try store.registerANE(modelID: "z-image-turbo", manifest: manifest)
        try check(refreshed.id == item.id && refreshed.inputMode == "range", "Re-registration did not refresh metadata")
        let config = root.appendingPathComponent("configuration.json")
        try JSONSerialization.data(withJSONObject: ["modelPaths": [:], "anePartitions": [["modelID": "z-image-turbo", "path": manifest.path]]]).write(to: config)
        _ = try await LibraryTool.run(["import", config.path, "--root", store.root.path])
        try check(try store.read().anePartitions?.count == 1, "Configuration import duplicated partition")
        try fm.removeItem(at: directory.appendingPathComponent("block0.mlpackage"))
        try check(AccelerationDiscovery.find(modelPath: model.path, minimumRows: 1088, modelID: "z-image-turbo", requireCompiled: false) == nil, "Stale registry bypassed artifact checks")
        try rejects { _ = try store.registerANE(modelID: "z-image-turbo", manifest: manifest) }
        try store.unregisterANE(id: item.id)
        try check(fm.fileExists(atPath: manifest.path) && fm.fileExists(atPath: checkpoint.path), "Unregister removed external files")
        try check(try store.read().anePartitions?.isEmpty == true, "Registration was not removed")
        try fm.createDirectory(at: directory.appendingPathComponent("block0.mlpackage"), withIntermediateDirectories: true)
        raw["shape"] = ["K":4096,"N":4096,"mlp_width":12288,"buckets":[1024]]
        raw["source"] = ["checkpoint": checkpoint.path,"checkpoint_bytes":16,"blocks":Array(0..<32)]
        raw["export_identity"] = ["owner":"turbocider.qwen21.dit.coreml.v1","tensor_layout":"qwen21"]
        try write()
        let qwen = try store.registerANE(modelID: "qwen-image-2.1", manifest: manifest)
        try check(qwen.partitionCount == 32 && qwen.modelID == "qwen-image-2.1",
                  "Qwen W8A8 partition cannot be selected in the App")
        try check(try store.registerANE(modelID: "auto", manifest: manifest).id == qwen.id,
                  "Qwen partition auto identification failed")
        try rejects { _ = try store.registerANE(modelID: "z-image-turbo", manifest: manifest) }
        raw["export_identity"] = ["owner":"unrelated-model","tensor_layout":"qwen21"]
        try write(); try rejects { _ = try store.registerANE(modelID: "qwen-image-2.1", manifest: manifest) }
        raw["export_identity"] = ["owner":"turbocider.qwen21.dit.coreml.v1","tensor_layout":"qwen21"]
        raw["source"] = ["checkpoint":checkpoint.path,"checkpoint_bytes":16,"blocks":Array(0..<31)]
        try write(); try rejects { _ = try store.registerANE(modelID: "qwen-image-2.1", manifest: manifest) }
        try testManifestPresets(root: root, model: model, checkpoint: checkpoint, store: store)
        print("PASS: ANE registration, alias deduplication, model/LoRA/capacity matching, dynamic source discovery, refresh, import, stale-artifact checks and non-destructive removal")
    }

    private static func verifyDamagedSettings(root: URL, library: URL, model: URL, manifest: URL) throws {
        let fm = FileManager.default
        guard let home = ProcessInfo.processInfo.environment["TURBOCIDER_TEST_LIBRARY_HOME"] else { return }
        let fallback = LibrarySettings.defaultModelRoot.resolvingSymlinksInPath()
        let expected = URL(fileURLWithPath: home).appendingPathComponent("Library/Application Support/TurboCider/Models").resolvingSymlinksInPath()
        guard fallback.path == expected.path, !fm.fileExists(atPath: fallback.path) else {
            throw NativeFailure(message: "ANE registry fixture needs an empty isolated application support directory")
        }
        let store = try LibraryStore(root: fallback)
        let item = try store.registerANE(modelID: "z-image-turbo", manifest: manifest)
        let indexFile = store.root.appendingPathComponent("library.json")
        let indexBytes = try Data(contentsOf: indexFile)
        defer { try? fm.removeItem(at: fallback) }

        let settings = root.appendingPathComponent("damaged-library-settings.json")
        let previous = getenv("TURBOCIDER_LIBRARY_SETTINGS").map { String(cString: $0) }
        setenv("TURBOCIDER_LIBRARY_SETTINGS", settings.path, 1)
        unsetenv("TURBOCIDER_MODEL_LIBRARY")
        defer {
            if let previous { setenv("TURBOCIDER_LIBRARY_SETTINGS", previous, 1) } else { unsetenv("TURBOCIDER_LIBRARY_SETTINGS") }
            setenv("TURBOCIDER_MODEL_LIBRARY", library.path, 1)
        }
        func find(preferred: String = "") -> AccelerationDiscovery.Match? {
            AccelerationDiscovery.find(modelPath: model.path, preferred: preferred, cache: root.appendingPathComponent("empty-cache"),
                                       minimumRows: 1088, modelID: item.modelID, requireCompiled: false)
        }
        guard find()?.manifest == manifest.path else {
            throw NativeFailure(message: "The default library fixture was not discovered with no saved settings")
        }
        let broken = Data("{broken".utf8)
        try broken.write(to: settings)
        guard find() == nil else {
            throw NativeFailure(message: "ANE discovery silently selected a partition from the default registry after saved model library settings were damaged")
        }
        guard find(preferred: manifest.path)?.manifest == manifest.path,
              try Data(contentsOf: settings) == broken, try Data(contentsOf: indexFile) == indexBytes else {
            throw NativeFailure(message: "Damaged settings blocked an explicit ANE manifest or changed saved metadata")
        }
        try LibrarySettings.configure(library)
        guard find()?.manifest == manifest.path else {
            throw NativeFailure(message: "ANE registry discovery did not recover after library reconfiguration")
        }
        print("PASS: ANE discovery respects damaged library settings, preserves explicit paths, and resumes after reconfiguration")
    }

    private static func testManifestPresets(root: URL, model: URL, checkpoint: URL, store: LibraryStore) throws {
        func check(_ valid: Bool, _ message: String) throws { if !valid { throw NativeFailure(message: message) } }
        let hardware = AccelerationHardware(systemJSON: #"{"gpu":"Apple M5 Pro","physical_memory_bytes":25769803776}"#)
        let noMetal = AccelerationHardware(systemJSON: #"{"gpu":"unavailable","physical_memory_bytes":25769803776}"#,
                                           cpuFallback: "Apple M5 Pro")
        try check(hardware != nil && noMetal == hardware, "A missing Metal device name broke Apple chip detection")
        guard let preset = ANEManifestPreset.available(for: hardware, modelID: "z-image-turbo").first else {
            throw NativeFailure(message: "Missing M5 Pro 24 GiB Z-Image manifest preset")
        }
        try check(ANEManifestPreset.available(for: hardware, modelID: "qwen-image-2.1").map(\.rows) == [1024],
                  "The detected device did not offer the Qwen W8A8 preset")
        for other in [nil, AccelerationHardware(chip: "Apple M5", memoryGiB: 24),
                      AccelerationHardware(chip: "Apple M5 Pro", memoryGiB: 48)] {
            try check(ANEManifestPreset.available(for: other, modelID: "z-image-turbo").isEmpty,
                      "A different chip, memory amount, or undetected device inherited M5 Pro 24 GiB presets")
        }
        var draft = StudioDraft()
        draft.modelID = "z-image-turbo"; draft.operation = "image.generate"
        draft.modelPaths[draft.modelID] = model.path
        draft.width = 512; draft.height = 512; draft.steps = 8; draft.residency = "streamed"
        try check(preset.configurationIssue(draft) == nil, "The measured draft could not use its preset")
        draft.width = 768
        try check(preset.configurationIssue(draft) != nil, "A different canvas was treated as the measured workload")
        draft.width = 512
        draft.loras = [StudioLoRA(path: "/fixture/adapter.safetensors")]
        try check(preset.configurationIssue(draft) != nil, "A base partition accepted an active adapter")
        if let flux = ANEManifestPreset.available(for: hardware, modelID: "flux2-klein-4b").first {
            draft.modelID = flux.modelID; draft.steps = 4; draft.residency = "resident"; draft.loras = []
            draft.modelPaths[flux.modelID] = model.path
            draft.dynamicText = true
            try check(flux.configurationIssue(draft) == nil, "FLUX preset rejected dynamic text")
            draft.dynamicText = false
            try check(flux.configurationIssue(draft) != nil, "1088-row FLUX preset accepted a padded 1536-row request")
        } else {
            throw NativeFailure(message: "Missing FLUX M5 Pro 24 GiB preset")
        }

        let fm = FileManager.default
        let cache = root.appendingPathComponent("preset-cache")
        let alternate = root.appendingPathComponent("another-model")
        let alternateCheckpoint = alternate.appendingPathComponent("z_image_turbo_bf16.safetensors")
        try fm.createDirectory(at: alternate, withIntermediateDirectories: true)
        try Data(repeating: 1, count: 16).write(to: alternateCheckpoint)
        func fixture(_ folder: String, precision: String, weights: URL,
                     specialized: Bool = false, foreignGPU: Bool = false, enumerated: Bool = false) throws -> URL {
            let directory = root.appendingPathComponent(folder)
            var artifacts: [String: [String: String]] = [:]
            for index in 0..<32 {
                let name = "block\(index)/model.mlmodelc"
                try fm.createDirectory(at: directory.appendingPathComponent(name), withIntermediateDirectories: true)
                artifacts[String(index)] = ["int8_pc": name]
            }
            if foreignGPU {
                try JSONEncoder().encode(["gpu":"Apple M4 Max", "os_build":"fixture", "architecture":"arm64"])
                    .write(to: directory.appendingPathComponent("block0/identity.json"))
            }
            var identity: [String: Any] = ["variant": "int8_pc", "activation_precision": precision]
            if specialized { identity["image_only_token_rows"] = 1024 }
            let testedBuckets = Array(stride(from: 1056, through: 1536, by: 32))
            let raw: [String: Any] = [
                "schema_version": 2,
                "shape": ["K": 3840, "N": 3840, "mlp_width": 10240, "ane_mlp_start": 0, "ane_mlp_end": 4096,
                          "buckets": enumerated ? testedBuckets : [1120], "input_mode": enumerated ? "enumerated" : "fixed"],
                "source": ["checkpoint": weights.path, "checkpoint_bytes": 16],
                "export_identity": identity, "artifacts": artifacts
            ]
            let file = directory.appendingPathComponent("manifest.json")
            try JSONSerialization.data(withJSONObject: raw).write(to: file)
            return file
        }
        let wrongPrecision = try fixture("a-w8a8", precision: "int8", weights: checkpoint)
        let wrongWeights = try fixture("b-other-weights", precision: "fp16", weights: alternateCheckpoint)
        let specialized = try fixture("c-specialized", precision: "fp16", weights: checkpoint, specialized: true)
        let oldDevice = try fixture("d-foreign-device", precision: "fp16", weights: checkpoint, foreignGPU: true)
        let correct = try fixture("z-compatible", precision: "fp16", weights: checkpoint, enumerated: true)
        let rows = try [wrongPrecision, wrongWeights, specialized, oldDevice, correct].map {
            try store.registerANE(modelID: preset.modelID, manifest: $0)
        }
        var legacyRows = rows
        legacyRows[4].geometry = nil
        let chosen = try preset.resolve(modelPath: model.path, preferred: wrongPrecision.path, partitions: legacyRows, cache: cache)
        try check(chosen == correct, "A preferred mismatch or legacy inventory overrode the compatible compiled preset")
        try fm.removeItem(at: correct.deletingLastPathComponent().appendingPathComponent("block0/model.mlmodelc"))
        let stale = try? preset.resolve(modelPath: model.path, preferred: "", partitions: rows, cache: cache)
        try check(stale == nil, "A stale artifact or wrong precision survived preset resolution")

        guard let qwen = ANEManifestPreset.available(for: hardware, modelID: "qwen-image-2.1").first else {
            throw NativeFailure(message: "Missing M5 Pro Qwen manifest preset")
        }
        let qwenCheckpoint = root.appendingPathComponent("qwen_image_2.1_bf16.safetensors")
        try Data(repeating: 0, count: 16).write(to: qwenCheckpoint)
        let qwenFile = try fixture("qwen-preset", precision: "int8", weights: qwenCheckpoint)
        guard var qwenRaw = try JSONSerialization.jsonObject(with: Data(contentsOf: qwenFile)) as? [String: Any] else {
            throw NativeFailure(message: "Invalid Qwen fixture")
        }
        func qwenGraph(boundary: String = "sq_v1_both", granularity: String = "per_tensor",
                       scale: Double = 1, hash: String = String(repeating: "a", count: 64)) throws -> Bool {
            qwenRaw["shape"] = ["K": 4096, "N": 4096, "mlp_width": 12288,
                                "ane_mlp_start": 0, "ane_mlp_end": 6144, "buckets": [1024], "output_scale": scale]
            qwenRaw["source"] = ["checkpoint": qwenCheckpoint.path, "checkpoint_bytes": 16,
                                 "checkpoint_sha256": hash, "blocks": Array(0..<32)]
            qwenRaw["export_identity"] = ["owner": "turbocider.qwen21.dit.coreml.v1", "tensor_layout": "qwen21",
                "variant": "int8_pc", "activation_precision": "int8", "a8_graph": boundary,
                "projected_weight_granularity": granularity]
            try JSONSerialization.data(withJSONObject: qwenRaw).write(to: qwenFile)
            return try qwen.matches(LibraryANEPartition.inspect(modelID: qwen.modelID, manifest: qwenFile))
        }
        try check(try qwenGraph(), "The Qwen preset rejected its tested W8A8 graph")
        try check(try !qwenGraph(boundary: "sq_v1_input") && !qwenGraph(granularity: "per_channel") &&
                  !qwenGraph(scale: 2) && !qwenGraph(hash: ""), "Qwen preset accepted a graph that cannot run verified quantization")
        print("PASS: ANE presets match exact chip and memory, workload and live compiled partition identity")
    }
}
