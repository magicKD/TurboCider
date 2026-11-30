import Foundation
import Darwin

private final class ProgressProbe: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Int64] = []
    func record(_ completed: Int64, _ total: Int64) {
        lock.lock(); defer { lock.unlock() }
        if completed > 0 && total > 0 { samples.append(completed) }
    }
    var observed: Bool {
        lock.lock(); defer { lock.unlock() }
        return !samples.isEmpty
    }
}

@main struct HubClientTests {
    static func main() async throws {
        guard (3...4).contains(CommandLine.arguments.count), let endpoint = URL(string: CommandLine.arguments[1]) else {
            throw LibraryFailure(message: "hub-client-tests FIXTURE_ENDPOINT TEMP_ROOT")
        }
        let root = URL(fileURLWithPath: CommandLine.arguments[2]).resolvingSymlinksInPath()
        if CommandLine.arguments.count == 4 {
            try await interruptedDownload(CommandLine.arguments[3], endpoint: endpoint, root: root)
            return
        }
        let store = try LibraryStore(root: root.appendingPathComponent("library"))
        let external = root.appendingPathComponent("shared-encoder")
        try FileManager.default.createDirectory(at: external, withIntermediateDirectories: true)
        try Data("local encoder".utf8).write(to: external.appendingPathComponent("config.json"))
        func check(_ condition: Bool, _ message: String) throws { if !condition { throw LibraryFailure(message: message) } }
        func checkBlobLink(_ file: URL) throws {
            let hash = try LibraryStore.sha256(file)
            let blob = store.root.appendingPathComponent("blobs/\(hash)")
            var snapshotInfo = stat(), blobInfo = stat()
            try check(lstat(file.path, &snapshotInfo) == 0 && lstat(blob.path, &blobInfo) == 0,
                      "Snapshot or content blob is missing")
            try check((snapshotInfo.st_mode & S_IFMT) == S_IFREG && snapshotInfo.st_ino == blobInfo.st_ino && snapshotInfo.st_dev == blobInfo.st_dev,
                      "Downloaded snapshot must contain regular hard links to its content blobs")
        }
        let decoded = try JSONDecoder().decode(LibraryDownloadRequest.self, from: Data("{\"modelID\":\"fixture\",\"repository\":\"test/tiny\"}".utf8))
        try check(decoded.provider == .modelscope && decoded.include.isEmpty && decoded.destinations.isEmpty
            && decoded.pinnedVariantID == nil, "ModelScope/layout is not the JSON default")
        guard let qwen = LibraryRecipe.all.first(where: { $0.modelID == "qwen-image-2.1" }) else {
            throw LibraryFailure(message: "Qwen recipe missing")
        }
        try check(qwen.include.contains("processor/tokenizer.json"), "Qwen default recipe excludes its required tokenizer supplement")
        let existingQwen = qwen.downloadVariants.filter { $0.id != "turbo-int8-convrot" }
        try check(existingQwen.map(\.id) == ["bf16", "unsloth-q4_k_m", "unsloth-q4_k_s", "unsloth-q5_k_m",
            "unsloth-q5_k_s", "unsloth-q6_k", "unsloth-q6_k_xl", "unsloth-q8_0"], "Qwen BF16/Q4–Q8 catalog incomplete")
        for variant in existingQwen {
            let request = try variant.request(modelID: qwen.modelID)
            try check(request.provider == .modelscope && request.repository == variant.repository && request.pinnedVariantID == nil,
                      "Variant did not preserve provider default/source")
            try check(try variant.request(modelID: qwen.modelID, provider: .huggingface).provider == .huggingface,
                      "Existing Qwen variant lost the Hugging Face option")
            for supplement in request.supplements {
                try check(supplement.include.allSatisfy(request.include.contains), "Variant excludes a required supplementary file")
            }
            if variant.id != "bf16" {
                let gguf = variant.include.filter { $0.hasSuffix(".gguf") }
                try check(gguf.count == 1 && variant.destinations[gguf[0]] == "diffusion_models/" + gguf[0], "GGUF layout/source filename changed")
                try check(variant.runnable == (variant.id == "unsloth-q4_k_m"), "Unqualified GGUF was advertised as runnable")
                try check(!variant.include.contains("diffusion_models/qwen_image_2.1_bf16.safetensors"), "GGUF preset downloads a duplicate BF16 DiT")
            }
            let encoderOnly = try variant.request(modelID: qwen.modelID, componentKind: "encoder")
            try check(Set(encoderOnly.include) == Set(["text_encoders/qwen3vl_8b_bf16.safetensors", "processor/tokenizer.json"]) && encoderOnly.destinations.isEmpty,
                      "Encoder-only preset must include its tokenizer and exclude DiT")
            let ditOnly = try variant.request(modelID: qwen.modelID, componentKind: "dit")
            try check(ditOnly.include.count == 1 && ditOnly.supplements.isEmpty, "DiT-only preset resolves unrelated supplemental repositories")
            let vaeOnly = try variant.request(modelID: qwen.modelID, componentKind: "vae")
            try check(vaeOnly.include == ["vae/qwen_image_2.1_vae_bf16.safetensors"] && vaeOnly.destinations.isEmpty &&
                      !vaeOnly.supplements.contains(where: { $0.repository == "Qwen/Qwen-Image-2.1" }), "VAE-only preset resolves tokenizer")
            let withoutTokenizer = try encoderOnly.subset(include: ["text_encoders/qwen3vl_8b_bf16.safetensors"])
            try check(!withoutTokenizer.supplements.contains(where: { $0.repository == "Qwen/Qwen-Image-2.1" }), "Deselected tokenizer still resolves its repository")
            do {
                _ = try request.subset(include: [])
                throw LibraryFailure(message: "Empty selection became whole-repository download")
            } catch let error as LibraryFailure where error.message.hasPrefix("Empty selection became") { throw error }
            catch {}
            do {
                _ = try request.subset(include: ["unrelated/model.gguf"])
                throw LibraryFailure(message: "Preset subset admitted unrelated weights")
            } catch let error as LibraryFailure where error.message.hasPrefix("Preset subset admitted") { throw error }
            catch {}
        }
        guard let turbo = qwen.downloadVariants.first(where: { $0.id == "turbo-int8-convrot" }) else {
            throw LibraryFailure(message: "Qwen Turbo dual ConvRot preset missing")
        }
        try check(turbo.title.contains("8 步") && turbo.runnable, "Turbo preset must identify its fixed schedule and runnable route")
        let turboRequest = try turbo.request(modelID: qwen.modelID)
        let roundtrip = try JSONDecoder().decode(LibraryDownloadRequest.self, from: JSONEncoder().encode(turboRequest))
        try check(roundtrip.pinnedVariantID == turbo.id, "Helper request lost its pinned catalog identity")
        let pinned = LibraryDownloader(store: store, client: HubClient(provider: .modelscope, testEndpoint: endpoint))
        let turboPlan = try await pinned.plan(roundtrip)
        let expectedPins: [(path: String, bytes: Int64, sha256: String, revision: String, repository: String)] = [
            ("diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors", 7_256_787_829,
             "8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c", "8c798285d642b81a1af415b70f2e444e809820d7", "Comfy-Org/Qwen-Image-2.1"),
            ("text_encoders/qwen3vl_8b_int8_convrot.safetensors", 9_350_798_360,
             "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f", "5dc8a8352312860d67e07cc9bee310dc7ed3e55c", "Comfy-Org/Qwen-Image-2.1"),
            ("vae/qwen_image_2.1_vae_bf16.safetensors", 675_509_688,
             "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9", "5dc8a8352312860d67e07cc9bee310dc7ed3e55c", "Comfy-Org/Qwen-Image-2.1"),
            ("processor/tokenizer.json", 11_422_654,
             "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4", "c491be04a88fa35fbd86443f78f9c3002a503677", "Qwen/Qwen-Image-2.1"),
        ]
        try check(turboPlan.files.count == 4 && turboPlan.downloadBytes == 17_294_518_531
            && turboPlan.cachedBytes == 0 && turboPlan.snapshot.provider == .modelscope,
            "Turbo plan included other files, lost a component, or changed transfer size")
        for expected in expectedPins {
            let actual = turboPlan.files.first { $0.path == expected.path }
            try check(actual?.installationPath == expected.path && actual?.size == expected.bytes
                && actual?.sha256 == expected.sha256 && actual?.revision == expected.revision
                && (actual?.sourceRepository ?? turboPlan.snapshot.repository) == expected.repository,
                "Turbo plan changed the pinned source, size, hash, revision or installation path: \(expected.path)")
        }
        for (kind, indices) in [("dit", [0]), ("encoder", [1, 3]), ("vae", [2])] {
            let scope = try turbo.request(modelID: qwen.modelID, componentKind: kind)
            let plan = try await pinned.plan(scope)
            try check(Set(plan.files.map(\.path)) == Set(indices.map { expectedPins[$0].path })
                && (plan.additionalSnapshots?.count ?? 0) == (kind == "encoder" ? 1 : 0),
                "Pinned component scope fetched unrelated files or lost its companion")
        }
        func rejectPinned(_ change: (inout LibraryDownloadRequest) -> Void) async throws {
            var altered = roundtrip
            change(&altered)
            do {
                _ = try await pinned.plan(altered)
                throw LibraryFailure(message: "Altered Turbo pins were accepted")
            } catch let error as LibraryFailure {
                try check(error.message.contains("ModelScope 固定版本"), error.message)
            }
        }
        try await rejectPinned { $0.include = [] }
        try await rejectPinned { $0.include = ["diffusion_models/"] }
        try await rejectPinned { $0.include = [expectedPins[0].path, expectedPins[0].path] }
        try await rejectPinned { $0.revision = "master" }
        try await rejectPinned { $0.repository = "test/tiny" }
        try await rejectPinned { $0.destinations = [expectedPins[0].path: "renamed.safetensors"] }
        do {
            _ = try turbo.request(modelID: qwen.modelID, provider: .huggingface)
            throw LibraryFailure(message: "Turbo pins were accepted on another provider")
        } catch let error as LibraryFailure {
            try check(error.message.contains("ModelScope 固定权重"), error.message)
        }
        guard let relay = LibraryRecipe.all.first(where: { $0.modelID == "relayvsr-2x" }),
              let relayPreset = relay.downloadVariants.first else {
            throw LibraryFailure(message: "RelayVSR 2× recipe missing")
        }
        let relayRequest = try relayPreset.request(modelID: relay.modelID)
        let relayPlan = try await LibraryDownloader(store: store, client: HubClient(provider: .huggingface, testEndpoint: endpoint))
            .plan(relayRequest)
        let relayPins = Dictionary(uniqueKeysWithValues: relayPlan.files.map { ($0.path, $0.sha256) })
        try check(relayPlan.snapshot.provider == .huggingface && relayPlan.snapshot.repository == "Comfy-Org/RelayVSR"
            && relayPlan.snapshot.revision == "202c35eb0a5bb64b7017d5a09ea9acea87b7a081"
            && relayPlan.downloadBytes == 5_291_054_712 && relayPlan.files.count == 2
            && relayPlan.files.allSatisfy { $0.installationPath == $0.path && $0.revision == relayPlan.snapshot.revision },
            "RelayVSR preview changed the pinned provider, revision, byte count, or checkpoint layout")
        try check(relayPins["diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors"] ==
            "240e75e0c17cf2845d559b25254a230ff7458f81449d7a8c5e7e3fb8275c7b3c"
            && relayPins["vae/relayvsr_flash_vae_x2_fp32.safetensors"] ==
            "b5bb0339acb5b52545911ea29a51b4c5b805776a779222b5a14591571f42e21c",
            "RelayVSR preview did not bind the original Wan and VAE digests")
        try check(LibraryRecipe.all.allSatisfy { !$0.downloadVariants.isEmpty }, "Existing model lost its default download preset")
        let ltxINT8 = LibraryRecipe.all.first { $0.modelID == "ltx-2.5-distilled" }!.downloadVariants.first { $0.id == "distilled-int8-convrot" }!
        let ltxVAEs = try ltxINT8.request(modelID: "ltx-2.5-distilled", componentKind: "vae")
        try check(ltxINT8.include.count == 6 && ltxVAEs.include.contains(LibraryRecipe.ltxAudioPin.path) &&
                  ltxVAEs.include.contains("vae/ltx-2.5-video-vae-conv-bf16.safetensors"),
                  "LTX AV recipe lost the pinned audio or video decoder")
        guard let zImage = LibraryRecipe.all.first(where: { $0.modelID == "z-image-turbo" }) else {
            throw LibraryFailure(message: "Z-Image recipe missing")
        }
        try check(zImage.downloadVariants.count == ZImageVariant.all.count + 1 && zImage.downloadVariants[0].repository == zImage.repository,
                  "Unified catalog lost original Diffusers/Z-Image precision presets")
        for variant in zImage.downloadVariants.dropFirst() {
            let encoder = try variant.request(modelID: zImage.modelID, componentKind: "encoder")
            try check(encoder.include.contains("tokenizer/tokenizer.json") && encoder.include.contains("tokenizer/tokenizer_config.json") &&
                      encoder.supplements.count == 1, "Z-Image encoder scope lost paired tokenizer source")
        }
        for recipe in LibraryRecipe.all where recipe.modelID.hasPrefix("flux2-") || recipe.modelID == "ltx-2.5-distilled" || recipe.modelID == "wan2.1-1.3b-qad" {
            let preset = recipe.downloadVariants[0]
            for kind in ["dit", "encoder", "vae"] {
                let component = try preset.request(modelID: recipe.modelID, componentKind: kind)
                try check(!component.include.isEmpty, "Existing model component scope is empty: \(recipe.modelID)/\(kind)")
            }
        }
        for provider in HubProvider.allCases {
            let client = HubClient(provider: provider, token: "fixture-token", testEndpoint: endpoint)
            let downloader = LibraryDownloader(store: store, client: client)
            let request = LibraryDownloadRequest(modelID: "fixture", repository: "test/tiny", provider: provider,
                components: ["text_encoder": LibraryComponent(path: external.path, compatibility: "fixture-encoder-v1")])
            let plan = try await downloader.plan(request)
            try check(plan.snapshot.files.count == 3 && plan.files.count == 2, "Pagination/traversal/component filtering failed")
            if provider == .huggingface { try check(plan.cachedBytes > 0, "Known SHA did not reuse ModelScope bytes") }
            let installed = try await downloader.install(request)
            let path = URL(fileURLWithPath: installed.path)
            try check(try String(contentsOf: path.appendingPathComponent("config.json"), encoding: .utf8) == "{\"fixture\":true}", "Config download changed bytes")
            try checkBlobLink(path.appendingPathComponent("config.json"))
            try checkBlobLink(path.appendingPathComponent("weights.bin"))
            try check(path.appendingPathComponent("text_encoder").resolvingSymlinksInPath().path == external.path, "External encoder was copied instead of linked")
            try check(installed.manifest != nil, "Installed snapshot has no provenance record")
        }
        let client = HubClient(provider: .huggingface, testEndpoint: endpoint)
        let downloader = LibraryDownloader(store: store, client: client)
        try await downloadRequiresCurrentPreview(client: client, root: root)
        try await retryAfterVerificationCancellation(client: client, root: root)
        let slowSnapshot = try await client.snapshot(repository: "test/slow")
        guard let slowFile = slowSnapshot.files.first else { throw LibraryFailure(message: "Slow fixture is empty") }
        let progressProbe = ProgressProbe()
        let progressFile = root.appendingPathComponent("progress.bin")
        try await client.download(slowFile, repository: "test/slow", destination: progressFile) {
            progressProbe.record($0, $1)
        }
        try check(progressProbe.observed, "Download progress never reached the URLSession delegate")
        for repository in ["test/badhash", "test/badsize", "test/unsafe", "test/cycle"] {
            do {
                _ = try await downloader.install(LibraryDownloadRequest(modelID: "fixture", repository: repository, provider: .huggingface))
                throw LibraryFailure(message: "Invalid fixture unexpectedly installed: \(repository)")
            } catch let error as LibraryFailure where error.message.hasPrefix("Invalid fixture") { throw error }
            catch {}
            try check(try store.read().installations.count == 2, "Failed download published a partial installation")
        }
        let cancelled = Task {
            try await downloader.install(LibraryDownloadRequest(modelID: "fixture", repository: "test/slow", provider: .huggingface))
        }
        try await Task.sleep(for: .milliseconds(250)); cancelled.cancel()
        do { _ = try await cancelled.value; throw LibraryFailure(message: "Cancelled download completed") }
        catch is CancellationError {}
        catch let error as URLError where error.code == .cancelled {}
        try check(try store.read().installations.count == 2, "Cancelled download published an installation")
        try check(try FileManager.default.contentsOfDirectory(atPath: store.root.appendingPathComponent("staging").path).isEmpty, "Partial staging files survived cancellation")
        let repairStore = try LibraryStore(root: root.appendingPathComponent("repair-library"))
        let repairDownloader = LibraryDownloader(store: repairStore, client: client)
        let repairRequest = LibraryDownloadRequest(modelID: "fixture", repository: "test/repair",
            provider: .huggingface, include: ["weights.bin"])
        let previous = try await repairDownloader.install(repairRequest)
        let previousWeight = URL(fileURLWithPath: previous.path).appendingPathComponent("weights.bin")
        let expectedWeight = try Data(contentsOf: previousWeight)
        let digest = try LibraryStore.sha256(previousWeight)
        let blob = repairStore.root.appendingPathComponent("blobs/\(digest)")
        var corruptWeight = expectedWeight
        corruptWeight[corruptWeight.startIndex] ^= 1
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: blob.path)
        let writableBlob = try FileHandle(forWritingTo: blob)
        try writableBlob.write(contentsOf: corruptWeight)
        try writableBlob.close()
        try check(try Data(contentsOf: previousWeight) == corruptWeight, "The cache corruption fixture did not reach the shared inode")
        let needsRepair = try await repairDownloader.plan(repairRequest)
        try check(needsRepair.downloadBytes == expectedWeight.count && needsRepair.cachedBytes == 0,
                  "Download plan reused a corrupt weight of the expected size")
        let repaired = try await repairDownloader.install(repairRequest)
        let repairedWeight = URL(fileURLWithPath: repaired.path).appendingPathComponent("weights.bin")
        try check(try Data(contentsOf: repairedWeight) == expectedWeight && Data(contentsOf: blob) == expectedWeight,
                  "A retry did not publish verified bytes and restore the cache")
        try check(try Data(contentsOf: previousWeight) == corruptWeight && repairStore.read().installations.count == 2,
                  "Cache repair modified an existing hard-linked installation")
        let reusable = try await repairDownloader.plan(repairRequest)
        try check(reusable.downloadBytes == 0 && reusable.cachedBytes == expectedWeight.count,
                  "A verified replacement cannot be reused by the next install")
        _ = try await repairDownloader.install(repairRequest)
        print("PASS: retry repaired a same-size corrupt cache entry with verified bytes and preserved the original snapshot")
        let combined = LibraryDownloadRequest(modelID: "fixture", repository: "test/tiny", provider: .huggingface,
            include: ["weights.bin", "extra/tokenizer.json"], supplements: [.init(repository: "test/supplement", include: ["extra/tokenizer.json"])])
        let combinedPlan = try await downloader.plan(combined)
        try check(combinedPlan.files.count == 2 && combinedPlan.additionalSnapshots?.count == 1, "Supplementary plan lost files or provenance")
        try check(combinedPlan.files.first(where: { $0.path == "extra/tokenizer.json" })?.sourceRepository == "test/supplement", "Supplement source lost")
        let combinedInstall = try await downloader.install(combined)
        try check(try String(contentsOfFile: combinedInstall.path + "/extra/tokenizer.json", encoding: .utf8) == "{\"tokenizer_fixture\":true}", "Supplement fetched from wrong source")
        let repeatPlan = try await downloader.plan(combined)
        try check(repeatPlan.downloadBytes == 0, "Supplement bytes not reusable")
        // The selection is still explicit. Removing a supplement from include
        // must not silently download it, while a complete recipe includes it.
        var omittedSupplement = combined
        omittedSupplement.include = ["weights.bin"]
        let omittedPlan = try await downloader.plan(omittedSupplement)
        try check(omittedPlan.files.count == 1 && omittedPlan.files[0].path == "weights.bin", "Deselected supplement was silently re-added")

        // A root-level upstream file can be installed into a native component
        // directory without changing its bytes, hash or download URL.
        var mapped = combined
        mapped.destinations = ["weights.bin": "diffusion_models/original.gguf"]
        mapped.supplements = [.init(repository: "test/supplement", include: ["extra/tokenizer.json"],
            destinations: ["extra/tokenizer.json": "processor/tokenizer.json"])]
        let mappedDecoded = try JSONDecoder().decode(LibraryDownloadRequest.self, from: JSONEncoder().encode(mapped))
        try check(mappedDecoded.destinations == mapped.destinations && mappedDecoded.supplements[0].destinations == mapped.supplements[0].destinations,
                  "Destination mapping lost during helper JSON roundtrip")
        let mappedPlan = try await downloader.plan(mapped)
        let mappedFile = mappedPlan.files.first { $0.path == "weights.bin" }
        try check(mappedFile?.installationPath == "diffusion_models/original.gguf" && mappedFile?.sha256 == combinedPlan.files.first(where: { $0.path == "weights.bin" })?.sha256,
                  "Destination mapping altered source identity")
        let mappedInstall = try await downloader.install(mapped)
        try check(try String(contentsOfFile: mappedInstall.path + "/processor/tokenizer.json", encoding: .utf8) == "{\"tokenizer_fixture\":true}",
                  "Mapped supplement fetched from wrong source")
        try checkBlobLink(URL(fileURLWithPath: mappedInstall.path + "/diffusion_models/original.gguf"))
        try check(!FileManager.default.fileExists(atPath: mappedInstall.path + "/weights.bin"), "Mapped source was installed twice")
        let storedPlan = try JSONDecoder().decode(LibraryDownloadPlan.self, from: Data(contentsOf: URL(fileURLWithPath: mappedInstall.manifest!)))
        try check(storedPlan.files.contains { $0.path == "extra/tokenizer.json" && $0.sourceRepository == "test/supplement" && $0.destinationPath == "processor/tokenizer.json" },
                  "Installed provenance lost original and destination paths")

        func rejectMapping(_ candidate: LibraryDownloadRequest, _ label: String) async throws {
            do {
                _ = try await downloader.plan(candidate)
                throw LibraryFailure(message: "Invalid mapping accepted: \(label)")
            } catch let error as LibraryFailure where error.message.hasPrefix("Invalid mapping accepted") { throw error }
            catch {}
        }
        for destination in ["../escape", "/absolute", "unsafe\\path", "bad\u{0000}path"] {
            var invalid = mapped; invalid.destinations = ["weights.bin": destination]
            try await rejectMapping(invalid, destination)
        }
        var missingMapping = mapped; missingMapping.destinations = ["absent.gguf": "diffusion_models/absent.gguf"]
        try await rejectMapping(missingMapping, "missing source")
        var collision = mapped; collision.destinations = ["weights.bin": "PROCESSOR/Tokenizer.JSON"]
        try await rejectMapping(collision, "case-insensitive destination collision")
        collision.destinations = ["weights.bin": "processor"]
        try await rejectMapping(collision, "file/directory collision")
        var linkedCollision = mapped
        linkedCollision.destinations = ["weights.bin": "linked"]
        linkedCollision.components = ["linked/nested": LibraryComponent(path: external.path, compatibility: "fixture")]
        try await rejectMapping(linkedCollision, "file ancestor of linked component")
        var undeclaredSupplement = mapped
        undeclaredSupplement.supplements[0].destinations = ["absent.json": "processor/tokenizer.json"]
        try await rejectMapping(undeclaredSupplement, "undeclared supplement source")
        var conflict = combined
        conflict.include = ["config.json"]
        conflict.supplements = [.init(repository: "test/tiny", include: ["config.json"])]
        do {
            _ = try await downloader.plan(conflict)
            throw LibraryFailure(message: "Source path conflict accepted")
        } catch let error as LibraryFailure { try check(error.message.contains("conflicting"), "Wrong source conflict error") }
        var ambiguousSource = conflict
        ambiguousSource.destinations = ["config.json": "primary/config.json"]
        ambiguousSource.supplements[0].destinations = ["config.json": "supplement/config.json"]
        do {
            _ = try await downloader.plan(ambiguousSource)
            throw LibraryFailure(message: "Ambiguous source path accepted despite different destinations")
        } catch let error as LibraryFailure {
            try check(error.message.contains("conflicting selected source"), "Wrong ambiguous source error")
        }
        let fluxRequest = LibraryDownloadRequest(modelID: "flux2-klein-4b", repository: "test/flux", provider: .huggingface)
        let coldFlux = try await downloader.plan(fluxRequest)
        let linkedWeights = coldFlux.files.filter { $0.path.hasSuffix(".safetensors") }
        try check(linkedWeights.count == 3 && linkedWeights.allSatisfy { $0.sha256 != nil } &&
                  Set(linkedWeights.compactMap(\.sha256)).count == 1 && coldFlux.cachedBytes == 0,
                  "The cold FLUX fixture did not contain three paths that share one missing blob")
        let additionalLinks = linkedWeights.dropFirst().reduce(Int64(0)) { $0 + $1.size }
        let expectedDownload = coldFlux.snapshot.totalBytes - additionalLinks
        try check(coldFlux.downloadBytes == expectedDownload,
                  "Cold plan counted linked copies as separate downloads: \(coldFlux.downloadBytes) bytes versus \(expectedDownload)")
        let fluxInstall = try await downloader.install(fluxRequest)
        let fluxRoot = URL(fileURLWithPath: fluxInstall.path)
        let inspection = InstallationInspection.inspect(modelID: fluxRequest.modelID, root: fluxRoot)
        try check(inspection.status == "files_present" && inspection.checkedWeightFiles == 3,
                  "Downloaded FLUX layout rejected by installation inspection: \(inspection.issues.map(\.message))")
        for component in ["transformer", "text_encoder", "vae"] {
            try checkBlobLink(fluxRoot.appendingPathComponent("\(component)/model.safetensors"))
        }
        let cachedFlux = try await downloader.plan(fluxRequest)
        try check(cachedFlux.downloadBytes == 0 && cachedFlux.cachedBytes == coldFlux.snapshot.totalBytes,
                  "FLUX snapshot was not fully reusable across all linked paths")
        let repeatedFlux = try await downloader.install(fluxRequest)
        let repeatedRoot = URL(fileURLWithPath: repeatedFlux.path)
        try check(InstallationInspection.inspect(modelID: fluxRequest.modelID, root: repeatedRoot).status == "files_present",
                  "Cached FLUX installation rejected by inspection")
        for component in ["transformer", "text_encoder", "vae"] {
            try checkBlobLink(repeatedRoot.appendingPathComponent("\(component)/model.safetensors"))
        }
        print("PASS: cold plan budgets one download for linked FLUX files (\(expectedDownload) bytes) and reports all cached paths")
        let delegate = HubTransferDelegate()
        let response = HTTPURLResponse(url: URL(string: "https://huggingface.co/file")!, statusCode: 302, httpVersion: nil, headerFields: nil)!
        var redirected = URLRequest(url: URL(string: "https://cdn.example/file")!)
        redirected.setValue("secret", forHTTPHeaderField: "Authorization"); redirected.setValue("secret", forHTTPHeaderField: "Cookie")
        let session = URLSession(configuration: .ephemeral); defer { session.invalidateAndCancel() }
        var stripped = false
        delegate.urlSession(session, task: session.dataTask(with: response.url!), willPerformHTTPRedirection: response, newRequest: redirected) { next in
            stripped = next != nil && next?.value(forHTTPHeaderField: "Authorization") == nil && next?.value(forHTTPHeaderField: "Cookie") == nil
        }
        try check(stripped, "Credentials leaked to the CDN redirect")
        print("PASS: MS traversal, HF pinned pagination, shared-component skip, cross-provider hard-link dedup, FLUX inspection/reuse, Qwen BF16/GGUF and offline pinned Turbo ConvRot catalog, explicit supplement selection, mapped component hardlinks/provenance/roundtrip/collisions, integrity errors, cancellation, redirect credentials")
    }

    private static func retryAfterVerificationCancellation(client: HubClient, root: URL) async throws {
        let store = try LibraryStore(root: root.appendingPathComponent("verification-cancel-library"))
        let downloader = LibraryDownloader(store: store, client: client)
        let request = LibraryDownloadRequest(modelID: "fixture", repository: "test/verification-cancel", provider: .huggingface)
        let plan = try await downloader.plan(request)
        guard plan.files.count == 2, let verified = plan.files[0].sha256, let interrupted = plan.files[1].sha256 else {
            throw LibraryFailure(message: "Incomplete verification cancellation fixture")
        }
        let downloading = Task {
            try await downloader.install(request) { event in
                if event.phase == "verifying", event.file == "2-unverified.bin" {
                    withUnsafeCurrentTask { $0?.cancel() }
                }
            }
        }
        do {
            _ = try await downloading.value
            throw LibraryFailure(message: "Cancellation at verification still installed the model")
        } catch is CancellationError {}
        let fm = FileManager.default
        let blobs = store.root.appendingPathComponent("blobs")
        guard fm.fileExists(atPath: blobs.appendingPathComponent(verified).path),
              !fm.fileExists(atPath: blobs.appendingPathComponent(interrupted).path) else {
            throw LibraryFailure(message: "Cancellation at verification committed the interrupted blob")
        }
        let staging = store.root.appendingPathComponent("staging")
        guard try store.read().installations.isEmpty, try fm.contentsOfDirectory(atPath: staging.path).isEmpty else {
            throw LibraryFailure(message: "Verification cancellation left an installation or staging files")
        }
        let retry = try await downloader.plan(request)
        guard retry.cachedBytes == plan.files[0].size, retry.downloadBytes == plan.files[1].size else {
            throw LibraryFailure(message: "Retry did not reuse only the file completed before cancellation")
        }
        let installed = try await downloader.install(request)
        guard try store.read().installations.map(\.id) == [installed.id] else {
            throw LibraryFailure(message: "Verification cancellation did not allow a clean install retry")
        }
        print("PASS: cancellation during verification retains completed cache and retries the interrupted file")
    }

    private static func downloadRequiresCurrentPreview(client: HubClient, root: URL) async throws {
        let store = try LibraryStore(root: root.appendingPathComponent("preview-library"))
        let downloader = LibraryDownloader(store: store, client: client)
        let request = LibraryDownloadRequest(modelID: "fixture", repository: "test/rotating", provider: .huggingface)
        func approved(_ preview: LibraryDownloadPlan) throws -> LibraryDownloadRequest {
            let selected = try request.subset(include: ["weights.bin"])
            guard var body = try JSONSerialization.jsonObject(with: JSONEncoder().encode(selected)) as? [String: Any] else {
                throw LibraryFailure(message: "Missing encoded download request")
            }
            body["expectedFiles"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(preview.files))
            return try JSONDecoder().decode(LibraryDownloadRequest.self, from: JSONSerialization.data(withJSONObject: body))
        }
        let first = try await downloader.plan(request)
        do {
            _ = try await downloader.install(approved(first))
            throw LibraryFailure(message: "Download silently installed a different repository revision than the approved preview")
        } catch let error as LibraryFailure where error.message.contains("请重新预览") {}
        guard try store.read().installations.isEmpty else { throw LibraryFailure(message: "Stale preview created an installation") }

        let fresh = try await downloader.plan(request)
        guard first.snapshot.revision != fresh.snapshot.revision, first.files.first?.sha256 != fresh.files.first?.sha256 else {
            throw LibraryFailure(message: "The rotating repository fixture did not change content")
        }
        let installed = try await downloader.install(approved(fresh))
        let weights = URL(fileURLWithPath: installed.path).appendingPathComponent("weights.bin")
        guard installed.revision == fresh.snapshot.revision, try Data(contentsOf: weights) == Data("preview-weight-v2".utf8) else {
            throw LibraryFailure(message: "Refreshing the preview did not install its now-approved version")
        }
        print("PASS: changed repository revision requires a fresh preview before transfer or installation")
    }

    private static func interruptedDownload(_ mode: String, endpoint: URL, root: URL) async throws {
        let store = try LibraryStore(root: root)
        let downloader = LibraryDownloader(store: store, client: HubClient(provider: .huggingface, testEndpoint: endpoint))
        let request = LibraryDownloadRequest(modelID: "fixture", repository: "test/interrupted", provider: .huggingface)
        switch mode {
        case "pause-before-verifying":
            _ = try await downloader.install(request) { event in
                // The bytes are in staging, but the second file is not verified yet.
                if event.phase == "verifying", event.file == "2-unverified.bin",
                   FileManager.default.createFile(atPath: root.appendingPathComponent("ready").path, contents: nil) {
                    while true { _ = Darwin.pause() }
                }
            }
        case "require-busy-library":
            do { _ = try await downloader.install(request) }
            catch let error as LibraryFailure where error.message.contains("busy") { return }
            throw LibraryFailure(message: "A second writer took over an active download")
        case "retry-interrupted-download":
            _ = try await downloader.install(request)
        default:
            throw LibraryFailure(message: "Unknown interrupted download fixture mode")
        }
    }
}
