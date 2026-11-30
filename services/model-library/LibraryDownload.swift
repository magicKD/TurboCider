import Foundation

struct LibrarySupplement: Codable, Sendable {
    var repository: String
    var revision: String? = nil
    /// Explicit paths only; supplementary repositories are never downloaded whole.
    var include: [String]
    /// Exact source path -> installation path, never a format conversion.
    var destinations: [String: String]? = nil
}

struct LibraryDownloadRequest: Codable, Sendable {
    var modelID: String
    var repository: String
    var provider: HubProvider = .modelscope
    var revision: String?
    var name: String?
    /// Exact paths or directory prefixes ending in '/'. Empty means all files.
    var include: [String] = []
    var components: [String: LibraryComponent] = [:]
    var supplements: [LibrarySupplement] = []
    var destinations: [String: String] = [:]
    /// Resolve the selected files against an immutable entry in the built-in catalog.
    var pinnedVariantID: String?
    /// File metadata shown in a user-approved preview, when one was required.
    var expectedFiles: [HubFile]? = nil
    init(modelID: String, repository: String, provider: HubProvider = .modelscope,
         revision: String? = nil, name: String? = nil, include: [String] = [], components: [String: LibraryComponent] = [:],
         supplements: [LibrarySupplement] = [], destinations: [String: String] = [:], pinnedVariantID: String? = nil) {
        self.modelID = modelID; self.repository = repository; self.provider = provider
        self.revision = revision; self.name = name; self.include = include; self.components = components
        self.supplements = supplements
        self.destinations = destinations
        self.pinnedVariantID = pinnedVariantID
    }
    private enum CodingKeys: String, CodingKey {
        case modelID, repository, provider, revision, name, include, components, supplements, destinations, pinnedVariantID, expectedFiles
    }
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelID = try c.decode(String.self, forKey: .modelID)
        repository = try c.decode(String.self, forKey: .repository)
        provider = try c.decodeIfPresent(HubProvider.self, forKey: .provider) ?? .modelscope
        revision = try c.decodeIfPresent(String.self, forKey: .revision)
        name = try c.decodeIfPresent(String.self, forKey: .name)
        include = try c.decodeIfPresent([String].self, forKey: .include) ?? []
        components = try c.decodeIfPresent([String: LibraryComponent].self, forKey: .components) ?? [:]
        supplements = try c.decodeIfPresent([LibrarySupplement].self, forKey: .supplements) ?? []
        destinations = try c.decodeIfPresent([String: String].self, forKey: .destinations) ?? [:]
        pinnedVariantID = try c.decodeIfPresent(String.self, forKey: .pinnedVariantID)
        expectedFiles = try c.decodeIfPresent([HubFile].self, forKey: .expectedFiles)
    }

    /// Narrow a preset to explicit source paths. Never turn an empty selection
    /// into the downloader's legacy "whole repository" convention.
    func subset(include selected: [String]) throws -> Self {
        guard !selected.isEmpty else { throw LibraryFailure(message: "Select at least one model file or component.") }
        for path in selected {
            try LibraryStore.validateRelativePath(path.hasSuffix("/") ? String(path.dropLast()) : path)
            guard include.isEmpty || include.contains(where: { $0 == path || ($0.hasSuffix("/") && path.hasPrefix($0)) }) else {
                throw LibraryFailure(message: "Selected path is outside this download preset: \(path)")
            }
        }
        func contains(_ path: String) -> Bool {
            selected.contains { $0 == path || ($0.hasSuffix("/") && path.hasPrefix($0)) }
        }
        var result = self
        result.include = Array(Set(selected)).sorted()
        result.expectedFiles = expectedFiles?.filter { contains($0.path) }
        result.destinations = destinations.filter { contains($0.key) }
        result.supplements = supplements.compactMap { original in
            var supplement = original
            supplement.include = original.include.filter(contains)
            guard !supplement.include.isEmpty else { return nil }
            supplement.destinations = original.destinations?.filter { contains($0.key) }
            return supplement
        }
        return result
    }
}

struct LibraryDownloadPlan: Codable, Sendable {
    var snapshot: HubSnapshot
    var files: [HubFile]
    var reusedComponents: [String: LibraryComponent]
    var downloadBytes: Int64
    var cachedBytes: Int64
    var additionalSnapshots: [HubSnapshot]? = nil
}

struct LibraryDownloadEvent: Codable, Sendable {
    var phase: String
    var file: String
    var completedFiles: Int
    var totalFiles: Int
    var completedBytes: Int64
    var totalBytes: Int64
}

struct LibraryDownloader: Sendable {
    let store: LibraryStore
    let client: HubClient

    func plan(_ request: LibraryDownloadRequest) async throws -> LibraryDownloadPlan {
        try LibraryStore.validateIdentifier(request.modelID)
        guard request.provider == client.provider else { throw LibraryFailure(message: "Hub provider does not match request.") }
        for prefix in request.include {
            try LibraryStore.validateRelativePath(prefix.hasSuffix("/") ? String(prefix.dropLast()) : prefix)
        }
        func validateDestinations(_ destinations: [String: String]) throws {
            for (source, destination) in destinations {
                try LibraryStore.validateRelativePath(source)
                try LibraryStore.validateRelativePath(destination)
            }
        }
        try validateDestinations(request.destinations)
        for supplement in request.supplements { try validateDestinations(supplement.destinations ?? [:]) }
        for (path, component) in request.components {
            try LibraryStore.validateRelativePath(path)
            guard !component.compatibility.isEmpty,
                  FileManager.default.fileExists(atPath: component.path) else {
                throw LibraryFailure(message: "Selected shared component is missing or unidentified: \(path)")
            }
        }
        if request.modelID == "z-image-turbo", !request.components.isEmpty {
            guard let encoder = request.components["text_encoder"], let tokenizer = request.components["tokenizer"] else {
                throw LibraryFailure(message: "Z-Image 的共享文本编码器和 tokenizer 必须成对选择。")
            }
            let inspected = try SharedTextComponents.inspect(URL(fileURLWithPath: encoder.path).deletingLastPathComponent())
            guard inspected["text_encoder"]?.path == URL(fileURLWithPath: encoder.path).resolvingSymlinksInPath().path,
                  inspected["tokenizer"]?.path == URL(fileURLWithPath: tokenizer.path).resolvingSymlinksInPath().path else {
                throw LibraryFailure(message: "共享 tokenizer 与文本编码器不属于同一组已检查组件。")
            }
        }
        let (snapshot, allFiles, additional) = try await sources(for: request)
        let selected = allFiles.filter { file in
            (request.include.isEmpty || request.include.contains { $0 == file.path || ($0.hasSuffix("/") && file.path.hasPrefix($0)) }) &&
            !(request.modelID == "z-image-turbo" && request.components["text_encoder"] != nil && file.path.hasPrefix("split_files/text_encoders/")) &&
            !request.components.keys.contains { file.installationPath.lowercased() == $0.lowercased() || file.installationPath.lowercased().hasPrefix($0.lowercased() + "/") }
        }
        // Source-path selections and UI toggles cannot disambiguate two hubs
        // with the same selected path, even when their destinations differ.
        guard Set(selected.map(\.path)).count == selected.count else {
            throw LibraryFailure(message: "Repositories contain conflicting selected source paths; select one source for each file.")
        }
        let installationPaths = selected.map { $0.installationPath.lowercased() }.sorted()
        guard Set(installationPaths).count == selected.count else {
            throw LibraryFailure(message: "Repositories contain conflicting selected paths; select one source for each file.")
        }
        // Reject file/directory aliasing before any bytes are downloaded, including
        // case-insensitive filesystems and overlaps with linked local components.
        let installationSet = Set(installationPaths)
        for path in installationPaths {
            var ancestor = ""
            for part in path.split(separator: "/").dropLast() {
                ancestor += (ancestor.isEmpty ? "" : "/") + part
                guard !installationSet.contains(ancestor) else {
                    throw LibraryFailure(message: "Repositories contain conflicting installation paths.")
                }
            }
            guard !request.components.keys.contains(where: { $0.lowercased().hasPrefix(path + "/") }) else {
                throw LibraryFailure(message: "Repositories contain conflicting installation paths.")
            }
        }
        guard !selected.isEmpty || !request.components.isEmpty else { throw LibraryFailure(message: "No files match this download selection.") }
        for prefix in request.include {
            guard allFiles.contains(where: { $0.path == prefix || (prefix.hasSuffix("/") && $0.path.hasPrefix(prefix)) }) || request.components.keys.contains(where: { prefix == $0 || prefix == $0 + "/" }) else {
                throw LibraryFailure(message: "Required repository path is missing: \(prefix)")
            }
        }
        if let expected = request.expectedFiles, selected != expected {
            throw LibraryFailure(message: "下载文件或版本与预览不一致，请重新预览后下载。")
        }
        var cached: Int64 = 0, missing: Int64 = 0
        var missingBlobs: [String: Set<Int64>] = [:]
        for file in selected {
            try Task.checkCancellation()
            if try cachedBlob(file) != nil {
                cached += file.size
                continue
            }
            // Files with the same digest and size reuse the first downloaded blob.
            if let digest = file.sha256?.lowercased(), !missingBlobs[digest, default: []].insert(file.size).inserted { continue }
            missing += file.size
        }
        return LibraryDownloadPlan(snapshot: snapshot, files: selected, reusedComponents: request.components,
                                   downloadBytes: missing, cachedBytes: cached, additionalSnapshots: additional.isEmpty ? nil : additional)
    }

    private func sources(for request: LibraryDownloadRequest) async throws -> (HubSnapshot, [HubFile], [HubSnapshot]) {
        if let id = request.pinnedVariantID {
            let recipe = LibraryRecipe.all.first { $0.modelID == request.modelID }
            guard let variant = recipe?.downloadVariants.first(where: { $0.id == id }),
                  let provider = variant.pinnedProvider, let pins = variant.pinnedFiles, let primaryPin = pins.first,
                  request.provider == provider, request.repository == variant.repository,
                  request.revision == nil, request.components.isEmpty,
                  request.supplements.isEmpty, request.destinations.isEmpty,
                  !request.include.isEmpty else {
                throw LibraryFailure(message: "\(request.provider.title) 固定版本只能使用内置来源和明确的文件选择。")
            }
            let selected = pins.filter { request.include.contains($0.path) }
            guard selected.count == request.include.count else {
                throw LibraryFailure(message: "文件选择超出此 \(provider.title) 固定版本。")
            }
            // Planning consumes only the catalog. The usual installer still
            // verifies each file's exact length and SHA-256 before publishing.
            let snapshot = HubSnapshot(provider: provider, repository: variant.repository,
                revision: primaryPin.revision, files: selected.filter { $0.sourceRepository == nil })
            let supplements = Dictionary(grouping: selected.filter { $0.sourceRepository != nil }) {
                $0.sourceRepository ?? variant.repository
            }
            let additional = supplements.keys.sorted().compactMap { repository -> HubSnapshot? in
                guard let files = supplements[repository], let first = files.first else { return nil }
                return HubSnapshot(provider: provider, repository: repository, revision: first.revision, files: files)
            }
            return (snapshot, selected, additional)
        }

        let snapshot = try await client.snapshot(repository: request.repository, revision: request.revision)
        guard request.supplements.count <= 8 else { throw LibraryFailure(message: "At most eight supplementary repositories are supported.") }
        for path in request.destinations.keys {
            guard snapshot.files.contains(where: { $0.path == path }) else {
                throw LibraryFailure(message: "Mapped source file is missing: \(path)")
            }
        }
        var files = snapshot.files.map { original in
            var file = original; file.destinationPath = request.destinations[file.path]; return file
        }
        var additional: [HubSnapshot] = []
        for supplement in request.supplements {
            guard !supplement.include.isEmpty else { throw LibraryFailure(message: "Supplementary repositories require an explicit file selection.") }
            for path in supplement.include { try LibraryStore.validateRelativePath(path) }
            guard (supplement.destinations ?? [:]).keys.allSatisfy(supplement.include.contains) else {
                throw LibraryFailure(message: "Supplementary destination mapping must select an explicit source file.")
            }
            // The same provider/client enforces the same credential and redirect rules.
            let source = try await client.snapshot(repository: supplement.repository, revision: supplement.revision)
            for path in supplement.include {
                guard let original = source.files.first(where: { $0.path == path }) else {
                    throw LibraryFailure(message: "Required supplementary file is missing: \(supplement.repository)/\(path)")
                }
                var file = original; file.sourceRepository = supplement.repository
                file.destinationPath = supplement.destinations?[path]; files.append(file)
            }
            additional.append(source)
        }
        return (snapshot, files, additional)
    }

    private func cachedBlob(_ file: HubFile) throws -> URL? {
        guard let sha = file.sha256 else { return nil }
        let blob = store.root.appendingPathComponent("blobs").appendingPathComponent(sha.lowercased())
        guard FileManager.default.fileExists(atPath: blob.path), blob.resolvingSymlinksInPath().path == blob.path else { return nil }
        let size = try blob.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? -1
        guard size == file.size else { return nil }
        return try LibraryStore.sha256(blob) == sha.lowercased() ? blob : nil
    }

    func install(_ request: LibraryDownloadRequest,
                 progress: @escaping @Sendable (LibraryDownloadEvent) -> Void = { _ in }) async throws -> LibraryInstallation {
        let lease = try store.acquireLease(); defer { withExtendedLifetime(lease) {} }
        progress(LibraryDownloadEvent(phase: "resolving", file: "", completedFiles: 0, totalFiles: 0, completedBytes: 0, totalBytes: 0))
        let downloadStaging = try store.makeDownloadStaging()
        let staging = downloadStaging.directory
        // Cancellation or failure leaves completed content-addressed blobs reusable,
        // but never publishes a partially installed model.
        defer { downloadStaging.cleanUp() }
        let plan = try await plan(request)
        let capacity = try FileManager.default.attributesOfFileSystem(forPath: store.root.path)[.systemFreeSize] as? NSNumber
        guard let capacity, capacity.int64Value > plan.downloadBytes,
              capacity.int64Value - plan.downloadBytes > min(plan.downloadBytes / 20, 1_073_741_824) else {
            throw LibraryFailure(message: "Not enough free space for the selected model files.")
        }
        for (path, component) in request.components {
            try LibraryStore.link(URL(fileURLWithPath: component.path), at: path, in: staging)
        }
        let totalBytes = plan.files.reduce(Int64(0)) { $0 + $1.size }
        var completed: Int64 = 0
        for (index, file) in plan.files.enumerated() {
            try Task.checkCancellation()
            let blob: URL
            if let existing = try cachedBlob(file) {
                blob = existing
            } else {
                let temporary = staging.appendingPathComponent(".download-\(UUID())")
                let previous = completed
                try await client.download(file, repository: file.sourceRepository ?? request.repository, destination: temporary) { bytes, _ in
                    progress(LibraryDownloadEvent(phase: "downloading", file: file.path, completedFiles: index,
                        totalFiles: plan.files.count, completedBytes: previous + min(bytes, file.size), totalBytes: totalBytes))
                }
                progress(LibraryDownloadEvent(phase: "verifying", file: file.path, completedFiles: index,
                    totalFiles: plan.files.count, completedBytes: completed + file.size, totalBytes: totalBytes))
                blob = try store.commitBlob(temporary: temporary, expectedSize: file.size, expectedSHA256: file.sha256)
            }
            try LibraryStore.linkBlob(blob, at: file.installationPath, in: staging)
            completed += file.size
            progress(LibraryDownloadEvent(phase: "installed_file", file: file.path, completedFiles: index + 1,
                totalFiles: plan.files.count, completedBytes: completed, totalBytes: totalBytes))
        }
        try Task.checkCancellation()
        try preparePinnedLTXAudio(request, files: plan.files, in: staging)
        let record = try JSONEncoder().encode(plan)
        // Reserved metadata lives in the index, not a potentially colliding upstream path.
        let manifests = try store.managedDirectory("manifests")
        let recordURL = manifests.appendingPathComponent("\(UUID()).json")
        try record.write(to: recordURL, options: .atomic)
        do {
            let result = try store.publish(staging: staging, modelID: request.modelID,
                name: request.name ?? request.repository, provider: request.provider.rawValue,
                repository: request.repository, revision: plan.snapshot.revision, components: request.components, manifest: recordURL.path)
            progress(LibraryDownloadEvent(phase: "complete", file: result.path, completedFiles: plan.files.count,
                totalFiles: plan.files.count, completedBytes: totalBytes, totalBytes: totalBytes))
            return result
        } catch { try? FileManager.default.removeItem(at: recordURL); throw error }
    }

    /// Runs only after commitBlob/cachedBlob verified every selected digest.
    /// The native audio preflight independently rechecks the pinned bytes.
    private func preparePinnedLTXAudio(_ request: LibraryDownloadRequest, files: [HubFile], in staging: URL) throws {
        let pin = LibraryRecipe.ltxAudioPin
        guard request.modelID == "ltx-2.5-distilled", request.pinnedVariantID == "distilled-int8-convrot",
              request.provider == .modelscope, request.repository == "Lightricks/LTX-2.5",
              files.contains(where: { $0.path == pin.path && $0.installationPath == pin.path &&
                  $0.size == pin.size && $0.sha256 == pin.sha256 && $0.revision == pin.revision }) else { return }
        let artifact = staging.appendingPathComponent(pin.path)
        let manifest: [String: Any] = [
            "schema": "turbocider-ltx-audio-assets-modelscope-v1", "repository": request.repository,
            "source": ["provider": "modelscope", "endpoint": "https://modelscope.cn",
                "model_id": request.repository, "path": pin.path, "revision": pin.revision,
                "catalog_pin": "distilled-int8-convrot"],
            "artifact": ["filename": artifact.lastPathComponent, "bytes": pin.size, "sha256": pin.sha256!] as [String: Any],
            "components": ["audio_vae_decoder": "audio_vae", "base_vocoder": "vocoder.vocoder",
                "bwe_vocoder": "vocoder.bwe_generator", "mel_stft": "vocoder.mel_stft"],
            "sample_rates": [16000,48000], "channels": 2,
        ]
        try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
            .write(to: artifact.deletingLastPathComponent().appendingPathComponent("ltx-audio.manifest.json"), options: .atomic)
    }
}
