import Foundation
import CryptoKit
import Darwin

struct LibraryFailure: Error, LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

struct LibraryComponent: Codable, Sendable, Equatable {
    var path: String
    /// Semantic identity is explicit: a directory name is not compatibility proof.
    var compatibility: String
}

struct LibraryInstallation: Codable, Identifiable, Sendable {
    var id: String
    var modelID: String
    var name: String
    var path: String
    var managed: Bool
    var provider: String?
    var repository: String?
    var revision: String?
    var manifest: String?
    var components: [String: LibraryComponent]
    var createdAt: Date
}

struct LoRAManifest: Decodable, Sendable {
    struct Artifact: Decodable, Sendable {
        let path: String
        let sha256: String
    }
    struct Target: Codable, Equatable, Sendable {
        let modelID: String
        let variants: [String]?
        let weightFormats: [String]?
    }
    let kind: String
    let schemaVersion: Int
    let id: String
    let version: String
    let name: String
    let artifact: Artifact
    let targets: [Target]
    let component: String
    let defaultStrength: Double
}

struct LibraryLoRA: Codable, Identifiable, Sendable, Equatable {
    var id: String
    var modelID: String
    var path: String
    var name: String
    var manifestID: String? = nil
    var version: String? = nil
    var artifactSHA256: String? = nil
    var targets: [LoRAManifest.Target]? = nil
    var component: String? = nil
    var defaultStrength: Double? = nil

    var modelIDs: [String] { targets?.map(\.modelID) ?? [modelID] }

    func isCompatible(modelID: String, variant: String?, weightFormat: String?) -> Bool {
        guard let targets else { return self.modelID == modelID }
        return targets.contains { target in
            target.modelID == modelID &&
                (target.variants?.contains(variant ?? "") ?? true) &&
                (target.weightFormats?.contains(weightFormat ?? "") ?? true)
        }
    }

    func verifyArtifact() throws {
        guard let digest = artifactSHA256 else { return }
        let url = URL(fileURLWithPath: path)
        guard url.resolvingSymlinksInPath().path == url.path, try LibraryStore.sha256(url) == digest else {
            throw LibraryFailure(message: "LoRA 文件校验失败，请重新导入清单。")
        }
    }
}
struct LibraryIndex: Codable, Sendable {
    var schemaVersion = 1
    var installations: [LibraryInstallation] = []
    var loras: [LibraryLoRA]? = nil
    var anePartitions: [LibraryANEPartition]? = nil
}

/// An OS lock, not a stale timestamp file. A crashed process releases the lease.
/// One writer is permitted across the App and all CLI processes.
final class LibraryLease: @unchecked Sendable {
    private let descriptor: Int32
    init(_ file: URL) throws {
        descriptor = Darwin.open(file.path, O_CREAT | O_RDWR | O_NOFOLLOW, 0o600)
        guard descriptor >= 0 else { throw LibraryFailure(message: "Cannot open model-library lock.") }
        guard flock(descriptor, LOCK_EX | LOCK_NB) == 0 else {
            Darwin.close(descriptor)
            throw LibraryFailure(message: "Model library is busy in another App or CLI operation.")
        }
    }
    deinit { flock(descriptor, LOCK_UN); Darwin.close(descriptor) }
}

/// The same Foundation implementation is compiled into the native library helper
/// used by App and CLI. It does not depend on Python, MLX or a visible GPU.
struct LibraryStore: Sendable {
    struct DownloadStaging {
        let directory: URL
        fileprivate let marker: URL

        func cleanUp() {
            let manager = FileManager.default
            try? manager.removeItem(at: directory)
            var info = stat()
            if lstat(directory.path, &info) == -1, errno == ENOENT {
                try? manager.removeItem(at: marker)
            }
        }
    }

    let root: URL
    private var indexURL: URL { root.appendingPathComponent("library.json") }

    static var defaultRoot: URL {
        if let path = ProcessInfo.processInfo.environment["TURBOCIDER_MODEL_LIBRARY"], !path.isEmpty {
            return URL(fileURLWithPath: path, isDirectory: true)
        }
        if let data = try? Data(contentsOf: LibrarySettings.file),
           let settings = try? JSONDecoder().decode(LibrarySettings.self, from: data), settings.modelRoot.hasPrefix("/") {
            return URL(fileURLWithPath: settings.modelRoot, isDirectory: true)
        }
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("TurboCider/Models", isDirectory: true)
    }

    init(root: URL = LibraryStore.defaultRoot, createIfMissing: Bool = true) throws {
        self.root = root.standardizedFileURL.resolvingSymlinksInPath()
        if createIfMissing { try FileManager.default.createDirectory(at: self.root, withIntermediateDirectories: true) }
    }

    func acquireLease() throws -> LibraryLease {
        try LibraryLease(root.appendingPathComponent(".library.lock"))
    }

    func read() throws -> LibraryIndex {
        guard let data = try LibraryMetadataFile.read(indexURL) else { return LibraryIndex() }
        let value = try JSONDecoder().decode(LibraryIndex.self, from: data)
        guard value.schemaVersion == 1 else { throw LibraryFailure(message: "Unsupported model-library schema.") }
        guard Set(value.installations.map(\.id)).count == value.installations.count else {
            throw LibraryFailure(message: "Duplicate installation IDs in model library.")
        }
        return value
    }

    // Caller holds a library lease for all index mutations.
    func write(_ index: LibraryIndex) throws {
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(index).write(to: indexURL, options: .atomic)
    }

    /// Record an existing directory. Registration never copies or removes it.
    @discardableResult func register(modelID: String, path: URL, name: String? = nil,
                                    components: [String: LibraryComponent] = [:],
                                    validateFiles: Bool = false) throws -> LibraryInstallation {
        let lease = try acquireLease(); defer { withExtendedLifetime(lease) {} }
        try Self.validateIdentifier(modelID)
        let canonical = path.standardizedFileURL.resolvingSymlinksInPath()
        let isDirectory = try canonical.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true
        if ["real-esrgan-x2plus", "real-esrgan-x4plus"].contains(modelID) {
            let ext = canonical.pathExtension.lowercased()
            guard (isDirectory && ["mlpackage", "mlmodelc"].contains(ext)) || (!isDirectory && ext == "mlmodel") else {
                throw LibraryFailure(message: "请选择解压后的 Core ML 模型（.mlpackage、.mlmodelc 或 .mlmodel），不能登记 ZIP。")
            }
            if ext == "mlpackage", !FileManager.default.fileExists(atPath: canonical.appendingPathComponent("Manifest.json").path) {
                throw LibraryFailure(message: "Core ML 模型包缺少 Manifest.json，请重新解压。")
            }
        } else {
            guard isDirectory else { throw LibraryFailure(message: "Choose an existing model directory.") }
            if validateFiles, let issue = InstallationInspection.inspect(modelID: modelID, root: canonical)
                .firstBlockingIssue(allowUnsupported: true) {
                throw LibraryFailure(message: "无法使用此安装：\(issue.path) · \(issue.message)")
            }
        }
        for (key, component) in components {
            try Self.validateRelativePath(key)
            guard !component.compatibility.isEmpty, FileManager.default.fileExists(atPath: component.path) else {
                throw LibraryFailure(message: "Shared component is missing or has no compatibility identity: \(key)")
            }
        }
        var index = try read()
        if let existing = index.installations.first(where: { $0.modelID == modelID && $0.path == canonical.path }) { return existing }
        let installation = LibraryInstallation(id: UUID().uuidString, modelID: modelID,
            name: name ?? canonical.lastPathComponent, path: canonical.path, managed: false,
            components: components, createdAt: Date())
        index.installations.append(installation); try write(index)
        return installation
    }

    @discardableResult func registerLoRA(modelID: String, path: URL) throws -> LibraryLoRA {
        let lease = try acquireLease(); defer { withExtendedLifetime(lease) {} }
        try Self.validateIdentifier(modelID)
        let canonical = path.standardizedFileURL.resolvingSymlinksInPath()
        guard canonical.pathExtension == "safetensors",
              try canonical.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
            throw LibraryFailure(message: "请选择存在的 .safetensors LoRA 文件。")
        }
        var index = try read()
        if let existing = index.loras?.first(where: { $0.modelID == modelID && $0.path == canonical.path }) { return existing }
        let item = LibraryLoRA(id: UUID().uuidString, modelID: modelID, path: canonical.path, name: canonical.lastPathComponent)
        index.loras = (index.loras ?? []) + [item]
        try write(index)
        return item
    }

    @discardableResult func importLoRA(manifest manifestURL: URL) throws -> LibraryLoRA {
        let file = manifestURL.standardizedFileURL.resolvingSymlinksInPath()
        let size = try file.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
        guard size.isRegularFile == true, let bytes = size.fileSize, (1...64_000).contains(bytes) else {
            throw LibraryFailure(message: "请选择小于 64 KB 的 LoRA 清单。")
        }
        let manifest = try JSONDecoder().decode(LoRAManifest.self, from: Data(contentsOf: file))
        try Self.validateIdentifier(manifest.id)
        try Self.validateRelativePath(manifest.artifact.path)
        let digest = manifest.artifact.sha256.lowercased()
        guard manifest.kind == "turbocider.lora", manifest.schemaVersion == 1,
              manifest.version.utf8.count <= 32, manifest.version.range(of: #"^\d+\.\d+\.\d+$"#, options: .regularExpression) != nil,
              (1...96).contains(manifest.name.trimmingCharacters(in: .whitespacesAndNewlines).count),
              ["transformer", "text_encoder"].contains(manifest.component),
              manifest.defaultStrength.isFinite, (-8...8).contains(manifest.defaultStrength),
              digest.range(of: #"^[0-9a-f]{64}$"#, options: .regularExpression) != nil,
              (1...16).contains(manifest.targets.count),
              Set(manifest.targets.map(\.modelID)).count == manifest.targets.count else {
            throw LibraryFailure(message: "LoRA 清单的版本、目标或默认设置无效。")
        }
        for target in manifest.targets {
            try Self.validateIdentifier(target.modelID)
            for list in [target.variants, target.weightFormats].compactMap({ $0 }) {
                guard !list.isEmpty, list.count <= 16, Set(list).count == list.count else {
                    throw LibraryFailure(message: "LoRA 目标的变体或权重格式无效。")
                }
                try list.forEach(Self.validateIdentifier)
            }
        }
        let sourceDir = file.deletingLastPathComponent()
        let source = sourceDir.appendingPathComponent(manifest.artifact.path)
        let sourceMeta = try source.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        guard source.resolvingSymlinksInPath().path == source.path, source.pathExtension == "safetensors",
              sourceMeta.isRegularFile == true, let artifactBytes = sourceMeta.fileSize,
              (16...(16 << 30)).contains(artifactBytes) else {
            throw LibraryFailure(message: "LoRA 权重必须是清单目录下的普通 .safetensors 文件。")
        }
        let id = "manifest.\(manifest.id)@\(manifest.version)"
        let lease = try acquireLease(); defer { withExtendedLifetime(lease) {} }
        var index = try read()
        let existing = index.loras?.first { $0.id == id }
        let destination = try managedDirectory("loras").appendingPathComponent(digest, isDirectory: true)
        let artifactName = existing.map { URL(fileURLWithPath: $0.path).lastPathComponent } ?? source.lastPathComponent
        let artifact = destination.appendingPathComponent(artifactName)
        let item = existing ?? LibraryLoRA(id: id, modelID: manifest.targets[0].modelID, path: artifact.path, name: manifest.name,
            manifestID: manifest.id, version: manifest.version, artifactSHA256: digest, targets: manifest.targets,
            component: manifest.component, defaultStrength: manifest.defaultStrength)
        if let existing {
            let versionConflict = LibraryFailure(message: "这个 LoRA ID 和版本已存在，请为变化后的清单使用新版本。")
            guard existing.artifactSHA256 == digest, existing.targets == manifest.targets, existing.component == manifest.component,
                  existing.defaultStrength == manifest.defaultStrength, existing.name == manifest.name else { throw versionConflict }
            if FileManager.default.fileExists(atPath: existing.path) {
                guard try Self.sha256(source) == digest else { throw versionConflict }
                try existing.verifyArtifact()
                return existing
            }
            // Restore the registered file so saved drafts and compatibility metadata remain valid.
            guard existing.path == artifact.path else {
                throw LibraryFailure(message: "已登记的 LoRA 路径不属于当前模型库。")
            }
        }
        let destinationExisted = FileManager.default.fileExists(atPath: destination.path)
        var createdDestination = false
        var published = false
        defer {
            if createdDestination && !published { try? FileManager.default.removeItem(at: destination) }
        }
        if destinationExisted {
            guard destination.resolvingSymlinksInPath().path == destination.path,
                  try destination.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true else {
                throw LibraryFailure(message: "模型库 LoRA 目录无效。")
            }
        } else {
            try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: false)
            createdDestination = true
        }
        let alreadyPresent = FileManager.default.fileExists(atPath: artifact.path)
        if !alreadyPresent {
            let temp = destination.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: temp) }
            try FileManager.default.copyItem(at: source, to: temp)
            guard try Self.sha256(temp) == digest else { throw LibraryFailure(message: "LoRA 权重与清单 SHA-256 不一致。") }
            try Self.validateLoRASafeTensors(temp)
            try FileManager.default.setAttributes([.posixPermissions: 0o444], ofItemAtPath: temp.path)
            try FileManager.default.moveItem(at: temp, to: artifact)
        } else {
            try item.verifyArtifact()
            guard try Self.sha256(source) == digest else { throw LibraryFailure(message: "LoRA 权重与清单 SHA-256 不一致。") }
        }
        if existing == nil {
            index.loras = (index.loras ?? []) + [item]
            do { try write(index) }
            catch {
                if !alreadyPresent { try? FileManager.default.removeItem(at: artifact) }
                throw error
            }
        }
        published = true
        return item
    }

    private static func validateLoRASafeTensors(_ file: URL) throws {
        let invalid = LibraryFailure(message: "文件不包含有效的 LoRA Safetensors 张量。")
        let handle = try FileHandle(forReadingFrom: file); defer { try? handle.close() }
        guard let length = try handle.read(upToCount: 8), length.count == 8 else { throw invalid }
        let headerBytes = length.enumerated().reduce(UInt64(0)) { $0 | (UInt64($1.element) << ($1.offset * 8)) }
        guard (2...(32 << 20)).contains(headerBytes), let header = try handle.read(upToCount: Int(headerBytes)),
              header.count == headerBytes, let map = try JSONSerialization.jsonObject(with: header) as? [String: Any] else { throw invalid }
        let total = try handle.seekToEnd()
        guard total > headerBytes + 8 else { throw invalid }
        let payload = total - headerBytes - 8
        var regions: [Range<UInt64>] = []
        var down = false, up = false
        let supportedBytes: [String: UInt64] = ["F16": 2, "BF16": 2, "F32": 4, "F64": 8,
            "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8, "U16": 2, "U32": 4, "U64": 8, "BOOL": 1,
            "F8_E4M3": 1, "F8_E5M2": 1]
        for (key, value) in map where key != "__metadata__" {
            guard let entry = value as? [String: Any], let offsets = entry["data_offsets"] as? [UInt64], offsets.count == 2,
                  let shape = entry["shape"] as? [UInt64], shape.count <= 8,
                  let dtype = entry["dtype"] as? String, let width = supportedBytes[dtype],
                  offsets[0] <= offsets[1], offsets[1] <= payload else { throw invalid }
            var expected = width
            for dimension in shape {
                let product = expected.multipliedReportingOverflow(by: dimension)
                guard !product.overflow else { throw invalid }
                expected = product.partialValue
            }
            guard expected == offsets[1] - offsets[0] else { throw invalid }
            regions.append(offsets[0]..<offsets[1])
            let name = key.lowercased()
            down = down || name.contains("lora_a") || name.contains("lora_down") || name.hasSuffix(".lora.a")
            up = up || name.contains("lora_b") || name.contains("lora_up") || name.hasSuffix(".lora.b")
        }
        let ordered = regions.sorted { ($0.lowerBound, $0.upperBound) < ($1.lowerBound, $1.upperBound) }
        guard down, up, ordered.first?.lowerBound == 0, ordered.last?.upperBound == payload,
              zip(ordered, ordered.dropFirst()).allSatisfy({ $0.upperBound == $1.lowerBound }) else { throw invalid }
    }

    func unregisterLoRA(id: String) throws {
        let lease = try acquireLease(); defer { withExtendedLifetime(lease) {} }
        var index = try read()
        index.loras = (index.loras ?? []).filter { $0.id != id }
        try write(index)
    }

    /// Remove only the registration. Both external and managed bytes are retained.
    func unregister(id: String) throws {
        let lease = try acquireLease(); defer { withExtendedLifetime(lease) {} }
        var index = try read()
        guard index.installations.contains(where: { $0.id == id }) else { throw LibraryFailure(message: "Unknown installation.") }
        index.installations.removeAll { $0.id == id }; try write(index)
    }

    /// Called while the caller holds a lease, after every artifact is verified.
    /// Staging is private to the library; atomic rename publishes complete models.
    func publish(staging: URL, modelID: String, name: String, provider: String,
                 repository: String, revision: String,
                 components: [String: LibraryComponent], manifest: String? = nil) throws -> LibraryInstallation {
        try Self.validateIdentifier(modelID)
        guard staging.deletingLastPathComponent().standardizedFileURL.path == root.appendingPathComponent("staging").standardizedFileURL.path,
              staging.resolvingSymlinksInPath().path == staging.standardizedFileURL.path,
              try staging.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true else {
            throw LibraryFailure(message: "Installation staging must belong to the model library.")
        }
        var index = try read()
        let id = UUID().uuidString
        let parent = try managedDirectory("installations")
        let destination = parent.appendingPathComponent(id)
        try FileManager.default.moveItem(at: staging, to: destination)
        let installation = LibraryInstallation(id: id, modelID: modelID, name: name,
            path: destination.path, managed: true, provider: provider, repository: repository,
            revision: revision, manifest: manifest, components: components, createdAt: Date())
        index.installations.append(installation)
        do { try write(index) }
        catch {
            // Roll back only this operation's new directory, never another model.
            try? FileManager.default.moveItem(at: destination, to: staging)
            throw error
        }
        return installation
    }

    func managedDirectory(_ name: String) throws -> URL {
        try Self.validateIdentifier(name)
        let value = root.appendingPathComponent(name, isDirectory: true)
        if FileManager.default.fileExists(atPath: value.path) {
            guard value.resolvingSymlinksInPath().standardizedFileURL.path == value.standardizedFileURL.path else {
                throw LibraryFailure(message: "Managed library directories cannot be symlinks: \(name)")
            }
        }
        try FileManager.default.createDirectory(at: value, withIntermediateDirectories: true)
        return value
    }

    /// Caller holds the library lease. A private sidecar identifies abandoned downloads.
    func makeDownloadStaging() throws -> DownloadStaging {
        let parent = try managedDirectory("staging")
        let manager = FileManager.default
        let markerPrefix = ".download-"
        for marker in try manager.contentsOfDirectory(at: parent, includingPropertiesForKeys: nil) {
            let name = marker.lastPathComponent
            guard name.hasPrefix(markerPrefix), UUID(uuidString: String(name.dropFirst(markerPrefix.count))) != nil else { continue }
            var info = stat()
            guard lstat(marker.path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG, info.st_size == 0 else { continue }
            let directory = parent.appendingPathComponent(String(name.dropFirst()), isDirectory: true)
            if lstat(directory.path, &info) == 0 {
                guard (info.st_mode & S_IFMT) == S_IFDIR else { continue }
            } else if errno != ENOENT {
                continue
            }
            // A killed worker cannot run its defer, but it no longer holds the lease.
            DownloadStaging(directory: directory, marker: marker).cleanUp()
        }
        let name = "download-" + UUID().uuidString
        let staging = DownloadStaging(directory: parent.appendingPathComponent(name, isDirectory: true),
                                      marker: parent.appendingPathComponent("." + name))
        try Data().write(to: staging.marker, options: .withoutOverwriting)
        do { try manager.createDirectory(at: staging.directory, withIntermediateDirectories: false) }
        catch { try? manager.removeItem(at: staging.marker); throw error }
        return staging
    }

    static func validateIdentifier(_ value: String) throws {
        guard !value.isEmpty, value.count <= 160,
              value.range(of: "^[A-Za-z0-9][A-Za-z0-9._-]*$", options: .regularExpression) != nil,
              value != ".", value != ".." else { throw LibraryFailure(message: "Invalid library identifier.") }
    }

    static func validateRelativePath(_ value: String) throws {
        let parts = value.split(separator: "/", omittingEmptySubsequences: false)
        guard !parts.isEmpty, value.utf8.count < 4096, !value.contains("\\"),
              !value.unicodeScalars.contains(where: { CharacterSet.controlCharacters.contains($0) }),
              parts.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." }) else {
            throw LibraryFailure(message: "Unsafe repository-relative path.")
        }
    }

    /// Streaming SHA-256 avoids mapping multi-gigabyte weight files into memory.
    static func sha256(_ file: URL) throws -> String {
        try Task.checkCancellation()
        let handle = try FileHandle(forReadingFrom: file); defer { try? handle.close() }
        var hash = SHA256()
        while let data = try handle.read(upToCount: 4 * 1024 * 1024), !data.isEmpty {
            try Task.checkCancellation()
            hash.update(data: data)
        }
        try Task.checkCancellation()
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Commit downloaded bytes to the content store; link snapshots to one copy.
    /// The caller must hold a lease. Known hashes allow reuse across providers.
    func commitBlob(temporary: URL, expectedSize: Int64, expectedSHA256: String?) throws -> URL {
        let size = try temporary.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? -1
        guard expectedSize >= 0, size == expectedSize else { throw LibraryFailure(message: "Downloaded file size does not match repository metadata.") }
        let hash = try Self.sha256(temporary)
        if let expectedSHA256, expectedSHA256.lowercased() != hash {
            throw LibraryFailure(message: "Downloaded file failed SHA-256 verification.")
        }
        let destination = try managedDirectory("blobs").appendingPathComponent(hash)
        if FileManager.default.fileExists(atPath: destination.path) {
            var existing = stat()
            guard lstat(destination.path, &existing) == 0, (existing.st_mode & S_IFMT) == S_IFREG,
                  destination.resolvingSymlinksInPath().path == destination.path else {
                throw LibraryFailure(message: "Existing content-store blob is corrupt.")
            }
            if try Self.sha256(destination) == hash {
                try FileManager.default.removeItem(at: temporary)
            } else {
                // Replace only the cache entry. Published snapshots hard-link the old inode.
                try FileManager.default.setAttributes([.posixPermissions: 0o444], ofItemAtPath: temporary.path)
                guard Darwin.rename(temporary.path, destination.path) == 0 else {
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
            }
        } else {
            try FileManager.default.moveItem(at: temporary, to: destination)
            try FileManager.default.setAttributes([.posixPermissions: 0o444], ofItemAtPath: destination.path)
        }
        return destination
    }

    /// Downloaded snapshots must contain regular files: MLX skips file symlinks.
    /// Blobs and staging share the library filesystem, so hard links retain deduplication.
    static func linkBlob(_ source: URL, at relative: String, in staging: URL) throws {
        let destination = try linkDestination(at: relative, in: staging)
        var info = stat()
        guard lstat(source.path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG,
              source.resolvingSymlinksInPath().path == source.standardizedFileURL.path else {
            throw LibraryFailure(message: "Content-store blob must be a regular file without symlinks.")
        }
        try FileManager.default.linkItem(at: source, to: destination)
    }

    /// Explicitly selected compatible local components remain directory links.
    static func link(_ source: URL, at relative: String, in staging: URL) throws {
        let destination = try linkDestination(at: relative, in: staging)
        guard FileManager.default.fileExists(atPath: source.path) else { throw LibraryFailure(message: "Shared artifact no longer exists.") }
        try FileManager.default.createSymbolicLink(at: destination, withDestinationURL: source.resolvingSymlinksInPath())
    }

    /// Reject ancestor symlinks, including collisions with an earlier component.
    private static func linkDestination(at relative: String, in staging: URL) throws -> URL {
        try validateRelativePath(relative)
        let destination = staging.appendingPathComponent(relative)
        var ancestor = destination.deletingLastPathComponent()
        while ancestor.path != staging.path {
            guard ancestor.path.hasPrefix(staging.path + "/"), ancestor.resolvingSymlinksInPath().path == ancestor.path else {
                throw LibraryFailure(message: "Artifact path crosses a component link.")
            }
            ancestor.deleteLastPathComponent()
        }
        try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        return destination
    }
}
