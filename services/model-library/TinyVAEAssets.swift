import Foundation
import Darwin

enum TinyVAESource: String, CaseIterable, Identifiable {
    case huggingface, mirror
    var id: String { rawValue }
    var title: String { self == .mirror ? "Hugging Face 镜像" : "Hugging Face 官方" }
}

protocol PinnedVAEAsset: Sendable, Encodable {
    var id: String { get }
    var title: String { get }
    var repository: String { get }
    var revision: String { get }
    var sourceFile: String { get }
    var size: Int64 { get }
    var sha256: String { get }
    var installationModelID: String { get }
    var filename: String { get }
    var manifestFilename: String { get }
    var hubFile: HubFile { get }
}

extension PinnedVAEAsset {
    func installedPath(in installations: [LibraryInstallation]) -> String? {
        for item in installations.reversed() where item.modelID == installationModelID && item.revision == revision {
            let file = URL(fileURLWithPath: item.path).appendingPathComponent(filename)
            if let values = try? file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
               values.isRegularFile == true, let bytes = values.fileSize, bytes == size {
                return file.path
            }
        }
        return nil
    }
}

struct PrunaVAEAsset: PinnedVAEAsset {
    static let model = PrunaVAEAsset()
    let id = "prunavaed"
    let title = "PrunaVAED · LTX 视频解码器"
    let repository = "PrunaAI/PrunaVAED"
    let revision = "16dbad8c7c3fa0c2da35464a34dc1aaf592e7390"
    let sourceFile = "vae/diffusion_pytorch_model.safetensors"
    let size: Int64 = 1_327_909_418
    let sha256 = "4cbf0cbe6c185514d62c6c58c35dc42d7ea15924f34391e08be12f44bfccdf1d"
    var installationModelID: String { "ltx-prunavaed" }
    var filename: String { "prunavaed.safetensors" }
    var manifestFilename: String { "prunavaed-source.json" }
    var hubFile: HubFile { HubFile(path: sourceFile, size: size, sha256: sha256, revision: revision) }
}

struct TinyVAEAsset: PinnedVAEAsset, Identifiable, Codable {
    let id: String
    let title: String
    let modelID: String
    let repository: String
    let revision: String
    let sourceFile: String
    let size: Int64
    let sha256: String
    var installationModelID: String { "tiny-vae-" + id.replacingOccurrences(of: "_", with: "-") }
    var filename: String { id + ".safetensors" }
    var manifestFilename: String { "tiny-vae-source.json" }
    var hubFile: HubFile {
        HubFile(path: sourceFile, size: size, sha256: sha256, revision: revision)
    }
    static let all: [Self] = [
        .init(
            id: "taef1", title: "TAEF1 · Z-Image", modelID: "z-image-turbo",
            repository: "madebyollin/taef1",
            revision: "b1b2d00e9e440cfbf3dedb34266864da86016ceb",
            sourceFile: "diffusion_pytorch_model.safetensors",
            size: 9_848_636,
            sha256: "47a6c2bff850da04b267cab70fe3553fef57255eb9a8e76852baa0a87850e54d"),
        .init(
            id: "taeqi2_1", title: "TAEQI2.1 · Qwen Image 2.1", modelID: "qwen-image-2.1",
            repository: "madebyollin/taeqi2_1",
            revision: "5d62f11fee0068b4df7bd699ddab685e32174010",
            sourceFile: "taeqi2_1.safetensors",
            size: 30_591_264,
            sha256: "6578b31cc5e336233a2c842eba61b56425bbcac97c7088705f7c7db93291887e"),
    ]
}

/// Pinned public assets, no Python/conversion and no server metadata can change
/// the chosen file/architecture. Uses the same lease, verified content store,
/// atomic installation and index as the ordinary model-library downloader.
typealias TinyVAEDownloader = PinnedVAEDownloader

struct PinnedVAEDownloader: Sendable {
    let store: LibraryStore
    let client: HubClient
    func install<Asset: PinnedVAEAsset>(
        _ asset: Asset,
        progress: @escaping @Sendable (LibraryDownloadEvent) -> Void = { _ in }
    ) async throws -> LibraryInstallation {
        let lease = try store.acquireLease()
        defer { withExtendedLifetime(lease) {} }
        try LibraryStore.validateIdentifier(asset.id)
        try LibraryStore.validateRelativePath(asset.sourceFile)
        try LibraryStore.validateRelativePath(asset.filename)
        try LibraryStore.validateRelativePath(asset.manifestFilename)
        try LibraryStore.validateIdentifier(asset.revision)
        @Sendable func event(_ phase: String, _ bytes: Int64, _ files: Int = 0, file: String? = nil)
        {
            progress(
                LibraryDownloadEvent(
                    phase: phase, file: file ?? asset.filename,
                    completedFiles: files, totalFiles: 1, completedBytes: bytes,
                    totalBytes: asset.size))
        }
        event("resolving", 0)
        for item in try store.read().installations.reversed()
        where item.modelID == asset.installationModelID && item.revision == asset.revision {
            let path = URL(fileURLWithPath: item.path).appendingPathComponent(asset.filename)
            if FileManager.default.fileExists(atPath: path.path),
                try path.resourceValues(forKeys: [.fileSizeKey]).fileSize == Int(asset.size),
                try LibraryStore.sha256(path) == asset.sha256
            {
                try Task.checkCancellation()
                event("complete", asset.size, 1, file: item.path)
                return item
            }
        }
        let downloadStaging = try store.makeDownloadStaging()
        let staging = downloadStaging.directory
        defer { downloadStaging.cleanUp() }
        let cached = try store.managedDirectory("blobs").appendingPathComponent(asset.sha256)
        var info = stat()
        let hasCache = lstat(cached.path, &info) == 0
        if hasCache {
            guard (info.st_mode & S_IFMT) == S_IFREG, cached.resolvingSymlinksInPath().path == cached.path else {
                throw LibraryFailure(message: "VAE 缓存损坏；原文件已保留，请检查模型库。")
            }
        } else if errno != ENOENT {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        let blob: URL
        if hasCache, info.st_size == asset.size, try LibraryStore.sha256(cached) == asset.sha256 {
            blob = cached
        } else {
            let capacity =
                try FileManager.default.attributesOfFileSystem(forPath: store.root.path)[
                    .systemFreeSize] as? NSNumber
            guard let capacity, capacity.int64Value > asset.size + (16 << 20) else {
                throw LibraryFailure(message: "没有足够空间下载 VAE。")
            }
            let temporary = staging.appendingPathComponent(".download")
            try await client.download(
                asset.hubFile, repository: asset.repository, destination: temporary
            ) { bytes, _ in
                event("downloading", min(bytes, asset.size))
            }
            try Task.checkCancellation()
            event("verifying", asset.size)
            blob = try store.commitBlob(
                temporary: temporary, expectedSize: asset.size, expectedSHA256: asset.sha256)
        }
        try Task.checkCancellation()
        try LibraryStore.linkBlob(blob, at: asset.filename, in: staging)
        let manifest = staging.appendingPathComponent(asset.manifestFilename)
        try JSONEncoder().encode(asset).write(to: manifest, options: .withoutOverwriting)
        try Task.checkCancellation()
        let item = try store.publish(
            staging: staging, modelID: asset.installationModelID, name: asset.title,
            provider: client.endpoint.host ?? "huggingface", repository: asset.repository,
            revision: asset.revision, components: [:])
        event("complete", asset.size, 1, file: item.path)
        return item
    }
}
