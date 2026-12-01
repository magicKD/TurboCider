import Foundation

actor PoseStudioAssets {
    enum Asset: String, CaseIterable, Sendable {
        case mannequin, adapter, adultAdapter

        var filename: String {
            switch self {
            case .mannequin: "pose_studio_makehuman.v2.bin.gz"
            case .adapter: "VNCCS_QI2_PoseStudioV3.safetensors"
            case .adultAdapter: "NSFW Qwen Lora.safetensors"
            }
        }
        var bytes: Int64 {
            switch self {
            case .mannequin: 37_857_679
            case .adapter: 159_436_400
            case .adultAdapter: 159_436_456
            }
        }
        var sha256: String {
            switch self {
            case .mannequin: "76adfddc9a98ecd89e5b4a334911e65469fc77939e3fb0500832ab9e2a1baec9"
            case .adapter: "52d63d76658f8098469e0346d287d88ad8e5ba6f76bb17ccfe57c7357bcbbdbb"
            case .adultAdapter: "c29f503f3515877882fd6b10f6849c78a4f2337c09021f4bd4b93d060c311aea"
            }
        }
        var registration: (id: String, version: String, title: String)? {
            switch self {
            case .mannequin: nil
            case .adapter: (PoseStudioAssets.adapterManifestID, PoseStudioAssets.adapterVersion, "VNCCS PoseStudio V3")
            case .adultAdapter: ("org.turbocider.people-studio-adult", "1.0.0", "f23gg NSFW Qwen Image 2.1")
            }
        }
        var libraryID: String? { registration.map { "manifest.\($0.id)@\($0.version)" } }
        var source: URL {
            switch self {
            case .mannequin:
                URL(string: "https://raw.githubusercontent.com/AHEKOT/ComfyUI_VNCCS_Utils/fffc6ed4be5ee4e221f0cc2bce1dedcc062e0c89/web/pose_studio/assets/\(filename)")!
            case .adapter:
                URL(string: "https://huggingface.co/MIUProject/VNCCS_PoseStudio_QI2.1/resolve/7bec8407e327be44d0b5dd75adb43341fe6919a4/\(filename)?download=true")!
            case .adultAdapter:
                URL(string: "https://huggingface.co/f23gg/NSFW-LORA-Qwen-Image-2.1/resolve/ed1acb15578a4d16d26032e8b8c10ca439843ecf/NSFW%20Qwen%20Lora.safetensors?download=true")!
            }
        }
    }

    struct Status: Encodable, Sendable {
        var phase: String
        var bytes: Int64
        let total: Int64
        var error: String? = nil
    }

    static let rigPath = "pose_studio/assets/pose_studio_makehuman.v2.bin.gz"
    static let workerScripts = ["pose_studio/morph_worker.js", "pose_studio/morph_runtime.mjs"]
    static let adapterManifestID = "org.turbocider.pose-studio-v3"
    static let adapterVersion = "3.0.0"
    static let adapterID = Asset.adapter.libraryID!
    static let adultAdapterID = Asset.adultAdapter.libraryID!
    static let editorPrefix = "pose-editor/"

    typealias Transfer = @Sendable (Asset, @escaping @Sendable (Int64, Int64) -> Void) async throws -> URL
    private let directory: URL
    private let transfer: Transfer
    private var tasks: [Asset: (id: UUID, task: Task<Void, Never>)] = [:]
    private var statuses: [Asset: Status] = [:]

    init(directory: URL, transfer: Transfer? = nil) {
        self.directory = directory
        self.transfer = transfer ?? { asset, progress in try await Self.download(asset, progress: progress) }
    }

    func rigFile() -> URL? {
        let candidate = directory.appendingPathComponent(Asset.mannequin.filename)
        return Self.matchesSize(candidate, asset: .mannequin) ? candidate : nil
    }

    private func installed(_ asset: Asset) -> Bool {
        if asset == .mannequin { return rigFile() != nil }
        let item = (try? LibraryStore(createIfMissing: false).read())?.loras?.first {
            $0.id == asset.libraryID && $0.artifactSHA256 == asset.sha256
        }
        return item.map { Self.matchesSize(URL(fileURLWithPath: $0.path), asset: asset) } ?? false
    }

    func status() -> [String: Status] {
        Dictionary(uniqueKeysWithValues: Asset.allCases.map { asset in
            let result: Status
            if let pending = statuses[asset], tasks[asset] != nil {
                result = pending
            } else if installed(asset) {
                result = Status(phase: "ready", bytes: asset.bytes, total: asset.bytes)
            } else {
                result = statuses[asset] ?? Status(phase: "missing", bytes: 0, total: asset.bytes)
            }
            return (asset.rawValue, result)
        })
    }

    func start(_ asset: Asset) {
        guard tasks[asset] == nil, !installed(asset) else { return }
        let id = UUID()
        statuses[asset] = Status(phase: "downloading", bytes: 0, total: asset.bytes)
        tasks[asset] = (id, Task { await install(asset, id: id) })
    }

    func cancel(_ asset: Asset) {
        guard let download = tasks[asset] else { return }
        statuses[asset]?.phase = "cancelling"
        download.task.cancel()
    }

    private func report(_ asset: Asset, id: UUID, bytes: Int64) {
        guard tasks[asset]?.id == id, var state = statuses[asset], state.phase == "downloading" else { return }
        state.bytes = min(asset.bytes, max(state.bytes, bytes))
        statuses[asset] = state
    }

    private func install(_ asset: Asset, id: UUID) async {
        defer { tasks[asset] = nil }
        do {
            let temporary = try await transfer(asset) { [weak self] bytes, _ in
                Task { await self?.report(asset, id: id, bytes: bytes) }
            }
            defer { try? FileManager.default.removeItem(at: temporary) }
            try Task.checkCancellation()
            statuses[asset] = Status(phase: "verifying", bytes: asset.bytes, total: asset.bytes)
            try await publish(asset, temporary: temporary)
            statuses[asset] = nil
        } catch is CancellationError {
            statuses[asset] = nil
        } catch {
            statuses[asset] = Task.isCancelled ? nil : Status(phase: "failed", bytes: 0, total: asset.bytes,
                error: error.localizedDescription)
        }
    }

    private func publish(_ asset: Asset, temporary: URL) async throws {
        let directory = self.directory
        let work = Task.detached(priority: .utility) {
            guard Self.matchesSize(temporary, asset: asset), try LibraryStore.sha256(temporary) == asset.sha256 else {
                throw LibraryFailure(message: "下载文件校验失败，请重试。")
            }
            try Task.checkCancellation()
            let fm = FileManager.default
            if asset == .mannequin {
                try fm.createDirectory(at: directory, withIntermediateDirectories: true)
                // Stage beside the destination so publishing is a same-volume rename.
                let staged = directory.appendingPathComponent("partial-\(UUID().uuidString)")
                defer { try? fm.removeItem(at: staged) }
                try fm.copyItem(at: temporary, to: staged)
                try Task.checkCancellation()
                let target = directory.appendingPathComponent(asset.filename)
                if fm.fileExists(atPath: target.path) {
                    _ = try fm.replaceItemAt(target, withItemAt: staged)
                } else {
                    try fm.moveItem(at: staged, to: target)
                }
            } else if let registration = asset.registration {
                let staging = fm.temporaryDirectory.appendingPathComponent("tc-mini-app-lora-\(UUID().uuidString)", isDirectory: true)
                try fm.createDirectory(at: staging, withIntermediateDirectories: false)
                defer { try? fm.removeItem(at: staging) }
                try fm.moveItem(at: temporary, to: staging.appendingPathComponent(asset.filename))
                let manifest = staging.appendingPathComponent("adapter.tclora.json")
                let document: [String: Any] = [
                    "kind": "turbocider.lora", "schemaVersion": 1, "id": registration.id,
                    "version": registration.version, "name": registration.title,
                    "artifact": ["path": asset.filename, "sha256": asset.sha256],
                    "targets": [["modelID": "qwen-image-2.1", "variants": ["qwen-image-2.1-turbo"],
                                 "weightFormats": ["int8-convrot"]]],
                    "component": "transformer", "defaultStrength": 1.0
                ]
                try JSONSerialization.data(withJSONObject: document).write(to: manifest)
                try Task.checkCancellation()
                _ = try LibraryStore().importLoRA(manifest: manifest)
            }
        }
        try await withTaskCancellationHandler {
            try await work.value
        } onCancel: {
            work.cancel()
        }
    }

    private static func matchesSize(_ file: URL, asset: Asset) -> Bool {
        guard let values = try? file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]),
              values.isRegularFile == true, values.isSymbolicLink == false, let size = values.fileSize else { return false }
        return Int64(size) == asset.bytes
    }

    private static func download(_ asset: Asset, progress: @escaping @Sendable (Int64, Int64) -> Void) async throws -> URL {
        let config = URLSessionConfiguration.ephemeral
        config.httpShouldSetCookies = false
        config.timeoutIntervalForRequest = 45
        config.timeoutIntervalForResource = 1_800
        let delegate = HubTransferDelegate(progress: progress)
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        let (file, response) = try await delegate.download(URLRequest(url: asset.source), using: session)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            try? FileManager.default.removeItem(at: file)
            throw LibraryFailure(message: "资源下载失败，请检查连接后重试。")
        }
        return file
    }
}
