import Foundation
import Combine
import Darwin

enum LibraryTool {
    static func metadataDeadline(for arguments: [String]) -> Duration? {
        switch arguments.first {
        case "download", "download-tiny", "download-vae": return nil
        case "import" where arguments.dropFirst(2).contains("--validate-installations"): return nil
        case "plan": return .seconds(180)
        default: return .seconds(20)
        }
    }

    static func run(_ arguments: [String], payload: Data? = nil, executable: URL? = nil,
                    progress: @escaping @Sendable (LibraryDownloadEvent) -> Void = { _ in }) async throws -> Data {
        let worker = Task.detached(priority: .utility) { () throws -> Data in
            let fm = FileManager.default
            let directory = fm.temporaryDirectory.appendingPathComponent("tc-library-ui-\(UUID())")
            try fm.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? fm.removeItem(at: directory) }
            let request = directory.appendingPathComponent("request.json")
            if let payload { try payload.write(to: request) }
            let output = directory.appendingPathComponent("output.json"), error = directory.appendingPathComponent("events.jsonl")
            fm.createFile(atPath: output.path, contents: nil); fm.createFile(atPath: error.path, contents: nil)
            let stdout = try FileHandle(forWritingTo: output), stderr = try FileHandle(forWritingTo: error)
            let reader = try FileHandle(forReadingFrom: error)
            defer { try? stdout.close(); try? stderr.close(); try? reader.close() }
            let process = Process()
            process.executableURL = executable ?? Bundle.main.executableURL?.deletingLastPathComponent().appendingPathComponent("turbocider-library")
            process.arguments = arguments.map { $0 == "{request}" ? request.path : $0 }
            process.standardOutput = stdout; process.standardError = stderr
            var environment = ProcessInfo.processInfo.environment
            environment["TURBOCIDER_LIBRARY_PARENT_PID"] = String(getpid()); process.environment = environment
            try Task.checkCancellation(); try process.run()
            defer { if process.isRunning { kill(process.processIdentifier, SIGKILL) } }
            var pending = Data(), failure = "模型库操作失败。"
            func report(_ line: Data) {
                if let event = try? JSONDecoder().decode(LibraryDownloadEvent.self, from: line) { progress(event) }
                else if let value = try? JSONSerialization.jsonObject(with: line) as? [String: Any], let message = value["error"] as? String { failure = message }
                else if !line.isEmpty { failure = String(decoding: line.suffix(2000), as: UTF8.self) }
            }
            func readEvents() throws -> Bool {
                guard let data = try reader.read(upToCount: 256 * 1024), !data.isEmpty else { return false }
                pending.append(data)
                var start = pending.startIndex
                while let end = pending[start...].firstIndex(of: 0x0a) {
                    report(Data(pending[start..<end]))
                    start = end + 1
                }
                pending = Data(pending[start...].suffix(64 * 1024))
                return true
            }
            var cancelledAt: ContinuousClock.Instant?
            let start = ContinuousClock.now
            let deadline = metadataDeadline(for: arguments)
            while true {
                _ = try readEvents()
                if !process.isRunning { break }
                if Task.isCancelled, cancelledAt == nil { cancelledAt = .now; process.terminate() }
                if let cancelledAt, cancelledAt.duration(to: .now) > .seconds(5) { kill(process.processIdentifier, SIGKILL); throw CancellationError() }
                // Optional filesystem inspection must not hang behind a file provider.
                if let deadline, start.duration(to: .now) > deadline {
                    process.terminate(); throw NativeFailure(message: "模型库操作超时，请检查目录访问权限或网络后重试。")
                }
                // A cancelled sleep must not skip the helper's cleanup grace period.
                if Task.isCancelled { await Task.detached { try? await Task.sleep(for: .milliseconds(100)) }.value }
                else { try? await Task.sleep(for: .milliseconds(100)) }
            }
            if Task.isCancelled || process.terminationStatus == 2 { throw CancellationError() }
            // A regular-file read can reach EOF just before the helper emits
            // its final events. Drain up to the actual end after it exits.
            while try readEvents() {}
            if !pending.isEmpty { report(pending) }
            guard process.terminationStatus == 0 else { throw NativeFailure(message: failure) }
            return try Data(contentsOf: output)
        }
        return try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
    }
    static func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        let raw = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        guard raw?["ok"] as? Bool == true, let result = raw?["result"] else { throw NativeFailure(message: "模型库返回了无效结果。") }
        return try JSONDecoder().decode(type, from: JSONSerialization.data(withJSONObject: result, options: [.fragmentsAllowed]))
    }
}

@MainActor final class ModelLibraryController: ObservableObject {
    typealias MetadataRunner = @MainActor ([String]) async throws -> Data
    @Published private(set) var root: String
    @Published private(set) var installations: [LibraryInstallation] = []
    @Published private(set) var installationGeneration: UInt64 = 0
    @Published private(set) var anePartitions: [LibraryANEPartition] = []
    let accelerationHardware: AccelerationHardware?
    @Published private(set) var loras: [LibraryLoRA] = []
    @Published private(set) var busy = false
    private(set) var downloadActive = false
    @Published private(set) var event: LibraryDownloadEvent?
    @Published var message: String?
    @Published private(set) var inspections: [String: InstallationInspection] = [:]
    private var inspectionRootID = UUID()
    private var creationChecks: [String: Task<Bool, Never>] = [:]
    private var inspectionRequests: [String: UUID] = [:]
    @Published private(set) var componentInventories: [String: LibraryComponentInventory] = [:]
    @Published private(set) var componentErrors: [String: String] = [:]
    func components(modelID: String, path: String) -> LibraryComponentInventory? { componentInventories[modelID + "\n" + path] }
    func componentError(modelID: String, path: String) -> String? { componentErrors[modelID + "\n" + path] }
    func inspectComponents(modelID: String, path: String, force: Bool = false) {
        let key = modelID + "\n" + path
        guard !path.isEmpty, !busy, force || (componentInventories[key] == nil && componentErrors[key] == nil) else { return }
        perform(requiresRegistry: false) { [self] in
            do {
                let data = try await metadataRunner(["components", modelID, path, "--root", root])
                let inventory = try LibraryTool.decode(LibraryComponentInventory.self, from: data)
                guard inventory.modelID == modelID, inventory.path == URL(fileURLWithPath: path).standardizedFileURL.path else {
                    throw NativeFailure(message: "组件检查返回了其他模型或路径，请重试。")
                }
                try Task.checkCancellation()
                componentInventories[key] = inventory; componentErrors.removeValue(forKey: key)
            } catch {
                let cancelled = Task.isCancelled || error is CancellationError
                if !cancelled { componentInventories.removeValue(forKey: key) }
                componentErrors[key] = cancelled ? "组件检查已取消；可手动刷新重试。" : error.localizedDescription
                throw error
            }
        }
    }
    func composeComponents(_ request: LibraryCompositionRequest, studio: StudioState, completion: @escaping () -> Void) {
        guard !studio.imageInputsBusy else { return }
        let workspace = studio.workspaceResetID
        let originalModelID = studio.draft.modelID
        let originalPath = studio.draft.modelPaths[request.modelID]
        perform { [self] in
            let response = try await LibraryTool.run(["compose", "{request}", "--root", root], payload: JSONEncoder().encode(request))
            let item = try LibraryTool.decode(LibraryInstallation.self, from: response)
            defer { completion() }
            do {
                try Task.checkCancellation()
                try await readIndex()
                try Task.checkCancellation()
            } catch {
                // The helper has already registered this installation. Keep its
                // confirmed result visible until the rest of the index can refresh.
                if !installations.contains(where: { $0.id == item.id }) {
                    installations.append(item)
                    installationGeneration &+= 1
                }
                if Task.isCancelled || error is CancellationError {
                    cancellationMessage = "组件组合已保存。已取消后续操作，可在本机模型中查看安装。"
                    throw CancellationError()
                }
                message = "组件组合已保存，可在本机模型中选择此安装。模型库刷新失败：\(error.localizedDescription)"
                return
            }
            if studio.workspaceResetID == workspace, studio.draft.modelID == originalModelID,
               studio.draft.modelPaths[request.modelID] == originalPath, !studio.imageInputsBusy {
                studio.selectInstallation(modelID: item.modelID, path: item.path)
                message = "组件已检查并保存为独立安装；原安装与权重保留。"
            } else {
                message = "组件组合已保存；创作上下文已变化，可在本机模型中选择此安装。"
            }
        }
    }
    private var operation: Task<Void, Never>?
    private var rootResolutionError: Error?
    private weak var compilationStore: NativeJobStore?
    private let metadataRunner: MetadataRunner
    private struct LoRARegistration: Equatable {
        let modelID: String
        let path: String
    }
    private struct ImportedPaths: Decodable {
        let installations: [LibraryInstallation]
        let errors: [String: String]
    }
    private var pendingLoRARegistrations: [LoRARegistration] = []
    private var activeLoRARegistration: LoRARegistration?
    private var registrationErrors: [String] = []
    private var cancellationMessage: String?
    var canCancel: Bool { busy }

    init(root: URL? = nil, accelerationHardware: AccelerationHardware? = .current,
         metadataRunner: @escaping MetadataRunner = { try await LibraryTool.run($0) }) {
        self.accelerationHardware = accelerationHardware
        self.metadataRunner = metadataRunner
        do {
            self.root = try (root ?? LibrarySettings.resolvedModelRoot()).standardizedFileURL.path
        } catch {
            self.root = LibrarySettings.defaultModelRoot.standardizedFileURL.path
            rootResolutionError = error
            message = error.localizedDescription
        }
    }
    func registryRoot() throws -> String {
        if let rootResolutionError { throw rootResolutionError }
        return root
    }
    func cancel() {
        if activeLoRARegistration != nil || !pendingLoRARegistrations.isEmpty {
            pendingLoRARegistrations.removeAll()
            cancellationMessage = "已取消模型库操作与待处理的 LoRA 登记；已完成的登记保留，未完成的可重新添加。"
        }
        operation?.cancel(); compilationStore?.cancel()
    }
    private func inspectionKey(modelID: String, path: String) -> String {
        modelID + "\n" + URL(fileURLWithPath: path).resolvingSymlinksInPath().path
    }
    func inspection(modelID: String, path: String) -> InstallationInspection? {
        inspections[inspectionKey(modelID: modelID, path: path)]
    }
    func canUseForCreation(modelID: String, path: String, downloaded: Bool) async -> Bool {
        guard !path.isEmpty, FileManager.default.isReadableFile(atPath: path) else { return false }
        let key = inspectionKey(modelID: modelID, path: path)
        let report = inspections[key]
        guard downloaded, UpscaleVariant.from(modelID: modelID) == nil else { return report?.status != "incomplete" }
        let rootID = inspectionRootID
        if let check = creationChecks[key] {
            let ready = await check.value
            return inspectionRootID == rootID && ready
        }
        // Installed files can change outside the model library. Reuse recent reports
        // across browser polls and recheck incomplete installations sooner.
        if let report, Date().timeIntervalSince(report.checkedAt) < (report.status == "files_present" ? 60 : 10) {
            return report.status == "files_present"
        }
        let check = Task { (try? await readInspection(modelID: modelID, path: path))?.status == "files_present" }
        creationChecks[key] = check
        let ready = await check.value
        guard inspectionRootID == rootID else { return false }
        creationChecks.removeValue(forKey: key)
        return ready
    }
    @discardableResult private func readInspection(modelID: String, path: String,
                                                   publishUnsupported: Bool = true) async throws -> InstallationInspection {
        let key = inspectionKey(modelID: modelID, path: path), request = UUID(), libraryRoot = root
        inspectionRequests[key] = request
        defer { if inspectionRequests[key] == request { inspectionRequests.removeValue(forKey: key) } }
        let data = try await metadataRunner(["inspect", modelID, path, "--root", libraryRoot])
        try Task.checkCancellation()
        guard inspectionRequests[key] == request else { throw CancellationError() }
        guard root == libraryRoot else { throw NativeFailure(message: "模型库目录已变化，请重新选择安装。") }
        let report = try LibraryTool.decode(InstallationInspection.self, from: data)
        guard report.modelID == modelID, report.path == URL(fileURLWithPath: path).standardizedFileURL.path else {
            throw NativeFailure(message: "安装检查返回了其他模型或路径，请重试。")
        }
        if !publishUnsupported, report.issues.map(\.code) == ["unsupported_model"] {
            inspections.removeValue(forKey: key)
            inspections.removeValue(forKey: modelID + "\n" + path)
            return report
        }
        inspections[key] = report
        // The model overview also indexes by the displayed path.
        inspections[modelID + "\n" + path] = report
        return report
    }
    func inspect(modelID: String, path: String) {
        perform(requiresRegistry: false) { [self] in _ = try await readInspection(modelID: modelID, path: path) }
    }
    func useInstallation(modelID: String, path: String, studio: StudioState, checkSelectedFolder: Bool = false,
                         select: @escaping () -> Void) {
        guard !busy, !studio.imageInputsBusy else { return }
        let downloaded = installations.contains { $0.modelID == modelID && $0.path == path && $0.repository != nil }
        // Core ML upscalers can be individual files and are checked at registration.
        guard checkSelectedFolder || downloaded || UpscaleVariant.from(modelID: modelID) == nil else {
            select()
            return
        }
        perform(requiresRegistry: false) { [self] in
            try await validateInstallation(modelID: modelID, path: path, studio: studio,
                                           allowUnsupported: checkSelectedFolder || !downloaded)
            select()
        }
    }
    private func validateInstallation(modelID: String, path: String, studio: StudioState, allowUnsupported: Bool) async throws {
        let workspace = studio.workspaceResetID
        let originalModelID = studio.draft.modelID
        let originalPath = studio.draft.modelPaths[modelID]
        let report = try await readInspection(modelID: modelID, path: path, publishUnsupported: !allowUnsupported)
        if let issue = report.firstBlockingIssue(allowUnsupported: allowUnsupported) {
            throw NativeFailure(message: "无法使用此安装：\(issue.path) · \(issue.message)")
        }
        guard studio.workspaceResetID == workspace, studio.draft.modelID == originalModelID,
              studio.draft.modelPaths[modelID] == originalPath, !studio.imageInputsBusy else {
            throw NativeFailure(message: "安装已检查；创作配置已变化，请重新选择。")
        }
    }
    private func perform(downloading: Bool = false, requiresRegistry: Bool = true,
                         _ work: @escaping @MainActor () async throws -> Void) {
        guard !busy else { return }
        downloadActive = downloading
        busy = true; event = nil; message = nil
        operation = Task { [weak self] in
            defer { self?.finishOperation() }
            do {
                if requiresRegistry { _ = try self?.registryRoot() }
                try await work()
                try Task.checkCancellation()
            }
            catch {
                self?.message = Task.isCancelled || error is CancellationError
                    ? (self?.cancellationMessage ?? "已取消；完整且已校验的文件可在重试时复用。")
                    : error.localizedDescription
            }
        }
    }
    private func finishOperation() {
        downloadActive = false
        busy = false; operation = nil; activeLoRARegistration = nil; cancellationMessage = nil
        startNextLoRARegistration()
    }
    private func updateRoot(_ path: String) {
        rootResolutionError = nil
        guard root != path else { return }
        root = path
        installations = []
        loras = []
        anePartitions = []
        inspectionRootID = UUID()
        for check in creationChecks.values { check.cancel() }
        creationChecks.removeAll()
        inspectionRequests.removeAll()
        inspections.removeAll()
        componentInventories.removeAll()
        componentErrors.removeAll()
        installationGeneration &+= 1
    }
    private func readIndex(root libraryRoot: String? = nil) async throws {
        let libraryRoot = libraryRoot ?? root
        let data = try await metadataRunner(["list", "--root", libraryRoot])
        try Task.checkCancellation()
        guard root == libraryRoot else { throw NativeFailure(message: "模型库目录已变化，请刷新当前模型库。") }
        let index = try LibraryTool.decode(LibraryIndex.self, from: data)
        installations = index.installations
        loras = index.loras ?? []
        anePartitions = index.anePartitions ?? []
        installationGeneration &+= 1
    }
    /// Local file providers and privacy prompts can block even a metadata read.
    /// Keep their synchronous calls off MainActor; only publish returned values
    /// after the scan has completed and cancellation has been checked.
    private nonisolated static func fileIO<Result: Sendable>(
        _ work: @escaping @Sendable () throws -> Result
    ) async throws -> Result {
        let task = Task.detached(priority: .utility) {
            try Task.checkCancellation()
            let result = try work()
            try Task.checkCancellation()
            return result
        }
        return try await withTaskCancellationHandler {
            let result = try await task.value
            try Task.checkCancellation()
            return result
        } onCancel: { task.cancel() }
    }
    func refresh(studio: StudioState, migrate: Bool = false) {
        perform(requiresRegistry: false) { [self] in
            let workspace = studio.workspaceResetID
            var migrationWarnings: [String] = []
            do {
                let location = try LibraryTool.decode([String: String].self, from: await LibraryTool.run(["location"]))
                guard let path = location["root"] else { throw NativeFailure(message: "无法读取模型库目录。") }
                updateRoot(path)
            } catch {
                if !(error is CancellationError) { rootResolutionError = error }
                throw error
            }
            if migrate {
                // Older App versions stored bindings beside test/job output. Rebuild
                // links from their resolved sources in the persistent library.
                let previousPath = studio.draft.modelPaths["z-image-turbo"]
                let libraryRoot = root
                var deferredBindingPath: String?
                do {
                    let installedPath = try await Self.fileIO { () throws -> String? in
                        guard let path = previousPath, !path.isEmpty,
                              !path.hasPrefix(libraryRoot + "/"),
                              FileManager.default.fileExists(atPath: URL(fileURLWithPath: path).appendingPathComponent("installation.json").path),
                              ZImageInstallation.splitDirectory(URL(fileURLWithPath: path)) != nil else { return nil }
                        try Task.checkCancellation()
                        return try ZImageInstallation.install(model: URL(fileURLWithPath: path), sharedText: nil,
                            directory: URL(fileURLWithPath: libraryRoot).appendingPathComponent("bindings")).path
                    }
                    if let installedPath, studio.draft.modelPaths["z-image-turbo"] == previousPath {
                        studio.draft.modelPaths["z-image-turbo"] = installedPath
                        studio.save()
                    }
                } catch is CancellationError { throw CancellationError() }
                catch {
                    deferredBindingPath = previousPath
                    migrationWarnings.append("旧 Z-Image 绑定未能迁移：\(error.localizedDescription)")
                }
                var modelPaths = studio.libraryModelPaths
                if let deferredBindingPath, modelPaths["z-image-turbo"] == deferredBindingPath {
                    modelPaths.removeValue(forKey: "z-image-turbo")
                }
                let data = try JSONEncoder().encode(["modelPaths": modelPaths])
                let response = try await LibraryTool.run(["import", "{request}", "--root", root], payload: data)
                if let raw = try JSONSerialization.jsonObject(with: response) as? [String: Any],
                   let result = raw["result"] as? [String: Any], let errors = result["errors"] as? [String: String], !errors.isEmpty {
                    migrationWarnings += errors.sorted { $0.key < $1.key }.map { "\($0.key)：\($0.value)" }
                }
            }
            if migrate {
                let selectedModelID = studio.draft.modelID
                let selectedLoRAs = studio.draft.loras
                let zImagePath = studio.draft.modelPaths["z-image-turbo"]
                let adapters = try await Self.fileIO {
                    var result: [(modelID: String, path: String)] = []
                    for lora in selectedLoRAs {
                        try Task.checkCancellation()
                        if FileManager.default.isReadableFile(atPath: lora.path) {
                            result.append((selectedModelID, lora.path))
                        }
                    }
                    if let path = zImagePath,
                       let split = ZImageInstallation.splitDirectory(URL(fileURLWithPath: path)) {
                        try Task.checkCancellation()
                        for file in try Self.discoverLoRAFiles(in: split) {
                            result.append(("z-image-turbo", file.path))
                        }
                    }
                    return result
                }
                for adapter in adapters {
                    do { _ = try await LibraryTool.run(["register-lora", adapter.modelID, adapter.path, "--root", root]) }
                    catch is CancellationError { throw CancellationError() }
                    catch {
                        let name = URL(fileURLWithPath: adapter.path).lastPathComponent
                        migrationWarnings.append("旧 LoRA 未能登记（\(name)）：\(error.localizedDescription)")
                    }
                }
            }
            if migrate, let config = studio.draft.acceleration {
                let paths = Set([config.manifest, config.sourceManifest] + (config.knownManifests ?? []))
                for path in paths.sorted() where !path.isEmpty {
                    // Older settings may retain another model's cache; infer the
                    // architecture from the manifest rather than the active draft.
                    do { _ = try await LibraryTool.run(["register-ane", "auto", path, "--root", root]) }
                    catch is CancellationError { throw CancellationError() }
                    catch { migrationWarnings.append("旧 ANE 分区未能登记：\(error.localizedDescription)") }
                }
            }
            if !migrationWarnings.isEmpty { message = migrationWarnings.joined(separator: "\n") }
            try await readIndex()
            // Keep explicit draft choices. New installations fill missing entries only.
            let currentPaths = studio.libraryModelPaths
            let candidates = installations.filter { item in
                // Downloading a component or an unsupported GGUF is not activation.
                // Existing explicit paths remain available; new managed downloads
                // fill missing draft paths only after a complete file inspection.
                (currentPaths[item.modelID] ?? "").isEmpty &&
                    (item.repository == nil || inspection(modelID: item.modelID, path: item.path)?.status == "files_present")
            }
            guard !candidates.isEmpty else { return }
            let available = try await Self.fileIO {
                try candidates.filter { item in
                    try Task.checkCancellation()
                    guard FileManager.default.isReadableFile(atPath: item.path) else { return false }
                    let file = URL(fileURLWithPath: item.path).resolvingSymlinksInPath()
                    guard let values = try? file.resourceValues(forKeys: [.isDirectoryKey, .isRegularFileKey]) else { return false }
                    return values.isDirectory == true ||
                        (UpscaleVariant.from(modelID: item.modelID) != nil && values.isRegularFile == true)
                }
            }
            guard studio.workspaceResetID == workspace, !studio.imageInputsBusy else { return }
            for item in available where (studio.libraryModelPaths[item.modelID] ?? "").isEmpty {
                studio.applyLibraryInstallation(item, replace: false)
            }
        }
    }
    func configure(root url: URL, studio: StudioState) {
        perform(requiresRegistry: false) { [self] in
            let result = try LibraryTool.decode([String: String].self, from: await metadataRunner(["configure", url.path]))
            updateRoot(result["root"] ?? url.path)
            try await readIndex()
            message = "模型库目录已更新。已有模型文件保持原位，可通过文件夹选择或配置重新登记。"
        }
    }
    func remove(_ item: LibraryInstallation, studio: StudioState) {
        perform { [self] in
            let variant = UpscaleVariant.from(modelID: item.modelID)
            let candidates: [String?] = [
                studio.draft.modelPaths[item.modelID],
                variant.flatMap { studio.draft.upscaleModelPaths[$0.rawValue] },
                variant == studio.draft.upscaleVariant ? studio.draft.upscaleModelPath : nil,
            ]
            let paths = candidates.compactMap { $0 }.filter { !$0.isEmpty }
            let matchingPaths = try await Self.fileIO {
                let registeredPath = URL(fileURLWithPath: item.path).standardizedFileURL.resolvingSymlinksInPath().path
                return Set(paths.filter {
                    URL(fileURLWithPath: $0).standardizedFileURL.resolvingSymlinksInPath().path == registeredPath
                })
            }
            _ = try await LibraryTool.run(["remove", item.id, "--root", root])
            if let path = studio.draft.modelPaths[item.modelID], matchingPaths.contains(path) {
                studio.draft.modelPaths[item.modelID] = ""
            }
            if let variant {
                if let path = studio.draft.upscaleModelPaths[variant.rawValue], matchingPaths.contains(path) {
                    studio.draft.upscaleModelPaths.removeValue(forKey: variant.rawValue)
                }
                if studio.draft.upscaleVariant == variant, matchingPaths.contains(studio.draft.upscaleModelPath) {
                    studio.draft.upscaleModelPath = ""
                }
            }
            studio.save()
            try await readIndex(); message = "已移除登记，模型文件仍保留。"
        }
    }
    func importPaths(_ url: URL, studio: StudioState) {
        let workspace = studio.workspaceResetID
        let previousPaths = studio.libraryModelPaths
        perform { [self] in
            let importRoot = root
            let imported: ImportedPaths
            do {
                let response = try await metadataRunner(["import", url.path, "--validate-installations", "--root", importRoot])
                imported = try LibraryTool.decode(ImportedPaths.self, from: response)
                try await readIndex(root: importRoot)
                try Task.checkCancellation()
            } catch let importError {
                // The helper commits each registration as it goes. Re-read its
                // index even when the user has cancelled the current operation.
                let detail: String
                do {
                    try await Task { try await self.readIndex(root: importRoot) }.value
                    detail = "已完成的登记可在本机模型中查看。"
                } catch {
                    detail = "无法刷新模型库：\(error.localizedDescription)"
                }
                if Task.isCancelled || importError is CancellationError {
                    cancellationMessage = (cancellationMessage ?? "已取消导入。") + detail
                    throw CancellationError()
                }
                throw NativeFailure(message: "\(importError.localizedDescription)\n\(detail)")
            }
            var errors = imported.errors
            for item in imported.installations {
                guard studio.workspaceResetID == workspace, !studio.imageInputsBusy,
                      studio.libraryModelPaths[item.modelID] == previousPaths[item.modelID] else {
                    errors[item.modelID] = "已登记路径，创作配置已变化。可在本机模型中选择此安装。"
                    continue
                }
                studio.applyLibraryInstallation(item, replace: true)
            }
            if !errors.isEmpty {
                message = errors.sorted { $0.key < $1.key }.map { "\($0.key)：\($0.value)" }.joined(separator: "\n")
            }
        }
    }
    func importLoRAManifest(_ url: URL) {
        perform { [self] in
            let data = try await metadataRunner(["import-lora", url.path, "--root", root])
            let item = try LibraryTool.decode(LibraryLoRA.self, from: data)
            try await readIndex()
            message = "已导入 \(item.name)，可在兼容模型中启用。"
        }
    }

    func registerLoRA(_ url: URL, modelID: String) {
        let registration = LoRARegistration(modelID: modelID, path: url.standardizedFileURL.path)
        guard registration != activeLoRARegistration,
              !pendingLoRARegistrations.contains(registration) else { return }
        if activeLoRARegistration == nil && pendingLoRARegistrations.isEmpty { registrationErrors.removeAll() }
        pendingLoRARegistrations.append(registration)
        if busy { message = "LoRA 已排队，当前模型库操作结束后登记。" }
        startNextLoRARegistration()
    }
    private func startNextLoRARegistration() {
        guard !busy, !pendingLoRARegistrations.isEmpty else { return }
        let registration = pendingLoRARegistrations.removeFirst()
        activeLoRARegistration = registration
        // Queued additions follow the active library after an in-flight configure.
        // Once started, registration and its index read use that same directory.
        let libraryRoot = root
        perform { [self] in
            do {
                _ = try await metadataRunner(["register-lora", registration.modelID, registration.path, "--root", libraryRoot])
                try Task.checkCancellation()
                try await readIndex(root: libraryRoot)
                let success = "LoRA 已登记：\(URL(fileURLWithPath: registration.path).lastPathComponent)。"
                message = (registrationErrors + [success]).joined(separator: "\n")
            } catch {
                if Task.isCancelled || error is CancellationError { throw CancellationError() }
                registrationErrors.append("LoRA 登记或刷新未完成（\(registration.modelID) · \(URL(fileURLWithPath: registration.path).lastPathComponent)）：\(error.localizedDescription)")
                message = registrationErrors.joined(separator: "\n")
            }
        }
    }
    func registerUpscaler(_ url: URL, variant: UpscaleVariant, studio: StudioState) {
        perform { [self] in
            let scale = try await Task.detached(priority: .utility) {
                try CoreMLUpscalePredictor(url: url, compute: .gpu).scale
            }.value
            guard scale == variant.scale else {
                throw NativeFailure(message: "所选模型实际为 ×\(scale)，请选择对应的超分模型条目。")
            }
            try Task.checkCancellation()
            let response = try await LibraryTool.run(["register", variant.modelID, url.path, "--root", root])
            let item = try LibraryTool.decode(LibraryInstallation.self, from: response)
            studio.applyLibraryInstallation(item, replace: true)
            try await readIndex()
            message = "\(variant.title) 已校验并登记。文件保留原位，生图超分选项保持不变。"
        }
    }
    func removeLoRA(_ item: LibraryLoRA) {
        perform { [self] in
            _ = try await LibraryTool.run(["remove-lora", item.id, "--root", root])
            try await readIndex()
        }
    }
    /// Both common spellings are supported; scan known local folders only.
    nonisolated static func discoverLoRAFiles(in root: URL) throws -> [URL] {
        var paths = Set<String>()
        var result: [URL] = []
        for parent in [root, root.appendingPathComponent("split_files"), root.appendingPathComponent("models")] {
            for folder in ["lora", "loras"] {
                try Task.checkCancellation()
                let files = (try? FileManager.default.contentsOfDirectory(at: parent.appendingPathComponent(folder), includingPropertiesForKeys: [.isRegularFileKey])) ?? []
                for file in files where file.pathExtension == "safetensors" {
                    guard (try? file.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else { continue }
                    let identity = file.standardizedFileURL.resolvingSymlinksInPath().path
                    if paths.insert(identity).inserted { result.append(file) }
                }
            }
        }
        return result.sorted { $0.path < $1.path }
    }
    func discoverLoRAs(modelID: String, path: String) {
        perform { [self] in
            let base = URL(fileURLWithPath: path)
            let files = try await Self.fileIO { try Self.discoverLoRAFiles(in: base) }
            for file in files {
                _ = try await LibraryTool.run(["register-lora", modelID, file.path, "--root", root])
            }
            try await readIndex()
            message = "已扫描模型的 loras 目录。登记不自动启用；请确认 LoRA 与基础模型兼容。"
        }
    }
    func exportConfiguration(to url: URL, studio: StudioState) {
        do {
            let object: [String: Any] = ["schemaVersion": 1, "modelPaths": studio.libraryModelPaths,
                "loras": loras.map { ["modelID": $0.modelID, "path": $0.path] },
                "anePartitions": anePartitions.map { ["modelID": $0.modelID, "path": $0.path] }]
            try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys]).write(to: url, options: .atomic)
        } catch { message = error.localizedDescription }
    }
    func registerANE(_ url: URL, modelID: String, studio: StudioState? = nil, select: Bool = false) {
        registerANE(modelID: modelID, studio: studio, select: select, manifest: { url })
    }
    func applyANEManifestPreset(_ preset: ANEManifestPreset, studio: StudioState, store: NativeJobStore) {
        guard preset.hardware == accelerationHardware, !busy, !store.busy,
              !store.externalServiceActive, !store.resolvingAcceleration else { return }
        if let issue = preset.configurationIssue(studio.draft) { message = issue; return }
        let draft = studio.draft, partitions = anePartitions
        let cache = draft.acceleration?.coreMLCache.map { URL(fileURLWithPath: $0) } ?? store.compilationDirectory
        registerANE(modelID: preset.modelID, studio: studio, select: true, manifest: {
            try preset.resolve(modelPath: draft.modelPath, preferred: draft.acceleration?.manifest ?? "",
                               partitions: partitions, cache: cache)
        }, selectionAllowed: { item in
            !store.busy && !store.externalServiceActive && !store.resolvingAcceleration &&
                preset.configurationIssue(studio.draft) == nil && preset.matches(item)
        })
    }
    private func registerANE(modelID: String, studio: StudioState?, select: Bool,
                             manifest: @escaping @Sendable () throws -> URL,
                             selectionAllowed: ((LibraryANEPartition) -> Bool)? = nil) {
        let libraryRoot = root
        let originalDraft = studio?.draft
        let workspace = studio?.workspaceResetID
        perform { [self] in
            let url = try await Self.fileIO(manifest)
            // Reinspect registered entries too: inventory metadata can outlive
            // the manifest or one of its compiled partitions.
            let data = try await metadataRunner(["register-ane", modelID, url.path, "--root", libraryRoot])
            let item = try LibraryTool.decode(LibraryANEPartition.self, from: data)
            try Task.checkCancellation()
            try await readIndex(root: libraryRoot)
            if select, let studio, let originalDraft {
                // File-provider reads can finish after the user changes the
                // model or execution route. Keep the registration, but do not
                // replace their newer choice or switch them back to a model.
                guard studio.workspaceResetID == workspace,
                      studio.draft.modelID == originalDraft.modelID,
                      studio.draft.modelPath == originalDraft.modelPath,
                      studio.draft.profilePath == originalDraft.profilePath,
                      studio.draft.activeLoRAs == originalDraft.activeLoRAs,
                      studio.draft.acceleration?.policy == originalDraft.acceleration?.policy,
                      studio.draft.acceleration?.manifest == originalDraft.acceleration?.manifest,
                      studio.draft.acceleration?.sourceManifest == originalDraft.acceleration?.sourceManifest,
                      studio.draft.acceleration?.runtimeAneProfileID == originalDraft.acceleration?.runtimeAneProfileID,
                      studio.draft.acceleration?.qwen21W8A8 == originalDraft.acceleration?.qwen21W8A8,
                      studio.draft.acceleration?.compileGPU == originalDraft.acceleration?.compileGPU,
                      selectionAllowed?(item) != false else {
                    message = "ANE 分区已登记；模型或加速配置已变化，请在当前模型中重新选择分区。"
                    return
                }
                useANE(item, studio: studio)
            }
            message = "ANE 分区已登记 · \(item.capacity)。生成时复核基础权重与 LoRA。"
        }
    }
    func useANE(_ item: LibraryANEPartition, studio: StudioState) {
        if studio.draft.modelID != item.modelID { studio.selectModel(item.modelID) }
        var config = studio.draft.acceleration ?? StudioAcceleration()
        config.manifest = item.kind == "compiled" ? item.path : ""
        config.sourceManifest = item.kind == "source" ? item.path : item.sourceManifest ?? ""
        config.policy = "gpu_ane"
        config.automaticVersion = 1
        studio.draft.profilePath = ""
        studio.draft.acceleration = config
        studio.save()
    }
    func removeANE(_ item: LibraryANEPartition, studio: StudioState) {
        perform { [self] in
            _ = try await LibraryTool.run(["remove-ane", item.id, "--root", root])
            if var config = studio.draft.acceleration {
                if config.manifest == item.path { config.manifest = "" }
                if config.sourceManifest == item.path { config.sourceManifest = "" }
                config.knownManifests = config.knownManifests?.filter { $0 != item.path }
                studio.draft.acceleration = config
            }
            try await readIndex()
            message = "已移除 ANE 登记；源分区与编译文件保留。"
        }
    }
    func compileANE(_ item: LibraryANEPartition, store: NativeJobStore) {
        perform { [self] in
            compilationStore = store
            defer { compilationStore = nil }
            let request: [String: Any] = ["action": "compile", "model": item.modelID,
                "source_manifest": item.path, "cache": URL(fileURLWithPath: root).appendingPathComponent("ane-cache").path]
            let data = try await store.coreMLResources(JSONSerialization.data(withJSONObject: request))
            guard let report = try JSONSerialization.jsonObject(with: data) as? [String: Any], let path = report["manifest"] as? String else {
                throw NativeFailure(message: "ANE 编译结果缺少 manifest。")
            }
            _ = try await LibraryTool.run(["register-ane", item.modelID, path, "--root", root])
            try await readIndex()
            message = "编译完成并登记；已存在的兼容缓存可复用。"
        }
    }
    func preview(_ request: LibraryDownloadRequest, completion: @escaping (LibraryDownloadPlan) -> Void) {
        perform { [self] in
            let response = try await LibraryTool.run(["plan", "{request}", "--root", root], payload: JSONEncoder().encode(request))
            completion(try LibraryTool.decode(LibraryDownloadPlan.self, from: response))
        }
    }
    func tinyVAEPath(_ asset: TinyVAEAsset) -> String? {
        pinnedVAEPath(asset)
    }
    var prunaVAEPath: String? {
        pinnedVAEPath(PrunaVAEAsset.model)
    }
    private func pinnedVAEPath(_ asset: some PinnedVAEAsset) -> String? {
        for item in installations.reversed() where item.modelID == asset.installationModelID && item.revision == asset.revision {
            let file = URL(fileURLWithPath: item.path).appendingPathComponent(asset.filename)
            if let values = try? file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
               values.isRegularFile == true, let size = values.fileSize, size == asset.size {
                return file.path
            }
        }
        return nil
    }
    func downloadPrunaVAE(studio: StudioState) {
        perform(downloading: true) { [self] in
            let response = try await LibraryTool.run(["download-vae", "prunavaed", "--root", root]) { [weak self] event in
                Task { @MainActor in self?.event = event }
            }
            _ = try LibraryTool.decode(LibraryInstallation.self, from: response)
            try await readIndex()
            // Register availability without changing the active model/decoder.
            if let path = prunaVAEPath { studio.draft.ltxPrunaVAEPath = path; studio.save() }
            message = "PrunaVAED 已从 ModelScope 下载并通过 SHA256 校验，可在 LTX 高级参数中选择。"
        }
    }
    func usePrunaVAE(studio: StudioState) {
        guard !busy, !studio.imageInputsBusy else { return }
        if let path = prunaVAEPath { studio.draft.ltxPrunaVAEPath = path }
        guard studio.draft.resolvedPrunaVAEPath != nil else {
            message = "请先下载并校验 PrunaVAED。"; return
        }
        studio.draft.ltxVideoVAE = "prunavaed"
        studio.save()
        message = "已选择 PrunaVAED；下次 LTX 生成将使用此视频解码器。"
    }
    func downloadTinyVAE(_ asset: TinyVAEAsset, source: TinyVAESource) {
        perform(downloading: true) { [self] in
            let response = try await LibraryTool.run(["download-tiny", asset.id, source.rawValue, "--root", root]) { [weak self] event in
                Task { @MainActor in self?.event = event }
            }
            _ = try LibraryTool.decode(LibraryInstallation.self, from: response)
            try await readIndex()
            message = "\(asset.title) 已下载并通过 SHA256 校验，无需 Python。可点击“用于创作”选择。"
        }
    }
    func useTinyVAE(_ asset: TinyVAEAsset, studio: StudioState) {
        guard !busy, !studio.imageInputsBusy else { return }
        if let path = tinyVAEPath(asset) {
            studio.draft.tinyVAEPaths[asset.id] = path
        } else if asset.bundledPath() != nil {
            // Discover it through Bundle.main after the app is moved or updated.
            studio.draft.tinyVAEPaths.removeValue(forKey: asset.id)
        } else {
            message = "请先完成 Tiny VAE 下载与校验。"; return
        }
        message = "已选择 \(asset.title)。请在对应模型的“Tiny VAE 与实时预览”中开启所需功能。"
    }
    func download(_ request: LibraryDownloadRequest, studio: StudioState) {
        perform(downloading: true) { [self] in
            let response = try await LibraryTool.run(["download", "{request}", "--root", root], payload: JSONEncoder().encode(request)) { [weak self] event in
                Task { @MainActor in self?.event = event }
            }
            let result = try LibraryTool.decode(LibraryInstallation.self, from: response)
            try await readIndex()
            message = "所选文件已下载并登记；正在检查执行器所需组件。"
            do {
                let report = try await readInspection(modelID: result.modelID, path: result.path)
                if report.status == "files_present" { studio.applyLibraryInstallation(result, replace: false) }
                message = "所选文件已下载并登记。\(report.title)。\(report.status == "files_present" ? "可在本机模型中选择此安装。" : "补齐兼容组件后再用于创作。")"
            } catch { message = "所选文件已下载并登记，安装检查未完成：\(error.localizedDescription)" }
        }
    }
}
