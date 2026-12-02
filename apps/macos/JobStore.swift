import Foundation
import Combine
import Darwin

/// Presentation only. Keep the original native error and diagnostics in the
/// job record, and never turn another error (or cancellation) into a timeout.
enum Qwen21MemoryPresentation {
    static func phaseTitle(_ phase: String) -> String? {
        switch phase {
        case "memory_wait": return "正在等待可用内存"
        case "memory_ready": return "内存余量已恢复，继续生成"
        default: return nil
        }
    }

    static func progressText(phase: String, completed: Int, total: Int) -> String? {
        guard phase == "memory_wait" else { return nil }
        guard total > 0 else { return "正在等待可用内存，可随时取消。" }
        let seconds = min(max(0, completed), total)
        return "已等待 \(seconds) 秒，最多等待 \(total) 秒 · 可随时取消"
    }

    static func timeoutSummary(_ diagnostic: String) -> String? {
        let prefix = "Qwen21 ConvRot streaming: memory_wait_timeout;"
        guard diagnostic.hasPrefix(prefix) else { return nil }
        var requiredFields: Set<String> = ["waited_ms", "required_growth_mib"]
        for token in diagnostic.dropFirst(prefix.count).split(separator: ";") {
            let pair = token.trimmingCharacters(in: .whitespaces).split(separator: "=", maxSplits: 1,
                                                                       omittingEmptySubsequences: false)
            guard pair.count == 2 else { continue }
            let key = String(pair[0])
            guard key == "waited_ms" || key == "required_growth_mib" else { continue }
            let value = pair[1]
            guard requiredFields.remove(key) != nil, !value.isEmpty,
                  value.utf8.allSatisfy({ $0 >= 48 && $0 <= 57 }), UInt64(value) != nil else { return nil }
        }
        guard requiredFields.isEmpty else { return nil }
        return "等待后系统内存仍处于严重压力或可用余量不足，本次生成已停止。请释放其他应用占用的内存后重试，也可将权重缓存预算调为“最小”。原生诊断已保存在本次任务记录中。"
    }

    static func message(for error: Error) -> String {
        guard let native = error as? NativeFailure,
              let summary = timeoutSummary(native.message) else { return error.localizedDescription }
        return summary
    }
}

struct MiniAppJobOrigin: Codable, Sendable, Equatable {
    var appID: String
    var appVersion: String
    var appName: String
    var workflow: String
    var requestID: UUID
    var requestDigest: String? = nil
    var label: String?
    var context: String? = nil
    var references: [UUID]
    var dependencies: [UUID]? = nil
    var deviceID: UUID? = nil
    var exportSize: EditingCanvasDimensions? = nil
}

struct WebJobOrigin: Codable, Sendable {
    let deviceID: UUID
    let requestID: UUID
    let digest: String
    let mediaIDs: [UUID]
    let template: String?
    let afterJob: UUID?
    var recipe: Data? = nil
}

struct NativeJob: Codable, Identifiable, Sendable {
    let id: UUID
    let createdAt: Date
    let request: NativeRequest
    var state: String
    var phase: String
    var completed: Int
    var total: Int
    var elapsed: Double
    var error: String?
    var resultJSON: String?
    /// Rolling mean of the most recent (at most five) completed denoise intervals.
    var secondsPerStep: Double?
    /// Denoise boundary 0→1; absent when that boundary was not observed or in older history.
    var firstDenoiseStepSeconds: Double? = nil
    var phaseStartedElapsed: Double? = nil
    var modelPath: String?
    var outputDeleted: Bool?
    /// Public selector metadata is persisted for display/reuse only. Native
    /// authority, fd and exact layout are never persisted here.
    var publicStreamingTargetBytes: UInt64? = nil
    var publicStreamingResolutionJSON: String? = nil
    var publicStreamingIntentJSON: String? = nil
    var publicWorker: PublicImageWorker.Reference? = nil
    var runtimeWorker: PublicImageWorker.Reference? = nil
    var runtimeOptions: RuntimeImageWorker.Options? = nil
    var runtimeReceipt: RuntimeImageWorker.Receipt? = nil
    var supervisedWorker: PublicImageWorker.Reference? {
        get { runtimeWorker ?? publicWorker }
        set { if runtimeWorker != nil { runtimeWorker = newValue } else { publicWorker = newValue } }
    }
    /// Optional provenance for independently persisted Playground templates.
    /// Missing in older histories; it does not affect native execution.
    var workflowID: String? = nil
    var miniAppOrigin: MiniAppJobOrigin? = nil
    var webOrigin: WebJobOrigin? = nil
    var automationRequestJSON: String? = nil
    /// Immutable App input metadata, in the exact submitted request order.
    /// Native requests still contain paths only. Older/API histories can omit
    /// this snapshot and reuse their current input files as the baseline.
    var inputAssets: [StudioAsset]? = nil
    static func matchingInputAssets(_ assets: [StudioAsset]?, for request: NativeRequest) -> [StudioAsset]? {
        let inputs = request.inputs ?? []
        guard let assets, !inputs.isEmpty, assets.count == inputs.count,
              Set(assets.map(\.id)).count == assets.count else { return nil }
        func valid(_ width: Int, _ height: Int) -> Bool {
            width > 0 && height > 0 && Double(width) * Double(height) <= 80_000_000
        }
        guard zip(inputs, assets).allSatisfy({ input, asset in
            let original = asset.originalImage
            return (input.kind == "image" || input.kind == "video") &&
                input.kind == asset.mediaKind && input.path == asset.path &&
                valid(asset.width, asset.height) && valid(original.width, original.height) &&
                URL(fileURLWithPath: asset.path).path == asset.path &&
                URL(fileURLWithPath: original.path).path == original.path
        }) else { return nil }
        return assets
    }
    var reusableInputAssets: [StudioAsset]? { Self.matchingInputAssets(inputAssets, for: request) }
    var workflowName: String? {
        if let miniAppOrigin { return miniAppOrigin.appName }
        switch workflowID {
        case "playground.outfit": return "创作模板 · 换装"
        case "playground.identity": return "创作模板 · 人物一致性"
        case "playground.face": return "创作模板 · 换脸"
        case "playground.outpaint": return "创作模板 · 扩图"
        case "playground.transparent": return "创作模板 · 透明图"
        default: return nil
        }
    }
    var hasOutput: Bool { state == "succeeded" && outputDeleted != true }
    var imagePublicationRequest: NativeRequest {
        guard let size = miniAppOrigin?.exportSize else { return request }
        var published = request
        published.width = size.width; published.height = size.height
        return published
    }
    var outputMediaKind: StudioMediaKind { StudioMediaKind(path: request.output) }
    var upscaleComparisonSource: String? {
        let kind = outputMediaKind.rawValue
        guard request.operation == "\(kind).upscale" else { return nil }
        return request.inputs?.first { $0.kind == kind && $0.role == "source" && !$0.path.isEmpty }?.path
    }
    var routeSummary: String? {
        if let runtimeReceipt { return runtimeReceipt.label }
        if UpscaleVariant.from(modelID: request.model) != nil, request.operation == "image.upscale" {
            let scale = request.model == "real-esrgan-x2plus" ? 2 : 4
            return request.execution == "ane" ? "Core ML · \(scale)× 图像超分 · CPU/ANE（ANE 驻留未知）" : "Core ML · \(scale)× 图像超分 · CPU/GPU"
        }
        guard let resultJSON, let data = resultJSON.data(using: .utf8),
              let result = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let plan = result["plan"] as? [String: Any], let execution = plan["execution"] as? String else { return nil }
        if request.model == "relayvsr-2x", let precision = result["precision"] as? String {
            return precision == "convrot_w8a8" ? "Metal TensorOps · W8A8 · SSD 流式" : "MPS · W8A16 · SSD 流式"
        }
        if request.model == "seedvr2-3b" {
            return "\(execution.hasPrefix("gpu_ane") ? "GPU + Core ML · ANE 驻留未知" : "Metal GPU") · 原始 FP16 权重 / FP32 稳定状态"
        }
        if request.model == "z-image-turbo", let checkpoint = result["checkpoint"] as? String,
           let variant = ZImageVariant.all.first(where: { $0.filename == URL(fileURLWithPath: checkpoint).lastPathComponent }) {
            let precision = variant.title.components(separatedBy: " · ")[0]
            return execution.hasPrefix("gpu_ane")
                ? "GPU + Core ML · \(precision) · ANE 驻留未知" : "GPU · \(precision)"
        }
        if request.model == "ltx-2.5-distilled", execution == "gpu",
           let precision = RunInsights(json: resultJSON).ltxComputeLabel {
            let residency = plan["residency"] as? String == "streamed" ? " · 流式加载" : ""
            return "GPU · " + precision + residency
        }
        if request.model == "qwen-image-2.1", execution == "gpu",
           let convrot = result["qwen_convrot_w8a8"] as? [String: Any] {
            let precision: String
            switch (convrot["encoder_enabled"] as? Bool, convrot["dit_enabled"] as? Bool) {
            case (true, true): precision = "W8A8 ConvRot"
            case (true, false): precision = "ConvRot · 编码器 W8A8"
            case (false, true): precision = "ConvRot · DiT W8A8"
            case (false, false): precision = "INT8 ConvRot · 浮点激活"
            default: precision = "INT8 ConvRot"
            }
            let residency = plan["residency"] as? String == "streamed" ? " · 流式加载" : ""
            return "GPU · " + precision + residency
        }
        if execution.hasPrefix("gpu_ane") {
            if request.model == "qwen-image-2.1", result["runtime_precision"] as? String == "bf16_gpu+fp16_mlp_fp16_io" {
                return "GPU + Core ML · BF16/FP16 · ANE 驻留未知"
            }
            let variant = (result["hybrid"] as? [String: Any])?["weight_variant"] as? String
            let precision: String
            switch variant {
            case "fp16": precision = "MLP FP16"
            case "int8_pc": precision = "MLP INT8"
            default: precision = "MLP 精度未确认"
            }
            return "GPU + Core ML · \(precision) · ANE 驻留未知"
        }
        return result["gpu_graph"] as? String == "compiled_single_blocks" ? "GPU · BF16 · 融合计算块" : "GPU · BF16"
    }
    var isTerminal: Bool { ["succeeded", "failed", "cancelled", "interrupted"].contains(state) }
}

/// Only completed denoise steps count. Repeated boundaries and other phases never
/// become speed samples; transform can start at a non-zero schedule index.
struct StepTelemetry {
    private var lastSequence = -1
    private var boundary: (step: Int, time: Double)?
    private var samples: [Double] = []
    private(set) var firstDenoiseStepSeconds: Double?
    mutating func observe(_ event: NativeEvent) -> Double? {
        guard event.sequence > lastSequence else { return secondsPerStep }
        lastSequence = event.sequence
        guard event.phase == "denoise" else { return secondsPerStep }
        if let previous = boundary, event.completed == previous.step + 1 {
            let duration = event.elapsed_seconds - previous.time
            if duration.isFinite && duration > 0 {
                if previous.step == 0 { firstDenoiseStepSeconds = duration }
                samples.append(duration); samples = Array(samples.suffix(5))
            }
        } else if let previous = boundary, event.completed < previous.step {
            samples = []
            firstDenoiseStepSeconds = nil
        }
        if boundary == nil || boundary!.step != event.completed { boundary = (event.completed, event.elapsed_seconds) }
        return secondsPerStep
    }
    var secondsPerStep: Double? { samples.count >= 2 ? samples.reduce(0, +) / Double(samples.count) : nil }
}

@MainActor
final class NativeJobStore: ObservableObject {
    @Published private(set) var upscaleReady: UpscaleModelInfo?
    @Published private(set) var upscaleStatus = "超分模型未加载"
    private let upscaleSession = UpscaleSession()
    private var upscalePrepareTask: Task<UpscaleModelInfo, Error>?
    @Published private(set) var jobs: [NativeJob] = []
    @Published private var retainedResults: [UUID: NativeJob] = [:]
    @Published private(set) var livePreview: Data?
    @Published private(set) var livePreviewStep = 0
    @Published private(set) var livePreviewTotal = 0
    private(set) var livePreviewWorkflowID: String?
    private var activePreviewOutput: String?
    @Published private(set) var busy = false {
        didSet { if !busy && oldValue { startGenerationQueue() } }
    }
    @Published private(set) var workerCleanupPending = false
    @Published private var historyStorageError: String? {
        didSet { if historyStorageError != oldValue { startGenerationQueue() } }
    }
    @Published private var publishedImageSaveError: String?
    @Published private var cancellationSaveFailure: (jobID: UUID, message: String)?
    @Published private var queuedCancellationSaveFailures: [UUID: String] = [:]
    var storageError: String? {
        historyStorageError ?? publishedImageSaveError ?? cancellationSaveFailure?.message ?? queuedCancellationSaveFailures.values.first
    }
    private(set) var retainedResultsError: String?
    @Published private(set) var sessionState = "未加载"
    @Published private(set) var requiresProcessRestart = false
    @Published var externalServiceActive = false {
        didSet { if !externalServiceActive && oldValue { startGenerationQueue() } }
    }
    @Published private(set) var loadedPath: String?
    @Published private(set) var loadedModelID: String?
    @Published private(set) var inspectingResources = false
    @Published private(set) var actualRoute: String?
    @Published private(set) var resourceReport: String?
    @Published private(set) var sessionReport: String?
    @Published private(set) var accelerationStatus: String?
    @Published private(set) var resolvingAcceleration = false {
        didSet { if !resolvingAcceleration && oldValue { startGenerationQueue() } }
    }
    @Published private(set) var deletedJobs: [NativeJob] = []
    let directory: URL
    private var engine: NativeEngine?
    private(set) var activeID: UUID?
    private var preparationID: UUID?
    private var cancelRequested = false
    private var upscaleTask: Task<Data, Error>?
    private var tensorCacheTask: Task<Data, Error>?
    private var ltxTask: Task<Data, Error>?
    private var publicWorkerTask: Task<NativeProcessRunner.Result, Error>?
    private var workerRecoveryReadFailed = false
    private let workerExecutable: URL?
    private var imageValidationTask: Task<Data, Error>?
    private var lastPersist = Date.distantPast
    private var telemetry = StepTelemetry()
    private var lastSequence = -1
    private var denoiseStart: Int?
    private var lastDetailUpdate = 0.0
    private var generationQueue: Task<Void, Never>?
    private var generationWaiters: [UUID: CheckedContinuation<NativeJob, Error>] = [:]
    private var afterGenerationUpscales: [UUID: (model: URL, compute: UpscaleCompute)] = [:]
    private var upscalingGenerationID: UUID?
    private var retainedResultsFile: URL { directory.appendingPathComponent("retained-results.json") }
    var hasQueuedGeneration: Bool { jobs.contains { $0.state == "queued" } }
    var activeJob: NativeJob? { jobs.first { $0.id == activeID } }
    var isPreloadingUpscaler: Bool { busy && activeID == nil && upscalePrepareTask != nil }
    var canUnload: Bool { (engine != nil || upscaleReady != nil) && !busy && !requiresProcessRestart }
    var requiredJobIDs: Set<UUID> {
        var required: Set<UUID> = []
        for job in jobs where !job.isTerminal {
            required.formUnion(job.miniAppOrigin?.dependencies ?? [])
            if let parent = job.webOrigin?.afterJob { required.insert(parent) }
        }
        return required
    }
    var deletableJobIDs: Set<UUID> {
        let required = requiredJobIDs
        return Set(jobs.lazy.filter { $0.isTerminal && $0.id != self.activeID && !required.contains($0.id) }.map(\.id))
    }

    var libraryResults: [NativeJob] {
        let current = jobs.filter(\.hasOutput)
        guard !retainedResults.isEmpty else { return current }
        let jobIDs = Set(jobs.map(\.id))
        return (current + retainedResults.values.filter { !jobIDs.contains($0.id) }).sorted {
            $0.createdAt == $1.createdAt ? $0.id.uuidString < $1.id.uuidString : $0.createdAt > $1.createdAt
        }
    }

    func libraryResult(_ id: UUID) -> NativeJob? {
        if let current = jobs.first(where: { $0.id == id }) { return current.hasOutput ? current : nil }
        return retainedResults[id]
    }

    init(directory: URL, workerExecutable: URL? = nil) {
        self.directory = directory
        self.workerExecutable = workerExecutable
        do {
            try FileManager.default.createDirectory(at: directory.appendingPathComponent("outputs"), withIntermediateDirectories: true)
            let file = directory.appendingPathComponent("jobs.json")
            if FileManager.default.fileExists(atPath: file.path) {
                jobs = try JSONDecoder().decode([NativeJob].self, from: Data(contentsOf: file))
                let unfinished = jobs.indices.filter { !jobs[$0].isTerminal }
                for i in unfinished {
                    if jobs[i].state == "cancelling" {
                        jobs[i].supervisedWorker?.cancellationRequested = true
                    }
                    if var worker = jobs[i].supervisedWorker {
                        if !worker.exitConfirmed {
                            let admission = worker.admission(jobID: jobs[i].id, store: directory)
                            let hasJournal = FileManager.default.fileExists(atPath: admission.journal.path)
                            if (worker.started || hasJournal) && admission.observe() != .exited {
                                jobs[i].state = "cleanup_pending"
                                jobs[i].error = "旧工作进程的退出尚未确认，请等待清理后重新检查。"
                                workerCleanupPending = true; busy = true
                                sessionState = "等待旧工作进程退出"
                                continue
                            }
                            worker.exitConfirmed = true; jobs[i].supervisedWorker = worker
                        }
                        // Worker exit is checkpointed before the finalizing receipt.
                        if jobs[i].state != "finalizing" {
                            do {
                                try ImageOutputTransaction.discardWorkerStaging(worker.stagedOutput, destination: jobs[i].request.output)
                            } catch {
                                jobs[i].state = "cleanup_pending"
                                jobs[i].error = error.localizedDescription
                                historyStorageError = error.localizedDescription
                                workerCleanupPending = true; busy = true
                                sessionState = "旧工作进程已退出 · 暂存结果清理待重试"
                                continue
                            }
                        }
                    }
                    if jobs[i].state == "finalizing" {
                        recoverFinalizingImage(at: i)
                    } else {
                        finishRecoveredJob(at: i, interruptedMessage: "上次运行已中断，可复用参数重新生成。")
                    }
                }
                if !unfinished.isEmpty {
                    do {
                        try persist()
                    } catch {
                        // The recovered records can be saved again without rereading history.
                        historyStorageError = error.localizedDescription
                        workerCleanupPending = true; busy = true
                        sessionState = "历史任务恢复尚未保存 · 存储恢复后请检查清理状态"
                    }
                }
            }
        } catch {
            historyStorageError = error.localizedDescription
            workerRecoveryReadFailed = true; workerCleanupPending = true; busy = true
            sessionState = "无法确认历史任务状态 · 请修复历史记录后重新打开 App"
        }
        if FileManager.default.fileExists(atPath: retainedResultsFile.path) {
            do {
                let saved = try JSONDecoder().decode([NativeJob].self, from: Data(contentsOf: retainedResultsFile))
                retainedResults = Dictionary(saved.lazy.filter {
                    $0.hasOutput && FileManager.default.fileExists(atPath: $0.request.output)
                }.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
            } catch {
                retainedResultsError = "无法读取已移出任务历史的作品。\(error.localizedDescription)"
            }
        }
    }
    /// Re-check only; persisted PIDs are never signalled after an App restart.
    func refreshWorkerCleanup() async {
        guard workerCleanupPending, !workerRecoveryReadFailed else { return }
        guard await NativeProcessRunner.shared.pollCleanup(), workerCleanupPending else { return }
        let finalizing = jobs.enumerated().filter { $0.element.state == "finalizing" }
        let cancelledWorker = cancellationSaveFailure.flatMap { failure in
            jobs.enumerated().first {
                $0.element.id == failure.jobID && $0.element.state == "cleanup_pending" &&
                    $0.element.supervisedWorker?.exitConfirmed == true
            }
        }
        var stagingError: String?
        do {
            for i in jobs.indices where jobs[i].state == "cleanup_pending" {
                guard var worker = jobs[i].supervisedWorker else { continue }
                guard worker.exitConfirmed || worker.admission(jobID: jobs[i].id, store: directory).observe() == .exited else { continue }
                worker.exitConfirmed = true; jobs[i].supervisedWorker = worker
                do {
                    try ImageOutputTransaction.discardWorkerStaging(worker.stagedOutput, destination: jobs[i].request.output)
                    finishRecoveredJob(at: i, interruptedMessage: "工作进程已退出，可重新生成。")
                } catch {
                    let message = error.localizedDescription
                    jobs[i].error = message
                    stagingError = stagingError ?? message
                }
            }
            for (index, _) in finalizing {
                recoverFinalizingImage(at: index)
            }
            try persist()
            publishedImageSaveError = nil
            historyStorageError = stagingError
            workerCleanupPending = jobs.contains { $0.state == "cleanup_pending" }
            busy = workerCleanupPending
            if stagingError != nil { sessionState = "暂存结果清理待重试" }
            else { sessionState = workerCleanupPending ? "等待旧工作进程退出" : "未加载" }
            if !workerCleanupPending, jobs.contains(where: { $0.runtimeWorker != nil }) {
                await trimRuntimeProgramsAfterExit()
            }
        } catch {
            for (index, job) in finalizing { jobs[index] = job }
            if let (index, job) = cancelledWorker {
                jobs[index] = job
                cancellationSaveFailure = (job.id, error.localizedDescription)
            } else if publishedImageSaveError != nil { publishedImageSaveError = error.localizedDescription }
            else { historyStorageError = error.localizedDescription }
        }
    }

    private func recoverFinalizingImage(at index: Int) {
        do {
            guard let result = jobs[index].resultJSON else { throw NativeFailure(message: "Missing image finalization receipt") }
            try ImageOutputTransaction.recover(request: jobs[index].imagePublicationRequest, result: Data(result.utf8))
            jobs[index].state = "succeeded"; jobs[index].phase = "complete"; jobs[index].error = nil
        } catch {
            jobs[index].state = "failed"; jobs[index].error = error.localizedDescription
        }
    }

    private func deferPublishedImageSave(at index: Int, error: Error) {
        // The finalizing receipt was saved before publishing the verified image.
        jobs[index].state = "finalizing"
        publishedImageSaveError = error.localizedDescription
        workerCleanupPending = true
    }

    private func finishRecoveredJob(at index: Int, interruptedMessage: String) {
        let job = jobs[index]
        let usesLTXWorker = LTXWorker.accepts(job.request) ||
            (job.request.model == "ltx-2.5-distilled" && job.publicStreamingIntentJSON != nil)
        // Exiting the App stops embedded work. A disposable LTX process has no recorded exit here.
        let embeddedCancellation = job.state == "cancelling" && job.supervisedWorker == nil && !usesLTXWorker
        if job.supervisedWorker?.cancellationRequested == true || embeddedCancellation {
            jobs[index].state = "cancelled"
            jobs[index].phase = "cancelled"
            jobs[index].error = nil
        } else {
            jobs[index].state = "interrupted"
            jobs[index].error = interruptedMessage
        }
    }

    private func persist() throws {
        try JSONEncoder().encode(jobs).write(to: directory.appendingPathComponent("jobs.json"), options: .atomic)
        lastPersist = Date()
        if let cancellationSaveFailure, jobs.contains(where: { $0.id == cancellationSaveFailure.jobID && $0.isTerminal }) {
            self.cancellationSaveFailure = nil
            startGenerationQueue()
        }
    }
    func deleteJob(_ id: UUID) throws {
        try deleteJobs([id])
    }
    func deleteJobs(_ ids: Set<UUID>) throws {
        guard !ids.isEmpty else { return }
        guard ids.isSubset(of: deletableJobIDs) else {
            throw NativeFailure(message: "只能删除已结束且未被进行中任务依赖的记录。")
        }
        let previous = jobs
        let removed = jobs.filter { ids.contains($0.id) }
        let results = removed.filter {
            $0.hasOutput && FileManager.default.fileExists(atPath: $0.request.output)
        }
        if !results.isEmpty {
            if let retainedResultsError { throw NativeFailure(message: retainedResultsError) }
            var updated = retainedResults
            for job in results { updated[job.id] = job }
            // Write first so an interruption can only leave duplicate metadata.
            // The live history takes precedence if the task still exists.
            try JSONEncoder().encode(Array(updated.values)).write(to: retainedResultsFile, options: .atomic)
            retainedResults = updated
        }
        jobs.removeAll { ids.contains($0.id) }
        do { try persist(); deletedJobs = removed }
        catch { jobs = previous; throw error }
    }
    func clearHistory() throws { try deleteJobs(deletableJobIDs) }
    func undoDeleteJob() throws {
        guard !deletedJobs.isEmpty else { return }
        let previous = jobs
        let queued = previous.filter { $0.state == "queued" }
        var restored = (previous + deletedJobs).sorted { $0.createdAt > $1.createdAt }
        let queuedSlots = restored.indices.filter { restored[$0].state == "queued" }
        // The queue follows admission order, even when the wall clock changes.
        for (index, job) in zip(queuedSlots, queued) { restored[index] = job }
        jobs = restored
        do { try persist(); deletedJobs = [] }
        catch { jobs = previous; throw error }
    }
    private func outputURLForDeletion(_ id: UUID) throws -> URL {
        guard !busy, let result = libraryResult(id), result.isTerminal, activeID != id, !requiredJobIDs.contains(id) else {
            throw NativeFailure(message: "只能删除已完成任务的结果。")
        }
        let url = URL(fileURLWithPath: result.request.output)
        let canonical = url.resolvingSymlinksInPath()
        let managed = directory.appendingPathComponent("outputs").resolvingSymlinksInPath()
        guard canonical.path.hasPrefix(managed.path + "/") else {
            throw NativeFailure(message: "只能在 App 中删除本 App 输出目录里的结果；外部文件请在 Finder 中管理。")
        }
        _ = try outputFileExistsForTrash(url)
        guard !jobs.lazy.filter({ !$0.isTerminal }).flatMap({ $0.request.inputs ?? [] }).contains(where: {
            URL(fileURLWithPath: $0.path).resolvingSymlinksInPath() == canonical
        }) else {
            throw NativeFailure(message: "当前任务正在使用此图片，请等待完成。")
        }
        return canonical
    }
    private func outputFileExistsForTrash(_ url: URL) throws -> Bool {
        var info = stat()
        if lstat(url.path, &info) == 0 {
            guard info.st_mode & mode_t(S_IFMT) == mode_t(S_IFREG) else {
                throw NativeFailure(message: "结果路径已不是普通文件。请在 Finder 中查看。")
            }
            return true
        }
        guard errno == ENOENT else {
            throw NativeFailure(message: "无法检查结果文件。请在 Finder 中查看。")
        }
        return false
    }
    @discardableResult func trashOutput(_ id: UUID) throws -> URL? {
        try trashOutputs([id]).first
    }
    /// Validate the entire selection before moving any files. Save once, and
    /// restore moved files if a move or the history write fails.
    @discardableResult func trashOutputs(_ ids: Set<UUID>) throws -> [URL] {
        guard !ids.isEmpty else { return [] }
        let paths = Set(try ids.map { try outputURLForDeletion($0) })
        let previous = jobs
        var moved: [(original: URL, trashed: URL)] = []
        do {
            for url in paths.sorted(by: { $0.path < $1.path }) {
                guard try outputFileExistsForTrash(url) else { continue }
                var trashed: NSURL?
                try FileManager.default.trashItem(at: url, resultingItemURL: &trashed)
                if let trashed { moved.append((url, trashed as URL)) }
            }
            // Multiple records can refer to the same result file.
            for index in jobs.indices where jobs[index].hasOutput && paths.contains(URL(fileURLWithPath: jobs[index].request.output).resolvingSymlinksInPath()) {
                jobs[index].outputDeleted = true
            }
            try persist()
            forgetTrashedResults(paths)
        }
        catch {
            let deletionError = error
            var unrestored: [URL] = []
            for move in moved.reversed() {
                do { try FileManager.default.moveItem(at: move.trashed, to: move.original) }
                catch { unrestored.append(move.original) }
            }
            jobs = previous
            if !unrestored.isEmpty {
                for index in jobs.indices where unrestored.contains(URL(fileURLWithPath: jobs[index].request.output).resolvingSymlinksInPath()) {
                    jobs[index].outputDeleted = true
                }
                do { try persist() } catch { historyStorageError = error.localizedDescription }
                forgetTrashedResults(Set(unrestored))
                throw NativeFailure(message: "删除未完成：\(deletionError.localizedDescription)。\(unrestored.count) 个文件未能自动恢复，请在废纸篓中找回。")
            }
            throw error
        }
        return moved.map(\.trashed)
    }

    private func forgetTrashedResults(_ paths: Set<URL>) {
        func matches(_ job: NativeJob) -> Bool {
            paths.contains(URL(fileURLWithPath: job.request.output).resolvingSymlinksInPath())
        }
        // The detached index only loads results whose files still exist.
        retainedResults = retainedResults.filter { !matches($0.value) }
        for index in deletedJobs.indices where matches(deletedJobs[index]) { deletedJobs[index].outputDeleted = true }
    }
    func clearRuntimeProgramCache() async throws {
        guard !busy, !workerCleanupPending, !resolvingAcceleration, !externalServiceActive else {
            throw NativeFailure(message: "请等待进程退出并停止本地 API 后再清理实验缓存。")
        }
        busy = true
        defer { busy = false }
        let idle = await NativeProcessRunner.shared.pollCleanup()
        guard idle else { throw NativeFailure(message: "工作进程尚未确认退出，请稍后再清理实验缓存。") }
        let cache = RuntimeImageWorker.programCache(store: directory)
        if FileManager.default.fileExists(atPath: cache.path) {
            _ = try RuntimeImageWorker.trimProgramCache(store: directory, workerIsIdle: true,
                budget: .init(maximumBytes: 0, maximumEntries: 0))
            // Only an empty directory can be removed; unknown content is never
            // recursively deleted, even for the user's explicit clear action.
            guard rmdir(cache.path) == 0 else { throw NativeFailure(message: "程序缓存目录仍有未知内容，已保留。") }
        }
        accelerationStatus = "已清理 App 程序源缓存；系统缓存保留，不等于冷启动。"
    }
    private func trimRuntimeProgramsAfterExit() async {
        guard !workerCleanupPending, !externalServiceActive else { return }
        do {
            let idle = await NativeProcessRunner.shared.pollCleanup()
            let report = try RuntimeImageWorker.trimProgramCache(store: directory, workerIsIdle: idle)
            if !report.evictedKeys.isEmpty {
                accelerationStatus = "Runtime 程序缓存已清理 \(report.evictedKeys.count) 项 · \(report.afterBytes / (1 << 20)) / 128 MiB · \(report.afterEntries) / 64 项"
            }
        } catch {
            // A completed image remains valid. Fail closed before the next
            // launch, and expose the cleanup issue instead of deleting extras.
            accelerationStatus = "Runtime 缓存未能安全清理：\(error.localizedDescription)"
        }
    }
    /// Resolve on each request so changing an adapter/strength cannot reuse a stale partition.
    func resolveAcceleration(_ draft: StudioDraft) async throws -> StudioDraft {
        if draft.usesRuntimeANE {
            guard !busy, !resolvingAcceleration, !externalServiceActive, !requiresProcessRestart else {
                throw NativeFailure(message: "请等待工作进程清理并停止本地 API，再准备 Runtime 实验。")
            }
            if let issue = draft.runtimeANEIssue { throw NativeFailure(message: issue) }
            guard RuntimeImageWorker.hardwareEligible() else {
                throw NativeFailure(message: "Runtime 实验当前仅验收 Apple M4 Pro、48 GiB 内存，请使用 GPU。")
            }
            resolvingAcceleration = true
            defer { resolvingAcceleration = false }
            let store = directory, model = draft.modelID
            let options = try await Task.detached { try RuntimeImageWorker.options(model: model, store: store) }.value
            var resolved = draft
            resolved.acceleration?.runtimeDescriptor = options.descriptor_path
            accelerationStatus = "本机 Runtime 实验描述已就绪 · 不导出完整模型；实际路线以执行回执为准"
            return resolved
        }
        // Public streaming v1 is GPU-only. Do not perform ANE discovery or
        // mutate the request before the public validator reports a conflict.
        guard !draft.usesPublicStreaming else { return draft }
        if draft.modelID == "seedvr2-3b", draft.usesANE {
            guard !(draft.acceleration?.manifest.isEmpty ?? true) else {
                throw NativeFailure(message: "请选择通过校验的 SeedVR2 原始 FP16 已编译前缀 manifest。")
            }
            accelerationStatus = "SeedVR2 手动原始 FP16 前缀 · 由 native 校验银行身份与分块执行"
            return draft
        }
        guard draft.usesANE, ["flux2-klein-4b", "z-image-turbo"].contains(draft.modelID) else { return draft }
        // The App request selects GPU for a separately loaded runtime LoRA.
        // Do not require or compile a frozen partition that will not be used.
        if draft.aneLoRARequiresGPU {
            accelerationStatus = draft.aneConfigurationNotice
            return draft
        }
        guard !busy, !resolvingAcceleration else { throw NativeFailure(message: "请等待当前任务完成。") }
        resolvingAcceleration = true
        defer { resolvingAcceleration = false }
        var resolved = draft
        var config = draft.acceleration ?? StudioAcceleration()
        let cache = config.coreMLCache.map { URL(fileURLWithPath: $0) } ?? compilationDirectory
        let preferred = config.manifest, known = config.knownManifests ?? []
        let preferSmallestRows = draft.modelID == "z-image-turbo" &&
            AccelerationDiscovery.optimizationEnabled("z_image_smallest_partition")
        let allowRowTiling = draft.modelID == "z-image-turbo" &&
            draft.width == 512 && draft.height == 512 && draft.activeLoRAs.isEmpty
        accelerationStatus = "正在检查 ANE 编译缓存…"
        let textTokens = draft.modelID == "z-image-turbo"
            ? try await Task.detached {
                try NativeEngine.zImageTokenCount(modelPath: draft.modelPath, prompt: draft.prompt)
            }.value : 32
        if draft.modelID == "z-image-turbo", textTokens > 1024 {
            throw NativeFailure(message: "Z-Image 提示词为 \(textTokens) tokens，超过当前 1024 上限；GPU 与 ANE 相同，请缩短文本。不会自动截断。")
        }
        let minimumRows = ((draft.width / 16) * (draft.height / 16) + 31) / 32 * 32
            + (textTokens + 31) / 32 * 32
        let match = await Task.detached {
            AccelerationDiscovery.find(modelPath: draft.modelPath, preferred: preferred, cache: cache,
                minimumRows: minimumRows, modelID: draft.modelID, loras: draft.activeLoRAs, knownManifests: known,
                preferSmallestRows: preferSmallestRows, allowRowTiling: allowRowTiling)
        }.value
        try Task.checkCancellation()
        if let match {
            config.manifest = match.manifest
            config.sourceManifest = match.source
            accelerationStatus = "已复用 ANE 编译缓存 · \(match.rows) 行" +
                (match.tiles > 1 ? " × \(match.tiles) 个 FFN 分块 · 保留完整文本" : "") + " · 未重新编译"
        } else {
            let source = config.sourceManifest
            let sourceMatch = await Task.detached {
                let linkedSources = ([preferred] + known).compactMap { file -> String? in
                    guard !file.isEmpty, let data = try? Data(contentsOf: URL(fileURLWithPath: file)),
                          let value = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return nil }
                    return value["source_manifest"] as? String
                }
                let sources = ([source] + linkedSources).filter { !$0.isEmpty }
                return AccelerationDiscovery.find(modelPath: draft.modelPath, preferred: sources.first ?? "", cache: cache,
                    minimumRows: minimumRows, modelID: draft.modelID, loras: draft.activeLoRAs,
                    knownManifests: Array(sources.dropFirst()), requireCompiled: false,
                    preferSmallestRows: preferSmallestRows, allowRowTiling: allowRowTiling)
            }.value
            guard let sourceMatch else {
                accelerationStatus = "没有匹配当前模型、LoRA、强度与文本长度的 ANE 缓存"
                throw NativeFailure(message: "没有匹配当前模型、LoRA、强度与文本长度的 ANE 分区（需要 \(minimumRows) 行，文本 \(textTokens) tokens）。请在模型库的“ANE 分区”登记匹配的源 manifest 或编译 manifest。变长分区也有容量上限，且需匹配当前 LoRA 与强度；勾选 ANE 不会自动导出分区。")
            }
            config.sourceManifest = sourceMatch.manifest
            config.coreMLCache = cache.path
            resolved.acceleration = config
            accelerationStatus = "正在检查源分区缓存，仅编译缺失部分…"
            let data = try await coreMLResources(JSONSerialization.data(withJSONObject: resolved.coreMLResourceRequest("compile")))
            guard let report = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let manifest = report["manifest"] as? String else { throw NativeFailure(message: "编译结果缺少分区路径。") }
            config.manifest = manifest
            // Compilation is derived data, but retain its source relationship in
            // the shared inventory so subsequent sessions can discover it.
            _ = try await LibraryTool.run(["register-ane", draft.modelID, manifest])
            let hits = report["cache_hits"] as? Int ?? 0, count = report["partitions"] as? Int ?? 0
            accelerationStatus = "ANE 分区就绪 · 复用 \(hits)/\(count) 个编译缓存"
        }
        config.knownManifests = Array(Set(known + [preferred, config.manifest])).filter { !$0.isEmpty }.sorted()
        resolved.acceleration = config
        return resolved
    }
    private var coreMLResourceBusy = false
    func cancel() {
        guard busy, !workerCleanupPending else { return }
        cancelRequested = true
        upscalePrepareTask?.cancel()
        upscaleTask?.cancel()
        tensorCacheTask?.cancel()
        ltxTask?.cancel()
        publicWorkerTask?.cancel()
        imageValidationTask?.cancel()
        if coreMLResourceBusy { NativeEngine.cancelCoreMLResources() }
        engine?.cancel()
        if let id = activeID, let i = jobs.firstIndex(where: { $0.id == id }) {
            jobs[i].state = "cancelling"
            jobs[i].supervisedWorker?.cancellationRequested = true
            // Cancellation is already in progress. Its terminal write may recover the history.
            do { try persist() } catch { cancellationSaveFailure = (id, error.localizedDescription) }
        }
    }
    @discardableResult
    func recordProcessQuarantine(_ error: Error) -> Bool {
        guard error.localizedDescription.contains("streaming_process_quarantined:") else { return false }
        requiresProcessRestart = true
        engine = nil; loadedPath = nil; loadedModelID = nil
        sessionReport = nil
        sessionState = "GPU 状态未恢复 · 请重启应用"
        return true
    }
    private func acquire(_ url: URL, modelID: String) async throws -> NativeEngine {
        guard !externalServiceActive else { throw NativeFailure(message: "本地 API 正在运行，请先在 API 页面停止服务。") }
        guard !requiresProcessRestart else { throw NativeFailure(message: "streaming_process_quarantined: GPU 状态未恢复，请重启应用。") }
        let path = url.standardizedFileURL.path
        if loadedPath == path, loadedModelID == modelID, let engine { return engine }
        if let old = engine { _ = try await old.unload() }
        engine = nil; loadedPath = nil; loadedModelID = nil
        sessionReport = nil
        sessionState = "正在检查模型…"
        if modelID == "z-image-turbo" {
            let report = await Task.detached(priority: .utility) {
                InstallationInspection.inspect(modelID: modelID, root: url)
            }.value
            guard report.issues.isEmpty else {
                throw NativeFailure(message: "Z-Image 模型检查失败，请在模型库重新选择原始模型目录：\n" + report.issues.map { "\($0.path)：\($0.message)" }.joined(separator: "\n"))
            }
        }
        let opened = try await NativeEngine.open(modelURL: url, modelID: modelID)
        engine = opened; loadedPath = path; loadedModelID = modelID
        sessionState = "会话就绪 · 权重按需加载"
        return opened
    }
    func verifyModelSources(modelURL: URL, modelID: String) async throws {
        guard !busy, !externalServiceActive, !resolvingAcceleration else {
            throw NativeFailure(message: "请在模型与 API 空闲时校验文件。")
        }
        busy = true; cancelRequested = false
        defer { busy = false }
        do {
            let opened = try await acquire(modelURL, modelID: modelID)
            if cancelRequested { throw CancellationError() }
            sessionState = "正在校验模型文件…"
            let data = try await opened.verifyStreamingSources()
            if cancelRequested { throw CancellationError() }
            guard let report = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  report["status"] as? String == "verified",
                  let files = report["files"] as? [[String: Any]], !files.isEmpty else {
                throw NativeFailure(message: "模型文件校验结果无效。")
            }
            sessionReport = nil
            sessionState = "已校验 \(files.count) 个文件 · 重启后需重新校验"
        } catch {
            if !recordProcessQuarantine(error) && !requiresProcessRestart {
                sessionState = (error is CancellationError || cancelRequested)
                    ? "文件校验已取消" : "文件校验失败"
            }
            throw error
        }
    }
    func load(modelURL: URL, modelID: String = "flux2-klein-4b") async throws {
        guard !busy else { throw NativeFailure(message: "任务进行中，请等待完成后加载模型。") }
        busy = true; cancelRequested = false
        defer { busy = false }
        do {
            let opened = try await acquire(modelURL, modelID: modelID)
            if cancelRequested { throw CancellationError() }
            sessionState = "正在加载图像权重…"
            let data = try await opened.load { [weak self] _ in
                Task { @MainActor [weak self] in if self?.cancelRequested == true { self?.engine?.cancel() } }
            }
            resourceReport = String(decoding: data, as: UTF8.self)
            sessionReport = resourceReport
            sessionState = "图像权重已加载 · 文本按需"
        } catch {
            if !recordProcessQuarantine(error) { sessionState = engine == nil ? "加载失败" : "会话就绪 · 加载未完成" }
            throw error
        }
    }
    func unload() async throws {
        guard !busy else { throw NativeFailure(message: "正在使用模型，暂时无法释放内存。") }
        guard engine != nil || upscaleReady != nil else { return }
        busy = true; sessionState = "正在释放内存…"
        defer { busy = false }
        do {
            if let engine {
                let data = try await engine.unload()
                resourceReport = String(decoding: data, as: UTF8.self)
            }
            await upscaleSession.release(); upscaleReady = nil; upscaleStatus = "超分模型已释放"
            self.engine = nil; loadedPath = nil; loadedModelID = nil; sessionState = "未加载"
            sessionReport = nil
        } catch { sessionState = "释放失败 · 会话保留"; throw error }
    }
    func pruneTensorCache(days: Int?) async throws -> Data {
        guard !busy, !externalServiceActive, !resolvingAcceleration else { throw NativeFailure(message: "请在推理与 API 空闲时清理缓存。") }
        busy = true; cancelRequested = false
        let previous = sessionState; sessionState = "正在清理可重建张量缓存…"
        defer { busy = false; tensorCacheTask = nil; sessionState = previous }
        let arguments = days.map { ["cache", "prune", String($0)] } ?? ["cache", "prune-retained"]
        let work = Task { try await LibraryTool.run(arguments) }
        tensorCacheTask = work
        return try await work.value
    }
    func coreMLResources(_ payload: Data) async throws -> Data {
        let request = (try JSONSerialization.jsonObject(with: payload)) as? [String: Any]
        if request?["action"] as? String == "inventory" {
            guard !inspectingResources else { throw NativeFailure(message: "正在统计磁盘空间，请稍候。") }
            inspectingResources = true; defer { inspectingResources = false }
            return try await ResourceInventory.run(payload)
        }
        guard !busy else { throw NativeFailure(message: "请等待当前任务完成。") }
        let applying = request?["apply"] as? Bool == true
        guard !externalServiceActive else { throw NativeFailure(message: "请先停止本地 API，再管理加速缓存。") }
        busy = true; coreMLResourceBusy = true; cancelRequested = false
        let id = UUID(); preparationID = id
        defer { busy = false; coreMLResourceBusy = false; preparationID = nil }
        if applying, let engine {
            _ = try await engine.unload(); self.engine = nil; loadedPath = nil; loadedModelID = nil; sessionState = "未加载"
            sessionReport = nil
        }
        let result = try await NativeEngine.coreMLResources(payload) { [weak self] event in
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                if self.cancelRequested { NativeEngine.cancelCoreMLResources() }
                self.preparationEvent(event, id: id)
            }
        }
        resourceReport = String(decoding: result, as: UTF8.self)
        if request?["action"] as? String == "export" { sessionState = "Core ML 源分区已导出" }
        if request?["action"] as? String == "compile" { sessionState = "Core ML 分区已编译" }
        return result
    }
    var compilationDirectory: URL { directory.appendingPathComponent("cache/coreml") }
    private func preparationEvent(_ event: NativeEvent, id: UUID) {
        guard busy, preparationID == id else { return }
        if cancelRequested { engine?.cancel() }
        if event.phase == "transformer_block" || event.phase == "z_image_denoise_block" { return }
        let phase = event.phase == "coreml_compile" ? "预编译" : event.phase == "denoise" ? "预热采样" : event.phase.contains("text") ? "文本准备" : event.phase.contains("coreml") ? "加速分区准备" : "模型准备"
        sessionState = "\(phase) · \(event.completed)/\(event.total) · \(String(format: "%.1f", event.elapsed_seconds)) 秒"
    }
    func prepare(modelURL: URL, request: NativeRequest, warmup: Bool) async throws {
        guard !busy else { throw NativeFailure(message: "请等待当前任务完成。") }
        let id = UUID(); preparationID = id
        busy = true; cancelRequested = false; sessionState = warmup ? "正在预热…" : "正在加载当前配置…"
        defer { preparationID = nil; busy = false }
        do {
            let opened = try await acquire(modelURL, modelID: request.model)
            if cancelRequested { throw CancellationError() }
            let data = try await opened.prepare(request, warmup: warmup) { [weak self] event in
                DispatchQueue.main.async { [weak self] in self?.preparationEvent(event, id: id) }
            }
            resourceReport = String(decoding: data, as: UTF8.self)
            let report = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
            sessionReport = resourceReport
            let plan = report?["plan"] as? [String: Any]
            let mode = (report?["execution"] as? String) ?? (plan?["execution"] as? String) ?? "gpu"
            if request.model == "qwen-image-2.1", request.residency == "streamed" {
                sessionState = warmup ? "流式任务已预热 · 未保存图片" : "流式权重布局已校验 · 生成时按层加载"
            } else {
                sessionState = (warmup ? "当前任务已预热 · 未保存图片" : "权重与当前文本已就绪") + (mode.hasPrefix("gpu_ane") ? " · GPU + ANE" : " · GPU")
            }
        } catch { if !recordProcessQuarantine(error) { sessionState = "准备未完成 · 可重试" }; throw error }
    }
    private func prepareUpscaleModel(_ modelURL: URL, compute: UpscaleCompute, warmup: Bool = true) async throws -> UpscaleModelInfo {
        upscaleStatus = warmup ? "正在预加载并预热超分模型…" : "正在加载超分模型…"
        let task = Task { try await upscaleSession.prepare(model: modelURL, compute: compute, warmup: warmup) }
        upscalePrepareTask = task
        defer { upscalePrepareTask = nil }
        do {
            let info = try await withTaskCancellationHandler(operation: { try await task.value }, onCancel: { task.cancel() })
            if cancelRequested { throw CancellationError() }
            upscaleReady = info; upscaleStatus = "已预加载 · \(info.scale)× · \(compute.title)"
            return info
        } catch {
            await upscaleSession.release(); upscaleReady = nil; upscaleStatus = "超分模型未加载：\(error.localizedDescription)"
            throw error
        }
    }
    func preloadUpscaler(modelURL: URL, compute: UpscaleCompute) async throws {
        guard !busy, !externalServiceActive, !resolvingAcceleration, !requiresProcessRestart else {
            throw NativeFailure(message: "请等待当前任务或本地 API 停止后预加载。")
        }
        busy = true; cancelRequested = false; sessionState = "正在预加载超分模型…"
        defer { busy = false; sessionState = engine == nil ? "未加载生成模型" : "会话可复用" }
        _ = try await prepareUpscaleModel(modelURL, compute: compute)
    }
    func cancelUpscalerPreload() {
        guard isPreloadingUpscaler else { return }
        cancelRequested = true
        upscalePrepareTask?.cancel()
    }
    func releaseUpscaler() async {
        guard !busy else { return }
        busy = true
        await upscaleSession.release(); upscaleReady = nil; upscaleStatus = "超分模型已释放"
        busy = false
    }
    func upscale(source: URL, modelURL: URL, compute: UpscaleCompute = .gpu,
                 jobID: UUID = UUID(), fromQueue: Bool = false) async throws -> NativeJob {
        guard !busy, !externalServiceActive, !resolvingAcceleration, !requiresProcessRestart else {
            throw NativeFailure(message: "请等待当前任务或本地 API 停止，再进行超分。")
        }
        guard storageError == nil else { throw NativeFailure(message: storageError!) }
        let existing = jobs.first { $0.id == jobID }
        let queued = fromQueue ? existing : nil
        guard !fromQueue || queued?.state == "queued" else { throw CancellationError() }
        guard fromQueue || existing == nil else { throw NativeFailure(message: "此超分任务已提交。") }
        try ImageUpscaler.validateModelURL(modelURL)
        _ = try ImageUpscaler.dimensions(source, scale: 2)
        activeID = jobID
        busy = true; cancelRequested = false
        defer { activeID = nil; upscaleTask = nil; busy = workerCleanupPending }
        if let engine { _ = try await engine.unload(); self.engine = nil; loadedPath = nil; loadedModelID = nil }
        if cancelRequested { throw CancellationError() }
        let modelInfo = try await prepareUpscaleModel(modelURL, compute: compute, warmup: false)
        let scale = modelInfo.scale
        let size = try ImageUpscaler.dimensions(source, scale: scale)
        let output = queued.map { URL(fileURLWithPath: $0.request.output) } ?? directory.appendingPathComponent("outputs/\(UUID()).png")
        var request = NativeRequest(prompt: "图像超分 ×\(scale)", output: output.path)
        request.model = scale == 2 ? "real-esrgan-x2plus" : "real-esrgan-x4plus"; request.operation = "image.upscale"
        request.width = size.width * scale; request.height = size.height * scale
        request.steps = 1; request.seed = 0; request.execution = compute.rawValue
        request.inputs = [NativeInput(kind: "image", role: "source", path: source.path)]
        if let queued, queued.request.model != request.model {
            throw NativeFailure(message: "所选 Core ML 模型的实际倍率与任务不一致。")
        }
        let transaction = try ImageOutputTransaction(request: request)
        let id = jobID, start = ContinuousClock.now
        actualRoute = compute == .gpu ? "Core ML · CPU/GPU · \(scale)× 超分" : "Core ML · CPU/ANE · \(scale)× 超分（ANE 驻留未知）"
        let running = NativeJob(id: id, createdAt: queued?.createdAt ?? Date(), request: request, state: "preparing",
                               phase: "upscale", completed: 0, total: 1, elapsed: 0, modelPath: modelURL.path,
                               webOrigin: queued?.webOrigin, inputAssets: queued?.inputAssets)
        if let index = jobs.firstIndex(where: { $0.id == id }) { jobs[index] = running }
        else { jobs.insert(running, at: 0) }
        do {
            try persist()
            if cancelRequested { throw CancellationError() }
            let frozenRequest = request
            let task = Task.detached { [self] () throws -> Data in
                try await upscaleSession.render(source: source, destination: transaction.stagedURL, expected: modelInfo) { completed, total in
                    Task { @MainActor [weak self] in
                        guard let self, self.activeID == id, !self.cancelRequested,
                              let i = self.jobs.firstIndex(where: { $0.id == id }), !self.jobs[i].isTerminal else { return }
                        self.jobs[i].state = "running"; self.jobs[i].completed = completed; self.jobs[i].total = total
                        self.jobs[i].elapsed = Self.seconds(start.duration(to: .now))
                    }
                }
                let result = try JSONSerialization.data(withJSONObject: [
                    "schema_version": 1, "model": frozenRequest.model, "operation": "image.upscale",
                    "output": transaction.stagedURL.path, "width": frozenRequest.width, "height": frozenRequest.height,
                    "steps": 1, "seed": 0, "warmup": false, "scale": scale, "model_cache_hit": modelInfo.cacheHit,
                    "source": source.path, "coreml_model": modelURL.path, "compute_units": compute == .gpu ? "cpu_and_gpu" : "cpu_and_neural_engine"
                ])
                return try transaction.prepare(result)
            }
            upscaleTask = task
            let result = try await task.value
            if cancelRequested { throw CancellationError() }
            guard let i = jobs.firstIndex(where: { $0.id == id }) else { throw NativeFailure(message: "Missing upscale job") }
            jobs[i].state = "finalizing"; jobs[i].resultJSON = String(decoding: result, as: UTF8.self)
            try persist()
            transaction.retainForRecovery(); try transaction.publish()
            jobs[i].state = "succeeded"; jobs[i].phase = "complete"
            jobs[i].completed = jobs[i].total; jobs[i].elapsed = Self.seconds(start.duration(to: .now))
            sessionState = "超分完成 · 原图已保留"
            try persist()
            return jobs[i]
        } catch {
            if let i = jobs.firstIndex(where: { $0.id == id }) {
                jobs[i].error = error.localizedDescription
                jobs[i].elapsed = Self.seconds(start.duration(to: .now))
                if transaction.published {
                    deferPublishedImageSave(at: i, error: error)
                } else {
                    jobs[i].state = error is CancellationError ? "cancelled" : "failed"
                    transaction.discardRecovery()
                    do { try persist() } catch { historyStorageError = error.localizedDescription }
                }
            }
            sessionState = transaction.published ? "图片已发布 · 历史记录待恢复" : "超分未完成 · 原图已保留"
            throw error
        }
    }
    func enqueueMiniAppJobs(_ batch: [NativeJob]) throws {
        guard batch.allSatisfy({ $0.miniAppOrigin != nil }) else {
            throw NativeFailure(message: "应用任务批次无效。")
        }
        try enqueueGenerationJobs(batch)
    }

    func enqueueGenerationJobs(_ batch: [NativeJob]) throws {
        guard storageError == nil else { throw NativeFailure(message: storageError!) }
        let ids = Set(batch.map(\.id))
        guard !externalServiceActive, !requiresProcessRestart, !workerCleanupPending else {
            throw NativeFailure(message: "当前推理会话无法接收任务。")
        }
        guard jobs.lazy.filter({ $0.state == "queued" }).count + batch.count <= 32 else {
            throw NativeFailure(message: "任务队列已满。")
        }
        guard !batch.isEmpty, ids.count == batch.count, !jobs.contains(where: { ids.contains($0.id) }),
              batch.allSatisfy({ $0.state == "queued" }) else {
            throw NativeFailure(message: "任务批次无效或已提交。")
        }
        let previous = jobs
        jobs.insert(contentsOf: batch.reversed(), at: 0)
        do { try persist() }
        catch { jobs = previous; throw error }
        startGenerationQueue()
    }

    func cancelGeneration(_ id: UUID) throws {
        if activeID == id || upscalingGenerationID == id { cancel(); return }
        do {
            try finishQueuedGeneration(id, error: nil)
        } catch {
            // Keep this job queued until its cancellation can be saved.
            queuedCancellationSaveFailures[id] = error.localizedDescription
            generationWaiters.removeValue(forKey: id)?.resume(throwing: error)
            throw error
        }
        afterGenerationUpscales.removeValue(forKey: id)
        generationWaiters.removeValue(forKey: id)?.resume(throwing: CancellationError())
        if queuedCancellationSaveFailures.removeValue(forKey: id) != nil { startGenerationQueue() }
    }

    private func finishQueuedGeneration(_ id: UUID, error: Error?) throws {
        guard let index = jobs.firstIndex(where: { $0.id == id && ["queued", "cancelling"].contains($0.state) }) else { return }
        let previous = jobs[index]
        jobs[index].state = error == nil ? "cancelled" : "failed"
        jobs[index].phase = jobs[index].state
        jobs[index].error = error?.localizedDescription
        do { try persist() }
        catch { jobs[index] = previous; throw error }
    }

    func generateInQueue(modelURL: URL, request: NativeRequest,
                         streamingRequest: NativeRequestV2? = nil,
                         runtimeOptions: RuntimeImageWorker.Options? = nil,
                         workflowID: String? = nil,
                         inputAssets: [StudioAsset]? = nil,
                         upscaleAfter: (model: URL, compute: UpscaleCompute)? = nil) async throws -> NativeJob {
        try Task.checkCancellation()
        let intent = try streamingRequest.map { String(decoding: try JSONEncoder().encode($0), as: UTF8.self) }
        let job = NativeJob(id: UUID(), createdAt: Date(), request: request, state: "queued", phase: "queued",
                            completed: 0, total: request.steps, elapsed: 0, modelPath: modelURL.path,
                            publicStreamingTargetBytes: streamingRequest?.execution.streaming?.target_request_memory_bytes,
                            publicStreamingIntentJSON: intent, runtimeOptions: runtimeOptions,
                            workflowID: workflowID, inputAssets: NativeJob.matchingInputAssets(inputAssets, for: request))
        try enqueueGenerationJobs([job])
        afterGenerationUpscales[job.id] = upscaleAfter
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { generationWaiters[job.id] = $0 }
        } onCancel: {
            Task { @MainActor [weak self] in
                // The cancellation path reports failures to its waiting caller.
                try? self?.cancelGeneration(job.id)
            }
        }
    }

    private var canDrainGenerationQueue: Bool {
        !busy && !resolvingAcceleration && !externalServiceActive && !requiresProcessRestart && storageError == nil
    }

    private func startGenerationQueue() {
        guard generationQueue == nil else { return }
        if let failure = historyStorageError ?? (requiresProcessRestart ? "请重启 App 恢复推理会话。" : nil) {
            let waiters = generationWaiters
            generationWaiters.removeAll()
            afterGenerationUpscales.removeAll()
            for waiter in waiters.values { waiter.resume(throwing: NativeFailure(message: failure)) }
            return
        }
        guard canDrainGenerationQueue, hasQueuedGeneration else { return }
        generationQueue = Task { [weak self] in
            guard let self else { return }
            defer {
                self.generationQueue = nil
                self.startGenerationQueue()
            }
            while self.canDrainGenerationQueue, let job = self.jobs.last(where: { $0.state == "queued" }) {
                await self.runQueuedGeneration(job)
            }
        }
    }

    private func runQueuedGeneration(_ job: NativeJob) async {
        do {
            guard let path = job.modelPath else { throw NativeFailure(message: "任务未指定模型安装。") }
            let modelURL = URL(fileURLWithPath: path)
            if job.request.operation == "image.upscale", UpscaleVariant.from(modelID: job.request.model) != nil {
                let source = job.request.inputs?.first?.path
                if let origin = job.webOrigin, let after = origin.afterJob {
                    guard let parent = jobs.first(where: { $0.id == after }), parent.hasOutput,
                          parent.webOrigin?.deviceID == origin.deviceID, parent.request.output == source else {
                        throw NativeFailure(message: "前置创作没有生成可用图片。")
                    }
                }
                guard let source, let compute = UpscaleCompute(rawValue: job.request.execution) else {
                    throw NativeFailure(message: "超分任务缺少源图片或计算设置。")
                }
                let result = try await upscale(source: URL(fileURLWithPath: source), modelURL: modelURL, compute: compute,
                                               jobID: job.id, fromQueue: true)
                generationWaiters.removeValue(forKey: job.id)?.resume(returning: result)
                return
            }
            if let origin = job.miniAppOrigin {
                for id in origin.dependencies ?? [] {
                    guard let parent = jobs.first(where: { $0.id == id }), parent.hasOutput,
                          parent.miniAppOrigin?.appID == origin.appID, parent.miniAppOrigin?.deviceID == origin.deviceID,
                          FileManager.default.isReadableFile(atPath: parent.request.output) else {
                        throw NativeFailure(message: "所依赖的前置任务未生成可用图片。")
                    }
                }
            }
            let streaming = try job.publicStreamingIntentJSON.map { try JSONDecoder().decode(NativeRequestV2.self, from: Data($0.utf8)) }
            var result = try await generate(modelURL: modelURL, request: job.request,
                streamingRequest: streaming, runtimeOptions: job.runtimeOptions,
                workflowID: job.workflowID, inputAssets: job.inputAssets, queuedJobID: job.id)
            if let upscale = afterGenerationUpscales.removeValue(forKey: job.id) {
                upscalingGenerationID = job.id
                defer { upscalingGenerationID = nil }
                result = try await self.upscale(source: URL(fileURLWithPath: result.request.output),
                                                modelURL: upscale.model, compute: upscale.compute)
            }
            generationWaiters.removeValue(forKey: job.id)?.resume(returning: result)
        } catch {
            afterGenerationUpscales.removeValue(forKey: job.id)
            do { try finishQueuedGeneration(job.id, error: error is CancellationError ? nil : error) }
            catch { historyStorageError = error.localizedDescription }
            generationWaiters.removeValue(forKey: job.id)?.resume(throwing: error)
        }
    }

    func generate(modelURL: URL, request: NativeRequest,
                  streamingRequest: NativeRequestV2? = nil,
                  runtimeOptions: RuntimeImageWorker.Options? = nil,
                  workflowID: String? = nil,
                  inputAssets: [StudioAsset]? = nil,
                  queuedJobID: UUID? = nil) async throws -> NativeJob {
        guard !busy, !externalServiceActive, queuedJobID != nil || !hasQueuedGeneration else {
            throw NativeFailure(message: "一次只能生成一张图或一个视频。")
        }
        guard storageError == nil else { throw NativeFailure(message: storageError!) }
        guard runtimeOptions == nil || streamingRequest == nil,
              (request.hybrid_mlp_mode == "runtime") == (runtimeOptions != nil) else {
            throw NativeFailure(message: "Runtime 实验必须通过独立工作进程提交，不能与流式选择器混用。")
        }
        // Capture before the first suspension; never read a changing UI draft.
        let queuedJob = queuedJobID.flatMap { id in jobs.first { $0.id == id && $0.state == "queued" } }
        guard queuedJobID == nil || queuedJob != nil else { throw CancellationError() }
        let frozenInputAssets = NativeJob.matchingInputAssets(inputAssets, for: request)
        // Close the reentrancy window before any async plan/session operation.
        if let queuedJob { activeID = queuedJob.id }
        busy = true; cancelRequested = false; actualRoute = nil
        livePreview = nil; livePreviewStep = 0; livePreviewTotal = request.steps; livePreviewWorkflowID = workflowID
        defer {
            busy = workerCleanupPending; activeID = nil; ltxTask = nil; publicWorkerTask = nil; imageValidationTask = nil
            livePreview = nil; activePreviewOutput = nil; livePreviewWorkflowID = nil
        }
        let exportSize = queuedJob?.miniAppOrigin?.exportSize
        let imageTransaction = NativeRequestV2(legacy: request).operation.hasPrefix("image.")
            ? try ImageOutputTransaction(request: queuedJob?.imagePublicationRequest ?? request) : nil
        var generationRequest = request
        var stagedStreamingRequest = streamingRequest
        if let imageTransaction {
            generationRequest.output = imageTransaction.stagedURL.path
            if let intent = stagedStreamingRequest {
                guard intent.outputs.count == 1, intent.outputs[0].path == request.output else {
                    throw NativeFailure(message: "image_transaction_request_invalid: 流式图片输出请求不一致。")
                }
                stagedStreamingRequest?.outputs[0].path = imageTransaction.stagedURL.path
            }
        }
        activePreviewOutput = generationRequest.output
        let automationPayload = try queuedJob?.automationRequestJSON.map { json in
            guard var value = try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any] else {
                throw NativeFailure(message: "Invalid stored API request.")
            }
            value["output"] = generationRequest.output
            return try JSONSerialization.data(withJSONObject: value)
        }
        if streamingRequest == nil && runtimeOptions == nil && automationPayload == nil {
            let planRequest = generationRequest
            let installation = modelURL
            let checksInstalledStream = planRequest.residency == "streamed" &&
                ["flux2-klein-4b", "flux2-klein-9b", "z-image-turbo"].contains(planRequest.model)
            if queuedJob?.miniAppOrigin != nil || queuedJob?.webOrigin != nil ||
                planRequest.model == "qwen-image-2.1" || checksInstalledStream {
                _ = try await Task.detached { try NativeEngine.plan(planRequest, installation: installation) }.value
            } else {
                _ = try await Task.detached { try NativeEngine.plan(planRequest) }.value
            }
        }
        let usesImageWorker = stagedStreamingRequest != nil && ["z-image-turbo", "flux2-klein-4b"].contains(request.model)
        var publicWorkerArtifact: WorkerTerminalEnvelope.Artifact?
        var openedForPublicStreaming: NativeEngine?
        var frozenStreamingRequest = stagedStreamingRequest
        var publicResolution: NativeStreamingResolution?
        let publicStreamingIntentJSON = try streamingRequest.map {
            String(decoding: try JSONEncoder().encode($0), as: UTF8.self)
        }
        let id = queuedJob?.id ?? UUID()
        activeID = id; telemetry = StepTelemetry(); lastSequence = -1; denoiseStart = nil; lastDetailUpdate = 0
        if let index = jobs.firstIndex(where: { $0.id == id }) {
            jobs[index].state = "preparing"
            jobs[index].phase = "prepare"
        } else {
            jobs.insert(NativeJob(id: id, createdAt: Date(), request: request, state: "preparing", phase: "prepare", completed: 0, total: 1, elapsed: 0, modelPath: modelURL.path,
                                  publicStreamingTargetBytes: streamingRequest?.execution.streaming?.target_request_memory_bytes,
                                  publicStreamingIntentJSON: publicStreamingIntentJSON, runtimeOptions: runtimeOptions,
                                  workflowID: workflowID, inputAssets: frozenInputAssets), at: 0)
        }
        if cancelRequested {
            if let index = jobs.firstIndex(where: { $0.id == id }) {
                jobs[index].state = "cancelled"; jobs[index].phase = "cancelled"
                try persist()
            }
            throw CancellationError()
        }
        let start = ContinuousClock.now
        do {
            try persist()
            if let streamingRequest = stagedStreamingRequest, request.model != "ltx-2.5-distilled", !usesImageWorker {
                if cancelRequested { throw CancellationError() }
                let opened = try await acquire(modelURL, modelID: request.model)
                if cancelRequested { throw CancellationError() }
                let resolution = try await opened.resolveStreaming(streamingRequest)
                frozenStreamingRequest = try resolution.binding(streamingRequest)
                publicResolution = resolution
                let resolutionJSON = String(
                    decoding: try JSONEncoder().encode(resolution), as: UTF8.self)
                guard let index = jobs.firstIndex(where: { $0.id == id }) else {
                    throw NativeFailure(message: "Missing job")
                }
                jobs[index].publicStreamingResolutionJSON = resolutionJSON
                try persist()
                openedForPublicStreaming = opened
                sessionState = "已验证 public 流式档位 · \(resolution.selection.target_request_memory_bytes / (1 << 30)) GiB"
            }
            let callback: @Sendable (NativeEvent) -> Void = { [weak self] event in
                DispatchQueue.main.async { [weak self] in self?.receive(event, id: id) }
            }
            var result: Data
            let usesLTXWorker = request.model == "ltx-2.5-distilled" &&
                (streamingRequest != nil || LTXWorker.accepts(request))
            if let runtimeOptions {
                guard !externalServiceActive, !requiresProcessRestart else {
                    throw NativeFailure(message: "请停止本地 API 并等待原生会话安全清理，再运行 Runtime 实验。")
                }
                if let old = engine { _ = try await old.unload() }
                engine = nil; loadedPath = nil; loadedModelID = nil; sessionReport = nil
                if cancelRequested { throw CancellationError() }
                guard runtimeOptions.cache_dir == RuntimeImageWorker.programCache(store: directory).path else {
                    throw NativeFailure(message: "App Runtime 实验必须使用 App 自有的程序缓存目录。")
                }
                // The job is preparing, but no worker owns this cache yet.
                // The store's busy latch blocks another App/API submission.
                let idle = await NativeProcessRunner.shared.pollCleanup()
                _ = try RuntimeImageWorker.trimProgramCache(store: directory, workerIsIdle: idle)
                let prepared = try RuntimeImageWorker.prepare(jobID: id, model: modelURL, legacy: generationRequest,
                    options: runtimeOptions, store: directory)
                guard let index = jobs.firstIndex(where: { $0.id == id }) else { throw NativeFailure(message: "Missing job") }
                jobs[index].runtimeWorker = prepared.reference
                try persist()
                let executable = try workerExecutable ?? PublicImageWorker.executable()
                let environment = try RuntimeImageWorker.environment(options: runtimeOptions, model: request.model)
                jobs[index].runtimeWorker?.started = true; jobs[index].state = "running"
                try persist()
                sessionState = "Runtime 本机实验运行中 · 独立进程"
                let events = RuntimeWorkerEventStream(jobID: id, reference: prepared.reference, callback: callback)
                let admission = prepared.reference.admission(jobID: id, store: directory)
                let work = Task { try await NativeProcessRunner.shared.run(executable: executable,
                    arguments: ["worker-runtime-generate", prepared.inputURL.path], environment: environment,
                    admission: admission, onStderr: { try events.consume($0) }) }
                publicWorkerTask = work
                let process: NativeProcessRunner.Result
                do { process = try await work.value }
                catch {
                    if let current = jobs.firstIndex(where: { $0.id == id }) { jobs[current].runtimeWorker?.exitConfirmed = true }
                    await trimRuntimeProgramsAfterExit() // Runner failed before spawning.
                    throw error
                }
                if process.cleanupPending {
                    workerCleanupPending = true; imageTransaction?.retainForWorkerCleanup()
                    throw PublicImageWorker.Failure.cleanupPending
                }
                // New submissions and history edits can move this job while the worker runs.
                if let current = jobs.firstIndex(where: { $0.id == id }) { jobs[current].runtimeWorker?.exitConfirmed = true }
                await trimRuntimeProgramsAfterExit()
                try persist()
                PublicImageWorker.saveDiagnostics(process, reference: prepared.reference, jobID: id, store: directory)
                if cancelRequested || process.cancellationRequested { throw CancellationError() }
                if let failure = process.failure { throw NativeFailure(message: failure) }
                guard let exitCode = process.exitCode else { throw NativeFailure(message: "runtime_worker_terminated: 工作进程异常退出。") }
                let verified = try RuntimeImageWorker.validateTerminal(process.stdout, prepared: prepared, exitCode: exitCode)
                try events.finish()
                if verified.status == "cancelled" { throw CancellationError() }
                guard verified.status == "succeeded", let data = verified.result, let artifact = verified.artifact,
                      let receipt = verified.receipt else {
                    throw NativeFailure(message: verified.errorMessage ?? "runtime_worker_result_invalid", code: verified.errorCode)
                }
                guard let current = jobs.firstIndex(where: { $0.id == id }) else { throw NativeFailure(message: "Missing job") }
                jobs[current].runtimeReceipt = receipt
                actualRoute = receipt.label; publicWorkerArtifact = artifact
                try persist()
                result = data
            } else if usesImageWorker, let intent = stagedStreamingRequest {
                guard !externalServiceActive else { throw NativeFailure(message: "本地 API 正在运行，请先停止服务。") }
                guard !requiresProcessRestart else { throw NativeFailure(message: "原生会话未安全清理，请先重启 App。") }
                if let old = engine { _ = try await old.unload() }
                engine = nil; loadedPath = nil; loadedModelID = nil; sessionReport = nil
                if cancelRequested { throw CancellationError() }
                let prepared = try PublicImageWorker.prepare(jobID: id, model: modelURL, request: intent, store: directory)
                guard let index = jobs.firstIndex(where: { $0.id == id }) else { throw NativeFailure(message: "Missing job") }
                jobs[index].publicWorker = prepared.reference
                try persist()
                let executable = try workerExecutable ?? PublicImageWorker.executable()
                jobs[index].publicWorker?.started = true
                jobs[index].state = "running"
                try persist()
                sessionState = "流式图片工作进程运行中"
                let admission = prepared.reference.admission(jobID: id, store: directory)
                let events = WorkerEventStream(jobID: id, reference: prepared.reference, request: intent) { [weak self] event in
                    DispatchQueue.main.async { [weak self] in
                        guard let self, self.activeID == id,
                              let job = self.jobs.first(where: { $0.id == id }), !job.isTerminal else { return }
                        switch event {
                        case .progress(let value): self.receive(value, id: id)
                        case .resolved(let value):
                            self.sessionState = "已解析流式档位 · \(value.selection.target_request_memory_bytes / (1 << 30)) GiB"
                        }
                    }
                }
                let work = Task { try await NativeProcessRunner.shared.run(executable: executable,
                    arguments: ["worker-generate", prepared.inputURL.path], admission: admission,
                    onStderr: { try events.consume($0) }) }
                publicWorkerTask = work
                let process: NativeProcessRunner.Result
                do { process = try await work.value }
                catch {
                    // Runner throws only before a child exists; post-spawn failures
                    // are returned with an explicit cleanup observation.
                    if let current = jobs.firstIndex(where: { $0.id == id }) { jobs[current].publicWorker?.exitConfirmed = true }
                    throw error
                }
                if process.cleanupPending {
                    workerCleanupPending = true
                    imageTransaction?.retainForWorkerCleanup()
                    throw PublicImageWorker.Failure.cleanupPending
                }
                guard let current = jobs.firstIndex(where: { $0.id == id }) else { throw NativeFailure(message: "Missing job") }
                jobs[current].publicWorker?.exitConfirmed = true
                try persist()
                PublicImageWorker.saveDiagnostics(process, reference: prepared.reference, jobID: id, store: directory)
                if cancelRequested || process.cancellationRequested { throw CancellationError() }
                if let failure = process.failure { throw NativeFailure(message: failure) }
                guard let exitCode = process.exitCode else { throw NativeFailure(message: "worker_terminated: 工作进程异常退出。") }
                let verified = try WorkerTerminalEnvelope.validate(process.stdout, input: prepared.input, request: intent,
                    runtimeFingerprint: prepared.reference.runtimeFingerprint, operation: .generate, exitCode: exitCode)
                try events.finish(resolution: verified.resolution)
                if verified.status == "cancelled" { throw CancellationError() }
                guard verified.status == "succeeded", let data = verified.result, let resolution = verified.resolution,
                      let artifact = verified.artifact else {
                    throw NativeFailure(message: verified.errorMessage ?? "worker_result_invalid", code: verified.errorCode)
                }
                publicResolution = resolution
                frozenStreamingRequest = try resolution.binding(intent)
                publicWorkerArtifact = artifact
                jobs[current].publicStreamingResolutionJSON = String(decoding: try JSONEncoder().encode(resolution), as: UTF8.self)
                try persist()
                result = data
            } else if let streamingRequest, request.model == "ltx-2.5-distilled" {
                guard !externalServiceActive else { throw NativeFailure(message: "本地 API 正在运行，请先在 API 页面停止服务。") }
                if let old = engine { _ = try await old.unload() }
                engine = nil; loadedPath = nil; loadedModelID = nil; sessionReport = nil
                if cancelRequested { throw CancellationError() }
                sessionState = "LTX public 流式进程运行中"
                let work = Task {
                    try await LTXWorker.generate(model: modelURL, request: streamingRequest,
                                                 outputPath: request.output, onEvent: callback)
                }
                ltxTask = work
                result = try await work.value
            } else if streamingRequest == nil && LTXWorker.accepts(request) {
                guard !externalServiceActive else { throw NativeFailure(message: "本地 API 正在运行，请先在 API 页面停止服务。") }
                if let old = engine { _ = try await old.unload() }
                engine = nil; loadedPath = nil; loadedModelID = nil; sessionReport = nil
                if cancelRequested { throw CancellationError() }
                sessionState = "LTX 独立 GPU 进程运行中"
                let work = Task { try await LTXWorker.generate(model: modelURL, request: request, payload: automationPayload, onEvent: callback) }
                ltxTask = work
                result = try await work.value
            } else {
                let opened: NativeEngine
                if let cached = openedForPublicStreaming {
                    opened = cached
                } else {
                    opened = try await acquire(modelURL, modelID: request.model)
                }
                if cancelRequested { throw CancellationError() }
                sessionState = "使用中"
                if let streamingRequest = frozenStreamingRequest {
                    result = try await opened.generate(streamingRequest, onEvent: callback)
                } else if let automationPayload {
                    result = try await opened.generateSchema1(automationPayload, onEvent: callback)
                } else {
                    result = try await opened.generate(generationRequest, onEvent: callback)
                }
            }
            if let publicResolution, let frozenStreamingRequest {
                try publicResolution.validateResult(result, request: frozenStreamingRequest)
            }
            if let imageTransaction {
                let unverified = result
                let artifact = publicWorkerArtifact
                let work = Task.detached {
                    let publishable = exportSize == nil ? unverified : try imageTransaction.resize(unverified, from: request)
                    return try imageTransaction.prepare(publishable, expectedSHA256: artifact?.sha256, expectedBytes: artifact?.size)
                }
                imageValidationTask = work
                result = try await withTaskCancellationHandler {
                    try await work.value
                } onCancel: { work.cancel() }
                if cancelRequested || Task.isCancelled { throw CancellationError() }
                guard let i = jobs.firstIndex(where: { $0.id == id }) else { throw NativeFailure(message: "Missing job") }
                jobs[i].state = "finalizing"; jobs[i].phase = "export"
                jobs[i].resultJSON = String(decoding: result, as: UTF8.self)
                try persist() // Durable intent precedes the file-system rename.
                imageTransaction.retainForRecovery()
                try imageTransaction.publish()
            }
            guard let i = jobs.firstIndex(where: { $0.id == id }) else { throw NativeFailure(message: "Missing job") }
            jobs[i].state = "succeeded"; jobs[i].phase = "complete"
            jobs[i].resultJSON = String(decoding: result, as: UTF8.self)
            sessionReport = jobs[i].resultJSON
            jobs[i].elapsed = Self.seconds(start.duration(to: .now))
            if runtimeOptions != nil { sessionState = "图片完成 · Runtime 实验进程已释放" }
            else if usesImageWorker { sessionState = "图片完成 · 工作进程已释放" }
            else if usesLTXWorker { sessionState = "视频完成 · 独立进程已释放" }
            else if request.model == "qwen-image-2.1", request.residency == "streamed" {
                sessionState = "图片完成 · 流式权重已释放"
            } else if request.model == "relayvsr-2x" {
                sessionState = "RelayVSR 超分完成 · 流式权重已释放"
            } else if request.residency == "component_staged" {
                sessionState = request.model == "seedvr2-3b"
                    ? "会话就绪 · DiT 已释放，VAE 可复用" : "会话就绪 · 图像权重已释放"
            } else { sessionState = "会话可复用" }
            try persist()
            return jobs[i]
        } catch {
            var failure = error
            var quarantined = recordProcessQuarantine(failure)
            let cancellationRequested = error is CancellationError || cancelRequested
            if cancellationRequested, !quarantined, request.model == "ltx-2.5-distilled", !workerCleanupPending, let engine {
                // A manually selected resident session can retain all denoiser
                // weights after a native cancellation. Release it after return.
                do { _ = try await engine.unload() }
                catch {
                    if recordProcessQuarantine(error) { failure = error; quarantined = true }
                }
                self.engine = nil; loadedPath = nil; loadedModelID = nil; sessionReport = nil
            }
            let cancelled = cancellationRequested && !quarantined
            if let i = jobs.firstIndex(where: { $0.id == id }) {
                jobs[i].elapsed = Self.seconds(start.duration(to: .now))
                jobs[i].error = failure.localizedDescription
                if imageTransaction?.published == true {
                    deferPublishedImageSave(at: i, error: failure)
                } else if workerCleanupPending {
                    imageTransaction?.retainForWorkerCleanup()
                    jobs[i].state = "cleanup_pending"
                    do { try persist() } catch { historyStorageError = error.localizedDescription }
                } else {
                    imageTransaction?.discardRecovery()
                    jobs[i].state = cancelled ? "cancelled" : "failed"
                    do { try persist() } catch {
                        if cancelled, jobs[i].supervisedWorker?.exitConfirmed == true {
                            jobs[i].supervisedWorker?.cancellationRequested = true
                            jobs[i].state = "cleanup_pending"
                            cancellationSaveFailure = (id, error.localizedDescription)
                            workerCleanupPending = true
                            sessionState = "已停止 · 取消记录待保存"
                            throw error
                        }
                        historyStorageError = error.localizedDescription
                    }
                }
            }
            if imageTransaction?.published == true {
                sessionState = "图片已发布 · 历史记录待恢复"
            } else if workerCleanupPending {
                sessionState = "等待工作进程清理"
            } else if !quarantined {
                sessionState = engine == nil ? "未加载" : "会话就绪 · 可重试"
            }
            if cancelled, !workerCleanupPending, imageTransaction?.published != true { throw CancellationError() }
            throw failure
        }
    }
    private static func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }
    private func receive(_ event: NativeEvent, id: UUID) {
        guard activeID == id, event.sequence > lastSequence, let i = jobs.firstIndex(where: { $0.id == id }), !jobs[i].isTerminal else { return }
        lastSequence = event.sequence
        if event.phase == "preview" {
            guard jobs[i].request.tiny_vae?.preview == true, !cancelRequested,
                  let output = activePreviewOutput,
                  TinyPreviewPath.valid(event, output: output, steps: jobs[i].request.steps),
                  let path = event.preview_path else { return }
            // Bound bytes and require a regular owned file before opening. A
            // sidecar is telemetry only and is never a final output candidate.
            let fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
            guard fd >= 0 else { return }
            defer { close(fd) }
            var info = stat()
            guard fstat(fd, &info) == 0, info.st_mode & mode_t(S_IFMT) == mode_t(S_IFREG),
                  info.st_uid == getuid(), info.st_nlink == 1, info.st_size > 0, info.st_size <= 16 << 20 else { return }
            let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
            guard let data = try? handle.read(upToCount: Int(info.st_size)), data.count == Int(info.st_size),
                  TinyPreviewFrame.matches(data, width: jobs[i].request.width, height: jobs[i].request.height) else { return }
            livePreviewStep = event.completed; livePreview = data
            return
        }
        if event.phase.hasPrefix("route_") {
            if let receipt = jobs[i].runtimeReceipt {
                actualRoute = receipt.label
            } else if jobs[i].runtimeOptions != nil {
                actualRoute = event.phase == "route_gpu_ane" ? "Runtime 实验运行中 · 实际路线等待回执" : "GPU · Runtime 实验"
            } else if event.phase == "route_gpu_ane" {
                actualRoute = "GPU + Core ML · ANE 驻留未知"
            } else {
                actualRoute = jobs[i].request.model == "qwen-image-2.1" ? "Metal GPU" : "Metal GPU · BF16"
            }
            return
        }
        if jobs[i].request.model == "qwen-image-2.1", jobs[i].request.residency == "streamed",
           event.phase == "load_qwen21_text" {
            actualRoute = "GPU · ConvRot · 流式加载"
        }
        if let title = Qwen21MemoryPresentation.phaseTitle(event.phase) {
            sessionState = cancelRequested ? "正在安全停止" : title
        }
        if cancelRequested { engine?.cancel() }
        // Block callbacks keep cancellation responsive but must not replace the
        // sampling stage or make speed flash briefly between individual blocks.
        if event.phase == "transformer_block" || event.phase == "z_image_denoise_block" {
            if event.elapsed_seconds - lastDetailUpdate >= 0.25 {
                jobs[i].elapsed = event.elapsed_seconds; lastDetailUpdate = event.elapsed_seconds
            }
            return
        }
        if jobs[i].request.model == "seedvr2-3b" {
            // Per-frame export is part of decode; streaming imports must not
            // replace the encode stage while its source is being consumed.
            if event.phase == "seedvr2_vae_export_frame" ||
                (event.phase == "seedvr2_video_import" && jobs[i].phase == "seedvr2_encode_progress") { return }
        }
        var current = jobs[i]
        current.state = cancelRequested ? "cancelling" : "running"
        if event.phase == "denoise", denoiseStart == nil { denoiseStart = event.completed }
        let offset = event.phase == "denoise" ? (denoiseStart ?? 0) : 0
        if current.phase != event.phase { current.phaseStartedElapsed = event.elapsed_seconds }
        current.phase = event.phase; current.completed = event.completed - offset; current.total = event.total - offset
        current.elapsed = event.elapsed_seconds
        current.secondsPerStep = telemetry.observe(event)
        current.firstDenoiseStepSeconds = telemetry.firstDenoiseStepSeconds
        jobs[i] = current
        if Date().timeIntervalSince(lastPersist) > 1 {
            do { try persist() } catch {
                // Keep admission paused until this job's cancellation is durably saved.
                cancellationSaveFailure = (id, error.localizedDescription)
                cancel()
            }
        }
    }
}
