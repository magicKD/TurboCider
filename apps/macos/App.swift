import SwiftUI
import AppKit
import AVKit
import UniformTypeIdentifiers

@main
struct TurboCiderNativeApp: App {
    @StateObject private var store: NativeJobStore
    @StateObject private var studio: StudioState
    @StateObject private var playground: PlaygroundState
    @StateObject private var api: LocalAPIController
    @StateObject private var miniApps: MiniAppRuntime
    @StateObject private var web: LANWebServer
    @StateObject private var library: ModelLibraryController
    @State private var submitting = false
    @NSApplicationDelegateAdaptor(StudioAppDelegate.self) private var delegate
    init() {
        let directory = ProcessInfo.processInfo.environment["TURBOCIDER_NATIVE_STATE"].map { URL(fileURLWithPath: $0) }
            ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("TurboCiderNative")
        if ProcessInfo.processInfo.environment["TURBOCIDER_LTX_CONDITIONING_CACHE_DIR"] == nil {
            setenv("TURBOCIDER_LTX_CONDITIONING_CACHE_DIR", TensorCache.sharedRoot.path, 0)
        }
        let jobStore = NativeJobStore(directory: directory)
        _store = StateObject(wrappedValue: jobStore)
        let studioState = StudioState(directory: directory)
        _studio = StateObject(wrappedValue: studioState)
        let builtInApp = Bundle.main.resourceURL?.appendingPathComponent("MiniApps/people-studio", isDirectory: true)
        let poseApp = Bundle.main.resourceURL?.appendingPathComponent("MiniApps/pose-studio", isDirectory: true)
        let runtime = MiniAppRuntime(store: jobStore, studio: studioState, builtIn: builtInApp, poseStudio: poseApp)
        _miniApps = StateObject(wrappedValue: runtime)
        let libraryController = ModelLibraryController()
        let apiController = LocalAPIController(directory: directory)
        _library = StateObject(wrappedValue: libraryController)
        _web = StateObject(wrappedValue: LANWebServer(runtime: runtime, library: libraryController, api: apiController))
        _playground = StateObject(wrappedValue: PlaygroundState(directory: directory,
            initialSettings: studioState.draft, models: studioState.models))
        _api = StateObject(wrappedValue: apiController)
    }
    var body: some Scene {
        WindowGroup("TurboCider") {
            StudioView(store: store, studio: studio, playground: playground, api: api, miniApps: miniApps, web: web, library: library,
                       resultExports: delegate.resultExports, submitting: $submitting).frame(minWidth: 980, minHeight: 700)
                .onAppear {
                    delegate.store = store; delegate.studio = studio; delegate.playground = playground
                    delegate.api = api; delegate.web = web; delegate.library = library; delegate.submitting = submitting
                }
                .onChange(of: submitting) { _, value in delegate.submitting = value }
        }
        .commands {
            CommandGroup(replacing: .appInfo) {
                Button("关于 TurboCider") {
                    let date = Bundle.main.object(forInfoDictionaryKey: "TurboCiderBuildDate") as? String ?? "开发构建"
                    NSApplication.shared.orderFrontStandardAboutPanel(options: [
                        .credits: NSAttributedString(string: "构建时间：\(date)\n应用位置：\(Bundle.main.bundleURL.path)")
                    ])
                }
            }
            CommandGroup(replacing: .newItem) { Button("新建创作") { studio.newDraft() }.keyboardShortcut("n")
                .disabled(store.busy || submitting || studio.imageInputsBusy) }
            CommandGroup(after: .pasteboard) {
                Button("粘贴图片到创作") { studio.beginPasteImage() }.keyboardShortcut("v", modifiers: [.command, .shift])
                    .disabled((submitting && !store.busy) || studio.imageInputsBusy || studio.supportsVideoInputs)
            }
        }
        Settings { ScrollView { VStack(alignment: .leading, spacing: 14) {
            Text("本地运行").font(.title2)
            Text("当前 App 使用嵌入式模型会话。退出时生成会停止；所有素材与结果保存在本机。")
            Button("打开数据文件夹") { NSWorkspace.shared.open(store.directory) }
            Text("模型权重与原始图片不会随“释放内存”删除。").foregroundStyle(.secondary)
            Divider()
            TensorCacheView(store: store)
        }.padding(24) }.frame(width: 540, height: 650) }
    }
}
@MainActor final class StudioAppDelegate: NSObject, NSApplicationDelegate {
    weak var store: NativeJobStore?
    weak var studio: StudioState?
    weak var playground: PlaygroundState?
    weak var api: LocalAPIController?
    weak var web: LANWebServer?
    weak var library: ModelLibraryController?
    let resultExports = MediaResultExports()
    var submitting = false
    func applicationWillTerminate(_ notification: Notification) { web?.stop(); api?.terminateNow() }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if resultExports.isFinishing { return .terminateLater }
        studio?.save()
        playground?.save()
        let hasUnsavedEdits = studio?.hasUnsavedEdits == true || playground?.hasUnsavedEdits == true
        let workInProgress = submitting || store?.busy == true || store?.hasQueuedGeneration == true ||
            api?.running == true || (web?.mode ?? .off) != .off || library?.downloadActive == true ||
            studio?.imageInputsBusy == true || playground?.importing == true || playground?.importTask != nil
        if hasUnsavedEdits || workInProgress {
            let alert = NSAlert()
            if hasUnsavedEdits {
                alert.messageText = "草稿无法保存"
                alert.informativeText = "退出会丢失尚未写入的编辑。可返回应用，处理保存错误后重试。"
                if workInProgress { alert.informativeText += "退出也会中断进行中的任务。" }
                alert.addButton(withTitle: "返回应用")
                alert.addButton(withTitle: "放弃未保存的编辑并退出")
            } else {
                alert.messageText = "任务仍在进行中"
                alert.informativeText = "退出会中断本机任务。草稿与历史记录会保留。"
                alert.addButton(withTitle: "继续运行")
                alert.addButton(withTitle: "退出并中断")
            }
            guard alert.runModal() == .alertSecondButtonReturn else { return .terminateCancel }
        }
        guard let completion = resultExports.finishForTermination() else { return .terminateNow }
        studio?.message = "正在另存作品，保存完成后退出。"
        Task { sender.reply(toApplicationShouldTerminate: await completion.value) }
        return .terminateLater
    }
}
private enum StudioPage: String, CaseIterable, Identifiable {
    case studio = "创作", upscale = "超分", playground = "应用", library = "素材库", tasks = "任务", models = "模型", api = "本地 API"
    var id: String { rawValue }
    var symbol: String { switch self { case .studio: return "sparkles"; case .upscale: return "arrow.up.left.and.arrow.down.right"; case .playground: return "square.grid.2x2"; case .library: return "photo.on.rectangle"; case .tasks: return "clock"; case .models: return "cpu"; case .api: return "network" } }
}
private let ciderAccent = Color(red: 0.02, green: 0.70, blue: 0.64)
private func operationName(_ value: String) -> String {
    ["image.upscale": "图片超分", "image.generate": "文生图", "image.transform": "单图修改", "image.edit": "参考编辑",
     "video.generate": "文生视频", "video.image": "图生视频", "video.keyframes": "首尾帧视频", "video.upscale": "视频超分",
     "video.reference": "参考视频"][value] ?? value
}
private func stateName(_ value: String) -> String {
    ["queued": "排队中", "preparing": "准备中", "running": "生成中", "cleanup_pending": "等待进程清理", "finalizing": "正在保存结果", "cancelling": "正在安全停止", "succeeded": "已完成", "failed": "失败", "cancelled": "已取消", "interrupted": "已中断"][value] ?? value
}
private func phaseName(_ value: String) -> String {
    if let memory = Qwen21MemoryPresentation.phaseTitle(value) { return memory }
    if value.hasPrefix("seedvr2_") { return SeedVR2ProgressPresentation(phase: value, completed: 0, total: 0).title }
    if value == "pack_z_image_suffix" { return "整理 GPU 权重" }
    if value == "ltx_block" || value == "ltx_step" { return "视频采样" }
    if value == "connector" { return "准备生成条件" }
    if value == "latent_upsample" { return "细化视频画面" }
    if value == "mux" { return "保存视频" }
    if value == "upscale" { return "图像超分" }
    if value == "media_import" { return "读取源媒体" }
    if value == "relayvsr_restore" { return "RelayVSR 流式超分" }
    if value == "denoise" { return "采样" }
    if ["image_encode", "vision_encode", "reference_vae_encode"].contains(value) { return "编码参考图" }
    if value.contains("text_cache_hit") { return "复用文本编码" }
    if value.contains("vae") || value.contains("decode") { return "图像编解码" }
    if value.contains("load") { return "加载权重" }
    if value.contains("text") || value.contains("qwen") { return "文本编码" }
    return ["prepare": "准备", "export": "保存结果", "complete": "完成", "image_encode": "编码参考图"][value] ?? value
}
private struct StudioOutputPreview: View {
    let path: String
    var maxPixel = 1600
    private var video: Bool { StudioMediaKind(path: path) == .video }
    var body: some View {
        if video { VideoOutputPreview(path: path).id(path) }
        else { MediaPreview(path: path, maxPixel: maxPixel) }
    }
}

private struct StudioResultThumbnail: View {
    let path: String
    var maxPixel = 360
    private var video: Bool { StudioMediaKind(path: path) == .video }
    var body: some View {
        if video { VideoThumbnail(path: path, maxPixel: maxPixel) }
        else { MediaPreview(path: path, maxPixel: maxPixel, cacheThumbnail: true) }
    }
}

struct StudioView: View {
    @ObservedObject var store: NativeJobStore
    @ObservedObject var studio: StudioState
    @ObservedObject var playground: PlaygroundState
    @ObservedObject var api: LocalAPIController
    @ObservedObject var miniApps: MiniAppRuntime
    @ObservedObject var web: LANWebServer
    @ObservedObject var library: ModelLibraryController
    let resultExports: MediaResultExports
    @StateObject private var tensorCache = TensorCacheController()
    @State private var page: StudioPage? = .studio
    @State private var selected: UUID?
    @State private var openingResult: ResultOpening?
    @State private var selectedTasks: Set<UUID> = []
    @State private var taskActionError: String?
    @State private var taskStatus: HistoryTaskStatus = .all
    @State private var taskSource: HistoryTaskSource = .all
    @State private var resultSelection = HistorySelection()
    @State private var resultMedia: HistoryMediaFilter = .all
    @State private var resultSearch = ""
    @State private var pendingHistoryReuse: NativeJob?
    @State private var showingPreservedDrafts = false
    @State private var inspector = true
    @State private var previewAssetID: UUID?
    @State private var referenceDropTarget: UUID?
    @State private var showingRecentResults = false
    @State private var showingResources = false
    @State private var showingVideoPicker = false
    @State private var ignoredStatusID: UUID?
    @State private var dropping = false
    @State private var compareOriginal = false
    @State private var comparisonInputRole = "first_frame"
    @State private var upscaleSourcePath = ""
    @State private var imageUpscaleSubmissionID: UUID?
    @State private var imageUpscaling = false
    @State private var preferredUpscaleModels: [String: UpscaleModelChoice] = [:]
    @State private var pendingUpscaleReuseSource: String?
    @State private var librarySelection: String?
    @State private var showingModelAcceleration = false
    @State private var starterModelID: String?
    @State private var checkingStarterModel = false
    @Binding var submitting: Bool
    @State private var studioGenerationTask: Task<Void, Never>?
    @State private var annotationAsset: StudioAsset?
    @State private var preparationAsset: StudioAsset?
    @State private var showingCanvasSizing = false
    @State private var showingVideoImages = false
    @State private var keyframeHistoryRole: StudioKeyframeRole?

    private struct DraftInputFocus: Equatable {
        let operation: String
        let assets: [StudioAsset]
        let initialImageID: UUID?
    }
    private struct GenerationPreviewFocus: Equatable {
        let page: StudioPage?
        let workspace: UUID
        let draftInput: DraftInputFocus
        let previewAssetID: UUID?
        let selectedResult: UUID?
        let selectedResults: Set<UUID>
        let comparisonRole: String?
        let showingRecentResults: Bool
    }
    private struct ResultOpening {
        let id: UUID
        var restoredFocus: DraftInputFocus? = nil
    }
    private var draftInputFocus: DraftInputFocus {
        DraftInputFocus(operation: studio.draft.operation, assets: studio.draft.assets, initialImageID: studio.draft.initImageID)
    }
    private var generationPreviewFocus: GenerationPreviewFocus {
        GenerationPreviewFocus(page: page, workspace: studio.workspaceResetID, draftInput: draftInputFocus,
                               previewAssetID: previewAssetID, selectedResult: selected, selectedResults: resultSelection.ids,
                               comparisonRole: compareOriginal ? comparisonInputRole : nil,
                               showingRecentResults: showingRecentResults)
    }
    private var selectedJob: NativeJob? { selected.flatMap(store.libraryResult) }
    private var previewAsset: StudioAsset? {
        if videoUpscaling { return studio.draft.activeAssets.first }
        return studio.draft.assets.first { $0.id == previewAssetID } ?? studio.draft.activeAssets.first
    }
    private var editingImage: Bool { ["image.edit", "image.transform"].contains(studio.draft.operation) }
    private var qwenCanvasLocked: Bool {
        let sharedStagedEdit = studio.draft.usesQwen21SharedReferenceBudget && studio.draft.residency == "component_staged"
        return studio.draft.modelID == "qwen-image-2.1" &&
            ((!studio.draft.activeLoRAs.isEmpty && !sharedStagedEdit &&
              !studio.draft.canStreamQwen21EditLoRA(width: 1024, height: 1024)) ||
             studio.draft.qwen21DiTCache != "off" || studio.draft.usesQwen21FastReferenceEncoding)
    }
    private func focusInput(_ asset: StudioAsset? = nil) {
        selected = nil; compareOriginal = false; resultSelection.clear()
        previewAssetID = asset?.id ?? studio.draft.activeAssets.first?.id
    }
    private var outputJobs: [NativeJob] { store.libraryResults }
    private var outputIDs: [UUID] { outputJobs.map(\.id) }
    private var imageHistoryJobs: [NativeJob] {
        outputJobs.filter { $0.outputMediaKind == .image }
    }
    private var historyKind: StudioMediaKind { imageUpscaling ? .image : (StudioMediaKind(rawValue: studio.creationKind) ?? .image) }
    private var historyJobs: [NativeJob] { outputJobs.filter { $0.outputMediaKind == historyKind } }
    private var historyIDs: [UUID] { historyJobs.map(\.id) }
    private var selectedHistoryIDs: Set<UUID> { resultSelection.ids.intersection(Set(historyIDs)) }
    private var imageInputOperation: String? {
        if studio.creationKind == "video" { return model?.supports("video.image") == true ? "video.image" : nil }
        return model?.supports("image.edit") == true ? "image.edit"
            : model?.supports("image.transform") == true ? "image.transform" : nil
    }
    private var model: StudioModel? { studio.models.first { $0.id == studio.draft.modelID } }
    private var preparingSubmission: Bool { submitting && !store.busy }
    private var assetControlsLocked: Bool { preparingSubmission || studio.imageInputsBusy }
    private var upscaleControlsLocked: Bool {
        store.busy || submitting || studio.imageInputsBusy || store.externalServiceActive || store.resolvingAcceleration
    }
    private var videoUpscaling: Bool { page == .upscale && studio.supportsVideoInputs }
    private var upscaleKind: String { imageUpscaling ? "image" : studio.creationKind }
    private var sidebarSelection: Binding<StudioPage?> {
        Binding(get: { page }, set: { destination in
            guard destination != page else { return }
            if destination == .upscale { openUpscale() }
            else { page = destination }
        })
    }
    private var latestWorkspaceJob: NativeJob? {
        HistoryTaskQueue.latestWorkspaceJob(in: store.jobs, model: studio.draft.modelID, operation: studio.draft.operation)
    }
    private var statusJob: NativeJob? {
        guard page == .studio || page == .upscale else { return nil }
        let job = latestWorkspaceJob
        return job?.id == ignoredStatusID ? nil : job
    }
    private var hasDetailedRunStatus: Bool {
        if store.activeJob != nil || store.busy || store.workerCleanupPending || submitting || store.resolvingAcceleration ||
            studio.message != nil || store.storageError != nil || studio.draft.zImageStreamingConflict() != nil { return true }
        guard let job = statusJob else { return false }
        return (job.state == "failed" || job.state == "interrupted") && job.error != nil
    }
    private var referenceImportLimit: Int {
        studio.imageImportLimit
    }
    private var workflowOperations: [String] {
        if studio.draft.isNativeUpscale {
            return model?.availableOperations.filter { $0.hasPrefix(studio.creationKind + ".") } ?? []
        }
        if studio.draft.modelID == "qwen-image-2.1" { return ["image.generate", "image.edit"] }
        if let model, model.isVideo {
            let operations = model.availableOperations.filter { $0.hasPrefix("video.") }
            return operations + (operations.contains("video.upscale") || !studio.creationOperations.contains("video.upscale") ? [] : ["video.upscale"])
        }
        return studio.creationOperations.filter { $0 != "image.upscale" || studio.draft.isNativeUpscale }
    }
    private var generationBlocker: String? {
        guard let model, model.executor else { return "请选择可运行的本地模型。" }
        if !studio.draft.hasReadableModelInstallation {
            if !studio.draft.modelPath.isEmpty { return "原模型位置不可读取。请重新连接磁盘，或在模型中心选择可用安装。" }
            return page == .upscale ? "请先在模型中心下载或导入超分模型。" : "请先在模型中心选择模型文件夹。"
        }
        if videoUpscaling, studio.draft.activeAssets.isEmpty {
            return historyJobs.isEmpty ? "请选择或拖入源视频。" : "请选择本地视频，或在历史视频预览中点「用作超分源」。"
        }
        if let issue = studio.selectedStreamingTargetIssue { return issue }
        do {
            let submission = studio.draft.resolvingQwen21Edit()
            try submission.validate(model: model)
            _ = try submission.tinyVAEConfiguration()
        }
        catch { return error.localizedDescription }
        return nil
    }
    private var workflowDescription: String {
        switch studio.draft.operation {
        case "image.transform": return "选择一张原图，描述想修改的内容。"
        case "image.edit": return "添加 1–\(min(studio.imageImportLimit, model?.max_images ?? 8)) 张参考图；提示词中的图片编号与下方顺序一致。"
        case "video.image": return "选择首帧图片，描述镜头与动作。"
        case "video.keyframes": return "分别选择首帧与尾帧，描述画面如何过渡。尾图参与模型生成，结尾可能有重绘差异。"
        case "video.reference": return "添加参考图，描述人物、场景和动作。"
        case "image.upscale": return studio.draft.isRelayVSR ? "添加源图片，导出 2× PNG。" : "添加源图片，选择输出尺寸，使用 SeedVR2 单步恢复清晰度。"
        case "video.upscale": return studio.draft.isRelayVSR ? "添加源视频，导出 2× MP4 并保留源帧时间。" : "添加 2–121 帧的源视频，保留完整帧数和整数源 FPS。输出为无音轨 MP4。"
        default: return model?.isVideo == true ? "描述场景、镜头与动作，在本机生成视频。" : "描述主体、场景与风格，在本机生成图片。"
        }
    }
    private var promptPlaceholder: String {
        studio.draft.activeAssets.isEmpty ? "描述你想创作的画面…" : "描述修改内容，以及需要保留的主体、构图或细节…"
    }
    private var loraStrategyHint: String {
        let selected = studio.draft.loraStrategy == "auto"
            ? model?.default_lora_strategy : studio.draft.loraStrategy
        switch selected {
        case "disk_premerge":
            return "使用离线准备并通过来源校验的预融合模型；App 不执行磁盘融合。"
        case "in_memory_merge":
            return "加载时把 delta 融合到内存，不写完整 merged checkpoint。"
        case "inference_time":
            return "推理时加载独立 LoRA，不合并或改写基础模型权重。"
        default:
            return "自动选择当前模型已声明的默认 LoRA 策略。"
        }
    }
    private func assetTitle(_ asset: StudioAsset) -> String {
        let parts = asset.name.components(separatedBy: " · ")
        let stem = URL(fileURLWithPath: parts[0]).deletingPathExtension().lastPathComponent
        guard UUID(uuidString: stem) != nil else { return asset.name }
        return (["生成图片"] + parts.dropFirst()).joined(separator: " · ")
    }
    private var navigation: some View {
        NavigationSplitView {
            VStack(alignment: .leading, spacing: 18) {
                HStack {
                    if let mark = NSImage(named: "LogoMark") { Image(nsImage: mark).resizable().scaledToFit().frame(width: 32, height: 32) }
                    else { Image(systemName: "sparkles").foregroundStyle(ciderAccent) }
                    Text("TurboCider").font(.title3.weight(.semibold))
                }.padding(.horizontal, 12).padding(.top, 16)
                List(StudioPage.allCases, selection: sidebarSelection) { item in
                    Label(item.rawValue, systemImage: item.symbol).tag(item)
                        .accessibilityIdentifier("navigation-\(item.id)")
                }.listStyle(.sidebar)
                VStack(alignment: .leading, spacing: 5) {
                    Label("本机运行", systemImage: "circle.fill").foregroundStyle(.green).font(.caption)
                    Text(api.running ? "API 服务运行中" : store.sessionState).font(.caption).foregroundStyle(.secondary)
                }.padding(12)
                Button { showingResources.toggle() } label: { Label("运行状态", systemImage: "gauge.with.dots.needle.33percent") }
                    .buttonStyle(.plain).font(.caption).foregroundStyle(.secondary).padding(.horizontal, 12)
                    .popover(isPresented: $showingResources) { ResourceMonitorView().padding(20).frame(width: 250) }
                SettingsLink { Label("设置", systemImage: "gearshape") }.buttonStyle(.plain).padding(12)
            }.navigationSplitViewColumnWidth(min: 170, ideal: 185, max: 230)
        } detail: {
            Group {
                switch page ?? .studio {
                case .studio: workspace
                case .upscale: workspace
                case .playground:
                    ApplicationsView(runtime: miniApps, showModels: { page = .models }, showTasks: { page = .tasks }) {
                        PlaygroundView(state: playground, creator: studio, store: store,
                        submitting: $submitting, showCreation: { page = .studio },
                        continueInCreation: { job in
                            Task {
                                if await studio.editResult(job) { page = .studio; imageUpscaling = false; focusInput() }
                                else { playground.message = studio.message ?? "未能将结果带入创作。" }
                            }
                        })
                    }
                case .models: modelsPage
                case .tasks: tasksPage
                case .library: libraryPage
                case .api:
                    LocalAPIView(api: api, store: store, studio: studio, web: web, openRequestedModel: { model in
                        starterModelID = nil
                        librarySelection = model
                        page = .models
                    })
                }
            }.background(Color(nsColor: .windowBackgroundColor))
        }
        .tint(ciderAccent)
        .toolbar {

            ToolbarItem(placement: .automatic) { Text((page == .playground ? playground.saved : studio.saved) ? "草稿已保存" : "草稿尚未保存").font(.caption).foregroundStyle(.secondary) }
            ToolbarItem { Button { studio.newDraft(); focusInput(); imageUpscaling = false; page = .studio } label: { Label("新建创作", systemImage: "square.and.pencil") }.disabled(store.busy || assetControlsLocked) }
            if !studio.preservedHistoryDrafts.isEmpty {
                ToolbarItem {
                    Button { showingPreservedDrafts = true } label: { Label("保留的草稿", systemImage: "doc.on.doc") }
                        .disabled(assetControlsLocked).accessibilityIdentifier("preservedHistoryDrafts")
                }
            }
            if web.modelRequests.contains(where: { $0.status == .pending }) {
                ToolbarItem {
                    Button { page = .api } label: { Label("模型安装请求", systemImage: "tray.and.arrow.down") }
                        .accessibilityIdentifier("modelInstallRequests")
                }
            }
            ToolbarItem {
                if page == .studio || page == .upscale {
                    Button { inspector.toggle() } label: { Label(inspector ? "收起设置" : "展开设置", systemImage: "sidebar.right") }
                        .help(inspector ? "收起模型与生成设置" : "展开模型与生成设置")
                        .accessibilityIdentifier("toggleInspector").accessibilityValue(inspector ? "已展开" : "已收起")
                }
            }
        }
    }
    private var workspaceState: some View {
        navigation
        .onDisappear { studio.save(); playground.save() }
        .onChange(of: store.deletableJobIDs) { _, ids in selectedTasks.formIntersection(ids) }
        .onChange(of: outputIDs) { _, ids in
            resultSelection.retain(Set(ids))
            if let selected, !ids.contains(selected) { self.selected = nil }
        }
        .onChange(of: draftInputFocus) { old, new in
            let operationChanged = old.operation != new.operation
            if operationChanged { showingVideoImages = false; keyframeHistoryRole = nil }
            if let opening = openingResult, let restored = opening.restoredFocus {
                if restored == draftInputFocus, opening.id == selected, page == .studio {
                    if restored == new { openingResult = nil }
                    return
                }
                openingResult = nil
            }
            if old.initialImageID != new.initialImageID, let asset = new.assets.first(where: { $0.id == new.initialImageID }) {
                focusInput(asset)
            } else if operationChanged {
                focusInput()
            } else if old.assets != new.assets {
                focusInput(new.assets.first { $0.id == previewAssetID })
            }
        }
        .onChange(of: studio.workspaceResetID) { _, _ in
            focusInput(); annotationAsset = nil; preparationAsset = nil; showingCanvasSizing = false
            showingRecentResults = false; ignoredStatusID = latestWorkspaceJob?.id
            if let source = pendingUpscaleReuseSource {
                preferredUpscaleModels["image"] = UpscaleModelChoice(rawValue: studio.draft.upscaleVariant.modelID)
                imageUpscaling = true; upscaleSourcePath = source; pendingUpscaleReuseSource = nil; page = .upscale
            } else {
                if studio.draft.isNativeUpscale {
                    preferredUpscaleModels[studio.creationKind] = UpscaleModelChoice(rawValue: studio.draft.modelID)
                }
                imageUpscaling = false; page = studio.draft.isNativeUpscale ? .upscale : .studio
            }
        }
        .onChange(of: page) { previous, next in
            showingRecentResults = false
            if previous == .models && next != .models { starterModelID = nil }
            var opening = openingResult
            openingResult = nil
            if next == .studio {
                if imageUpscaling || studio.draft.operation.hasSuffix(".upscale") {
                    guard !store.busy, !submitting, !studio.imageInputsBusy, !store.externalServiceActive,
                          !store.resolvingAcceleration else {
                        page = previous
                        studio.message = "请先完成当前任务或停止本地 API，再返回创作。"
                        return
                    }
                }
                let previousFocus = draftInputFocus
                guard studio.activateCreation() else { page = previous; return }
                imageUpscaling = false
                if let id = opening?.id, store.libraryResult(id) != nil {
                    selected = id; compareOriginal = false; resultSelection.select(id, orderedIDs: outputIDs)
                    if draftInputFocus != previousFocus {
                        // Keep this preview across the input changes made by restoring the creation draft.
                        opening?.restoredFocus = draftInputFocus
                        openingResult = opening
                    }
                }
            }
        }
        .onChange(of: studio.draft.modelID) { _, _ in
            if page == .upscale && !studio.draft.isNativeUpscale && !imageUpscaling { page = .studio }
            if page == .studio && studio.draft.isNativeUpscale { page = .upscale }
        }
        .onChange(of: upscaleSourcePath) { _, _ in
            if imageUpscaling { selected = nil; compareOriginal = false; resultSelection.clear() }
        }
        .onChange(of: imageUpscaling) { _, isUpscaling in
            if isUpscaling { selected = nil; compareOriginal = false; resultSelection.clear() }
        }
        .onChange(of: library.installationGeneration) { _, _ in
            studio.invalidateStreamingInstallation()
            Task { await web.refreshModelRequests() }
        }
        .onChange(of: library.busy) { _, busy in
            if !busy {
                Task { await resumeStarterIfReady(); await web.refreshModelRequests() }
            }
        }
        .onChange(of: studio.draft.modelPaths) { _, _ in
            Task { await resumeStarterIfReady(); await web.refreshModelRequests() }
        }
    }
    var body: some View {
        workspaceState
        .sheet(item: $annotationAsset) { asset in Qwen21AnnotationEditor(asset: asset, studio: studio).tint(ciderAccent) }
        .sheet(item: $preparationAsset) { asset in ReferenceImagePreparationView(asset: asset, studio: studio).tint(ciderAccent) }
        .sheet(item: $pendingHistoryReuse) { job in historyReuseSheet(job) }
        .sheet(isPresented: $showingPreservedDrafts) { preservedDraftsSheet }
        .sheet(isPresented: $showingModelAcceleration) {
            ModelAccelerationSheet(store: store, studio: studio, library: library, submitting: submitting)
        }
        .sheet(isPresented: $showingCanvasSizing) {
            EditingCanvasSizingView(studio: studio,
                initialAssetID: studio.draft.activeAssets.first(where: { $0.id == previewAssetID })?.id,
                submissionLocked: preparingSubmission).tint(ciderAccent)
        }
        .task {
            library.refresh(studio: studio, migrate: true)
            if studio.draft.isNativeUpscale { page = .upscale }
        }
        .task(id: "\(page?.rawValue ?? ""):\(imageUpscaling):\(studio.draft.upscaleAutoPreload):\(studio.draft.upscaleAfterGeneration):\(studio.draft.upscaleModelPath):\(studio.draft.upscaleCompute.rawValue)") {
            do { try await Task.sleep(for: .milliseconds(350)) } catch { return }
            guard page == .studio || page == .upscale, !preparingSubmission, studio.draft.upscaleAutoPreload, (imageUpscaling || studio.draft.upscaleAfterGeneration),
                  (try? ImageUpscaler.validateModelURL(URL(fileURLWithPath: studio.draft.upscaleModelPath))) != nil,
                  !studio.draft.upscaleModelPath.isEmpty, !store.busy, !store.externalServiceActive else { return }
            do {
                try await store.preloadUpscaler(modelURL: URL(fileURLWithPath: studio.draft.upscaleModelPath), compute: studio.draft.upscaleCompute)
                if let info = store.upscaleReady { studio.rememberUpscaleModel(info) }
            } catch { if !(error is CancellationError) { studio.message = error.localizedDescription } }
        }
        .task(id: studio.streamingQueryKey) {
            await studio.refreshStreamingOptions()
        }
        .task {
            while !Task.isCancelled {
                await tensorCache.automaticSweep(store: store)
                do { try await Task.sleep(for: .seconds(3600)) } catch { break }
            }
        }
    }
    private var workspace: some View {
        VStack(spacing: 0) {
            if page == .upscale { upscaleHeader.padding(.horizontal, 18).padding(.top, 12) }
            if page != .upscale { creationModeHeader.padding(.horizontal, 18).padding(.vertical, 12) }
            if imageUpscaling {
                ImageUpscaleView(store: store, studio: studio, showSettings: inspector, sourcePath: $upscaleSourcePath,
                                 submissionID: $imageUpscaleSubmissionID,
                                 modelSelection: upscaleModelSelection,
                                 manageModels: { showUpscaleModelLibrary(studio.draft.upscaleVariant.modelID) },
                                 historyContent: imageHistoryJobs.isEmpty ? nil : AnyView(resultStrip), selectedPreviewJob: selectedJob,
                                 usePreviewAsSource: useHistoryAsUpscaleSource) { job in
                    selected = job.id; compareOriginal = false; resultSelection.select(job.id, orderedIDs: outputIDs)
                }
            } else {
                generationWorkspace
            }
        }
    }
    private var upscaleHeader: some View {
        UpscaleWorkspaceHeader(kind: Binding(get: { upscaleKind }, set: { kind in
            if kind != upscaleKind { openUpscale(kind: kind) }
        }), locked: upscaleControlsLocked)
    }
    private var upscaleModelSelection: Binding<String> {
        Binding(get: {
            imageUpscaling ? studio.draft.upscaleVariant.modelID : studio.draft.modelID
        }, set: { id in
            guard id != (imageUpscaling ? studio.draft.upscaleVariant.modelID : studio.draft.modelID),
                  let choice = UpscaleModelChoice(rawValue: id) else { return }
            openUpscale(kind: upscaleKind, choice: choice)
        })
    }
    private func showUpscaleModelLibrary(_ modelID: String) {
        librarySelection = modelID
        page = .models
    }
    private func openUpscale(kind requestedKind: String? = nil, choice requestedChoice: UpscaleModelChoice? = nil,
                             source explicitSource: String? = nil, videoSourceName: String? = nil) {
        guard !upscaleControlsLocked else {
            studio.message = "请先完成当前任务或停止本地 API，再进入超分。"
            return
        }
        let kind = requestedKind ?? upscaleKind
        guard let choice = requestedChoice ?? UpscaleModelChoice.preferred(
            for: kind, models: studio.models, draft: studio.draft, remembered: preferredUpscaleModels[kind]
        ) else {
            studio.message = "当前引擎没有可用的\(kind == "video" ? "视频" : "图片")超分模型。"
            return
        }

        let visibleOutput = (page == .studio && selectedJob?.outputMediaKind.rawValue == kind) ? selectedJob?.request.output : nil
        let workspaceSource = previewAsset.flatMap { $0.mediaKind == kind ? $0.path : nil }
        let lastImageSource = kind == "image" && !upscaleSourcePath.isEmpty ? upscaleSourcePath : nil
        let source = explicitSource ?? visibleOutput ?? (imageUpscaling ? lastImageSource : nil) ?? workspaceSource

        if choice.supportsVideo {
            guard studio.activateNativeUpscaling(choice, kind: kind) else { return }
            imageUpscaling = false
            if let source, source != studio.draft.activeAssets.first?.path {
                if let asset = studio.draft.assets.first(where: { $0.path == source && $0.mediaKind == kind }) {
                    studio.selectSourceAsset(asset.id)
                    studio.save()
                } else {
                    studio.beginImageImportFiles([URL(fileURLWithPath: source)], videoName: videoSourceName)
                }
            }
        } else if let variant = UpscaleVariant.from(modelID: choice.rawValue), kind == "image" {
            studio.selectUpscaleVariant(variant)
            imageUpscaling = true
            upscaleSourcePath = source ?? lastImageSource ?? ""
        }
        preferredUpscaleModels[kind] = choice
        if page != .upscale { inspector = true }
        studio.message = nil
        page = .upscale
        focusInput()
    }
    private var creationModeHeader: some View {
        HStack(spacing: 16) {
            Picker("创作类型", selection: Binding(get: { studio.creationKind }, set: {
                guard $0 != studio.creationKind else { return }
                imageUpscaling = false; studio.changeCreationKind($0); focusInput()
            })) {
                Text("图片").tag("image")
                Text("视频").tag("video")
            }.labelsHidden().pickerStyle(.segmented).frame(width: 112)
                .disabled(store.busy || assetControlsLocked).accessibilityIdentifier("creationKind")
            Picker("创作方式", selection: Binding(get: { studio.draft.operation }, set: {
                guard $0 != studio.draft.operation else { return }
                if $0.hasSuffix(".upscale") {
                    openUpscale(kind: $0.hasPrefix("video.") ? "video" : "image")
                    return
                }
                imageUpscaling = false
                studio.changeOperation(studio.draft.modelID == "qwen-image-2.1" && $0 == "image.transform" ? "image.edit" : $0)
                focusInput()
            })) {
                ForEach(workflowOperations, id: \.self) { operation in
                    Text(operation == "image.generate" ? "生成"
                         : studio.draft.modelID == "qwen-image-2.1" && operation == "image.edit" ? "编辑"
                         : operationName(operation)).tag(operation)
                }
                if model?.isVideo != true && !studio.draft.isNativeUpscale { Text("超分").tag("image.upscale") }
            }.labelsHidden().pickerStyle(.segmented).frame(maxWidth: model?.isVideo == true ? 330 : 240)
                .disabled(store.busy || assetControlsLocked).accessibilityIdentifier("operation")
            Spacer(minLength: 0)
            if !inspector { Button { inspector = true } label: {
                HStack(spacing: 5) {
                    Text(model?.displayName ?? "选择模型").lineLimit(1)
                    Image(systemName: "chevron.down").font(.system(size: 9, weight: .semibold))
                }.font(.caption).foregroundStyle(.secondary)
            }.buttonStyle(.plain).help("模型与生成设置").accessibilityIdentifier("modelSettings") }
        }
    }
    private var generationWorkspace: some View {
        HStack(spacing: 0) {
            generationMainArea.frame(maxWidth: .infinity, maxHeight: .infinity)
            if inspector {
                Divider()
                ScrollView { inspectorContents.padding(16) }
                    .frame(width: 270).background(Color(nsColor: .controlBackgroundColor))
                    .accessibilityIdentifier(page == .upscale ? "upscaleInspector" : "generationInspector")
            }
        }
    }
    private var generationMainArea: some View {
        VStack(spacing: 10) {
            if api.running {
                HStack { Label("本地 API 正在接收任务", systemImage: "network"); Spacer(); Button("管理服务") { page = .api } }
                    .font(.caption).padding(8).background(ciderAccent.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
            }
            if page == .studio, studio.creationKind == "image", !store.busy, starterNeedsModel {
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("开始第一份作品").font(.headline)
                        Text("先选用途。优先使用本机已有的兼容模型。").font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("先做一张图") { Task { await startStillImage(editing: false) } }
                    Button("先修一张图") { Task { await startStillImage(editing: true) } }
                }.padding(10).background(ciderAccent.opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
                    .disabled(assetControlsLocked || store.externalServiceActive || checkingStarterModel)
                    .accessibilityIdentifier("starterImageActions")
            }
            GeometryReader { proxy in
                ScrollView(.vertical) {
                    VStack(spacing: 10) {
                        // A poster image has an intrinsic size. Bound the stage
                        // to the viewport so it cannot push history offscreen.
                        mediaStage.frame(maxWidth: .infinity)
                            .frame(height: max(170, proxy.size.height
                                - (historyJobs.isEmpty ? 0 : 66)
                                - (studio.draft.operation == "video.keyframes" ? 122 : videoUpscaling || studio.draft.assets.isEmpty ? 0 : 80))).layoutPriority(1)
                        if !historyJobs.isEmpty { resultStrip }
                        if studio.draft.operation == "video.keyframes" { keyframeInputs }
                        else if !videoUpscaling, !studio.draft.assets.isEmpty { inputStrip }
                    }.frame(minHeight: proxy.size.height)
                }.accessibilityIdentifier("canvasScrollArea")
            }.frame(minHeight: 170, maxHeight: .infinity)
            composer
            if hasDetailedRunStatus { runStatus }
            else if let job = statusJob {
                Text("\(stateName(job.state)) · \(String(format: "%.1f", job.elapsed)) 秒")
                    .font(.caption2).foregroundStyle(.tertiary).frame(maxWidth: .infinity, alignment: .trailing)
            }
        }.padding(.horizontal, 18).padding(.bottom, 12)
            .frame(minWidth: 480)
            .onDrop(of: videoUpscaling ? [.fileURL] : [.fileURL, .image], isTargeted: $dropping) { providers in
                guard !assetControlsLocked, studio.supportsImageInputs || studio.supportsVideoInputs else { return false }
                guard !videoUpscaling || !upscaleControlsLocked else { return false }
                return studio.beginImageImportProviders(providers)
            }
    }
    private var mediaStage: some View {
        VStack(spacing: 8) {
            HStack(spacing: 10) {
                if store.livePreview != nil, store.livePreviewWorkflowID == nil {
                    Label("实时采样预览", systemImage: "photo")
                        .font(.caption.weight(.medium)).foregroundStyle(.secondary)
                    Spacer(minLength: 0)
                } else if let job = selectedJob {
                    Label(compareOriginal ? (job.request.operation == "video.keyframes"
                        ? (comparisonInputRole == "last_frame" ? "输入尾帧" : "输入首帧") : "输入素材")
                        : job.request.operation?.hasSuffix(".upscale") == true ? "超分结果" : "生成结果",
                        systemImage: job.outputMediaKind.symbol)
                        .font(.caption.weight(.medium)).foregroundStyle(.secondary)
                    Spacer(minLength: 0)
                    if job.upscaleComparisonSource == nil, job.request.inputs?.first != nil {
                        if job.request.operation == "video.keyframes" {
                            Menu("对比首尾帧") {
                                Button("查看首帧") { comparisonInputRole = "first_frame"; compareOriginal = true }
                                Button("查看尾帧") { comparisonInputRole = "last_frame"; compareOriginal = true }
                                Button("查看生成视频") { compareOriginal = false }
                            }.font(.caption).accessibilityIdentifier("compareKeyframes")
                        } else {
                            Toggle(job.outputMediaKind == .video ? "对比输入" : "对比原图", isOn: $compareOriginal).toggleStyle(.button).font(.caption)
                                .accessibilityIdentifier("compareOriginal")
                        }
                    }
                    if job.outputMediaKind == .image {
                        Button { useResultForVideo(job) } label: { Label("图生视频", systemImage: "video.badge.plus") }
                            .disabled(historySourceLocked).accessibilityIdentifier("useResultForVideo")
                            .help("将此图片的副本用作视频首帧")
                        Button { Task {
                            if await studio.editResult(job) { imageUpscaling = false; focusInput(); page = .studio }
                        } } label: { Label("继续编辑", systemImage: "pencil") }
                            .disabled(store.busy || assetControlsLocked).accessibilityIdentifier("editResult")
                    } else if !compareOriginal {
                        Button { useVideoAsUpscaleSource(job) } label: {
                            Label(videoUpscaling ? "用作超分源" : "超分此视频", systemImage: "arrow.up.left.and.arrow.down.right")
                        }.disabled(upscaleControlsLocked).accessibilityIdentifier("useVideoAsUpscaleSource")
                    }
                    Menu {
                        if job.outputMediaKind == .image {
                            Button("超分此图…") { openUpscale(kind: "image", source: job.request.output) }
                                .disabled(upscaleControlsLocked)
                        }
                        Button("另存为…") { exportResult(job.request.output) }
                        Button("在 Finder 中显示") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: job.request.output)]) }
                        Button("复用参数") { reuseParameters(job) }.disabled(store.busy || assetControlsLocked)
                        Button(resultDeletionTitle(for: job), role: .destructive) { trashResults(resultDeletionIDs(for: job)) }.disabled(store.busy)
                    } label: { Image(systemName: "ellipsis.circle") }
                        .menuStyle(.borderlessButton).frame(width: 24).help(resultMetadata(job))
                } else if let asset = previewAsset {
                    let index = (studio.draft.assets.firstIndex(where: { $0.id == asset.id }) ?? 0) + 1
                    Label(studio.draft.operation == "video.keyframes" ? (asset.id == studio.draft.lastImageID ? "视频尾帧" : "视频首帧")
                          : studio.draft.operation == "video.image" ? "视频首帧"
                          : studio.draft.isNativeUpscale ? (asset.mediaKind == "video" ? "源视频" : "源图片")
                          : studio.draft.activeAssets.count == 1 ? "编辑原图" : "参考图 \(index)", systemImage: asset.mediaKind == "video" ? "film" : "photo")
                        .font(.caption.weight(.medium)).foregroundStyle(.secondary)
                    Text(assetTitle(asset)).font(.caption).foregroundStyle(.tertiary).lineLimit(1).truncationMode(.middle)
                    Spacer(minLength: 0)
                    if studio.draft.modelID == "qwen-image-2.1", editingImage {
                        Button { annotationAsset = asset } label: { Label("圈选修改", systemImage: "pencil.tip.crop.circle") }
                            .disabled(store.busy || assetControlsLocked).accessibilityIdentifier("annotateImage")
                            .help("在原图上圈选或涂抹，为修改提供位置提示")
                    }
                } else {
                    Label("画布", systemImage: "photo").font(.caption).foregroundStyle(.secondary)
                    Spacer()
                }
                if !outputJobs.isEmpty {
                    Button { page = .library } label: { Image(systemName: "clock.arrow.circlepath") }
                        .buttonStyle(.borderless).help("全部历史结果").accessibilityLabel("全部历史结果")
                }
            }.controlSize(.small).frame(height: 24)
            if let data = store.livePreview, store.livePreviewWorkflowID == nil {
                TinyLivePreview(data: data, step: store.livePreviewStep, total: store.livePreviewTotal)
            } else if let job = selectedJob {
                let comparison = job.upscaleComparisonSource
                let path = compareOriginal ? ((job.request.operation == "video.keyframes"
                    ? job.request.inputs?.first(where: { $0.role == comparisonInputRole })?.path
                    : job.request.inputs?.first?.path) ?? job.request.output) : job.request.output
                if job.outputMediaKind == .video, let comparison {
                    VideoUpscaleComparison(originalPath: comparison, resultPath: job.request.output).id(job.id)
                        .accessibilityIdentifier("videoUpscaleComparison")
                } else if StudioMediaKind(path: path) == .video {
                    StudioOutputPreview(path: path).frame(maxWidth: .infinity, maxHeight: .infinity).accessibilityIdentifier("generatedVideo")
                } else {
                    InteractiveMediaPreview(path: comparison == nil ? path : job.request.output,
                                            maxPixel: comparison == nil ? 2400 : 4096,
                                            comparisonSourcePath: comparison)
                        .accessibilityIdentifier("generatedImage")
                }
            } else if let asset = previewAsset {
                if asset.mediaKind == "video" {
                    VideoOutputPreview(path: asset.path).id(asset.path).accessibilityIdentifier("editingVideo")
                } else {
                    InteractiveMediaPreview(path: asset.path).accessibilityIdentifier("editingImage")
                }
            } else {
                VStack(spacing: 12) {
                    Image(systemName: videoUpscaling ? "film" : editingImage ? "photo.badge.plus" : "sparkles.rectangle.stack")
                        .font(.system(size: 36, weight: .ultraLight)).foregroundStyle(ciderAccent.opacity(0.75))
                    Text(studio.supportsVideoInputs ? "选择要超分的视频"
                         : studio.draft.isNativeUpscale ? "选择要超分的图片"
                         : studio.draft.operation == "video.keyframes" ? "从首尾两张图片开始"
                         : studio.draft.operation.hasSuffix("generate") ? "把想法变成画面" : "从一张图片开始").font(.title2.weight(.medium))
                    Text(workflowDescription).font(.callout).multilineTextAlignment(.center).foregroundStyle(.secondary)
                    if !videoUpscaling, studio.supportsImageInputs {
                        Button(action: chooseImages) { Label("选择图片", systemImage: "plus") }.disabled(assetControlsLocked)
                        Text("也可以拖入或粘贴图片").font(.caption).foregroundStyle(.tertiary)
                    }
                }.frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }.padding(12)
            .background(Color.primary.opacity(0.025), in: RoundedRectangle(cornerRadius: 16))
            .overlay(RoundedRectangle(cornerRadius: 16).stroke(dropping ? ciderAccent : Color.primary.opacity(0.06), lineWidth: 1))
    }
    private func resultMetadata(_ job: NativeJob) -> String {
        if compareOriginal { return "输入素材" }
        let dimensions = "\(job.request.width) × \(job.request.height)"
        let detail: String
        if job.outputMediaKind == .video, job.request.model == UpscaleModelChoice.relayVSR.rawValue,
           let data = job.resultJSON?.data(using: .utf8),
           let result = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
           let frames = result["frames"] as? Int, let fps = result["fps"] as? Double {
            let rate = fps.formatted(.number.precision(.fractionLength(0...3)))
            detail = "\(frames) 帧 · \(rate) FPS"
        } else if job.outputMediaKind == .video {
            detail = "\(job.request.frames) 帧 · \(job.request.fps ?? 24) FPS · 种子 \(job.request.seed)"
        } else {
            detail = job.request.operation == "image.upscale" ? "超分结果" : "种子 \(job.request.seed)"
        }
        return "\(dimensions) · \(detail)" + (job.routeSummary.map { " · \($0)" } ?? "")
    }
    private var resultStrip: some View {
        HStack(spacing: 8) {
            Label("历史\(historyKind.title)", systemImage: "clock.arrow.circlepath").font(.caption).foregroundStyle(.secondary)
                .fixedSize().help(videoUpscaling ? "点击预览后可用作超分源，或右键直接使用" : "点击预览；⌘ 点击多选，Shift 连续选择")
            ScrollView(.horizontal) { LazyHStack(spacing: 8) {
                ForEach(historyJobs) { job in
                    resultThumbnail(job, height: 52, orderedIDs: historyIDs, keepsCreationMode: true).frame(width: historyKind == .video ? 84 : 56)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(selectedJob?.id == job.id ? ciderAccent : Color.primary.opacity(0.1), lineWidth: selectedJob?.id == job.id ? 2 : 1))
                        .contextMenu {
                            Button("查看\(historyKind.title)") { selected = job.id; compareOriginal = false }
                            if job.outputMediaKind == .image {
                                Button("用作视频首帧") { useResultForVideo(job) }.disabled(historySourceLocked)
                            } else {
                                Button(videoUpscaling ? "用作超分源" : "超分此视频") { useVideoAsUpscaleSource(job) }
                                    .disabled(upscaleControlsLocked)
                            }
                            if imageUpscaling {
                                Button("用作超分原图") { useHistoryAsUpscaleSource(job) }
                                    .disabled(historySourceLocked)
                                    .accessibilityIdentifier("useHistoryAsUpscaleSource-\(job.id)")
                            }
                            Button("复用参数") { reuseParameters(job) }.disabled(store.busy || assetControlsLocked)
                            Button("删除\(historyDeletionIDs(for: job).count > 1 ? "所选" : "")\(historyKind.title)（移到废纸篓）", role: .destructive) { trashResults(historyDeletionIDs(for: job)) }.disabled(store.busy)
                        }.help("\(operationName(job.request.operation ?? "image.generate")) · \(job.request.width) × \(job.request.height) · 种子 \(job.request.seed)\n单击查看；⌘ 点击多选，Shift 连续选择")
                        .accessibilityIdentifier("\(historyKind == .video ? "historyVideo" : "historyImage")-\(job.id)")
                }
            }.padding(2) }.frame(height: 56).accessibilityIdentifier("historyThumbnails")
            if selectedHistoryIDs.count > 1 {
                Menu("\(selectedHistoryIDs.count) 项") {
                    Button("取消选择") { resultSelection.clear() }
                    Button("删除所选 \(selectedHistoryIDs.count) 个\(historyKind.title)", role: .destructive) { trashResults(selectedHistoryIDs) }.disabled(store.busy)
                }.menuStyle(.borderlessButton).fixedSize().font(.caption).accessibilityIdentifier("historySelectionActions")
            }
        }.frame(height: 56).accessibilityIdentifier(historyKind == .video ? "videoHistoryStrip" : "imageHistoryStrip")
    }
    private func historyDeletionIDs(for job: NativeJob) -> Set<UUID> {
        selectedHistoryIDs.contains(job.id) ? selectedHistoryIDs : [job.id]
    }
    private var historySourceLocked: Bool {
        store.busy || submitting || studio.imageInputsBusy || store.externalServiceActive
    }
    private func useResultForVideo(_ job: NativeJob) {
        guard !historySourceLocked else { return }
        studio.beginVideoFromResult(job) {
            showingVideoImages = false
            imageUpscaling = false; focusInput(); page = .studio
        }
    }
    private var starterNeedsModel: Bool {
        let path = studio.draft.modelPath
        if !studio.draft.hasReadableModelInstallation { return true }
        let canonical = URL(fileURLWithPath: path).resolvingSymlinksInPath().path
        let model = studio.draft.modelID
        guard let report = library.inspection(modelID: model, path: canonical) else { return false }
        let downloaded = library.installations.contains { $0.modelID == model && $0.path == canonical && $0.repository != nil }
        return downloaded ? report.status != "files_present" : report.status == "incomplete"
    }
    private var prefersCompactStarter: Bool {
        StudioDraft.prefersCompactStarter(physicalMemory: studio.physicalMemoryBytes)
    }
    private func starterLibraryEntry(_ modelID: String) -> String {
        prefersCompactStarter && modelID == Qwen21Installation.modelID ? Qwen21Installation.turboID : modelID
    }
    private func starterInstallation(_ modelID: String) async -> String? {
        let compactFlux = prefersCompactStarter && modelID == "flux2-klein-4b"
        func fitsStarter(_ path: String) -> Bool {
            !prefersCompactStarter || compactFlux || (modelID == Qwen21Installation.modelID && Qwen21Installation.isDualConvRotTurbo(at: path))
        }
        func ready(_ path: String, downloaded: Bool) async -> Bool {
            guard await library.canUseForCreation(modelID: modelID, path: path, downloaded: downloaded) else { return false }
            guard compactFlux else { return true }
            let side = StudioDraft.compactStarterSide(physicalMemory: studio.physicalMemoryBytes)
            return await Task.detached {
                var probe = NativeRequest(prompt: "A photograph", output: "/tmp/turbocider-starter-plan.png")
                probe.model = "flux2-klein-4b"; probe.operation = "image.generate"
                probe.width = side; probe.height = side; probe.residency = "streamed"
                guard let payload = try? JSONEncoder().encode(probe) else { return false }
                return (try? NativeEngine.planSchema1(payload, installation: URL(fileURLWithPath: path))) != nil
            }.value
        }
        let registered = library.installations.filter { $0.modelID == modelID && fitsStarter($0.path) }
        let configured = studio.draft.modelPaths[modelID] ?? ""
        if !configured.isEmpty, fitsStarter(configured) {
            let path = URL(fileURLWithPath: configured).resolvingSymlinksInPath().path
            let downloaded = registered.contains { $0.path == path && $0.repository != nil }
            if await ready(path, downloaded: downloaded) { return path }
        }
        for item in registered {
            if await ready(item.path, downloaded: item.repository != nil) { return item.path }
        }
        return nil
    }
    private func resumeStarterIfReady() async {
        guard let starter = starterModelID, page == .models,
              librarySelection == starterLibraryEntry(starter), studio.draft.modelID == starter else { return }
        let workspace = studio.workspaceResetID
        guard let path = await starterInstallation(starter), starterModelID == starter, page == .models,
              librarySelection == starterLibraryEntry(starter), studio.draft.modelID == starter, studio.workspaceResetID == workspace,
              !assetControlsLocked, !store.busy, !store.externalServiceActive else { return }
        starterModelID = nil
        studio.selectInstallation(modelID: starter, path: path)
        page = .studio
    }
    private func startStillImage(editing: Bool) async {
        guard !checkingStarterModel else { return }
        checkingStarterModel = true
        defer { checkingStarterModel = false }
        let workspace = studio.workspaceResetID
        let originalModel = studio.draft.modelID, originalOperation = studio.draft.operation
        let operations = editing ? ["image.edit", "image.transform"] : ["image.generate"]
        let candidates = studio.models.filter { model in model.executor && operations.contains(where: model.supports) }
        var available: (model: StudioModel, path: String)?
        for candidate in candidates {
            if let path = await starterInstallation(candidate.id) {
                available = (candidate, path)
                break
            }
        }
        guard page == .studio, studio.workspaceResetID == workspace, studio.draft.modelID == originalModel,
              studio.draft.operation == originalOperation, !assetControlsLocked, !store.busy, !store.externalServiceActive else { return }
        let defaultStarter = prefersCompactStarter ? Qwen21Installation.modelID : "flux2-klein-4b"
        guard let model = available?.model
            ?? candidates.first(where: { $0.id == defaultStarter })
            ?? candidates.first(where: { candidate in LibraryRecipe.all.contains { $0.modelID == candidate.id && $0.downloadVariants.contains(where: \.runnable) } }),
            let operation = operations.first(where: model.supports) else {
            page = .models
            return
        }
        if studio.draft.modelID != model.id { studio.selectModel(model.id) }
        studio.changeOperation(operation)
        if studio.draft.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || studio.draft.prompt == StudioDraft().prompt {
            studio.draft.prompt = editing ? "保留主体和构图，改善自然光与色彩。" : "窗边的一杯咖啡，柔和的晨光，暖色静物摄影。"
        }
        studio.save()
        if let path = available?.path {
            studio.selectInstallation(modelID: model.id, path: path)
            if prefersCompactStarter && model.id == "flux2-klein-4b", studio.draft.activeLoRAs.isEmpty,
               studio.draft.streaming.selection == .off, !studio.draft.usesANE {
                studio.draft.residency = "streamed"
                let side = StudioDraft.compactStarterSide(physicalMemory: studio.physicalMemoryBytes)
                studio.draft.width = side; studio.draft.height = side
                studio.save()
            }
        } else {
            starterModelID = model.id
            librarySelection = starterLibraryEntry(model.id)
            page = .models
        }
    }
    private func useVideoAsUpscaleSource(_ job: NativeJob) {
        let date = job.createdAt.formatted(date: .abbreviated, time: .shortened)
        openUpscale(kind: "video", source: job.request.output, videoSourceName: "历史视频 · \(date)")
    }
    private var videoImageHistoryButton: some View {
        Button {
            keyframeHistoryRole = studio.draft.operation == "video.keyframes"
                ? (studio.draft.firstKeyframe == nil ? .first : .last) : nil
            showingVideoImages = true
        } label: { Label("从历史图片选择", systemImage: "photo.on.rectangle") }
            .font(.caption).disabled(historySourceLocked || imageHistoryJobs.isEmpty)
            .accessibilityIdentifier("chooseVideoImageHistory")
            .popover(isPresented: $showingVideoImages) {
                VStack(alignment: .leading, spacing: 12) {
                    Text("选择视频\(keyframeHistoryRole?.title ?? "首帧")").font(.headline)
                    Text("使用生成、编辑或超分结果的副本，原图片会保留。").font(.caption).foregroundStyle(.secondary)
                    ScrollView {
                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 96))], spacing: 10) {
                            ForEach(imageHistoryJobs) { job in
                                Button {
                                    if studio.draft.operation == "video.keyframes", let role = keyframeHistoryRole {
                                        importKeyframe(URL(fileURLWithPath: job.request.output), role: role)
                                    } else { useResultForVideo(job) }
                                } label: {
                                    VStack(spacing: 4) {
                                        MediaPreview(path: job.request.output, maxPixel: 240, cacheThumbnail: true).frame(height: 88)
                                        Text(job.request.prompt).font(.caption2).lineLimit(1)
                                    }.frame(maxWidth: .infinity).contentShape(Rectangle())
                                }.buttonStyle(.plain).disabled(historySourceLocked)
                                    .help(job.request.prompt).accessibilityLabel("用作视频\(keyframeHistoryRole?.title ?? "首帧")：\(job.request.prompt)")
                                    .accessibilityIdentifier("videoSourceImage-\(job.id)")
                            }
                        }.padding(2)
                    }
                    Button("关闭") { showingVideoImages = false }.frame(maxWidth: .infinity, alignment: .trailing)
                }.padding(16).frame(width: 390, height: 350)
            }
    }
    private func useHistoryAsUpscaleSource(_ job: NativeJob) {
        guard imageUpscaling, !historySourceLocked, job.hasOutput else { return }
        upscaleSourcePath = job.request.output
        // Clear even when selecting the same path (onChange would not run).
        selected = nil; compareOriginal = false; resultSelection.clear()
    }
    private var composer: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !studio.draft.isNativeUpscale {
            HStack {
                Text(editingImage ? "想修改哪里？" : "描述你的想法").font(.subheadline.weight(.medium))
                if store.busy { Text("修改将用于下一次生成").font(.caption2).foregroundStyle(.secondary) }
                Spacer()
                if studio.draft.modelID == "qwen-image-2.1" {
                    Menu("灵感") {
                        ForEach(Qwen21PromptExample.allCases, id: \.self) { example in
                            Button(example.title) { studio.applyQwen21Example(example) }
                                .disabled(studio.draft.assets.count < example.referenceCount)
                        }
                    }.menuStyle(.borderlessButton).fixedSize().font(.caption)
                        .disabled(studio.imageInputsBusy || store.busy || submitting)
                }
            }
                PromptEditor(text: $studio.draft.prompt, placeholder: promptPlaceholder, editable: !preparingSubmission) {
                    studio.beginPasteImage()
                }.frame(height: 58).accessibilityIdentifier("prompt")
            }
            generationControls
            if studio.draft.modelID == "z-image-turbo" { PromptCapacityView(studio: studio, busy: store.busy || submitting) }
        }.padding(12).background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).stroke(Color.primary.opacity(0.1), lineWidth: 1))
    }
    private var generationControls: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 10) {
                if videoUpscaling {
                    upscaleVideoSourceControl
                } else if studio.supportsImageInputs || !studio.draft.assets.isEmpty {
                    Menu {
                        Button("选择图片…", action: chooseImages)
                            .disabled(!studio.supportsImageInputs || studio.draft.assets.count >= referenceImportLimit)
                        Button("粘贴图片") { studio.beginPasteImage() }
                            .disabled(!studio.supportsImageInputs || studio.draft.assets.count >= referenceImportLimit)
                        if studio.canUndoAssets { Divider(); Button("撤销素材修改") { studio.undoAssetChange() } }
                    } label: { Image(systemName: "plus.circle").font(.title3) }
                        .menuStyle(.borderlessButton).fixedSize().disabled(assetControlsLocked)
                        .accessibilityLabel("添加图片").accessibilityIdentifier("addImages")
                }
                if !videoUpscaling {
                    Text(studio.draft.isNativeUpscale ? "单步恢复 · 无需提示词" : studio.draft.qwen21TurboSummary ?? "\(studio.draft.steps) 步")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if !studio.draft.isNativeUpscale, studio.draft.assets.count > studio.draft.activeAssets.count,
                   studio.creationKind != "video" || studio.draft.activeAssets.isEmpty {
                    Button(studio.creationKind == "video" ? "使用图片生成视频" : "使用已添加图片") {
                        if let operation = imageInputOperation { studio.changeOperation(operation); focusInput() }
                    }.font(.caption).disabled(store.busy || assetControlsLocked || imageInputOperation == nil)
                }
                if ["video.image", "video.keyframes"].contains(studio.draft.operation) { videoImageHistoryButton }
                Spacer(minLength: 0)
                if studio.creationKind != "video" && !studio.draft.isNativeUpscale {
                    Menu {
                        Button("原始输出") { studio.selectGenerationUpscale(nil) }
                        Button("超分 ×2") { studio.selectGenerationUpscale(.x2plus) }
                        Button("超分 ×4") { studio.selectGenerationUpscale(.x4plus) }
                    } label: {
                        Text(studio.draft.upscaleAfterGeneration ? "超分 ×\(studio.draft.upscaleVariant.scale)" : "原始输出").font(.caption)
                    }.menuStyle(.borderlessButton).fixedSize()
                        .disabled(store.busy || submitting || store.externalServiceActive || studio.imageInputsBusy)
                        .accessibilityIdentifier("generationUpscale").help("生成后超分")
                }
                if let studioGenerationTask {
                    Button("取消本次提交") { studioGenerationTask.cancel() }.accessibilityIdentifier("cancelStudioGeneration")
                }
                Button(action: generate) {
                    Label(submitting ? "已提交"
                          : studio.draft.isNativeUpscale ? "开始\(studio.creationKind == "video" ? "视频" : "图像")超分"
                          : (studio.creationKind == "video" ? "生成视频" : editingImage ? "生成修改" : "生成图片"), systemImage: "arrow.up")
                        .padding(.horizontal, 8).padding(.vertical, 4)
                }.buttonStyle(.borderedProminent).keyboardShortcut(.return, modifiers: .command)
                    .disabled(store.externalServiceActive || store.requiresProcessRestart || store.workerCleanupPending ||
                              (store.busy && (studio.draft.usesANE || studio.draft.usesRuntimeANE)) || submitting || studio.imageInputsBusy ||
                              generationBlocker != nil)
                    .accessibilityIdentifier("generate").help("⌘ Return")
            }
            if let notice = studio.draft.qwen21EditStreamingNotice {
                Label(notice, systemImage: "memorychip").font(.caption).foregroundStyle(.secondary)
                    .accessibilityIdentifier("qwenEditStreamingNotice")
            }
            if studio.imageImportTask != nil {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(studio.cancellingImageImport ? "正在取消导入…" : studio.supportsVideoInputs ? "正在导入视频…" : "正在导入图片…")
                    Spacer()
                    Button("取消导入") { studio.cancelImageImport() }
                        .disabled(studio.cancellingImageImport)
                        .accessibilityIdentifier("cancelStudioImageImport")
                }.font(.caption).accessibilityIdentifier("studioImageImportStatus")
            }
            if !store.busy, !submitting, !studio.imageInputsBusy, let blocker = generationBlocker,
               (studio.draft.isNativeUpscale || !studio.draft.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) {
                HStack(alignment: .top) {
                    Label(blocker, systemImage: "info.circle").font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    if !studio.draft.hasReadableModelInstallation {
                        Button("选择模型") {
                            if page == .upscale { showUpscaleModelLibrary(studio.draft.modelID) }
                            else { librarySelection = studio.draft.modelID; page = .models }
                        }.font(.caption)
                    }
                    else if studio.selectedStreamingTargetIssue != nil {
                        Button("关闭校准档位") { studio.setStreamingSelection(.off) }
                            .font(.caption).disabled(assetControlsLocked || store.externalServiceActive)
                            .accessibilityIdentifier("repairPublicStreamingSelection")
                    }
                    else if !studio.draft.qwen21TurboConfigurationIssues.isEmpty {
                        Button("应用 Turbo 设置") { studio.applyQwen21TurboPreset() }
                            .font(.caption).disabled(assetControlsLocked || store.externalServiceActive)
                            .accessibilityIdentifier("repairTurboSettings")
                    }
                    else if studio.draft.operation == "video.keyframes", studio.draft.firstKeyframe == nil {
                        Button("选择首帧") { chooseKeyframe(.first) }.font(.caption).disabled(assetControlsLocked)
                    }
                    else if studio.draft.operation == "video.keyframes", studio.draft.lastKeyframe == nil {
                        Button("选择尾帧") { chooseKeyframe(.last) }.font(.caption).disabled(assetControlsLocked)
                    }
                    else if !videoUpscaling, studio.supportsImageInputs, studio.draft.operation != "image.generate", studio.draft.activeAssets.isEmpty {
                        Button("添加图片", action: chooseImages).font(.caption).disabled(assetControlsLocked)
                    }
                    else if !videoUpscaling || !studio.draft.activeAssets.isEmpty { Button("查看设置") { inspector = true }.font(.caption) }
                }.accessibilityIdentifier("generationRequirement")
            }
        }
    }
    private var upscaleVideoSourceControl: some View {
        let source = studio.draft.activeAssets.first
        return HStack(spacing: 8) {
            Button(action: chooseUpscaleVideo) {
                Label(source == nil ? "选择视频…" : "更换视频…", systemImage: "folder")
            }.disabled(upscaleControlsLocked || showingVideoPicker)
                .accessibilityIdentifier("chooseUpscaleVideo")
            if let source {
                VStack(alignment: .leading, spacing: 3) {
                    Text("超分源视频").font(.caption2).foregroundStyle(.secondary)
                    Text(source.name).font(.caption.weight(.medium)).lineLimit(1).truncationMode(.middle)
                }.help(source.name).accessibilityElement(children: .combine)
                    .accessibilityIdentifier("upscaleVideoSource")
            }
            if studio.canUndoAssets {
                Button(action: studio.undoAssetChange) { Image(systemName: "arrow.uturn.backward") }
                    .buttonStyle(.borderless).disabled(upscaleControlsLocked)
                    .help("撤销超分源更改").accessibilityLabel("撤销超分源更改")
            }
        }
    }
    private var promptEnhancementSettings: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("蒙版示例：参考 1 为原图，参考 2 为白色编辑区 / 黑色保留区蒙版。圈选示例直接使用带标注的图片。示例会替换提示词与参数，不是自动 prompt rewriting。")
                .font(.caption2).foregroundStyle(.secondary)
            Toggle("自动增强提示词", isOn: $studio.draft.promptEnhance)
                .disabled(store.busy || submitting)
                .accessibilityIdentifier("qwen21PromptEnhance")
            if studio.draft.promptEnhance {
                if studio.draft.operation == "image.edit" {
                    Toggle("允许 PE-I2I FP32 视觉（未通过编辑质量验收）",
                           isOn: $studio.draft.promptEnhanceEditExperimental)
                        .disabled(store.busy || submitting)
                        .accessibilityIdentifier("qwen21PromptEnhanceEditExperimental")
                    Text("默认关闭。使用 PE-I2I 模型及 8 位参考图；PNG 已完成字节对齐，JPEG 解码仍有差异。编辑可能改变未指定区域或细节。")
                        .font(.caption2).foregroundStyle(.orange)
                }
                HStack {
                    TextField(studio.draft.operation == "image.edit" ? "PE-I2I 安装目录" : "PE-T2I 安装目录",
                              text: $studio.draft.promptEnhancerPath)
                    Button("选择…") {
                        let panel = NSOpenPanel()
                        panel.canChooseDirectories = true; panel.canChooseFiles = false
                        panel.allowsMultipleSelection = false
                        if panel.runModal() == .OK, let url = panel.url {
                            studio.draft.promptEnhancerPath = url.path
                        }
                    }
                }.disabled(store.busy || submitting)
                Text(studio.draft.operation == "image.edit"
                     ? "图片提示词增强可能耗时数十分钟，不改变设置的输出画幅。"
                     : "提示词增强可能耗时数分钟，不改变设置的输出画幅。")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        }
    }
    private func importKeyframe(_ url: URL, role: StudioKeyframeRole) {
        guard !historySourceLocked else { return }
        studio.beginKeyframeImport(url, role: role) {
            showingVideoImages = false; keyframeHistoryRole = nil
            focusInput(studio.draft.keyframe(role))
        }
    }
    private func chooseKeyframe(_ role: StudioKeyframeRole) {
        let panel = NSOpenPanel(); panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = false
        panel.message = "选择视频\(role.title)图片，另一帧会保留。"
        if panel.runModal() == .OK, let url = panel.url { importKeyframe(url, role: role) }
    }
    private var keyframeInputs: some View {
        VStack(spacing: 6) {
            HStack(spacing: 8) {
                keyframeCard(.first)
                Button { studio.swapKeyframes(); focusInput() } label: { Image(systemName: "arrow.left.arrow.right") }
                    .buttonStyle(.borderless).help("交换首帧与尾帧").accessibilityLabel("交换首尾帧")
                    .accessibilityIdentifier("swapKeyframes")
                    .disabled(historySourceLocked || studio.draft.firstKeyframe == nil || studio.draft.lastKeyframe == nil)
                keyframeCard(.last)
            }
            Text(studio.draft.modelID == "ltx-2.5-distilled"
                 ? "两张图片按输出画幅缩放；尾帧是生成引导，结尾可能有重绘差异。"
                 : "H3 可仅设置首帧；尾帧可选。设置两张图片时，会生成它们之间的过渡。")
                .font(.caption2).foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .leading)
        }.frame(height: 112).accessibilityElement(children: .contain).accessibilityIdentifier("keyframeInputs")
    }
    private func keyframeCard(_ role: StudioKeyframeRole) -> some View {
        let asset = studio.draft.keyframe(role)
        let frame = role == .first ? 1 : max(1, studio.draft.frames)
        let time = Double(frame - 1) / Double(max(1, studio.draft.fps))
        return HStack(spacing: 8) {
            Button {
                if let asset { focusInput(asset) } else { chooseKeyframe(role) }
            } label: {
                Group {
                    if let asset { MediaPreview(path: asset.path, maxPixel: 180) }
                    else { Image(systemName: "photo.badge.plus").font(.title2).foregroundStyle(.secondary) }
                }.frame(width: 60, height: 60).background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 6))
                    .clipShape(RoundedRectangle(cornerRadius: 6))
            }.buttonStyle(.plain).disabled(historySourceLocked)
                .accessibilityLabel("\(asset == nil ? "选择" : "查看")\(role.title)")
                .accessibilityIdentifier("keyframePreview-\(role.rawValue)")
            VStack(alignment: .leading, spacing: 4) {
                Text(role.title).font(.caption.weight(.semibold))
                Text("第 \(frame) 帧 · \(String(format: "%.2f", time)) 秒").font(.caption2).foregroundStyle(.secondary)
                Menu(asset == nil ? "选择图片" : "更换图片") {
                    Button("从文件选择…") { chooseKeyframe(role) }
                    Button("从历史图片选择…") { keyframeHistoryRole = role; showingVideoImages = true }
                        .disabled(imageHistoryJobs.isEmpty)
                    Menu("已添加的图片") {
                        ForEach(studio.draft.assets.filter { $0.mediaKind == "image" }) { item in
                            Button(item.name) { studio.selectKeyframeAsset(item.id, role: role); focusInput(studio.draft.keyframe(role)) }
                                .disabled(item.id == (role == .first ? studio.draft.lastImageID : studio.draft.initImageID))
                        }
                    }.disabled(studio.draft.assets.isEmpty)
                    if asset != nil {
                        Divider()
                        Button("移除\(role.title)", role: .destructive) { studio.removeKeyframe(role); focusInput() }
                    }
                }.menuStyle(.borderlessButton).fixedSize().font(.caption)
                    .disabled(historySourceLocked).accessibilityIdentifier("chooseKeyframe-\(role.rawValue)")
            }
            Spacer(minLength: 0)
        }.padding(8).frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.primary.opacity(0.025), in: RoundedRectangle(cornerRadius: 9))
            .overlay(RoundedRectangle(cornerRadius: 9).stroke(asset == nil ? Color.primary.opacity(0.1) : ciderAccent.opacity(0.45)))
            .help(asset?.name ?? "尚未选择\(role.title)")
    }
    private var inputStrip: some View {
        HStack(spacing: 10) {
            ScrollView(.horizontal) {
                HStack(spacing: 8) {
                    ForEach(Array(studio.draft.assets.enumerated()), id: \.element.id) { index, asset in
                        HStack(spacing: 7) {
                            Image(systemName: "line.3.horizontal")
                                .font(.system(size: 10, weight: .semibold)).foregroundStyle(.secondary)
                                .frame(width: 12, height: 46).contentShape(Rectangle())
                                .draggable(StudioReferenceDrag(id: asset.id, workspaceID: studio.workspaceResetID))
                                .help("拖动把手调整参考图顺序")
                                .accessibilityLabel("调整参考图 \(index + 1) 顺序")
                                .accessibilityIdentifier("dragReference-\(index)")
                            Button {
                                if ["image.transform", "image.upscale", "video.image", "video.upscale"].contains(studio.draft.operation) { studio.selectSourceAsset(asset.id) }
                                focusInput(asset)
                            } label: {
                                Group {
                                    if asset.mediaKind == "video" { VideoThumbnail(path: asset.path, maxPixel: 160) }
                                    else { MediaPreview(path: asset.path, maxPixel: 160) }
                                }.frame(width: 54, height: 54).clipShape(RoundedRectangle(cornerRadius: 6))
                            }.buttonStyle(.plain).accessibilityLabel("查看参考图 \(index + 1)")
                                .accessibilityIdentifier("previewReference-\(index)")
                            VStack(alignment: .leading, spacing: 6) {
                                Text("图 \(index + 1)").font(.caption.weight(.semibold))
                                Menu {
                                    if studio.draft.isNativeUpscale {
                                        Button("设为源媒体") {
                                            studio.changeOperation(asset.mediaKind == "video" ? "video.upscale" : "image.upscale")
                                            studio.selectSourceAsset(asset.id); focusInput(asset)
                                        }.disabled(store.busy)
                                    } else {
                                        Button("仅编辑这张") { studio.useOnlyAssetForEditing(asset.id); focusInput(asset) }.disabled(store.busy)
                                        Button("调整尺寸…") { preparationAsset = asset }.disabled(store.busy)
                                    }
                                    if studio.draft.modelID == "qwen-image-2.1" {
                                        Button("圈选修改…") { annotationAsset = asset }.disabled(store.busy || !editingImage)
                                    }
                                    Divider()
                                    Button("向前移动") { studio.move(asset.id, offset: -1) }.disabled(index == 0)
                                    Button("向后移动") { studio.move(asset.id, offset: 1) }.disabled(index == studio.draft.assets.count - 1)
                                    Button("移除", role: .destructive) { studio.remove(asset.id) }
                                } label: { Image(systemName: "ellipsis") }.menuStyle(.borderlessButton).frame(width: 22)
                                    .accessibilityLabel("参考图 \(index + 1) 操作")
                            }
                        }.padding(5).contentShape(Rectangle())
                            .background(referenceDropTarget == asset.id ? ciderAccent.opacity(0.18) : (selectedJob == nil && previewAsset?.id == asset.id ? ciderAccent.opacity(0.1) : Color.primary.opacity(0.025)), in: RoundedRectangle(cornerRadius: 9))
                            .overlay(RoundedRectangle(cornerRadius: 9).stroke(referenceDropTarget == asset.id || (selectedJob == nil && previewAsset?.id == asset.id) ? ciderAccent : .clear, lineWidth: referenceDropTarget == asset.id ? 2.5 : 1.5))
                            .opacity(studio.draft.activeAssets.contains(asset) ? 1 : 0.55)
                            .help("\(asset.name) · \(asset.width) × \(asset.height) · 拖动左侧把手可调整顺序").disabled(assetControlsLocked)
                            .dropDestination(for: StudioReferenceDrag.self) { items, _ in
                                defer { referenceDropTarget = nil }
                                guard !assetControlsLocked, items.count == 1,
                                      let item = items.first, item.workspaceID == studio.workspaceResetID,
                                      studio.draft.assets.contains(where: { $0.id == item.id }) else { return false }
                                studio.reorderAsset(item.id, to: asset.id)
                                return true
                            } isTargeted: { targeted in
                                if targeted && !assetControlsLocked { referenceDropTarget = asset.id }
                                else if referenceDropTarget == asset.id { referenceDropTarget = nil }
                            }
                    }
                }.padding(2)
            }.frame(height: 70)
            if (studio.supportsImageInputs || studio.supportsVideoInputs) && studio.draft.assets.count < referenceImportLimit {
                Button(action: chooseImages) { Image(systemName: "plus").frame(width: 28, height: 32) }
                    .buttonStyle(.borderless).help("添加参考图").accessibilityLabel("添加参考图").disabled(assetControlsLocked)
            }
            if studio.draft.activeAssets.count > 1 {
                Text("按图 1、图 2…\n描述各图的用途")
                    .font(.caption2).foregroundStyle(.secondary).fixedSize()
            }
        }
    }
    @ViewBuilder private var inspectorContents: some View {
        if page == .upscale && studio.draft.isNativeUpscale {
            VStack(alignment: .leading, spacing: 14) {
                Text("超分设置").font(.headline)
                UpscaleModelPicker(studio: studio, modelID: upscaleModelSelection, kind: upscaleKind,
                                  locked: upscaleControlsLocked)
                Button(studio.draft.modelPath.isEmpty ? "下载或导入模型…" : "管理模型") {
                    showUpscaleModelLibrary(studio.draft.modelID)
                }.disabled(upscaleControlsLocked).accessibilityIdentifier("manageUpscaleModels")
                Divider()
                if studio.draft.isRelayVSR {
                    if let source = studio.draft.activeAssets.first,
                       (1...2048).contains(source.width), (1...2048).contains(source.height) {
                        LabeledContent("输出尺寸", value: "\(source.width * 2) × \(source.height * 2)")
                    }
                    LabeledContent("权重加载", value: "SSD 流式")
                    if upscaleKind == "video" {
                        Toggle("保留原音轨", isOn: $studio.draft.audio)
                            .disabled(upscaleControlsLocked)
                    }
                } else {
                    SeedVR2UpscaleControls(studio: studio, locked: upscaleControlsLocked)
                }
            }
        } else { generationInspector }
    }

    private var generationInspector: some View {
        VStack(alignment: .leading, spacing: 18) {
            Text("生成设置").font(.headline)
            VStack(alignment: .leading, spacing: 8) {
                Picker("模型", selection: Binding(get: { studio.draft.modelID }, set: { studio.changeModel($0) })) {
                    ForEach(studio.creationModels) { item in
                        let downloaded = StudioDraft.hasReadableModelInstallation(at: studio.draft.modelPaths[item.id])
                        let name = item.id == Qwen21Installation.modelID
                            ? Qwen21Installation.displayName(at: studio.draft.modelPaths[item.id] ?? "") : item.displayName
                        Label("\(name) · \(downloaded ? "已配置" : "未配置")",
                              systemImage: downloaded ? "checkmark.circle.fill" : "arrow.down.circle")
                            .tag(item.id)
                    }
                }.disabled(store.busy || studio.imageInputsBusy).accessibilityIdentifier("studioModel")
                if studio.draft.modelID == "z-image-turbo" {
                    let versions = ZImageInstallation.choices(library.installations, currentPath: studio.draft.modelPath)
                    if !versions.isEmpty {
                        Picker("权重版本", selection: Binding(get: { studio.draft.modelPath }, set: {
                            studio.selectInstallation(modelID: "z-image-turbo", path: $0)
                        })) {
                            ForEach(versions) { version in Text(version.title).tag(version.path) }
                        }
                        .disabled(store.busy || submitting || studio.imageInputsBusy || library.busy || store.externalServiceActive)
                        .accessibilityIdentifier("zImageWeightVersion")
                        Text("选择已安装的版本；可在模型中心下载其他版本。")
                            .font(.caption2).foregroundStyle(.secondary)
                    }
                }
                if studio.draft.modelID == Qwen21Installation.modelID {
                    let versions = Qwen21Installation.choices(library.installations, currentPath: studio.draft.modelPath)
                    if !versions.isEmpty {
                        Picker("权重版本", selection: Binding(get: { studio.draft.modelPath }, set: {
                            studio.selectInstallation(modelID: Qwen21Installation.modelID, path: $0)
                        })) {
                            ForEach(versions) { version in Text(version.title).tag(version.path) }
                        }.disabled(store.busy || submitting || studio.imageInputsBusy || library.busy || store.externalServiceActive)
                            .accessibilityIdentifier("qwenWeightVersion")
                    }
                }
                Text(studio.draft.accelerationHint).font(.caption).foregroundStyle(.secondary)
                if studio.draft.modelID == "ltx-2.5-distilled", !studio.draft.usesPublicStreaming,
                   studio.draft.residency != "streamed" {
                    Button("开启默认流式加载") { studio.setLTXResidency("streamed") }
                        .disabled(store.busy || submitting || studio.imageInputsBusy || store.externalServiceActive)
                        .accessibilityIdentifier("enableLTXStreaming")
                }
                Button(studio.draft.hasReadableModelInstallation ? "管理模型" : "选择模型…") {
                    librarySelection = studio.draft.modelID
                    page = .models
                }
            }
            Divider()
            if studio.draft.modelID == "ltx-2.5-distilled" {
                LabeledContent("采样步数", value: "\(StudioDraft.ltxSteps) 步（固定）")
                    .accessibilityIdentifier("ltxFixedSteps")
            } else if studio.draft.hasQwen21TurboCheckpoint {
                LabeledContent("采样步数", value: "8 步（Turbo 固定）")
                    .accessibilityIdentifier("qwenTurboFixedSteps")
            } else { VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("采样步数")
                    TextField("采样步数", value: $studio.draft.steps, format: .number)
                        .textFieldStyle(.roundedBorder).accessibilityIdentifier("steps")
                        .disabled(studio.draft.qwen21TurboLoRA != nil || studio.draft.modelID == "seedvr2-3b")
                    Button("重置") { studio.draft.steps = studio.draft.qwen21TurboLoRA != nil ? 6 : (model?.default_steps ?? 4) }
                }
                Text(studio.draft.modelID == "seedvr2-3b" ? "SeedVR2 固定为单步恢复；不使用文本提示词，不自动截帧。"
                     : studio.draft.qwen21TurboLoRA != nil ? "Turbo 快速模式固定使用专用 6 步采样。"
                     : studio.draft.hasQwen21TurboCheckpoint ? "Qwen Image 2.1 Turbo 固定使用 8 步采样。"
                     : studio.draft.usesQwen21FastReferenceEncoding ? "快速 512 参考编码使用基础采样：20–40 步，默认 40 步。可自行选择 25 步等配置。"
                     : studio.draft.modelID == "qwen-image-2.1" && (!studio.draft.activeLoRAs.isEmpty || studio.draft.qwen21DiTCache != "off") ? "普通 LoRA 与 DiT 缓存使用基础采样：20–40 步，默认 40 步。可自行选择 25 步等配置。"
                     : studio.draft.modelID.hasPrefix("z-image-turbo") ? "1–50 步，默认 \(model?.default_steps ?? 8) 步。其他步数的画质与加速收益需自行验证。" : "1–50 步，默认 \(model?.default_steps ?? 4) 步。")
                    .font(.caption2).foregroundStyle(.secondary)
                if studio.draft.modelID == "qwen-image-2.1", studio.draft.activeLoRAs.isEmpty, studio.draft.steps == 6 {
                    Button("基础模型改用 40 步") { studio.draft.steps = 40 }.font(.caption)
                    Text("当前未启用六步 LoRA；基础模型推荐使用 40 步。")
                        .font(.caption2).foregroundStyle(.secondary)
                }
            } }
            DisclosureGroup("画幅与分辨率") {
            VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .bottom) {
                VStack(alignment: .leading, spacing: 4) { Text("宽度").font(.caption2).foregroundStyle(.secondary); TextField("宽", value: $studio.draft.width, format: .number).accessibilityIdentifier("width") }
                Text("×").padding(.bottom, 5)
                VStack(alignment: .leading, spacing: 4) { Text("高度").font(.caption2).foregroundStyle(.secondary); TextField("高", value: $studio.draft.height, format: .number).accessibilityIdentifier("height") }
                Button { let width = studio.draft.width; studio.draft.width = studio.draft.height; studio.draft.height = width } label: { Image(systemName: "arrow.left.arrow.right") }
                    .disabled(studio.draft.width == studio.draft.height).help("交换宽高").accessibilityLabel("交换宽高").padding(.bottom, 3)
            }.textFieldStyle(.roundedBorder).disabled(qwenCanvasLocked)
            if editingImage {
                Button("匹配参考原图 / 自动缩放…") { showingCanvasSizing = true }
                    .disabled(assetControlsLocked || studio.draft.activeAssets.isEmpty)
                    .accessibilityIdentifier("matchReferenceCanvas")
            }
            if studio.draft.modelID == "ltx-2.5-distilled" {
                HStack {
                    Button("5 秒 · 480p 桶") {
                        studio.draft.width = 768; studio.draft.height = 448
                        studio.draft.frames = 121; studio.draft.fps = StudioDraft.ltxFPS
                        studio.draft.steps = StudioDraft.ltxSteps
                    }.font(.caption)
                    Button("5 秒 · 720p 桶") {
                        studio.draft.width = 1280; studio.draft.height = 704
                        studio.draft.frames = 121; studio.draft.fps = StudioDraft.ltxFPS
                        studio.draft.steps = StudioDraft.ltxSteps
                    }.font(.caption)
                }
                Text("LTX 会使用 64 的倍数；480/720 高度分别向下对齐为 448/704。121 帧约 5.04 秒。")
                    .font(.caption2).foregroundStyle(.secondary)
            } else {
                let streamingLimit = studio.draft.operation == "image.generate" &&
                    studio.draft.supportsQwen21ConvrotStreaming && studio.draft.residency == "streamed"
                    ? studio.draft.qwen21ConvrotStreamingMaxSide : nil
                let sharedLimit = studio.draft.usesQwen21SharedReferenceBudget ? studio.draft.qwen21SharedReferenceCanvasPixelLimit : nil
                HStack { ForEach([256, 512, 768, 1024], id: \.self) { size in
                    Button("\(size)") { studio.draft.width = size; studio.draft.height = size }
                        .font(.caption).disabled((qwenCanvasLocked && size != 512) ||
                            size > (streamingLimit ?? 1024) ||
                            (sharedLimit != nil && !studio.draft.allowsQwen21SharedCanvas(width: size, height: size)))
                } }
                if studio.draft.modelID == "qwen-image-2.1" {
                    if let streamingLimit {
                        let tinyHint = studio.draft.hasQwen21TurboCheckpoint && streamingLimit == 512
                            ? "启用 Tiny VAE 最终解码后可使用 1024×1024。" : ""
                        Text("流式加载的宽高上限均为 \(streamingLimit)，可手动输入 32 的倍数。" + tinyHint)
                            .font(.caption2).foregroundStyle(.secondary)
                    } else {
                        Menu("更多比例") {
                            ForEach(Qwen21CanvasPreset.recommended) { preset in
                                Button(preset.title) {
                                    studio.draft.width = preset.width
                                    studio.draft.height = preset.height
                                }.disabled(sharedLimit != nil && !studio.draft.allowsQwen21SharedCanvas(width: preset.width, height: preset.height))
                            }
                        }.accessibilityIdentifier("qwen21CanvasPresets").disabled(qwenCanvasLocked)
                        Text(sharedLimit.map { studio.draft.sharedQwen21CanvasHint(limit: $0) } ?? (qwenCanvasLocked
                             ? "当前 LoRA 或 DiT 缓存路径支持 512 × 512；点击 512 可恢复兼容画布。基础模型关闭这些选项后可使用其他画幅。"
                             : "基础模型可选择其他画幅；更大的画布需要更多时间和内存。"))
                            .font(.caption2).foregroundStyle(.secondary)
                    }
                }
            }
            }
            }
            if studio.creationKind == "video" {
                Divider()
                Text("视频参数").font(.subheadline)
                HStack {
                    TextField("帧数", value: $studio.draft.frames, format: .number).textFieldStyle(.roundedBorder)
                    if studio.draft.modelID == "ltx-2.5-distilled" {
                        Menu("时长预设") {
                            ForEach(1...5, id: \.self) { seconds in
                                let frames = seconds * StudioDraft.ltxFPS + 1
                                Button("约 \(seconds) 秒 · \(frames) 帧") { studio.draft.frames = frames }
                            }
                        }.accessibilityIdentifier("ltxDurationPresets")
                    } else {
                        TextField("FPS", value: $studio.draft.fps, format: .number).textFieldStyle(.roundedBorder)
                    }
                }.disabled(studio.draft.modelID == "seedvr2-3b")
                if studio.draft.modelID == "ltx-2.5-distilled" {
                    LabeledContent("帧率", value: "\(StudioDraft.ltxFPS) FPS（固定）")
                        .accessibilityIdentifier("ltxFixedFPS")
                    Text("可自定义 9–361 帧，帧数需满足 8n+1。")
                        .font(.caption).foregroundStyle(.secondary)
                } else if studio.draft.modelID == "seedvr2-3b" {
                    Text("帧数和 FPS 从源视频读取并锁定；更换源视频会自动更新。")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if model?.canGenerateAudio == true {
                    Toggle(studio.draft.modelID == "ltx-2.5-distilled" ? "同步生成音频" : "生成音频", isOn: $studio.draft.audio).controlSize(.small)
                        .help(studio.draft.modelID == "ltx-2.5-distilled" ? "联合采样音频与视频，输出包含 48 kHz 立体声 AAC 的 MP4。" : "生成包含音频轨道的视频。")
                } else { Text("当前执行器输出无音轨视频。").font(.caption).foregroundStyle(.secondary) }
            }
            if ["image.transform", "video.image"].contains(studio.draft.operation) ||
               (studio.draft.modelID == "ltx-2.5-distilled" && studio.draft.operation == "video.keyframes") {
                Divider()
                HStack { Text(studio.draft.operation == "video.keyframes" ? "首尾帧约束强度" : studio.draft.operation == "video.image" ? "首帧保留强度" : "原图保留强度"); Spacer(); Text(studio.draft.strength, format: .number.precision(.fractionLength(2))).monospacedDigit() }.font(.caption)
                Slider(value: $studio.draft.strength, in: 0...1, step: 0.05)
                    .accessibilityLabel(studio.draft.operation == "video.keyframes" ? "首尾帧约束强度"
                                        : studio.draft.operation == "video.image" ? "首帧保留强度" : "原图保留强度")
                Text(studio.draft.operation.hasPrefix("video.")
                     ? "值越大，输入帧的约束越强；其余画面仍由模型生成，不要求把强度调低才会产生运动。"
                     : "值越大，保留原图越多；1 仅进行 VAE 重建，0 使用完整采样。实际采样步数随强度变化。")
                    .font(.caption2).foregroundStyle(.secondary)
            }
            Divider()
            Text("种子").font(.subheadline)
            Toggle("每次生成随机", isOn: $studio.draft.randomSeed).toggleStyle(.switch).controlSize(.small).accessibilityIdentifier("randomSeed")
            HStack {
                TextField("42", text: $studio.draft.seedText).textFieldStyle(.roundedBorder).disabled(studio.draft.randomSeed).accessibilityIdentifier("seed")
                Button { studio.draft.seedText = String(Int.random(in: 0...2147483647)); studio.draft.randomSeed = false } label: { Image(systemName: "dice") }.help("随机一次并固定种子")
            }
            if studio.draft.usesImageAccelerationSettings {
                Button("高级加速与缓存配置") { showingModelAcceleration = true }
                    .disabled(assetControlsLocked)
                    .accessibilityIdentifier("openModelAcceleration")
            } else {
                VStack(alignment: .leading, spacing: 8) {
                    Text("计算设备").font(.caption)
                    Toggle("GPU", isOn: .constant(true)).toggleStyle(.checkbox).disabled(true)
                    Toggle("额外启用 ANE", isOn: Binding(get: { studio.draft.usesANE }, set: { studio.setANEEnabled($0) }))
                        .toggleStyle(.checkbox).disabled(store.busy || submitting || model?.supports_gpu_ane != true ||
                            (studio.draft.modelID == "ltx-2.5-distilled" && studio.draft.operation == "video.keyframes"))
                        .accessibilityIdentifier("enableANE")
                    Text(studio.draft.aneConfigurationNotice ?? (studio.draft.usesANE
                         ? "生成前检查匹配分区。ANE 不保证更快；首次加载较慢，长文本可优先使用 GPU。" : "默认只使用 GPU。"))
                        .font(.caption2).foregroundStyle(.secondary)
                    if studio.draft.usesANE, let status = store.accelerationStatus { Text(status).font(.caption2).foregroundStyle(.secondary) }
                }
            }
            TinyVAEControls(
                draft: $studio.draft,
                locked: store.busy || submitting || studio.imageInputsBusy || store.externalServiceActive,
                showsUnavailable: studio.draft.usesImageAccelerationSettings
            )
            if studio.draft.blocksOrdinaryQwenLoRA {
                Text("LoRA 暂不可用于此 Qwen 安装。已保存的适配器可在兼容模型中使用。")
                    .font(.caption2).foregroundStyle(.secondary).accessibilityIdentifier("qwenInstalledLoRAUnavailable")
            } else if model?.supports_lora == true {
                Divider()
                HStack {
                    Text("LoRA 独立文件").font(.caption); Spacer()
                    Menu("模型库") {
                        ForEach(library.loras.filter { studio.acceptsLoRA($0) }) { item in
                            Button(item.name) { studio.addLoRA(item) }
                                .disabled(studio.draft.loras.count >= 8 || studio.draft.loras.contains { $0.path == item.path } || !FileManager.default.isReadableFile(atPath: item.path))
                        }
                    }.disabled(!library.loras.contains { studio.acceptsLoRA($0) })
                    Button("添加…", action: chooseLoRA)
                }
                ForEach($studio.draft.loras) { $lora in
                    let index = studio.draft.loras.firstIndex(where: { $0.id == lora.id }) ?? 0
                    VStack(alignment: .leading, spacing: 6) {
                        Toggle(isOn: Binding(get: { lora.enabled }, set: { studio.setLoRAEnabled(lora.id, enabled: $0) })) { Text(URL(fileURLWithPath: lora.path).lastPathComponent).font(.caption2).lineLimit(1).help(lora.path) }.toggleStyle(.checkbox).accessibilityIdentifier("loraEnabled-\(index)")
                        HStack {
                            Picker("角色", selection: $lora.role) {
                                Text("Transformer").tag("transformer")
                                if studio.draft.modelID.hasPrefix("flux2-") { Text("Text Encoder").tag("text_encoder") }
                                if studio.draft.modelID == "ltx-2.5-distilled" { Text("Refiner").tag("refiner") }
                            }.labelsHidden().disabled(studio.draft.qwen21TurboLoRA?.id == lora.id)
                            Text("强度").font(.caption2)
                            TextField("强度", value: $lora.strength, format: .number).textFieldStyle(.roundedBorder).frame(width: 64).disabled(!lora.enabled || studio.draft.qwen21TurboLoRA?.id == lora.id).accessibilityIdentifier("loraStrength-\(index)")
                            Button { studio.removeLoRA(lora.id) } label: { Image(systemName: "trash") }
                                .help("移除 LoRA").accessibilityLabel("移除 \(URL(fileURLWithPath: lora.path).lastPathComponent)")
                        }
                    }
                }
                Text(studio.draft.qwen21TurboLoRA != nil ? "六步 Viggle 使用单个适配器，强度固定为 1；关闭后保留文件。"
                     : studio.draft.hasQwen21TurboCheckpoint ? "Turbo LoRA 使用纯 GPU、8 步采样。M5 16 GB 的 1024×1024 流式单图编辑可用一个已支持的 People Studio 适配器。"
                     : studio.draft.modelID == "qwen-image-2.1" ? "普通 LoRA 使用纯 GPU、20–40 步、512×512，最多 3 张参考图；单个适配器强度默认 1，可输入 −8 到 8。"
                     : "强度默认 1.0；取消勾选会保留文件和强度。可输入 −8 到 8。").font(.caption2).foregroundStyle(.secondary)
                if studio.draft.qwen21TurboLoRA != nil {
                    Button("恢复 Turbo 快速设置") { studio.applyQwen21TurboPreset() }
                        .disabled(store.busy || assetControlsLocked)
                        .accessibilityIdentifier("qwen21TurboPreset")
                    Text("已识别六步 Viggle 适配器；预设保留提示词和参考图。")
                        .font(.caption2).foregroundStyle(.secondary)
                }
                if studio.draft.qwen21TurboLoRA != nil {
                    Text("运行时加载 · 不合并权重").font(.caption)
                    Text("Viggle 推荐强度 1。保留独立 LoRA，避免合并到 BF16 权重造成精度损失。")
                        .font(.caption2).foregroundStyle(.secondary)
                } else {
                    Picker("LoRA 执行策略", selection: $studio.draft.loraStrategy) {
                        Text("自动").tag("auto")
                        ForEach(studio.draft.modelID == "qwen-image-2.1" ? ["inference_time"] : (model?.lora_strategies ?? []), id: \.self) { strategy in
                            Text(strategy == "disk_premerge" ? "离线预融合" :
                                 strategy == "in_memory_merge" ? "内存融合" :
                                 strategy == "inference_time" ? "运行时加载" : strategy).tag(strategy)
                        }
                    }.disabled(studio.draft.activeLoRAs.isEmpty)
                    Text(loraStrategyHint).font(.caption2).foregroundStyle(.secondary)
                    Text(model?.runtime_lora == true ? "运行时按文件身份缓存并应用，不复制整份 checkpoint。" : "此模型要求 LoRA 对应的预融合 checkpoint 与 provenance manifest。")
                        .font(.caption2).foregroundStyle(.secondary)
                }
            }
            if studio.draft.modelID == "qwen-image-2.1", !studio.draft.usesQwen21InstalledRecipe {
                Divider()
                DisclosureGroup("提示词增强") { promptEnhancementSettings.padding(.top, 8) }
            }
            if studio.creationKind != "video" && studio.draft.modelID != "seedvr2-3b" {
                Divider()
                DisclosureGroup("超分设置") {
                UpscaleSettingsView(store: store, studio: studio,
                                    locked: store.busy || submitting || store.externalServiceActive,
                                    showsVariantPicker: false, manageModels: { librarySelection = studio.draft.upscaleVariant.modelID; page = .models })
                }
            }
            if !studio.draft.usesImageAccelerationSettings { otherExecutionSettings }
            Spacer(minLength: 8)
            Text("一次生成一个结果\n图片、提示词与参数均保存在本机。").font(.caption2).foregroundStyle(.secondary)
        }.disabled(assetControlsLocked)
    }
    @ViewBuilder private var otherExecutionSettings: some View {
        DisclosureGroup("高级参数") {
            VStack(alignment: .leading, spacing: 12) {
                Toggle("动态文本长度", isOn: $studio.draft.dynamicText).controlSize(.small)
                ModelLoadingSettings(studio: studio, locked: store.busy || submitting) {
                    if studio.draft.modelID == "ltx-2.5-distilled" {
                        Picker("视频 VAE", selection: Binding(
                            get: { studio.draft.ltxVideoVAE },
                            set: { value in
                                studio.draft.ltxVideoVAE = value
                                if value == "prunavaed", let path = library.prunaVAEPath {
                                    studio.draft.ltxPrunaVAEPath = path
                                }
                                studio.save()
                            })) {
                            Text("Conv VAE（原始）").tag("conv")
                            Text("PrunaVAED（更快解码）").tag("prunavaed")
                        }.disabled(store.busy || submitting || studio.imageInputsBusy)
                            .accessibilityIdentifier("ltxVideoVAE")
                        if studio.draft.ltxVideoVAE == "prunavaed" {
                            Text("剪枝解码器，画面细节与原始 VAE 有差异；仅影响视频解码。")
                                .font(.caption2).foregroundStyle(.secondary)
                            if studio.draft.resolvedPrunaVAEPath == nil {
                                if library.prunaVAEPath != nil {
                                    Button("使用已下载的 PrunaVAED") { library.usePrunaVAE(studio: studio) }
                                        .disabled(library.busy || store.busy || submitting)
                                } else {
                                    Button("从 ModelScope 下载 PrunaVAED（1.33 GB）") {
                                        library.downloadPrunaVAE(studio: studio)
                                    }.disabled(library.busy || store.busy || submitting)
                                        .accessibilityIdentifier("downloadPrunaVAEAdvanced")
                                    if library.busy, let event = library.event {
                                        ProgressView(value: Double(event.completedBytes), total: Double(max(1, event.totalBytes)))
                                    }
                                    if let message = library.message {
                                        Text(message).font(.caption2).foregroundStyle(.secondary)
                                    }
                                }
                            } else {
                                Label("PrunaVAED 已就绪", systemImage: "checkmark.circle").font(.caption2).foregroundStyle(.green)
                            }
                            if studio.draft.usesPublicStreaming {
                                Text("使用 PrunaVAED 前，请将校准内存档位设为关闭。")
                                    .font(.caption2).foregroundStyle(.orange)
                            }
                        }
                        Picker("LTX 后端", selection: $studio.draft.ltxBackend) {
                            Text("自动（C/Metal）").tag("auto")
                            Text("C/Metal").tag("c_metal")
                            Text("C++/MLX（实验）").tag("cpp_mlx")
                                .disabled(studio.draft.operation != "video.generate" ||
                                          studio.draft.usesANE || studio.draft.usesPublicStreaming)
                        }.disabled(studio.draft.operation == "video.keyframes")
                        Toggle("GPU 快速 A/V 调度", isOn: $studio.draft.ltxFastAV)
                            .controlSize(.small)
                            .disabled(!studio.draft.ltxGPUControlsAvailable ||
                                      (studio.draft.usesPublicStreaming && studio.draft.ltxFastAV))
                        Text("Fast A/V 会并行音频分支并合并命令缓冲区；已通过 97 帧 latent 一致性门禁。")
                            .font(.caption2).foregroundStyle(.secondary)
                        Toggle("Video Attention 批处理（实验）",
                               isOn: $studio.draft.ltxVideoAttentionBatch)
                            .controlSize(.small)
                            .disabled(!studio.draft.ltxBatchAvailable ||
                                      (studio.draft.usesPublicStreaming && !studio.draft.ltxVideoAttentionBatch))
                        Text("快速 A/V 与批处理用于纯 GPU C/Metal。批处理要求画质优先。校准内存档位要求开启快速 A/V 并关闭批处理。")
                            .font(.caption2).foregroundStyle(.secondary)
                        Picker("LTX 加速模式", selection: $studio.draft.ltxAccelerationMode) {
                            Text("画质优先（Dense）").tag("quality")
                            Text("Stage-2 Sol 近似").tag("sol")
                            Text("Sol + 256 行文本（最快候选）").tag("fast_approx")
                        }
                        .disabled(store.busy || submitting || studio.draft.operation == "video.keyframes" ||
                                  studio.draft.ltxBackend == "cpp_mlx" ||
                                  (studio.draft.usesPublicStreaming && studio.draft.ltxAccelerationMode == "quality"))
                        Text("近似模式只修改 Stage-2；需要多 prompt/seed 质量回归，720p 自动限制为画质优先。")
                            .font(.caption2).foregroundStyle(.secondary)
                    }
                }
                ModelAccelerationProfileControls(studio: studio, locked: store.busy || submitting)
                Text("加速配置由引擎校验。本次请求的真实执行计划可在任务详情中查看。").font(.caption2).foregroundStyle(.secondary)
            }.padding(.top, 12)
        }
    }
    @ViewBuilder private var runStatus: some View {
        if hasDetailedRunStatus {
            ScrollView(.vertical) {
                runStatusContents.frame(maxWidth: .infinity, alignment: .leading).textSelection(.enabled)
            }
            .frame(minHeight: 36, idealHeight: store.busy ? (store.activeJob?.request.model == "seedvr2-3b" ? 145 : 82) : 44,
                   maxHeight: store.busy ? (store.activeJob?.request.model == "seedvr2-3b" ? 165 : 96) : 70)
            .layoutPriority(2)
        } else {
            runStatusContents
        }
    }
    private var runStatusContents: some View {
        VStack(alignment: .leading, spacing: 6) {
            if let job = store.activeJob {
                if job.request.model == "seedvr2-3b" {
                    SeedVR2RunProgressView(job: job, cancel: { store.cancel() })
                } else {
                let status = job.state == "running" && page == .upscale ? "超分中" : stateName(job.state)
                HStack(alignment: .firstTextBaseline) {
                    Text(phaseName(job.phase)).font(.title3.weight(.semibold))
                    if job.phase == "denoise" { Text("\(job.completed) / \(job.total) 步已完成").font(.title2.weight(.semibold)).monospacedDigit().accessibilityIdentifier("denoiseStepProgress") }
                    Spacer()
                    Text(status).font(.callout).foregroundStyle(.secondary)
                }
                Text(store.actualRoute.map { "实际路径：\($0)" } ?? "实际路径：准备后确认").font(.caption2).foregroundStyle(.secondary)
                if job.total > 0 {
                    ProgressView(value: Double(min(job.completed, job.total)), total: Double(job.total)).tint(ciderAccent)
                } else {
                    ProgressView().controlSize(.small)
                }
                HStack {
                    Text(job.phase == "relayvsr_restore" && job.total == 0
                         ? "已处理 \(job.completed) 帧"
                         : Qwen21MemoryPresentation.progressText(phase: job.phase, completed: job.completed, total: job.total)
                             ?? "\(status) · \(phaseName(job.phase)) \(job.completed)/\(job.total)")
                    Spacer()
                    if job.phase == "denoise", let speed = job.secondsPerStep {
                        Text(String(format: "近期均速 %.2f 秒/步", speed)).monospacedDigit()
                            .help("最近最多 5 个已完成采样步骤的平均耗时，至少完成 2 步后显示；不含加载、文本编码、参考图编码与图像解码。首步离开统计窗口后均值可能下降，这不代表每一步都在编译。")
                    }
                    Text(String(format: "%.1f 秒", job.elapsed)).monospacedDigit()
                    Button("取消") { store.cancel() }.disabled(job.state == "cancelling")
                }.font(.callout)
                if job.phase == "denoise", let speed = job.secondsPerStep, job.completed < job.total {
                    Text("采样阶段预计还需约 \(Int(ceil(speed * Double(job.total - job.completed)))) 秒，图像解码另计。")
                        .font(.caption2).foregroundStyle(.secondary)
                }
                if job.phase == "denoise", job.request.model == "qwen-image-2.1", job.request.operation == "image.edit",
                   let seconds = job.firstDenoiseStepSeconds {
                    Text(String(format: "首步采样 %.2f 秒", seconds)).monospacedDigit()
                        .font(.caption2).foregroundStyle(.secondary)
                        .help(RunInsightsView.firstStepHelp)
                        .accessibilityIdentifier("firstDenoiseStepTiming")
                }
                }
            } else if store.workerCleanupPending { HStack { Text(store.sessionState).font(.caption); Spacer(); Button("检查清理状态") { Task { await store.refreshWorkerCleanup() } } } }
            else if store.busy { HStack { ProgressView().controlSize(.small); Text(store.sessionState).font(.caption); Spacer(); Button("取消") { store.cancel() } } }
            else if submitting || store.resolvingAcceleration {
                HStack { ProgressView().controlSize(.small); Text(store.accelerationStatus ?? (page == .upscale ? "正在准备超分请求…" : "正在准备生成请求…")).font(.callout); Spacer() }
            }
            else if let job = statusJob, studio.message == nil || page != .studio {
                Text("\(stateName(job.state)) · 共用时 \(String(format: "%.1f", job.elapsed)) 秒 · 种子 \(job.request.seed)").font(.caption).foregroundStyle(.secondary)
                if job.state == "failed" || job.state == "interrupted", let error = job.error {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Label(job.state == "failed" ? (page == .upscale ? "超分失败" : "生成失败") : "任务已中断",
                                  systemImage: "exclamationmark.triangle.fill").font(.callout.weight(.medium))
                            Spacer(minLength: 8)
                            Button("恢复这次参数") { reuseParameters(job) }.font(.caption).disabled(assetControlsLocked)
                        }
                        if let summary = Qwen21MemoryPresentation.timeoutSummary(error) {
                            Text(summary).font(.caption).textSelection(.enabled)
                            DisclosureGroup("原生诊断") { Text(error).font(.caption).textSelection(.enabled) }
                        } else {
                            Text(error).font(.caption).textSelection(.enabled)
                        }
                    }.foregroundStyle(.red).padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.red.opacity(0.07), in: RoundedRectangle(cornerRadius: 8))
                        .accessibilityIdentifier("generationFailure")
                }
                if let json = job.resultJSON {
                    Text(RunInsights(json: json).cacheLabel).font(.callout).foregroundStyle(.secondary)
                }
            }
            if let conflict = studio.draft.zImageStreamingConflict() {
                VStack(alignment: .leading, spacing: 6) {
                    Text(conflict).font(.caption).textSelection(.enabled)
                    Button("切换常驻加载，保留当前设置") { studio.useZImageResidentLoading() }
                        .disabled(store.busy || submitting)
                        .accessibilityIdentifier("fixZImageStreamingConflict")
                    Text("常驻加载会使用更多内存。此问题与提示词内容或长度无关。")
                        .font(.caption2).foregroundStyle(.secondary)
                }.accessibilityIdentifier("zImageStreamingConflict")
            }
            if let message = studio.message {
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: "info.circle").foregroundStyle(ciderAccent)
                    Text(message).font(.caption).textSelection(.enabled)
                    Spacer(minLength: 0)
                    Button { studio.message = nil } label: { Image(systemName: "xmark") }
                        .buttonStyle(.plain).help("关闭提示").accessibilityLabel("关闭提示")
                }.padding(10).background(ciderAccent.opacity(0.07), in: RoundedRectangle(cornerRadius: 8))
                    .accessibilityIdentifier("statusMessage")
            }
            if let error = store.storageError {
                Label(error, systemImage: "externaldrive.badge.exclamationmark")
                    .font(.caption).foregroundStyle(.red).textSelection(.enabled)
                    .accessibilityIdentifier("storageError")
            }
        }
    }
    private var modelsPage: some View {
        ModelLibraryView(store: store, studio: studio, library: library, selection: $librarySelection, chooseModel: chooseModel,
                         loadModel: loadModel, useUpscaler: { choice in
                             openUpscale(kind: choice.supportsVideo ? upscaleKind : "image", choice: choice)
                         }, importConfiguration: importConfiguration, operationName: operationName)
            .disabled(preparingSubmission || studio.imageInputsBusy)
    }
    private var tasksPage: some View {
        let deletableJobIDs = store.deletableJobIDs
        let requiredJobIDs = store.requiredJobIDs
        let queue = HistoryTaskQueue(jobs: store.jobs)
        let waitingPositions = Dictionary(uniqueKeysWithValues: queue.waiting.enumerated().map { ($0.element.id, $0.offset + 1) })
        let active = (queue.active + queue.waiting).filter { taskStatus.includes($0) && taskSource.includes($0) }
        let history = queue.history.filter { taskStatus.includes($0) && taskSource.includes($0) }
        let visible = active + history
        let visibleDeletable = deletableJobIDs.intersection(visible.map(\.id))
        let selected = selectedTasks.intersection(visibleDeletable)
        return VStack(alignment: .leading, spacing: 16) {
            Text("任务与历史").font(.largeTitle.weight(.medium))
            HStack(spacing: 12) {
                Label("当前队列", systemImage: "list.number").font(.headline)
                Text("进行中 \(queue.active.count) 项 · 排队 \(queue.waiting.count) 项")
                    .monospacedDigit().foregroundStyle(.secondary)
                Spacer()
                if api.running && !api.shared {
                    Button("查看独立 API 任务") { page = .api }
                        .accessibilityIdentifier("openStandaloneTaskList")
                }
            }.accessibilityElement(children: .contain).accessibilityIdentifier("taskQueueSummary")
            HStack {
                Picker("状态", selection: $taskStatus) {
                    ForEach(HistoryTaskStatus.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }.fixedSize().accessibilityIdentifier("historyStatusFilter")
                Picker("来源", selection: $taskSource) {
                    ForEach(HistoryTaskSource.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }.fixedSize().accessibilityIdentifier("historySourceFilter")
                Spacer()
                Text("显示 \(visible.count) 项").foregroundStyle(.secondary)
            }
            HStack {
                Button(selected == visibleDeletable && !selected.isEmpty ? "取消全选" : "全选当前 \(visibleDeletable.count) 项") {
                    selectedTasks = selected == visibleDeletable ? [] : visibleDeletable
                }.disabled(visibleDeletable.isEmpty).accessibilityIdentifier("selectAllTasks")
                Text("已选择 \(selected.count) 项").font(.callout).foregroundStyle(.secondary)
                Button("删除所选任务", role: .destructive) { deleteTasks(selected) }
                    .disabled(selected.isEmpty).accessibilityIdentifier("deleteSelectedTasks")
                Spacer()
                Button("清空全部任务历史", role: .destructive) {
                    performTaskAction { try store.clearHistory(); selectedTasks = [] }
                }.disabled(deletableJobIDs.isEmpty).accessibilityIdentifier("clearTaskHistory")
            }
            if let taskActionError {
                HStack(alignment: .top) {
                    Label(taskActionError, systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.red).textSelection(.enabled)
                    Spacer()
                    Button { self.taskActionError = nil } label: { Image(systemName: "xmark") }
                        .buttonStyle(.plain).accessibilityLabel("关闭任务操作提示")
                }.font(.callout).accessibilityIdentifier("taskActionError")
            }
            if deletableJobIDs.count < store.jobs.count {
                Text("进行中的任务及其依赖的记录会保留。").font(.caption).foregroundStyle(.secondary)
            }
            if !store.deletedJobs.isEmpty {
                Button("撤销删除 \(store.deletedJobs.count) 项任务") {
                    performTaskAction { try store.undoDeleteJob() }
                }.accessibilityIdentifier("undoDeleteJob")
            }
            if !active.isEmpty {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        ForEach(active) { job in
                            taskRow(job, canDelete: false, required: false, waitingPosition: waitingPositions[job.id])
                            if job.id != active.last?.id { Divider() }
                        }
                    }.padding(.horizontal, 12)
                }.frame(height: min(CGFloat(active.count) * 62, 196))
                    .background(Color.primary.opacity(0.035), in: RoundedRectangle(cornerRadius: 8))
                    .accessibilityIdentifier("currentTaskQueue")
            }
            List {
                if !history.isEmpty {
                    Section("历史记录") {
                        ForEach(history) { job in
                            taskRow(job, canDelete: deletableJobIDs.contains(job.id), required: requiredJobIDs.contains(job.id))
                        }
                    }
                }
            }.listStyle(.inset)
                .overlay {
                    if visible.isEmpty { ContentUnavailableView(store.jobs.isEmpty ? "还没有任务" : "没有符合筛选的任务", systemImage: "list.bullet.rectangle") }
                }
            runStatus
        }.padding(28).onChange(of: visibleDeletable, initial: true) { _, ids in selectedTasks.formIntersection(ids) }
    }
    private func taskRow(_ job: NativeJob, canDelete: Bool, required: Bool, waitingPosition: Int? = nil) -> some View {
        let source = HistoryTaskSource(job: job)
        let operation = operationName(job.request.operation ?? "image.generate")
        let prompt = job.request.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let title = prompt.isEmpty ? (job.inputAssets?.first?.name ?? operation) : prompt
        return HStack(alignment: .firstTextBaseline, spacing: 12) {
            DisclosureGroup {
                if let name = job.workflowName { Label(name, systemImage: "square.grid.2x2").font(.caption).foregroundStyle(.secondary) }
                Text(job.request.prompt).textSelection(.enabled)
                if job.request.model == "qwen-image-2.1", job.request.operation == "image.edit" {
                    Text("模型参考编码：\(job.request.qwen21_reference_size ?? 1024)\((job.request.qwen21_reference_size ?? 1024) == 512 ? " · 近似" : " · 标准")")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if let json = job.resultJSON {
                    RunInsightsView(json: json, firstDenoiseStepSeconds:
                        job.request.model == "qwen-image-2.1" && job.request.operation == "image.edit" ? job.firstDenoiseStepSeconds : nil)
                }
                if let error = job.error { Text(error).foregroundStyle(.red).textSelection(.enabled) }
                HStack {
                    Button("复用参数") { reuseParameters(job) }.disabled(assetControlsLocked)
                    if job.hasOutput {
                        Button("查看结果") { showResult(job) }
                        Button("删除\(job.outputMediaKind.title)", role: .destructive) {
                            performTaskAction { try moveResultsToTrash([job.id]) }
                        }.disabled(store.busy)
                    }
                    if job.outputDeleted == true { Text("\(job.outputMediaKind.title)已删除").foregroundStyle(.secondary) }
                    Button("删除任务记录", role: .destructive) { deleteTasks([job.id]) }
                        .disabled(!canDelete).accessibilityIdentifier("deleteJob")
                }.buttonStyle(.borderless).accessibilityElement(children: .contain)
                if let json = job.resultJSON { DisclosureGroup("执行与性能详情") { Text(json).font(.system(.caption, design: .monospaced)).textSelection(.enabled) } }
            } label: {
                HStack(spacing: 10) {
                    if job.isTerminal {
                        Toggle("选择任务：\(title)", isOn: Binding(
                            get: { selectedTasks.contains(job.id) },
                            set: { if $0 { selectedTasks.insert(job.id) } else { selectedTasks.remove(job.id) } }
                        )).toggleStyle(.checkbox).labelsHidden().disabled(!canDelete)
                            .accessibilityIdentifier("selectTask-\(job.id)")
                    }
                    VStack(alignment: .leading) {
                        Text(title).lineLimit(1)
                        Text("\(source.rawValue) · \(job.workflowName ?? operation) · \(job.request.width)×\(job.request.height) · 种子 \(job.request.seed)")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    if required {
                        Label("后续任务依赖", systemImage: "lock").font(.caption).foregroundStyle(.secondary)
                    }
                    if let waitingPosition {
                        Text("排队第 \(waitingPosition) 位").font(.caption).monospacedDigit()
                    } else {
                        VStack(alignment: .trailing, spacing: 2) {
                            Text(stateName(job.state)).font(.caption)
                            if job.state == "running", job.total > 0 {
                                Text("\(phaseName(job.phase)) \(min(job.completed, job.total))/\(job.total)")
                                    .font(.caption2).foregroundStyle(.secondary).monospacedDigit()
                            }
                        }
                    }
                }
            }
            if HistoryTaskQueue.canCancel(job, activeJobID: store.activeJob?.id) {
                Button(job.state == "queued" ? "取消排队" : "终止任务") {
                    guard let current = store.jobs.first(where: { $0.id == job.id }),
                          HistoryTaskQueue.canCancel(current, activeJobID: store.activeJob?.id) else { return }
                    performTaskAction { try store.cancelGeneration(current.id) }
                }.buttonStyle(.borderless).accessibilityIdentifier("cancelTask-\(job.id)")
            }
        }.accessibilityElement(children: .contain).padding(.vertical, 6)
    }
    private var libraryPage: some View {
        let output = outputJobs
        let query = resultSearch.trimmingCharacters(in: .whitespacesAndNewlines)
        let visible = output.filter { resultMedia.includes($0, matching: query) }
        let orderedIDs = visible.map(\.id)
        let visibleIDs = Set(orderedIDs)
        return VStack(alignment: .leading, spacing: 18) {
            Text("素材库").font(.largeTitle.weight(.medium))
            Text("单击选择，Ctrl/⌘ 点击多选，Shift 点击连续选择；双击查看结果。").foregroundStyle(.secondary)
            if let error = store.retainedResultsError {
                Label(error, systemImage: "externaldrive.badge.exclamationmark")
                    .font(.callout).foregroundStyle(.red).textSelection(.enabled)
                    .accessibilityIdentifier("retainedResultsError")
            }
            HStack {
                Picker("类型", selection: $resultMedia) {
                    ForEach(HistoryMediaFilter.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }.fixedSize().accessibilityIdentifier("historyMediaFilter")
                TextField("搜索提示词", text: $resultSearch).textFieldStyle(.roundedBorder)
                    .accessibilityIdentifier("historyMediaSearch")
                Text("显示 \(visible.count) 项").foregroundStyle(.secondary)
            }
            resultSelectionControls(orderedIDs: orderedIDs, selected: resultSelection.ids.intersection(visibleIDs))
            ScrollView {
                if output.isEmpty, store.retainedResultsError == nil {
                    ContentUnavailableView("还没有生成结果", systemImage: "photo", description: Text("在创作中生成图片或视频。"))
                } else if !output.isEmpty, visible.isEmpty {
                    ContentUnavailableView("没有符合条件的素材", systemImage: "magnifyingglass")
                }
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 180))], spacing: 18) {
                    ForEach(visible) { job in
                        VStack(alignment: .leading, spacing: 8) {
                            resultThumbnail(job, height: 180, orderedIDs: orderedIDs)
                            Label(operationName(job.request.operation ?? (job.outputMediaKind.rawValue + ".generate")), systemImage: job.outputMediaKind.symbol)
                                .font(.caption2).foregroundStyle(.secondary)
                            Text(job.request.prompt).font(.caption).lineLimit(2)
                            HStack {
                                Text("种子 \(job.request.seed)").font(.caption2).foregroundStyle(.secondary)
                                Spacer()
                                Button { showResult(job) } label: { Image(systemName: "arrow.up.left.and.arrow.down.right") }.help("查看结果")
                                Button { trashResults(resultDeletionIDs(for: job, visible: visibleIDs)) } label: { Image(systemName: "trash") }
                                    .help(resultDeletionTitle(for: job, visible: visibleIDs)).disabled(store.busy).accessibilityIdentifier("trashOutput")
                            }
                        }.padding(8)
                            .background(resultSelection.ids.contains(job.id) ? ciderAccent.opacity(0.10) : .clear, in: RoundedRectangle(cornerRadius: 10))
                            .overlay(RoundedRectangle(cornerRadius: 10).stroke(resultSelection.ids.contains(job.id) ? ciderAccent : .clear, lineWidth: 2))
                            .contextMenu {
                                Button("查看结果") { showResult(job) }
                                if job.outputMediaKind == .image {
                                    Button("用作视频首帧") { useResultForVideo(job) }.disabled(historySourceLocked)
                                } else {
                                    Button("超分此视频") { useVideoAsUpscaleSource(job) }.disabled(upscaleControlsLocked)
                                }
                                Button("复用参数") { reuseParameters(job) }.disabled(store.busy || assetControlsLocked)
                                Button(resultDeletionTitle(for: job, visible: visibleIDs), role: .destructive) {
                                    trashResults(resultDeletionIDs(for: job, visible: visibleIDs))
                                }.disabled(store.busy)
                            }
                    }
                }.padding(2)
            }
            runStatus
        }.padding(28).onChange(of: visibleIDs, initial: true) { _, ids in resultSelection.retain(ids) }
    }
    private func resultSelectionControls(orderedIDs: [UUID], selected: Set<UUID>) -> some View {
        HStack {
            Text("已选择 \(selected.count) 项").font(.callout).foregroundStyle(.secondary)
            Button("全选当前 \(orderedIDs.count) 项") { resultSelection.selectAll(orderedIDs) }
                .disabled(orderedIDs.isEmpty).accessibilityIdentifier("selectAllOutputs")
            Button("取消选择") { resultSelection.clear() }.disabled(selected.isEmpty)
            Spacer()
            Button("删除所选结果", role: .destructive) { trashResults(selected) }
                .disabled(store.busy || selected.isEmpty).help("将所选结果移到废纸篓")
                .accessibilityIdentifier("trashSelectedOutputs")
        }
    }
    private func resultThumbnail(_ job: NativeJob, height: CGFloat, orderedIDs: [UUID]? = nil, keepsCreationMode: Bool = false) -> some View {
        StudioResultThumbnail(path: job.request.output, maxPixel: max(160, Int(height * 2)))
            .frame(height: height).frame(maxWidth: .infinity)
            .accessibilityHidden(true)
            .overlay(alignment: .topTrailing) {
                if resultSelection.ids.contains(job.id) {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(.white, ciderAccent).padding(4).allowsHitTesting(false)
                }
            }
            .overlay {
                ResultSelectionTarget(label: "选择\(job.outputMediaKind.title)：\(job.request.prompt)，种子 \(job.request.seed)", selected: resultSelection.ids.contains(job.id)) { flags, clicks in
                    let toggle = !flags.intersection([.control, .command]).isEmpty
                    resultSelection.select(job.id, orderedIDs: orderedIDs ?? outputIDs, toggle: toggle, range: flags.contains(.shift))
                    if resultSelection.ids.contains(job.id) { selected = job.id; compareOriginal = false; showingRecentResults = false }
                    if clicks == 2 && !toggle && !flags.contains(.shift) && !keepsCreationMode { showResult(job) }
                }
            }
    }
    private func showResult(_ job: NativeJob) {
        openingResult = page == .studio ? nil : ResultOpening(id: job.id)
        selected = job.id; imageUpscaling = false; compareOriginal = false; showingRecentResults = false
        resultSelection.select(job.id, orderedIDs: outputIDs)
        page = .studio
    }
    private func reuseParameters(_ job: NativeJob) {
        guard !assetControlsLocked else { return }
        if imageUpscaling || studio.historyReuseReplacesDraft(job) { pendingHistoryReuse = job }
        else { applyHistoryParameters(job, preserve: true) }
    }
    private func historyReuseSheet(_ job: NativeJob) -> some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("复用任务参数").font(.headline)
            Text("可以保留当前草稿，稍后从工具栏恢复。").foregroundStyle(.secondary)
            HStack {
                Button("取消") { pendingHistoryReuse = nil }.keyboardShortcut(.cancelAction)
                Spacer()
                Button("替换草稿", role: .destructive) {
                    pendingHistoryReuse = nil
                    applyHistoryParameters(job, preserve: false)
                }
                Button("保留草稿并复用") {
                    pendingHistoryReuse = nil
                    applyHistoryParameters(job, preserve: true)
                }.buttonStyle(.borderedProminent).keyboardShortcut(.defaultAction)
            }
        }.padding(22).frame(width: 420)
    }
    private var preservedDraftsSheet: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("保留的草稿").font(.headline)
            List(studio.preservedHistoryDrafts) { entry in
                let draft = entry.draft
                HStack {
                    VStack(alignment: .leading) {
                        if let source = entry.imageUpscaleSource {
                            Text(source.isEmpty ? "图片超分" : URL(fileURLWithPath: source).lastPathComponent).lineLimit(1)
                            Text(draft.upscaleVariant.title).font(.caption).foregroundStyle(.secondary)
                        } else {
                            Text(draft.prompt.isEmpty ? operationName(draft.operation) : draft.prompt).lineLimit(1)
                            Text("\(draft.modelID) · \(draft.width)×\(draft.height)").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                    Button("恢复") {
                        guard !assetControlsLocked,
                              studio.restorePreservedHistoryDraft(entry.id, imageUpscaleSource: imageUpscaling ? upscaleSourcePath : nil) else { return }
                        pendingUpscaleReuseSource = entry.imageUpscaleSource
                        showingPreservedDrafts = false
                    }.disabled(assetControlsLocked)
                }
            }.listStyle(.inset).frame(minHeight: 160, idealHeight: 250, maxHeight: 330)
            HStack { Spacer(); Button("关闭") { showingPreservedDrafts = false }.keyboardShortcut(.cancelAction) }
        }.padding(22).frame(width: 470)
    }
    private func applyHistoryParameters(_ job: NativeJob, preserve: Bool) {
        guard !assetControlsLocked,
              studio.reuse(job, preservingCurrentDraft: preserve, imageUpscaleSource: imageUpscaling ? upscaleSourcePath : nil) else { return }
        pendingUpscaleReuseSource = UpscaleVariant.from(modelID: job.request.model) != nil ? job.request.inputs?.first?.path ?? "" : nil
        imageUpscaling = UpscaleVariant.from(modelID: job.request.model) != nil
        if imageUpscaling { upscaleSourcePath = job.request.inputs?.first?.path ?? "" }
        focusInput(); page = job.request.operation?.hasSuffix(".upscale") == true ? .upscale : .studio
    }
    private func resultDeletionIDs(for job: NativeJob, visible: Set<UUID>? = nil) -> Set<UUID> {
        let selected = visible.map { resultSelection.ids.intersection($0) } ?? resultSelection.ids
        return selected.contains(job.id) ? selected : [job.id]
    }
    private func resultDeletionTitle(for job: NativeJob, visible: Set<UUID>? = nil) -> String {
        let count = resultDeletionIDs(for: job, visible: visible).count
        return count > 1 ? "删除所选 \(count) 个结果（移到废纸篓）" : "删除\(job.outputMediaKind.title)（移到废纸篓）"
    }
    private func deleteTasks(_ ids: Set<UUID>) {
        performTaskAction { try store.deleteJobs(ids); selectedTasks.subtract(ids) }
    }
    private func performTaskAction(_ action: () throws -> Void) {
        do { try action(); taskActionError = nil }
        catch { taskActionError = error.localizedDescription }
    }
    private func chooseModel(_ id: String) {
        let modelID = id == Qwen21Installation.turboID ? Qwen21Installation.modelID : id
        let panel = NSOpenPanel(); panel.canChooseDirectories = true; panel.canChooseFiles = false
        panel.message = "选择与 \(id == Qwen21Installation.turboID ? Qwen21Installation.turboName : modelID) 对应的本地模型目录。TurboCider 会在打开时校验所需权重。"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if id == Qwen21Installation.turboID, !Qwen21Installation.isTurbo(at: url.path) {
            studio.message = "所选目录的优先权重不是 Qwen Image 2.1 Turbo，请选择原始 Turbo 权重所在的独立目录。"
            return
        }
        if modelID == "z-image-turbo" {
            var shared: URL?
            if ZImageInstallation.needsSharedText(url) {
                let textPanel = NSOpenPanel(); textPanel.canChooseDirectories = true; textPanel.canChooseFiles = false
                textPanel.message = "此模型缺少文本组件。选择包含 text_encoder 和 tokenizer 的 Qwen3-4B 模型目录，例如 FLUX.2-klein-4B。"
                if let path = studio.draft.modelPaths["flux2-klein-4b"], !path.isEmpty { textPanel.directoryURL = URL(fileURLWithPath: path) }
                guard textPanel.runModal() == .OK, let selected = textPanel.url else { return }
                shared = selected
            }
            do { try studio.installZImage(model: url, sharedText: shared) }
            catch { studio.message = error.localizedDescription }
        } else {
            library.useInstallation(modelID: modelID, path: url.path, studio: studio, checkSelectedFolder: true) {
                if modelID == Qwen21Installation.modelID {
                    studio.selectInstallation(modelID: modelID, path: url.path)
                } else {
                    studio.draft.modelPaths[modelID] = url.path
                    studio.selectModel(modelID)
                    studio.save()
                }
            }
        }
    }
    private func importConfiguration() {
        let panel = NSOpenPanel(); panel.allowedContentTypes = [.json]
        panel.message = "选择 TurboCider App 生成配置，恢复模型、LoRA、提示词和加速设置。"
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try studio.importConfiguration(from: url)
                imageUpscaling = false; compareOriginal = false; page = .studio
            }
            catch { studio.message = "无法导入生成配置：\(error.localizedDescription)" }
        }
    }
    private func chooseImages() {
        let panel = NSOpenPanel(); panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = !studio.draft.isNativeUpscale
        if panel.runModal() == .OK { studio.beginImageImportFiles(panel.urls) }
    }
    private func chooseUpscaleVideo() {
        guard videoUpscaling, !upscaleControlsLocked, !showingVideoPicker else { return }
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.movie]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.title = "选择用于超分的视频"
        panel.prompt = "导入视频"
        showingVideoPicker = true
        let onSelection: (NSApplication.ModalResponse) -> Void = { response in
            showingVideoPicker = false
            guard response == .OK, videoUpscaling, !upscaleControlsLocked, let url = panel.url else { return }
            studio.beginImageImportFiles([url])
        }
        if let window = NSApp.keyWindow ?? NSApp.mainWindow {
            panel.beginSheetModal(for: window, completionHandler: onSelection)
        } else {
            panel.begin(completionHandler: onSelection)
        }
    }
    private func chooseLoRA() {
        guard studio.draft.loras.count < 8 else { studio.message = "最多可配置 8 个 LoRA 文件。"; return }
        let panel = NSOpenPanel(); panel.canChooseDirectories = false; panel.canChooseFiles = true
        panel.allowsMultipleSelection = false; panel.message = "选择独立的 .safetensors LoRA 文件。文件不会复制或合并进基础 checkpoint。"
        panel.allowedContentTypes = [UTType(filenameExtension: "safetensors") ?? .data]
        if let split = ZImageInstallation.splitDirectory(URL(fileURLWithPath: studio.draft.modelPath)) {
            panel.directoryURL = split.appendingPathComponent("loras")
        }
        if panel.runModal() == .OK, let url = panel.url {
            studio.addLoRA(url.path)
            library.registerLoRA(url, modelID: studio.draft.modelID)
        }
    }
    private func loadModel(_ id: String) {
        guard !store.externalServiceActive else { studio.message = "请先停止本地 API 服务，再加载 App 创作会话。"; return }
        guard let path = studio.draft.modelPaths[id], !path.isEmpty else { return }
        studio.message = nil
        if studio.draft.modelID != id { studio.selectModel(id) }
        if let conflict = studio.draft.zImageStreamingConflict() { studio.message = conflict; return }
        let snapshot = studio.draft.resolvingQwen21Edit()
        Task { do {
            let resolved = try await store.resolveAcceleration(snapshot)
            studio.rememberAcceleration(resolved, from: snapshot)
            if resolved.usesRuntimeANE { studio.message = "实验描述已准备，点击生成后独立进程会加载模型。"; return }
            if resolved.usesPublicStreaming {
                throw NativeFailure(message: "public 流式加载会在生成时解析并锁定档位；请直接点击生成。")
            }
            let output = store.directory.appendingPathComponent("unused-prepare.png")
            let request = try await Task.detached { try resolved.request(output: output) }.value
            try await store.prepare(modelURL: URL(fileURLWithPath: path), request: request, warmup: false)
        } catch { studio.message = error is CancellationError ? "加载已取消" : error.localizedDescription } }
    }
    private func trashResults(_ ids: Set<UUID>) {
        do { try moveResultsToTrash(ids) }
        catch { studio.message = error.localizedDescription }
    }
    private func moveResultsToTrash(_ ids: Set<UUID>) throws {
        try store.trashOutputs(ids)
        resultSelection.retain(Set(outputIDs))
        if let selected, !outputIDs.contains(selected) { self.selected = nil }
        compareOriginal = false
    }
    private func generate() {
        guard !store.externalServiceActive, !store.requiresProcessRestart, !store.workerCleanupPending,
              !submitting, !studio.imageInputsBusy else { return }
        if let conflict = generationBlocker { studio.message = conflict; return }
        let snapshot = studio.draft.resolvingQwen21Edit()
        if snapshot.upscaleAfterGeneration && studio.creationKind != "video" && !snapshot.isNativeUpscale {
            do { try ImageUpscaler.validateModelURL(URL(fileURLWithPath: snapshot.upscaleModelPath)) }
            catch { studio.message = error.localizedDescription; return }
        }
        let ext = snapshot.operation.hasPrefix("video.") ? "mp4" : "png"
        let output = store.directory.appendingPathComponent("outputs/\(UUID().uuidString).\(ext)")
        let upscaleAfter = snapshot.upscaleAfterGeneration && ext == "png" && !snapshot.isNativeUpscale
        let previewFocus = generationPreviewFocus
        submitting = true; studio.message = nil
        studioGenerationTask = Task {
            defer { submitting = false; studioGenerationTask = nil }
            do {
                let resolved = try await store.resolveAcceleration(snapshot)
                studio.rememberAcceleration(resolved, from: snapshot)
                let pair = try await Task.detached {
                    try resolved.publicStreamingRequest(output: output)
                }.value
                studio.lastSeed = pair.legacy.seed; studio.save()
                let job = try await store.generateInQueue(
                    modelURL: URL(fileURLWithPath: resolved.modelPath),
                    request: pair.legacy,
                    streamingRequest: pair.v2,
                    runtimeOptions: try resolved.runtimeOptions(store: store.directory),
                    inputAssets: resolved.activeAssets,
                    upscaleAfter: upscaleAfter ? (URL(fileURLWithPath: snapshot.upscaleModelPath), snapshot.upscaleCompute) : nil)
                if generationPreviewFocus == previewFocus {
                    selected = job.id; compareOriginal = false
                    resultSelection.select(job.id, orderedIDs: outputIDs)
                }
                if upscaleAfter, let info = store.upscaleReady { studio.rememberUpscaleModel(info) }
            } catch { studio.message = error is CancellationError ? "生成已取消，草稿与原图已保留。" : Qwen21MemoryPresentation.message(for: error) }
        }
    }
    private func exportResult(_ path: String) {
        guard !resultExports.isFinishing else { return }
        let source = URL(fileURLWithPath: path)
        let panel = NSSavePanel()
        panel.allowedContentTypes = source.pathExtension.lowercased() == "png" ? [.png] : [.mpeg4Movie]
        panel.nameFieldStringValue = source.lastPathComponent
        if panel.runModal() == .OK, let destination = panel.url {
            studio.message = nil
            resultExports.start {
                do {
                    try await Task.detached { try MediaResultExport.copy(from: source, to: destination) }.value
                    return true
                } catch {
                    studio.message = error.localizedDescription
                    return false
                }
            }
        }
    }
}
