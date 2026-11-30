import SwiftUI
import AppKit
import UniformTypeIdentifiers

struct ImageUpscaleView: View {
    @ObservedObject var store: NativeJobStore
    @ObservedObject var studio: StudioState
    var showSettings = true
    @Binding var sourcePath: String
    @Binding var submissionID: UUID?
    var modelSelection: Binding<String>? = nil
    var manageModels: () -> Void
    var historyContent: AnyView? = nil
    var selectedPreviewJob: NativeJob? = nil
    var usePreviewAsSource: ((NativeJob) -> Void)? = nil
    var onResult: (NativeJob) -> Void
    @State private var resultID: UUID?
    private var locked: Bool { store.busy || submissionID != nil || studio.imageInputsBusy || store.externalServiceActive }
    private var result: NativeJob? {
        if let selectedPreviewJob, selectedPreviewJob.hasOutput { return selectedPreviewJob }
        guard !sourcePath.isEmpty else { return nil }
        let candidate = store.jobs.first { $0.id == resultID && $0.hasOutput }
        return candidate?.upscaleComparisonSource == sourcePath ? candidate : nil
    }

    var body: some View {
        HStack(spacing: 0) {
            VStack(spacing: 10) {
                preview
                if let historyContent { historyContent }
                sourceControls
            }.padding(.horizontal, 18).padding(.bottom, 12)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .accessibilityIdentifier("upscaleCanvasScrollArea")
            if showSettings {
                Divider()
                ScrollView {
                    UpscaleSettingsView(store: store, studio: studio, locked: locked,
                                        modelSelection: modelSelection, manageModels: manageModels)
                        .padding(16)
                }.frame(width: 270).background(Color(nsColor: .controlBackgroundColor))
                    .accessibilityIdentifier("upscaleInspector")
            }
        }
        .onDisappear { studio.save() }
    }

    private var preview: some View {
        VStack(spacing: 8) {
            HStack(spacing: 10) {
                Label(result?.request.operation == "image.upscale" ? "超分结果" : result == nil ? "源图片" : "历史图片",
                      systemImage: "photo")
                if let result {
                    Text("\(result.request.width) × \(result.request.height)").monospacedDigit()
                }
                Spacer(minLength: 0)
                if let result, selectedPreviewJob != nil, let usePreviewAsSource {
                    Button("用作超分原图") { usePreviewAsSource(result) }
                        .disabled(locked).accessibilityIdentifier("usePreviewAsUpscaleSource")
                }
                if let result {
                    Button {
                        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: result.request.output)])
                    } label: { Image(systemName: "folder") }.buttonStyle(.borderless)
                        .help("在 Finder 中显示").accessibilityLabel("在 Finder 中显示")
                }
            }.font(.caption).foregroundStyle(.secondary).controlSize(.small).frame(height: 24)
            if let result {
                let comparison = result.upscaleComparisonSource
                InteractiveMediaPreview(path: result.request.output, maxPixel: comparison == nil ? 2400 : 4096,
                                        comparisonSourcePath: comparison)
                    .accessibilityIdentifier("upscaleOutput")
            } else if !sourcePath.isEmpty {
                InteractiveMediaPreview(path: sourcePath)
            } else {
                ContentUnavailableView("选择要放大的图片", systemImage: "photo.badge.plus")
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }.padding(12).frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color.primary.opacity(0.025), in: RoundedRectangle(cornerRadius: 16))
            .overlay(RoundedRectangle(cornerRadius: 16).stroke(Color.primary.opacity(0.06), lineWidth: 1))
    }

    private var sourceControls: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                TextField("源图片路径", text: $sourcePath).textFieldStyle(.roundedBorder)
                    .accessibilityIdentifier("upscaleInputPath")
                Button("选择图片…") {
                    let panel = NSOpenPanel()
                    panel.allowedContentTypes = [.image]; panel.allowsMultipleSelection = false
                    present(panel) { sourcePath = $0.path }
                }
                Button("开始超分 ×\(studio.draft.upscaleVariant.scale)", action: run)
                    .buttonStyle(.borderedProminent).disabled(sourcePath.isEmpty || studio.draft.upscaleModelPath.isEmpty)
                    .accessibilityIdentifier("upscaleStart")
            }.disabled(locked)
            if let submissionID, store.activeID == submissionID {
                HStack {
                    ProgressView().controlSize(.small)
                    if let job = store.activeJob { Text("超分分块 \(job.completed)/\(job.total)") }
                    else { Text("正在准备图像超分…") }
                    Spacer()
                    Button("取消") {
                        do { try store.cancelGeneration(submissionID) }
                        catch { studio.message = error.localizedDescription }
                    }.disabled(store.activeJob?.state == "cancelling").accessibilityIdentifier("cancelImageUpscale")
                }.font(.caption)
            } else if store.busy {
                Text(store.sessionState).font(.caption).foregroundStyle(.secondary)
            } else if let message = studio.message {
                Text(message).font(.caption).foregroundStyle(.orange).textSelection(.enabled)
            }
        }.padding(12).background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 14))
    }
    private func run() {
        guard !locked else { return }
        let source = URL(fileURLWithPath: sourcePath), model = URL(fileURLWithPath: studio.draft.upscaleModelPath)
        let compute = studio.draft.upscaleCompute
        let id = UUID()
        submissionID = id; studio.message = nil
        Task {
            defer { submissionID = nil }
            do {
                let job = try await store.upscale(source: source, modelURL: model, compute: compute, jobID: id)
                if let info = store.upscaleReady { studio.rememberUpscaleModel(info) }
                resultID = job.id; onResult(job)
            } catch { studio.message = error is CancellationError ? "超分已取消，原图已保留。" : error.localizedDescription }
        }
    }
    private func present(_ panel: NSOpenPanel, selected: @escaping (URL) -> Void) {
        Task { @MainActor in
            let completion: (NSApplication.ModalResponse) -> Void = { response in
                if response == .OK, let url = panel.url { selected(url) }
            }
            if let window = NSApp.windows.first(where: { $0.isVisible && !($0 is NSPanel) }) {
                panel.beginSheetModal(for: window, completionHandler: completion)
            } else { panel.begin(completionHandler: completion) }
        }
    }
}

/// Shared settings keep generation and standalone upscaling in sync.
struct UpscaleSettingsView: View {
    @ObservedObject var store: NativeJobStore
    @ObservedObject var studio: StudioState
    var locked: Bool
    var showsVariantPicker = true
    var modelSelection: Binding<String>? = nil
    var manageModels: () -> Void
    @State private var showDetails = false
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("超分设置").font(.headline)
            VStack(alignment: .leading, spacing: 10) {
                if let modelSelection {
                    UpscaleModelPicker(studio: studio, modelID: modelSelection, kind: "image", locked: locked)
                } else if showsVariantPicker {
                    Picker("超分模型", selection: Binding(get: { studio.draft.upscaleVariant }, set: { studio.selectUpscaleVariant($0) })) {
                        ForEach(UpscaleVariant.allCases, id: \.self) { Text("\($0.rawValue) · \($0.scale)×").tag($0) }
                    }.accessibilityIdentifier("upscaleVariant")
                } else {
                    Text("\(studio.draft.upscaleVariant.rawValue) · \(studio.draft.upscaleVariant.scale)× 模型")
                        .font(.subheadline)
                    Text("是否超分和放大倍率，在生成按钮旁选择。")
                        .font(.caption).foregroundStyle(.secondary)
                }
                HStack {
                    Text(studio.draft.upscaleModelPath.isEmpty ? "尚未选择模型" : URL(fileURLWithPath: studio.draft.upscaleModelPath).lastPathComponent)
                        .font(.caption).foregroundStyle(.secondary).lineLimit(2).help(studio.draft.upscaleModelPath)
                    Spacer()
                    Button(studio.draft.upscaleModelPath.isEmpty ? "下载或导入…" : "管理模型", action: manageModels)
                        .accessibilityIdentifier("manageUpscaleModels")
                }
                Picker("超分设备", selection: $studio.draft.upscaleCompute) {
                    ForEach(UpscaleCompute.allCases, id: \.self) { Text($0.title).tag($0) }
                }.accessibilityIdentifier("upscaleCompute")
                Toggle("自动预加载", isOn: $studio.draft.upscaleAutoPreload)
                    .accessibilityIdentifier("upscaleAutoPreload")
                DisclosureGroup("模型路径", isExpanded: $showDetails) {
                    VStack(alignment: .leading, spacing: 10) {
                        Text(studio.draft.upscaleModelPath.isEmpty ? "请在模型中心下载或导入模型。" : studio.draft.upscaleModelPath)
                            .font(.caption).textSelection(.enabled).accessibilityIdentifier("upscaleModelPath")
                    }.padding(.top, 8)
                }
            }.disabled(locked)
            HStack {
                Button("预加载") { Task { await preload() } }
                    .disabled(locked || studio.draft.upscaleModelPath.isEmpty).accessibilityIdentifier("preloadUpscaler")
                Button("释放") { Task { await store.releaseUpscaler() } }
                    .disabled(locked || store.upscaleReady == nil).accessibilityIdentifier("releaseUpscaler")
            }
            Text(store.upscaleStatus).font(.caption).foregroundStyle(.secondary)
                .accessibilityIdentifier("upscaleStatus")
            Text("原图保留，超分结果另存。预加载后连续复用一个模型；切换模型或设备时重新加载。")
                .font(.caption).foregroundStyle(.secondary)
            if studio.draft.upscaleCompute == .ane {
                Text("ANE 首次准备较慢；预加载后通常更快。不支持的算子可能使用 CPU。")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if store.isPreloadingUpscaler {
                HStack { ProgressView().controlSize(.small); Button("取消预加载") { store.cancelUpscalerPreload() } }
            }
        }
    }
    private func preload() async {
        studio.message = nil
        do {
            try await store.preloadUpscaler(modelURL: URL(fileURLWithPath: studio.draft.upscaleModelPath), compute: studio.draft.upscaleCompute)
            if let info = store.upscaleReady { studio.rememberUpscaleModel(info) }
        } catch { if !(error is CancellationError) { studio.message = error.localizedDescription } }
    }
}
