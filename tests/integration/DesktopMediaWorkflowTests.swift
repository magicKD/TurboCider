import AppKit
import Combine
import Foundation
import UniformTypeIdentifiers

/// UI workflow contracts using tiny images; no model weights or inference.
@main struct DesktopMediaWorkflowTests {
    private static func check(_ condition: @autoclosure () throws -> Bool, _ message: String) throws {
        guard try condition() else { throw NativeFailure(message: message) }
    }

    @MainActor static func main() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("tc-desktop-media-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let oldLibrary = ProcessInfo.processInfo.environment["TURBOCIDER_MODEL_LIBRARY"]
        setenv("TURBOCIDER_MODEL_LIBRARY", root.appendingPathComponent("library").path, 1)
        defer {
            if let oldLibrary { setenv("TURBOCIDER_MODEL_LIBRARY", oldLibrary, 1) }
            else { unsetenv("TURBOCIDER_MODEL_LIBRARY") }
        }
        let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 64, pixelsHigh: 96,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        let png = bitmap.representation(using: .png, properties: [:])!
        let source = root.appendingPathComponent("result.PNG")
        try png.write(to: source)
        var request = NativeRequest(prompt: "An image prompt", output: source.path)
        request.model = "qwen-image-2.1"; request.operation = "image.generate"
        let image = NativeJob(id: UUID(), createdAt: Date(), request: request, state: "succeeded",
            phase: "complete", completed: 1, total: 1, elapsed: 1)
        var videoRequest = request
        videoRequest.model = "ltx-2.5-distilled"; videoRequest.operation = "video.generate"
        videoRequest.output = root.appendingPathComponent("clip.MP4").path
        let video = NativeJob(id: UUID(), createdAt: Date(), request: videoRequest, state: "succeeded",
            phase: "complete", completed: 1, total: 1, elapsed: 1)
        var deleted = NativeJob(id: UUID(), createdAt: Date(), request: videoRequest, state: "succeeded",
            phase: "complete", completed: 1, total: 1, elapsed: 1)
        deleted.outputDeleted = true
        let failed = NativeJob(id: UUID(), createdAt: Date(), request: videoRequest, state: "failed",
            phase: "complete", completed: 1, total: 1, elapsed: 1)
        let mixed = [video, image, deleted, failed]
        let videoHistory = mixed.filter { $0.hasOutput && $0.outputMediaKind == .video }
        let imageHistory = mixed.filter { $0.hasOutput && $0.outputMediaKind == .image }
        try check(videoHistory.map(\.id) == [video.id] && imageHistory.map(\.id) == [image.id],
                  "Mixed history did not separate media or included deleted/failed results")
        for ext in ["mp4", "MOV", "m4v", "webm"] {
            try check(StudioMediaKind(path: "/tmp/clip.\(ext)") == .video, "Video classification failed: \(ext)")
        }
        let historyRoot = root.appendingPathComponent("history")
        try FileManager.default.createDirectory(at: historyRoot, withIntermediateDirectories: true)
        try JSONEncoder().encode(mixed).write(to: historyRoot.appendingPathComponent("jobs.json"))
        let reopenedHistory = NativeJobStore(directory: historyRoot)
        try check(reopenedHistory.jobs.filter { $0.hasOutput && $0.outputMediaKind == .video }.map(\.id) == [video.id],
                  "Video history did not survive reopening")
        var pending = image; pending.state = "queued"
        pending.webOrigin = WebJobOrigin(deviceID: UUID(), requestID: UUID(), digest: "fixture", mediaIDs: [], template: nil, afterJob: nil)
        var apiFailure = failed; apiFailure.automationRequestJSON = "{}"
        try check(HistoryTaskStatus.active.includes(pending) && HistoryTaskSource.browser.includes(pending) &&
                  HistoryTaskStatus.stopped.includes(apiFailure) && HistoryTaskSource.api.includes(apiFailure) &&
                  !HistoryTaskStatus.succeeded.includes(pending) && !HistoryTaskSource.desktop.includes(pending),
                  "Task history filters did not distinguish active Web and failed API tasks")
        let desktopRunning = NativeJob(id: UUID(), createdAt: Date(), request: request, state: "running",
            phase: "denoise", completed: 2, total: 4, elapsed: 1)
        var embedded = NativeJob(id: UUID(), createdAt: Date(), request: request, state: "queued",
            phase: "queued", completed: 0, total: 1, elapsed: 0)
        embedded.miniAppOrigin = MiniAppJobOrigin(appID: "org.fixture", appVersion: "1", appName: "Fixture app",
            workflow: "default", requestID: UUID(), references: [])
        var browserApp = NativeJob(id: UUID(), createdAt: Date(), request: request, state: "succeeded",
            phase: "complete", completed: 1, total: 1, elapsed: 1)
        browserApp.miniAppOrigin = embedded.miniAppOrigin
        browserApp.miniAppOrigin?.deviceID = UUID()
        let taskQueue = HistoryTaskQueue(jobs: [pending, browserApp, embedded, desktopRunning, apiFailure])
        try check(taskQueue.active.map(\.id) == [desktopRunning.id] &&
                  taskQueue.waiting.map(\.id) == [embedded.id, pending.id] &&
                  taskQueue.history.map(\.id) == [browserApp.id, apiFailure.id],
                  "Desktop tasks did not show the live queue in execution order above completed history")
        try check(HistoryTaskSource.miniApp.includes(embedded) && HistoryTaskSource.browser.includes(browserApp) &&
                  HistoryTaskSource.desktop.includes(desktopRunning),
                  "The source filter misclassified native, desktop app, or browser app tasks")
        try check(HistoryTaskQueue.canCancel(pending, activeJobID: desktopRunning.id) &&
                  HistoryTaskQueue.canCancel(desktopRunning, activeJobID: desktopRunning.id) &&
                  !HistoryTaskQueue.canCancel(desktopRunning, activeJobID: nil) &&
                  !HistoryTaskQueue.canCancel(browserApp, activeJobID: browserApp.id),
                  "Task controls allowed cancellation for a different or completed job")
        let visibleImages = mixed.filter { $0.hasOutput && HistoryMediaFilter.image.includes($0, matching: "IMAGE PROMPT") }
        let visibleVideos = mixed.filter { $0.hasOutput && HistoryMediaFilter.video.includes($0, matching: "") }
        var visibleSelection = HistorySelection()
        visibleSelection.selectAll(visibleImages.map(\.id))
        try check(visibleSelection.ids == [image.id] && visibleVideos.map(\.id) == [video.id],
                  "Filtering mixed history did not restrict result selection to displayed matches")
        let studio = StudioState(directory: root.appendingPathComponent("studio"))
        studio.selectModel("qwen-image-2.1")
        studio.draft.modelPaths["ltx-2.5-distilled"] = root.appendingPathComponent("video-model").path
        studio.draft.prompt = request.prompt
        await studio.addFiles([source, source])
        let originalAssets = studio.draft.assets
        let imported = await studio.useResultForVideo(image)
        try check(imported && studio.draft.modelID == "ltx-2.5-distilled" && studio.draft.operation == "video.image",
                  "Result handoff did not select the installed image-to-video executor")
        try check(studio.draft.assets.count == 1 && studio.draft.activeAssets.count == 1 && studio.draft.prompt.isEmpty,
                  "Image handoff retained unrelated references or the image prompt")
        let copied = URL(fileURLWithPath: studio.draft.activeAssets[0].path)
        try check(copied != source && (try Data(contentsOf: copied)) == png && (try Data(contentsOf: source)) == png,
                  "Handoff modified the output or failed to stage a private copy")
        studio.draft.prompt = "Slow camera pan"
        let native = try studio.draft.request(output: root.appendingPathComponent("new-video.mp4"))
        try check(native.operation == "video.image" && native.inputs?.count == 1 &&
                  native.inputs?.first?.path == copied.path && native.inputs?.first?.role == "first_frame",
                  "Image-to-video request did not consume the copied first frame")
        let restored = StudioState(directory: root.appendingPathComponent("studio"))
        try check(restored.draft.operation == "video.image" && restored.draft.activeAssets.first?.path == copied.path,
                  "First-frame handoff was not durable")

        var legacyLTX = studio.draft
        legacyLTX.steps = 8; legacyLTX.fps = 16; legacyLTX.frames = 33
        let legacyFolder = root.appendingPathComponent("legacy-ltx")
        try FileManager.default.createDirectory(at: legacyFolder, withIntermediateDirectories: true)
        try JSONEncoder().encode(legacyLTX).write(to: legacyFolder.appendingPathComponent("studio-draft.json"))
        let restoredLTX = StudioState(directory: legacyFolder)
        let restoredRequest = try? restoredLTX.draft.request(output: root.appendingPathComponent("restored-ltx.mp4"))
        try check(restoredRequest?.steps == 11 && restoredRequest?.fps == 24 && restoredRequest?.frames == 33 &&
                  restoredLTX.draft.prompt == legacyLTX.prompt && restoredLTX.draft.assets == legacyLTX.assets,
                  "Restoring a legacy LTX draft left invalid fixed parameters or changed the editable settings")
        var invalidRequest = videoRequest
        invalidRequest.steps = 8; invalidRequest.fps = 16; invalidRequest.frames = 41
        let invalidHistory = NativeJob(id: UUID(), createdAt: Date(), request: invalidRequest, state: "failed",
            phase: "complete", completed: 0, total: 8, elapsed: 0, modelPath: legacyLTX.modelPath)
        restoredLTX.reuse(invalidHistory)
        try check(restoredLTX.draft.steps == 11 && restoredLTX.draft.fps == 24 && restoredLTX.draft.frames == 41,
                  "Reusing a legacy LTX task left invalid fixed parameters or reset its frame count")

        let reuseFolder = root.appendingPathComponent("reuse-drafts")
        let reuseStudio = StudioState(directory: reuseFolder)
        reuseStudio.selectModel("qwen-image-2.1")
        reuseStudio.draft.prompt = "Unfinished desktop draft"
        reuseStudio.draft.width = 768
        await reuseStudio.addFiles([source])
        reuseStudio.reuse(image)
        let archivedPath = reuseFolder.appendingPathComponent("preserved-history-drafts.json")
        let archives = (try? Data(contentsOf: archivedPath)).flatMap {
            (try? JSONSerialization.jsonObject(with: $0)) as? [[String: Any]]
        }
        let kept = archives?.first?["draft"] as? [String: Any]
        try check(reuseStudio.draft.prompt == image.request.prompt && kept?["prompt"] as? String == "Unfinished desktop draft" &&
                  kept?["width"] as? Int == 768 && (kept?["assets"] as? [[String: Any]])?.count == 1,
                  "Reusing desktop history discarded the current prompt, canvas, or reference")
        let reloadedReuse = StudioState(directory: reuseFolder)
        let archive = try checkArchive(reloadedReuse)
        reloadedReuse.draft.modelPaths["ltx-2.5-distilled"] = "/other/model-installed-after-reuse"
        try check(reloadedReuse.restorePreservedHistoryDraft(archive.id) && reloadedReuse.draft.prompt == "Unfinished desktop draft" &&
                  reloadedReuse.draft.width == 768 && reloadedReuse.draft.assets == archive.draft.assets &&
                  reloadedReuse.draft.modelPaths["ltx-2.5-distilled"] == "/other/model-installed-after-reuse",
                  "Restoring an archived draft lost parameters, inputs or a newer model registration")
        try check(reloadedReuse.preservedHistoryDrafts.map(\.draft.prompt) == [image.request.prompt],
                  "Restore failed to swap the outgoing draft into the archive")
        reloadedReuse.reuse(image, preservingCurrentDraft: false)
        try check(reloadedReuse.preservedHistoryDrafts.count == 1 && reloadedReuse.draft.prompt == image.request.prompt,
                  "Explicit replacement unexpectedly archived the draft")
        try await reuseRelocatedModel(root: root, models: studio.models, result: image)

        let realFolder = root.appendingPathComponent("real-upscale-history")
        let realStudio = StudioState(directory: realFolder)
        realStudio.draft.upscaleAfterGeneration = true
        realStudio.draft.upscaleVariant = .x4plus
        let oldRealModel = root.appendingPathComponent("original.mlpackage")
        try FileManager.default.createDirectory(at: oldRealModel, withIntermediateDirectories: true)
        realStudio.draft.upscaleModelPath = oldRealModel.path
        realStudio.draft.upscaleCompute = .gpu
        let currentTwoTimesModel = root.appendingPathComponent("installed-x2.mlpackage")
        try FileManager.default.createDirectory(at: currentTwoTimesModel, withIntermediateDirectories: true)
        realStudio.draft.upscaleModelPaths[UpscaleVariant.x2plus.rawValue] = currentTwoTimesModel.path
        var realRequest = request
        realRequest.model = "real-esrgan-x2plus"; realRequest.operation = "image.upscale"; realRequest.execution = "ane"
        let realJob = NativeJob(id: UUID(), createdAt: Date(), request: realRequest,
            state: "succeeded", phase: "complete", completed: 1, total: 1, elapsed: 1,
            modelPath: root.appendingPathComponent("incoming.mlpackage").path)
        try check(realStudio.historyReuseReplacesDraft(realJob), "Core ML history bypassed protection of the current upscaling settings")
        try check(realStudio.reuse(realJob, imageUpscaleSource: source.path) &&
                  realStudio.draft.upscaleVariant == .x2plus && realStudio.draft.upscaleCompute == .ane &&
                  realStudio.draft.upscaleModelPath == currentTwoTimesModel.path &&
                  realStudio.draft.upscaleModelPaths[UpscaleVariant.x4plus.rawValue] == oldRealModel.path,
                  "Core ML history overwrote an installed model path or lost the previous variant")
        let reopenedReal = StudioState(directory: realFolder)
        let savedReal = try checkArchive(reopenedReal)
        try check(savedReal.imageUpscaleSource == source.path &&
                  reopenedReal.restorePreservedHistoryDraft(savedReal.id, imageUpscaleSource: "/new/draft.png") &&
                  reopenedReal.draft.upscaleAfterGeneration && reopenedReal.draft.upscaleVariant == .x4plus &&
                  reopenedReal.draft.upscaleModelPath == oldRealModel.path && reopenedReal.draft.upscaleCompute == .gpu &&
                  reopenedReal.preservedHistoryDrafts.first?.imageUpscaleSource == "/new/draft.png",
                  "Core ML history lost the previous original image or upscaler preferences")

        let parkedFolder = root.appendingPathComponent("parked-creation")
        let parked = StudioState(directory: parkedFolder)
        try check(parked.activateSeedVR2Upscaling(kind: "image"), "Native upscale fixture unavailable")
        parked.reuse(image)
        guard let nativeUpscale = parked.preservedHistoryDrafts.first(where: { $0.draft.isNativeUpscale }) else {
            throw NativeFailure(message: "Could not archive the native upscale fixture")
        }
        parked.draft.prompt = "Creation edited immediately before recall"
        try check(parked.restorePreservedHistoryDraft(nativeUpscale.id) && parked.draft.isNativeUpscale,
                  "Could not recall the native upscale draft")
        let reopenedParked = StudioState(directory: parkedFolder)
        try check(reopenedParked.activateCreation() && reopenedParked.draft.prompt == "Creation edited immediately before recall",
                  "Switching back from a recalled native upscale lost a recent creation edit")

        studio.undoAssetChange()
        try check(studio.draft.assets == originalAssets, "Handoff could not restore previous input references")

        // Choosing another first frame within video preserves motion settings.
        studio.draft.prompt = "Keep this motion prompt"; studio.draft.frames = 33
        studio.draft.steps = 8; studio.draft.fps = 16
        let replaced = await studio.useResultForVideo(image)
        try check(replaced && studio.draft.prompt == "Keep this motion prompt" && studio.draft.frames == 33 &&
                  studio.draft.steps == 8 && studio.draft.fps == 16,
                  "Replacing the first frame reset the existing video configuration")
        studio.draft.steps = 11; studio.draft.fps = 24
        studio.draft.streaming.selection = .tier12; studio.draft.streaming.userSelected = true
        studio.draft.ltxBackend = "cpp_mlx"
        let adjusted = await studio.useResultForVideo(image)
        let compatible = try studio.draft.publicStreamingRequest(output: root.appendingPathComponent("compatible.mp4"))
        try check(adjusted && studio.draft.streaming.selection == .off && studio.draft.ltxBackend == "c_metal" &&
                  compatible.v2 == nil && compatible.legacy.inputs?.first?.role == "first_frame",
                  "Handoff retained text-only streaming/MLX settings that cannot run image-to-video")
        func snapshot() throws -> Data {
            let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
            return try encoder.encode(studio.draft)
        }
        func stagedCount() throws -> Int { try FileManager.default.contentsOfDirectory(atPath: studio.importer.directory.path).count }
        let before = try snapshot(), count = try stagedCount()
        let invalidVideo = await studio.useResultForVideo(video)
        var deletedImage = image; deletedImage.outputDeleted = true
        let invalidDeleted = await studio.useResultForVideo(deletedImage)
        try check(!invalidVideo && !invalidDeleted && (try snapshot()) == before,
                  "A video/deleted result was imported as an image")
        var missingRequest = request; missingRequest.output = root.appendingPathComponent("missing.png").path
        let missing = NativeJob(id: UUID(), createdAt: Date(), request: missingRequest, state: "succeeded",
            phase: "complete", completed: 1, total: 1, elapsed: 1)
        let missingResult = await studio.useResultForVideo(missing)
        try check(!missingResult && (try snapshot()) == before && (try stagedCount()) == count,
                  "Missing source changed the draft or leaked a staged file")
        let cancellation = Task { @MainActor in
            withUnsafeCurrentTask { $0?.cancel() }
            return await studio.useResultForVideo(image)
        }
        let cancelled = await cancellation.value
        try check(!cancelled && (try snapshot()) == before && (try stagedCount()) == count,
                  "Cancelled handoff changed the draft or leaked a staged file")
        let conflict = studio.$importing.dropFirst().sink { importing in
            if importing { studio.draft.assets.reverse() }
        }
        studio.draft.assets = originalAssets
        let conflicted = await studio.useResultForVideo(image)
        conflict.cancel()
        try check(!conflicted && studio.draft.assets == Array(originalAssets.reversed()) && (try stagedCount()) == count,
                  "Handoff overwrote concurrent input changes or leaked its copy")

        let noVideo = StudioState(directory: root.appendingPathComponent("no-video"),
            models: studio.models.filter { !$0.isVideo })
        noVideo.draft.prompt = "Preserve this draft"
        let unavailable = await noVideo.useResultForVideo(image)
        try check(!unavailable && noVideo.draft.prompt == "Preserve this draft" && noVideo.draft.assets.isEmpty,
                  "Missing video executor damaged the image draft")

        // The public entry latches immediately, rejects a second handoff and
        // invokes completion only after successful publication.
        var completions = 0
        let started = studio.beginVideoFromResult(image) { completions += 1 }
        let duplicate = studio.beginVideoFromResult(image) { completions += 1 }
        try check(started && !duplicate && studio.imageInputsBusy, "Handoff did not latch against repeated clicks")
        await studio.imageImportTask?.value
        try check(completions == 1 && !studio.imageInputsBusy, "Handoff completion or import cleanup failed")
        let beforeQueuedCancellation = try snapshot(), queuedCount = try stagedCount()
        studio.beginVideoFromResult(image) { completions += 1 }
        studio.cancelImageImport()
        await studio.imageImportTask?.value
        try check(completions == 1 && !studio.imageInputsBusy && (try snapshot()) == beforeQueuedCancellation &&
                  (try stagedCount()) == queuedCount, "Cancelling the queued handoff published a frame or retained its lock")
        let retained = URL(fileURLWithPath: studio.draft.activeAssets[0].path)
        try FileManager.default.removeItem(at: source)
        try check((try Data(contentsOf: retained)) == png, "Deleting the original result broke the video input")

        let linkedStudio = StudioState(directory: root.appendingPathComponent("linked-studio"), models: studio.models)
        linkedStudio.selectModel("qwen-image-2.1")
        let referenceFile = root.appendingPathComponent("reference.png")
        let linkedReference = root.appendingPathComponent("Finder reference.png")
        try png.write(to: referenceFile)
        try FileManager.default.createSymbolicLink(at: linkedReference, withDestinationURL: referenceFile)
        await linkedStudio.addFiles([linkedReference])
        guard let linkAsset = linkedStudio.draft.assets.first else {
            throw NativeFailure(message: "Could not import the linked reference: \(linkedStudio.message ?? "")")
        }
        linkedStudio.save()
        try FileManager.default.removeItem(at: referenceFile)
        let reopened = StudioState(directory: root.appendingPathComponent("linked-studio"), models: studio.models)
        let stagedReference = URL(fileURLWithPath: linkAsset.path)
        try check(reopened.draft.assets == [linkAsset] && linkAsset.name == linkedReference.lastPathComponent &&
                  (try? stagedReference.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == false &&
                  (try? Data(contentsOf: stagedReference)) == png,
                  "Importing a linked reference did not retain an independent image after reopening and removing the source")

        let damagedDirectory = root.appendingPathComponent("damaged-studio")
        let creation = StudioState(directory: damagedDirectory, models: studio.models)
        creation.selectModel("qwen-image-2.1")
        creation.draft.prompt = "Last saved creation prompt"
        creation.save()
        let activeDraft = damagedDirectory.appendingPathComponent("studio-draft.json")
        let damagedBytes = Data("{\"prompt\":\"Draft cut off".utf8)
        try damagedBytes.write(to: activeDraft)
        let recovered = StudioState(directory: damagedDirectory, models: studio.models)
        try check(recovered.draft.prompt == creation.draft.prompt, "Startup did not restore the intact creation draft")
        try check(try Data(contentsOf: activeDraft) == damagedBytes, "Startup replaced the damaged file before recovery")
        recovered.draft.prompt = "New prompt after recovery"
        recovered.save()
        recovered.save()
        let backups = try FileManager.default.contentsOfDirectory(at: damagedDirectory, includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasPrefix("studio-draft-recovery-") }
        try check(backups.count == 1 && (try Data(contentsOf: backups[0])) == damagedBytes,
                  "Saving after recovery did not retain the damaged bytes exactly once")
        let persistedRecovery = StudioState(directory: damagedDirectory, models: studio.models)
        try check(persistedRecovery.draft.prompt == recovered.draft.prompt, "The recovered draft could not be saved and reopened")
        try restoreQwenSettings(root: root, models: studio.models)
        try await dropImageRepresentations(root: root, models: studio.models, png: png)
        print("PASS desktop media: mixed/reopened history, first-frame request, copy ownership including linked references, undo, persistence and damaged-draft recovery, video settings, missing source/executor, cancellation, conflicts and duplicate clicks")
    }

    @MainActor private static func reuseRelocatedModel(root: URL, models: [StudioModel], result: NativeJob) async throws {
        let statePath = root.appendingPathComponent("relocated-history-model")
        let oldLocation = root.appendingPathComponent("model-old-location")
        let current = root.appendingPathComponent("model-current-location")
        try FileManager.default.createDirectory(at: oldLocation, withIntermediateDirectories: true)
        try FileManager.default.moveItem(at: oldLocation, to: current)
        var history = result
        history.modelPath = oldLocation.path
        let studio = StudioState(directory: statePath, models: models)
        studio.selectModel(result.request.model)
        studio.draft.modelPaths[result.request.model] = current.path
        try check(studio.reuse(history, preservingCurrentDraft: false) &&
                  studio.draft.modelPath == current.path && studio.draft.prompt == result.request.prompt,
                  "History reuse replaced the relocated model with its old missing path")
        try check(StudioState(directory: statePath, models: models).draft.modelPath == current.path,
                  "History reuse did not persist the retained model path")
        let edited = await studio.editResult(history)
        try check(edited && studio.draft.modelPath == current.path && studio.draft.assets.count == 1,
                  "Using a history result for editing replaced the relocated model with its old path")
        let stillAvailable = root.appendingPathComponent("existing-history-model")
        try FileManager.default.createDirectory(at: stillAvailable, withIntermediateDirectories: true)
        history.modelPath = stillAvailable.path
        try check(studio.reuse(history, preservingCurrentDraft: false) && studio.draft.modelPath == stillAvailable.path,
                  "History reuse no longer restores an available recorded model")
        print("PASS history handoff retains relocated model bindings and restores reachable recorded paths")
    }

    @MainActor private static func dropImageRepresentations(root: URL, models: [StudioModel], png: Data) async throws {
        func provider(fileRepresentation: Data?, imageBytes: Data? = nil, unavailableJPEG: Bool = false) -> NSItemProvider {
            let provider = NSItemProvider()
            provider.registerDataRepresentation(forTypeIdentifier: UTType.fileURL.identifier, visibility: .all) { completion in
                completion(fileRepresentation, fileRepresentation == nil ? CocoaError(.fileReadNoSuchFile) : nil)
                return nil
            }
            if unavailableJPEG {
                provider.registerDataRepresentation(forTypeIdentifier: UTType.jpeg.identifier, visibility: .all) { completion in
                    completion(nil, CocoaError(.fileReadNoSuchFile))
                    return nil
                }
            }
            if let imageBytes {
                provider.registerDataRepresentation(forTypeIdentifier: UTType.png.identifier, visibility: .all) { completion in
                    completion(imageBytes, nil)
                    return nil
                }
            }
            return provider
        }

        let studio = StudioState(directory: root.appendingPathComponent("provider-creation"), models: models)
        studio.selectModel(Qwen21Installation.modelID)
        await studio.importProviders([provider(fileRepresentation: nil, imageBytes: png, unavailableJPEG: true)])
        guard let imported = studio.draft.assets.first, studio.draft.assets.count == 1,
              (try Data(contentsOf: URL(fileURLWithPath: imported.path))) == png else {
            throw NativeFailure(message: "Creation discarded an available image after its provider file representation failed")
        }

        let playground = PlaygroundState(directory: root.appendingPathComponent("provider-playground"),
                                         initialSettings: studio.draft, models: models)
        let nonFileRepresentation = Data("about:blank".utf8)
        let accepted = await playground.importProviders([provider(fileRepresentation: nonFileRepresentation, imageBytes: png)], replacing: .person)
        guard accepted, let person = playground.asset(for: .person),
              (try Data(contentsOf: URL(fileURLWithPath: person.path))) == png else {
            throw NativeFailure(message: "Playground treated a non-file representation as the only available image")
        }

        let file = root.appendingPathComponent("Provider source.png")
        try png.write(to: file)
        let fileProvider = provider(fileRepresentation: file.dataRepresentation, imageBytes: Data())
        let acceptedFile = await playground.importProviders([fileProvider], replacing: .person)
        guard acceptedFile, let local = playground.asset(for: .person), local.name == file.lastPathComponent,
              (try Data(contentsOf: URL(fileURLWithPath: local.path))) == png else {
            throw NativeFailure(message: "A usable local file did not take priority over an alternate representation")
        }
        let rejected = await playground.importProviders([provider(fileRepresentation: nil)], replacing: .person)
        guard !rejected, playground.asset(for: .person) == local else {
            throw NativeFailure(message: "A provider without usable representations replaced a working image")
        }
        print("PASS drag import: fall back from unavailable URL representations, prefer local files and preserve inputs on failure")
    }

    @MainActor private static func restoreQwenSettings(root: URL, models: [StudioModel]) throws {
        let manager = FileManager.default
        let installation = root.appendingPathComponent("qwen-path-fixture")
        for name in ["diffusion_models/qwen_image_2.1_bf16.safetensors", "text_encoders/qwen3vl_8b_bf16.safetensors"] {
            let file = installation.appendingPathComponent(name)
            try manager.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data().write(to: file)
        }
        let directory = root.appendingPathComponent("qwen-preferences")
        let settings = directory.appendingPathComponent("qwen-edit-optimizations.json")
        let initial = StudioState(directory: directory, models: models)
        initial.selectModel(Qwen21Installation.modelID)
        initial.draft.modelPaths[initial.draft.modelID] = installation.path
        initial.draft.operation = "image.edit"
        initial.draft.qwen21ReferenceSize = 512
        initial.save()
        let damaged = Data("{\"earlier-installation\":".utf8)
        try damaged.write(to: settings)
        let recovered = StudioState(directory: directory, models: models)
        recovered.save()
        let backups = try manager.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasPrefix("qwen-edit-optimizations-recovery-") }
        guard backups.count == 1, (try Data(contentsOf: backups[0])) == damaged,
              recovered.qwenEditOptimization(for: installation.path)?.referenceSize == 512 else {
            throw NativeFailure(message: "Recovering edit optimizations overwrote the damaged preference file")
        }
        try manager.removeItem(at: settings)
        try manager.createDirectory(at: settings, withIntermediateDirectories: false)
        let marker = settings.appendingPathComponent("keep")
        try Data("fixture blocker".utf8).write(to: marker)
        recovered.draft.qwen21ReferenceSize = 1024
        recovered.save()
        guard !recovered.saved, recovered.hasUnsavedEdits, manager.fileExists(atPath: marker.path) else {
            throw NativeFailure(message: "A failed edit preference write reported that the draft was saved")
        }
        try manager.moveItem(at: settings, to: directory.appendingPathComponent("removed-blocker"))
        recovered.save()
        let reopened = StudioState(directory: directory, models: models)
        guard recovered.saved, !recovered.hasUnsavedEdits,
              reopened.qwenEditOptimization(for: installation.path)?.referenceSize == 1024 else {
            throw NativeFailure(message: "Edit preferences were not saved after the storage path recovered")
        }
        print("PASS Qwen edit preferences: damaged bytes backed up, partial-save error and successful retry")
    }

    @MainActor private static func checkArchive(_ studio: StudioState) throws -> PreservedHistoryDraft {
        guard let entry = studio.preservedHistoryDrafts.first else {
            throw NativeFailure(message: "Draft archive did not survive a new StudioState")
        }
        return entry
    }
}
