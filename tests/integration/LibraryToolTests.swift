import Foundation
import Darwin
import os

@main struct LibraryToolTests {
    @MainActor static func main() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("tc-library-tool-test-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let executable = Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent("turbocider-library")
        let raw = try await LibraryTool.run(["list", "--root", root.path], executable: executable)
        let index = try LibraryTool.decode(LibraryIndex.self, from: raw)
        guard index.installations.isEmpty else { throw NativeFailure(message: "UI helper did not use requested root") }
        let folder = root.appendingPathComponent("external"); try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let registered = try await LibraryTool.run(["register", "fixture", folder.path, "--root", root.path], executable: executable)
        let item = try LibraryTool.decode(LibraryInstallation.self, from: registered)
        guard item.path == folder.resolvingSymlinksInPath().path else { throw NativeFailure(message: "UI helper registration path mismatch") }
        _ = try await LibraryTool.run(["remove", item.id, "--root", root.path], executable: executable)
        let adapter = folder.appendingPathComponent("style.safetensors")
        try Data(repeating: 0, count: 16).write(to: adapter)
        let config = root.appendingPathComponent("models.json")
        let payload: [String: Any] = ["schemaVersion": 1, "modelPaths": ["z-image-turbo": folder.path],
                                     "loras": [["modelID": "z-image-turbo", "path": adapter.path]]]
        try JSONSerialization.data(withJSONObject: payload).write(to: config)
        _ = try await LibraryTool.run(["import", config.path, "--root", root.path], executable: executable)
        let imported = try LibraryTool.decode(LibraryIndex.self, from: await LibraryTool.run(["list", "--root", root.path], executable: executable))
        guard imported.installations.count == 1, imported.loras?.first?.modelID == "z-image-turbo" else {
            throw NativeFailure(message: "Model and LoRA configuration import lost associations")
        }
        let failureHelper = root.appendingPathComponent("failure-helper")
        let failureEvents = root.appendingPathComponent("failure-events")
        let expectedError = "Local fixture could not read the model file."
        let progressLine = #"{"phase":"resolving","file":"","completedFiles":0,"totalFiles":1,"completedBytes":0,"totalBytes":1}"# + "\n"
        let failureLine = #"{"error":"\#(expectedError)"}"#
        try Data((String(repeating: progressLine, count: 6000) + failureLine + "\n").utf8).write(to: failureEvents)
        try "#!/bin/sh\n/bin/sleep 0.05\n/bin/cat \"$1\" >&2\nexit 1\n".write(to: failureHelper, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: failureHelper.path)
        let progressCount = OSAllocatedUnfairLock(initialState: 0)
        do {
            _ = try await LibraryTool.run([failureEvents.path], executable: failureHelper) { _ in
                progressCount.withLock { $0 += 1 }
            }
            throw NativeFailure(message: "Failure helper succeeded")
        } catch let error as NativeFailure where error.message == expectedError {}
        guard progressCount.withLock({ $0 }) == 6000 else { throw NativeFailure(message: "Helper lost final progress events") }
        try Data(failureLine.utf8).write(to: failureEvents)
        do {
            _ = try await LibraryTool.run([failureEvents.path], executable: failureHelper)
            throw NativeFailure(message: "Unterminated failure helper succeeded")
        } catch let error as NativeFailure where error.message == expectedError {}

        let settings = root.appendingPathComponent("settings.json")
        let oldRoot = root.appendingPathComponent("former-library")
        let userFile = Data("User file at a former library path".utf8)
        try userFile.write(to: oldRoot)
        try JSONEncoder().encode(LibrarySettings(modelRoot: oldRoot.path)).write(to: settings)
        let previousSettings = getenv("TURBOCIDER_LIBRARY_SETTINGS").map { String(cString: $0) }
        let previousRoot = getenv("TURBOCIDER_MODEL_LIBRARY").map { String(cString: $0) }
        setenv("TURBOCIDER_LIBRARY_SETTINGS", settings.path, 1)
        setenv("TURBOCIDER_MODEL_LIBRARY", "", 1)
        defer {
            if let previousSettings { setenv("TURBOCIDER_LIBRARY_SETTINGS", previousSettings, 1) } else { unsetenv("TURBOCIDER_LIBRARY_SETTINGS") }
            if let previousRoot { setenv("TURBOCIDER_MODEL_LIBRARY", previousRoot, 1) } else { unsetenv("TURBOCIDER_MODEL_LIBRARY") }
        }
        let controller = ModelLibraryController(root: root)
        let studio = StudioState(directory: root.appendingPathComponent("offline-studio"), models: [])
        setenv("TURBOCIDER_MODEL_LIBRARY", root.path, 1)
        controller.refresh(studio: studio)
        try await waitForRefresh(controller)
        guard controller.installations.count == 1, controller.loras.count == 1 else {
            throw NativeFailure(message: "The available library fixture did not load")
        }
        do {
            let mode = try FileManager.default.attributesOfItem(atPath: root.path)[.posixPermissions] as? NSNumber
            guard let mode, chmod(root.path, 0o600) == 0 else {
                throw NativeFailure(message: "Could not temporarily block access to the library index fixture")
            }
            defer { _ = chmod(root.path, mode.uint16Value) }
            controller.refresh(studio: studio)
            try await waitForRefresh(controller)
            guard controller.installations.map(\.id) == imported.installations.map(\.id),
                  controller.loras.map(\.id) == imported.loras?.map(\.id),
                  controller.message?.contains(String(cString: strerror(EACCES))) == true else {
                throw NativeFailure(message: "An inaccessible index cleared the App's cached registrations instead of reporting a read error")
            }
        }
        controller.refresh(studio: studio)
        try await waitForRefresh(controller)
        guard controller.installations.map(\.id) == imported.installations.map(\.id),
              controller.loras.map(\.id) == imported.loras?.map(\.id), controller.message == nil else {
            throw NativeFailure(message: "App refresh did not recover when index access returned")
        }
        print("PASS: App reports an index access error and successfully refreshes the same registrations when access returns")
        setenv("TURBOCIDER_MODEL_LIBRARY", "", 1)
        controller.refresh(studio: studio)
        try await waitForRefresh(controller)
        guard controller.root == oldRoot.resolvingSymlinksInPath().path,
              controller.installations.isEmpty, controller.loras.isEmpty, controller.message != nil else {
            throw NativeFailure(message: "Refreshing an unavailable configured root kept old registrations or hid the registry error")
        }
        try await verifyOfflineMetadata(executable: executable, root: root, unavailableRoot: oldRoot)
        guard try Data(contentsOf: oldRoot) == userFile else {
            throw NativeFailure(message: "Library discovery changed the file at the unavailable root")
        }
        print("PASS: App refresh clears previously loaded registrations for an unavailable configured root and reports the error")
        let newRoot = root.appendingPathComponent("replacement-library").resolvingSymlinksInPath()
        let configured = try await LibraryTool.run(["configure", newRoot.path], executable: executable)
        let location = try LibraryTool.decode([String: String].self, from: configured)
        guard location["root"] == newRoot.path, LibraryStore.defaultRoot.path == newRoot.path else {
            throw NativeFailure(message: "Could not recover a library with an unavailable previous root")
        }
        let readOnlyRoot = root.appendingPathComponent("read-only-library")
        try FileManager.default.createDirectory(at: readOnlyRoot, withIntermediateDirectories: false,
                                                attributes: [.posixPermissions: 0o500])
        do {
            _ = try await LibraryTool.run(["configure", readOnlyRoot.path], executable: executable)
            throw NativeFailure(message: "Configured a read-only library that cannot register models")
        } catch let error as NativeFailure where error.message.contains("可写目录") {}
        guard LibraryStore.defaultRoot.path == newRoot.path else {
            throw NativeFailure(message: "Rejected configuration replaced the previous writable library")
        }
        try await verifyDamagedSettings(executable: executable, settings: settings, libraryRoot: newRoot, model: folder)
        try await verifyDamagedSettingsInApp(executable: executable, settings: settings, libraryRoot: newRoot, adapter: adapter)
        try await verifyStartupMigration(executable: executable, root: root, adapter: adapter)
        try await verifyLegacyBindingMigration(executable: executable, root: root, adapter: adapter)

        let stub = root.appendingPathComponent("slow-helper")
        try "#!/bin/sh\nexec /bin/sleep 30\n".write(to: stub, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: stub.path)
        let start = ContinuousClock.now
        guard ["download", "download-tiny", "download-vae"].allSatisfy({ LibraryTool.metadataDeadline(for: [$0]) == nil }),
              LibraryTool.metadataDeadline(for: ["import", config.path, "--validate-installations"]) == nil,
              LibraryTool.metadataDeadline(for: ["import", config.path]) == .seconds(20),
              LibraryTool.metadataDeadline(for: ["inspect"]) == .seconds(20),
              LibraryTool.metadataDeadline(for: ["plan"]) == .seconds(180) else {
            throw NativeFailure(message: "Model transfers or validated import inherited the metadata deadline, or metadata lost its deadline")
        }
        let work = Task { try await LibraryTool.run(["download-vae"], executable: stub) }
        try await Task.sleep(for: .milliseconds(150)); work.cancel()
        do { _ = try await work.value; throw NativeFailure(message: "Cancelled UI helper completed") } catch is CancellationError {}
        guard start.duration(to: .now) < .seconds(7) else { throw NativeFailure(message: "UI helper cancellation exceeded deadline") }
        print("PASS: App helper progress and error drain, typed registration, recovery from unavailable root, transfer deadline and cancellation")
    }

    private static func verifyDamagedSettings(executable: URL, settings: URL, libraryRoot: URL, model: URL) async throws {
        let raw = try await LibraryTool.run(["register", "fixture", model.path], executable: executable)
        let registration = try LibraryTool.decode(LibraryInstallation.self, from: raw)
        let indexFile = libraryRoot.appendingPathComponent("library.json")
        let originalIndex = try Data(contentsOf: indexFile)
        for bad in [Data("{broken".utf8), Data(#"{"modelRoot":"relative/model"}"#.utf8)] {
            try bad.write(to: settings)
            for command in ["location", "list", "inventory"] {
                do {
                    _ = try await LibraryTool.run([command], executable: executable)
                    throw NativeFailure(message: "Damaged library settings silently selected a different root")
                } catch let error as NativeFailure where error.message.contains(settings.lastPathComponent) {}
            }
            do {
                _ = try LibraryStore(createIfMissing: false).read()
                throw NativeFailure(message: "The in-process store silently opened a different library")
            } catch let error as LibraryFailure where error.message.contains(settings.lastPathComponent) {}
            let explicit = try await LibraryTool.run(["list", "--root", libraryRoot.path], executable: executable)
            let known = try LibraryTool.decode(LibraryIndex.self, from: explicit)
            guard known.installations.map(\.id) == [registration.id], try Data(contentsOf: settings) == bad,
                  try Data(contentsOf: indexFile) == originalIndex else {
                throw NativeFailure(message: "A damaged root setting blocked an explicit registry read or modified saved bytes")
            }
        }
        _ = try await LibraryTool.run(["configure", libraryRoot.path], executable: executable)
        let restored = try LibraryTool.decode(LibraryIndex.self, from: await LibraryTool.run(["list"], executable: executable))
        guard restored.installations.map(\.id) == [registration.id], try Data(contentsOf: indexFile) == originalIndex else {
            throw NativeFailure(message: "Reconfiguring damaged settings could not recover the original registry")
        }
        print("PASS: corrupt library settings report errors while explicit roots and reconfiguration preserve the registry")
    }

    @MainActor private static func verifyDamagedSettingsInApp(executable: URL, settings: URL, libraryRoot: URL,
                                                             adapter: URL) async throws {
        let scratch = settings.deletingLastPathComponent()
        let model = scratch.appendingPathComponent("offline-model")
        let broken = Data("{broken".utf8)
        try broken.write(to: settings)
        let fallback = LibrarySettings.defaultModelRoot.resolvingSymlinksInPath()
        let isolatedHome = ProcessInfo.processInfo.environment["TURBOCIDER_TEST_LIBRARY_HOME"].map {
            URL(fileURLWithPath: $0).appendingPathComponent("Library/Application Support/TurboCider/Models").resolvingSymlinksInPath()
        }
        let canUseFallback = isolatedHome?.path == fallback.path && !FileManager.default.fileExists(atPath: fallback.path)
        let alternate = scratch.appendingPathComponent("unexpected-registry")
        var errors: [String] = []
        let controller = ModelLibraryController(metadataRunner: { arguments in
            var arguments = arguments
            // Exercise the real helper without ever writing the regular user Library.
            if !canUseFallback, let path = arguments.last, URL(fileURLWithPath: path).resolvingSymlinksInPath().path == fallback.path {
                arguments[arguments.count - 1] = alternate.path
            }
            return try await LibraryTool.run(arguments, executable: executable)
        })
        let studio = StudioState(directory: scratch.appendingPathComponent("damaged-library-studio"), models: StudioModel.catalog())
        let originallySelected = studio.draft.modelPaths
        controller.refresh(studio: studio)
        try await waitForRefresh(controller)
        guard controller.message?.contains(settings.lastPathComponent) == true else {
            throw NativeFailure(message: "The App startup refresh lost its library settings diagnostic")
        }
        controller.registerLoRA(adapter, modelID: "z-image-turbo")
        try await waitForRefresh(controller)
        let unintendedRoot = canUseFallback ? fallback : alternate
        if FileManager.default.fileExists(atPath: unintendedRoot.path) || !controller.loras.isEmpty ||
            controller.message?.contains(settings.lastPathComponent) != true {
            errors.append("Desktop LoRA registration wrote to a fallback model library at \(unintendedRoot.path)")
        }
        let web = canUseFallback ? WebStudioRuntime(
            runtime: MiniAppRuntime(store: NativeJobStore(directory: scratch), studio: studio, builtIn: nil),
            library: controller, api: nil) : nil
        let manager = LANWebServer.Device(id: UUID(), name: "fixture host", expires: .distantFuture, canManage: true)
        let upload = LocalHTTPGateway.Request(method: "POST", path: "/api/studio/host/upload", headers: [
            "x-turbocider-kind": "lora", "x-turbocider-model": "z-image-turbo", "x-turbocider-filename": "fixture.safetensors",
        ], body: Data(), bodyFile: adapter)
        // RelayVSR planning uses shipped file pins and makes no network request.
        let plan = LocalHTTPGateway.Request(method: "POST", path: "/api/studio/host", headers: [:], body: Data(
            #"{"action":"planDownload","model":"relayvsr-2x","variant":"relayvsr-x2-convrot","provider":"huggingface"}"#.utf8))
        if let web {
            for (action, request) in [("LoRA upload", upload), ("download plan", plan)] {
                do {
                    _ = try await web.route(request, path: request.path, device: manager, modelRequests: [:]) { manager }
                    errors.append("Web \(action) used the fallback model library after saved settings were damaged")
                } catch let error as LocalHTTPGateway.Failure where error.status == 400 && error.message.contains(settings.lastPathComponent) {}
                try await waitForRefresh(controller)
            }
            do {
                try await web.registerPickedModel(model, model: "seedvr2-3b")
                errors.append("Web picker registered the local model under the fallback directory")
            } catch where error.localizedDescription.contains(settings.lastPathComponent) {}
            try await waitForRefresh(controller)

            let zImage = scratch.appendingPathComponent("split-z-image")
            for name in ["diffusion_models/z_image_turbo_bf16.safetensors", "vae/ae.safetensors",
                         "text_encoder/model.safetensors", "tokenizer/tokenizer.json"] {
                let file = zImage.appendingPathComponent(name)
                try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data("fixture".utf8).write(to: file)
            }
            do {
                try studio.installZImage(model: zImage, sharedText: nil)
                errors.append("Z-Image created a split-model binding under the fallback directory")
            } catch where error.localizedDescription.contains(settings.lastPathComponent) {}
        }
        let savedSettings = try Data(contentsOf: settings)
        if studio.draft.modelPaths != originallySelected || savedSettings != broken {
            errors.append("An installation modified the draft or the corrupt settings")
        }
        controller.inspect(modelID: "seedvr2-3b", path: model.path)
        try await waitForRefresh(controller)
        guard controller.inspection(modelID: "seedvr2-3b", path: model.path)?.status == "files_present" else {
            throw NativeFailure(message: "Damaged library settings blocked local model inspection")
        }
        let completeZImage = scratch.appendingPathComponent("complete-z-image")
        for name in ["transformer/model.safetensors", "vae/model.safetensors", "text_encoder/model.safetensors", "tokenizer/tokenizer.json"] {
            let file = completeZImage.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("fixture".utf8).write(to: file)
        }
        try studio.installZImage(model: completeZImage, sharedText: nil)
        guard studio.draft.modelPaths["z-image-turbo"] == completeZImage.path else {
            throw NativeFailure(message: "Damaged library settings blocked selecting a self-contained local Z-Image installation")
        }
        controller.configure(root: libraryRoot, studio: studio)
        try await waitForRefresh(controller)
        controller.registerLoRA(adapter, modelID: "z-image-turbo")
        try await waitForRefresh(controller)
        guard controller.root == libraryRoot.path, controller.loras.map(\.path) == [adapter.resolvingSymlinksInPath().path],
              try LibraryStore().read().loras?.map(\.id) == controller.loras.map(\.id) else {
            throw NativeFailure(message: "The App could not resume registrations after reconfiguring the model library")
        }
        if let web {
            let planned = try await web.route(plan, path: plan.path, device: manager, modelRequests: [:]) { manager }
            let response = try JSONSerialization.jsonObject(with: planned.data) as? [String: Int64]
            let uploaded = try await web.route(upload, path: upload.path, device: manager, modelRequests: [:]) { manager }
            let entries = try LibraryStore().read().loras ?? []
            guard planned.status == 200, response?["files"] ?? 0 > 0, uploaded.status == 201,
                  entries.contains(where: { $0.path.hasPrefix(libraryRoot.appendingPathComponent("web-adapters").path + "/") }) else {
                throw NativeFailure(message: "The restored library could not resume Web LoRA upload and download planning")
            }
            try await waitForRefresh(controller)
        }
        guard errors.isEmpty else { throw NativeFailure(message: errors.joined(separator: "\n")) }
        print("PASS: damaged App library settings preserve local inspection, prevent fallback writes, and permit explicit recovery")
        if canUseFallback { print("PASS: Web LoRA upload, download plan, model picker and Z-Image binding honor the damaged library settings") }
    }

    @MainActor private static func verifyStartupMigration(executable: URL, root: URL, adapter: URL) async throws {
        let store = try LibraryStore(root: root.appendingPathComponent("legacy-migration-library"))
        let raw = try await LibraryTool.run(["register", "seedvr2-3b", root.appendingPathComponent("offline-model").path,
                                             "--validate-installations", "--root", store.root.path], executable: executable)
        let installation = try LibraryTool.decode(LibraryInstallation.self, from: raw)
        let unusableAdapter = root.appendingPathComponent("legacy.safetensors")
        try FileManager.default.createDirectory(at: unusableAdapter, withIntermediateDirectories: false)
        let studioDirectory = root.appendingPathComponent("legacy-studio")
        let studio = StudioState(directory: studioDirectory, models: StudioModel.catalog())
        studio.draft.modelID = "z-image-turbo"
        studio.draft.loras = [StudioLoRA(path: unusableAdapter.path), StudioLoRA(path: adapter.path)]
        studio.save()
        let restored = StudioState(directory: studioDirectory, models: StudioModel.catalog())
        guard restored.draft.loras.map(\.path) == [unusableAdapter.path, adapter.path] else {
            throw NativeFailure(message: "Could not restore the saved LoRA draft fixture")
        }
        let previous = getenv("TURBOCIDER_MODEL_LIBRARY").map { String(cString: $0) }
        setenv("TURBOCIDER_MODEL_LIBRARY", store.root.path, 1)
        defer { if let previous { setenv("TURBOCIDER_MODEL_LIBRARY", previous, 1) } else { unsetenv("TURBOCIDER_MODEL_LIBRARY") } }

        let controller = ModelLibraryController()
        controller.refresh(studio: restored, migrate: true)
        try await waitForRefresh(controller)
        let installedIDs = controller.installations.map(\.id)
        let savedPaths = try store.read().loras?.map(\.path)
        guard installedIDs == [installation.id], restored.draft.modelPaths[installation.modelID] == installation.path,
              savedPaths == [adapter.resolvingSymlinksInPath().path], controller.message?.contains(unusableAdapter.lastPathComponent) == true else {
            throw NativeFailure(message: "A single unreadable legacy LoRA stopped startup discovery or hid the adapter error. " +
                                "Installations: \(installedIDs.count), registered adapters: \(savedPaths?.count ?? 0), \(controller.message ?? "no error")")
        }

        try FileManager.default.removeItem(at: unusableAdapter)
        try Data(repeating: 0, count: 16).write(to: unusableAdapter)
        let retried = ModelLibraryController()
        retried.refresh(studio: restored, migrate: true)
        try await waitForRefresh(retried)
        guard Set(retried.loras.map(\.path)) == Set([unusableAdapter, adapter].map { $0.resolvingSymlinksInPath().path }),
              retried.installations.map(\.id) == [installation.id], retried.message == nil else {
            throw NativeFailure(message: "Startup migration could not recover after restoring the legacy LoRA file")
        }
        print("PASS: startup publishes healthy registrations, reports a failed legacy LoRA and retries after repair")
    }

    @MainActor private static func verifyLegacyBindingMigration(executable: URL, root: URL, adapter: URL) async throws {
        let store = try LibraryStore(root: root.appendingPathComponent("legacy-binding-library"))
        let raw = try await LibraryTool.run(["register", "seedvr2-3b", root.appendingPathComponent("offline-model").path,
                                             "--validate-installations", "--root", store.root.path], executable: executable)
        let installation = try LibraryTool.decode(LibraryInstallation.self, from: raw)
        let local = root.appendingPathComponent("legacy-z-image-source")
        let files = ["models/diffusion_models/z_image_turbo_bf16.safetensors", "models/vae/ae.safetensors",
                     "text_encoder/model.safetensors", "tokenizer/tokenizer.json"]
        let contents = Data("fixture".utf8)
        for name in files {
            let file = local.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try contents.write(to: file)
        }
        let legacy = try ZImageInstallation.install(model: local, sharedText: nil, directory: root.appendingPathComponent("former-output")).resolvingSymlinksInPath()
        let provenanceFile = legacy.appendingPathComponent("installation.json")
        let provenance = try Data(contentsOf: provenanceFile)
        let tokenizer = local.appendingPathComponent("tokenizer/tokenizer.json")
        try FileManager.default.removeItem(at: tokenizer)
        let studioDirectory = root.appendingPathComponent("legacy-binding-studio")
        let studio = StudioState(directory: studioDirectory, models: StudioModel.catalog())
        studio.draft.modelID = "z-image-turbo"
        studio.draft.modelPaths[studio.draft.modelID] = legacy.path
        studio.draft.loras = [StudioLoRA(path: adapter.path)]
        studio.save()
        let previous = getenv("TURBOCIDER_MODEL_LIBRARY").map { String(cString: $0) }
        setenv("TURBOCIDER_MODEL_LIBRARY", store.root.path, 1)
        defer { if let previous { setenv("TURBOCIDER_MODEL_LIBRARY", previous, 1) } else { unsetenv("TURBOCIDER_MODEL_LIBRARY") } }

        let restored = StudioState(directory: studioDirectory, models: StudioModel.catalog())
        let controller = ModelLibraryController()
        controller.refresh(studio: restored, migrate: true)
        try await waitForRefresh(controller)
        let index = try store.read()
        let bindings = store.root.appendingPathComponent("bindings")
        guard controller.installations.map(\.id) == [installation.id], index.installations.map(\.id) == [installation.id],
              index.loras?.map(\.path) == [adapter.resolvingSymlinksInPath().path],
              restored.draft.modelPaths["z-image-turbo"] == legacy.path,
              restored.draft.modelPaths[installation.modelID] == installation.path,
              controller.message?.contains("Z-Image") == true, controller.message?.contains("tokenizer/tokenizer.json") == true,
              !FileManager.default.fileExists(atPath: bindings.path), try Data(contentsOf: provenanceFile) == provenance else {
            throw NativeFailure(message: "Broken legacy Z-Image binding stopped startup discovery, was registered, or was lost. " +
                                "Visible installations: \(controller.installations.count), adapters: \(index.loras?.count ?? 0), \(controller.message ?? "no error")")
        }

        try contents.write(to: tokenizer)
        let reopened = StudioState(directory: studioDirectory, models: StudioModel.catalog())
        let retried = ModelLibraryController()
        retried.refresh(studio: reopened, migrate: true)
        try await waitForRefresh(retried)
        guard let migrated = reopened.draft.modelPaths["z-image-turbo"], migrated.hasPrefix(bindings.path + "/"),
              retried.installations.contains(where: { $0.modelID == "z-image-turbo" && $0.path == migrated }), retried.message == nil,
              ZImageInstallation.hasSharedText(URL(fileURLWithPath: migrated)),
              try Data(contentsOf: provenanceFile) == provenance, try Data(contentsOf: tokenizer) == contents else {
            throw NativeFailure(message: "A repaired legacy Z-Image binding did not migrate or changed the source files")
        }
        print("PASS: broken legacy Z-Image binding preserves discovery, other registrations and its draft path, then migrates after repair")
    }

    @MainActor private static func waitForRefresh(_ controller: ModelLibraryController) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(10))
        while controller.busy {
            guard ContinuousClock.now < deadline else { throw NativeFailure(message: "Model library refresh fixture timed out") }
            try await Task.sleep(for: .milliseconds(10))
        }
    }

    private static func verifyOfflineMetadata(executable: URL, root: URL, unavailableRoot: URL) async throws {
        let model = root.appendingPathComponent("offline-model")
        let header = Data(#"{"weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#.utf8)
        var length = UInt64(header.count).littleEndian
        var tensor = withUnsafeBytes(of: &length) { Data($0) }
        tensor.append(header)
        tensor.append(contentsOf: [0, 0])
        let files = [
            "diffusion_models/seedvr2_3b_fp16.safetensors": tensor,
            "vae/seedvr2_ema_vae_fp16.safetensors": tensor,
            "text_encoder/model.safetensors": tensor,
            "text_encoder/config.json": Data(#"{"model_type":"qwen3","hidden_size":2560,"num_hidden_layers":36,"vocab_size":151936}"#.utf8),
            "tokenizer/tokenizer_config.json": Data(#"{"tokenizer_class":"Qwen2TokenizerFast"}"#.utf8),
            "tokenizer/tokenizer.json": Data("{}".utf8),
        ]
        for (path, data) in files {
            let file = model.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: file)
        }
        let location = try LibraryTool.decode([String: String].self, from: await LibraryTool.run(["location"], executable: executable))
        let catalog = try LibraryTool.decode([LibraryRecipe].self, from: await LibraryTool.run(["catalog"], executable: executable))
        let inspection = try LibraryTool.decode(InstallationInspection.self, from: await LibraryTool.run(["inspect", "seedvr2-3b", model.path], executable: executable))
        let components = try LibraryTool.decode(LibraryComponentInventory.self, from: await LibraryTool.run(["components", "seedvr2-3b", model.path], executable: executable))
        let shared = try LibraryTool.decode([String: LibraryComponent].self, from: await LibraryTool.run(["shared-text", model.path], executable: executable))
        guard location["root"] == unavailableRoot.resolvingSymlinksInPath().path,
              catalog.contains(where: { $0.modelID == inspection.modelID }), inspection.status == "files_present",
              components.modelID == inspection.modelID, shared["text_encoder"]?.compatibility == "qwen3-4b-z-image" else {
            throw NativeFailure(message: "An unavailable library prevented offline model discovery or inspection")
        }
        let unused = root.appendingPathComponent("unused-first-run-library").resolvingSymlinksInPath()
        let fresh = try LibraryTool.decode([String: String].self, from: await LibraryTool.run(["location", "--root", unused.path], executable: executable))
        guard fresh["root"] == unused.path, !FileManager.default.fileExists(atPath: unused.path) else {
            throw NativeFailure(message: "Reading the first-run library location created a directory")
        }
        print("PASS: read-only library discovery and explicit local model inspection work with an unavailable library")
    }
}
