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
