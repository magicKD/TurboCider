import Foundation
import Darwin

@main struct LibraryStoreTests {
    static func main() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("tc-library-test-\(UUID())").resolvingSymlinksInPath()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        func check(_ condition: Bool, _ message: String) throws {
            if !condition { throw LibraryFailure(message: message) }
        }
        func rejects(_ operation: () throws -> Void) throws {
            do { try operation() } catch { return }
            throw LibraryFailure(message: "Expected rejection")
        }
        func fileInfo(_ file: URL) throws -> stat {
            var value = stat()
            try check(lstat(file.path, &value) == 0, "Missing file: \(file.path)")
            return value
        }
        let previousSettings = getenv("TURBOCIDER_LIBRARY_SETTINGS").map { String(cString: $0) }
        let previousRoot = getenv("TURBOCIDER_MODEL_LIBRARY").map { String(cString: $0) }
        setenv("TURBOCIDER_LIBRARY_SETTINGS", root.appendingPathComponent("settings.json").path, 1)
        unsetenv("TURBOCIDER_MODEL_LIBRARY")
        defer {
            if let previousSettings { setenv("TURBOCIDER_LIBRARY_SETTINGS", previousSettings, 1) } else { unsetenv("TURBOCIDER_LIBRARY_SETTINGS") }
            if let previousRoot { setenv("TURBOCIDER_MODEL_LIBRARY", previousRoot, 1) } else { unsetenv("TURBOCIDER_MODEL_LIBRARY") }
        }
        try LibrarySettings.configure(root.appendingPathComponent("configured"))
        try check(LibraryStore.defaultRoot.path == root.appendingPathComponent("configured").path, "Shared root configuration did not persist")
        let textRoot = root.appendingPathComponent("shared-text")
        let encoder = textRoot.appendingPathComponent("text_encoder"), tokenizer = textRoot.appendingPathComponent("tokenizer")
        try FileManager.default.createDirectory(at: encoder, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: tokenizer, withIntermediateDirectories: true)
        let validConfig: [String: Any] = ["model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36, "vocab_size": 151936]
        try JSONSerialization.data(withJSONObject: validConfig).write(to: encoder.appendingPathComponent("config.json"))
        try Data("{\"tokenizer_class\":\"Qwen2Tokenizer\"}".utf8).write(to: tokenizer.appendingPathComponent("tokenizer_config.json"))
        try Data("{}".utf8).write(to: tokenizer.appendingPathComponent("tokenizer.json"))
        try Data(repeating: 0, count: 16).write(to: encoder.appendingPathComponent("model.safetensors"))
        try check(try SharedTextComponents.inspect(textRoot).count == 2, "Compatible text components rejected")
        var invalidConfig = validConfig; invalidConfig["hidden_size"] = 4096
        try JSONSerialization.data(withJSONObject: invalidConfig).write(to: encoder.appendingPathComponent("config.json"))
        try rejects { _ = try SharedTextComponents.inspect(textRoot) }
        try JSONSerialization.data(withJSONObject: validConfig).write(to: encoder.appendingPathComponent("config.json"))
        try Data("{\"weight_map\":{\"weight\":\"missing.safetensors\"}}".utf8).write(to: encoder.appendingPathComponent("model.safetensors.index.json"))
        try rejects { _ = try SharedTextComponents.inspect(textRoot) }
        let external = root.appendingPathComponent("external")
        try FileManager.default.createDirectory(at: external, withIntermediateDirectories: true)
        try Data("weights".utf8).write(to: external.appendingPathComponent("weights.bin"))
        let store = try LibraryStore(root: root.appendingPathComponent("library"))
        let upscaleStore = try LibraryStore(root: root.appendingPathComponent("upscale-library"))
        let package = external.appendingPathComponent("x2.mlpackage")
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
        try rejects { _ = try upscaleStore.register(modelID: "real-esrgan-x2plus", path: package) }
        try Data("{}".utf8).write(to: package.appendingPathComponent("Manifest.json"))
        let upscaler = try upscaleStore.register(modelID: "real-esrgan-x2plus", path: package)
        try check(try upscaleStore.register(modelID: upscaler.modelID, path: package).id == upscaler.id, "Upscaler registration duplicated")
        try rejects { _ = try upscaleStore.register(modelID: "real-esrgan-x4plus", path: external) }
        try upscaleStore.unregister(id: upscaler.id)
        try check(FileManager.default.fileExists(atPath: package.path), "Removing upscale registration deleted package")
        let registration = try store.register(modelID: "z-image-turbo", path: external)
        let duplicate = try store.register(modelID: "z-image-turbo", path: external)
        try check(registration.id == duplicate.id && !registration.managed, "External registration is not idempotent")
        let indexFile = store.root.appendingPathComponent("library.json")
        let originalIndex = try Data(contentsOf: indexFile)
        do {
            let mode = try fileInfo(store.root).st_mode & 0o777
            try check(chmod(store.root.path, 0o600) == 0, "Could not make the library fixture inaccessible")
            defer { _ = chmod(store.root.path, mode) }
            do {
                _ = try store.read()
                throw LibraryFailure(message: "An inaccessible index was reported as an empty library")
            } catch let error as LibraryFailure where error.message.contains(String(cString: strerror(EACCES))) {}
        }
        try check(try store.read().installations.map(\.id) == [registration.id] && Data(contentsOf: indexFile) == originalIndex,
                  "Retry did not restore the same library registration after access returned")
        print("PASS: inaccessible library index reports its read error and preserves persisted registrations for retry")
        let adapter = external.appendingPathComponent("adapter.safetensors")
        try Data(repeating: 0, count: 16).write(to: adapter)
        let firstLoRA = try store.registerLoRA(modelID: "z-image-turbo", path: adapter)
        let alias = external.appendingPathComponent("alias.safetensors")
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: adapter)
        try check(try store.registerLoRA(modelID: "z-image-turbo", path: alias).id == firstLoRA.id, "LoRA aliases should deduplicate")
        _ = try store.registerLoRA(modelID: "flux2-klein-4b", path: adapter)
        try check(try store.read().loras?.count == 2, "LoRA association must be per model")
        try store.unregisterLoRA(id: firstLoRA.id)
        try check(FileManager.default.fileExists(atPath: adapter.path), "Removing LoRA registration deleted weights")
        try FileManager.default.removeItem(at: adapter)
        try rejects { _ = try store.registerLoRA(modelID: "z-image-turbo", path: alias) }
        let importedFile = external.appendingPathComponent("versioned.safetensors")
        let tensorHeader = #"{"layer.lora_A.weight":{"dtype":"F16","shape":[1,1],"data_offsets":[0,2]},"layer.lora_B.weight":{"dtype":"F16","shape":[1,1],"data_offsets":[2,4]}}"#
        let header = Data(tensorHeader.utf8)
        var headerLength = UInt64(header.count).littleEndian
        var adapterBytes = withUnsafeBytes(of: &headerLength) { Data($0) }
        adapterBytes.append(header)
        adapterBytes.append(Data(repeating: 0, count: 4))
        try adapterBytes.write(to: importedFile)
        let digest = try LibraryStore.sha256(importedFile)
        let manifestFile = external.appendingPathComponent("versioned.tclora.json")
        func writeManifest(path: String, sha: String, strength: Double = 0.75, version: String = "1.0.0") throws {
            let body: [String: Any] = [
                "kind": "turbocider.lora", "schemaVersion": 1, "id": "com.example.style",
                "version": version, "name": "Style", "artifact": ["path": path, "sha256": sha],
                "targets": [["modelID": "qwen-image-2.1", "variants": ["qwen-image-2.1-turbo"], "weightFormats": ["int8-convrot"]]],
                "component": "transformer", "defaultStrength": strength
            ]
            try JSONSerialization.data(withJSONObject: body).write(to: manifestFile)
        }
        try writeManifest(path: importedFile.lastPathComponent, sha: digest)
        let imported = try store.importLoRA(manifest: manifestFile)
        let managed = URL(fileURLWithPath: imported.path)
        try check(imported.defaultStrength == 0.75 && imported.path != importedFile.path, "LoRA defaults and managed copy")
        try check(imported.isCompatible(modelID: "qwen-image-2.1", variant: "qwen-image-2.1-turbo", weightFormat: "int8-convrot") &&
                  !imported.isCompatible(modelID: "qwen-image-2.1", variant: "qwen-image-2.1", weightFormat: "int8-convrot"),
                  "LoRA target variant was not enforced")
        try check(try store.importLoRA(manifest: manifestFile).id == imported.id, "Same manifest did not deduplicate")
        try check(try fileInfo(managed).st_mode & 0o222 == 0, "Managed LoRA should be read-only")
        let recordedIndex = try Data(contentsOf: indexFile)
        let managedFolder = managed.deletingLastPathComponent()
        try FileManager.default.removeItem(at: managedFolder)
        let renamedSource = external.appendingPathComponent("renamed-versioned.safetensors")
        var corruptedSource = adapterBytes
        corruptedSource[corruptedSource.startIndex] ^= 1
        try corruptedSource.write(to: renamedSource)
        try writeManifest(path: renamedSource.lastPathComponent, sha: digest)
        try rejects { _ = try store.importLoRA(manifest: manifestFile) }
        try check(try !FileManager.default.fileExists(atPath: managedFolder.path) && Data(contentsOf: indexFile) == recordedIndex,
                  "Rejected LoRA repair created files or changed the saved registration")
        try adapterBytes.write(to: renamedSource)
        let repaired = try store.importLoRA(manifest: manifestFile)
        try check(try repaired == imported && Data(contentsOf: managed) == adapterBytes && Data(contentsOf: indexFile) == recordedIndex,
                  "A re-import did not restore the existing LoRA bytes and registration")
        try check(try fileInfo(managed).st_mode & 0o222 == 0 && Data(contentsOf: importedFile) == adapterBytes,
                  "LoRA recovery changed file protection or the original source")
        print("PASS: valid LoRA re-import restores a missing managed copy and preserves its registration and path")
        try writeManifest(path: importedFile.lastPathComponent, sha: digest, strength: 0.5)
        try rejects { _ = try store.importLoRA(manifest: manifestFile) }
        try writeManifest(path: "../versioned.safetensors", sha: digest, version: "2.0.0")
        try rejects { _ = try store.importLoRA(manifest: manifestFile) }
        try writeManifest(path: importedFile.lastPathComponent, sha: String(repeating: "0", count: 64), version: "2.0.0")
        try rejects { _ = try store.importLoRA(manifest: manifestFile) }
        try check(try store.read().loras?.count == 2, "Invalid LoRA manifest changed the index")
        try FileManager.default.removeItem(at: importedFile)
        try imported.verifyArtifact()
        let reopened = try LibraryStore(root: store.root)
        try check(try reopened.read().installations.count == 1, "Index did not persist")
        do {
            let lease = try store.acquireLease()
            try rejects { _ = try reopened.register(modelID: "flux2-klein-4b", path: external) }
            withExtendedLifetime(lease) {}
        }
        try store.unregister(id: registration.id)
        try check(FileManager.default.fileExists(atPath: external.appendingPathComponent("weights.bin").path), "Unregister deleted external weights")
        try check(try store.read().installations.isEmpty, "Unregister did not update index")
        for path in ["../escape", "/absolute", "a/../../b", "a//b", "a\\b", "a\nfile"] {
            try rejects { try LibraryStore.validateRelativePath(path) }
        }
        let temporary = root.appendingPathComponent("download")
        let bytes = Data("tiny verified artifact".utf8)
        try bytes.write(to: temporary)
        let hash = try LibraryStore.sha256(temporary)
        let lease = try store.acquireLease(); defer { withExtendedLifetime(lease) {} }
        try rejects { _ = try store.commitBlob(temporary: temporary, expectedSize: 1, expectedSHA256: hash) }
        try rejects { _ = try store.commitBlob(temporary: temporary, expectedSize: Int64(bytes.count), expectedSHA256: String(repeating: "0", count: 64)) }
        let blob = try store.commitBlob(temporary: temporary, expectedSize: Int64(bytes.count), expectedSHA256: hash)
        try bytes.write(to: temporary)
        let reused = try store.commitBlob(temporary: temporary, expectedSize: Int64(bytes.count), expectedSHA256: hash)
        try check(blob == reused && !FileManager.default.fileExists(atPath: temporary.path), "Cross-download blob reuse failed")
        let staging = try store.managedDirectory("staging").appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
        try LibraryStore.linkBlob(blob, at: "transformer/model.safetensors", in: staging)
        try LibraryStore.linkBlob(blob, at: "vae/model.safetensors", in: staging)
        let blobInfo = try fileInfo(blob)
        for component in ["transformer", "vae"] {
            let linked = try fileInfo(staging.appendingPathComponent("\(component)/model.safetensors"))
            try check((linked.st_mode & S_IFMT) == S_IFREG && linked.st_ino == blobInfo.st_ino && linked.st_dev == blobInfo.st_dev,
                      "Downloaded weight must be a regular hard link to its content blob")
            try check(linked.st_nlink == 3 && linked.st_mode & 0o222 == 0, "Shared blob lost deduplication or read-only permissions")
        }
        try LibraryStore.link(external, at: "text_encoder", in: staging)
        try check((try fileInfo(staging.appendingPathComponent("text_encoder"))).st_mode & S_IFMT == S_IFLNK,
                  "Explicit shared component must remain a symbolic link")
        try rejects { try LibraryStore.linkBlob(blob, at: "text_encoder/overwrite.bin", in: staging) }
        try rejects { try LibraryStore.link(blob, at: "text_encoder/overwrite.bin", in: staging) }
        for path in ["../escape", "/absolute", "a/../../b"] {
            try rejects { try LibraryStore.linkBlob(blob, at: path, in: staging) }
        }
        try rejects { try LibraryStore.linkBlob(external, at: "directory-blob", in: staging) }
        let blobAlias = root.appendingPathComponent("blob-alias")
        try FileManager.default.createSymbolicLink(at: blobAlias, withDestinationURL: blob)
        try rejects { try LibraryStore.linkBlob(blobAlias, at: "symlink-blob", in: staging) }
        try rejects { try LibraryStore.linkBlob(blob, at: "text_encoder", in: staging) }
        try check(!FileManager.default.fileExists(atPath: external.appendingPathComponent("overwrite.bin").path), "Link collision wrote into an external component")
        let installed = try store.publish(staging: staging, modelID: "z-image-turbo", name: "Fixture", provider: "fixture", repository: "test/tiny", revision: "test-sha", components: [:])
        try check(installed.managed, "Published installation not marked managed")
        try check(try Data(contentsOf: URL(fileURLWithPath: installed.path).appendingPathComponent("transformer/model.safetensors")) == bytes, "Published blob link is broken")
        try FileManager.default.removeItem(at: URL(fileURLWithPath: installed.path).appendingPathComponent("transformer/model.safetensors"))
        try check(try Data(contentsOf: blob) == bytes, "Removing a snapshot link deleted the content blob")
        try check(try Data(contentsOf: URL(fileURLWithPath: installed.path).appendingPathComponent("vae/model.safetensors")) == bytes,
                  "Removing one snapshot link damaged another")
        try check(try store.read().installations.count == 1, "Published installation is missing")
        try rejects { _ = try store.managedDirectory("../external") }
        try FileManager.default.createSymbolicLink(at: store.root.appendingPathComponent("unsafe"), withDestinationURL: external)
        try rejects { _ = try store.managedDirectory("unsafe") }
        print("PASS: persistence, external registration, multiprocess lock, path validation, SHA/size integrity, regular-file hard-link deduplication, shared directory symlinks, atomic publication, LoRA manifest checksum and versioned compatibility")
    }
}
