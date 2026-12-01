import AppKit
import Foundation
import ImageIO
import WebKit

@main @MainActor
struct PoseStudioTests {
    struct Check: LocalizedError {
        let errorDescription: String?
        init(_ message: String) { errorDescription = message }
    }

    static func check(_ condition: Bool, _ message: String) throws {
        if !condition { throw Check(message) }
    }

    static func main() async {
        do { try await run() }
        catch {
            let detail = (error as NSError).userInfo["WKJavaScriptExceptionMessage"] as? String
            FileHandle.standardError.write(Data(([error.localizedDescription, detail].compactMap { $0 }.joined(separator: "\n") + "\n").utf8))
            exit(1)
        }
    }

    static func run() async throws {
        let arguments = CommandLine.arguments
        guard arguments.count == 3 else { throw Check("Supply Pose Studio and People Studio resource directories.") }
        let env = ProcessInfo.processInfo.environment
        let rig = env["TURBOCIDER_POSE_STUDIO_TEST_RIG"].map { URL(fileURLWithPath: $0) }
        let adapter = env["TURBOCIDER_POSE_STUDIO_TEST_ADAPTER"].map { URL(fileURLWithPath: $0) }
        let adult = env["TURBOCIDER_POSE_STUDIO_TEST_ADULT_ADAPTER"].map { URL(fileURLWithPath: $0) }
        let live = env["TURBOCIDER_POSE_STUDIO_LIVE_ASSETS"] == "1"
        let model = env["TURBOCIDER_POSE_STUDIO_TEST_MODEL"]
        _ = NSApplication.shared
        let fm = FileManager.default
        let directory = fm.temporaryDirectory.appendingPathComponent("tc-pose-studio-tests-\(UUID())", isDirectory: true)
        try fm.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: directory) }
        setenv("TURBOCIDER_MODEL_LIBRARY", directory.appendingPathComponent("library").path, 1)
        let store = NativeJobStore(directory: directory)
        let studio = StudioState(directory: directory)
        if let model { studio.draft.modelPaths[Qwen21Installation.modelID] = model }
        if let tiny = env["TURBOCIDER_POSE_STUDIO_TEST_TINY_VAE"] { studio.draft.tinyVAEPaths["taeqi2_1"] = tiny }
        let people = URL(fileURLWithPath: arguments[2], isDirectory: true).standardizedFileURL
        let pose = URL(fileURLWithPath: arguments[1], isDirectory: true).standardizedFileURL
        let assetsPath = directory.appendingPathComponent("downloaded-rig", isDirectory: true)
        let fixtureTransfer: PoseStudioAssets.Transfer = { asset, progress in
            let source = switch asset { case .mannequin: rig; case .adapter: adapter; case .adultAdapter: adult }
            guard let original = source else { throw Check("No asset fixture supplied.") }
            let copy = FileManager.default.temporaryDirectory.appendingPathComponent("tc-pose-fixture-\(UUID())")
            try FileManager.default.copyItem(at: original, to: copy)
            progress(asset.bytes, asset.bytes)
            return copy
        }
        let resources = PoseStudioAssets(directory: assetsPath, transfer: live ? nil : fixtureTransfer)
        let runtime = MiniAppRuntime(store: store, studio: studio, builtIn: people, poseStudio: pose, poseAssets: resources)
        guard let app = runtime.package(MiniAppPackage.poseStudioID), let original = runtime.package(MiniAppPackage.officialID) else {
            throw Check(runtime.message ?? "Both independent apps must register.")
        }
        try check(app.isPoseStudio && app.manifest.name == "姿势工作室" && !original.isPoseStudio && app.files[PoseStudioAssets.rigPath] == nil,
                  "No large asset in the application package.")
        let nonMatching = directory.appendingPathComponent("turbo-bf16-with-int8-encoder", isDirectory: true)
        for relative in ["diffusion_models/qwen_image_2.1_turbo_bf16.safetensors", "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
                         "vae/qwen_image_2.1_vae_bf16.safetensors", "processor/tokenizer.json"] {
            let file = nonMatching.appendingPathComponent(relative)
            try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data([1]).write(to: file)
        }
        studio.draft.modelPaths[Qwen21Installation.modelID] = nonMatching.path
        let choices = try await runtime.call("models.list", payload: [:], app: app) as? [[String: Any]]
        let turbo = choices?.first { $0["id"] as? String == Qwen21Installation.turboID }
        try check(turbo?["installed"] as? Bool == false, "A BF16 DiT must not shadow a registered Turbo INT8 checkpoint.")
        studio.draft.modelPaths[Qwen21Installation.modelID] = model
        let host = MiniAppWebHost(package: app, runtime: runtime)
        let defaultHost = MiniAppWebHost(package: original, runtime: runtime)
        try check(defaultHost.contentPolicy(path: "index.html").contains("worker-src 'none'"),
                  "The Pose Studio exception widened the existing app policy.")
        let mounted = PoseStudioAssets.editorPrefix + PoseStudioAssets.workerScripts[0]
        let mountedPolicy = defaultHost.contentPolicy(path: mounted)
        try check(mountedPolicy.contains("tcapp://\(original.id)/\(mounted)") &&
                    mountedPolicy.contains("connect-src tcapp://\(original.id)/\(PoseStudioAssets.editorPrefix)\(PoseStudioAssets.rigPath)"),
                  "Mounted editor Worker scope is missing.")
        let workerPolicy = host.contentPolicy(path: PoseStudioAssets.workerScripts[0])
        try check(PoseStudioAssets.workerScripts.allSatisfy { workerPolicy.contains("tcapp://\(app.id)/\($0)") } &&
                    workerPolicy.contains("connect-src tcapp://\(app.id)/\(PoseStudioAssets.rigPath)") &&
                    !workerPolicy.contains("worker-src tcapp:;"),
                  "Worker graph or package resource access is too broad.")
        _ = try await runtime.call("storage.set", payload: ["key": "adult", "value": "true"], app: original)
        do {
            _ = try await runtime.call("pose.assets.download", payload: ["asset": "adultAdapter"], app: original)
            throw Check("Upgrading must start with 18+ off even if the legacy setting was on.")
        } catch let error as MiniAppRuntime.Failure { try check(error.code == "permissionDenied", "Wrong isolation error.") }
        do {
            _ = try await runtime.call("pose.assets.download", payload: ["asset": "mannequin"], app: app, device: UUID())
            throw Check("A read-only Web session must not install host assets.")
        } catch let error as MiniAppRuntime.Failure { try check(error.code == "permissionDenied", "Wrong Web permission error.") }
        try await testPeopleAdapterValidation(runtime, app: original)

        let view = host.makeView()
        view.setFrameSize(NSSize(width: 1120, height: 720))
        defer { host.disconnect(view) }
        view.configuration.userContentController.addUserScript(WKUserScript(source: """
            window.poseTestErrors = [];
            window.addEventListener('error', e => poseTestErrors.push(e.message || e.target.src || 'load error'), true);
            window.addEventListener('securitypolicyviolation', e => poseTestErrors.push(e.effectiveDirective + ': ' + e.blockedURI));
            """, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        try await wait(view, "document.querySelector('#rig-action')?.disabled === false")
        let before = await resources.status()
        try check(before["mannequin"]?.phase == "missing" && before["adapter"]?.phase == "missing" &&
                    !fm.fileExists(atPath: assetsPath.path), "Opening must not download or install automatically.")
        let missing = try await view.callAsyncJavaScript("""
            return (await fetch(rig)).status;
            """, arguments: ["rig": PoseStudioAssets.rigPath], in: nil, contentWorld: .page) as? Int
        try check(missing == 404, "The bundle must not serve a mannequin before download.")
        try await testDownloadFailureAndCancel(directory)

        guard rig != nil || live else {
            print("PASS separate official app, empty installation, Worker policy, scoped download, corruption and cancellation checks")
            return
        }
        _ = try await view.evaluateJavaScript("document.querySelector('#rig-action').click()")
        do {
            try await wait(view, "document.querySelector('#view')?.dataset.ready === 'true'", seconds: live ? 100 : 20)
        } catch {
            let diagnostic = try? await view.evaluateJavaScript("[document.querySelector('#rig-message')?.textContent, window.poseTestErrors]")
            throw Check("Real WebKit rig failed to open: \(String(describing: diagnostic))")
        }
        let installed = try await runtime.poseStudioRig(app: app)
        try check(try LibraryStore.sha256(installed) == PoseStudioAssets.Asset.mannequin.sha256, "Published mannequin changed.")
        try check(await resources.status()["adapter"]?.phase == "missing", "Rig download must not install V3.")
        let shapeAndCapture = try await view.callAsyncJavaScript("""
            const seen = new Map();
            const create = URL.createObjectURL;
            URL.createObjectURL = blob => {
              const url = create.call(URL, blob);
              seen.set(url, blob.type);
              return url;
            };
            const button = document.querySelector('#capture-preview');
            button.click();
            const img = document.querySelector('#preview-image');
            const waitImage = async old => {
              for (let i=0; i<120; i++) {
                if (img.src !== old && img.complete && img.naturalWidth) return img.src;
                await new Promise(resolve => setTimeout(resolve, 50));
              }
              throw new Error('No rendered PNG');
            };
            const pixels = () => {
              const canvas = document.createElement('canvas');
              canvas.width = canvas.height = 128;
              const ctx = canvas.getContext('2d');
              ctx.drawImage(img, 0, 0, 128, 128);
              return new Uint32Array(ctx.getImageData(0, 0, 128, 128).data.buffer)
                .reduce((hash, pixel) => Math.imul(hash ^ pixel, 16777619), 0);
            };
            try {
              const before = await waitImage('');
              const first = pixels();
              const slider = document.querySelector('#shape-fields-weight');
              slider.value=80;
              slider.dispatchEvent(new Event('input',{bubbles:true}));
              slider.dispatchEvent(new Event('change',{bubbles:true}));
              const changed = await waitImage(before);
              return [seen.get(before), first, seen.get(changed), pixels(), img.naturalWidth];
            } finally {
              URL.createObjectURL = create;
            }
            """, arguments: [:], in: nil, contentWorld: .page) as? [Any] ?? []
        try check(shapeAndCapture.count == 5 && shapeAndCapture[0] as? String == "image/png" &&
                    shapeAndCapture[2] as? String == "image/png" && shapeAndCapture[1] as? Int != shapeAndCapture[3] as? Int &&
                    shapeAndCapture[4] as? Int == 1024, "WebKit pose, dynamic morph and PNG: \(shapeAndCapture)")
        let errors = try await view.evaluateJavaScript("window.poseTestErrors") as? [String] ?? []
        try check(errors.isEmpty, "WebKit errors: \(errors)")
        print("PASS stock VNCCS Worker in real WebKit, verified rig install, dynamic morph, 1024-pixel PNG")

        if (adapter != nil || live) && model != nil {
            try await runGPU(view, store: store, people: people, resources: resources, live: live)
        }
        try await runWorkbench(defaultHost, runtime: runtime, app: original, store: store, gpu: model != nil && (live || (adapter != nil && adult != nil)))
    }

    static func testPeopleAdapterValidation(_ runtime: MiniAppRuntime, app: MiniAppPackage) async throws {
        for (role, adapters, adult, reason) in [
            ("pose", [PoseStudioAssets.adapterID, PoseStudioAssets.adultAdapterID], false, "invalidAdapter"),
            ("depth", [], false, "poseAdapterRequired"),
            ("person", [PoseStudioAssets.adapterID], false, "invalidAdapter"),
            ("person", [PoseStudioAssets.adultAdapterID], true, "adultModeChanged"),
        ] {
            let shot: [String: Any] = ["prompt": "A clothed studio portrait", "references": [["role": role, "mediaID": UUID().uuidString]],
                                       "adapters": adapters.map { ["id": $0] }]
            do {
                _ = try await runtime.call("workflow.plan", payload: ["requestID": UUID().uuidString,
                    "workflow": "people.test", "adultMode": adult, "shots": [shot]], app: app)
                throw Check("Invalid People Studio LoRA route was planned.")
            } catch let error as MiniAppRuntime.Failure {
                try check(error.code == reason, "Expected \(reason), got \(error.code).")
            }
        }
    }

    static func runWorkbench(_ host: MiniAppWebHost, runtime: MiniAppRuntime, app: MiniAppPackage,
                             store: NativeJobStore, gpu: Bool) async throws {
        let view = host.makeView()
        view.setFrameSize(NSSize(width: 1240, height: 820))
        defer { host.disconnect(view) }
        try await wait(view, "!!window.WB")
        _ = try await view.evaluateJavaScript("location.hash = 'studio'")
        try await wait(view, "document.querySelector('#wbCreatePose')?.hidden === false && !document.querySelector('#studio').hidden")
        try check(try await view.evaluateJavaScript("document.querySelector('#adultSw').getAttribute('aria-checked') === 'false' && !document.querySelector('#wbNoGarment')") as? Bool == true,
                  "18+ must start off after upgrade and the old wardrobe option must be absent.")
        _ = try await view.evaluateJavaScript("document.querySelector('#wbCreatePose').click()")
        try await wait(view, "location.pathname.includes('/pose-editor/') && document.querySelector('#view')?.dataset.ready === 'true'", seconds: 25)
        try check(try await view.evaluateJavaScript("document.querySelector('#tab-generate').hidden") as? Bool == true,
                  "Embedded editor may not expose its generation tab.")
        _ = try await view.evaluateJavaScript("document.querySelector('[data-pose=seat]').click(); document.querySelector('#apply-project').click()")
        try await wait(view, "!!document.querySelector('#wbPo [data-edit-pose]') && document.querySelector('#wbTwoStage').checked")
        let id = try await view.evaluateJavaScript("APP.ITEMS[WB._W.poses[0].k].tcMediaID") as? String ?? ""
        try check(UUID(uuidString: id) != nil, "Pose reference did not return to the existing workbench.")
        do {
            _ = try await runtime.call("pose.project.reference", payload: ["id": id], app: app, device: UUID())
            throw Check("Another workspace obtained a pose project.")
        } catch let error as MiniAppRuntime.Failure { try check(error.code == "mediaNotFound", "Wrong project scope error.") }
        _ = try await view.evaluateJavaScript("document.querySelector('[data-edit-pose]').click()")
        try await wait(view, "location.search.includes('reference=') && document.querySelector('#view')?.dataset.ready === 'true'")
        _ = try await view.evaluateJavaScript("document.querySelector('#tab-camera').click(); document.querySelector('[data-yaw=\"45\"]').click(); document.querySelector('#apply-project').click()")
        try await wait(view, "!!document.querySelector('#wbPo [data-edit-pose]') && !location.search.includes('pose-result=')")
        let revised = try await view.evaluateJavaScript("[WB._W.poses.length, APP.ITEMS[WB._W.poses[0].k].tcMediaID]") as? [Any] ?? []
        try check(revised.count == 2 && revised[0] as? Int == 1 && revised[1] as? String != id, "Editing must replace the reference in its slot.")
        print("PASS actual WebKit mounted editor, Worker scope, save and replace draft, project isolation and default staged editing")

        guard gpu else { return }
        _ = try await view.evaluateJavaScript("""
            document.querySelector('#adultSw').click(); document.querySelector('#ageY').click();
            document.querySelector('#wbCreatePerson').click();
            document.querySelector('#wbComposerAR').value = '16:9';
            document.querySelector('#wbComposerPrompt').value = 'Full-body studio photo of a fully clothed adult in a blue buttoned shirt and dark trousers.';
            document.querySelector('#wbComposerForm').requestSubmit();
            """)
        try await wait(view, "!!document.querySelector('#wbStageReview[data-kind=person]:not([hidden])')", seconds: 180)
        try check(try await view.evaluateJavaScript("document.querySelectorAll('#wbPersons .pp').length === 0") as? Bool == true,
                  "Person creation must wait for confirmation before changing the workbench.")
        _ = try await view.evaluateJavaScript("document.querySelector('#wbContinueStage').click()")
        try await wait(view, "document.querySelectorAll('#wbPersons .pp').length === 1 && !WB._W.busy")
        guard let character = store.jobs.first(where: { $0.miniAppOrigin?.workflow == "people.character" && $0.hasOutput }) else {
            throw Check("Missing actual character result.")
        }
        try check(character.request.loras?.count == 1 && character.request.loras?.first?.path.hasSuffix(PoseStudioAssets.Asset.adultAdapter.filename) == true &&
                  character.request.width == 672 && character.request.height == 384,
                  "The portrait dialog must send its own canvas and the single 18+ adapter.")
        let person = ["role": "person", "mediaID": character.id.uuidString]
        let pose = ["role": "pose", "mediaID": revised[1] as? String ?? ""]
        let mixedShots: [[String: Any]] = [
            ["prompt": "Keep the portrait", "references": [person], "referencePixelBudget": 512 * 512, "adapters": [["id": PoseStudioAssets.adultAdapterID]]],
            ["prompt": "Apply the pose", "references": [pose, person], "referencePixelBudget": 512 * 512, "adapters": [["id": PoseStudioAssets.adapterID]]],
        ]
        let plan = try await runtime.call("workflow.plan", payload: ["requestID": UUID().uuidString,
            "workflow": "people.test", "adultMode": true, "shots": mixedShots], app: app) as? [String: Any]
        guard let planID = plan?["id"] as? String else { throw Check("Missing two-route adapter plan.") }
        _ = try await runtime.call("storage.set", payload: ["key": "peopleAdultMode", "value": "false"], app: app)
        do {
            _ = try await runtime.call("jobs.submit", payload: ["id": planID], app: app)
            throw Check("A stale plan queued an adult adapter with 18+ turned off.")
        } catch let error as MiniAppRuntime.Failure { try check(error.code == "adultModeChanged", "Unexpected stale plan error.") }
        _ = try await runtime.call("storage.set", payload: ["key": "peopleAdultMode", "value": "true"], app: app)
        let env = ProcessInfo.processInfo.environment
        for (scale, width, height, depth) in [("1.5", 576, 1152, false), ("2", 768, 1536, true)] {
            let description = "Moss-green linen blazer, cream shirt, olive trousers, and dark brown shoes."
            if depth {
                _ = try await view.callAsyncJavaScript("""
                    document.querySelector('#adultSw').click();
                    await APP.load('depth');
                    await WB.setSel({pose: [{k: APP.DATA.depth[0].k, ai: 1}]});
                    document.querySelector('#wbCreateGarment').click();
                    document.querySelector('#wbComposerPrompt').value = description;
                    document.querySelector('#wbComposerForm').requestSubmit();
                    """, arguments: ["description": description], in: nil, contentWorld: .page)
            } else {
                _ = try await view.callAsyncJavaScript("""
                    await APP.needKeys(['c:studio-costume']);
                    await WB.addSelection({garment: [{k:'c:studio-costume'}]});
                    """, arguments: [:], in: nil, contentWorld: .page)
            }
            let seen = Set(store.jobs.map(\.id))
            _ = try await view.callAsyncJavaScript("""
                const select = document.querySelector('#wbSize'); select.value = scale;
                select.dispatchEvent(new Event('change', {bubbles:true}));
                document.querySelector('#wbGo').click();
                """, arguments: ["scale": scale], in: nil, contentWorld: .page)
            try await wait(view, "!document.querySelector('#wbStageReview').hidden || !document.querySelector('#wbErr').hidden", seconds: 260)
            let phaseOne = store.jobs.filter { !seen.contains($0.id) && $0.miniAppOrigin?.workflow == "people.outfit-pose.staged" }
            guard phaseOne.count == 1, let first = phaseOne.first, first.hasOutput else {
                let error = try? await view.evaluateJavaScript("document.querySelector('#wbErr').textContent")
                throw Check("Real People Studio first step failed: \(phaseOne.map { $0.error ?? $0.state }) \(String(describing: error))")
            }
            try check(try await view.evaluateJavaScript("!document.querySelector('#wbStageReview').hidden && document.querySelector('#wbAfter').naturalWidth === \(width)") as? Bool == true,
                      "Review must show the actual preview before submitting the next job.")
            _ = try await view.evaluateJavaScript("document.querySelector('#wbContinueStage').click()")
            try await wait(view, "!!document.querySelector('#wbStageReview[data-kind=pose]:not([hidden])') || !document.querySelector('#wbErr').hidden", seconds: 260)
            guard let final = store.jobs.first(where: { !seen.contains($0.id) && $0.miniAppOrigin?.dependencies == [first.id] }), final.hasOutput else {
                let error = try? await view.evaluateJavaScript("document.querySelector('#wbErr').textContent")
                throw Check("Real People Studio finishing failed: \(String(describing: error))")
            }
            let receipt = try JSONSerialization.jsonObject(with: Data((first.resultJSON ?? "{}").utf8)) as? [String: Any]
            let poseReceipt = try JSONSerialization.jsonObject(with: Data((final.resultJSON ?? "{}").utf8)) as? [String: Any]
            try check(first.imagePublicationRequest.width == width && first.imagePublicationRequest.height == height && first.request.steps == 8 &&
                      final.imagePublicationRequest.width == width && final.imagePublicationRequest.height == height &&
                      !first.request.prompt.lowercased().contains("pose") && first.request.inputs?.count == (depth ? 1 : 2) &&
                      (depth ? first.request.prompt.contains(description) : first.request.prompt.contains("Use <image2> for clothing")) &&
                      final.request.prompt.contains("Replace the pose of <image 2>") &&
                      final.request.prompt.contains("Use <image1> for \(depth ? "depth" : "pose")") &&
                      final.request.prompt.contains("Use <image2> for person") && final.request.inputs?.last?.path == first.request.output &&
                      final.request.inputs?.count == 2 && (first.request.loras?.count ?? 0) == (depth ? 0 : 1) &&
                      final.request.loras?.count == 1 && final.request.loras?.first?.path.hasSuffix(PoseStudioAssets.Asset.adapter.filename) == true &&
                      poseReceipt?["lora_applied_projections"] as? Int == 192, "Incorrect wardrobe source, per-step LoRA, order, prompts, or geometry.")
            if env["TURBOCIDER_POSE_STUDIO_TEST_TINY_VAE"] != nil {
                try check(first.request.tiny_vae?.decoder == "tiny" && final.request.tiny_vae?.decoder == "tiny" &&
                          (receipt?["acceleration_selection"] as? String)?.contains("TAEQI2.1") == true &&
                          (poseReceipt?["acceleration_selection"] as? String)?.contains("TAEQI2.1") == true,
                          "Tiny VAE must decode both the first preview and the final image.")
            }
            for (job, phase) in [(first, "preview"), (final, "final")] {
                let data = try Data(contentsOf: URL(fileURLWithPath: job.request.output))
                try check(TinyPreviewFrame.matches(data, width: width, height: height), "Published PNG has incorrect dimensions.")
                if let output = env["TURBOCIDER_POSE_STUDIO_TEST_ARTIFACTS"] {
                    let dir = URL(fileURLWithPath: output, isDirectory: true)
                    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                    try data.write(to: dir.appendingPathComponent("people-\(width)x\(height)-\(phase).png"))
                }
            }
            _ = try await view.evaluateJavaScript("document.querySelector('#wbContinueStage').click()")
            try await wait(view, "!WB._W.busy && document.querySelector('#wbCanvasTitle').textContent === '第 2 步 · 成图'")
            print("PASS People Studio \(scale)× \(width)×\(height): \(depth ? "base → V3 depth" : "18+ LoRA → V3 pose"), both real previews confirmed")
        }
    }

    static func testDownloadFailureAndCancel(_ directory: URL) async throws {
        let fixture = directory.appendingPathComponent("corrupt-weight")
        let service = PoseStudioAssets(directory: directory.appendingPathComponent("discarded"), transfer: { asset, _ in
            if asset == .adapter { try await Task.sleep(for: .seconds(3)); throw Check("Unexpected state.") }
            try Data("invalid truncated bytes".utf8).write(to: fixture)
            return fixture
        })
        await service.start(.mannequin)
        for _ in 0..<50 {
            if await service.status()["mannequin"]?.phase == "failed" { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        try check(await service.status()["mannequin"]?.phase == "failed" && !FileManager.default.fileExists(atPath: fixture.path),
                  "Incomplete asset must be rejected and cleaned.")
        await service.start(.adapter)
        await service.cancel(.adapter)
        for _ in 0..<50 {
            if await service.status()["adapter"]?.phase == "missing" { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        try check(await service.status()["adapter"]?.phase == "missing", "Cancelled download did not return to a retryable state.")
    }

    static func runGPU(_ view: WKWebView, store: NativeJobStore, people: URL, resources: PoseStudioAssets,
                       live: Bool) async throws {
        let env = ProcessInfo.processInfo.environment
        let large = env["TURBOCIDER_POSE_STUDIO_TEST_LARGE_CANVAS"] == "1"
        let published = large ? [1024, 1024] : [384, 768]
        let referenceSize = large ? [543, 543] : published
        let reference = try Data(contentsOf: people.appendingPathComponent("samples/demo-person.webp")).base64EncodedString()
        let prepared = try await view.callAsyncJavaScript("""
            document.querySelector('#capture-preview').click();
            document.querySelector('[data-pose="seat"]').click();
            document.querySelector('#tab-camera').click();
            document.querySelector('[data-yaw="45"]').click();
            document.querySelector('#tab-generate').click();
            document.querySelector(`[data-generation-size="${large ? 'square' : 'portrait'}"]`).click();
            if (large) {
              const resolution = document.querySelector('#generation-resolution');
              resolution.value = '2';
              resolution.dispatchEvent(new Event('change', {bubbles:true}));
            }
            document.querySelector('#fit-generation').click();
            document.querySelector('#prompt').value = 'A full-body portrait from a three-quarter view. The person is seated on a simple low stool, with both knees bent and both feet visible.';
            const input = document.querySelector('#character-file');
            const files = new DataTransfer();
            files.items.add(new File([Uint8Array.from(atob(data), c=>c.charCodeAt(0))],'demo-person.webp',{type:'image/webp'}));
            input.files=files.files;
            input.dispatchEvent(new Event('change',{bubbles:true}));
            document.querySelector('#adapter-action').click();
            return true;
            """, arguments: ["data": reference, "large": large], in: nil, contentWorld: .page)
        try check(prepared as? Bool == true, "Could not choose a character and start V3 installation.")
        do {
            try await wait(view, "document.querySelector('#generate')?.disabled === false", seconds: live ? 180 : 20)
        } catch { throw Check("V3 installation or model selection failed: \(await resources.status())") }
        _ = try await view.evaluateJavaScript("document.querySelector('#generate').click()")
        for _ in 0..<(large ? 2600 : 1100) {
            if let latest = store.jobs.first, ["succeeded", "failed", "interrupted"].contains(latest.state) { break }
            try await Task.sleep(for: .milliseconds(100))
        }
        guard let job = store.jobs.first else { throw Check("No native job was submitted.") }
        let receiptData = Data((job.resultJSON ?? "{}").utf8)
        let receipt = try JSONSerialization.jsonObject(with: receiptData) as? [String: Any]
        let dimensions = [job.request.width, job.request.height]
        guard job.hasOutput, job.request.steps == 8,
              [job.imagePublicationRequest.width, job.imagePublicationRequest.height] == published,
              job.request.inputs?.count == 2, job.request.residency == "component_staged",
              job.request.loras?.first?.strength == 1, receipt?["lora_applied_projections"] as? Int == 192 else {
            throw Check("Native Pose Studio result: \(job.state) \(job.error ?? "") \(receipt ?? [:])")
        }
        if let side = env["TURBOCIDER_POSE_STUDIO_TEST_RENDER_SIDE"].flatMap(Int.init), large {
            try check(dimensions == [side, side], "Expected \(side)×\(side) native rendering, got \(dimensions).")
        }
        if env["TURBOCIDER_POSE_STUDIO_TEST_TINY_VAE"] != nil {
            try check(job.request.tiny_vae?.encoder == "original" && job.request.tiny_vae?.decoder == "tiny" &&
                      (receipt?["acceleration_selection"] as? String)?.contains("TAEQI2.1") == true,
                      "Pose Studio must preserve reference encoding and use Tiny final decoding.")
        }
        let first = URL(fileURLWithPath: job.request.inputs![0].path)
        let second = URL(fileURLWithPath: job.request.inputs![1].path)
        let source = CGImageSourceCreateWithURL(first as CFURL, nil)
        let properties = source.flatMap { CGImageSourceCopyPropertiesAtIndex($0, 0, nil) as? [CFString: Any] }
        try check(properties?[kCGImagePropertyPixelWidth] as? Int == referenceSize[0] &&
                    properties?[kCGImagePropertyPixelHeight] as? Int == referenceSize[1] &&
                    first != second && job.request.prompt.contains("Use <image1> for pose") &&
                    job.request.prompt.contains("Use <image2> for person"), "Native reference order or capture dimensions changed.")
        var label = "生成完成 · \(published[0]) × \(published[1])"
        if dimensions != published {
            try check(large && dimensions[0] == dimensions[1] && dimensions[0] < published[0] && dimensions[0] % 32 == 0 &&
                      receipt?["render_width"] as? Int == dimensions[0] && receipt?["render_height"] as? Int == dimensions[1],
                      "Resizing must keep the aspect ratio and record the render dimensions.")
            label += " · \(dimensions[0]) × \(dimensions[1]) 生成后缩放"
        }
        try await wait(view, "document.querySelector('#job-phase').textContent === '\(label)' && document.querySelector('#job-image').naturalWidth === \(published[0]) && document.querySelector('#job-image').naturalHeight === \(published[1])")
        if let target = env["TURBOCIDER_POSE_STUDIO_TEST_ARTIFACTS"] {
            let fm = FileManager.default, folder = URL(fileURLWithPath: target, isDirectory: true)
            try fm.createDirectory(at: folder, withIntermediateDirectories: true)
            try Data(contentsOf: first).write(to: folder.appendingPathComponent("native-seated-portrait-reference.png"))
            try Data(contentsOf: URL(fileURLWithPath: job.request.output)).write(to: folder.appendingPathComponent("native-seated-portrait-runtime.png"))
            try receiptData.write(to: folder.appendingPathComponent("native-seated-portrait-receipt.json"))
        }
        print("PASS native Pose Studio \(dimensions[0])×\(dimensions[1]) render and \(published[0])×\(published[1]) export from WebKit, ordered dual reference, V3 strength 1, 192 actual projections")
    }

    static func wait(_ view: WKWebView, _ js: String, seconds: Int = 12) async throws {
        for _ in 0..<(seconds * 10) {
            if (try? await view.evaluateJavaScript(js)) as? Bool == true { return }
            try await Task.sleep(for: .milliseconds(100))
        }
        throw Check("Timed out waiting for \(js)")
    }
}
