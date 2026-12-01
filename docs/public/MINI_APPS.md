# TurboCider Web mini apps

Open **应用** in the macOS sidebar. **人物工作室** is the bundled app adapted from PoseWear. **创作模板** opens the existing native templates. Community developers can install a local `.tcapp` from **安装应用…**.

The Web workspace offers 人物工作室 and installed community packages to paired
or direct browsers. It uses the same workflows, model configuration and
material sources as the desktop host. Browser uploads, settings and results
belong to that workspace. An authorized manager can install community packages
and change the official app's shared material settings. For setup, see
[Web workspace](LOCAL_API.md#web-workspace).

## 人物工作室

Use the gallery, full workbench or floating workbench to select references. The full workbench also accepts local person, clothing, pose, depth, expression, hair, scene, lighting, prop and furniture images.

- **使用 Demo** selects a bundled person, outfit and pose. The pose has a matching depth image. The app starts offline and makes no requests to material sources until you enable online materials or start a pack download. The bundled CC0 images are attributed in `NOTICE.txt`.
- Open **在线素材** and select **开启在线素材** to browse the published PoseWear catalog. It includes pose sketches, depth poses, outfits, anime outfits, portraits, expressions, hair, historical costumes, scenes, lighting, props and furniture. Search, filters and angle switching use the original catalog metadata. Previews load from the source as you browse. Submitting a job copies the selected references into that job's local inputs so they can be reused from history. CharaDB images support in-app previews and links to the source. [PoseWear catalog and credits](https://github.com/atuizz/posewear#素材来源与许可)
- **下载到本机** is optional for the CC0 historical costume, scene, lighting, prop and furniture sets. Each pack can be used with online materials turned off after the download finishes. An interrupted download can reuse completed files for the same catalog version. [Shisei asset license](https://github.com/wquguru/shisei/blob/6e22358bab73c51eeae0615030635ace199169f8/docs/LICENSING.md)

- The default engine is the authored eight-step Qwen Image 2.1 Turbo. Choose an installed Turbo variant in the model library or select its folder from the app's toolbar.
- **人物 → 创作** opens the prompt composer with its own aspect ratio and size controls. The workbench displays the resulting portrait and offers **重新生成** or **使用此人物**. **服装 → 创作** adds a text description as the active wardrobe input. **选择服饰** and **上传** switch to image references when an image is selected.
- The pose picker opens on **深度图** and also supports sketches. **姿势 → 创作** opens the **姿势工作室** editor. **保存并返回** adds a 3D reference to the current board. **修改** reopens the associated joints and camera. The editor saves the project and an unmarked PNG. A shot using a pose reference automatically uses PoseStudio V3.
- **分两步编辑** is selected by default when the board has a pose. The first shot prepares the person and clothing from the selected images or outfit description. Select **确认并换姿势** to use that preview as the person reference for step two, or **结束在此** to keep the first result. Each step can be regenerated. At step two, **返回服饰** reopens the first preview and **确认成图** adds the selected batch to People Studio history.
- Qwen shots use TAEQI2.1 to decode intermediate and final results when the weights are available. Reference images are encoded with the original VAE. Turn off **首步使用 Tiny VAE 加速** to use the original decoder for the first shot. The model center can install the Tiny VAE independently.
- **18+** starts off, including on upgrade from the prior setting. The workspace remembers a new explicit choice. Every shot uses at most one managed LoRA. Pose shots use PoseStudio V3. Other shots use the pinned f23gg LoRA when 18+ is enabled and the base model when it is off. The UI shows a download prompt when the required adapter is missing. Both adapters use the Turbo INT8 ConvRot installation. [f23gg LoRA files](https://huggingface.co/f23gg/NSFW-LORA-Qwen-Image-2.1/tree/ed1acb15578a4d16d26032e8b8c10ca439843ecf)
- Pose groups can render individually or as a model-generated sheet. Results support comparison, library history, use as the next person image, and native save dialogs. Closing the interface leaves submitted jobs running in the desktop task center.
- **尺寸** defaults to 384×768 with **竖 1:2**. Choose 1.5× for 576×1152, 2× for 768×1536, another aspect ratio, or **自定义** for 32-pixel-aligned width and height. **画幅 → 按参考图** follows the main person image, pose or depth image, or the first reference, in that order. Large Turbo ConvRot requests that exceed the installed memory budget render at a smaller proportional size and export at the selected dimensions. The result displays both sizes when this happens.
- All references in a shot share a total 512×512 pixel budget. The model resizes them proportionally and keeps their original media available in history. Results show the output dimensions and total encoded reference pixels.
- On a compatible ConvRot installation the default Turbo route streams encoder and DiT weights. It uses compact prefix KV in memory while there is headroom and refills one layer at a time from a request-owned temporary file under memory pressure. Ordinary Turbo LoRA and other installations use the component-staged path with the same reference budget.
- The authored schedule is eight steps. Turbo edits with a shared reference budget support the rectangular presets with an active adapter.

The bundled web source is pinned to PoseWear commit `f9f55db356464af87f97b39f5bb57930ed0cd6df`. See the bundled `LICENSE.txt` and `NOTICE.txt` for attribution.

## 姿势工作室 (Pose Studio)

Open **应用 → 姿势工作室**. Select **下载人偶** to install the 36 MiB MakeHuman rig.
The **外观** menu starts at **跟随系统** and supports a saved light or dark override.
The editor can then be used offline. Use **拖摆** to drag limbs, **关节** to select
and rotate a bone, right-drag to orbit and the wheel to zoom. Pose presets,
body sliders and hand shapes are in the editor. **保存姿势** exports a scene JSON
and **打开姿势** accepts it or a static VNCCS pose JSON.

The inspection camera can move independently. In **镜头**, use **自动取景** or
**采用观察视角**, then check **出图预览** before exporting. PNG export supports
three aspects, a long edge up to 2048 pixels and transparent backgrounds.

The **生成** panel uses a separate, optional **下载 V3** action. A complete
Qwen Image 2.1 Turbo INT8 ConvRot installation in the model library is required
for generation. Choose a square, landscape, or portrait aspect and 1×, 1.5×,
or 2× resolution. At 2× the presets are 1024 × 1024, 1536 × 768, and 768 × 1536.
Custom dimensions support 256–2048 pixels per side in multiples of 32, with
up to 1,179,648 pixels total. **自动取景** fits the pose to the selected aspect.
**生成构图** shows the mannequin reference, which is resized proportionally for
large outputs. The selected generation size is saved with the project. PNG
export keeps its own size setting. The host uses the eight-step component-staged
recipe with V3 at strength 1, the original VAE for reference encoding, and
TAEQI2.1 for final decoding when installed. If a selected size exceeds the
device memory budget, the app can generate at a smaller proportional size and
resize to the selected output dimensions. The job shows both dimensions.
An authenticated Web workspace can edit and export. Asset installation from a
browser requires permission to manage the Mac host.

The editor vendors the VNCCS runtime at revision `fffc6ed4be5ee4e221f0cc2bce1dedcc062e0c89`.
The host allows its dedicated Worker graph and verifies the two separately
downloaded resources by SHA-256. Opening the editor does not start a download.

## Package a community app

Build static HTML, CSS and JavaScript with relative paths. Include a root manifest. The `org.turbocider.*` namespace is reserved by the host.

```json
{
  "schemaVersion": 1,
  "sdkVersion": 1,
  "id": "com.example.lookbook",
  "name": "Lookbook",
  "version": "1.0.0",
  "entry": "index.html",
  "permissions": ["media.import", "media.export", "image.generate"],
  "description": "Create portraits with the local Turbo engine."
}
```

From the repository root, build the sample and open it with **安装应用…**.

```bash
python3 tools/mini-apps/pack.py examples/mini-apps/image-sample /tmp/image-sample.tcapp
```

Use an external script file for app code. UTF-8 files have relative ASCII package paths. The host accepts HTML, JavaScript, CSS, JSON, text, supported raster images and WOFF fonts. ZIPs may use stored or deflated entries. The installer validates paths, entry limits, CRC values and expanded size. The package limit is 64 MiB and 1,024 entries. Users confirm a package's identity and permissions on installation or replacement.

The Mac WebView has its own offline runtime and scoped host storage. In a browser, the community package runs in a sandboxed iframe with an opaque origin. The parent forwards SDK messages for the current app and browser session. Use the SDK for host media and generation, and relative URLs for package resources. The built-in People Studio can request material data through a dedicated host service that fetches PoseWear's published catalog and media from approved source URLs. The host verifies catalog fingerprints and parses data without executing the upstream scripts. Install updates from sources you trust because the replacement uses that app's scoped data.

## SDK v1

`window.TurboCider` is injected by the macOS host. The repository includes [TypeScript types](../../examples/mini-apps/turbocider-sdk.d.ts) and a working [sample](../../examples/mini-apps/image-sample/main.js).

| Method | Permission | Result |
| --- | --- | --- |
| `call('handshake')` | Default | App identity, SDK version and structural request limits |
| `call('models.list')` | `image.generate` | Supported engine IDs and whether an installation was selected |
| `call('adapters.list', {engine})` | `adapters.use` | Registered compatible adapter IDs, names and default strengths |
| `media.bundled(path)` | Default | Handle for an image in this package |
| `media.import(blob, name)` | `media.import` | Handle for a user-supplied static image, up to 16 MiB |
| `media.get(id)` | Default | Read an image handle owned by this app |
| `media.save(id)`, `media.saveBlob(blob, name)` | `media.export` | Native save panel. Raw-byte exports are limited to 24 MiB |
| `storage.get(key)`, `storage.set(key, value)` | Default | App-scoped string preferences, up to 512 KiB total |
| `workflow.plan(options)` | `image.generate` | Frozen plan ID, ordered shot summaries, seeds, geometry and native memory estimate |
| `jobs.submit(planID)` | `image.generate` | Persisted job snapshots in plan order |
| `jobs.get(id)`, `jobs.watch(id)`, `jobs.list()` | `image.generate` | Status and published output handles for this app |
| `jobs.cancel(id)`, `jobs.remove(id)` | `image.generate` | Cancel a pending job or remove a terminal record |

Plans accept up to 12 shots. A shot has a prompt and an ordered reference list. An empty list generates an image. A reference is either `{mediaID, role}` or `{shotIndex, role}`. The zero-based `shotIndex` must refer to an earlier shot in the same plan. A dependent shot can start after the parent publishes an output. If the output is unavailable, the host records a failed dependency. Engines have their own request limits. Query the host and preflight before submitting.

A shot can specify `width` and `height` or `matchReferenceAspect: true`. Turbo shots can set `referencePixelBudget` to select shared sizing. The value is a multiple of 1,024 pixels and at most `262144`. The plan freezes the canvas dimensions, residency and reference budget. A completed job reports its actual `referencePixels`.

```js
const tc = window.TurboCider;
const requestID = tc.createRequestID();
const plan = await tc.workflow.plan({
  requestID,
  engine: "qwen-image-2.1-turbo",
  workflow: "com.example.lookbook.edit",
  shots: [{
    prompt: "Keep the person’s facial identity. Apply the clothing and pose.",
    references: [
      { mediaID: person.id, role: "person" },
      { mediaID: outfit.id, role: "garment" },
      { mediaID: pose.id, role: "pose" }
    ]
  }]
});
const [job] = await tc.jobs.submit(plan.id);
for await (const update of tc.jobs.watch(job.id)) {
  render(update);
}
```

A plan ID expires after ten minutes or when the app replaces its current plan. Retry delivery with the same plan ID or reconstruct the same options and request ID. An existing request with the same ID and different options returns `requestConflict`. To create a new job after a failure, use a new request ID. On app restart, query job history for terminal or interrupted status.

The SDK returns an opaque media ID and an app-scoped preview URL. Use that ID to feed a published output into another plan owned by the app. Native paths, arbitrary network access and process controls are outside the SDK.

## Test

```bash
make test-mini-apps
make test-pose-studio
make test-pose-studio-ui
```

The test runs the real WebKit host, official gallery and sample package, along with scope and permission checks. Set `TURBOCIDER_TEST_LIVE_PEOPLE_MATERIALS=1` to verify the 12 published catalog collections and load previews from the current upstream sources. Add `TURBOCIDER_TEST_LIVE_PEOPLE_PACK=1` to also download the public props pack into a temporary test directory and reopen it offline. To include native generation, set `TURBOCIDER_MINI_APP_TEST_MODEL` to a complete Turbo installation and `TURBOCIDER_MINI_APP_TEST_GPU=1`. Add `TURBOCIDER_MINI_APP_TEST_STAGED=1` for the dependent two-stage workflow or `TURBOCIDER_MINI_APP_TEST_PORTRAIT=1` for the four-reference 384×768 workflow.

For Pose Studio, supply `TURBOCIDER_POSE_STUDIO_TEST_RIG` for real mannequin
coverage. The Chromium test accepts `TURBOCIDER_PLAYWRIGHT` and
`TURBOCIDER_TEST_CHROME` to use existing local tools. The WebKit integration
test accepts `TURBOCIDER_POSE_STUDIO_LIVE_ASSETS=1` to use the pinned downloads
in a temporary library. For the real inference test also set
`TURBOCIDER_POSE_STUDIO_TEST_MODEL` to the complete INT8 installation. An
existing V3 fixture can be supplied with `TURBOCIDER_POSE_STUDIO_TEST_ADAPTER`
instead of enabling live downloads.
Supply `TURBOCIDER_POSE_STUDIO_TEST_ADULT_ADAPTER` to test an existing f23gg
fixture. Live downloads also cover the People Studio character and two-stage
3D workflow when a real Turbo installation is supplied.
