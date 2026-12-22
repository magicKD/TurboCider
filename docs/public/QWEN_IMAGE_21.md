# Qwen-Image-2.1 in TurboCider

TurboCider runs Comfy-Org/Qwen-Image-2.1 natively through C++/MLX/Metal. Python
is used only for offline validators and development diagnostics; inference is
performed by the native runtime.

Current research recipes are indexed in [fastest measured configurations](../benchmark/CURRENT_FASTEST_CONFIGS.md),
with [integration and regression results](../status/runtime-ane-integration-2026-10-19.md).
The October 19 runtime comparisons below are limited local observations: external
inference CPU load failed the clean-performance gate. Their raw timing ratios
are not certified speedups or a reason to change the GPU default.

## Supported App/CLI paths

- Text-to-image and image editing with the BF16 Comfy checkpoint.
- RGBA generation, transparent subject extraction, and transparent-layer edits.
- One to ten ordered image references. References are encoded as visual
  conditions; a separate black/white mask is an additional visual reference,
  not hard pixel-preserving inpainting.
- Ellipse/brush annotation references, prefix KV caching, staged or resident
  GPU execution, and native App job persistence/reuse.
- Experimental PE-T2I and explicitly opt-in PE-I2I FP32 visual conditioning.

The App exposes Qwen-specific examples, ten-reference import limits, RGBA
handling, mask/annotation authoring, and the PE-I2I warning. Use the GPU route
for normal operation. The experimental GPU+ANE route requires an explicit
manifest and approximation opt-in; it is not hardware-placement or image-quality
proof.

## INT8 ConvRot streaming and weight-cache budget

The App supports the original ModelScope Turbo INT8 ConvRot DiT with
`qwen3vl_8b_int8_convrot.safetensors`. Use its authored eight-step schedule and
select Tiny VAE for final decoding to generate up to 1024×1024. Canvas dimensions
are multiples of 32. The desktop controls offer up to 512×512 with the original
final decoder. In **高级参数**, choose
**模型驻留 → 流式加载**, then **权重缓存预算**. Choices are minimum residency
(the default), 1/2/4/6/8 GiB, or a custom 1024–16384 MiB budget. The choice is
saved with the draft and restored when reusing a task.

The budget covers phase-local fixed weights, retained raw DiT layers and two
refill buffers. It excludes activations, Tiny VAE previews, the final VAE,
allocator overhead, other processes and the OS file cache. It is an upper bound,
not a reservation or a whole-App memory limit. The engine retains as many whole
DiT layers as fit, while preserving physical headroom (4 GiB system reserve and
an additional 2 GiB work allowance when choosing extra cached layers).
Only half of the remaining observed headroom is available to optional cached
weights, to leave room for competing apps and uncertain file-cache reclamation.
Task details show the chosen budget, actual retained layer count, admitted
weight-capacity upper bound, and
whether available memory reduced that count. At least two DiT layers continue
to use the refill buffers; all phase weights are released before final decoding.
If memory pressure rises during sampling, optional cached weights can be
released between completed steps. The original fixed weights and two refill
buffers stay allocated, so remaining steps stream without restarting the
sampler. Task details report this eviction. Persistent system pressure can
still stop generation; the budget does not override physical-memory guards.
Transient pressure after a completed release can wait up to fifteen seconds for
recovery before admission is refused; cancellation remains available.

Caching avoids rereading retained DiT layers on each sampling step. The encoder
runs once and continues streaming with sparse token embedding reads. The cache
retains original values: it does not skip denoise steps, change the schedule, or
change activation precision. M5 and later use GPU Metal TensorOps W8A8 when
available on macOS 26.4 or later; earlier chips retain floating activations.
Larger budgets can improve speed, with diminishing returns and dependence on
memory pressure and storage/file-cache behavior. Measure on your own workload.

For legacy JSON/C API requests set `qwen21_stream_weight_budget_bytes` at the
root; schema v2 uses `execution.qwen21_stream_weight_budget_bytes`. Omit it or
use zero for minimum residency; positive values require Qwen streamed residency
and 1–16 GiB. For example, 2 GiB is `2147483648` bytes. These options belong to
the GPU ConvRot streaming recipe; the private Runtime ANE composition is not
enabled with retained-layer budgets. This exact weight cache is separate from
the approximate DiT computation cache described below.

### Reference editing with Turbo INT8 installations

People Studio uses a shared 262,144-pixel reference budget for the authored
eight-step Turbo schedule. The resized references fit the 32-pixel grid and
preserve each source's aspect as closely as the grid allows. The reference
budget is independent of the output canvas. People Studio defaults to 384×768
and offers up to 768×1536 for that aspect ratio.

Set `qwen21_reference_pixel_budget` in schema v1 or under `parameters` in
schema v2. Use an explicit Turbo variant with `allow_approximation: true`.
Use `residency: "component_staged"` with ordinary GPU inference-time LoRA.
This route supports up to 1,179,648 canvas pixels with the shared reference budget,
subject to the installed-memory preflight. `residency: "streamed"` uses the
ConvRot GPU layer stream with a general 393,216-pixel canvas limit. Its exact BF16
prefix KV stays compact and request-local. At a layer boundary, memory
pressure can move the bank to an unnamed temporary file. Steady denoise then
reads one layer at a time. For profiling, set
`TURBOCIDER_QWEN21_STREAM_PREFIX_KV` to `auto`, `memory` or `disk`. Results
report actual reference pixels, KV mode, bytes and layer reads. Legacy sizing
remains available through `qwen21_reference_size`.

In the desktop editor, choose **流式加载** to use the shared reference pixel
budget with a ConvRot installation. Choose **分阶段释放** to keep that budget
for larger canvases or other LoRAs. **常驻** uses the standard reference scale by
default. LAN Web honors an explicit loading mode. Its Turbo edit default uses
streamed weights when the installation, canvas and adapter qualify.

On Apple M5 with 16 GiB and macOS 26.4 or later, the desktop editor also
supports **1024×1024** streamed edits with one to three references. Use
the Turbo INT8 ConvRot transformer and encoder, eight GPU steps, minimum
weight residency, Tiny VAE final decoding and preview off. For
this square canvas the editor resolves a staged draft to streaming at
submission time. It keeps a smaller shared budget if supplied, otherwise
it shares 262,144 pixels across all references. Fine input details may be
lost. Output stays at 1024×1024. The draft keeps its saved settings.

For **one reference**, the editor accepts one supported People Studio
rank-32 transformer LoRA, including VNCCS PoseStudio V3. Use the automatic
or inference-time strategy. The engine verifies the opened adapter's SHA-256
and all six projections in each of the 32 blocks. Stacked adapters, other
LoRA files and GPU+ANE requests do not select this GPU optimization.

With one reference, this 1024×1024 route shares the input
transform and activation quantization across Q, K and V. A Metal pass
normalizes Q and K, applies RoPE and packs the reference prefix with K/V.
It preserves the BF16 rounding of MLX RMSNorm before and after the learned
weight and the separate FP32 products in RoPE. The last prefill block only
computes attention and feed-forward outputs for the target image.

The LoRA uses the original unrotated activations. The Metal A projection
reads BF16 operands directly and accumulates in FP32. It follows the original
512-row MLX reduction order, with two partial products for the feed-forward
gate/up projection and three for the output projection. The fused B kernel
applies the adapter strength in FP32 before adding the base and rounding to
BF16. When the original prefill has a one-row tail, that step retains its
original matrix-vector calculation. Decoding still uses the fast path.

The feed-forward network runs in batches of 2,048 rows. MLX can reuse
up to 512 MiB of temporary buffers during denoising, subject to the
request's cache limit. The runtime keeps compact prefix K/V in memory when
the device has enough headroom and can move them to a temporary file
between steps if memory pressure rises. The two weight refill slots,
eight-step schedule, reference budget and VAE settings are unchanged.
The packaged app runs these edits on the GPU. A separate
[private ANE diagnostic](../experiments/qwen21-convrot/2026-12-22-m5-1024-edit-ane.md)
can split the 4,096 target tokens of a single-reference edit without LoRA
into decode tiles. In the paired test it was slower on average and changed
some pixels. The 512×512 generation diagnostic still uses 1,024 tokens.

Set `TURBOCIDER_QWEN21_STREAM_EDIT_FAST=0` before starting the runtime
to restore separate rotations, 512-row batches, file-backed prefix K/V
and the 32 MiB cache cap.
The LoRA optimization requires MLX's default NAX/TF32 path on Apple M5.
Setting `TURBOCIDER_QWEN21_CONVROT_LORA_FUSED_B=0` also restores the
original streamed adapter calculation. Both switches retain the adapter.
See the [M5 GPU measurements](../experiments/qwen21-convrot/2026-12-22-m5-1024-edit-gpu.md)
for the tested workloads, output comparisons and timing limits.

For these edits and matching 1024×1024 People Studio requests with verified
adapters, the runtime precomputes the eight BF16 timestep conditions and
releases 194 MiB of projection weights before denoising. Initial memory
admission is unchanged. Set `TURBOCIDER_QWEN21_STREAM_TIMESTEP_CACHE=0`
before starting the runtime to disable this cache.

The ordinary non-streamed GPU route uses the authored eight-step schedule
and accepts up to ten ordered reference images at the request layer. An
installation-specific preflight checks the actual weights and available
physical-memory budget. The native editor defaults ConvRot editing to
`component_staged` and restores the saved loading mode with the draft or job.
With staged loading, the encoder weights are released before DiT preparation.
DiT weights are released before final VAE decoding.
The streamed weight-cache setting applies to streamed generation and editing.

On M5 Pro with MLX's default NAX/TF32 settings, full rank-32 LoRA corrections
for eligible wide ConvRot `gate_up` projections use the fused B Metal kernel by
default. The kernel keeps the original rank, scale, and BF16 output rounding
order. Set `TURBOCIDER_QWEN21_CONVROT_LORA_FUSED_B=0` before starting the
runtime to use the original separate projection and addition for this path.

Memory admission uses the actual selected checkpoint file sizes and overlapping
phases, retaining the canvas/reference allowances and 4 GiB system reserve.
It does not charge staged INT8 editing for all three components being resident
together or use the generic BF16 component estimate. Large output canvases and
larger BF16 companion weights can still exceed the available memory. The
24 GiB dual-INT8 installation completed a 512×512 output with three ordered
references at standard 1024 reference encoding. Its preflight rejects four
references at the same settings. Use
`turbocider plan-installation MODEL_DIRECTORY REQUEST.json` before generation.

On November 11, 2026, the M5 Pro / 24 GB desktop route completed full 512×512,
eight-step edits from the original failing JPEG and an RGBA PNG, using standard
1024 reference encoding. App import, draft restoration, history reuse, PNG
publication and preservation of the original source bytes were checked.
Reference orientation, proportional sizing, alpha and restoration also have CPU
tests. This is functional validation of these inputs, not a guarantee of every
edit instruction or arbitrary file/format support. See the
[portable validation record](../experiments/m5/qwen21-turbo-edit-2026-11-11.json).

## Turbo checkpoint (native research support)

The original `qwen_image_2.1_turbo_bf16.safetensors` can now be installed in a
separate model root, retaining its original filename and sharing the existing
encoder/VAE/processor read-only. Use model `qwen-image-2.1`, variant
`qwen-image-2.1-turbo`, and exactly **8 steps**. The runtime uses the checkpoint
author's fixed CFG1 sigma schedule, not a shortened base or Viggle schedule.
An explicit variant/source mismatch is rejected. Ordinary base selection and
App defaults are unchanged. Ordinary inference-time Transformer adapters can
use the Turbo GPU route. Temporal cache and specialized ANE routes retain
their own admission rules.

`tools/models/download_qwen21_modelscope.py` downloads the pinned ModelScope
asset directly, verifies its complete SHA-256, and can create a fresh variant
root with `--variant-root`. The complete-request profiler is
`tools/profiling/qwen_base/expanded_collect.py`. Preliminary matched Turbo512
generation/editing and fixed-model variable-size experiments are recorded in
the [ongoing runtime study](../status/qwen-turbo-runtime-ane-2026-10-19.md).
W8 ANE is approximate; supported execution does not mean broad image quality
or stable performance qualification. Explicit runtime-prefix reuse is needed
for the measured repeated-edit candidate; normal GPU defaults remain intact.
Size-specific fixed-program Turbo measurements now include 768×512 (about
1.24–1.25×) and 1024×1024 (about 1.10×), with independent hot compile/load
checks. Selection is currently before owner initialization, not an implemented
multi-procedure or prewarmed size pool. These are approximate, limited samples.

Real r128 LoRA hybrid tests did not establish a robust gain over the strong
GPU path; repeated editing was slower. Keep GPU as the normal LoRA route.
The default-off `TURBOCIDER_QWEN21_RUNTIME_BASE_LORA=1` research domain preserves
the ordinary base20–40 Euler schedule under narrowly admitted resident512
BF16 runtime requests. Its synthetic rank2 smoke is not trained-adapter quality
or speed qualification. See the [LoRA and model-expansion analysis](../status/runtime-ane-lora-and-model-expansion-2026-10-19.md).

The original base INT8 ConvRot checkpoint also has a separately tested Private
runtime path: Comfy H256 rotation precedes A8 quantization, and the checkpoint's
already-rotated W8 codes are used directly. One fixed program serves all blocks;
the matched base40/512² study measured about 1.36×, with zero observed hot
compile/load calls. This is approximate (including visible local shape changes),
not a lossless path or a default change. See the ongoing study for source pins,
full-request controls, quality evidence and the bounded metadata-staging fix.

## Fixed runtime ANE base-40 research path

The base-only profiler now has an explicitly opt-in Private QKV+FFN route for
resident 512×512, original BF16 checkpoints and forty actual steps. One fixed
runtime-weight FFN graph and one fixed 512-row QKV graph serve all 32 layers;
long reference prefill uses the same FFN chunks and ordinary GPU QKV. This is
not a per-layer compiled checkpoint bank. Measured hot Private compile/load
counts were zero, including generation→one/two-reference→generation transitions.

Use `tools/profiling/qwen_base/collect.py --route runtime --channels 6144
--private-qkv`; editing may also use `--runtime-prefix-snapshot`. The default-off
native switch is `TURBOCIDER_QWEN21_PRIVATE_QKV=1`. It requires explicit
approximation and the narrowly admitted healthy runtime recipe. The initial
joint study did not combine LoRA, students, prefetch or temporal cache. W8/A8 representation is
not physical INT8-placement proof or lossless image parity. The App and normal
GPU defaults are unchanged. See the [measured joint experiment](../status/qwen-base512-joint-qkv-ffn-2026-10-18.md)
and [profiling project](../../tools/profiling/qwen_base/README.md) for complete
commands, independent controls, traces and quality limits.

The newer `qwen-base-fixed-program-v1` research build also supports
`collect.py --fixed-program` / `TURBOCIDER_PRIVATE_ANE_FIXED_PROGRAM=1`.
It forbids FFN Program replacement on numerical overflow, computes the complete
FFN on GPU and retains the failed state across same-configuration requests.
QKV is stopped with a failed FFN, and failed arithmetic cannot publish a new
runtime prefix bank. This optional policy does not change normal output math;
it is not an opaque-driver or physical INT8 guarantee. See the
[fixed-program failure and full-request study](../status/qwen-base512-fixed-program-2026-10-18.md).

The earlier projection research source was built as `qwen-base-ffn-projection-v1` (658
inputs), preserving the default emitter fingerprints. The opt-in profiler can
also select `--ffn-projection k4096|single` with fixed-program enabled. These
larger FFN reductions have not improved the measured complete-block or full
generation/editing requests and are not enabled by default. See the
[FFN projection study](../status/qwen-base512-ffn-projection-2026-10-18.md).

The later mixed-projection source matched `qwen-base-ffn-mixed-projection-v2`: the same input
count with a different bound runtime identity. It additionally separates
`up-single` and `down-single`. Both were slower in matched complete-block
screens; no new complete-image speed claim or default change is made. See the
[isolated gate/up and down study](../status/qwen-base512-ffn-mixed-projection-2026-10-18.md).

The activation research source matched `qwen-base-ffn-activation-v3` (659 inputs).
With fixed-program enabled, the opt-in profiler can select
`--ffn-activation sigmoid-complement`. The rewrite preserves the fixed runtime
weight/IO shapes while avoiding a numerically rejected direct SiLU expression.
Matched full requests showed a further small speed gain, but output geometry
can change; default Exp, App behavior and approximation requirements remain
unchanged. See the [activation study](../status/qwen-base512-ffn-activation-2026-10-18.md)
for current timings, real overflow/fallback checks, variable references and
quality limits. This is not physical INT8 or lossless-image proof.

The current base-only research source matches `qwen-base-gpu-dual-v1` (661
inputs). Its default-off `--gpu-dual-swiglu` experiments with the GPU FFN
complement while retaining the two fixed, cross-layer ANE programs and the
single-bank QKV lookahead baseline. Full forty-step generation/editing,
changed prompts and one/two-reference transitions were audited, with zero
observed hot Private compile/load calls. Incremental full RGBA matched the
controls, but measured gains were too small to qualify a stable speedup or
default adoption. See the [full-request study](../status/qwen-base512-gpu-dual-runtime-2026-10-19.md).

## Base-schedule LoRA and optional DiT cache

The App's right settings column exposes **DiT cache** for 512×512, 20–40-step
GPU generation and 1–3-reference editing with standard 1024px or explicitly
approximate 512px reference processing and prompt enhancement off. Output
canvas size and reference encoding size are separate settings. It defaults to
**Off**. The named choices are
`off`, `conservative`, `balanced` and `fast`; the selected value is recorded in
the draft, submitted request and result. Unsupported combinations show a reason
instead of silently changing the sampling steps. Viggle's six-step student is
outside this cache's supported range.

For schema v1, set `qwen21_dit_cache` at the top level; for schema v2 put it
under `execution`. Any enabled mode also requires `allow_approximation: true`.
This reuses the aggregate residual of the middle 24 transformer blocks within
one sampling request. The first eight blocks always run, the first eight steps
warm the cache, and the last step always computes all blocks. It can change
texture, color and local details. Results report the actual cached-step and
saved-block counts in `qwen21_dbcache`; selecting a mode alone does not prove
that it saved work.

An additional CLI/C-API-only composition candidate accepts `conservative`
together with explicit `execution: "gpu_ane"`, `qwen21_w8a8: true`, and an
existing source-verified 6144-channel frozen manifest. It is restricted to
resident 512×512, **40-step base requests**, original BF16 components, no LoRA,
no encoder ANE, and standard 1024px reference processing. Full-reference edits
still require `TURBOCIDER_QWEN21_FULL_REF_W8A8_DIAGNOSTIC=1`; this does not
remove that independent experimental gate. `balanced`/`fast` and the App's
DiT-cache control remain GPU-only. Default cache stays Off. This combines two
approximations: review against full GPU, not only against an already-quantized
ANE output. See the [composition experiment](../status/qwen512-cache-hybrid-2026-10-17.md).

Ordinary transformer LoRAs follow the selected checkpoint schedule on the
512×512 GPU route. Base uses 20–40 steps and Turbo uses eight. The standard
1024 reference-encoding route accepts up to eight distinct adapters and up to
ten ordered inputs, subject to the installed memory check. Runtime matrices
remain separate and have adjustable strength. Base DiT cache keeps its
single-adapter and three-reference constraints. A known Viggle
v0.2.1 filename still requires its pinned contents and normally six-step settings; it
cannot silently become an ordinary adapter. Unknown adapter quality and training
settings cannot be established from tensor compatibility alone.

A separate, default-off research sampler uses the author's optional five nodes
with the same pinned r128 adapter. Set `TURBOCIDER_QWEN21_STUDENT_FIVE_STEP=1`
and `steps: 5` only for explicit approximate, resident512 ordinary GPU/MLX
generation or 1–3 ref512 edits, strength1/inference-time. This is fewer model
evaluations and a different quality tier, not equivalent six-step acceleration.
It excludes r256, ANE/native/staged routes, DiT/temporal FFN cache and other
approximation pilots; existing six-step guards remain unchanged. Explicit prefix
snapshots may be used, but a sampler change invalidates the single retained bank.
Plans/results label the actual five-step recipe. Local hot requests were about
15–16% shorter in a small competing-load window, with visible image/layout
differences; App/defaults are unchanged. See the
[five-step experiment](../status/qwen512-five-step-2026-10-18.md).

`TURBOCIDER_QWEN21_TOKENIZER_REUSE=1` is a separate, default-off CPU-only
processor cache for original-BF16 resident512 ordinary GPU generation and
1–3 ref512/ref1024 edits. It does not enable encoder fusion, retain model
weights, or change tokenization/model arithmetic. It saves reconstruction
on fresh prompts within the same Session; a full conditioning hit already
skips that work. Processor content/generation validation remains active,
with one owner and a 16MiB source-size limit (not a host RAM cap). The local
six-step study observed roughly 0.10–0.16s less encoder-stage time and exact
matched RGBA, but competing load prevented formal performance qualification.
See the [CPU cache study](../status/qwen512-tokenizer-reuse-2026-10-18.md).

DiT cache is separate from cross-request editing prefix reuse. The latter retains
a bounded completed K/V bank for identical instructions and ordered reference
contents, including new seeds, on qualified GPU edits. It is memory-only and
cleared by unload. By default DiT cache bypasses that prefix snapshot.
An experimental composition can be explicitly enabled with
`TURBOCIDER_QWEN21_PREFIX_SNAPSHOT=1` for **base GPU, resident, conservative
cache, 512×512, 20–40-step edits with 1–3 standard1024 references**, without
LoRA, prompt enhancement, encoder ANE, streaming or a memory-budget override.
The same explicit snapshot can compose with the source-verified frozen
6144-channel W8A8 conservative route at exactly **40 steps**. Full-reference
ANE edits still require the independent
`TURBOCIDER_QWEN21_FULL_REF_W8A8_DIAGNOSTIC=1` opt-in; runtime-weight and
LoRA hybrid routes remain excluded. Step zero stays full GPU even on a
snapshot hit, and only subsequent FFNs use the frozen partition.
It retains only immutable conditioning K/V; temporal residuals start fresh
for every request, including new seeds. No default or App control is changed.
The current one-reference/40-step experiment observed identical RGBA with
about 12% less repeated-edit time; first-time instructions still pay full
prefill and competing load prevented formal performance qualification.
See the [composition record](../status/qwen512-prefix-cache-2026-10-17.md).
The [frozen-composition follow-up](../status/qwen512-frozen-prefix-cache-2026-10-17.md)
keeps the whole-GPU quality comparison separate from incremental snapshot parity.
For pinned Viggle v0.2.1 six-step GPU edits, the explicit snapshot also supports
resident 512×512 requests with standard1024 or diagnostic512 references and the
existing joint BF16 A/B/F32-rank recipe. Use strength 1 and explicit
`lora_strategy: "inference_time"`; the native loader still checks the released
adapter SHA. Temporal FFN reuse, DiT cache, ANE, arbitrary adapters and manual
arithmetic combinations remain excluded. Ref512/r256 still needs its independent
`TURBOCIDER_QWEN21_LORA_REF512_DIAGNOSTIC=1` opt-in. This is not a new default
or a teacher40-equivalent model. See the
[six-step student study](../status/qwen512-student-prefix-2026-10-17.md).
The published v0.2.1 r128 file has also been locally hash-verified and measured
with the same six-step GPU/joint recipe. Its observed rank-selection gain was
only about 3–4%, and its output is not identical to r256; the smaller file is
not a guarantee of a better model or a twofold runtime gain. See the
[bracketed r128/r256 study](../status/qwen512-r128-student-2026-10-17.md).
Cross-request retention of full compiled block graphs was tested and retired:
the matched request gain was below 1% with additional retained memory. Existing
immutable prefix snapshots remain available; see the
[negative graph-retention study](../status/qwen512-student-graph-negative-2026-10-18.md).
A separate default-off bounded asynchronous two-step experiment preserved the
tested raw latents and RGBA, but observed only about 0.63% generation and 0.06%
prefix-hit editing reductions in unqualified five-step pilots. It is not a new
recommended acceleration path and does not change App/defaults. See the
[bounded scheduling result](../status/qwen512-async-step-pair-2026-10-18.md).
Benchmark gains must not be multiplied together. See the
[editing startup investigation](../status/2026-09-30-qwen21-edit-startup.md).

Start with **Balanced** for a speed/detail tradeoff, **Conservative** when local
detail matters more, and **Fast** for previews. Keep **Off** for full-step sampling.
The local qualification covers 512×512 generation and single-reference editing:
Base at 25/40 steps, and the supplied rank-16 ordinary LoRA at 25 steps and
strength 1.0. This is a tested strength, not an adapter-author recommendation.
Other prompts, adapters and reference counts can behave differently. See the
[DiT-cache measurements and correctness report](../status/2026-09-30-qwen21-dit-cache.md)
for timing controls, image metrics and the repeated-edit caveat.

## Viggle v0.2.1 r128 / r256: six-step GPU student (research/evaluation only)

The public GPU route also accepts the official **v0.2.1 six-step r128**
adapter, with the same schedule, strength 1 and 227 projection bindings.
Its SHA-256 is
`bafb91d0047df3f9b8a5a850b0c967f051164314d8aad778dfa34d9c24ec345b`.
The runtime checks the filename and its corresponding digest; renaming a
different adapter does not qualify it. The two ranks remain different
adapters, so the historical r256 timings below do not establish r128 speed
or quality. See the [upstream adapter card](https://huggingface.co/Viggle/Qwen-Image-2.1-viggle-turbo).
The [2026-09-30 GPU and App verification](../status/dev-verify-qwen21-gpu-uiux-2026-09-30.md)
records the r128 generation/editing matrix, lifecycle checks, quality limits
and the LoRA-only workflow for subsequent iterations.

For an existing Comfy installation, keep its three BF16 files in
`diffusion_models/`, `text_encoders/` and `vae/`. The native encoder also
needs `processor/tokenizer.json` from Qwen/Qwen-Image-2.1; this small
tokenizer configuration is separate from the weights. A directory containing
only the three checkpoints is incomplete. No second set of model weights is
needed. In the App, add the supported adapter and apply **512×512 / 6-step
GPU preset**. It preserves the prompt and references, selects strength 1 and
inference-time LoRA, and explicitly marks the distilled sampling approximate.
Disabling or removing the adapter excludes it from the next request; reset
the base model to 40 steps for a meaningful quality comparison.

The optional `Viggle/Qwen-Image-2.1-viggle-turbo` **v0.2.1 6-step r256**
adapter can run on the existing BF16 Qwen-Image-2.1 checkpoint for text-to-image
and 1–3-reference editing. Download the specifically named LoRA into
`models/Viggle-Qwen-Image-2.1-viggle-turbo/` (for example through the Hugging
Face CLI or a trusted mirror); the runtime verifies SHA-256
`2a0148f5c73abbed5f97da5ea356e439318aadb281d01fce4af39cdf43728803`
before binding all 227 projections. The locally tested file came from revision
`bb26a0f38e5fe6c124aaccc9187a87eed5d9ed13`. Download and read the model's
`LICENSE` and `NOTICE`: it is **non-commercial research/evaluation only**.

The adapter remains separate at inference time (`W x + B A x`); do **not**
premerge into the BF16 checkpoint, because BF16 rounding loses parts of the
distilled update. The native sampler uses the shipped raw six nodes
`[1, .9375, .875, .75, .5, .25]`, Qwen21's resolution-dependent shift, a zero
endpoint, and no base-model terminal stretch. Use scale 1, six steps, explicit
`allow_approximation: true`, 512×512, `execution: "gpu"`, and the default 1024px
reference encoding for edits. GPU+ANE W8A8 is rejected by default. The explicit
`lora_fused` route now computes the complete runtime adapter using a reusable,
base-only Core ML graph; it does not merge LoRA weights and has not established
a stable whole-request advantage over GPU. See the
[current routes and portable CLI examples](../status/runtime-lora-acceleration-2026-09-28.md).
The older `lora_suffix` experiment omits ANE-prefix LoRA; its faster results
are not complete-LoRA speedups.
FFN step reuse remains unsupported with this adapter. The previous BF16 GPU path
remains available without `loras`.

For faster **r128 GPU editing**, the request may explicitly select
`qwen21_reference_size: 512` without setting a diagnostic environment variable.
This requires a 512×512 output, 1–3 ordered references, six steps, strength 1,
`hybrid_mlp_mode: "auto"`, inference-time LoRA, prompt enhancement and DiT cache
off, and `allow_approximation: true`. The r128 filename is recognized during
planning; its pinned SHA-256 is still checked before binding. This request
opt-in does not widen r256 or GPU+ANE routes. Their existing full-size or
explicitly gated diagnostic rules remain in force. Ordinary runtime LoRA has
its own 20–40-step GPU editing route described below.

The default is still **1024**. Reference size is an approximate squared-pixel
area: aspect ratio is preserved and dimensions are aligned to 32 pixels, so a
non-square reference is not forced into a 512×512 square. Reducing it can lose
small details and change the edited image. It changes reference encoding,
not output resolution. Base-model editing already supports explicit 256/512
reference resizing with approximation enabled. Ordinary runtime LoRA also
supports 512px reference encoding for explicitly approximate 512×512 GPU
editing, 20–40 steps and 1–3 references. It uses one Transformer adapter with
finite strength in −8…8. The App's 512 shortcut supports base or ordinary LoRA
with DiT cache off or a named preset; Viggle r128 retains its six-step route
with DiT cache off. The former mutual exclusion between 512px reference
encoding and DiT cache was a conservative admission rule, not a residual-cache
shape requirement. Combining these approximations can affect detail; previous
1024-reference timing/quality measurements do not qualify the combined route.

In schema v1, add the field at the top level. In schema v2 use
`"parameters": {"qwen21_reference_size": 512}`; keep `allow_approximation`
under `execution`. `models` discovery reports the field locations and limits
in `reference_encoding`. Run `plan` to validate the complete request. Plans
and results report `qwen21_reference_size` and the
`qwen21_reference_resize_512` approximation; qualified r128 requests also
report `qwen21_viggle_r128_reference_resize_512`. Cross-request prefix snapshot
reuse currently requires 1024-reference processing and is bypassed at 512;
the conditioning cache still distinguishes the two sizes.

```json
{
  "model": "qwen-image-2.1", "operation": "image.generate",
  "prompt": "A red fox in falling snow beside pine trees",
  "output": "results/fox.png", "width": 512, "height": 512,
  "steps": 6, "seed": 42, "frames": 1, "audio": false,
  "execution": "gpu", "allow_approximation": true,
  "lora_strategy": "inference_time",
  "loras": [{"path": "models/Viggle-Qwen-Image-2.1-viggle-turbo/Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r256.safetensors",
             "role": "transformer", "strength": 1.0}]
}
```

For editing, change `operation` to `image.edit` and add 1–3 ordered
`inputs` with `{"kind":"image","role":"reference","path":"..."}`. Run
`build/native/turbocider plan request.json` and then
`build/native/turbocider generate models/Comfy-Org-Qwen-Image-2.1 request.json`.
On one 512² fox prompt/seed, two prepared, prompt-cached resident requests
took **8.187/8.229 s** with the adapter versus **43.180/43.157 s** with the
40-step base GPU model (**5.26×** median request-wall speedup); matched
six-step base GPU was **7.073/7.049 s**, so the runtime LoRA makes each step
costlier, while reducing the number of steps. This is a *distilled model with
a different schedule and result*, not lossless acceleration. The fox stays
recognizable; its pose, face and snow differ. Single-, two- and three-reference
examples all exported; the one-reference matte-red request stayed glossy,
and the three-reference dragon sticker was redrawn as a head close-up. These
are qualitative samples, not a general edit-fidelity pass. Full timing and
quality notes: [Viggle validation](../status/qwen21-viggle-v021-r256-2026-09-26.md).

For a separate, explicitly approximate GPU kernel option *on this adapter*,
set `TURBOCIDER_QWEN21_METAL_QK_NORM_ROPE=1` when running the CLI. On two
matched prepared resident repetitions, fused Q/K was about **1.024×** faster
for both text-to-image (8.033/7.996 s) and two-full-size-reference editing
(21.471/21.385 s) relative to the same adapter without the kernel; all input
tensors matched. Output RGB correlation was 0.99908 (fox) and 0.99643 (two
references), but pixels changed. This is a limited opt-in, not a new default
or a substitute for user review of material/detail preservation.

For the fastest **tested** Viggle GPU diagnostic, combine that switch with
`TURBOCIDER_QWEN21_VIGGLE_LORA_FP16=1`. It computes only the runtime LoRA's
rank-sized matmuls in FP16 and still adds their result in FP32; the BF16 base
weights remain unchanged. The two switches together measured **7.882/7.858
s** on text-to-image and **20.988/21.044 s** on two-reference editing, about
**1.043×/1.044×** against the plain six-step adapter. Exact dumped inputs
matched; RGB correlations were 0.99965/0.99885. The one-/three-reference
samples had one prepared run each: **14.147 s** (1.039×) and **28.695 s**
(1.049×), with the same visible matte/sticker limitations. These are not
general quality qualifications. Leave both switches off when detail fidelity
matters more than a few percent speed.

For a separate **GPU-only** short-step experiment, set
`TURBOCIDER_QWEN21_GPU_REUSE_FINAL_FFN=1` and explicitly request
`execution: "gpu"`, `allow_approximation: true`, 512×512 and at least 3 steps.
The final denoise step reuses the previous step's 32 FFN outputs while still
running current-step attention and modulation; 1–3-reference edits additionally
require `qwen21_reference_size: 256`. It is disabled by default and cannot be
combined with the GPU+ANE path. On one matched 5-step text-to-image and
1/2/3-reference workload, prepared warm-request speedups were approximately
**1.126× / 1.125× / 1.112× / 1.107×**; two matched 40-step cases were only
about **1.01–1.02×**. Images were close in these samples, not broadly
quality-qualified. See the [GPU FFN cache report](../status/qwen21-gpu-final-ffn-cache-2026-09-26.md).
For the fastest **tested 512², 5-step GPU-only diagnostic combination** on
this M4 Max, also set `TURBOCIDER_QWEN21_METAL_QK_ROPE=1` when invoking the
CLI. Both environment flags must be explicitly set; the request still needs
`execution: "gpu"` and `allow_approximation: true` (and 256px references for
editing). Prepared warm-request speedups against matching default GPU were
**1.145×** for text-to-image and **1.139× / 1.136× / 1.126×** for 1/2/3
reference edits. The same combined flags yielded only **1.033×** on tested
40-step text-to-image and two-reference edits. These are single-machine,
limited-prompt diagnostics, not a quality-qualified default or cold-start
speed guarantee; both flags work through the normal CLI `generate` command.

There is also an opt-in **GPU-only fused Q/K RMSNorm+RoPE Metal kernel**:
`TURBOCIDER_QWEN21_METAL_QK_NORM_ROPE=1`. It requires a 512×512 GPU request
with `allow_approximation: true` and cannot be combined with
`TURBOCIDER_QWEN21_METAL_QK_ROPE=1`. Against plain GPU, two-run warm-Session
request speedups were about **1.02×** on the tested 5-step text-to-image and
1/2/3-reference edits, and **1.019×** on the tested 40-step two-reference edit.
The final image is visually similar but not bit-identical. When combined with
final-step FFN reuse, it was only about **0.3–0.4%** faster than the previous
paired-RoPE plus FFN-reuse combination on matched samples; this is too small
to recommend it as the fastest option. Defaults and the existing W8A8
GPU/ANE route remain unchanged. See the
[fused GPU kernel ablation](../status/qwen21-gpu-fused-qk-norm-rope-2026-09-26.md)
for paired inputs, image differences and the mixed-route comparison.

For a separate **speed-first, approximate 5-step GPU-only experiment** on
512×512, keep the paired-RoPE and final-FFN-reuse flags above and additionally
set `TURBOCIDER_QWEN21_GPU_REUSE_PENULTIMATE_EVEN_FFN=1`. The request must
still opt into `allow_approximation: true`; 1–3-reference edits require 256px
references. This reuses even-numbered FFN layers on the penultimate step and
all layers on the final step; it is not a kernel-equivalent computation. One
matched two-run resident test measured approximately **1.226×** text-to-image
and **1.219× / 1.204× / 1.193×** for 1/2/3-reference edits against plain
GPU. The three-reference sticker detail visibly changed. At 40 steps, the
tested two-reference improvement was only about **1.041×** against plain GPU;
it is disabled by default, not broadly quality-qualified, and is not an ANE
speedup. See the [half-layer FFN experiment](../status/qwen21-gpu-penultimate-half-ffn-2026-09-26.md).

## Explicit 512² GPU/Core ML experiments

The default remains BF16 GPU, with references resized to approximately 1024
pixels. There are two opt-in mixed routes: a 32-layer FP16 Core ML FFN prefix
for 512² text-to-image, and a W8A8 Core ML prefix for 512² text-to-image or
1–3-reference editing. The W8A8 editing candidates keep a BF16 GPU FFN
suffix and explicitly choose 256px or 512px reference resize. A separate
original-size 1024px-reference diagnostic leaves its long first-step FFNs
on GPU. The speed-first 6144-channel candidate uses all 32/32 decode FFN layers in parallel;
the alternative runs layers 3, 5 and 7 entirely on GPU and covers 29/32
decode FFNs (90.625%). These reference dimensions change the input and can lose
details; this mode is **not** the default or a production image-quality gate.
The resident Session now caches the text/visual conditioning and reference VAE
latents for an unchanged prompt, reference resize and ordered reference file
contents (checked by SHA-256 on every request). The historical mixed-route
measurements below used request-owned denoising prefix KV; the newer ordinary
GPU bounded snapshot described above is a separate route. Replacing a reference
in place invalidates conditioning. Under the matched 512²/40-step
two-reference, seed-17 workload, two cached GPU requests took 44.733/44.777 s
and W8A8 mixed requests took 37.159/37.176 s, about **1.204×** request-wall
speedup. At 5 steps the corresponding cached figures were 6.688/6.727 s and
6.012/5.999 s, about **1.117×**. These numbers differ from the earlier
re-encode-on-every-request result (40-step 1.130×, 5-step 0.835×), and apply
only to repeated identical editing conditions after Session preparation. They
do not establish a benefit for a new prompt/reference, cold process, other
seeds, or 1024² requests; GPU stays the default.
Separate 40-step cached resident samples with one and three 256px references
measured about **1.209×** and **1.198×** request-wall speedup respectively;
all three reference subjects remained visible in the tested three-image output.
Each reference count still has only one prompt/seed and requires broader visual
validation. Earlier three-reference tests with the default 1024px reference
resize were slower on the mixed route; these are different inputs.

An explicitly selected **6144-channel W8A8 with GPU fallback 3/5/7** was
measured on the same 512²/40-step prepared, condition-cached 1/2/3-reference
workloads. Its request-wall speedups over matched GPU were **1.357× / 1.348× /
1.338×**, compared with **1.209× / 1.204× / 1.198×** for the established
4096 partition. For the same two-reference input at 5 steps, a new
condition-cached comparison measured GPU 6.706/6.707 s, 4096 W8A8
6.003/5.996 s, and 6144 W8A8 5.560/5.543 s (6144: **1.208×** request-wall
vs GPU). The earlier 5-step 0.835× test had `prompt_cache_hit=false`;
it does not describe this repeated-input cache-hit scenario.

The faster explicit 6144-channel **full 32-layer edit** achieved about
**1.410× / 1.400× / 1.387×** request-wall speedup for 1/2/3 references at
40 steps; two-reference 5-step cached requests achieved **1.234×**. To use
it, point `ane_manifest` at a checkpoint-matched 1024-row, 32-block,
6144-channel compiled manifest and leave `qwen21_gpu_full_ffn_blocks` empty.
No global manifest path is bundled: a local model must first be exported and
compiled from the same checkpoint. Retain `[3, 5, 7]` with either the 4096
or 6144 manifest when reference details matter: on this three-reference
sample the full-coverage route altered the left teapot's spout/handle more
than the fallback. On the two-reference sample, however, full coverage was
closer to GPU (RGB correlation 0.944 versus 0.928 for fallback). Neither
route establishes physical ANE occupancy or general image fidelity; GPU
remains the default. See the
[full-coverage edit comparison](../experiments/qwen21-w8a8/qwen21-w8a8-full32-edit.md)
for timings and visual caveats.

A separate **diagnostic-only full-size-reference editing** option is now
available at 512²: set `TURBOCIDER_QWEN21_FULL_REF_W8A8_DIAGNOSTIC=1`, use
`qwen21_w8a8: true`, `qwen21_reference_size: 1024`, `execution: "gpu_ane"`,
`allow_approximation: true`, a checkpoint-matched 1024-row/6144-channel
compiled manifest, and empty `qwen21_gpu_full_ffn_blocks`. Only 1–3 ordered
editing references are permitted. The 32/32 W8A8 ANE FFN coverage uses the
same output latent rows while the full reference tokens remain on the GPU;
there is no 256px-reference information loss. On one prompt/seed per reference
count, prepared resident 5-step request-wall speedups over **same-input** GPU
were approximately **1.121× / 1.065× / 1.042×** for 1/2/3 references; at 40
steps the corresponding samples were **1.299× / 1.160× / 1.149×**. The
three-reference 40-step sticker placement/size visibly changed, and both
5-step outputs had ghosting. The tested W8A16 GPU suffix was again slower
than BF16 (BF16/W8A16 median **0.986×** on the full-size two-reference 5-step
sample). This is not a quality-qualified default or cold-start speed claim;
see the [full-reference diagnostic report](../experiments/qwen21-w8a8/qwen21-w8a8-fullref-512-diagnostics-2026-09-26.md).

For **20–40-step base-model** requests where the user accepts visible
texture/shadow differences, `TURBOCIDER_QWEN21_DBCACHE_DIAGNOSTIC=1` enables
an independent, request-scoped decode residual cache on either BF16 GPU or
the validated W8A8 GPU/ANE route. For the tested speed-first policy, set
`TURBOCIDER_QWEN21_DBCACHE_THRESHOLD=0.25` and
`TURBOCIDER_QWEN21_DBCACHE_MAX_CONSECUTIVE=8`, with
`allow_approximation: true` in the request. The default policy remains much
more conservative and may not skip any steps; no cache is enabled by default.
On one 512², 40-step, **two original-size-reference** edit, fully warmed
resident GPU went from 68.414 to 38.224 s, and a checkpoint-matched
6144-channel W8A8 hybrid went from 57.308 to 32.797 s; the cached hybrid
was 1.165× faster than the cached GPU. The two teapots, positions and
recognizable details were retained on visual inspection, but material and
shadow pixels changed. This is not a cold-CLI timing or a general speed or
quality guarantee. See the [DBCache status](../status/qwen21-dbcache-2026-09-27.md)
for the 20/40-step, 0–3-reference matrix and the matched input checks.

Looping the same 1024-row W8A8 graph over the **first eight** FFNs of a
three-full-reference edit shortened a five-step warm request by about 4.4%,
but visibly doubled/glowed the central sticker; the temporary route was
removed. See the [rejected first-eight screen](../status/qwen21-fullref-first8-tiled-prefill-screen-2026-09-27.md).

A more conservative **opt-in full-reference research path** uses
`TURBOCIDER_QWEN21_REF_LOCAL_ATTENTION=3` to keep the first 16 blocks'
cross-reference attention exact and restrict only later reference queries
in the last 16 blocks. The 512² three-reference, five-step pure-GPU request
was ~1.044× faster on two seeds with recognizable subjects; at 40 steps
the single-run saving was only ~1.1%. On the full-reference W8A8/BF16
hybrid, add `TURBOCIDER_QWEN21_FULL_REF_W8A8_DIAGNOSTIC=1`; combining mode
3 with the existing final-block target-only diagnostic measured **22.80 s**
against **24.23 s** for the same-input decode-only hybrid (about 1.063×).
The target-only addition produced the same PNG as mode 3 without it in
this fixture. Relative to the matched **25.22 s** exact GPU baseline, this
mixed route is about 1.106× faster, but it changes reference attention and
FFN precision, so it is neither a GPU-kernel-only improvement nor a default
quality guarantee. The stronger Q/K-fused GPU combination was faster but
blurred the sticker; avoid it when editing fidelity matters. See the
[late-block edit screen](../status/qwen21-fullref-last16-local-2026-09-27.md)
for flags, visual caveats, full warm-request comparisons and lifecycle checks.

With the same **original-size references**, a long-lived resident Session
can additionally enable `TURBOCIDER_QWEN21_RESIDENT_PREFIX_KV=1` for repeated
identical edits. In a three-reference, five-step matched run, the *first*
request was GPU 23.857 s versus W8A8 hybrid 22.825 s; three later **prefix
hits** had GPU/hybrid median wall 8.732/7.890 s, about **1.107×**. These
numbers do not compare a cache hit against a miss. Inputs were tensor-equal;
both teapots and the sticker remain recognizable, with small visible detail
changes. Memory use is higher and only one prompt/seed was checked. This
route does not tile full-reference FFNs, and a one-shot CLI has no repeat
hit. See the [steady-prefix comparison](../status/qwen21-fullref-prefix-steady-2026-09-27.md).
Offloading the 1,024 target FFN rows on the *first step of a prefix hit* to
the same W8A8 graphs saved about 4–6% in one three-reference screen but
visibly distorted the sticker face; that additional candidate was removed.
See the [rejected hit-FFN screen](../status/qwen21-fullref-prefix-hit-w8a8-rejected-2026-09-27.md).

For an explicit **five-step, resized-512-reference** speed-first edit, the
last 16 first-step FFNs can loop over 1,024-token W8A8 tiles in the *same*
Core ML models, while GPU executes the complementary channels. With the
screened final/penultimate FFN reuse and fused-QKV diagnostics, a three-image
first request measured **7.706 s** against **10.114 s** for the same-input
pure-GPU control. Optional resident prefix-KV reuse reduced a subsequent
identical-condition request to **4.887 s**; this hit must not be compared with
the uncached GPU control. These are visibly lossy, explicitly gated research
options: a one-shot CLI call receives no cache hit; LoRA, full-size references
and other steps are excluded. GPU and the lower-loss hybrid remain available.
See the [tiled-prefix experiment](../status/qwen21-tiled-prefix-kv-edit-2026-09-27.md)
for flags, matched checks, memory and image-quality caveats.

For the *same repeated-edit workload*, an additional explicit
`TURBOCIDER_QWEN21_TILED_PREFIX_TARGET_ONLY_DIAGNOSTIC=1` computes the
1,024 target FFN rows with one Core ML call per eligible first-step layer
on a prefix-KV hit. Three-reference hit calls fall from 127 to 112; tested
one/two/three-reference request walls were **4.185 / 4.637 / 4.673 s**.
Matched strict-tail PNGs were byte-identical in these fixtures, but the
option remains opt-in pending wider prompt and device checks. It offers
**no first-request or one-shot CLI hit**. See the
[target-only follow-up](../status/qwen21-prefix-hit-target-only-2026-09-27.md).

For explicit **512² text-to-image** with a checkpoint-matched 6144-channel
W8A8 manifest, use `operation: "image.generate"`, no `inputs`,
`qwen21_w8a8: true`, `execution: "gpu_ane"`, and
`allow_approximation: true`. Leave `qwen21_gpu_full_ffn_blocks` empty for the
32/32-layer route. A single fox prompt/seed in a prepared, prompt-cached
resident Session measured GPU **5.999/5.997 s** versus W8A8
**5.042/4.820 s** at 5 steps (about **1.216×** request-wall), and
**43.184/43.223 s** versus **30.468/30.489 s** at 40 steps
(about **1.418×**). The 40-step fox remains recognizable, with differences
around its legs and tail; an independent glass-bottle-and-cactus prompt/seed
also gave visually similar results in a diagnostic generator. These are
limited samples, not a default quality or cold-start speed guarantee; the
[text-to-image evidence](../experiments/qwen21-w8a8/qwen21-w8a8-6144-t2i.md) distinguishes
per-step timing from complete resident and first requests.

For the speed-first explicit W8A8 edit candidate, use schema 1 fields like
these with a compiled 1024-row, 32-layer, checkpoint-matched, per-tensor
**6144-channel** W8A8 manifest:

```json
{
  "model": "qwen-image-2.1",
  "operation": "image.edit",
  "prompt": "Compose these two referenced objects in one scene.",
  "output": "results/edit.png",
  "width": 512, "height": 512, "steps": 40, "seed": 17,
  "frames": 1, "audio": false,
  "execution": "gpu_ane", "allow_approximation": true,
  "ane_manifest": "path/to/compiled/manifest-HASH.json",
  "qwen21_w8a8": true,
  "qwen21_reference_size": 256,
  "qwen21_gpu_full_ffn_blocks": [],
  "inputs": [
    {"kind": "image", "role": "reference", "path": "path/to/first.png"},
    {"kind": "image", "role": "reference", "path": "path/to/second.png"}
  ]
}
```

Run `build/native/turbocider plan request.json` to check the policy and
`build/native/turbocider generate path/to/model request.json` to verify the
manifest and generate an image. Schema 2 puts the W8A8 and fallback flags
under `execution`, and `qwen21_reference_size` under `parameters`. W8A16 GPU
suffix is an additional explicit research option (`qwen21_gpu_w8a16: true`),
but tested slower than the BF16 suffix; do not enable it for speed by default.
On the matched 6144-channel W8A8, 512²/two-reference/5-step resident input,
the BF16 suffix took **5.420/5.437 s** and the W8A16 suffix took
**5.768/6.022 s** (BF16/W8A16 median **0.921×**). Exact text, initial-noise
and both reference tensors matched; this measures the GPU suffix, not faster
or slower ANE int8 compute.
For the conservative W8A8 editing option, set `qwen21_gpu_full_ffn_blocks`
to `[3, 5, 7]`; a 4096-channel edit manifest **requires** this fallback at
runtime even though `plan` does not load or inspect the manifest.
The 1024² W8A8 text-to-image results remain diagnostic-only. A local
`TURBOCIDER_QWEN21_1024_W8A8_DIAGNOSTIC=1` opt-in now permits explicit
1024² W8A8 text-to-image with a checkpoint-matched 4096-row/4096-channel
compiled manifest for resident Session benchmarking, but does not qualify
1024² editing or change the default GPU policy. The measured warm-request
speedups are 1.114× at 5 steps and 1.159× at 40 steps on one prompt/seed;
physical ANE placement and broad image quality remain unverified. See the
[512²](../experiments/qwen21-w8a8/qwen21-w8a8-ane-diagnostics-2026-09-25.md) and
[1024²](../experiments/qwen21-w8a8/qwen21-w8a8-ane-1024-diagnostics.md) reports for timing
scope, visual differences, and remaining validation work.

## 512² validation snapshot

The maintained regression scope is 512². Evidence includes native GPU text
generation. App model selection and prompt examples default to 512×512;
reference encoding geometry is independent of that output canvas. Coverage includes
RGBA export, prefix-cache/session lifecycle, one-step progress
events (`0/steps` through `steps/steps`), and App transport/workflow tests.
The matched 512² GPU comparison against mflux is recorded in
`results/qwen21/matched-refresh-mflux-512-report.json`; native cached denoise
was measured at approximately 1.068× the mflux denoise speed in that matched
workload, with latent relative RMSE 0.007073 and RGB correlation 0.999890.

Additional completed samples exercise 1024² edits, transparent extraction,
annotation/mask edits, three-reference composition, and the ten-reference
runtime boundary. They are representative evidence, not a blanket perceptual
quality gate.

## Correctness and limitations

Run `make test-qwen21` after building the native/App targets. The target runs
focused report, mask-analysis, native contract, and App workflow checks without
starting inference. Full reports and experiment history are in
`docs/status/qwen21-convergence-2026-09-22.md` and the local
`notes/2026-09-21-qwen-image-21.md`. NumPy is an offline-test dependency;
Pillow is only needed for the image-report CLIs, not these unit tests.

Known limitations are intentional and explicit: BF16 Qwen3.5 visual parity
does not pass the strict reference gate, PE-I2I remains experimental FP32,
edit preservation is not pixel-locked, JPEG decoder parity has small byte
differences, and actual ANE occupancy cannot be proven without privileged
hardware tracing. The 2K path is exposed by the model contract but is outside
the maintained test scope; do not use its incomplete experiment as evidence
for production quality or performance.

## Phase-scoped Runtime FFN diagnostic

The explicit runtime FFN route can be tested at 512×512 with
`TURBOCIDER_QWEN21_RUNTIME_STAGED_DIAGNOSTIC=1` and
`residency: "component_staged"`. It requires standard 1024 reference encoding,
0–3 references, no prompt enhancement, and the existing runtime approximation
and cache restrictions. Only base or pinned Viggle v0.2.1 r128 at six steps and
strength 1 are admitted by this diagnostic. It does not enable encoder ANE,
QKV or an App performance preset.

The runtime owner is destroyed after denoising, before VAE decode, and after
preparation/cancellation. Graph load and self-test therefore recur on each
request. `hybrid.runtime_weight.session_released` reports owner destruction;
`counter_scope` distinguishes its counters from the longer-lived model engine.
Prepared GPU weights may still be retained. Existing memory guards remain in
force. See [lifecycle and validation](../status/2026-10-02-runtime-staged-lifecycle.md)
for the tested scope and performance evidence.
