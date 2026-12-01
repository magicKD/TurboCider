# Third-party notices

The built-in Pose Studio bundles the browser renderer and controls from
`AHEKOT/ComfyUI_VNCCS_Utils` at revision
`fffc6ed4be5ee4e221f0cc2bce1dedcc062e0c89`, and three.js 0.160.0, both under MIT.
See the [Pose Studio notices](../assets/mini-apps/pose-studio/NOTICE.txt) for the
license files included with the mini-app. The optional MakeHuman asset uses
CC0 and is downloaded separately.

The native image tiny autoencoder (`native/components/vae/tiny.cpp`) is a C++/MLX
port of madebyollin/taesd, commit fdbae2df989db95761f482efb8977e1182fb68d2,
Copyright (c) 2023 Ollin Boer Bohan, MIT. It implements TAEF1 (Z-Image) and
TAEQI2.1 (Qwen Image 2.1), with native cancellation, strict weight validation
and request-scoped preview publication. The full license is retained in
`native/licenses/TAESD-LICENSE.txt`. Official weights are optional local assets;
development-only PyTorch conversion is not included in the App.

The optional RelayVSR 2× runtime adapts the Wan transformer and Flash
VAE/Metal implementations from EZVideoRepair revision
`d2e03fb` and upstream RelayVSR under Apache-2.0. TurboCider adds the
request-scoped block scheduler, timed media export, and still-image support.
RelayVSR, PyTorch and LLVM OpenMP licenses are in `native/licenses/` and
included in distributions with RelayVSR enabled.

The optional private ANE program layer adapts selectors, IOSurface layout and
shared-event handoff from Splash PR #260, commit
`0ac3d5b170523774d8c85cd86493908a64c80eee`, under Apache-2.0. TurboCider adds
checked capabilities, SHA256/OS/device/ABI cache identity, named bindings,
retained async ownership and distribution isolation. Source attribution and
modification details are in `THIRD_PARTY_NOTICES/splash-ane.md`; the complete
license is in `THIRD_PARTY_NOTICES/Apache-2.0.txt` (source), or
`Splash-ANE-NOTICE.md` and `Splash-Apache-2.0.txt` (distribution). Model weights
and Splash inference binaries are not distributed.

The research-only `dequantize_q4_0` and `dequantize_q8_0` excerpts under
`techniques/assets/source-excerpts/ggml-dequant-64e9bce/` come from
`ggml-org/llama.cpp`, commit `64e9bceb2c3a856efed96feda784a50947049feb`,
`ggml/src/ggml-metal/kernels/dequantize.h`, Copyright (c) 2023-2026 The ggml
authors, under MIT. The accompanying `LICENSE` and `PROVENANCE.json` retain
the full license, source hash, selected ranges and modification scope. These
excerpts are not part of the native App/CLI build targets.

The FLUX.2/Qwen3/VAE implementation was ported with reference to mflux
(commit 12fd27ea7015c6c872ced51b56b313306a543dd2). Model weights are not distributed.

The Qwen-Image-2.1 transformer, RGBA VAE and Qwen3-VL text encoder are C++ ports with reference to mflux commit
8c00dab2505a96019df9d30bc9c223bf20d733c4, under the same MIT license below.
Request-owned cross-step prefix KV caching is a TurboCider addition.

The experimental Qwen3.5 prompt-enhancer gated-delta, language backbone and
PE-specific visual-tower precision/activation mode are
modified C++ implementations developed with reference to Hugging Face Transformers'
`models/qwen3_5/modeling_qwen3_5.py`, Copyright 2025 The Qwen Team and
The HuggingFace Inc. team, under Apache-2.0. This is not a complete prompt-enhancer
backend. The Apache-2.0 license is reproduced in `licenses/FastVideo-LICENSE.txt`.

MIT License

Copyright (c) 2026 Filip Strand

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


The native Wan DiT, QAD sampling and TAEHV decoder were ported with reference
to FastVideo's MLX runtime (local reference revision
7bb76b5ec99807a66aa3047b901f15019abe0f00). These are modified C++ implementations:
checkpoint discovery is explicit, Python runtime imports/downloads are absent,
and progress/cancellation and native media integration are TurboCider additions.
FastVideo's Apache-2.0 license and TAEHV's upstream license are included in
`licenses/FastVideo-LICENSE.txt` and `licenses/TAEHV-LICENSE.txt` in source, and
as `FastVideo-LICENSE.txt` and `TAEHV-LICENSE.txt` in distribution resources.
Model weights are not distributed in this repository.

The native Metal graph attention support derives from Apple MLX Steel and the
Apache-2.0 vpipe adapter. Source attribution, modification details and the MIT
license are in `THIRD_PARTY_NOTICES/mlx-steel-attention.md`; distributions include
`MLX-Steel-Attention-NOTICE.md`, `MLX-LICENSE.txt` and `Apache-2.0.txt`.

The historical Python worker is retained only in `tools/validation/wan/` as a
development oracle. It is not linked, discovered or copied into the App/CLI.
Production Wan sessions use the native components above; source repository
names remain in pinned model provenance and license records.

The LLaDA Python worker used by historical acceptance tests is likewise kept
under `tools/validation/llada/` and is not a production session dependency.

MLX is Copyright Apple Inc., MIT-licensed. Its unmodified native libraries
are build dependencies; include their original license when packaging them.

H3 native kernels and model components are derived from h3.c-fork.
The source copy is modified for library configuration, resource discovery and
native Apple media I/O. Its license follows:

TurboCider also vendors the LoRA preparation implementations
`tools/native/merge_h3_lora.py` and `tools/native/merge_ltx_refiner.py` from
the corresponding `h3.c/tools/` sources. The vendored files are kept
byte-identical to the audited source revisions below so that packaged
TurboCider installations do not need a sibling `h3.c` checkout:

* `merge_h3_lora.py` SHA-256
  `91bbb83eff93f2d97b8f53f62bf711f34eeef0ee438bb3b1244d5bc33b677703`
* `merge_ltx_refiner.py` SHA-256
  `e473d53681ae89cae83fce5253a18b7239e66bd701c314308a5eb210e68f6051`

These scripts are covered by the same MIT license and copyright notice as the
derived H3 tooling below.

MIT License

Copyright (c) 2026 Salvatore Sanfilippo

The experimental Apple Neural Engine bridge and related ANE paths are also
Copyright (c) 2026 Manjeet Singh. The private bridge sources are retained only
under `experimental/video/h3/vendor`; they are not linked into the shipping
TurboCider library. The shipping H3 runtime uses a fail-closed stub and public
Core ML where applicable.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


The excluded LTX Gemma prototype and its synthetic parity fixture reference
ltx-2-mlx commit 91e6f6c9bd621ff2ae31adfee643e113d67d6ae8.

MIT License

Copyright (c) 2025 dgrauet

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


## Cider W8A8

The opt-in Qwen 2.1 DiT W8A8 path vendors the per-channel MLX primitive and
Metal kernels from https://github.com/Mininglamp-AI/cider, commit
`4d91fcee9439f7aea17ae6e965271d9536c604a0`. The primitive reads embedded kernel
sources in this distribution. TurboCider adds request admission, padding,
symmetric packing and checkpoint-bound persistent cache ownership.

MIT License

Copyright (c) 2026 Mininglamp contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
