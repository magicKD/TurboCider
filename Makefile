.DEFAULT_GOAL := help
# Prefer the project environment and Python 3.11 before a generic python3.
LOCAL_PYTHON := $(firstword $(wildcard .venv/bin/python3 .deps/bin/python3.11))
PYTHON ?= $(or $(LOCAL_PYTHON),$(shell command -v python3.11 2>/dev/null),\
 $(wildcard .deps/bin/python3),$(shell command -v python3 2>/dev/null),python3.11)
export PATH := $(CURDIR)/.venv/bin:$(CURDIR)/.deps/bin:$(PATH)
.PHONY: help setup build build-app build-vision-quality package test test-qwen21 test-app test-reference-preparation test-editing-canvas test-model doctor h3-quant-cache test-library test-api test-video-preview
.PHONY: test-streaming-host test-streaming-contract test-streaming-metal test-streaming-campaign test-streaming-catalog-builder test-streaming-source-identity test-streaming-source-lease test-streaming-audit test-streaming-pager test-ltx-streaming-lifecycle test-ltx-streaming-lifecycle-faults test-process-tree-sampler
.PHONY: build-runtime-ane-probe test-runtime-ane test-runtime-ane-host test-runtime-ane-cpu-bridge test-acceleration-contract test-quantized-host
.PHONY: test-comfyui
COMFYUI_PYTHON ?= $(PYTHON)
.PHONY: test-playground
.PHONY: test-qwen21-runtime-activation
.PHONY: test-qwen21-runtime-host
.PHONY: test-base-benchmark
.PHONY: test-tiny-vae test-tiny-vae-metal test-tiny-vae-download
.PHONY: test-h3-download test-ltx-gemma-quality test-mlx-encoder-quality test-validation-helpers
.PHONY: test-ltx-convrot test-ltx-optimization
LTX_OPTIMIZATION_TEST_OUT ?= build/ltx-optimization-tests
NATIVE_TEST_OUT ?= build/native
help:
	@echo 'TurboCider — native multimodal inference system'
	@echo 'MLX_ROOT=/path/to/mlx make build    Build engine, CLI, App and Swift tests'
	@echo 'MLX_ROOT=/path/to/mlx make package  Build and create dist/TurboCider.app + dist/cli'
	@echo 'make setup                       Install pinned, TurboCider-owned dependencies'
	@echo 'make build                       Build engine, CLI, App and Swift tests'
	@echo 'make build-app                    Rebuild Swift UI after an engine build'
	@echo 'TURBOCIDER_BUILD_APP_ONLY=1 make build-app  Build App/helper without compiling test targets'
	@echo 'make build-vision-quality         Build optional public-Vision quality helper'
	@echo 'make test-app                     Run App behavior tests (macOS clipboard access)'
	@echo 'make test-lan-web                 Verify pairing, browser media and shared queue admission'
	@echo 'make test-library                 Verify model library using tiny loopback downloads'
	@echo 'make test                         Verify repository boundaries and request contracts'
	@echo 'make test-validation-helpers      Verify SeedVR2 files and H3 VAE metrics (NumPy; no models)'
	@echo 'make test-base-benchmark          Verify published base evidence and framework boundaries (no inference)'
	@echo 'make test-streaming-host           Verify layout/executor/LTX metadata with synthetic fixtures'
	@echo 'make test-streaming-contract       Verify streaming API/snapshot contracts (requires native build)'
	@echo 'make test-streaming-metal          Verify synthetic GPU slots (requires Metal access)'
	@echo 'make test-streaming-campaign       Verify CPU-only ABBA campaign runner/verifier'
	@echo 'make test-streaming-catalog-builder Verify immutable catalog builder contracts'
	@echo 'make test-streaming-source-identity Verify source/build provenance capture'
	@echo 'make test-streaming-source-lease    Verify fd lease, mutation and value snapshot contracts'
	@echo 'make test-streaming-audit          Verify audit-only counters and release symbol isolation'
	@echo 'make test-streaming-pager          Verify sparse MLX resident/slot pager failure contracts'
	@echo 'make test-ltx-streaming-lifecycle MODEL=/path OUTPUT=/path  Opt-in real LTX exact lifecycle test'
	@echo 'make test-ltx-streaming-lifecycle-faults MODEL=/path OUTPUT=/path  Require a test-hook build and unsafe-cleanup matrix'
	@echo 'make test-qwen21                 Run focused Qwen21 native/App contract checks (no inference)'
	@echo 'make test-tiny-vae               Verify tiny VAE request contracts (native build required)'
	@echo 'make test-tiny-vae-metal         Verify preview cadence, cancellation and latent invariance'
	@echo 'make test-tiny-vae-download      Verify pinned tiny VAE downloads with local fixtures'
	@echo 'make test-h3-download           Verify H3 resumable downloads and identities without network'
	@echo 'make test-ltx-gemma-quality      Verify Gemma BF16 metrics (NumPy; no GPU or weights)'
	@echo 'make test-ltx-convrot            Verify LTX chip policy, resumable downloads and W8A8 GPU math'
	@echo 'make test-ltx-optimization       Verify PrunaVAED fusion/Conv3D math and Sol route counts on this GPU'
	@echo 'make test-mlx-encoder-quality    Verify H3/Qwen3 metrics on tiny MLX CPU tensors'
	@echo 'make test-qwen21-runtime-host    Verify fixed-program/QKV/format/prefix/profiling contracts (no inference)'
	@echo 'make build-runtime-ane-probe      Build optional runtime-weight Core ML component probe (not CLI)'
	@echo 'make test-acceleration-contract   Check optional routes, benchmark reports and host math (no inference)'
	@echo 'make test-quantized-host          Verify GGUF decoding, W8A8 math and quantized request contracts'
	@echo 'make test-runtime-ane-host        Test scheduler, calibration, LoRA and worker contracts without inference'
	@echo 'make test-runtime-ane-cpu-bridge  Test calibration/S1 against the native library on CPU (build required)'
	@echo 'make test-runtime-ane             Test runtime-weight Core ML micrographs (small synthetic GPU/NE work)'
	@echo 'make test-model MODEL=/path/to/FLUX.2-klein-4B OUTPUT=/tmp/new-tc-validation'
	@echo 'make doctor                       Inspect this Mac and native dependencies'
	@echo 'make h3-quant-cache MODEL=/path/to/transformer OUTPUT=/path/to/cache'
setup:
	@"$(PYTHON)" tools/setup_dependencies.py
test-ltx-convrot:
	@"$(PYTHON)" tests/native/test_ltx_convrot_precision.py
	@"$(PYTHON)" tests/native/test_ltx_modelscope_ranges.py
	@"$(PYTHON)" tests/native/test_ltx_w8a8.py
test-ltx-optimization:
	@TURBOCIDER_BUILD_OUTPUT_DIR="$(LTX_OPTIMIZATION_TEST_OUT)" bash tools/native/build_ltx_optimization_tests.sh
	@"$(LTX_OPTIMIZATION_TEST_OUT)/ltx-sol-route-stats-test"
	@"$(LTX_OPTIMIZATION_TEST_OUT)/ltx-prunavaed-fusion-test"
	@"$(LTX_OPTIMIZATION_TEST_OUT)/ltx-prunavaed-conv-test"
	@"$(PYTHON)" tests/native/test_ltx_kv_pool.py
build-app:
	@tools/native/build_app.sh
build:
	@tools/native/build.sh
build-vision-quality:
	@tools/native/build_vision_feature_distance.sh
package: build
	@tools/native/package.sh
test:
	@"$(PYTHON)" tests/native/test_ltx_keyframe_positions.py
	@$(MAKE) test-tiny-vae
	@"$(PYTHON)" tests/native/test_qwen21_sequence.py
	@$(MAKE) test-validation-helpers
	@$(MAKE) test-acceleration-contract
	@$(MAKE) test-quantized-host
	@"$(PYTHON)" tests/repository/test_layout.py
	@"$(PYTHON)" tests/repository/test_independence.py
	@"$(PYTHON)" -B tests/repository/test_native_build_dependencies.py
	@"$(PYTHON)" -B -m unittest discover -s tests/repository -p 'test_package*.py'
	@"$(PYTHON)" tests/repository/test_cpp_boundaries.py
	@"$(PYTHON)" tests/native/test_hash_small_stack.py
	@"$(PYTHON)" tests/native/test_runtime_build_identity.py
	@"$(PYTHON)" tests/native/test_bundled_streaming_catalog.py
	@"$(PYTHON)" tests/native/test_release_binary.py
	@"$(PYTHON)" tests/native/test_coreml_output_copy.py
	@"$(PYTHON)" tests/native/test_contract.py
	@$(MAKE) test-streaming-host
	@$(MAKE) test-streaming-contract
	@$(MAKE) test-streaming-campaign
	@$(MAKE) test-streaming-catalog-builder
	@$(MAKE) test-streaming-source-identity
	@$(MAKE) test-streaming-audit
	@$(MAKE) test-streaming-pager
	@"$(PYTHON)" -B tests/native/test_streaming_metal.py
	@"$(PYTHON)" -B tests/native/test_z_image_sharded_checkpoint.py
	@"$(PYTHON)" -B tests/native/test_z_image_smoothquant.py
	@"$(PYTHON)" -B tests/native/test_z_image_w8a8_layers.py
	@"$(PYTHON)" -B tests/native/test_z_image_w8a8_coreml.py
	@"$(PYTHON)" -B tests/native/test_z_image_weight_stream.py
	@"$(PYTHON)" -B tests/native/test_z_image_int8_exact.py
	@"$(PYTHON)" -B tests/native/test_coreml_lora.py
	@"$(PYTHON)" -B tests/native/test_llada_reference.py
	@"$(PYTHON)" -B tests/native/test_quality_gate.py
	@"$(PYTHON)" -B tests/native/test_video_quality_gate.py
	@"$(PYTHON)" -B tests/native/test_video_timing.py
	@"$(PYTHON)" -B tests/native/test_wan_benchmark.py
	@"$(PYTHON)" -B tests/native/test_wan_streaming.py
	@"$(PYTHON)" -B tests/native/test_native_gguf.py
	@"$(PYTHON)" -B tests/native/test_nvfp4.py
	@"$(PYTHON)" -B tests/native/test_h3_streaming_policy.py
	@"$(PYTHON)" -B tests/native/test_memory_accounting.py
	@"$(PYTHON)" -B tests/native/test_memory_manifest.py
	@"$(PYTHON)" -B tests/native/test_memory_schedule.py
	@"$(PYTHON)" -B tests/native/test_memory_schedule_adapter.py
	@"$(PYTHON)" -B tests/native/test_memory_plan_compiler.py
	@"$(PYTHON)" -B tests/native/test_memory_scheduler.py
	@"$(PYTHON)" -B tests/native/test_memory_watchdog.py
	@"$(PYTHON)" -B tests/native/test_memory_trace.py
	@"$(PYTHON)" -B tests/native/test_h3_schedule_memory.py
	@"$(PYTHON)" -B tests/native/test_memory_execution.py
	@"$(PYTHON)" -B tests/native/test_memory_probe.py
	@"$(PYTHON)" -B tests/native/test_h3_gpu_memory_hooks.py
	@"$(PYTHON)" -B tests/native/test_ltx_gpu_memory_hooks.py
	@"$(PYTHON)" -B tests/native/test_h3_quant_cache.py
	@"$(PYTHON)" -B tests/native/test_h3_mlx_source_contract.py
	@"$(PYTHON)" -B tests/native/test_h3_mlx_geometry.py
	@"$(PYTHON)" -B tests/native/test_h3_mlx_cache.py
	@$(MAKE) test-h3-download
	@"$(PYTHON)" -B tests/native/test_vdn_mlx_solve.py
	@"$(PYTHON)" tests/native/test_inventory.py
# File and metric helpers need only the standard library and NumPy.
test-validation-helpers:
	@"$(PYTHON)" -B tests/native/test_seedvr2_evidence.py
	@"$(PYTHON)" -B tests/native/test_h3_vae_metrics.py
# Download fixtures use local bytes and mocked HTTP responses, never weights.
test-h3-download:
	@"$(PYTHON)" -B tests/native/test_h3_download_common.py
	@"$(PYTHON)" -B tests/native/test_h3_mlx_prepare.py
	@"$(PYTHON)" -B tests/native/test_h3_mlx_modelscope.py
	@"$(PYTHON)" -B tests/native/test_h3_fl2va_modelscope.py
	@"$(PYTHON)" -B tests/native/test_h3_vae_modelscope.py
	@"$(PYTHON)" -B tests/native/test_vdn_modelscope.py
# Optional benchmark quality checks use tiny BF16 files and the existing NumPy dependency.
test-ltx-gemma-quality:
	@"$(PYTHON)" -B tests/native/test_ltx_gemma_quality.py
# MLX CPU checks need the MLX environment and Metal device visibility at initialization.
test-mlx-encoder-quality:
	@"$(PYTHON)" -B tests/native/test_mlx_encoder_quality.py
	@"$(PYTHON)" -B tests/native/test_qwen3_sweep_geometry.py
# Tiny VAE contracts are CPU-only; the opt-in Metal target uses local tiny weights.
test-tiny-vae:
	@"$(PYTHON)" -B tests/native/test_tiny_vae.py
test-tiny-vae-metal:
	@bash tools/native/build_tiny_vae_tests.sh
	@build/native/tiny-preview-test z-image-turbo models/tiny-vae/taef1.safetensors build/native/tiny-preview-z.png
	@build/native/tiny-preview-test qwen-image-2.1 models/tiny-vae/taeqi2_1.safetensors build/native/tiny-preview-qwen.png
test-tiny-vae-download:
	@"$(PYTHON)" -B tests/native/test_tiny_vae_download.py
.PHONY: test-prunavaed test-prunavaed-download
test-prunavaed:
	@"$(PYTHON)" -B tests/native/test_prunavaed.py
test-prunavaed-download:
	@"$(PYTHON)" -B tests/native/test_prunavaed_download.py
# No real model weights, full inference, or system memory pressure in these
# focused targets. GPU tests may report SKIP when Metal access is unavailable.
test-streaming-host:
	@"$(PYTHON)" -B tests/native/test_qwen3_sweep_geometry.py
	@"$(PYTHON)" -B tests/native/test_streaming_layout.py
	@"$(PYTHON)" -B tests/native/test_streaming_actual_receipt.py
	@$(MAKE) test-streaming-source-lease
	@"$(PYTHON)" -B tests/native/test_streaming_preset_resolver.py
	@"$(PYTHON)" -B tests/native/test_ltx_streaming_layout.py
	@"$(PYTHON)" -B tests/native/test_ltx_streaming_descriptor.py
	@"$(PYTHON)" -B tests/native/test_h3_streaming_descriptor.py
	@"$(PYTHON)" -B tests/native/test_z_image_streaming_descriptor.py
	@"$(PYTHON)" -B tests/native/test_flux_streaming_descriptor.py
test-process-tree-sampler:
	@"$(PYTHON)" -B tests/native/test_process_tree_sampler.py
test-streaming-contract:
	@"$(PYTHON)" -B tests/native/test_ltx_streaming_snapshot.py
	@"$(PYTHON)" -B tests/native/test_ltx_finalizer_envelope.py
	@"$(PYTHON)" -B tests/native/test_streaming_contract.py
	@"$(PYTHON)" -B tests/native/test_streaming_test_catalog.py
	@"$(PYTHON)" -B tests/native/test_ltx_candidate_streaming_gate.py
	@"$(PYTHON)" -B tests/native/test_ltx_public_streaming.py
	@"$(PYTHON)" -B tests/native/test_h3_candidate_streaming_gate.py
	@"$(PYTHON)" -B tests/native/test_h3_public_streaming.py
	@"$(PYTHON)" -B tests/native/test_z_image_candidate_streaming_gate.py
	@"$(PYTHON)" -B tests/native/test_z_image_public_streaming.py
	@"$(PYTHON)" -B tests/native/test_flux_candidate_streaming_gate.py
	@"$(PYTHON)" -B tests/native/test_flux_cache_scope.py
	@"$(PYTHON)" -B tests/native/test_flux_public_streaming.py
test-streaming-pager:
	@"$(PYTHON)" -B tests/native/test_mlx_weight_pager.py
	@"$(PYTHON)" -B tests/native/test_mlx_weights_lease.py
.PHONY: test-flux4-streaming-metal
test-flux4-streaming-metal:
	@TURBOCIDER_TEST_GPU=1 "$(PYTHON)" -B tests/native/test_flux4_streaming_metal.py
test-streaming-metal:
	@$(MAKE) test-streaming-pager
	@"$(PYTHON)" -B tests/native/test_streaming_metal.py
	@"$(PYTHON)" -B tests/native/test_ltx_streaming_layout.py --metal
test-streaming-campaign:
	@"$(PYTHON)" -B tests/native/test_streaming_evidence.py
	@"$(PYTHON)" -B tests/native/test_streaming_campaign_verifier.py
test-streaming-catalog-builder:
	@"$(PYTHON)" -B tests/native/test_streaming_catalog_builder.py
	@"$(PYTHON)" -B tests/native/test_prepare_streaming_release_policies.py
test-streaming-source-identity:
	@"$(PYTHON)" -B tests/native/test_streaming_source_identity.py
test-streaming-source-lease:
	@"$(PYTHON)" -B tests/native/test_streaming_source_lease.py
	@"$(PYTHON)" -B tests/native/test_source_registration.py
	@"$(PYTHON)" -B tests/native/test_read_ahead_worker.py
test-streaming-audit:
	@"$(PYTHON)" -B tests/native/test_streaming_audit.py
test-ltx-streaming-lifecycle:
	@test -n "$(MODEL)" -a -n "$(OUTPUT)" || (echo 'MODEL=/path/to/LTX-2.5 and OUTPUT=/path/to/results are required'; exit 1)
	@"$(PYTHON)" -B tests/native/test_ltx_candidate_streaming_lifecycle.py \
		--library build/native/libturbocider.dylib --model "$(MODEL)" \
		--cache "$(OUTPUT)/cache" --output "$(OUTPUT)/lifecycle"
test-ltx-streaming-lifecycle-faults:
	@test -n "$(MODEL)" -a -n "$(OUTPUT)" || (echo 'MODEL=/path/to/LTX-2.5 and OUTPUT=/path/to/results are required'; exit 1)
	@"$(PYTHON)" -B tests/native/test_ltx_candidate_streaming_lifecycle.py \
		--library build/native/libturbocider.dylib --model "$(MODEL)" \
		--cache "$(OUTPUT)/cache" --output "$(OUTPUT)/lifecycle" \
		--require-test-hooks
test-qwen21:
	@"$(PYTHON)" -m unittest discover -s tests/native -p 'test_qwen21_*.py'
	@"$(PYTHON)" -m unittest discover -s tests/native -p 'test_qwen35_sample_report.py'
	@"$(PYTHON)" -m unittest discover -s tests/native -p 'test_contract.py' -k qwen21
	@build/native/qwen21-prompt-rewrite-test
	@build/native/qwen35-sampling-test
	@build/native/turbocider-qwen21-workflow-tests
# Optional micrograph integration: build the native library first. Neither the
# shipping build nor default tests require the Core ML Python SDK or graph artifacts.
build-runtime-ane-probe:
	@bash tools/native/build_ane_runtime_probe.sh
# Keep no-inference contracts separate from opt-in GPU/Core ML micrographs.
# CLI checks report SKIP if a native CLI has not been built.
test-base-benchmark:
	@"$(PYTHON)" -B tests/native/test_base_model_benchmark_report.py
	@"$(PYTHON)" -B tests/native/test_flux4_restore_assets.py
	@"$(PYTHON)" -B tests/native/test_flux4_saved_precheck.py
	@"$(PYTHON)" -B tests/native/test_flux4_native_saved_view.py
	@"$(PYTHON)" -B tests/native/test_flux4_native_saved_precheck.py
	@"$(PYTHON)" -B tests/native/test_flux4_hybrid_source_prepare.py
	@"$(PYTHON)" -B tests/native/test_flux4_derived_hybrid_screen.py
	@"$(PYTHON)" -B tests/native/test_flux4_derived_hybrid_evidence.py
	@"$(PYTHON)" -B tests/native/test_flux4_reference_warm_screen.py
	@"$(PYTHON)" -B tests/native/test_unsloth_image_reference_screen.py
	@"$(PYTHON)" -B tests/native/test_z_unsloth_framework_screen.py
	@"$(PYTHON)" -B tests/native/test_z_comfy_framework_screen.py
	@"$(PYTHON)" -B tests/native/test_qwen21_comfy_framework_screen.py
	@"$(PYTHON)" -B tests/native/test_ltx_comfy_reference_screen.py
	@"$(PYTHON)" -B tests/native/test_z_base_formats_screen.py
	@"$(PYTHON)" -B tests/native/test_z_base_formats_evidence.py
	@"$(PYTHON)" -B tests/native/test_ltx_base_benchmark_screen.py
	@"$(PYTHON)" -B tests/native/test_ltx_base_benchmark_evidence.py
	@"$(PYTHON)" -B tests/native/test_mlxserve_local_model_probe.py
	@"$(PYTHON)" -B tests/native/test_mflux_original_layout.py
	@"$(PYTHON)" -B tests/native/test_qwen21_mflux_framework_screen.py
	@"$(PYTHON)" -B tests/native/test_qwen21_mflux_framework_evidence.py
	@"$(PYTHON)" -B tests/native/test_z_mflux_framework_screen.py
	@"$(PYTHON)" -B tests/native/test_z_private_partition_sweep.py
	@"$(PYTHON)" -B tests/native/test_z_private_partition_evidence.py
	@"$(PYTHON)" -B tests/native/test_z_mflux_framework_evidence.py
	@"$(PYTHON)" -B tests/native/test_flux9_mflux_quant_screen.py
	@"$(PYTHON)" -B tests/native/test_flux9_framework_screen.py
	@"$(PYTHON)" -B tests/native/test_flux9_current_framework_screen.py
	@"$(PYTHON)" -B tests/native/test_flux9_current_framework_evidence.py
	@"$(PYTHON)" -B tests/native/test_flux9_hybrid_gate.py
	@"$(PYTHON)" -B tests/native/test_flux_coreml_checkpoint.py
	@"$(PYTHON)" -B tests/native/test_flux_coreml_manifest_compile.py
	@"$(PYTHON)" -B tests/native/test_flux9_mflux_quant_evidence.py
	@"$(PYTHON)" -B tests/native/test_flux9_affine_pack.py
	@"$(PYTHON)" -B tests/native/test_flux9_matched_affine_screen.py
	@"$(PYTHON)" -B tests/native/test_mflux_cow_text_layout.py
	@"$(PYTHON)" -B tests/native/test_mflux_weight_coverage.py
	@"$(PYTHON)" -B tests/native/test_qwen_native_cohort_evidence.py
	@"$(PYTHON)" -B tests/native/test_process_tree_async_writer.py
	@"$(PYTHON)" -B tests/native/test_process_tree_async_live.py
	@"$(PYTHON)" -B tests/native/test_ltx_full_config_screen.py
	@"$(PYTHON)" -B tests/native/test_ltx_full_config_evidence.py
test-acceleration-contract: test-runtime-ane-host
	@$(MAKE) test-qwen21-runtime-host
	@"$(PYTHON)" -B tests/native/test_ane_placement.py
	@"$(PYTHON)" -B tests/native/test_runtime_ane_model_screen.py
	@"$(PYTHON)" -B tests/native/test_runtime_ane_memory.py
	@"$(PYTHON)" -B tests/native/test_runtime_lora_shared_graph_switch.py
	@"$(PYTHON)" -B tests/native/test_cli_ane_override.py
test-runtime-ane-host:
	@"$(PYTHON)" -B tests/native/test_ane_runtime_host.py
	@PYTHONPATH=tests/native "$(PYTHON)" -B -m unittest \
		test_private_ane.PrivateAneHostTests test_private_ane.PrivateAneDescriptorTests \
		test_ane_calibration test_ane_smoothquant test_ane_a8_single_pass test_async_lora_preflight
	@"$(PYTHON)" -B tests/native/test_runtime_worker_contract.py
# Explicit CPU-only integration suite; native GPU lifecycle and real checkpoint
# windows stay separate. No opt-in device flags are enabled by this target.
test-qwen21-runtime-host:
	@PYTHONPATH=tests/native "$(PYTHON)" -B tests/native/runtime_ane_integration_suite.py
# These tiny CPU fixtures link the selected native library; they never load
# checkpoints or submit Metal/ANE work. Override TURBOCIDER_TEST_NATIVE_DIR
# for an isolated build, and use the repository MLX dependency environment.
# MLX initialization still requires Metal device visibility for these CPU tests.
test-runtime-ane-cpu-bridge:
	@PYTHONPATH=tests/native "$(PYTHON)" -B -m unittest \
		test_ane_calibration_mlx test_ane_smoothquant_ffn
test-quantized-host:
	@TURBOCIDER_TEST_GPU=0 "$(PYTHON)" -B -m unittest discover -s tests/native -p 'test_gguf*.py'
	@TURBOCIDER_TEST_GPU=0 PYTHONPATH=tests/native "$(PYTHON)" -B -m unittest \
		test_private_ane.PrivateAneHostTests test_ane_runtime_packed \
		test_convrot_w8a8_math test_bf16_quantized_screen test_quantized_execution_request
test-runtime-ane: test-runtime-ane-host
	@TURBOCIDER_TEST_RUNTIME_ANE=1 "$(PYTHON)" -B tests/native/test_ane_runtime.py
test-app:
	@$(NATIVE_TEST_OUT)/turbocider-keyframe-workflow-tests
	@$(NATIVE_TEST_OUT)/turbocider-desktop-media-tests
	@$(NATIVE_TEST_OUT)/turbocider-prunavaed-app-tests
	@$(NATIVE_TEST_OUT)/turbocider-tiny-vae-app-tests
	@$(NATIVE_TEST_OUT)/turbocider-runtime-image-worker-tests
	@$(NATIVE_TEST_OUT)/turbocider-upscaler-tests
	@$(MAKE) test-reference-preparation
	@$(MAKE) test-editing-canvas
	@$(MAKE) test-playground
	@$(NATIVE_TEST_OUT)/turbocider-image-transaction-tests
	@$(NATIVE_TEST_OUT)/turbocider-ltx-worker-tests
	@$(NATIVE_TEST_OUT)/turbocider-streaming-resolution-tests
	@$(NATIVE_TEST_OUT)/turbocider-ane-library-tests
	@$(NATIVE_TEST_OUT)/turbocider-studio-variant-tests
	@$(NATIVE_TEST_OUT)/turbocider-studio-tests
	@$(NATIVE_TEST_OUT)/turbocider-history-tests
	@$(NATIVE_TEST_OUT)/turbocider-model-library-tests
	@$(NATIVE_TEST_OUT)/turbocider-library-store-tests
	@$(NATIVE_TEST_OUT)/turbocider-run-insights-tests
	@$(NATIVE_TEST_OUT)/turbocider-tensor-cache-tests
test-library:
	@build/native/turbocider-component-tests
	@build/native/turbocider-model-hub-tests
	@build/native/turbocider-lora-management-tests
	@build/native/turbocider-model-library-tests
	@build/native/turbocider-library-store-tests
	@build/native/turbocider-installation-tests
	@build/native/turbocider-library-tool-tests
	@"$(PYTHON)" tests/native/test_model_library_download.py
test-video-preview:
	@test -n "$(VIDEO)" || (echo 'VIDEO=/path/to/generated.mp4 is required'; exit 1)
	@build/native/turbocider-video-preview-tests "$(VIDEO)"
test-api:
	@build/native/turbocider-http-gateway-tests
	@"$(PYTHON)" -B tests/native/test_cli_discovery.py
	@build/native/turbocider-local-api-tests
	@"$(PYTHON)" tests/native/test_service_lifecycle.py
	@"$(PYTHON)" -B tests/native/test_service_rpc_validation.py
	@"$(PYTHON)" -B tests/native/test_service_session_reuse.py
	@"$(PYTHON)" -B tests/native/test_local_client.py
	@"$(PYTHON)" -B tests/native/test_service_installations.py
test-reference-preparation:
	@$(NATIVE_TEST_OUT)/turbocider-reference-preparation-tests
test-editing-canvas:
	@$(NATIVE_TEST_OUT)/turbocider-editing-canvas-tests
test-playground:
	@$(NATIVE_TEST_OUT)/turbocider-playground-tests
test-qwen21-runtime-activation:
	@"$(PYTHON)" -B tests/native/test_qwen21_runtime_activation.py
test-model:
	@test -n "$(MODEL)" -a -n "$(OUTPUT)" || (echo 'MODEL and OUTPUT are required'; exit 1)
	@build/native/turbocider-studio-model-tests "$(MODEL)" "$(OUTPUT)/studio"
	@build/native/turbocider self-test
	@build/native/turbocider-lifecycle-test "$(MODEL)" "$(OUTPUT)/lifecycle"
	@"$(PYTHON)" tests/native/test_service.py --model "$(MODEL)" --output "$(OUTPUT)/service"
doctor:
	@build/native/turbocider doctor
h3-quant-cache: build
	@test -n "$(MODEL)" -a -n "$(OUTPUT)" || (echo 'MODEL and OUTPUT are required'; exit 1)
	@build/native/h3-quantize-stream-cache --transformer "$(MODEL)" --shader build/native/h3_shaders.metal --output "$(OUTPUT)"

# HTTP fixture tests plus real CPU tensor contracts; no model weights.
test-comfyui:
	@"$(PYTHON)" tests/comfyui/test_gateway.py
	@"$(COMFYUI_PYTHON)" tests/comfyui/test_nodes.py

.PHONY: test-lan-web
test-lan-web:
	@TURBOCIDER_APP_TARGETS=lan-web bash tools/native/build_app.sh
	@"$${TURBOCIDER_BUILD_OUTPUT_DIR:-$${TURBOCIDER_NATIVE_OUT:-build/native}}/turbocider-lan-web-tests" \
		assets/mini-apps/people-studio assets/web-studio

.PHONY: test-mini-apps
test-mini-apps:
	@TURBOCIDER_APP_TARGETS=mini-apps bash tools/native/build_app.sh
	@set -eu; work="$$(mktemp -d)"; trap 'rm -rf "$$work"' EXIT; \
		"$(PYTHON)" tools/mini-apps/pack.py examples/mini-apps/image-sample "$$work/image-sample.tcapp"; \
		"$${TURBOCIDER_BUILD_OUTPUT_DIR:-$${TURBOCIDER_NATIVE_OUT:-build/native}}/turbocider-mini-app-tests" \
			assets/mini-apps/people-studio "$$work/image-sample.tcapp"

.PHONY: test-pose-studio test-pose-studio-ui
test-pose-studio:
	@TURBOCIDER_APP_TARGETS=pose-studio bash tools/native/build_app.sh
	@"$${TURBOCIDER_BUILD_OUTPUT_DIR:-$${TURBOCIDER_NATIVE_OUT:-build/native}}/turbocider-pose-studio-tests" \
		assets/mini-apps/pose-studio assets/mini-apps/people-studio

test-pose-studio-ui:
	@node --test tests/integration/pose_studio_browser.cjs
