#include "../platform/apple/bridge.hpp"
#include "../platform/apple/platform.hpp"
#include "../backends/mlx.hpp"
#include "../backends/coreml.hpp"
#include "turbocider/turbocider.h"
#include <mutex>
#include <cstring>
#include "../runtime/execution.hpp"
#include "../runtime/build_identity.hpp"
#include "../workflows/image_workflows.hpp"
#include "../media/reference_preparation.hpp"
#include "../runtime/memory_accounting.hpp"
#include "../runtime/memory_execution.hpp"
#include "../runtime/streaming/audit.hpp"
#include "../runtime/streaming/preset_catalog.hpp"
#include "../runtime/streaming/preset_resolver.hpp"
#include "../runtime/streaming/public_runtime.hpp"
#include "../runtime/streaming/public_result.hpp"
#include "../runtime/streaming/public_request_validation.hpp"
#include "../runtime/streaming/resolved_request.hpp"
#include "../models/flux2/flux.hpp"
#include "../models/z_image/z_image.hpp"
#include "../models/ltx_runtime/ltx_gemma_tokenizer.h"
#include "../models/ltx_runtime/ltx_weights.h"
#include "../models/qwen21/checkpoint_recipe.hpp"
#include "../models/qwen21/encoder_convrot.hpp"
#include "../models/qwen21/memory_policy.hpp"
#include "../runtime/residency.hpp"
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
namespace tc {
std::unique_ptr<ModelSession> create_h3_candidate(
    const std::filesystem::path &);
}
struct tc_engine {
    std::string model_id;
    std::filesystem::path model_root;
    std::string execution_container = "embedded_app";
    std::unique_ptr<tc::ModelSession> session;
    std::mutex mutex;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> memory_quarantined{false};
    std::atomic<bool> streaming_quarantined{false};
    tc_engine *quarantine_next = nullptr;
    // Set only by the internal exact-layout candidate constructor. Production model
    // creation remains fail-closed for unqualified manual layouts.
    bool allow_experimental_streaming = false;
#ifdef TURBOCIDER_ENABLE_TEST_HOOKS
    // Test/calibration builds may attach an immutable catalog provider to one
    // engine. Release builds have no setter and always use the production
    // provider below.
    std::shared_ptr<tc::streaming::TestStreamingCatalogProvider>
        test_streaming_catalog_provider;
#endif
    std::optional<tc::MemoryExecutionReport> last_memory_report;
};
struct tc_coreml_ffn {
    std::unique_ptr<tc::HybridSession> session;
    std::mutex mutex;
};
namespace {
using tc::configure_streams;
using tc::DeviceLease;
// Intentionally never destroyed: unknown GPU completion retains the complete
// engine, including cancellation storage, model weights and streaming owners.
std::atomic<bool> streaming_process_quarantined{false};
std::atomic<tc_engine *> quarantined_engines{nullptr};
void require_streaming_process_healthy() {
    tc::require(!streaming_process_quarantined.load(std::memory_order_acquire),
                "streaming_process_quarantined: GPU drain incomplete; restart the process");
}
bool observe_streaming_quarantine(tc_engine *engine) noexcept {
    if (!engine || !engine->session || !engine->session->streaming_quarantined())
        return false;
    engine->streaming_quarantined.store(true, std::memory_order_release);
    streaming_process_quarantined.store(true, std::memory_order_release);
    return true;
}
void propagate_streaming_quarantine(tc_engine *engine, const char *primary) {
    if (observe_streaming_quarantine(engine))
        throw std::runtime_error(std::string("streaming_process_quarantined: primary: ") +
            primary + "; GPU drain incomplete; restart the process");
}
char *copy(const std::string &s) {
    auto p = strdup(s.c_str());
    if (!p)
        throw std::bad_alloc();
    return p;
}
int fail(char **error, const std::exception &e) {
    if (error)
        *error = strdup(e.what());
    return dynamic_cast<const tc::Cancelled *>(&e) ? 2 : 1;
}

std::string progress_json(uint64_t sequence, const std::string &phase,
                          int current, int total, tc::Clock::time_point begin) {
    return tc::json(@{
        @"sequence" : @(sequence),
        @"phase" : @(phase.c_str()),
        @"completed" : @(current),
        @"total" : @(total),
        @"elapsed_seconds" :
            @(std::chrono::duration<double>(tc::Clock::now() - begin).count())
    });
}

tc::streaming::StreamingDeviceIdentity streaming_device_identity() {
    const auto device = tc::device_info();
    const auto version = NSProcessInfo.processInfo.operatingSystemVersion;
    const std::string os_family = "macOS-" +
        std::to_string(version.majorVersion) + "." +
        std::to_string(version.minorVersion);
    return {
        device.gpu,
        device.gpu + "/" + std::to_string(device.physical_memory),
        os_family,
        device.physical_memory,
    };
}

using ResolvedStreamingExecution =
    std::shared_ptr<const tc::streaming::ResolvedRequestExecution>;

ResolvedStreamingExecution resolve_public_streaming_locked(
        tc_engine &engine, tc::Request request) {
    tc::require(engine.session != nullptr, "streaming_engine_unavailable");
#ifdef TURBOCIDER_ENABLE_TEST_HOOKS
    const auto &catalog_provider = engine.test_streaming_catalog_provider
        ? static_cast<const tc::streaming::StreamingCatalogProvider &>(
              *engine.test_streaming_catalog_provider)
        : tc::streaming::production_streaming_catalog_provider();
#else
    const auto &catalog_provider =
        tc::streaming::production_streaming_catalog_provider();
#endif
    tc::streaming::PublicStreamingCoordinator coordinator(
        *engine.session, engine.model_id, engine.execution_container,
        catalog_provider);
    auto preflight = coordinator.preflight(request);
    auto plan =
        tc::make_plan_after_public_streaming_preflight(request);
    request = std::move(plan.request);
    return coordinator.resolve_normalized(
        std::move(request), streaming_device_identity(),
        std::move(preflight));
}

void revalidate_public_streaming_locked(
        tc_engine &engine,
        const tc::streaming::ResolvedRequestExecution &execution) {
    tc::require(engine.session != nullptr, "streaming_engine_unavailable");
#ifdef TURBOCIDER_ENABLE_TEST_HOOKS
    const auto &catalog_provider = engine.test_streaming_catalog_provider
        ? static_cast<const tc::streaming::StreamingCatalogProvider &>(
              *engine.test_streaming_catalog_provider)
        : tc::streaming::production_streaming_catalog_provider();
#else
    const auto &catalog_provider =
        tc::streaming::production_streaming_catalog_provider();
#endif
    tc::streaming::PublicStreamingCoordinator coordinator(
        *engine.session, engine.model_id, engine.execution_container,
        catalog_provider);
    coordinator.revalidate(execution, streaming_device_identity());
}

NSDictionary *streaming_resolution_dictionary(
        const tc::streaming::ResolvedRequestExecution &execution) {
    const auto &selection = execution.selection;
    const auto &record = selection.record;
    return @{
        @"schema_version" : @1,
        @"status" : @"resolved",
        @"request_digest" : @(execution.request_digest.c_str()),
        @"resolution_digest" : @(selection.resolution_digest.c_str()),
        @"catalog_revision" : @(record.catalog_revision.c_str()),
        @"requested_selector" :
            tc::streaming_selector_dictionary(selection.requested_selector),
        @"exact_selector" :
            tc::streaming_selector_dictionary(selection.exact_selector),
        @"selection" : @{
            @"preset_id" : @(record.id.c_str()),
            @"preset_revision" : @(record.revision),
            @"record_digest" : @(record.canonical_record_digest.c_str()),
            @"release_channel" : @(record.release.channel.c_str()),
            @"target_request_memory_bytes" :
                @(*selection.exact_selector.target_request_memory_bytes),
            @"calibrated_request_bytes" :
                @(record.calibration.calibrated_request_bytes),
            @"memory_scope" : @(record.calibration.scope.c_str()),
            @"layout_digest" : @(execution.model_snapshot->layout().digest.c_str()),
            @"component_policy_revision" :
                @(record.plan.component_policy_revision.c_str()),
            @"execution_container" :
                @(record.workload.execution_container.c_str()),
        },
        @"identity" : @{
            @"source_digest" : @(
                tc::streaming::streaming_source_identity_digest(
                    execution.probe->source_identity()).c_str()),
            @"runtime_digest" : @(
                tc::streaming::streaming_runtime_identity_digest(
                    execution.probe->runtime_identity()).c_str()),
            @"device_digest" : @(
                tc::streaming::streaming_device_identity_digest(
                    selection.device).c_str()),
        },
    };
}

std::unique_ptr<tc::MemoryExecutionContext> prepare_memory_execution(
        tc::ModelSession &session, tc::ExecutionPlan &plan, bool parent_mlx) {
    if (!plan.memory_policy || !plan.memory_policy->enabled) return nullptr;
    tc::streaming::audit_increment(
        tc::streaming::AuditCounter::FrameworkHooks);
    auto &policy = *plan.memory_policy;
    tc::MemoryCapabilityResolution capability;
    const auto device = tc::device_info();
    tc::MemoryDeviceIdentity identity{
        device.gpu, tc::memory_runtime_revision()};
    capability = tc::preflight_memory_capability(
        session, plan, identity,
        tc::production_memory_capability_registry());
    if (parent_mlx) tc::mx::synchronize();
    // A constrained request cannot inherit an unaccounted resident session.
    // Start from a clean model/cache boundary; retained constrained sessions
    // can be reintroduced once their backings participate in the ledger.
    tc::streaming::audit_increment(
        tc::streaming::AuditCounter::CacheClearOrUnloadCalls);
    session.unload();
    if (parent_mlx) {
        tc::streaming::audit_increment(
            tc::streaming::AuditCounter::CacheClearOrUnloadCalls);
        tc::mx::clear_cache();
    }
    const auto observation = tc::observe_process_memory();
    tc::require(observation.available,
                "memory_observation_unreliable: process footprint is unavailable");
    const auto swap_baseline = tc::observe_swap_activity();
    tc::require(swap_baseline.available,
                "memory_observation_unreliable: system swap counters are unavailable");
    auto compiled = tc::authorize_memory_capability(
        plan, capability, observation.process_footprint_bytes);
    tc::require(policy.planned_upper_bytes >
                    observation.process_footprint_bytes,
                "memory_budget_too_small: planned request envelope does not "
                "cover the clean process baseline");
    tc::require(observation.process_footprint_bytes <=
                    policy.planned_upper_bytes &&
                    policy.non_denoiser_reserve_bytes <=
                        policy.planned_upper_bytes -
                            observation.process_footprint_bytes,
                "memory_budget_too_small: process baseline and non-denoiser "
                "reserve exhaust the effective budget");
    const uint64_t runtime_denoiser_budget =
        policy.planned_upper_bytes - observation.process_footprint_bytes -
        policy.non_denoiser_reserve_bytes;
    tc::require(runtime_denoiser_budget > 0,
                "memory_budget_too_small: no denoiser budget remains after "
                "the process baseline and component reserve");
    policy.denoiser_budget_bytes = std::min(
        policy.denoiser_budget_bytes, runtime_denoiser_budget);
    plan.request.memory_budget_bytes = policy.denoiser_budget_bytes;
    plan.request.memory_constrained.denoiser_budget_bytes =
        policy.denoiser_budget_bytes;
    // Re-run the existing model-specific minimum/route validation against
    // the runtime-adjusted sub-budget before any checkpoint allocation.
    tc::module_for(plan.request.model).validate(plan.request);
    policy.admission_state = "admitted";
    policy.enforcement_scope =
        "process_footprint_boundaries+swapout_delta+streamed_denoiser_v1";
    return std::make_unique<tc::MemoryExecutionContext>(
        policy, std::move(compiled), observation, tc::ProcessMemoryObserver{},
        swap_baseline, [] { return tc::observe_swap_activity(); });
}

void drain_memory_execution(tc::ModelSession &session,
                            tc::MemoryExecutionContext &execution) {
    const auto result = session.drain_memory_completions(
        execution, std::chrono::seconds(30));
    tc::require(result.completed && result.pending_after == 0,
                "memory_lifetime_violation: completion drain failed" +
                    (result.failure.empty() ? std::string{} :
                     std::string(": ") + result.failure));
    // First-generation constrained candidates retain no request-external
    // model or allocator cache.  Teardown happens only after the backend has
    // proved all submitted GPU work complete, while the context is still
    // bound so release hooks can close their ledger leases.
    tc::streaming::audit_increment(
        tc::streaming::AuditCounter::CacheClearOrUnloadCalls);
    session.unload();
    const auto mailbox = execution.drain_completion_mailbox();
    tc::require(mailbox.ok(),
                "memory_lifetime_violation: completion mailbox drain failed" +
                    (mailbox.failure.empty() ? std::string{} :
                     std::string(": ") + mailbox.failure));
    const auto snapshot = execution.admission().snapshot();
    tc::require(snapshot.pending_release_count == 0 &&
                    execution.scheduler().pending_count() == 0 &&
                    execution.scheduler().outstanding_completion_count() == 0 &&
                    snapshot.reservation_count == 0 &&
                    snapshot.storage_count == 0 &&
                    snapshot.unknown_bytes == 0,
                "memory_lifetime_violation: completion drain left accounted resources");
}

void finalize_memory_failure(tc_engine *engine,
                             tc::ModelSession *session,
                             tc::MemoryExecutionContext *execution,
                             std::string reason) noexcept {
    if (!execution || execution->finished()) return;
    auto disposition = execution->finalize_failure(std::move(reason));
    if (disposition == tc::MemoryFailureDisposition::NeedsGpuDrain) {
        if (!session) {
            disposition = execution->complete_failure_cleanup(
                false, "GPU completion drain is unavailable");
        } else {
            try {
                drain_memory_execution(*session, *execution);
                disposition = execution->complete_failure_cleanup(true);
            } catch (const std::exception &cleanup) {
                disposition = execution->complete_failure_cleanup(
                    false, cleanup.what());
                try {
                    tc::streaming::audit_increment(
                        tc::streaming::AuditCounter::CacheClearOrUnloadCalls);
                    session->unload();
                } catch (...) {
                }
            } catch (...) {
                disposition = execution->complete_failure_cleanup(
                    false, "unknown completion drain failure");
                try {
                    tc::streaming::audit_increment(
                        tc::streaming::AuditCounter::CacheClearOrUnloadCalls);
                    session->unload();
                } catch (...) {
                }
            }
        }
    }
    if (engine && disposition != tc::MemoryFailureDisposition::Clean)
        engine->memory_quarantined.store(true, std::memory_order_release);
    if (engine && execution && execution->finished()) {
        try {
            if (!engine->last_memory_report)
                engine->last_memory_report = execution->take_report();
        } catch (...) {
            /* Preserve the primary runtime error and quarantine decision. A
             * report is diagnostic evidence, never a success condition. */
        }
    }
}

} // namespace

char *tc_runtime_build_identity(void) { return strdup(tc::runtime_build_identity()); }

uint32_t tc_abi_version(void) {
    return 1;
}
#ifdef TURBOCIDER_ENABLE_AUDIT_COUNTERS
extern "C" void tc_streaming_audit_reset(void) {
    tc::streaming::audit_reset();
}

extern "C" int tc_streaming_audit_snapshot_json(
        char **result, char **error) {
    if (result) *result = nullptr;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(result, "missing streaming audit result pointer");
            const auto snapshot = tc::streaming::audit_snapshot();
            *result = copy(tc::json(@{
                @"format": @"turbocider-streaming-audit-snapshot-v1",
                @"new_framework_hooks": @(snapshot.framework_hooks),
                @"new_memory_probes": @(snapshot.memory_probes),
                @"new_worker_threads": @(snapshot.worker_threads),
                @"new_pool_allocations": @(snapshot.pool_allocations),
                @"new_cache_clear_or_unload_calls":
                    @(snapshot.cache_clear_or_unload_calls),
                @"steady_framework_allocations":
                    @(snapshot.steady_framework_allocations),
                @"steady_framework_thread_creates":
                    @(snapshot.steady_framework_thread_creates)
            }));
            return 0;
        } catch (const std::exception &exception) {
            return fail(error, exception);
        } catch (...) {
            if (error) *error = strdup("unknown streaming audit error");
            return 1;
        }
    }
}
#endif
void tc_string_free(char *s) {
    free(s);
}
int tc_coreml_ffn_create(const char *manifest, const char *checkpoint,
                         int minimum_rows, int warmups,
                         tc_coreml_ffn **bridge, char **error) {
    if (bridge)
        *bridge = nullptr;
    if (error)
        *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(manifest && checkpoint && bridge,
                        "missing Core ML FFN manifest/checkpoint or output handle");
            tc::require(minimum_rows > 0 && minimum_rows <= 8192,
                        "invalid Core ML FFN minimum row count");
            tc::require(warmups >= 0 && warmups <= 8,
                        "invalid Core ML FFN warmup count");
            require_streaming_process_healthy();
            configure_streams();
            auto value = std::make_unique<tc_coreml_ffn>();
            std::atomic<bool> cancelled{false};
            tc::Event event = [](const std::string &, int, int) {};
            value->session = std::make_unique<tc::HybridSession>(
                std::filesystem::path(manifest), std::filesystem::path{}, minimum_rows,
                event, cancelled, warmups, std::filesystem::path(checkpoint));
            *bridge = value.release();
            return 0;
        } catch (const std::exception &exception) {
            return fail(error, exception);
        } catch (...) {
            if (error)
                *error = strdup("unknown Core ML FFN creation error");
            return 1;
        }
    }
}
int tc_coreml_ffn_predict(tc_coreml_ffn *bridge, int block,
                          const uint16_t *input, int rows,
                          uint16_t *output, char **error) {
    if (error)
        *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(bridge && bridge->session && input && output,
                        "missing Core ML FFN bridge or buffer");
            tc::require(bridge->session->mlp_output_kind.empty(),
                        "Core ML FFN C ABI only supports final FFN output, not gate/up intermediates");
            std::lock_guard<std::mutex> lock(bridge->mutex);
            require_streaming_process_healthy();
            auto metrics = bridge->session->metrics();
            tc::require(rows > 0 && rows <= metrics.bucket,
                        "Core ML FFN request exceeds the manifest row bucket");
            tc::require(block >= 0 && block < metrics.block_count,
                        "Core ML FFN block index is out of range");
            // `input` contains IEEE FP16 bit patterns.  The iterator
            // constructor would numerically convert each uint16_t value to
            // FP16 (for example 0x3400 -> 13312) instead of reinterpreting the
            // bits.  Wrap the caller-owned storage explicitly for the
            // duration of this synchronous prediction.
            auto value = tc::Tensor(
                const_cast<uint16_t *>(input), {1, rows, metrics.hidden},
                tc::mx::float16, [](void *) {});
            if (rows < metrics.bucket)
                value = tc::mx::concatenate(
                    {value, tc::mx::zeros({1, metrics.bucket - rows, metrics.hidden},
                                         tc::mx::float16)},
                    1);
            tc::mx::eval(value);
            auto prediction = bridge->session->predict(block, value);
            prediction = tc::slice_axis(prediction, 1, 0, rows);
            tc::mx::eval(prediction);
            std::memcpy(output, prediction.data<tc::mx::float16_t>(),
                        size_t(rows) * size_t(metrics.hidden) * sizeof(uint16_t));
            return 0;
        } catch (const std::exception &exception) {
            return fail(error, exception);
        } catch (...) {
            if (error)
                *error = strdup("unknown Core ML FFN prediction error");
            return 1;
        }
    }
}
int tc_coreml_ffn_metrics_json(tc_coreml_ffn *bridge, char **result, char **error) {
    if (result)
        *result = nullptr;
    if (error)
        *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(bridge && bridge->session && result,
                        "missing Core ML FFN bridge or result pointer");
            std::lock_guard<std::mutex> lock(bridge->mutex);
            *result = copy(tc::json(tc::to_dictionary(bridge->session->metrics())));
            return 0;
        } catch (const std::exception &exception) {
            return fail(error, exception);
        } catch (...) {
            if (error)
                *error = strdup("unknown Core ML FFN metrics error");
            return 1;
        }
    }
}
void tc_coreml_ffn_free(tc_coreml_ffn *bridge) {
    delete bridge;
}
char *tc_system_json(void) {
    @autoreleasepool {
        try {
            return copy(tc::json(tc::system_info()));
        } catch (...) {
            return strdup("{\"error\":\"system probe failed\"}");
        }
    }
}
char *tc_models_json(void) {
    @autoreleasepool {
        try {
            return copy(tc::json(tc::to_dictionary(tc::describe_modules())));
        } catch (...) {
            return strdup("{}");
        }
    }
}
char *tc_workflows_json(void) {
    @autoreleasepool {
        try { return copy(tc::json(tc::image_workflows_catalog())); }
        catch (...) { return strdup("{\"error\":\"image workflow catalog unavailable\"}"); }
    }
}
int tc_workflow_request_json(const char *input, char **out, char **error) {
    if (out) *out = nullptr;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(out && input, "missing workflow input or output pointer");
            tc::require(strlen(input) <= 1048576, "workflow input exceeds 1 MiB");
            *out = copy(tc::json(tc::image_workflow_request(tc::parse_json(input))));
            return 0;
        } catch (const std::exception &e) { return fail(error, e); }
        catch (...) {
            if (error) *error = strdup("unknown image workflow error");
            return 1;
        }
    }
}
int tc_reference_image_render(const char *source, const char *preset, char **metadata,
                              uint8_t **png, uint64_t *png_bytes, char **error) {
    if (metadata) *metadata = nullptr;
    if (png) *png = nullptr;
    if (png_bytes) *png_bytes = 0;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(source && preset && metadata && png && png_bytes,
                        "missing reference preparation input or output pointer");
            tc::require(strlen(source) <= 1048576 && strlen(preset) <= 64,
                        "reference preparation argument is too long");
            const auto prepared = tc::prepare_reference_image(source, preset);
            std::unique_ptr<char, decltype(&std::free)> description(
                copy(tc::json(tc::reference_preparation_metadata(prepared))), &std::free);
            tc::require(bool(description), "cannot allocate reference preparation metadata");
            std::unique_ptr<uint8_t, decltype(&std::free)> bytes(nullptr, &std::free);
            if (!prepared.png.empty()) {
                bytes.reset(static_cast<uint8_t *>(std::malloc(prepared.png.size())));
                tc::require(bool(bytes), "cannot allocate prepared PNG");
                std::memcpy(bytes.get(), prepared.png.data(), prepared.png.size());
            }
            *metadata = description.release();
            *png = bytes.release();
            *png_bytes = prepared.png.size();
            return 0;
        } catch (const std::exception &e) { return fail(error, e); }
        catch (...) {
            if (error) *error = strdup("unknown reference preparation error");
            return 1;
        }
    }
}
void tc_buffer_free(uint8_t *bytes) { std::free(bytes); }
int tc_image_prepare_json(const char *input, char **out, char **error) {
    if (out) *out = nullptr;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(input && out, "missing image preparation input or output pointer");
            tc::require(strlen(input) <= 1048576, "image preparation input exceeds 1 MiB");
            *out = copy(tc::json(tc::prepare_image_file(tc::parse_json(input))));
            return 0;
        } catch (const std::exception &e) { return fail(error, e); }
        catch (...) {
            if (error) *error = strdup("unknown image preparation error");
            return 1;
        }
    }
}
int tc_plan_json(const char *r, char **out, char **error) {
    if (out)
        *out = nullptr;
    if (error)
        *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(out, "missing output pointer");
            *out = copy(tc::json(
                tc::to_dictionary(tc::make_plan(tc::request_from_json(tc::parse_json(r))))));
            return 0;
        } catch (const std::exception &e) {
            return fail(error, e);
        } catch (...) {
            if (error)
                *error = strdup("unknown native error");
            return 1;
        }
    }
}
int tc_plan_for_installation_json(const char *r, const char *model_root, char **out, char **error) {
    if (out) *out = nullptr;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(r && out && model_root && *model_root, "missing installed plan inputs");
            auto request = tc::request_from_json(tc::parse_json(r));
            if ((request.model == "flux2-klein-4b" || request.model == "flux2-klein-9b") &&
                request.residency == "streamed") {
                auto plan = tc::make_plan(request);
                (void)tc::validate_flux_streamed_installation(plan, model_root, tc::device_info().physical_memory);
                *out = copy(tc::json(tc::to_dictionary(plan)));
                return 0;
            }
            if (request.model == "z-image-turbo" && request.residency == "streamed") {
                const auto plan = tc::make_plan(request);
                tc::validate_z_image_streamed_installation(plan.request, model_root);
                *out = copy(tc::json(tc::to_dictionary(plan)));
                return 0;
            }
            if (request.model != "qwen-image-2.1") return tc_plan_json(r, out, error);
            namespace qwen = tc::qwen21;
            const std::filesystem::path root(model_root);
            const auto dit = qwen::transformer_checkpoint_source(root);
            const auto encoder = qwen::encoder_checkpoint_source(root);
            const auto vae = root / "vae/qwen_image_2.1_vae_bf16.safetensors";
            tc::require(std::filesystem::is_regular_file(vae) &&
                        std::filesystem::is_regular_file(root / "processor/tokenizer.json"),
                        "missing Qwen21 VAE or tokenizer");
            if (request.residency == "streamed") {
                tc::require(dit.extension() == ".safetensors" && encoder.extension() == ".safetensors" &&
                                (qwen::convrot_checkpoint(dit) || qwen::convrot_encoder_checkpoint(encoder)),
                            "Qwen21 ConvRot streaming needs original safetensors and at least one ConvRot component");
            }
            const auto variant = qwen::turbo_checkpoint(dit) ? "qwen-image-2.1-turbo" : "qwen-image-2.1";
            tc::require(request.model_variant == "auto" || request.model_variant == variant,
                        "Qwen21 requested model variant differs from the selected installation");
            request.model_variant = variant;
            auto plan = tc::make_plan(request);
            const bool w8a8 = tc::convrot_w8a8_available();
            qwen::validate_checkpoint_recipe(plan.request, dit, w8a8);
            const bool people = qwen::streamed_people_request(plan.request);
            if (people)
                qwen::validate_people_stream_sources(qwen::convrot_checkpoint(dit), qwen::convrot_encoder_checkpoint(encoder), w8a8);
            qwen::apply_installed_gpu_budget(plan, qwen::convrot_checkpoint(dit) ||
                qwen::convrot_encoder_checkpoint(encoder), dit, encoder, vae);
            if (qwen::plain_gpu_reference_route(plan.request) && !plan.request.streaming.active())
                qwen::validate_installed_budget(plan, tc::device_info().physical_memory);
            NSMutableDictionary *result = [tc::to_dictionary(plan) mutableCopy];
            result[@"model_variant"] = @(variant);
            result[@"requested_references"] = @(plan.request.inputs.size());
            result[@"structural_max_references"] = @(qwen::max_edit_references);
            if (people || (qwen::plain_gpu_reference_route(plan.request) && !plan.request.streaming.active())) {
                result[@"system_reserve_bytes"] = @(qwen::installed_system_reserve);
                result[@"physical_memory_bytes"] = @(tc::device_info().physical_memory);
            }
            *out = copy(tc::json(result));
            return 0;
        } catch (const std::exception &e) { return fail(error, e); }
        catch (...) { if (error) *error = strdup("unknown installed plan error"); return 1; }
    }
}
static int streaming_options_for_container(const char *r, const char *container, char **out, char **error) {
    if (out)
        *out = nullptr;
    if (error)
        *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(out, "missing output pointer");
            const auto request = tc::request_from_json(tc::parse_json(r));
            tc::streaming::validate_public_streaming_request(request);
            const auto &selector = *request.streaming_selector;
            const auto device = tc::device_info();
            const std::string device_class = device.gpu + "/" +
                std::to_string(device.physical_memory);
            const auto &catalog =
                tc::streaming::production_streaming_preset_catalog();
            const bool catalog_empty = catalog.records.empty();
            NSMutableArray *targets = [NSMutableArray array];
            for (const uint64_t target : tc::public_streaming_targets) {
                tc::streaming::PresetResolveQuery query;
                query.workload = tc::streaming::basic_streaming_workload(
                    request, device_class, container);
                query.target_request_memory_bytes = target;
                query.physical_memory_bytes = device.physical_memory;
                if (selector.selection && *selector.selection == "preset" &&
                    selector.target_request_memory_bytes &&
                    target == *selector.target_request_memory_bytes) {
                    query.preset_id = selector.preset_id;
                    query.preset_revision = selector.preset_revision;
                    query.catalog_revision = selector.catalog_revision;
                }
                const auto resolution =
                    tc::streaming::find_streaming_preset_candidate(query, catalog);
                NSMutableDictionary *entry = [@{
                    @"target_request_memory_bytes" : @(target),
                    @"status" : resolution.candidate ? @"candidate" :
                        (catalog_empty ? @"catalog_empty" : @"unavailable"),
                    @"reason_code" : resolution.candidate
                        ? @"artifact_verification_required" : @(resolution.rejection_code.c_str())
                } mutableCopy];
                if (resolution.candidate) {
                    const auto &record = *resolution.candidate;
                    entry[@"preset_id"] = @(record.id.c_str());
                    entry[@"preset_revision"] = @(record.revision);
                    entry[@"calibrated_request_bytes"] =
                        @(record.calibration.calibrated_request_bytes);
                    entry[@"memory_scope"] = @(record.calibration.scope.c_str());
                    entry[@"release_channel"] = @(record.release.channel.c_str());
                }
                [targets addObject:entry];
            }
            *out = copy(tc::json(@{
                @"schema_version" : @2,
                @"catalog_revision" : @(catalog.revision.c_str()),
                @"query_status" : catalog_empty
                    ? @"catalog_empty" : @"tentative_without_artifact_identity",
                @"execution_container" : @(container),
                @"device" : @{
                    @"gpu" : @(device.gpu.c_str()),
                    @"physical_memory_bytes" : @(device.physical_memory),
                    @"device_class" : @(device_class.c_str())
                },
                @"targets" : targets
            }));
            return 0;
        } catch (const std::exception &e) {
            return fail(error, e);
        } catch (...) {
            if (error)
                *error = strdup("unknown streaming options error");
            return 1;
        }
    }
}
int tc_streaming_options_json(const char *r, char **out, char **error) {
    return streaming_options_for_container(r, "embedded_app", out, error);
}
int tc_worker_streaming_options_json(const char *r, char **out, char **error) {
    return streaming_options_for_container(r, "cli_worker", out, error);
}
int tc_engine_create_model(const char *id, const char *path, tc_engine **engine, char **error) {
    if (engine)
        *engine = nullptr;
    if (error)
        *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(id && path && engine, "missing model id/path or output handle");
            auto &module = tc::module_for(id);
            tc::require(bool(module.create), "model executor unavailable");
            auto e = std::make_unique<tc_engine>();
            e->session = module.create(path);
            e->model_id = id;
            e->model_root =
                std::filesystem::absolute(path).lexically_normal();
            *engine = e.release();
            return 0;
        } catch (const std::exception &e) {
            return fail(error, e);
        } catch (...) {
            if (error)
                *error = strdup("unknown native error");
            return 1;
        }
    }
}
int tc_engine_create_model_worker(const char *id, const char *path,
                                  tc_engine **engine, char **error) {
    const int status = tc_engine_create_model(id, path, engine, error);
    if (!status) (*engine)->execution_container = "cli_worker";
    return status;
}
int tc_engine_create(const char *path, tc_engine **engine, char **error) {
    return tc_engine_create_model("flux2-klein-4b", path, engine, error);
}

int tc_engine_verify_streaming_sources_json(tc_engine *e, char **result_json, char **error) {
    if (result_json) *result_json = nullptr;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(e && e->session && result_json, "missing artifact verification input/output");
            std::unique_lock<std::mutex> local(e->mutex, std::try_to_lock);
            tc::require(local.owns_lock(), "engine busy");
            require_streaming_process_healthy();
            tc::require(!e->streaming_quarantined.load(), "streaming_quarantined");
            e->cancelled.store(false);
            auto lease = e->session->verify_streaming_sources(e->cancelled);
            tc::require(lease && lease->has_verified_content(), "artifact_verification_required");
            lease->revalidate_after_drain();
            tc::checkpoint(e->cancelled);
            NSMutableArray *files = [NSMutableArray array];
            for (const auto &file : lease->descriptor().files)
                [files addObject:@{@"logical_id": @(file.logical_id.c_str()),
                                   @"bytes": @(file.bytes),
                                   @"sha256": @(file.content_digest.c_str())}];
            *result_json = copy(tc::json(@{
                @"schema_version": @1, @"model": @(e->model_id.c_str()),
                @"status": @"verified", @"proof_scope": @"native_process_generation",
                @"artifact_manifest_digest": @(std::string(lease->artifact_digest()).c_str()),
                @"verification_bytes_read": @(lease->verification_bytes_read()),
                @"verification_cache_hits": @(lease->verification_cache_hits()),
                @"files": files}));
            return 0;
        } catch (const std::exception &exception) { return fail(error, exception); }
        catch (...) {
            if (error) *error = strdup("unknown artifact verification error");
            return 1;
        }
    }
}

int tc_engine_resolve_streaming_json(
        tc_engine *e, const char *request_json,
        char **result_json, char **error) {
    if (result_json) *result_json = nullptr;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(e && request_json && result_json,
                        "missing streaming resolve input/output");
            tc::require(!e->streaming_quarantined.load(
                            std::memory_order_acquire),
                        "streaming_quarantined: engine must be recreated");
            std::unique_lock<std::mutex> local(
                e->mutex, std::try_to_lock);
            tc::require(local.owns_lock(), "engine busy");
            require_streaming_process_healthy();
            auto request = tc::request_from_json(
                tc::parse_json(request_json));
            auto resolved = resolve_public_streaming_locked(
                *e, std::move(request));
            *result_json = copy(tc::json(
                streaming_resolution_dictionary(*resolved)));
            return 0;
        } catch (const std::exception &exception) {
            return fail(error, exception);
        } catch (...) {
            if (error)
                *error = strdup("unknown public streaming resolution error");
            return 1;
        }
    }
}

extern "C" int tc_engine_create_model_candidate(const char *id, const char *path,
                                                tc_engine **engine, char **error) {
    if (!id || (std::strcmp(id, "ltx-2.5-distilled") != 0 &&
                std::strcmp(id, "minimax-h3-turbo") != 0 &&
                std::strcmp(id, "z-image-turbo") != 0 &&
                std::strcmp(id, "flux2-klein-9b") != 0 &&
                std::strcmp(id, "flux2-klein-4b") != 0)) {
        if (engine) *engine = nullptr;
        if (error) *error = strdup(
            "candidate executor is restricted to LTX/H3/Z-Image/FLUX Klein development routes");
        return 1;
    }
    int status = 0;
    if (std::strcmp(id, "minimax-h3-turbo") == 0) {
        try {
            auto e = std::make_unique<tc_engine>();
            e->session = tc::create_h3_candidate(path);
            e->model_id = id;
            e->model_root =
                std::filesystem::absolute(path).lexically_normal();
            e->allow_experimental_streaming = true;
            *engine = e.release();
        } catch (const std::exception &exception) {
            status = fail(error, exception);
        } catch (...) {
            if (error) *error = strdup("unknown H3 candidate creation error");
            status = 1;
        }
    } else {
        status = tc_engine_create_model(id, path, engine, error);
    }
    if (!status && engine && *engine)
        (*engine)->allow_experimental_streaming = true;
    return status;
}
extern "C" int tc_engine_create_model_candidate_worker(
        const char *id, const char *path, tc_engine **engine, char **error) {
    const int status = tc_engine_create_model_candidate(id, path, engine, error);
    if (!status) (*engine)->execution_container = "cli_worker";
    return status;
}
#ifdef TURBOCIDER_ENABLE_TEST_HOOKS
tc::streaming::PresetPlan test_streaming_plan_from_json(
        const char *plan_json) {
    NSDictionary *root = tc::parse_json(plan_json);
    NSSet *allowed = [NSSet setWithArray:@[
        @"canonical_config", @"pass_transition", @"multi_pool_policy"
    ]];
    tc::require(root.count == allowed.count,
                "test_streaming_plan_has_missing_or_unknown_fields");
    for (NSString *key in root)
        tc::require([allowed containsObject:key],
                    "test_streaming_plan_unknown_field");
    tc::require(root[@"canonical_config"] != nil,
                "test_streaming_plan_missing_canonical_config");
    tc::require(root[@"pass_transition"] != nil &&
                    root[@"multi_pool_policy"] != nil,
                "test_streaming_plan_missing_pool_policy");
    tc::StreamingConfig config;
    tc::parse_streaming_config(
        root[@"canonical_config"], config, "test_record");
    tc::validate_streaming_config(config);
    tc::streaming::PresetPlan result;
    result.canonical_config = std::move(config);
    result.pass_transition = tc::string_value(
        root, @"pass_transition");
    result.multi_pool_policy = tc::string_value(
        root, @"multi_pool_policy");
    tc::require(!result.pass_transition.empty() &&
                    !result.multi_pool_policy.empty(),
                "test_streaming_plan_missing_pool_policy");
    return result;
}

std::string test_streaming_catalog_json_for_request(
        tc_engine &engine, tc::Request request, const char *plan_json,
        uint64_t target_request_memory_bytes, const char *catalog_revision) {
    tc::require(engine.session != nullptr, "streaming_engine_unavailable");
    tc::require(!engine.allow_experimental_streaming,
                "test_record_requires_a_public_engine");
    tc::require(catalog_revision && *catalog_revision,
                "test_record_catalog_revision_required");
    tc::require(tc::streaming::supported_streaming_target(
                    target_request_memory_bytes),
                "test_record_target_unsupported");
    tc::require(request.streaming_selector &&
                    request.streaming_selector->active(),
                "test_record_selector_required");
    tc::require(request.streaming_selector->target_request_memory_bytes &&
                    *request.streaming_selector->target_request_memory_bytes ==
                        target_request_memory_bytes,
                "test_record_target_mismatch");

    tc::streaming::validate_public_streaming_request(request);
    auto normalized = tc::make_plan_after_public_streaming_preflight(request);
    request = std::move(normalized.request);
    const auto device = streaming_device_identity();
    tc::streaming::PublicResolveInput input{
        request, device, engine.execution_container};
    auto probe = engine.session->probe_public_streaming(input);
    tc::require(probe != nullptr, "streaming_public_probe_unavailable");
    tc::require(probe->model_id() == engine.model_id &&
                    probe->workload_identity().model == engine.model_id &&
                    probe->workload_identity().execution_container ==
                        engine.execution_container,
                "streaming_probe_identity_mismatch");

    auto plan = test_streaming_plan_from_json(plan_json);
    tc::streaming::StreamingPresetRecord record;
    record.revision = 1;
    record.catalog_revision = catalog_revision;
    record.source = probe->source_identity();
    record.workload = probe->workload_identity();
    record.runtime = probe->runtime_identity();
    record.device.minimum_physical_memory_bytes =
        device.physical_memory_bytes;
    record.device.maximum_physical_memory_bytes = 0;
    record.plan = std::move(plan);
    record.plan.component_policy_revision =
        std::string(probe->component_policy_revision());
    // The test-only adapter hook accepts an empty layout digest solely to
    // discover the canonical digest. The final record is compiled again below
    // with the discovered digest, so no execution path can use the template.
    record.plan.layout_digest.clear();
    const uint64_t allowed_peak = target_request_memory_bytes -
        tc::streaming::streaming_target_margin_bytes(
            target_request_memory_bytes);
    record.calibration.complete = true;
    record.calibration.calibrated_request_bytes = allowed_peak;
    record.calibration.scope = "execution_process_tree_v1";
    record.calibration.estimator_revision =
        "tree-phys-footprint-linear-p95-v1";
    record.calibration.calibration_id = "test-record-template-v1";
    record.calibration.execution_container = engine.execution_container;
    record.calibration.evidence_digest = std::string(64, '0');
    record.calibration.confirmation_sample_count = 1;
    record.calibration.maximum_sample_gap_ns = 1;
    record.performance.rank = 1;
    record.performance.logical_read_bytes = 0;
    record.performance.profile_id = "test-record-template-v1";
    record.performance.comparison_kind = "P1_same_layout";
    record.performance.confidence_status = "TEMPLATE";
    record.performance.evidence_digest = std::string(64, '0');
    record.release.channel = "public-experimental";
    record.release.revoked = false;
    record.release.reviewed_commit = "test-record-template";
    record.release.review_digest = std::string(64, '0');

    auto snapshot = engine.session->compile_public_streaming(probe, record);
    tc::require(snapshot != nullptr,
                "streaming_public_snapshot_unavailable");
    tc::require(!snapshot->layout().stages.empty(),
                "test_record_layout_has_no_stages");
    for (const auto &stage : snapshot->layout().stages) {
        const char *transition = stage.pass_transition ==
                tc::streaming::PassTransition::reload
            ? "reload" : "carry_first_group";
        const char *pool_policy = stage.multi_pool_policy ==
                tc::streaming::MultiPoolPolicy::serial
            ? "serial" : "retain_all";
        tc::require(record.plan.pass_transition == transition,
                    "test_record_pass_transition_mismatch");
        tc::require(record.plan.multi_pool_policy == pool_policy,
                    "test_record_multi_pool_policy_mismatch");
    }
    record.plan.layout_digest = snapshot->layout().digest;
    const std::string target_name = std::to_string(
        target_request_memory_bytes / tc::streaming_gib);
    record.id = "test-" + engine.model_id + "-" + target_name + "g-" +
        record.plan.layout_digest.substr(0, 12);
    record = tc::streaming::finalize_streaming_preset_record(
        std::move(record));
    tc::streaming::validate_streaming_preset_record(
        record, catalog_revision);
    // Recompile with the complete identity. This catches a model adapter that
    // only accepts the empty-digest discovery path but cannot authorize the
    // resulting exact record.
    snapshot = engine.session->compile_public_streaming(probe, record);
    tc::require(snapshot != nullptr &&
                    snapshot->layout().digest == record.plan.layout_digest,
                "test_record_layout_recompile_mismatch");

    return tc::json(@{
        @"schema": @"turbocider-streaming-test-catalog-v1",
        @"revision": @(catalog_revision),
        @"records": @[tc::test_streaming_catalog_record_dictionary(record)]
    });
}

extern "C" int tc_engine_test_set_streaming_catalog_json(
        tc_engine *engine, const char *catalog_json, char **error) {
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(engine && engine->session && catalog_json,
                        "missing engine or test streaming catalog");
            tc::require(!engine->allow_experimental_streaming,
                        "test streaming catalog requires a public engine");
            auto catalog = tc::parse_test_streaming_catalog_json(catalog_json);
            std::unique_lock<std::mutex> local(
                engine->mutex, std::try_to_lock);
            tc::require(local.owns_lock(), "engine busy");
            require_streaming_process_healthy();
            if (!engine->test_streaming_catalog_provider)
                engine->test_streaming_catalog_provider =
                    std::make_shared<
                        tc::streaming::TestStreamingCatalogProvider>();
            engine->test_streaming_catalog_provider->install(
                std::move(catalog));
            return 0;
        } catch (const std::exception &exception) {
            return fail(error, exception);
        } catch (...) {
            if (error)
                *error = strdup(
                    "unknown test streaming catalog installation error");
            return 1;
        }
    }
}

extern "C" int tc_engine_test_build_streaming_catalog_json(
        tc_engine *engine, const char *request_json, const char *plan_json,
        uint64_t target_request_memory_bytes, const char *catalog_revision,
        char **catalog_json, char **error) {
    if (catalog_json) *catalog_json = nullptr;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(engine && request_json && plan_json &&
                            catalog_revision && catalog_json,
                        "missing test streaming record input/output");
            std::unique_lock<std::mutex> local(
                engine->mutex, std::try_to_lock);
            tc::require(local.owns_lock(), "engine busy");
            require_streaming_process_healthy();
            auto request = tc::request_from_json(
                tc::parse_json(request_json));
            *catalog_json = copy(test_streaming_catalog_json_for_request(
                *engine, std::move(request), plan_json,
                target_request_memory_bytes, catalog_revision));
            return 0;
        } catch (const std::exception &exception) {
            return fail(error, exception);
        } catch (...) {
            if (error)
                *error = strdup(
                    "unknown test streaming catalog record error");
            return 1;
        }
    }
}

extern "C" int tc_engine_test_clear_streaming_catalog(
        tc_engine *engine, char **error) {
    if (error) *error = nullptr;
    try {
        tc::require(engine && engine->session,
                    "missing engine for test streaming catalog clear");
        std::unique_lock<std::mutex> local(
            engine->mutex, std::try_to_lock);
        tc::require(local.owns_lock(), "engine busy");
        engine->test_streaming_catalog_provider.reset();
        return 0;
    } catch (const std::exception &exception) {
        return fail(error, exception);
    } catch (...) {
        if (error)
            *error = strdup(
                "unknown test streaming catalog clear error");
        return 1;
    }
}

extern "C" int tc_engine_test_streaming_drain_failure(
        tc_engine *engine, int enabled, char **error) {
    if (error) *error = nullptr;
    try {
        tc::require(engine && engine->allow_experimental_streaming,
                    "streaming drain fault requires private candidate engine");
        std::unique_lock<std::mutex> local(engine->mutex, std::try_to_lock);
        tc::require(local.owns_lock(), "engine busy");
        require_streaming_process_healthy();
        engine->session->test_set_streaming_drain_failure(enabled != 0);
        return 0;
    } catch (const std::exception &exception) { return fail(error, exception); }
    catch (...) { if (error) *error = strdup("unknown drain test fault"); return 1; }
}
extern "C" uint64_t tc_engine_test_streaming_retained_engines() {
    uint64_t count = 0;
    for (auto *entry = quarantined_engines.load(std::memory_order_acquire);
         entry; entry = entry->quarantine_next) ++count;
    return count;
}

extern "C" int tc_engine_test_ltx_exact_destroy_failures(
        tc_engine *engine, uint32_t failures, char **error) {
    if (error) *error = nullptr;
    try {
        tc::require(engine && engine->session,
                    "missing candidate engine for LTX lifecycle fault");
        tc::require(engine->allow_experimental_streaming,
                    "LTX lifecycle fault requires the private candidate engine");
        std::unique_lock<std::mutex> local(engine->mutex, std::try_to_lock);
        tc::require(local.owns_lock(), "engine busy");
        engine->session->test_set_ltx_exact_destroy_failures(failures);
        return 0;
    } catch (const std::exception &exception) {
        return fail(error, exception);
    } catch (...) {
        if (error) *error = strdup("unknown LTX lifecycle test-hook error");
        return 1;
    }
}

extern "C" int tc_engine_test_ltx_exact_cancel_first_fill(
        tc_engine *engine, char **error) {
    if (error) *error = nullptr;
    try {
        tc::require(engine && engine->session,
                    "missing candidate engine for LTX lifecycle fault");
        tc::require(engine->allow_experimental_streaming,
                    "LTX lifecycle fault requires the private candidate engine");
        std::unique_lock<std::mutex> local(engine->mutex, std::try_to_lock);
        tc::require(local.owns_lock(), "engine busy");
        engine->session->test_cancel_ltx_exact_first_fill();
        return 0;
    } catch (const std::exception &exception) {
        return fail(error, exception);
    } catch (...) {
        if (error) *error = strdup("unknown LTX lifecycle test-hook error");
        return 1;
    }
}

extern "C" uint64_t tc_engine_test_ltx_process_quarantine_count(void) {
    return static_cast<uint64_t>(
        tc::ltx_exact_process_quarantine_count_for_test());
}

extern "C" int tc_engine_test_ltx_retry_process_quarantine(char **error) {
    if (error) *error = nullptr;
    std::string failure;
    if (tc::ltx_exact_retry_process_quarantine_for_test(failure)) return 0;
    if (error)
        *error = strdup(failure.empty() ?
            "LTX process quarantine retry remains unsafe" : failure.c_str());
    return 1;
}
#endif
void tc_engine_cancel(tc_engine *e) {
    if (e)
        e->cancelled.store(true);
}
void tc_engine_free(tc_engine *e) {
    if (!e) return;
    observe_streaming_quarantine(e);
    if (streaming_process_quarantined.load(std::memory_order_acquire)) {
        auto *head = quarantined_engines.load(std::memory_order_relaxed);
        do { e->quarantine_next = head; }
        while (!quarantined_engines.compare_exchange_weak(
            head, e, std::memory_order_release, std::memory_order_relaxed));
        return;
    }
    delete e;
}
int tc_engine_generate(tc_engine *e, const char *r, tc_event_callback cb, void *ctx, char **out,
                       char **error) {
    if (out)
        *out = nullptr;
    if (error)
        *error = nullptr;
    std::unique_ptr<tc::MemoryExecutionContext> memory_execution;
    @autoreleasepool {
        try {
            tc::require(e && out, "missing engine or output");
            tc::require(!e->memory_quarantined.load(std::memory_order_acquire),
                        "memory_worker_quarantined: engine must be recreated");
            std::unique_lock<std::mutex> local(e->mutex, std::try_to_lock);
            tc::require(local.owns_lock(), "engine busy");
            require_streaming_process_healthy();
            auto request = tc::request_from_json(tc::parse_json(r));
            ResolvedStreamingExecution public_execution;
            if (request.streaming_selector &&
                request.streaming_selector->active()) {
                tc::require(!e->streaming_quarantined.load(
                                std::memory_order_acquire),
                            "streaming_quarantined: engine must be recreated");
                public_execution = resolve_public_streaming_locked(
                    *e, std::move(request));
                request = public_execution->request;
            }
            // MLX uses process-global device/allocation policy. Serialize all embeddings.
            std::unique_lock<std::mutex> global(tc::execution_mutex(), std::try_to_lock);
            tc::require(global.owns_lock(), "native GPU runtime busy");
            require_streaming_process_healthy();
            DeviceLease device_lease;
            e->cancelled.store(false);
            tc::require(public_execution || !request.streaming.active() ||
                            e->allow_experimental_streaming,
                        "streaming_layout_not_certified: exact model adapter execution is not yet qualified");
            // Preserve the dev/default hot path: sessions already compile
            // their own plan, so API preplanning is only for the explicit
            // constrained-memory add-on.
            std::optional<tc::ExecutionPlan> request_plan;
            if (request.memory_constrained.enabled) {
                request_plan = tc::make_plan(request);
                e->last_memory_report.reset();
            }
            // Candidate resolution may select a different backend/residency.
            // uses_parent_mlx needs that resolved route, while the final
            // runtime-adjusted budget is propagated after admission below.
            if (request_plan)
                request = request_plan->request;
            const bool parent_mlx = e->session->uses_parent_mlx(request);
            if (parent_mlx) {
                tc::require(tc::mx::is_available(tc::mx::Device(tc::mx::Device::gpu)),
                            "Metal GPU unavailable");
                configure_streams();
            }
            if (public_execution)
                revalidate_public_streaming_locked(
                    *e, *public_execution);
            if (request_plan) {
                memory_execution = prepare_memory_execution(
                    *e->session, *request_plan, parent_mlx);
                request = request_plan->request;
            }
            tc::ScopedMemoryExecutionBinding memory_binding(
                *e->session, memory_execution.get());
            if (memory_execution)
                memory_execution->begin_running();
            struct Drain {
                bool enabled;
                ~Drain() {
                    if (enabled && !streaming_process_quarantined.load(std::memory_order_acquire)) {
                        try {
                            tc::mx::synchronize();
                        } catch (...) {
                        }
                    }
                }
            } drain{parent_mlx};
            uint64_t seq = 0;
            auto begin = tc::Clock::now();
            tc::Event event = [&](const std::string &phase, int current, int total) {
                if (memory_execution &&
                    !memory_execution->uses_explicit_schedule() &&
                    (current == 0 || current == total))
                    memory_execution->checkpoint(phase);
                if (!(phase == "export" && current == total))
                    tc::checkpoint(e->cancelled);
                if (cb) {
                    @autoreleasepool {
                        auto s = tc::json(@{
                            @"schema_version" : @1,
                            @"sequence" : @(++seq),
                            @"phase" : @(phase.c_str()),
                            @"completed" : @(current),
                            @"total" : @(total),
                            @"elapsed_seconds" :
                                @(std::chrono::duration<double>(tc::Clock::now() - begin).count())
                        });
                        cb(s.c_str(), ctx);
                    }
                }
            };
            event.preview = [&](const std::string &path, int current, int total) {
                tc::checkpoint(e->cancelled);
                if (cb) {
                    @autoreleasepool {
                        auto s = tc::json(@{
                            @"schema_version" : @1,
                            @"sequence" : @(++seq),
                            @"phase" : @"preview",
                            @"completed" : @(current),
                            @"total" : @(total),
                            @"preview_path" : @(path.c_str()),
                            @"elapsed_seconds" :
                                @(std::chrono::duration<double>(tc::Clock::now() - begin).count())
                        });
                        cb(s.c_str(), ctx);
                    }
                }
            };
            tc::RunResult result;
            try {
                result = public_execution
                    ? e->session->generate_resolved(
                        public_execution, event, e->cancelled)
                    : e->session->generate(request, event, e->cancelled);
                if (public_execution)
                    tc::streaming::verify_and_attach_public_streaming_result(
                        *public_execution, result);
                if (memory_execution) {
                    if (memory_execution->uses_explicit_schedule()) {
                        drain_memory_execution(
                            *e->session, *memory_execution);
                        memory_execution->emit_terminal_schedule_event();
                        memory_execution->begin_draining();
                    } else {
                        memory_execution->begin_draining();
                        drain_memory_execution(
                            *e->session, *memory_execution);
                        memory_execution->checkpoint("complete");
                    }
                    memory_execution->finish_success();
                    auto report = memory_execution->take_report();
                    result.memory_admission = report.metrics;
                    result.memory_trace = report.trace;
                    e->last_memory_report = std::move(report);
                    result.plan.memory_policy = request_plan->memory_policy;
                }
            } catch (const std::exception &failure) {
                propagate_streaming_quarantine(e, failure.what());
                finalize_memory_failure(
                    e, e->session.get(), memory_execution.get(),
                    failure.what());
                throw;
            } catch (...) {
                propagate_streaming_quarantine(e, "unknown native generation failure");
                finalize_memory_failure(
                    e, e->session.get(), memory_execution.get(),
                    "unknown native generation failure");
                throw;
            }
            *out = copy(tc::json(tc::to_dictionary(result)));
            return 0;
        } catch (const std::exception &ex) {
            finalize_memory_failure(
                e, nullptr, memory_execution.get(), ex.what());
            return fail(error, ex);
        } catch (...) {
            finalize_memory_failure(
                e, nullptr,
                memory_execution.get(), "unknown native error");
            if (error)
                *error = strdup("unknown native error");
            return 1;
        }
    }
}

int tc_engine_take_last_memory_report_json(
        tc_engine *e, char **report, char **error) {
    if (report) *report = nullptr;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(e && report,
                        "missing engine or memory report output");
            std::unique_lock<std::mutex> local(
                e->mutex, std::try_to_lock);
            tc::require(local.owns_lock(), "engine busy");
            require_streaming_process_healthy();
            tc::require(e->last_memory_report.has_value(),
                        "memory_report_unavailable: no terminal constrained request report");
            const auto value = tc::json(
                tc::to_dictionary(*e->last_memory_report));
            *report = copy(value);
            e->last_memory_report.reset();
            return 0;
        } catch (const std::exception &ex) {
            return fail(error, ex);
        } catch (...) {
            if (error) *error = strdup("unknown memory report error");
            return 1;
        }
    }
}

int tc_tokenize_json(const char *path, const char *prompt, char **out, char **error) {
    if (out)
        *out = nullptr;
    if (error)
        *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(path && prompt && out, "missing tokenizer input");
            tc::Tokenizer t(std::filesystem::path(path) / "tokenizer");
            auto ids = t.prompt(prompt);
            NSMutableArray *a = [NSMutableArray array];
            for (int i : ids.ids)
                [a addObject:@(i)];
            *out = copy(tc::json(@{@"ids" : a, @"valid" : @(ids.valid)}));
            return 0;
        } catch (const std::exception &e) {
            return fail(error, e);
        } catch (...) {
            return 1;
        }
    }
}
int tc_z_image_tokenize_json(const char *path, const char *prompt, char **out, char **error) {
    if (out) *out = nullptr;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(path && prompt && out, "missing Z-Image tokenizer input");
            tc::Tokenizer tokenizer(std::filesystem::path(path) / "tokenizer");
            auto tokens = tokenizer.z_image_tokens(prompt);
            *out = copy(tc::json(@{@"valid": @(tokens.valid),
                                  @"padded": @((tokens.valid + 31) / 32 * 32), @"limit": @(tc::Tokenizer::z_image_limit)}));
            return 0;
        } catch (const std::exception &e) { return fail(error, e); }
        catch (...) { if (error) *error = strdup("unknown tokenizer error"); return 1; }
    }
}
int tc_ltx_gemma_tokenize_json(const char *tokenizer_json, const char *prompt,
                               uint32_t max_length, char **out, char **error) {
    if (out) *out = nullptr;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(tokenizer_json && prompt && out, "missing Gemma tokenizer input");
            char detail[1024] = {};
            ltx_gemma_tokenizer *tokenizer =
                ltx_gemma_tokenizer_load(tokenizer_json, detail, sizeof(detail));
            tc::require(tokenizer != nullptr, detail);
            uint32_t *ids = nullptr;
            uint8_t *mask = nullptr;
            size_t count = 0;
            int ok = ltx_gemma_tokenizer_encode(tokenizer, prompt, max_length, &ids, &mask,
                                                &count, detail, sizeof(detail));
            ltx_gemma_tokenizer_free(tokenizer);
            tc::require(ok, detail);
            NSMutableArray *id_array = [NSMutableArray arrayWithCapacity:count];
            NSMutableArray *mask_array = [NSMutableArray arrayWithCapacity:count];
            for (size_t index = 0; index < count; ++index) {
                [id_array addObject:@(ids[index])];
                [mask_array addObject:@(mask[index])];
            }
            ltx_gemma_tokenizer_ids_free(ids, mask);
            *out = copy(tc::json(@{@"ids" : id_array, @"mask" : mask_array,
                                   @"count" : @(count)}));
            return 0;
        } catch (const std::exception &e) { return fail(error, e); }
        catch (...) { if (error) *error = strdup("unknown native error"); return 1; }
    }
}
int tc_ltx_gemma_inspect_json(const char *checkpoint, char **out, char **error) {
    if (out) *out = nullptr;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(checkpoint && out, "missing Gemma checkpoint input");
            char detail[1024] = {};
            ltx_gemma_checkpoint_info info{};
            tc::require(ltx_gemma_checkpoint_inspect(checkpoint, &info, detail, sizeof(detail)), detail);
            tc::require(ltx_gemma_checkpoint_validate(&info, detail, sizeof(detail)), detail);
            *out = copy(tc::json(@{
                @"tensor_count" : @(info.tensor_count), @"vocab_size" : @(info.vocab_size),
                @"hidden_size" : @(info.hidden_size), @"intermediate_size" : @(info.intermediate_size),
                @"layers" : @(info.num_layers), @"attention_heads" : @(info.attention_heads),
                @"sliding_kv_heads" : @(info.sliding_kv_heads), @"full_kv_heads" : @(info.full_kv_heads),
                @"sliding_head_dim" : @(info.sliding_head_dim), @"full_head_dim" : @(info.full_head_dim),
                @"projection_input_dim" : @(info.projection_input_dim),
                @"projection_video_dim" : @(info.projection_video_dim),
                @"projection_audio_dim" : @(info.projection_audio_dim),
                @"attention_k_eq_v" : @(info.attention_k_eq_v != 0),
                @"quantization" : @"int8_convrot_256", @"validated" : @YES
            }));
            return 0;
        } catch (const std::exception &e) { return fail(error, e); }
        catch (...) { if (error) *error = strdup("unknown native error"); return 1; }
    }
}
static int lora_preflight(const char *model_path, const char *lora_path, float strength,
                          bool wan, char **out, char **error) {
    if (out) *out = nullptr;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(model_path && lora_path && out, "missing LoRA preflight input");
            tc::require(std::isfinite(strength) && strength > 0.0f && strength <= 4.0f,
                        "LoRA strength must be in (0, 4]");
            tc::LoRAAsset lora{lora_path, strength, "transformer"};
            auto result = wan ? tc::preflight_wan_lora(model_path, lora)
                                    : tc::preflight_ltx_lora(model_path, lora);
            *out = copy(tc::json(result));
            return 0;
        } catch (const std::exception &e) { return fail(error, e); }
        catch (...) { if (error) *error = strdup("unknown native error"); return 1; }
    }
}
int tc_ltx_lora_preflight_json(const char *model_path, const char *lora_path,
                               float strength, char **out, char **error) {
    return lora_preflight(model_path, lora_path, strength, false, out, error);
}
int tc_wan_lora_preflight_json(const char *model_path, const char *lora_path,
                              float strength, char **out, char **error) {
    return lora_preflight(model_path, lora_path, strength, true, out, error);
}
int tc_ltx_audio_preflight_json(const char *model_path, char **out, char **error) {
    if (out) *out = nullptr;
    if (error) *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(model_path && out, "missing LTX audio preflight input");
            *out = copy(tc::json(tc::preflight_ltx_audio(model_path)));
            return 0;
        } catch (const std::exception &e) { return fail(error, e); }
        catch (...) { if (error) *error = strdup("unknown native error"); return 1; }
    }
}
int tc_native_self_test(char **out, char **error) {
    if (out)
        *out = nullptr;
    if (error)
        *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(out, "missing output");
            std::lock_guard<std::mutex> lock(tc::execution_mutex());
            require_streaming_process_healthy();
            using namespace tc;
            for (auto &s : {"flux2-klein-4b", "ltx-2.5-distilled", "minimax-h3-turbo"})
                validate_recipe(model_recipe(s));
            bool rejected = false;
            try {
                validate_recipe({"bad", {{"a", {"b"}}}, false});
            } catch (...) {
                rejected = true;
            }
            require(rejected, "graph cycle/missing dependency accepted");
            auto sigmas = flux_sigmas(1024, 4);
            require(sigmas.front() == 1 && sigmas.back() == 0 && sigmas[1] > sigmas[2],
                    "bad schedule");
            configure_streams();
            auto x =
                mx::astype(mx::random::normal({4097}, mx::float32, 0.f, 1.f, mx::random::key(17)),
                           mx::bfloat16);
            auto noise = mx::astype(mx::sin(mx::astype(x, mx::float32)), mx::bfloat16);
            auto compiled_step = mx::compile(
                [](const std::vector<Tensor> &a) {
                    return std::vector<Tensor>{a[0] + a[2] * a[1]};
                },
                true);
            for (float dt : {-.25f, -.04191464f, -.71749657f, .0317f}) {
                auto step = euler_step(x, noise, dt);
                auto ref = compiled_step({x, noise, mx::astype(Tensor(dt), x.dtype())})[0];
                require(mx::all(step == ref).item<bool>(),
                        "custom Metal Euler mismatch for dt=" + std::to_string(dt));
            }
            auto y = norm(mx::reshape(mx::arange(64, mx::float32), {4, 16}));
            require(mx::max(mx::abs(mx::mean(y, -1))).item<float>() < 1e-5,
                    "normalization mismatch");
            *out = copy(json(@{
                @"passed" : @YES,
                @"checks" : @[
                    @"three_model_recipes", @"dependency_rejection", @"flux_schedule",
                    @"custom_metal_euler_bf16", @"layer_norm"
                ],
                @"system" : system_info()
            }));
            return 0;
        } catch (const std::exception &e) {
            return fail(error, e);
        } catch (...) {
            return 1;
        }
    }
}

int tc_compile_coreml_json(const char *source, const char *cache, char **out, char **error) {
    if (out)
        *out = nullptr;
    if (error)
        *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(source && cache && out, "missing compile input/output");
            *out = copy(tc::json(tc::compile_artifact(source, cache)));
            return 0;
        } catch (const std::exception &e) {
            return fail(error, e);
        } catch (...) {
            if (error)
                *error = strdup("unknown compile error");
            return 1;
        }
    }
}

int tc_engine_load(tc_engine *e, tc_event_callback cb, void *ctx, char **out, char **error) {
    if (out)
        *out = nullptr;
    if (error)
        *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(e && out, "missing engine or output");
            std::unique_lock<std::mutex> local(e->mutex, std::try_to_lock);
            tc::require(local.owns_lock(), "engine busy");
            require_streaming_process_healthy();
            std::unique_lock<std::mutex> global(tc::execution_mutex(), std::try_to_lock);
            tc::require(global.owns_lock(), "native GPU runtime busy");
            require_streaming_process_healthy();
            DeviceLease lease;
            const bool parent_mlx = e->session->uses_parent_mlx();
            if (parent_mlx)
                configure_streams();
            e->cancelled.store(false);
            auto begin = tc::Clock::now();
            uint64_t sequence = 0;
            tc::Event event = [&](const std::string &phase, int current, int total) {
                tc::checkpoint(e->cancelled);
                if (cb) {
                    @autoreleasepool {
                        auto text = progress_json(++sequence, phase, current, total, begin);
                        cb(text.c_str(), ctx);
                    }
                }
            };
            try {
                auto result = e->session->load(event, e->cancelled);
                if (parent_mlx)
                    tc::mx::synchronize();
                *out = copy(tc::json(tc::to_dictionary(result)));
            } catch (...) {
                if (parent_mlx)
                    tc::mx::synchronize();
                e->session->unload();
                if (parent_mlx)
                    tc::mx::clear_cache();
                throw;
            }
            return 0;
        } catch (const std::exception &ex) {
            return fail(error, ex);
        } catch (...) {
            if (error)
                *error = strdup("unknown load error");
            return 1;
        }
    }
}
int tc_engine_unload(tc_engine *e, char **out, char **error) {
    if (out)
        *out = nullptr;
    if (error)
        *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(e && out, "missing engine or output");
            std::unique_lock<std::mutex> local(e->mutex, std::try_to_lock);
            tc::require(local.owns_lock(), "engine busy");
            require_streaming_process_healthy();
            std::unique_lock<std::mutex> global(tc::execution_mutex(), std::try_to_lock);
            tc::require(global.owns_lock(), "native GPU runtime busy");
            require_streaming_process_healthy();
            const bool parent_mlx = e->session->uses_parent_mlx();
            if (parent_mlx) {
                configure_streams();
                tc::mx::synchronize();
            }
            e->session->unload();
            if (parent_mlx)
                tc::mx::clear_cache();
            *out = copy(tc::json(@{
                @"released" : @YES,
                @"mlx_active_bytes" : @(parent_mlx ? tc::mx::get_active_memory() : 0),
                @"scope" : parent_mlx ? @"MLX allocator; excludes OS/file cache"
                                        : @"external native backend released"
            }));
            return 0;
        } catch (const std::exception &ex) {
            return fail(error, ex);
        } catch (...) {
            if (error)
                *error = strdup("unknown unload error");
            return 1;
        }
    }
}

static int preparation_call(tc_engine *e, const char *request, int warmup, bool cache,
                            tc_event_callback cb, void *ctx, char **out, char **error) {
    if (out)
        *out = nullptr;
    if (error)
        *error = nullptr;
    std::unique_ptr<tc::MemoryExecutionContext> memory_execution;
    @autoreleasepool {
        try {
            tc::require(e && request && out, "missing preparation input");
            tc::require(!e->memory_quarantined.load(std::memory_order_acquire),
                        "memory_worker_quarantined: engine must be recreated");
            std::unique_lock<std::mutex> local(e->mutex, std::try_to_lock);
            tc::require(local.owns_lock(), "engine busy");
            require_streaming_process_healthy();
            std::optional<tc::Request> parsed_request;
            if (!cache) {
                parsed_request = tc::request_from_json(tc::parse_json(request));
                tc::require(!(parsed_request->streaming_selector &&
                                parsed_request->streaming_selector->active()),
                            "streaming_prepare_unsupported: public streaming "
                            "is resolved and executed only by generate");
                tc::require(!parsed_request->streaming.active(),
                            "streaming_layout_not_certified: exact model adapter execution is not yet qualified");
            }
            std::unique_lock<std::mutex> global(tc::execution_mutex(), std::try_to_lock);
            tc::require(global.owns_lock(), "native GPU runtime busy");
            require_streaming_process_healthy();
            DeviceLease lease;
            std::optional<tc::ExecutionPlan> request_plan;
            if (!cache) {
                if (parsed_request->memory_constrained.enabled) {
                    request_plan = tc::make_plan(*parsed_request);
                    parsed_request = request_plan->request;
                    e->last_memory_report.reset();
                }
            }
            const bool parent_mlx = cache || e->session->uses_parent_mlx(*parsed_request);
            if (parent_mlx)
                configure_streams();
            if (request_plan)
                memory_execution = prepare_memory_execution(
                    *e->session, *request_plan, parent_mlx);
            if (request_plan)
                parsed_request = request_plan->request;
            tc::ScopedMemoryExecutionBinding memory_binding(
                *e->session, memory_execution.get());
            if (memory_execution)
                memory_execution->begin_running();
            e->cancelled.store(false);
            struct Drain {
                bool enabled;
                ~Drain() {
                    if (enabled && !streaming_process_quarantined.load(std::memory_order_acquire)) {
                        try {
                            tc::mx::synchronize();
                        } catch (...) {
                        }
                    }
                }
            } drain{parent_mlx};
            auto begin = tc::Clock::now();
            uint64_t sequence = 0;
            tc::Event event = [&](const std::string &phase, int current, int total) {
                if (memory_execution &&
                    !memory_execution->uses_explicit_schedule() &&
                    (current == 0 || current == total))
                    memory_execution->checkpoint(phase);
                tc::checkpoint(e->cancelled);
                if (cb) {
                    auto text = progress_json(++sequence, phase, current, total, begin);
                    cb(text.c_str(), ctx);
                }
            };
            NSDictionary *result;
            if (cache) {
                auto value = tc::parse_json(request);
                if ([value[@"action"] isEqual:@"clear"]) {
                    tc::mx::synchronize();
                    e->session->unload();
                    tc::mx::clear_cache();
                }
                result = tc::manage_coreml_cache(value, event, e->cancelled);
            } else {
                tc::require(warmup == 0 || warmup == 1, "warmup must be 0 or 1");
                auto r = std::move(*parsed_request);
                r.dump.clear();
                tc::RunResult prepared;
                try {
                    prepared = e->session->prepare(
                        r, warmup != 0, event, e->cancelled);
                    if (memory_execution) {
                        if (memory_execution->uses_explicit_schedule()) {
                            drain_memory_execution(
                                *e->session, *memory_execution);
                            memory_execution->emit_terminal_schedule_event();
                            memory_execution->begin_draining();
                        } else {
                            memory_execution->begin_draining();
                            drain_memory_execution(
                                *e->session, *memory_execution);
                            memory_execution->checkpoint(
                                "prepare_complete");
                        }
                        memory_execution->finish_success();
                        auto report = memory_execution->take_report();
                        prepared.memory_admission = report.metrics;
                        prepared.memory_trace = report.trace;
                        e->last_memory_report = std::move(report);
                        prepared.plan.memory_policy = request_plan->memory_policy;
                    }
                } catch (const std::exception &failure) {
                    finalize_memory_failure(
                        e, e->session.get(), memory_execution.get(),
                        failure.what());
                    throw;
                } catch (...) {
                    finalize_memory_failure(
                        e, e->session.get(), memory_execution.get(),
                        "unknown native preparation failure");
                    throw;
                }
                result = tc::to_dictionary(prepared);
            }
            *out = copy(tc::json(result));
            return 0;
        } catch (const std::exception &ex) {
            finalize_memory_failure(
                e, nullptr, memory_execution.get(), ex.what());
            return fail(error, ex);
        } catch (...) {
            finalize_memory_failure(
                e, nullptr,
                memory_execution.get(), "unknown preparation error");
            if (error)
                *error = strdup("unknown preparation error");
            return 1;
        }
    }
}
int tc_engine_prepare(tc_engine *e, const char *r, int warmup, tc_event_callback cb, void *ctx,
                      char **out, char **error) {
    return preparation_call(e, r, warmup, false, cb, ctx, out, error);
}
int tc_engine_cache(tc_engine *e, const char *r, tc_event_callback cb, void *ctx, char **out,
                    char **error) {
    return preparation_call(e, r, 0, true, cb, ctx, out, error);
}

static std::atomic<bool> resource_cancelled{false};
void tc_coreml_resources_cancel() {
    resource_cancelled.store(true);
}
int tc_coreml_resources_json(const char *request, tc_event_callback cb, void *ctx, char **out,
                             char **error) {
    if (out)
        *out = nullptr;
    if (error)
        *error = nullptr;
    @autoreleasepool {
        try {
            tc::require(request && out, "missing resource request");
            auto parsed = tc::parse_json(request);
            const bool inventory = tc::string_value(parsed, @"action") == "inventory";
            std::unique_lock<std::mutex> global(tc::execution_mutex(), std::defer_lock);
            std::unique_ptr<DeviceLease> lease;
            if (!inventory) {
                tc::require(global.try_lock(), "runtime busy");
                require_streaming_process_healthy();
                lease = std::make_unique<DeviceLease>();
            }
            std::atomic<bool> inventory_cancelled{false};
            auto &cancelled = inventory ? inventory_cancelled : resource_cancelled;
            cancelled.store(false);
            auto begin = tc::Clock::now();
            uint64_t sequence = 0;
            tc::Event event = [&](const std::string &phase, int current, int total) {
                tc::checkpoint(cancelled);
                if (cb) {
                    auto text = progress_json(++sequence, phase, current, total, begin);
                    cb(text.c_str(), ctx);
                }
            };
            *out = copy(
                tc::json(tc::coreml_resources(parsed, event, cancelled)));
            return 0;
        } catch (const std::exception &e) {
            return fail(error, e);
        } catch (...) {
            if (error)
                *error = strdup("unknown resource error");
            return 1;
        }
    }
}
