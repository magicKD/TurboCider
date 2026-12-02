#include "h3_runtime_config.h"
#include "h3_internal.h"
#include "h3_audio_vae.h"
#include "h3_host.h"
#include "h3_dit.h"
#include "h3_ffmpeg.h"
#include "h3_metal.h"
#include "h3_multimodal.h"
#include "h3_safetensors.h"
#include "h3_streaming_policy.h"
#include "h3_text_encoder.h"
#include "h3_taeh3.h"
#include "h3_tokenizer.h"
#include "h3_video_encoder.h"
#include "h3_video_vae.h"
#include "h3_vision_encoder.h"
#include "../../core/memory_schedule_adapter.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static char h3_global_error[512];

static void *h3_accounted_host_malloc(
        h3_ctx *ctx, const h3_params *params, h3_host_memory_class memory_class,
        size_t bytes, const char *tag, void **memory_token) {
    if (memory_token) *memory_token = NULL;
    if (!bytes || !memory_token) {
        h3_set_error(ctx, "invalid accounted host allocation");
        return NULL;
    }
    const h3_host_memory_hooks *hooks = params->host_memory_hooks;
    if (!hooks) {
        void *pointer = malloc(bytes);
        if (!pointer) h3_set_error(ctx, "out of memory allocating %s", tag);
        return pointer;
    }
    char detail[512] = {0};
    void *token = NULL;
    if (!hooks->reserve(hooks->user, (uint32_t)memory_class,
                        (uint64_t)bytes, tag, &token,
                        detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail[0] ? detail :
                     "memory budget denied H3 host allocation");
        return NULL;
    }
    void *pointer = malloc(bytes);
    if (!pointer) {
        hooks->cancel(hooks->user, token);
        h3_set_error(ctx, "out of memory allocating %s", tag);
        return NULL;
    }
    if (!hooks->commit(
            hooks->user, token, params->memory_allocator_domain,
            (uint64_t)(uintptr_t)pointer, (uint64_t)bytes,
            params->memory_generation, detail, sizeof(detail))) {
        free(pointer);
        hooks->cancel(hooks->user, token);
        h3_set_error(ctx, "%s", detail[0] ? detail :
                     "cannot commit H3 host allocation");
        return NULL;
    }
    *memory_token = token;
    return pointer;
}

static void h3_accounted_host_free(const h3_params *params, void *pointer,
                                   void **memory_token) {
    free(pointer);
    if (memory_token && *memory_token && params->host_memory_hooks) {
        params->host_memory_hooks->release(
            params->host_memory_hooks->user, *memory_token);
        *memory_token = NULL;
    }
}

static int h3_reserve_host_envelope(
        h3_ctx *ctx, const h3_params *params, h3_host_memory_class memory_class,
        uint64_t upper_bytes, const char *tag, void **memory_token) {
    if (memory_token) *memory_token = NULL;
    if (!params->host_memory_hooks) return 1;
    char detail[512] = {0};
    if (!params->host_memory_hooks->reserve(
            params->host_memory_hooks->user, (uint32_t)memory_class,
            upper_bytes, tag, memory_token, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail[0] ? detail :
                     "memory budget denied H3 host envelope");
        return 0;
    }
    return 1;
}

static int h3_commit_host_envelope(
        h3_ctx *ctx, const h3_params *params, void **memory_token,
        uint64_t handle, uint64_t actual_bytes, int *committed) {
    if (committed) *committed = 0;
    if (!memory_token || !*memory_token || !params->host_memory_hooks)
        return 1;
    char detail[512] = {0};
    const h3_host_memory_hooks *hooks = params->host_memory_hooks;
    if (!actual_bytes || !handle || !hooks->commit(
            hooks->user, *memory_token, params->memory_allocator_domain,
            handle, actual_bytes, params->memory_generation,
            detail, sizeof(detail))) {
        if (hooks->cancel) hooks->cancel(hooks->user, *memory_token);
        *memory_token = NULL;
        h3_set_error(ctx, "%s", detail[0] ? detail :
                     "cannot commit H3 host envelope");
        return 0;
    }
    if (committed) *committed = 1;
    return 1;
}

static void h3_release_or_cancel_host_envelope(
        const h3_params *params, void **memory_token, int committed) {
    if (!memory_token || !*memory_token || !params->host_memory_hooks)
        return;
    const h3_host_memory_hooks *hooks = params->host_memory_hooks;
    if (committed) hooks->release(hooks->user, *memory_token);
    else hooks->cancel(hooks->user, *memory_token);
    *memory_token = NULL;
}

static int h3_checked_frame_bytes(int frames, int width, int height,
                                  uint64_t channels, uint64_t item_size,
                                  uint64_t *bytes) {
    if (bytes) *bytes = 0;
    if (!bytes || frames <= 0 || width <= 0 || height <= 0 ||
        !channels || !item_size) return 0;
    uint64_t value = (uint64_t)(unsigned)frames;
    const uint64_t factors[] = {
        (uint64_t)(unsigned)width,
        (uint64_t)(unsigned)height,
        channels,
        item_size,
    };
    for (size_t index = 0; index < sizeof(factors) / sizeof(*factors);
         index++) {
        if (value > UINT64_MAX / factors[index]) return 0;
        value *= factors[index];
    }
    *bytes = value;
    return 1;
}

typedef struct {
    char *text;
    size_t length;
    size_t capacity;
} h3_key;

static void h3_conditioning_cache_clear(h3_ctx *ctx) {
    if (!ctx) return;
    free(ctx->conditioning_key);
    free(ctx->conditioning_values);
    free(ctx->conditioning_tags);
    free(ctx->conditioning_video_rows);
    free(ctx->conditioning_audio_rows);
    free(ctx->conditioning_references);
    ctx->conditioning_key = NULL;
    ctx->conditioning_values = NULL;
    ctx->conditioning_tags = NULL;
    ctx->conditioning_video_rows = NULL;
    ctx->conditioning_audio_rows = NULL;
    ctx->conditioning_references = NULL;
    ctx->conditioning_tokens = 0;
    ctx->conditioning_width = 0;
    ctx->conditioning_video_elements = 0;
    ctx->conditioning_audio_elements = 0;
    ctx->conditioning_reference_count = 0;
    ctx->conditioning_present = 0;
}

void h3_cache_clear(h3_ctx *ctx) {
    if (!ctx) return;
    h3_conditioning_cache_clear(ctx);
    h3_dit_free(ctx->dit);
    ctx->dit = NULL;
    free(ctx->dit_key);
    ctx->dit_key = NULL;
    free(ctx->dit_resident_key);
    ctx->dit_resident_key = NULL;
    h3_video_vae_decoder_free(ctx->video_decoder);
    ctx->video_decoder = NULL;
    free(ctx->video_decoder_key);
    ctx->video_decoder_key = NULL;
    h3_taeh3_decoder_free(ctx->taeh3_decoder);
    ctx->taeh3_decoder = NULL;
    free(ctx->taeh3_decoder_key);
    ctx->taeh3_decoder_key = NULL;
}

void h3_cache_set_enabled(h3_ctx *ctx, int enabled) {
    if (!ctx) return;
    if (!enabled) h3_cache_clear(ctx);
    ctx->cache_enabled = enabled != 0;
}

void h3_cache_set_decoder_enabled(h3_ctx *ctx, int enabled) {
    if (!ctx) return;
    if (!enabled) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
        h3_taeh3_decoder_free(ctx->taeh3_decoder);
        ctx->taeh3_decoder = NULL;
        free(ctx->taeh3_decoder_key);
        ctx->taeh3_decoder_key = NULL;
    }
    ctx->cache_decoder_enabled = enabled != 0;
}

static int h3_decoder_cache_enabled(const h3_ctx *ctx) {
    return ctx && ctx->cache_enabled && ctx->cache_decoder_enabled;
}

void h3_cache_get_info(const h3_ctx *ctx, h3_cache_info *info) {
    if (!info) return;
    memset(info, 0, sizeof(*info));
    if (!ctx) return;
    if (ctx->conditioning_key) {
        info->embedding_entries = 1;
        info->embedding_bytes =
            ctx->conditioning_tokens * ctx->conditioning_width *
                sizeof(*ctx->conditioning_values) +
            ctx->conditioning_tokens * sizeof(*ctx->conditioning_tags) +
            ctx->conditioning_video_elements *
                sizeof(*ctx->conditioning_video_rows) +
            ctx->conditioning_audio_elements *
                sizeof(*ctx->conditioning_audio_rows);
    }
    info->prepared_dit = ctx->dit != NULL && ctx->dit_key != NULL;
    info->video_decoder = ctx->video_decoder != NULL ||
                          ctx->taeh3_decoder != NULL;
}

static int h3_key_append(h3_key *key, const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    va_list copy;
    va_copy(copy, arguments);
    int needed = vsnprintf(NULL, 0, format, copy);
    va_end(copy);
    if (needed < 0) {
        va_end(arguments);
        return 0;
    }
    size_t wanted = key->length + (size_t)needed + 1;
    if (wanted > key->capacity) {
        size_t capacity = key->capacity ? key->capacity : 256;
        while (capacity < wanted) {
            if (capacity > SIZE_MAX / 2) {
                va_end(arguments);
                return 0;
            }
            capacity *= 2;
        }
        char *grown = realloc(key->text, capacity);
        if (!grown) {
            va_end(arguments);
            return 0;
        }
        key->text = grown;
        key->capacity = capacity;
    }
    vsnprintf(key->text + key->length, key->capacity - key->length,
              format, arguments);
    va_end(arguments);
    key->length += (size_t)needed;
    return 1;
}

static int h3_key_file(h3_key *key, const char *role, const char *path) {
    if (!path) return h3_key_append(key, "|%s=none", role);
    struct stat status;
    if (stat(path, &status) != 0)
        return h3_key_append(key, "|%s=%zu:%s:missing", role,
                             strlen(path), path);
    return h3_key_append(key, "|%s=%zu:%s:%lld:%lld:%ld", role, strlen(path),
                         path, (long long)status.st_size,
                         (long long)status.st_mtimespec.tv_sec,
                         status.st_mtimespec.tv_nsec);
}

static int h3_key_environment(h3_key *key, const char *name) {
    const char *value = h3_runtime_getenv(name);
    return h3_key_append(key, "|env:%s=%zu:%s", name,
                         value ? strlen(value) : 0, value ? value : "");
}

static void h3_requested_condition_modalities(const h3_params *params,
                                              int ref2va,
                                              int *video, int *audio) {
    *video = 0;
    *audio = 0;
    if (!ref2va) {
        *video = params->first_frame != NULL || params->last_frame != NULL;
        return;
    }
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        switch (reference->kind) {
        case H3_REFERENCE_IMAGE:
            *video = 1;
            break;
        case H3_REFERENCE_VIDEO:
            *video = 1;
            if (reference->include_embedded_audio) *audio = 1;
            break;
        case H3_REFERENCE_AUDIO:
            *audio = 1;
            break;
        case H3_REFERENCE_VIDEO_AUDIO:
            *video = 1;
            *audio = 1;
            break;
        default:
            break;
        }
    }
}

static char *h3_resident_key(const char *dit_path, const char *dit_index,
                             const h3_params *params, int ref2va,
                             int video_condition, int audio_condition) {
    static const char *environment[] = {
        "H3_DIT_LAYER_POLICY", "H3_DIT_GATE_SKIP", "H3_DIT_GATE_CACHE",
        "H3_DIT_STEP_GATE_SKIP",
        "H3_TOKEN_REDUCTION", "H3_TOKEN_REDUCTION_BLOCKS",
        "H3_TOKEN_REDUCTION_EARLY", "H3_TOKEN_REDUCTION_SCALE",
        "H3_FBC_THRESHOLD", "H3_FBC_MAX_HITS",
        "H3_TEACACHE_THRESHOLD", "H3_TEACACHE_RETAIN_STEPS",
        "H3_TEACACHE_COOLDOWN_STEPS", "H3_TEACACHE_MAX_HITS",
        "H3_TEACACHE_AUDIO_THRESHOLD",
        "H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_LAYERS",
        "H3_SOL_DENSE_STEPS", "H3_SOL_DENSE_FINAL_STEPS",
        "H3_SOL_FULL_SINK", "H3_SOL_BQ64_VERIFY",
        "H3_COREML_ANE_DIR", "H3_COREML_ANE_MODEL",
        "H3_COREML_ANE_BLOCK", "H3_COREML_ANE_BLOCKS",
        "H3_COREML_ANE_GPU_FC1", "H3_COREML_ANE_GPU_FC2",
        "H3_COREML_ANE_MANIFEST", "H3_COREML_ANE_INTERMEDIATE",
        "H3_COREML_ANE_OUTPUT_SCALE", "H3_COREML_LOAD_JOBS",
        "H3_COREML_USE_COMPILED", "H3_COREML_LAZY_LOAD",
        "H3_COREML_WARMUPS", "H3_COREML_SPECIALIZE_FAST",
        "H3_COREML_RESHAPE_FREQUENT", "H3_COREML_GPU_FALLBACK",
        "H3_COREML_FORCE_GPU_FALLBACK", "H3_COREML_FALLBACK_LATCH",
        "H3_BENCH_COREML_SAME_LOADED_AB",
        "H3_BENCH_COREML_CAPTURE_BLOCK",
        "H3_COREML_QKV_DIR", "H3_COREML_QKV_BLOCKS",
        "H3_COREML_QKV_HEADS",
        "H3_PRIVATE_ANE_MLP_DIR", "H3_PRIVATE_ANE_MLP_PRECISION",
        "H3_PRIVATE_ANE_MLP_FC2_CHUNKS",
        "H3_PRIVATE_ANE_QKV_DIR", "H3_PRIVATE_ANE_QKV_BLOCKS",
        "H3_PRIVATE_ANE_QKV_HEADS", "H3_PRIVATE_ANE_QKV_PRECISION",
        "H3_PRIVATE_ANE_QKV_CHECKPOINT", "H3_BENCH_COREML_QKV_AB",
        "H3_DISABLE_FUSED_MLP", "H3_DIT_F32_FINAL",
        "H3_DISABLE_DIT_ACTIVATION_ALIAS",
        "H3_DISABLE_FUSED_PATCH_CAST", "H3_DISABLE_FUSED_PATCH_PACK",
        "H3_SCALAR_PATCH", "H3_DISABLE_FUSED_FINAL_SLICE",
        "H3_DISABLE_FUSED_FINAL_HEAD", "H3_ZERO_COPY_WEIGHTS",
        "H3_NAX", "H3_DISABLE_INT8_MLP",
        "H3_DISABLE_INT8_QKV", "H3_DISABLE_INT8_ATTENTION_OUT",
        "H3_INT8_KEEP_BF16_MLP", "H3_INT8_KEEP_BF16_QKV",
        "H3_INT8_KEEP_BF16_ATTENTION_OUT", "H3_INT8_MLP_STAGE"
    };
    h3_key key = {0};
    if (!h3_key_append(
            &key,
            "resident-v2|mode=%d|path=%zu:%s|steps=%d"
            "|shifts=%.17g,%.17g|layers=%d"
            "|reuse-core=%d|reduce=%d|row-fc2=%d|ssd-streaming=%d"
            "|ssd-pinned=%d|ssd-budget=%llu|ssd-cache=%zu:%s"
            "|condition=%d%d|slow=%d%d%d%d%d%d%d%d%d%d",
            ref2va, strlen(dit_path), dit_path, params->steps,
            params->video_flow_shift, params->audio_flow_shift,
            params->dit_layers, params->core_reuse,
            params->token_reduction, params->use_int8_row_fc2,
            params->ssd_streaming, params->ssd_pinned_prefix,
            (unsigned long long)params->ssd_memory_budget_bytes,
            params->ssd_quantized_cache_directory ?
                strlen(params->ssd_quantized_cache_directory) : 0,
            params->ssd_quantized_cache_directory ?
                params->ssd_quantized_cache_directory : "",
            video_condition, audio_condition,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer) ||
        !h3_key_file(&key, "transformer-index", dit_index)) goto failed;
    for (size_t index = 0;
         index < sizeof(environment) / sizeof(*environment); index++)
        if (!h3_key_environment(&key, environment[index])) goto failed;
    return key.text;
failed:
    free(key.text);
    return NULL;
}

static char *h3_conditioning_key(const char *prompt, const h3_params *params,
                                 int render_width, int render_height,
                                 int ref2va) {
    h3_key key = {0};
    if (!h3_key_append(&key, "mode=%d|prompt=%zu:%s", ref2va,
                       strlen(prompt), prompt)) goto failed;
    if (!ref2va && !params->first_frame && !params->last_frame) return key.text;
    if (!h3_key_append(&key, "|render=%dx%d|frames=%d|image-size=%d",
                       render_width, render_height, params->frames,
                       params->reference_image_size) ||
        !h3_key_file(&key, "first", params->first_frame) ||
        !h3_key_file(&key, "last", params->last_frame)) goto failed;
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        if (!h3_key_append(&key, "|ref=%d:%d", reference->kind,
                           reference->include_embedded_audio) ||
            !h3_key_file(&key, "media", reference->path) ||
            !h3_key_file(&key, "audio", reference->audio_path)) goto failed;
    }
    return key.text;
failed:
    free(key.text);
    return NULL;
}

static char *h3_prepared_key(const char *conditioning,
                             const h3_params *params,
                             int render_width, int render_height) {
    h3_key key = {0};
    const char *layer_policy = h3_runtime_getenv("H3_DIT_LAYER_POLICY");
    const char *gate_skip = h3_runtime_getenv("H3_DIT_GATE_SKIP");
    const char *gate_cache = h3_runtime_getenv("H3_DIT_GATE_CACHE");
    if (!layer_policy) layer_policy = "gate-ranked";
    if (!gate_skip) gate_skip = "dynamic";
    if (!gate_cache) gate_cache = "off";
    if (!h3_key_append(
            &key,
            "%s|shape=%dx%dx%d|steps=%d|shifts=%.17g,%.17g"
            "|layers=%d|reuse-core=%d|reduce=%d"
            "|row-fc2=%d|reference-rope=%d|ssd-streaming=%d"
            "|ssd-pinned=%d|ssd-budget=%llu|ssd-cache=%zu:%s"
            "|slow=%d%d%d%d%d%d%d%d%d%d|layer-policy=%zu:%s"
            "|gate-skip=%zu:%s|gate-cache=%zu:%s",
            conditioning, render_width, render_height, params->frames,
            params->steps, params->video_flow_shift,
            params->audio_flow_shift, params->dit_layers, params->core_reuse,
            params->token_reduction, params->use_int8_row_fc2,
            params->use_reference_rope,
            params->ssd_streaming,
            params->ssd_pinned_prefix,
            (unsigned long long)params->ssd_memory_budget_bytes,
            params->ssd_quantized_cache_directory ?
                strlen(params->ssd_quantized_cache_directory) : 0,
            params->ssd_quantized_cache_directory ?
                params->ssd_quantized_cache_directory : "",
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer,
            strlen(layer_policy), layer_policy, strlen(gate_skip), gate_skip,
            strlen(gate_cache), gate_cache)) {
        free(key.text);
        return NULL;
    }
    return key.text;
}

static int h3_text_embedding_copy(h3_text_embedding *destination,
                                  const h3_text_embedding *source) {
    memset(destination, 0, sizeof(*destination));
    if (!source || !source->tokens || !source->width || !source->values ||
        source->tokens > SIZE_MAX / source->width) return 0;
    size_t elements = source->tokens * source->width;
    if (elements > SIZE_MAX / sizeof(*destination->values)) return 0;
    destination->values = malloc(elements * sizeof(*destination->values));
    if (source->tags)
        destination->tags = malloc(source->tokens * sizeof(*destination->tags));
    if (!destination->values || (source->tags && !destination->tags)) {
        h3_text_embedding_free(destination);
        return 0;
    }
    memcpy(destination->values, source->values,
           elements * sizeof(*destination->values));
    if (source->tags)
        memcpy(destination->tags, source->tags,
               source->tokens * sizeof(*destination->tags));
    destination->tokens = source->tokens;
    destination->width = source->width;
    destination->gpu_stats = source->gpu_stats;
    return 1;
}

static int h3_conditioning_cache_store(
        h3_ctx *ctx, const char *key, const h3_text_embedding *text,
        const float *video, size_t video_elements,
        const float *audio, size_t audio_elements,
        const h3_layout_ref *references, size_t reference_count,
        int conditioned) {
    h3_text_embedding copy;
    if (!h3_text_embedding_copy(&copy, text)) return 0;
    float *video_copy = NULL;
    float *audio_copy = NULL;
    h3_layout_ref *reference_copy = NULL;
    char *key_copy = strdup(key);
    if (video_elements) {
        video_copy = malloc(video_elements * sizeof(*video_copy));
        if (video_copy) memcpy(video_copy, video,
                               video_elements * sizeof(*video_copy));
    }
    if (audio_elements) {
        audio_copy = malloc(audio_elements * sizeof(*audio_copy));
        if (audio_copy) memcpy(audio_copy, audio,
                               audio_elements * sizeof(*audio_copy));
    }
    if (reference_count) {
        reference_copy = malloc(reference_count * sizeof(*reference_copy));
        if (reference_copy) memcpy(reference_copy, references,
                                   reference_count * sizeof(*reference_copy));
    }
    if (!key_copy || (video_elements && !video_copy) ||
        (audio_elements && !audio_copy) ||
        (reference_count && !reference_copy)) {
        free(key_copy); free(video_copy); free(audio_copy); free(reference_copy);
        h3_text_embedding_free(&copy);
        return 0;
    }
    h3_conditioning_cache_clear(ctx);
    ctx->conditioning_key = key_copy;
    ctx->conditioning_tokens = copy.tokens;
    ctx->conditioning_width = copy.width;
    ctx->conditioning_values = copy.values;
    ctx->conditioning_tags = copy.tags;
    ctx->conditioning_video_rows = video_copy;
    ctx->conditioning_video_elements = video_elements;
    ctx->conditioning_audio_rows = audio_copy;
    ctx->conditioning_audio_elements = audio_elements;
    ctx->conditioning_references = reference_copy;
    ctx->conditioning_reference_count = reference_count;
    ctx->conditioning_present = conditioned;
    return 1;
}

static int h3_conditioning_cache_load(
        const h3_ctx *ctx, h3_text_embedding *text,
        float **video, size_t *video_elements,
        float **audio, size_t *audio_elements,
        h3_layout_ref **references, size_t *reference_count,
        int *conditioned) {
    h3_text_embedding source = {
        ctx->conditioning_tokens, ctx->conditioning_width,
        ctx->conditioning_values, {0}, ctx->conditioning_tags};
    if (!h3_text_embedding_copy(text, &source)) return 0;
    *video = NULL;
    *audio = NULL;
    *references = NULL;
    *video_elements = ctx->conditioning_video_elements;
    *audio_elements = ctx->conditioning_audio_elements;
    *reference_count = ctx->conditioning_reference_count;
    *conditioned = ctx->conditioning_present;
    if (*video_elements) {
        *video = malloc(*video_elements * sizeof(**video));
        if (*video) memcpy(*video, ctx->conditioning_video_rows,
                           *video_elements * sizeof(**video));
    }
    if (*audio_elements) {
        *audio = malloc(*audio_elements * sizeof(**audio));
        if (*audio) memcpy(*audio, ctx->conditioning_audio_rows,
                           *audio_elements * sizeof(**audio));
    }
    if (*reference_count) {
        *references = malloc(*reference_count * sizeof(**references));
        if (*references) memcpy(*references, ctx->conditioning_references,
                                *reference_count * sizeof(**references));
    }
    if ((*video_elements && !*video) || (*audio_elements && !*audio) ||
        (*reference_count && !*references)) {
        h3_text_embedding_free(text);
        free(*video); free(*audio); free(*references);
        *video = NULL; *audio = NULL; *references = NULL;
        return 0;
    }
    return 1;
}

static void h3_augment_span(float *values, size_t count, uint64_t seed) {
    h3_rng rng;
    h3_rng_seed(&rng, seed);
    for (size_t index = 0; index < count; index++)
        values[index] = 0.999f * values[index] +
                        0.001f * h3_rng_normal(&rng);
}

static int h3_augment_conditions(const h3_params *params, int ref2va,
                                 int render_width, int render_height,
                                 const h3_layout_ref *references,
                                 float *video, size_t video_elements,
                                 float *audio, size_t audio_elements) {
    size_t video_offset = 0;
    size_t audio_offset = 0;
    if (!ref2va) {
        int latent_w, latent_h;
        h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
        size_t span = (size_t)h3_video_encoder_latent_t(1) *
                      (size_t)latent_h * (size_t)latent_w / 4 * 96;
        size_t count = (size_t)(params->first_frame != NULL) +
                       (size_t)(params->last_frame != NULL);
        if (count && (span > SIZE_MAX / count || span * count != video_elements))
            return 0;
        for (size_t index = 0; index < count; index++) {
            h3_augment_span(video + video_offset, span, params->seed);
            video_offset += span;
        }
        return video_offset == video_elements && audio_elements == 0;
    }
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_layout_ref *reference = &references[index];
        if (reference->kind != H3_LAYOUT_REF_AUDIO) {
            size_t span = (size_t)reference->latent_t *
                (size_t)reference->latent_h * (size_t)reference->latent_w /
                4 * 96;
            if (span > video_elements - video_offset) return 0;
            h3_augment_span(video + video_offset, span, params->seed);
            video_offset += span;
        }
        if (reference->audio_t) {
            size_t span = (size_t)reference->audio_t * 2 * 32;
            if (span > audio_elements - audio_offset) return 0;
            h3_augment_span(audio + audio_offset, span, params->seed + 1);
            audio_offset += span;
        }
    }
    return video_offset == video_elements && audio_offset == audio_elements;
}

void h3_set_error(h3_ctx *ctx, const char *format, ...) {
    char *destination = ctx ? ctx->error : h3_global_error;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(destination, 512, format, arguments);
    va_end(arguments);
}

static int h3_dump_video_latent(h3_ctx *ctx, const float *values,
                                size_t elements, int time, int height,
                                int width) {
    const char *path = h3_runtime_getenv("H3_DUMP_VIDEO_LATENT");
    if (!path || !*path) return 1;
    if (!values || !elements || time < 1 || height < 1 || width < 1) {
        h3_set_error(ctx, "cannot dump an invalid video latent");
        return 0;
    }
    size_t spatial = (size_t)time * (size_t)height * (size_t)width;
    if (!spatial || elements % spatial || elements / spatial > UINT32_MAX) {
        h3_set_error(ctx, "video latent dump shape does not match its data");
        return 0;
    }
    FILE *stream = fopen(path, "wb");
    if (!stream) {
        h3_set_error(ctx, "cannot create video latent dump %s: %s", path,
                     strerror(errno));
        return 0;
    }
    static const char magic[8] = {'H', '3', 'L', 'A', 'T', 'F', '3', '2'};
    uint32_t shape[4] = {(uint32_t)(elements / spatial), (uint32_t)time,
                         (uint32_t)height, (uint32_t)width};
    uint64_t count = (uint64_t)elements;
    int ok = fwrite(magic, 1, sizeof(magic), stream) == sizeof(magic) &&
             fwrite(shape, sizeof(shape[0]), 4, stream) == 4 &&
             fwrite(&count, sizeof(count), 1, stream) == 1 &&
             fwrite(values, sizeof(*values), elements, stream) == elements;
    int saved_error = errno;
    if (fclose(stream) != 0) {
        ok = 0;
        saved_error = errno;
    }
    if (!ok) {
        h3_set_error(ctx, "cannot write video latent dump %s: %s", path,
                     strerror(saved_error ? saved_error : EIO));
        return 0;
    }
    fprintf(stderr,
            "h3: dumped video latent [%u,%u,%u,%u] F32 to %s\n",
            shape[0], shape[1], shape[2], shape[3], path);
    return 1;
}

static int h3_is_file(const char *path) {
    struct stat status;
    return stat(path, &status) == 0 && S_ISREG(status.st_mode);
}

static char *h3_path(const char *root, const char *relative) {
    size_t size = strlen(root) + strlen(relative) + 2;
    char *result = malloc(size);
    if (result) snprintf(result, size, "%s/%s", root, relative);
    return result;
}

static int h3_require_file(h3_ctx *ctx, const char *relative) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving model path");
        return 0;
    }
    int exists = h3_is_file(path);
    if (!exists) h3_set_error(ctx, "missing required model file: %s", path);
    free(path);
    return exists;
}

static int h3_inventory(h3_ctx *ctx, const char *relative,
                        h3_component_info *info) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving component path");
        return 0;
    }
    char detail[384];
    int ok = h3_st_inventory_dir(path, info, detail, sizeof(detail));
    if (!ok) h3_set_error(ctx, "%s", detail);
    free(path);
    return ok;
}

h3_ctx *h3_load_dir(const char *model_dir) {
    h3_global_error[0] = '\0';
    if (!model_dir || !*model_dir) {
        h3_set_error(NULL, "model directory is required");
        return NULL;
    }
    h3_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        h3_set_error(NULL, "out of memory creating H3 context");
        return NULL;
    }
    /* Preserve the original interactive-cache behavior for callers that only
     * opt into h3_cache_set_enabled().  Serving integrations can narrow this
     * before generation. */
    ctx->cache_decoder_enabled = 1;
    ctx->model_dir = strdup(model_dir);
    if (!ctx->model_dir) {
        h3_set_error(NULL, "out of memory copying model path");
        free(ctx);
        return NULL;
    }
    if (!h3_require_file(ctx, "FL2VA/transformer/config.json") ||
        !h3_require_file(ctx, "FL2VA/tokenizer/tokenizer.json") ||
        !h3_inventory(ctx, "FL2VA/text_encoder", &ctx->model.text_encoder) ||
        !h3_inventory(ctx, "FL2VA/transformer", &ctx->model.fl2va_transformer) ||
        !h3_inventory(ctx, "FL2VA/video_vae/source", &ctx->model.video_vae) ||
        !h3_inventory(ctx, "FL2VA/audio_vae", &ctx->model.audio_vae)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    /* Ref2VA is selected only by ordered-reference requests. Keep prompt-only
     * FL2VA usable while that optional 62 GiB checkpoint is not installed. */
    char *ref_index = h3_path(
        ctx->model_dir, "Ref2VA/transformer/model.safetensors.index.json");
    if (!ref_index) {
        h3_set_error(ctx, "out of memory resolving optional Ref2VA path");
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    int has_ref2va = h3_is_file(ref_index);
    free(ref_index);
    if (has_ref2va && !h3_inventory(
            ctx, "Ref2VA/transformer", &ctx->model.ref2va_transformer)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    char metal_error[256];
    if (!h3_metal_probe(&ctx->device, metal_error, sizeof(metal_error))) {
        h3_set_error(ctx, "%s", metal_error);
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    return ctx;
}

void h3_free(h3_ctx *ctx) {
    if (!ctx) return;
    h3_cache_clear(ctx);
    if (ctx->exact_dit_quarantine) {
        char detail[1024] = {0};
        if (!h3_dit_destroy(
                &ctx->exact_dit_quarantine, detail, sizeof(detail)))
            fprintf(stderr,
                    "h3: retaining unsafe exact request at context teardown: %s\n",
                    detail[0] ? detail : "drain incomplete");
    }
    free(ctx->model_dir);
    free(ctx);
}

const char *h3_last_error(const h3_ctx *ctx) {
    return ctx ? ctx->error : h3_global_error;
}

const h3_device_info *h3_device(const h3_ctx *ctx) {
    return ctx ? &ctx->device : NULL;
}

const h3_model_info *h3_model(const h3_ctx *ctx) {
    return ctx ? &ctx->model : NULL;
}

static int h3_valid_params(h3_ctx *ctx, const h3_params *params) {
    if (!params) {
        h3_set_error(ctx, "generation parameters are required");
        return 0;
    }
    if (params->gpu_options) {
        const h3_host_memory_hooks *hooks = params->host_memory_hooks;
        if (!hooks || hooks->struct_size < sizeof(*hooks) ||
            hooks->version != 1u || !hooks->reserve || !hooks->commit ||
            !hooks->cancel || !hooks->release ||
            !params->memory_allocator_domain || !params->memory_generation ||
            params->gpu_options->memory_allocator_domain !=
                params->memory_allocator_domain ||
            params->gpu_options->memory_generation !=
                params->memory_generation) {
            h3_set_error(ctx,
                "constrained H3 generation requires matching GPU and host "
                "memory hooks");
            return 0;
        }
    } else if (params->host_memory_hooks || params->memory_allocator_domain ||
               params->memory_generation) {
        h3_set_error(ctx,
            "H3 host memory hooks require constrained GPU options");
        return 0;
    }
    if (params->gpu_options && params->retain_decoded) {
        h3_set_error(ctx,
            "constrained H3 generation cannot retain decoded host buffers");
        return 0;
    }
    if (params->schedule_hooks) {
        if (!params->gpu_options ||
            !tc_memory_schedule_hooks_valid_v1(
                params->schedule_hooks)) {
            h3_set_error(ctx,
                "memory_schedule_invalid: constrained H3 generation has "
                "an unsupported schedule hook ABI");
            return 0;
        }
    }
    if (params->gpu_options && params->preview_denoise) {
        h3_set_error(ctx,
            "constrained H3 generation does not yet support preview host buffers");
        return 0;
    }
    if (params->width < 32 || params->height < 32 ||
        params->width % H3_CANVAS_MULTIPLE ||
        params->height % H3_CANVAS_MULTIPLE) {
        h3_set_error(ctx, "width and height must be multiples of 32 and at least 32");
        return 0;
    }
    if ((int64_t)params->width * params->height > H3_MAX_PIXELS) {
        h3_set_error(ctx, "canvas exceeds the released 768*1344 pixel limit");
        return 0;
    }
    if ((params->render_width == 0) != (params->render_height == 0)) {
        h3_set_error(ctx, "render width and height must be set together");
        return 0;
    }
    if (params->render_width) {
        if (params->render_width < 32 || params->render_height < 32 ||
            params->render_width % H3_CANVAS_MULTIPLE ||
            params->render_height % H3_CANVAS_MULTIPLE ||
            params->render_width > params->width ||
            params->render_height > params->height ||
            (int64_t)params->render_width * params->height !=
                (int64_t)params->render_height * params->width) {
            h3_set_error(ctx,
                "internal render canvas must be same-aspect multiples of 32 "
                "no larger than the output canvas");
            return 0;
        }
    }
    if (params->frames < 5 || h3_align_frame_count(params->frames) > 362) {
        h3_set_error(ctx, "frames must align within the released 5..362 range");
        return 0;
    }
    if (params->steps < 2 || params->steps > H3_MAX_STEPS) {
        h3_set_error(ctx, "denoising steps must be in [2, 1000]");
        return 0;
    }
    if (!isfinite(params->video_flow_shift) ||
        !isfinite(params->audio_flow_shift) ||
        params->video_flow_shift <= 0.0 || params->audio_flow_shift <= 0.0) {
        h3_set_error(ctx, "video/audio flow shifts must be positive and finite");
        return 0;
    }
    if (params->denoise_reuse < 1 || params->denoise_reuse > 3) {
        h3_set_error(ctx, "denoise reuse must be in [1, 3]");
        return 0;
    }
    if (params->dit_layers < H3_MIN_DIT_LAYERS ||
        params->dit_layers > H3_DEFAULT_DIT_LAYERS) {
        h3_set_error(ctx, "DiT layers must be in [35, 50]");
        return 0;
    }
    if (params->core_reuse < 1 || params->core_reuse > 6) {
        h3_set_error(ctx, "core reuse must be in [1, 6]");
        return 0;
    }
    if (params->token_reduction != 0 && params->token_reduction != 1) {
        h3_set_error(ctx, "token reduction must be zero or one");
        return 0;
    }
    if (params->use_int8_row_fc2 != 0 &&
        params->use_int8_row_fc2 != 1) {
        h3_set_error(ctx, "int8 row FC2 must be zero or one");
        return 0;
    }
    if (params->use_reference_rope != 0 &&
        params->use_reference_rope != 1) {
        h3_set_error(ctx, "reference RoPE must be zero or one");
        return 0;
    }
    if (params->ssd_streaming != 0 && params->ssd_streaming != 1) {
        h3_set_error(ctx, "SSD streaming must be zero or one");
        return 0;
    }
    if (params->ssd_pinned_prefix < 0 ||
        params->ssd_pinned_prefix > H3_DEFAULT_DIT_LAYERS) {
        h3_set_error(ctx, "SSD pinned prefix must be in [0, %d]",
                     H3_DEFAULT_DIT_LAYERS);
        return 0;
    }
    if (!params->ssd_streaming &&
        (params->ssd_pinned_prefix || params->ssd_memory_budget_bytes ||
         params->ssd_quantized_cache_directory)) {
        h3_set_error(ctx,
                     "SSD pinned prefix/budget/quantized cache requires SSD streaming");
        return 0;
    }
    if (params->ssd_quantized_cache_directory &&
        (!*params->ssd_quantized_cache_directory ||
         params->use_slower_bf16_mlp || params->use_slower_bf16_qkv ||
         params->use_slower_bf16_attention_output)) {
        h3_set_error(ctx, "H3 quantized SSD cache requires the INT8 MLP, QKV, "
                         "and attention-output routes");
        return 0;
    }
    if (params->ssd_streaming && !params->ssd_quantized_cache_directory &&
        params->use_int8_row_fc2) {
        h3_set_error(ctx, "BF16 SSD streaming cannot be combined with int8 row FC2");
        return 0;
    }
    if (params->ssd_quantized_cache_directory && !h3_metal_int8_tensorops_available()) {
        h3_set_error(ctx, "H3 quantized SSD streaming requires Metal INT8 TensorOps and macOS 26.4+");
        return 0;
    }
    if (params->exact_streaming != 0 && params->exact_streaming != 1) {
        h3_set_error(ctx, "exact streaming must be zero or one");
        return 0;
    }
    const int exact_receipt_requested =
        params->exact_receipt_source_generation != 0 ||
        params->exact_receipt_layout_digest != NULL ||
        params->exact_receipt_implementation != NULL;
    if (exact_receipt_requested &&
        (!params->exact_streaming ||
         !params->exact_receipt_source_generation ||
         !params->exact_receipt_layout_digest ||
         strlen(params->exact_receipt_layout_digest) != 64 ||
         !params->exact_receipt_implementation ||
         !*params->exact_receipt_implementation ||
         strlen(params->exact_receipt_implementation) >= 64)) {
        h3_set_error(ctx,
            "H3 exact receipt requires exact streaming, a source generation, "
            "a 64-character layout digest, and a bounded implementation id");
        return 0;
    }
    const int exact_sources_requested =
        params->exact_weight_sources != NULL ||
        params->exact_weight_source_count != 0;
    if (exact_sources_requested &&
        (!params->exact_streaming || !params->exact_weight_sources ||
         !params->exact_weight_source_count)) {
        h3_set_error(ctx, "invalid exact streaming source lease");
        return 0;
    }
    if (params->exact_streaming &&
        (!params->ssd_streaming || params->ssd_quantized_cache_directory ||
         params->ssd_memory_budget_bytes ||
         params->ssd_pinned_prefix > H3_DEFAULT_DIT_LAYERS - 2 ||
         params->dit_layers != H3_DEFAULT_DIT_LAYERS ||
         params->core_reuse != 1 || params->denoise_reuse != 1 ||
         params->token_reduction || params->use_int8_row_fc2 ||
         !params->exact_streaming_generation ||
         params->exact_prefetch_distance != 1 ||
         params->exact_io_workers != 1 ||
         params->exact_carry_first_group != 1 ||
         (!params->exact_cancel && params->exact_cancel_user))) {
        h3_set_error(ctx,
            "H3 exact candidate requires original BF16 K2/G1, all 50 "
            "blocks, request retention, carry, and no dynamic shortcuts");
        return 0;
    }
    if (!params->exact_streaming &&
        (params->exact_streaming_generation ||
         params->exact_prefetch_distance || params->exact_io_workers ||
         params->exact_carry_first_group || params->exact_cancel ||
         params->exact_cancel_user || exact_receipt_requested)) {
        h3_set_error(ctx,
            "exact streaming options require exact_streaming=1");
        return 0;
    }
    if (params->use_int8_row_fc2 && params->use_slower_bf16_mlp) {
        h3_set_error(ctx, "int8 row FC2 cannot be combined with the BF16 MLP");
        return 0;
    }
    if (params->use_int8_row_fc2 && !h3_metal_int8_tensorops_available()) {
        h3_set_error(ctx, "int8 row FC2 requires Metal INT8 TensorOps and macOS 26.4+");
        return 0;
    }
    if (params->preview_denoise != 0 && params->preview_denoise != 1) {
        h3_set_error(ctx, "denoising preview must be zero or one");
        return 0;
    }
    if (params->preview_denoise && !params->on_frame) {
        h3_set_error(ctx, "denoising preview requires a frame callback");
        return 0;
    }
    if (params->core_reuse > 1 && params->denoise_reuse > 1) {
        h3_set_error(ctx, "core reuse and denoiser reuse cannot be combined");
        return 0;
    }
    if (params->reference_count && !params->references) {
        h3_set_error(ctx, "reference_count is nonzero but references is NULL");
        return 0;
    }
    if (params->reference_count > 12) {
        h3_set_error(ctx, "Ref2VA supports at most 12 references");
        return 0;
    }
    if (params->reference_image_size != H3_REFERENCE_IMAGE_MATCH &&
        params->reference_image_size != H3_REFERENCE_IMAGE_MAX) {
        h3_set_error(ctx, "unknown reference image sizing policy");
        return 0;
    }
    if (params->reference_count && (params->first_frame || params->last_frame)) {
        h3_set_error(ctx, "full references cannot be combined with frame anchors");
        return 0;
    }
    size_t images = 0, videos = 0, audio_inputs = 0, visual = 0;
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        if (!reference->path || !*reference->path) {
            h3_set_error(ctx, "reference %zu has no input path", index + 1);
            return 0;
        }
        switch (reference->kind) {
        case H3_REFERENCE_IMAGE:
            images++; visual++;
            break;
        case H3_REFERENCE_VIDEO:
            videos++; visual++;
            if (reference->include_embedded_audio) audio_inputs++;
            break;
        case H3_REFERENCE_AUDIO:
            audio_inputs++;
            break;
        case H3_REFERENCE_VIDEO_AUDIO:
            videos++; visual++; audio_inputs++;
            if (!reference->audio_path || !*reference->audio_path) {
                h3_set_error(ctx,
                    "video+audio reference %zu has no soundtrack path",
                    index + 1);
                return 0;
            }
            break;
        default:
            h3_set_error(ctx, "reference %zu has an unknown type", index + 1);
            return 0;
        }
    }
    if (images > 9 || videos > 3 || audio_inputs > 3) {
        h3_set_error(ctx,
            "Ref2VA limits are 9 images, 3 videos, and 3 audio inputs");
        return 0;
    }
    if (params->reference_count && !visual) {
        h3_set_error(ctx, "reference audio requires an image or video reference");
        return 0;
    }
    return 1;
}

static h3_host_memory_options h3_host_options_from_params(
        const h3_params *params) {
    h3_host_memory_options result;
    memset(&result, 0, sizeof(result));
    if (!params || !params->host_memory_hooks) return result;
    result.struct_size = sizeof(result);
    result.version = 1u;
    result.hooks = params->host_memory_hooks;
    result.allocator_domain = params->memory_allocator_domain;
    result.generation = params->memory_generation;
    return result;
}

static const h3_host_memory_options *h3_optional_host_options(
        const h3_host_memory_options *options) {
    return options && options->hooks ? options : NULL;
}

typedef struct {
    h3_ctx *ctx;
    const h3_params *params;
    int cancelled;
    h3_dit *dit;
} h3_generation_progress;

enum { H3_PARALLEL_PREPARE_TOKENS = 64 };

typedef struct {
    pthread_t thread;
    int started;
    const char *dit_path;
    const h3_sigma_schedule *sigmas;
    h3_text_embedding text;
    h3_layout layout;
    unsigned active_blocks;
    unsigned core_reuse_interval;
    int token_reduction;
    int ssd_streaming;
    int ssd_pinned_prefix;
    uint64_t ssd_memory_budget_bytes;
    const char *ssd_quantized_cache_directory;
    const h3_gpu_options *gpu_options;
    h3_host_memory_options host_memory;
    float spatial_rope_scale;
    int use_slower_bf16_mlp;
    int use_slower_bf16_qkv;
    int use_slower_bf16_attention_output;
    int use_slower_row_major_attention_output;
    int use_slower_unfused_int8_inputs;
    int use_slower_unfused_qkv_rope;
    int use_slower_scalar_qkv_rms;
    int use_slower_uncached_int8_scales;
    int use_slower_dynamic_fc1_k;
    int use_slower_grouped_quantizer;
    int use_int8_row_fc2;
    h3_dit *dit;
    double started_at;
    double elapsed;
    char error[512];
} h3_parallel_prepare;

static double h3_monotonic_seconds(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) return 0.0;
    return (double)value.tv_sec + (double)value.tv_nsec * 1e-9;
}

static int h3_parallel_prepare_requested(void) {
    const char *value = h3_runtime_getenv("H3_PARALLEL_PREPARE");
    return value && *value && strcmp(value, "0");
}

static void h3_parallel_prepare_release_request(
        h3_parallel_prepare *prepare) {
    if (!prepare) return;
    h3_text_embedding_free(&prepare->text);
    h3_layout_free(&prepare->layout);
}

static void *h3_parallel_prepare_main(void *opaque) {
    h3_parallel_prepare *prepare = opaque;
    prepare->dit = h3_dit_load_t2va_core(
        prepare->dit_path, "h3_shaders.metal",
        prepare->gpu_options,
        h3_optional_host_options(&prepare->host_memory),
        &prepare->text, &prepare->layout, prepare->sigmas,
        prepare->active_blocks, prepare->core_reuse_interval,
        prepare->token_reduction, prepare->ssd_streaming,
        prepare->ssd_pinned_prefix, prepare->ssd_memory_budget_bytes,
        prepare->ssd_quantized_cache_directory,
        prepare->spatial_rope_scale,
        prepare->use_slower_bf16_mlp,
        prepare->use_slower_bf16_qkv,
        prepare->use_slower_bf16_attention_output,
        prepare->use_slower_row_major_attention_output,
        prepare->use_slower_unfused_int8_inputs,
        prepare->use_slower_unfused_qkv_rope,
        prepare->use_slower_scalar_qkv_rms,
        prepare->use_slower_uncached_int8_scales,
        prepare->use_slower_dynamic_fc1_k,
        prepare->use_slower_grouped_quantizer,
        prepare->use_int8_row_fc2,
        NULL, NULL, prepare->error, sizeof(prepare->error));
    prepare->elapsed = h3_monotonic_seconds() - prepare->started_at;
    return NULL;
}

static int h3_parallel_prepare_start(
        h3_parallel_prepare *prepare, const char *dit_path,
        const h3_sigma_schedule *sigmas, const h3_params *params,
        int latent_t, int latent_h, int latent_w, int audio_t,
        int frame_count, float spatial_rope_scale,
        char *error, size_t error_size) {
    if (!prepare || !dit_path || !sigmas || !params) return 0;
    memset(prepare, 0, sizeof(*prepare));
    size_t elements = (size_t)H3_PARALLEL_PREPARE_TOKENS *
                      H3_TEXT_HIDDEN_SIZE;
    if (elements > SIZE_MAX / sizeof(*prepare->text.values)) return 0;
    prepare->text.values = calloc(elements, sizeof(*prepare->text.values));
    if (!prepare->text.values) return 0;
    prepare->text.tokens = H3_PARALLEL_PREPARE_TOKENS;
    prepare->text.width = H3_TEXT_HIDDEN_SIZE;
    h3_layout_spec spec = {
        H3_PARALLEL_PREPARE_TOKENS, latent_t, latent_h, latent_w,
        audio_t, frame_count, NULL, 0, NULL, 0
    };
    if (!h3_layout_build(&spec, &prepare->layout, error, error_size)) {
        h3_parallel_prepare_release_request(prepare);
        return 0;
    }
    prepare->dit_path = dit_path;
    prepare->sigmas = sigmas;
    prepare->active_blocks = (unsigned)params->dit_layers;
    prepare->core_reuse_interval = (unsigned)params->core_reuse;
    prepare->token_reduction = params->token_reduction;
    prepare->ssd_streaming = params->ssd_streaming;
    prepare->ssd_pinned_prefix = params->ssd_pinned_prefix;
    prepare->ssd_memory_budget_bytes = params->ssd_memory_budget_bytes;
    prepare->ssd_quantized_cache_directory =
        params->ssd_quantized_cache_directory;
    prepare->gpu_options = params->gpu_options;
    prepare->host_memory = h3_host_options_from_params(params);
    prepare->spatial_rope_scale = spatial_rope_scale;
    prepare->use_slower_bf16_mlp = params->use_slower_bf16_mlp;
    prepare->use_slower_bf16_qkv = params->use_slower_bf16_qkv;
    prepare->use_slower_bf16_attention_output =
        params->use_slower_bf16_attention_output;
    prepare->use_slower_row_major_attention_output =
        params->use_slower_row_major_attention_output;
    prepare->use_slower_unfused_int8_inputs =
        params->use_slower_unfused_int8_inputs;
    prepare->use_slower_unfused_qkv_rope =
        params->use_slower_unfused_qkv_rope;
    prepare->use_slower_scalar_qkv_rms =
        params->use_slower_scalar_qkv_rms;
    prepare->use_slower_uncached_int8_scales =
        params->use_slower_uncached_int8_scales;
    prepare->use_slower_dynamic_fc1_k = params->use_slower_dynamic_fc1_k;
    prepare->use_slower_grouped_quantizer =
        params->use_slower_grouped_quantizer;
    prepare->use_int8_row_fc2 = params->use_int8_row_fc2;
    prepare->started_at = h3_monotonic_seconds();
    int status = pthread_create(
        &prepare->thread, NULL, h3_parallel_prepare_main, prepare);
    if (status != 0) {
        if (error && error_size)
            snprintf(error, error_size,
                     "cannot start parallel DiT prepare: %s",
                     strerror(status));
        h3_parallel_prepare_release_request(prepare);
        return 0;
    }
    prepare->started = 1;
    return 1;
}

static h3_dit *h3_parallel_prepare_join(h3_parallel_prepare *prepare,
                                        char *error, size_t error_size) {
    if (!prepare || !prepare->started) return NULL;
    int status = pthread_join(prepare->thread, NULL);
    prepare->started = 0;
    h3_parallel_prepare_release_request(prepare);
    if (status != 0) {
        if (error && error_size)
            snprintf(error, error_size,
                     "cannot join parallel DiT prepare: %s",
                     strerror(status));
        return NULL;
    }
    h3_dit *dit = prepare->dit;
    prepare->dit = NULL;
    return dit;
}

static void h3_progress_emit(h3_generation_progress *state, const char *phase,
                             int completed, int total) {
    if (!state || state->cancelled || !state->params->on_progress) return;
    if (state->params->on_progress(phase, completed, total,
                                   state->params->callback_opaque)) {
        state->cancelled = 1;
        h3_dit_cancel_exact_streaming(state->dit);
        h3_set_error(state->ctx, "generation cancelled during %s", phase);
    }
}

static void h3_text_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "text encoder", completed, total);
}

static void h3_dit_progress_bridge(const char *phase, int completed, int total,
                                   void *opaque) {
    h3_progress_emit(opaque, phase, completed, total);
}

static void h3_vae_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "video VAE load", completed, total);
}

static void h3_preview_vae_progress_bridge(int completed, int total,
                                           void *opaque) {
    h3_progress_emit(opaque, "preview VAE load", completed, total);
}

static void h3_audio_vae_progress_bridge(int completed, int total,
                                         void *opaque) {
    h3_progress_emit(opaque, "audio VAE", completed, total);
}

static void h3_audio_encoder_progress_bridge(int completed, int total,
                                             void *opaque) {
    h3_progress_emit(opaque, "audio VAE encoder", completed, total);
}

static void h3_video_encoder_progress_bridge(int completed, int total,
                                             void *opaque) {
    h3_progress_emit(opaque, "video VAE encoder", completed, total);
}

static h3_video_vae_decoder *h3_acquire_video_decoder(
        h3_ctx *ctx, const char *key, const char *weight_directory,
        int latent_height, int latent_width,
        const h3_gpu_options *gpu_options, h3_video_vae_progress progress,
        void *progress_opaque, int *cached, char *error, size_t error_size) {
    *cached = 0;
    if (h3_decoder_cache_enabled(ctx) && ctx->video_decoder &&
        ctx->video_decoder_key && !strcmp(ctx->video_decoder_key, key)) {
        *cached = 1;
        fprintf(stderr, "h3: video VAE cache hit\n");
        return ctx->video_decoder;
    }
    if (h3_decoder_cache_enabled(ctx)) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    h3_video_vae_decoder *decoder = h3_video_vae_decoder_load_with_options(
        weight_directory, "h3_shaders.metal", latent_height, latent_width,
        gpu_options, progress, progress_opaque, error, error_size);
    if (!decoder || !h3_decoder_cache_enabled(ctx)) return decoder;
    char *key_copy = strdup(key);
    if (!key_copy) {
        fprintf(stderr, "h3: warning: could not retain video VAE cache key\n");
        return decoder;
    }
    ctx->video_decoder = decoder;
    ctx->video_decoder_key = key_copy;
    *cached = 1;
    fprintf(stderr, "h3: video VAE cache miss; decoder retained\n");
    return decoder;
}

static void h3_vision_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "Qwen vision", completed, total);
}

static void h3_rgb_f32_to_u8_into(const float *rgb, uint8_t *output,
                                  size_t count) {
    for (size_t index = 0; index < count; index++) {
        float scaled = rgb[index] * 255.0f;
        if (scaled < 0.0f) scaled = 0.0f;
        if (scaled > 255.0f) scaled = 255.0f;
        output[index] = (uint8_t)lrintf(scaled);
    }
}

static uint8_t *h3_rgb_f32_to_u8(const float *rgb, size_t count) {
    uint8_t *output = malloc(count);
    if (!output) return NULL;
    h3_rgb_f32_to_u8_into(rgb, output, count);
    return output;
}

typedef struct {
    h3_generation_progress *progress;
    h3_video_vae_decoder *decoder;
    int latent_t;
    int latent_h;
    int latent_w;
    int output_frames;
    int output_width;
    int output_height;
    int failed;
} h3_live_preview;

static int h3_deliver_denoise_preview(int completed_steps, int total_steps,
                                      const float *video_latent,
                                      size_t video_elements, void *opaque) {
    h3_live_preview *preview = opaque;
    if (!preview || !preview->progress || !preview->decoder || !video_latent) {
        if (preview && preview->progress)
            h3_set_error(preview->progress->ctx,
                         "invalid denoising preview latent");
        if (preview) preview->failed = 1;
        return 1;
    }
    size_t expected = (size_t)24 * (size_t)preview->latent_t *
                      (size_t)preview->latent_h * (size_t)preview->latent_w;
    if (video_elements != expected) {
        h3_set_error(preview->progress->ctx,
                     "invalid denoising preview latent size");
        preview->failed = 1;
        return 1;
    }
    char detail[512] = {0};
    h3_video_frames decoded;
    memset(&decoded, 0, sizeof(decoded));
    int frame_index = 0;
    if (!h3_video_vae_decoder_preview(
            preview->decoder, video_latent, preview->latent_t,
            &decoded, &frame_index, detail, sizeof(detail))) {
        h3_set_error(preview->progress->ctx,
                     "cannot decode denoising preview: %s", detail);
        preview->failed = 1;
        return 1;
    }
    size_t count = (size_t)decoded.width * (size_t)decoded.height * 3;
    uint8_t *rgb = h3_rgb_f32_to_u8(decoded.rgb, count);
    h3_video_frames_free(&decoded);
    if (!rgb) {
        h3_set_error(preview->progress->ctx,
                     "out of memory converting denoising preview");
        preview->failed = 1;
        return 1;
    }
    int source_width = preview->latent_w * H3_VAE_SPATIAL_RATIO;
    int source_height = preview->latent_h * H3_VAE_SPATIAL_RATIO;
    if (source_width != preview->output_width ||
        source_height != preview->output_height) {
        uint8_t *resized = NULL;
        if (!h3_resize_rgb24_high_quality(
                rgb, 1, source_width, source_height,
                preview->output_width, preview->output_height, &resized)) {
            free(rgb);
            h3_set_error(preview->progress->ctx,
                         "cannot resize denoising preview");
            preview->failed = 1;
            return 1;
        }
        free(rgb);
        rgb = resized;
    }
    h3_frame frame = {
        preview->output_width, preview->output_height,
        preview->output_width * 3, rgb, frame_index,
        preview->output_frames, completed_steps - 1, total_steps
    };
    int cancelled = preview->progress->params->on_frame(
        &frame, preview->progress->params->callback_opaque);
    free(rgb);
    if (cancelled) {
        h3_set_error(preview->progress->ctx,
                     "generation cancelled during denoising preview %d",
                     completed_steps);
        preview->failed = 1;
        return 1;
    }
    return 0;
}

/* Qwen consumes reference video as time-major two-frame blocks, while the
 * visual VAE and media boundary retain channel-major [3,T,H,W]. */
static float *h3_extract_vision_pair(const float *pixels, int frames,
                                     int height, int width,
                                     int first, int second) {
    if (!pixels || frames < 1 || height < 1 || width < 1 || first < 0 ||
        second < 0 || first >= frames || second >= frames) return NULL;
    size_t area = (size_t)height * (size_t)width;
    if (area > SIZE_MAX / 6 || 6 * area > SIZE_MAX / sizeof(float)) return NULL;
    float *pair = malloc(6 * area * sizeof(*pair));
    if (!pair) return NULL;
    const int times[2] = {first, second};
    for (int time = 0; time < 2; time++)
        for (int channel = 0; channel < 3; channel++) {
            size_t source = ((size_t)channel * (size_t)frames +
                             (size_t)times[time]) * area;
            size_t destination = ((size_t)time * 3 +
                                  (size_t)channel) * area;
            memcpy(pair + destination, pixels + source,
                   area * sizeof(*pair));
        }
    return pair;
}

h3_result *h3_generate(h3_ctx *ctx, const char *prompt,
                       const h3_params *params) {
    if (!ctx) return NULL;
    ctx->error[0] = '\0';
    if (!prompt || !*prompt) {
        h3_set_error(ctx, "prompt must not be empty");
        return NULL;
    }
    if (!h3_valid_params(ctx, params)) return NULL;
    const int exact_receipt_requested =
        params->exact_receipt_source_generation != 0;
    const int exact_sources_requested =
        params->exact_weight_sources != NULL &&
        params->exact_weight_source_count != 0;
    if (ctx->exact_dit_quarantine) {
        char detail[1024] = {0};
        if (!h3_dit_destroy(
                &ctx->exact_dit_quarantine, detail, sizeof(detail))) {
            h3_set_error(ctx,
                "streaming_worker_quarantined: H3 exact cleanup retry is "
                "still unsafe%s%s",
                detail[0] ? ": " : "", detail);
            return NULL;
        }
    }
    /* Exact execution is request-scoped. It must not alias a legacy prepared
     * DiT or leave one resident under the same h3_ctx. */
    if (params->exact_streaming && ctx->cache_enabled)
        h3_cache_set_enabled(ctx, 0);
    const h3_host_memory_options host_memory =
        h3_host_options_from_params(params);
    int render_width = params->render_width ? params->render_width :
                                               params->width;
    int render_height = params->render_height ? params->render_height :
                                                 params->height;
    if (h3_align_frame_count(params->frames) < 22) {
        h3_set_error(ctx,
            "generation requires at least one trained 22-frame decoder chunk");
        return NULL;
    }
    int ref2va = params->reference_count != 0;
    if (ref2va && !ctx->model.ref2va_transformer.files) {
        h3_set_error(ctx, "ordered references require the Ref2VA checkpoint");
        return NULL;
    }
    h3_generation_progress progress = {ctx, params, 0, NULL};
    h3_temporal_shape temporal = h3_temporal(params->frames);
    int latent_w, latent_h;
    h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
    h3_tokenizer *tokenizer = NULL;
    uint32_t *ids = NULL;
    size_t token_count = 0;
    size_t visual_capacity = ref2va ? params->reference_count :
        (size_t)(params->first_frame != NULL) +
        (size_t)(params->last_frame != NULL);
    size_t visual_count = 0;
    float **condition_pixels = NULL;
    int *condition_widths = NULL;
    int *condition_heights = NULL;
    int *condition_frames = NULL;
    size_t *visual_reference_indices = NULL;
    size_t *reference_visual_indices = NULL;
    h3_vision_output *vision_outputs = NULL;
    size_t vision_output_count = 0;
    h3_reference_presentation *presentations = NULL;
    double **presentation_timestamps = NULL;
    h3_layout_ref *layout_references = NULL;
    int keyframes[2] = {0, 0};
    size_t keyframe_count = 0;
    float *condition_video_rows = NULL;
    size_t condition_video_elements = 0;
    float *condition_audio_rows = NULL;
    size_t condition_audio_elements = 0;
    h3_text_embedding text;
    memset(&text, 0, sizeof(text));
    h3_layout layout;
    memset(&layout, 0, sizeof(layout));
    h3_layout_spec layout_spec = {
        .latent_t = temporal.video_t, .latent_h = latent_h, .latent_w = latent_w,
        .audio_t = temporal.audio_t, .frame_count = temporal.frame_count,
        .keyframes = keyframes
    };
    h3_sigma_schedule sigmas;
    memset(&sigmas, 0, sizeof(sigmas));
    h3_parallel_prepare parallel_prepare;
    memset(&parallel_prepare, 0, sizeof(parallel_prepare));
    h3_dit *dit = NULL;
    h3_video_vae_decoder *preview_decoder = NULL;
    h3_taeh3_decoder *taeh3_decoder = NULL;
    h3_live_preview live_preview;
    memset(&live_preview, 0, sizeof(live_preview));
    float *video = NULL, *audio = NULL;
    void *video_memory_token = NULL;
    void *audio_memory_token = NULL;
    void *decoded_host_envelope_token = NULL;
    int decoded_host_envelope_committed = 0;
    uint64_t decoded_host_upper_bytes = 0;
    h3_video_frames frames;
    memset(&frames, 0, sizeof(frames));
    h3_audio_waveform waveform;
    memset(&waveform, 0, sizeof(waveform));
    uint8_t *rgb8 = NULL;
    void *rgb8_memory_token = NULL;
    h3_result *result = NULL;
    h3_dit_streaming_info streaming_info;
    memset(&streaming_info, 0, sizeof(streaming_info));
    h3_dit_streaming_info streaming_before;
    memset(&streaming_before, 0, sizeof(streaming_before));
    h3_dit_exact_streaming_info exact_streaming_info;
    memset(&exact_streaming_info, 0, sizeof(exact_streaming_info));
    tc_stream_receipt_v2 *exact_receipt = NULL;
    double denoise_seconds = 0.0;
    char *conditioning_key = NULL;
    char *prepared_key = NULL;
    char *resident_key = NULL;
    char *decoder_key = NULL;
    char *taeh3_key = NULL;
    int conditioning_hit = 0;
    int conditioned = 0;
    int dit_is_cached = 0;
    int decoder_is_cached = 0;
    int taeh3_is_cached = 0;
    char *tokenizer_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/tokenizer/tokenizer.json" : "FL2VA/tokenizer/tokenizer.json");
    char *text_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/text_encoder" : "FL2VA/text_encoder");
    char *dit_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/transformer" : "FL2VA/transformer");
    char *dit_index = dit_path ? h3_path(
        dit_path, "model.safetensors.index.json") : NULL;
    char *vae_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/video_vae/source" : "FL2VA/video_vae/source");
    char *audio_vae_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/audio_vae" : "FL2VA/audio_vae");
    if (!tokenizer_path || !text_path || !dit_path || !dit_index || !vae_path ||
        !audio_vae_path) {
        h3_set_error(ctx, "out of memory resolving generation model paths");
        goto cleanup;
    }
    const char *taeh3_weights = h3_runtime_getenv("H3_TAEH3_WEIGHTS");
    int use_taeh3 = taeh3_weights && *taeh3_weights;
    if (use_taeh3 && ref2va) {
        h3_set_error(ctx, "TAEH3 final decode is currently validated only "
                     "for FL2VA generation");
        goto cleanup;
    }
    conditioning_key = h3_conditioning_key(
        prompt, params, render_width, render_height, ref2va);
    if (!conditioning_key) {
        h3_set_error(ctx, "out of memory constructing conditioning cache key");
        goto cleanup;
    }
    prepared_key = h3_prepared_key(
        conditioning_key, params, render_width, render_height);
    if (!prepared_key) {
        h3_set_error(ctx, "out of memory constructing prepared-model cache key");
        goto cleanup;
    }
    int requested_video_condition = 0, requested_audio_condition = 0;
    h3_requested_condition_modalities(
        params, ref2va, &requested_video_condition, &requested_audio_condition);
    resident_key = h3_resident_key(
        dit_path, dit_index, params, ref2va,
        requested_video_condition, requested_audio_condition);
    if (!resident_key) {
        h3_set_error(ctx, "out of memory constructing resident-model cache key");
        goto cleanup;
    }
    h3_key decoder_cache_key = {0};
    if (!h3_key_append(&decoder_cache_key, "%s|%dx%d", vae_path,
                       latent_h, latent_w)) {
        h3_set_error(ctx, "out of memory constructing decoder cache key");
        goto cleanup;
    }
    decoder_key = decoder_cache_key.text;
    if (use_taeh3) {
        h3_key taeh3_cache_key = {0};
        if (!h3_key_append(&taeh3_cache_key, "TAEH3|%dx%d",
                           latent_h, latent_w) ||
            !h3_key_file(&taeh3_cache_key, "weights", taeh3_weights)) {
            free(taeh3_cache_key.text);
            h3_set_error(ctx, "out of memory constructing TAEH3 cache key");
            goto cleanup;
        }
        taeh3_key = taeh3_cache_key.text;
    }
    if (h3_decoder_cache_enabled(ctx) && ctx->video_decoder &&
        (!ctx->video_decoder_key || strcmp(ctx->video_decoder_key, decoder_key))) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    if (h3_decoder_cache_enabled(ctx) && ctx->taeh3_decoder &&
        (!taeh3_key || !ctx->taeh3_decoder_key ||
         strcmp(ctx->taeh3_decoder_key, taeh3_key))) {
        h3_taeh3_decoder_free(ctx->taeh3_decoder);
        ctx->taeh3_decoder = NULL;
        free(ctx->taeh3_decoder_key);
        ctx->taeh3_decoder_key = NULL;
    }
    if (ctx->cache_enabled && ctx->dit &&
        (!ctx->dit_resident_key ||
         strcmp(ctx->dit_resident_key, resident_key))) {
        h3_dit_free(ctx->dit);
        ctx->dit = NULL;
        free(ctx->dit_key);
        ctx->dit_key = NULL;
        free(ctx->dit_resident_key);
        ctx->dit_resident_key = NULL;
    }
    if (ctx->cache_enabled && ctx->dit && ctx->dit_resident_key &&
        !strcmp(ctx->dit_resident_key, resident_key) &&
        (!ctx->dit_key || strcmp(ctx->dit_key, prepared_key))) {
        h3_dit_release_request(ctx->dit);
        free(ctx->dit_key);
        ctx->dit_key = NULL;
        if (h3_runtime_getenv("H3_PROFILE"))
            fprintf(stderr,
                    "h3: released stale DiT request state before conditioning\n");
    }
    conditioning_hit = ctx->cache_enabled && ctx->conditioning_key &&
        !strcmp(ctx->conditioning_key, conditioning_key);
    char detail[512] = {0};
    if (!h3_serving_schedule_build_shifts(
            params->steps, params->video_flow_shift,
            params->audio_flow_shift, &sigmas)) {
        h3_set_error(ctx, "cannot construct the requested sigma schedule");
        goto cleanup;
    }
    float spatial_rope_scale = !params->use_reference_rope &&
        render_width == 256 && render_height == 256 ? 0.5f : 1.0f;
    int parallel_prepare_eligible = h3_parallel_prepare_requested() &&
        !params->gpu_options &&
        !ref2va && !visual_capacity && !conditioning_hit && !ctx->dit &&
        !params->ssd_streaming &&
        ctx->device.physical_memory >= UINT64_C(48) * 1024 * 1024 * 1024;
    if (parallel_prepare_eligible) {
        if (h3_parallel_prepare_start(
                &parallel_prepare, dit_path, &sigmas, params,
                temporal.video_t, latent_h, latent_w, temporal.audio_t,
                temporal.frame_count, spatial_rope_scale,
                detail, sizeof(detail))) {
            if (h3_runtime_getenv("H3_PROFILE"))
                fprintf(stderr,
                        "h3: parallel DiT prepare started during Qwen\n");
        } else if (h3_runtime_getenv("H3_PROFILE")) {
            fprintf(stderr,
                    "h3: parallel DiT prepare unavailable (%s); "
                    "using sequential load\n",
                    detail[0] ? detail : "initialization failed");
        }
    } else if (h3_parallel_prepare_requested() && h3_runtime_getenv("H3_PROFILE")) {
        fprintf(stderr,
                "h3: parallel DiT prepare ineligible for this request\n");
    }
    if (conditioning_hit) {
        size_t cached_reference_count = 0;
        if (!h3_conditioning_cache_load(
                ctx, &text, &condition_video_rows, &condition_video_elements,
                &condition_audio_rows, &condition_audio_elements,
                &layout_references, &cached_reference_count, &conditioned) ||
            cached_reference_count != (ref2va ? params->reference_count : 0)) {
            h3_set_error(ctx, "cannot restore cached conditioning");
            goto cleanup;
        }
        if (!ref2va) {
            if (params->first_frame) keyframes[keyframe_count++] = 0;
            if (params->last_frame)
                keyframes[keyframe_count++] = temporal.frame_count - 1;
        }
        fprintf(stderr, "h3: conditioning cache hit\n");
    } else {
    if (visual_capacity) {
        condition_pixels = calloc(visual_capacity, sizeof(*condition_pixels));
        condition_widths = calloc(visual_capacity, sizeof(*condition_widths));
        condition_heights = calloc(visual_capacity, sizeof(*condition_heights));
        condition_frames = calloc(visual_capacity, sizeof(*condition_frames));
        visual_reference_indices = calloc(
            visual_capacity, sizeof(*visual_reference_indices));
        reference_visual_indices = malloc(
            params->reference_count * sizeof(*reference_visual_indices));
        if (reference_visual_indices)
            for (size_t index = 0; index < params->reference_count; index++)
                reference_visual_indices[index] = SIZE_MAX;
        if (ref2va) {
            layout_references = calloc(visual_capacity,
                                       sizeof(*layout_references));
            presentations = calloc(params->reference_count,
                                   sizeof(*presentations));
            presentation_timestamps = calloc(
                params->reference_count, sizeof(*presentation_timestamps));
        }
        if (!condition_pixels || !condition_widths || !condition_heights ||
            !condition_frames || !visual_reference_indices ||
            !reference_visual_indices ||
            (ref2va && (!layout_references || !presentations ||
                        !presentation_timestamps))) {
            h3_set_error(ctx, "out of memory preparing visual references");
            goto cleanup;
        }
    }
    h3_progress_emit(&progress, "tokenizer", 0, 1);
    tokenizer = h3_tokenizer_load(tokenizer_path, detail, sizeof(detail));
    if (!tokenizer) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_progress_emit(&progress, "tokenizer", 1, 1);
    if (progress.cancelled) goto cleanup;
    if (ref2va) {
        for (size_t index = 0; index < params->reference_count; index++) {
            const h3_reference *reference = &params->references[index];
            if (reference->kind == H3_REFERENCE_AUDIO) {
                presentations[index].kind = H3_PRESENTATION_AUDIO;
                layout_references[index] = (h3_layout_ref){
                    H3_LAYOUT_REF_AUDIO, 0, 0, 0, 0};
                continue;
            }
            int source_width, source_height, media_width, media_height;
            if (!h3_ffprobe_visual_size(reference->path,
                                        &source_width, &source_height,
                                        detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (reference->kind == H3_REFERENCE_IMAGE) {
                if (!h3_reference_image_canvas(
                        source_width, source_height,
                        render_width, render_height,
                        params->reference_image_size == H3_REFERENCE_IMAGE_MAX ?
                        2048 : 0, &media_width, &media_height)) {
                    h3_set_error(ctx,
                        "cannot resolve reference image %zu canvas", index + 1);
                    goto cleanup;
                }
                if (!h3_ffmpeg_read_image_f32(
                        reference->path, media_width, media_height,
                        H3_IMAGE_FIT_STRETCH, &condition_pixels[visual_count],
                        detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                condition_frames[visual_count] = 1;
                presentations[index].kind = H3_PRESENTATION_IMAGE;
                presentations[index].vision_count = 1;
                vision_output_count++;
            } else {
                if (!h3_reference_video_canvas(
                        source_width, source_height,
                        &media_width, &media_height)) {
                    h3_set_error(ctx,
                        "cannot resolve reference video %zu canvas", index + 1);
                    goto cleanup;
                }
                if (!h3_ffmpeg_read_video_f32(
                        reference->path, media_width, media_height,
                        temporal.frame_count, &condition_pixels[visual_count],
                        &condition_frames[visual_count],
                        detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                size_t samples = ((size_t)condition_frames[visual_count] + 11) / 12;
                size_t blocks = (samples + 1) / 2;
                if (vision_output_count > SIZE_MAX - blocks) {
                    h3_set_error(ctx, "reference video vision count overflows");
                    goto cleanup;
                }
                presentation_timestamps[index] = malloc(
                    blocks * sizeof(*presentation_timestamps[index]));
                if (!presentation_timestamps[index]) {
                    h3_set_error(ctx,
                        "out of memory allocating reference video timestamps");
                    goto cleanup;
                }
                for (size_t block = 0; block < blocks; block++) {
                    size_t first = 2 * block;
                    size_t second = first + 1 < samples ? first + 1 : first;
                    presentation_timestamps[index][block] =
                        ((double)first + (double)second) / 4.0;
                }
                presentations[index].kind = H3_PRESENTATION_VIDEO;
                presentations[index].vision_count = blocks;
                presentations[index].timestamps = presentation_timestamps[index];
                vision_output_count += blocks;
            }
            condition_widths[visual_count] = media_width;
            condition_heights[visual_count] = media_height;
            visual_reference_indices[visual_count] = index;
            reference_visual_indices[index] = visual_count;
            int ref_latent_w, ref_latent_h;
            h3_latent_canvas(media_width, media_height,
                             &ref_latent_w, &ref_latent_h);
            layout_references[index] = (h3_layout_ref){
                reference->kind == H3_REFERENCE_IMAGE ?
                    H3_LAYOUT_REF_IMAGE : H3_LAYOUT_REF_VIDEO,
                h3_video_encoder_latent_t(condition_frames[visual_count]),
                ref_latent_h, ref_latent_w, 0};
            visual_count++;
        }

        size_t total_audio_samples = 0;
        for (size_t index = 0; index < params->reference_count; index++) {
            const h3_reference *reference = &params->references[index];
            const char *audio_path = NULL;
            int truncate = 0;
            int max_samples = 32000 * 15;
            if (reference->kind == H3_REFERENCE_AUDIO) {
                audio_path = reference->path;
            } else if (reference->kind == H3_REFERENCE_VIDEO_AUDIO) {
                audio_path = reference->audio_path;
                truncate = 1;
            } else if (reference->kind == H3_REFERENCE_VIDEO &&
                       reference->include_embedded_audio) {
                audio_path = reference->path;
                truncate = 1;
            }
            if (!audio_path) continue;
            if (truncate) {
                size_t visual = reference_visual_indices[index];
                if (visual == SIZE_MAX) {
                    h3_set_error(ctx,
                        "video soundtrack %zu has no decoded video", index + 1);
                    goto cleanup;
                }
                max_samples = (int)llround(
                    (double)condition_frames[visual] * 32000.0 / H3_FPS);
                if (max_samples < 64000) {
                    h3_set_error(ctx,
                        "video soundtrack %zu requires at least 2 seconds; "
                        "request at least 56 output frames", index + 1);
                    goto cleanup;
                }
            }
            float *pcm = NULL;
            int samples = 0;
            if (!h3_ffmpeg_read_audio_f32(
                    audio_path, max_samples, truncate, &pcm, &samples,
                    detail, sizeof(detail))) {
                free(pcm);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if ((size_t)samples > (size_t)32000 * 15 - total_audio_samples) {
                free(pcm);
                h3_set_error(ctx,
                    "ordered reference audio exceeds 15 seconds in total");
                goto cleanup;
            }
            h3_audio_latent latent;
            memset(&latent, 0, sizeof(latent));
            if (!h3_audio_vae_encode(
                    audio_vae_path, "h3_shaders.metal", pcm, samples,
                    h3_audio_encoder_progress_bridge, &progress, &latent,
                    detail, sizeof(detail))) {
                free(pcm);
                h3_audio_latent_free(&latent);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            free(pcm);
            if (latent.channels != 32 || latent.stereo != 2 ||
                latent.length < 1 ||
                (size_t)latent.length > SIZE_MAX / 2 / 32) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx,
                    "reference audio encoder produced invalid geometry");
                goto cleanup;
            }
            size_t elements = (size_t)latent.length * 2 * 32;
            if (condition_audio_elements > SIZE_MAX - elements ||
                condition_audio_elements + elements >
                    SIZE_MAX / sizeof(*condition_audio_rows)) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx, "reference audio row count overflows");
                goto cleanup;
            }
            float *grown = realloc(
                condition_audio_rows,
                (condition_audio_elements + elements) * sizeof(*grown));
            if (!grown) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx,
                    "out of memory packing reference audio conditions");
                goto cleanup;
            }
            condition_audio_rows = grown;
            float *rows = condition_audio_rows + condition_audio_elements;
            for (int stereo = 0; stereo < 2; stereo++)
                for (int time = 0; time < latent.length; time++)
                    for (int channel = 0; channel < 32; channel++) {
                        size_t source = ((size_t)channel * 2 +
                                         (size_t)stereo) * latent.length +
                                        (size_t)time;
                        size_t destination = ((size_t)stereo * latent.length +
                                              (size_t)time) * 32 +
                                             (size_t)channel;
                        rows[destination] = latent.values[source];
                    }
            condition_audio_elements += elements;
            total_audio_samples += (size_t)samples;
            layout_references[index].audio_t = latent.length;
            presentations[index].has_audio = 1;
            h3_audio_latent_free(&latent);
            if (progress.cancelled) goto cleanup;
        }
    } else {
        if (params->first_frame) {
            keyframes[keyframe_count++] = 0;
            if (!h3_ffmpeg_read_image_f32(
                    params->first_frame, render_width, render_height,
                    H3_IMAGE_FIT_STRETCH, &condition_pixels[visual_count],
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            condition_widths[visual_count] = render_width;
            condition_heights[visual_count] = render_height;
            condition_frames[visual_count] = 1;
            visual_count++;
        }
        if (params->last_frame) {
            keyframes[keyframe_count++] = temporal.frame_count - 1;
            if (!h3_ffmpeg_read_image_f32(
                    params->last_frame, render_width, render_height,
                    H3_IMAGE_FIT_COVER, &condition_pixels[visual_count],
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            condition_widths[visual_count] = render_width;
            condition_heights[visual_count] = render_height;
            condition_frames[visual_count] = 1;
            visual_count++;
        }
        vision_output_count = visual_count;
    }
    if (vision_output_count) {
        vision_outputs = calloc(vision_output_count, sizeof(*vision_outputs));
        if (!vision_outputs) {
            h3_set_error(ctx, "out of memory allocating Qwen vision outputs");
            goto cleanup;
        }
    }

    if (visual_count) {
        for (size_t image = 0; image < visual_count; image++) {
            int image_latent_w, image_latent_h;
            h3_latent_canvas(condition_widths[image], condition_heights[image],
                             &image_latent_w, &image_latent_h);
            int image_latent_t = h3_video_encoder_latent_t(
                condition_frames[image]);
            size_t rows = (size_t)image_latent_t *
                          (size_t)image_latent_h * (size_t)image_latent_w / 4;
            if (rows > SIZE_MAX / 96 ||
                condition_video_elements > SIZE_MAX - rows * 96) {
                h3_set_error(ctx, "condition row count overflows");
                goto cleanup;
            }
            condition_video_elements += rows * 96;
        }
        if (condition_video_elements > SIZE_MAX /
                                       sizeof(*condition_video_rows)) {
            h3_set_error(ctx, "condition storage size overflows");
            goto cleanup;
        }
        condition_video_rows = malloc(condition_video_elements *
                                      sizeof(*condition_video_rows));
        if (!condition_video_rows) {
            h3_set_error(ctx, "out of memory allocating visual condition rows");
            goto cleanup;
        }
        size_t condition_offset = 0;
        for (size_t image = 0; image < visual_count; image++) {
            int image_latent_w, image_latent_h;
            h3_latent_canvas(condition_widths[image], condition_heights[image],
                             &image_latent_w, &image_latent_h);
            int image_latent_t = h3_video_encoder_latent_t(
                condition_frames[image]);
            size_t row_elements = (size_t)image_latent_t *
                                  (size_t)image_latent_h *
                                  (size_t)image_latent_w / 4 * 96;
            h3_video_latent latent;
            memset(&latent, 0, sizeof(latent));
            if (!h3_video_vae_encode(
                    vae_path, "h3_shaders.metal", condition_pixels[image],
                    condition_frames[image], condition_heights[image],
                    condition_widths[image],
                    h3_video_encoder_progress_bridge, &progress,
                    &latent, detail, sizeof(detail))) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (latent.time != image_latent_t ||
                latent.height != image_latent_h ||
                latent.width != image_latent_w) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx,
                    "visual condition VAE produced unexpected latent geometry");
                goto cleanup;
            }
            float *rows = condition_video_rows + condition_offset;
            if (!h3_dit_patchify_video(
                    latent.values, 24, image_latent_t,
                    image_latent_h, image_latent_w,
                    rows, row_elements)) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx, "cannot patchify visual condition latent");
                goto cleanup;
            }
            h3_video_latent_free(&latent);
            condition_offset += row_elements;
            if (progress.cancelled) goto cleanup;
        }
        if (condition_offset != condition_video_elements) {
            h3_set_error(ctx, "visual condition packing size mismatch");
            goto cleanup;
        }
        size_t vision_cursor = 0;
        for (size_t image = 0; image < visual_count; image++) {
            size_t reference_index = visual_reference_indices[image];
            if (!ref2va ||
                params->references[reference_index].kind == H3_REFERENCE_IMAGE) {
                if (!h3_vision_encode_bf16(
                        text_path, "h3_shaders.metal", condition_pixels[image],
                        1, condition_heights[image], condition_widths[image],
                        h3_vision_progress_bridge, &progress,
                        &vision_outputs[vision_cursor], detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                if (ref2va)
                    presentations[reference_index].vision =
                        &vision_outputs[vision_cursor];
                vision_cursor++;
            } else {
                size_t blocks = presentations[reference_index].vision_count;
                presentations[reference_index].vision =
                    &vision_outputs[vision_cursor];
                size_t samples = ((size_t)condition_frames[image] + 11) / 12;
                for (size_t block = 0; block < blocks; block++) {
                    size_t first_sample = 2 * block;
                    size_t second_sample = first_sample + 1 < samples ?
                                           first_sample + 1 : first_sample;
                    int first = (int)(first_sample * 12);
                    int second = (int)(second_sample * 12);
                    float *pair = h3_extract_vision_pair(
                        condition_pixels[image], condition_frames[image],
                        condition_heights[image], condition_widths[image],
                        first, second);
                    if (!pair) {
                        h3_set_error(ctx,
                            "out of memory extracting Qwen video pair");
                        goto cleanup;
                    }
                    int ok = h3_vision_encode_bf16(
                        text_path, "h3_shaders.metal", pair, 2,
                        condition_heights[image], condition_widths[image],
                        h3_vision_progress_bridge, &progress,
                        &vision_outputs[vision_cursor], detail, sizeof(detail));
                    free(pair);
                    if (!ok) {
                        h3_set_error(ctx, "%s", detail);
                        goto cleanup;
                    }
                    vision_cursor++;
                    if (progress.cancelled) goto cleanup;
                }
            }
            free(condition_pixels[image]);
            condition_pixels[image] = NULL;
            if (progress.cancelled) goto cleanup;
        }
        if (vision_cursor != vision_output_count) {
            h3_set_error(ctx, "Qwen reference vision count mismatch");
            goto cleanup;
        }
        h3_progress_emit(&progress, "text encoder", 0, 50);
        int text_ok = ref2va ? h3_multimodal_encode_ref2va_bf16(
                tokenizer, text_path, "h3_shaders.metal", prompt,
                presentations, params->reference_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail)) :
            h3_multimodal_encode_fl2va_bf16(
                tokenizer, text_path, "h3_shaders.metal", prompt,
                vision_outputs, visual_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail));
        if (!text_ok) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        for (size_t image = 0; image < vision_output_count; image++)
            h3_vision_output_free(&vision_outputs[image]);
    } else {
        if (!h3_tokenizer_encode(tokenizer, prompt, 1, &ids, &token_count,
                                 detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        if (params->ssd_quantized_cache_directory && !ref2va) {
            layout_spec.text_len = (int)token_count;
            layout_spec.keyframe_count = keyframe_count;
            if (!h3_layout_build(&layout_spec, &layout, detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (layout.seq_len < H3_INT8_MIN_SEQUENCE_ROWS) {
                h3_set_error(ctx, "H3 quantized SSD streaming requires at least %u packed rows (got %zu)",
                             H3_INT8_MIN_SEQUENCE_ROWS, layout.seq_len);
                goto cleanup;
            }
        }
        h3_progress_emit(&progress, "text encoder", 0, 50);
        if (!h3_text_encode_bf16_with_options(
                text_path, "h3_shaders.metal", params->gpu_options,
                ids, token_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    conditioned = visual_count != 0 || condition_audio_elements != 0;
    if (ctx->cache_enabled) {
        if (!h3_conditioning_cache_store(
                ctx, conditioning_key, &text,
                condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                layout_references, ref2va ? params->reference_count : 0,
                conditioned))
            fprintf(stderr, "h3: warning: could not retain conditioning cache\n");
        else
            fprintf(stderr, "h3: conditioning cache miss; stored exact BF16\n");
    }
    }
    if (conditioned && !h3_augment_conditions(
            params, ref2va, render_width, render_height, layout_references,
            condition_video_rows, condition_video_elements,
            condition_audio_rows, condition_audio_elements)) {
        h3_set_error(ctx, "cannot apply seeded condition augmentation");
        goto cleanup;
    }
    if (progress.cancelled) goto cleanup;

    if (!layout.seq_len) {
        layout_spec.text_len = (int)text.tokens;
        layout_spec.keyframe_count = keyframe_count;
        layout_spec.references = layout_references;
        layout_spec.reference_count = ref2va ? params->reference_count : 0;
        if (!h3_layout_build(&layout_spec, &layout, detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    if (params->ssd_quantized_cache_directory && layout.seq_len < H3_INT8_MIN_SEQUENCE_ROWS) {
        h3_set_error(ctx, "H3 quantized SSD streaming requires at least %u packed rows (got %zu)",
                     H3_INT8_MIN_SEQUENCE_ROWS, layout.seq_len);
        goto cleanup;
    }
    if (ctx->cache_enabled && ctx->dit && ctx->dit_key &&
        !strcmp(ctx->dit_key, prepared_key)) {
        dit = ctx->dit;
        dit_is_cached = 1;
        if (!h3_dit_reset_run(
                dit, condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                detail, sizeof(detail))) {
            h3_dit_free(ctx->dit);
            ctx->dit = NULL;
            free(ctx->dit_key);
            ctx->dit_key = NULL;
            free(ctx->dit_resident_key);
            ctx->dit_resident_key = NULL;
            dit = NULL;
            dit_is_cached = 0;
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        fprintf(stderr, "h3: prepared DiT cache hit\n");
    } else if (ctx->cache_enabled && ctx->dit &&
               ctx->dit_resident_key &&
               !strcmp(ctx->dit_resident_key, resident_key)) {
        dit = ctx->dit;
        dit_is_cached = 1;
        if (!h3_dit_reprepare(
                dit, &text, &layout, &sigmas, spatial_rope_scale,
                condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                h3_dit_progress_bridge, &progress, detail, sizeof(detail))) {
            fprintf(stderr,
                    "h3: resident DiT reprepare rejected (%s); "
                    "falling back to full reload\n",
                    detail[0] ? detail : "unknown error");
            h3_dit_free(ctx->dit);
            ctx->dit = NULL;
            free(ctx->dit_key);
            ctx->dit_key = NULL;
            free(ctx->dit_resident_key);
            ctx->dit_resident_key = NULL;
            dit = NULL;
            dit_is_cached = 0;
        } else {
            char *key_copy = strdup(prepared_key);
            if (!key_copy) {
                free(ctx->dit_key);
                ctx->dit_key = NULL;
                fprintf(stderr,
                        "h3: warning: could not retain prepared DiT key\n");
            } else {
                free(ctx->dit_key);
                ctx->dit_key = key_copy;
            }
            fprintf(stderr,
                    "h3: resident DiT cache hit; request state rebuilt\n");
        }
    }
    if (!dit && parallel_prepare.started) {
        dit = h3_parallel_prepare_join(
            &parallel_prepare, detail, sizeof(detail));
        if (dit && !h3_dit_reprepare(
                dit, &text, &layout, &sigmas, spatial_rope_scale,
                NULL, 0, NULL, 0,
                h3_dit_progress_bridge, &progress,
                detail, sizeof(detail))) {
            fprintf(stderr,
                    "h3: parallel DiT reprepare rejected (%s); "
                    "falling back to full reload\n",
                    detail[0] ? detail : "unknown error");
            h3_dit_free(dit);
            dit = NULL;
        } else if (dit && h3_runtime_getenv("H3_PROFILE")) {
            fprintf(stderr,
                    "h3: parallel DiT prepare joined load=%.3fs "
                    "overlap-wall=%.3fs\n",
                    parallel_prepare.elapsed,
                    h3_monotonic_seconds() - parallel_prepare.started_at);
        } else if (!dit && h3_runtime_getenv("H3_PROFILE")) {
            fprintf(stderr,
                    "h3: parallel DiT prepare failed (%s); "
                    "falling back to full reload\n",
                    parallel_prepare.error[0] ? parallel_prepare.error :
                                                detail);
        }
    }
    if (!dit && conditioned) {
        dit = h3_dit_load_conditioned(
            dit_path, "h3_shaders.metal", params->gpu_options,
            h3_optional_host_options(&host_memory),
            &text, &layout, &sigmas,
            (unsigned)params->dit_layers, (unsigned)params->core_reuse,
            params->token_reduction,
            params->ssd_streaming,
            params->ssd_pinned_prefix,
            params->ssd_memory_budget_bytes,
            params->ssd_quantized_cache_directory,
            spatial_rope_scale,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer,
            params->use_int8_row_fc2,
            condition_video_rows, condition_video_elements,
            condition_audio_rows, condition_audio_elements,
            h3_dit_progress_bridge, &progress, detail, sizeof(detail));
    } else if (!dit) {
        dit = h3_dit_load_t2va(
            dit_path, "h3_shaders.metal", params->gpu_options,
            h3_optional_host_options(&host_memory),
            &text, &layout, &sigmas,
            (unsigned)params->dit_layers, (unsigned)params->core_reuse,
            params->token_reduction,
            params->ssd_streaming,
            params->ssd_pinned_prefix,
            params->ssd_memory_budget_bytes,
            params->ssd_quantized_cache_directory,
            spatial_rope_scale,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer,
            params->use_int8_row_fc2,
            h3_dit_progress_bridge, &progress, detail, sizeof(detail));
    }
    if (!dit) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (params->exact_streaming) {
        if (exact_sources_requested &&
            !h3_dit_bind_exact_sources_v1(
                dit, params->exact_weight_sources,
                params->exact_weight_source_count,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_dit_exact_stream_options_v1 options = {
            sizeof(options), H3_DIT_EXACT_STREAM_ABI_V1,
            params->exact_streaming_generation,
            params->exact_prefetch_distance,
            params->exact_io_workers,
            params->exact_carry_first_group,
            params->exact_cancel,
            params->exact_cancel_user
        };
        if (!h3_dit_enable_exact_streaming_v1(
                dit, &options, detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        if (exact_receipt_requested &&
            !h3_dit_enable_exact_receipt_v1(
                dit, params->exact_receipt_source_generation,
                params->exact_receipt_layout_digest,
                params->exact_receipt_implementation,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        progress.dit = dit;
    }
    if (ctx->cache_enabled && !dit_is_cached) {
        char *key_copy = strdup(prepared_key);
        char *resident_copy = strdup(resident_key);
        if (!key_copy || !resident_copy) {
            free(key_copy);
            free(resident_copy);
            fprintf(stderr,
                    "h3: warning: could not retain resident DiT keys\n");
        } else {
            ctx->dit = dit;
            ctx->dit_key = key_copy;
            ctx->dit_resident_key = resident_copy;
            dit_is_cached = 1;
            fprintf(stderr, "h3: prepared DiT cache miss; model retained\n");
        }
    }
    h3_text_embedding_free(&text);
    free(condition_video_rows);
    condition_video_rows = NULL;
    free(condition_audio_rows);
    condition_audio_rows = NULL;
    if (progress.cancelled) goto cleanup;
    if (params->preview_denoise) {
        h3_progress_emit(&progress, "preview VAE load", 0, 36);
        preview_decoder = h3_acquire_video_decoder(
            ctx, decoder_key, vae_path, latent_h, latent_w,
            params->gpu_options,
            h3_preview_vae_progress_bridge, &progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (preview_decoder && ctx->video_decoder == preview_decoder)
            h3_progress_emit(&progress, "preview VAE load", 36, 36);
        if (!preview_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        live_preview.progress = &progress;
        live_preview.decoder = preview_decoder;
        live_preview.latent_t = temporal.video_t;
        live_preview.latent_h = latent_h;
        live_preview.latent_w = latent_w;
        live_preview.output_frames = temporal.frame_count;
        live_preview.output_width = params->width;
        live_preview.output_height = params->height;
        if (progress.cancelled) goto cleanup;
    }
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    if (video_count > SIZE_MAX / sizeof(*video) ||
        audio_count > SIZE_MAX / sizeof(*audio)) {
        h3_set_error(ctx, "joint H3 noise byte count overflow");
        goto cleanup;
    }
    video = h3_accounted_host_malloc(
        ctx, params, H3_HOST_MEMORY_LATENT,
        video_count * sizeof(*video), "h3.latent.video",
        &video_memory_token);
    audio = h3_accounted_host_malloc(
        ctx, params, H3_HOST_MEMORY_LATENT,
        audio_count * sizeof(*audio), "h3.latent.audio",
        &audio_memory_token);
    if (!video || !audio) {
        if (!ctx->error[0])
            h3_set_error(ctx, "out of memory allocating joint H3 noise");
        goto cleanup;
    }
    /* The released server initializes each modality from a separate generator
     * carrying the same requested seed. */
    h3_rng video_rng, audio_rng;
    h3_rng_seed(&video_rng, params->seed);
    h3_rng_seed(&audio_rng, params->seed);
    h3_rng_fill_normal(&video_rng, video, video_count);
    h3_rng_fill_normal(&audio_rng, audio, audio_count);
    (void)h3_dit_get_streaming_info(dit, &streaming_before);
    const double denoise_started = h3_monotonic_seconds();
    if (!h3_dit_denoise_euler_preview(
            dit, video, audio, params->denoise_reuse,
            h3_dit_progress_bridge, &progress,
            preview_decoder ? h3_deliver_denoise_preview : NULL,
            preview_decoder ? &live_preview : NULL,
            detail, sizeof(detail))) {
        if (!live_preview.failed) h3_set_error(ctx, "%s", detail);
        if (dit_is_cached) {
            ctx->dit = NULL;
            free(ctx->dit_key);
            ctx->dit_key = NULL;
            free(ctx->dit_resident_key);
            ctx->dit_resident_key = NULL;
            dit_is_cached = 0;
        }
        goto cleanup;
    }
    denoise_seconds = h3_monotonic_seconds() - denoise_started;
    (void)h3_dit_get_streaming_info(dit, &streaming_info);
    if (params->exact_streaming &&
        (!h3_dit_get_exact_streaming_info(dit, &exact_streaming_info) ||
         !exact_streaming_info.enabled ||
         !exact_streaming_info.finished ||
         exact_streaming_info.poisoned ||
         exact_streaming_info.completed_passes != (uint32_t)params->steps)) {
        h3_set_error(ctx,
            "H3 exact streaming did not reach a clean terminal state");
        goto cleanup;
    }
    if (exact_receipt_requested) {
        exact_receipt = calloc(1, sizeof(*exact_receipt));
        if (!exact_receipt) {
            h3_set_error(ctx, "out of memory allocating H3 exact receipt");
            goto cleanup;
        }
        exact_receipt->struct_size = sizeof(*exact_receipt);
        exact_receipt->version = TC_STREAM_RECEIPT_ABI_V2;
        if (!h3_dit_copy_exact_receipt_v2(
                dit, exact_receipt, detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        exact_receipt->group_capacity = exact_receipt->group_count;
        exact_receipt->pool_selection_capacity =
            exact_receipt->pool_selection_count;
        exact_receipt->carry_capacity = exact_receipt->carry_count;
        if (exact_receipt->group_count)
            exact_receipt->groups = calloc(
                exact_receipt->group_count, sizeof(*exact_receipt->groups));
        if (exact_receipt->pool_selection_count)
            exact_receipt->pool_selections = calloc(
                exact_receipt->pool_selection_count,
                sizeof(*exact_receipt->pool_selections));
        if (exact_receipt->carry_count)
            exact_receipt->carries = calloc(
                exact_receipt->carry_count,
                sizeof(*exact_receipt->carries));
        if ((exact_receipt->group_count && !exact_receipt->groups) ||
            (exact_receipt->pool_selection_count &&
             !exact_receipt->pool_selections) ||
            (exact_receipt->carry_count && !exact_receipt->carries)) {
            h3_set_error(ctx, "out of memory copying H3 exact receipt");
            goto cleanup;
        }
        if (!h3_dit_copy_exact_receipt_v2(
                dit, exact_receipt, detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    if (!h3_dump_video_latent(ctx, video, video_count, temporal.video_t,
                              latent_h, latent_w))
        goto cleanup;
    if (dit_is_cached && h3_dit_final_evicted(dit)) {
        ctx->dit = NULL;
        free(ctx->dit_key);
        ctx->dit_key = NULL;
        free(ctx->dit_resident_key);
        ctx->dit_resident_key = NULL;
        dit_is_cached = 0;
        if (h3_runtime_getenv("H3_PROFILE"))
            fprintf(stderr,
                    "h3: final-pass eviction invalidated resident DiT cache\n");
    }
    if (!dit_is_cached) {
        if (!h3_dit_destroy(&dit, detail, sizeof(detail))) {
            if (ctx->exact_dit_quarantine) abort();
            ctx->exact_dit_quarantine = dit;
            dit = NULL;
            progress.dit = NULL;
            h3_set_error(ctx,
                "memory_lifetime_violation: H3 exact teardown is unsafe%s%s",
                detail[0] ? ": " : "", detail);
            goto cleanup;
        }
    }
    progress.dit = NULL;
    dit = NULL;
    if (progress.cancelled) goto cleanup;
    if (h3_runtime_getenv("H3_MEMORY_CONSTRAINED") &&
        h3_runtime_getenv("H3_OUTPUT_SILENT")) {
        /* Video-only constrained requests do not materialize an unused audio
         * waveform or Audio VAE. The joint audio latent is still present in
         * DiT, preserving denoising math; only the discarded decode is elided. */
        h3_progress_emit(&progress, "audio VAE skipped", 1, 1);
    } else {
        h3_progress_emit(&progress, "audio VAE", 0, 7);
        if (!h3_audio_vae_decode(audio_vae_path, "h3_shaders.metal", audio,
                                 temporal.audio_t,
                                 h3_audio_vae_progress_bridge, &progress,
                                 &waveform, detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    h3_accounted_host_free(params, audio, &audio_memory_token);
    audio = NULL;
    if (progress.cancelled) goto cleanup;
    uint64_t predicted_decoded_output_bytes = 0;
    if (!h3_checked_frame_bytes(
            temporal.frame_count, render_width, render_height,
            UINT64_C(3), (uint64_t)sizeof(float),
            &predicted_decoded_output_bytes) ||
        predicted_decoded_output_bytes > UINT64_MAX / UINT64_C(4)) {
        h3_set_error(ctx,
                     "h3_host_allocation_overflow: decoded frame envelope");
        goto cleanup;
    }
    decoded_host_upper_bytes = predicted_decoded_output_bytes * UINT64_C(4);
    if (!h3_reserve_host_envelope(
            ctx, params, H3_HOST_MEMORY_DECODED_F32,
            decoded_host_upper_bytes,
            "h3.vae.decoded_host_envelope_v1",
            &decoded_host_envelope_token))
        goto cleanup;
    if (!use_taeh3 && !preview_decoder && h3_decoder_cache_enabled(ctx)) {
        h3_progress_emit(&progress, "video VAE load", 0, 36);
        preview_decoder = h3_acquire_video_decoder(
            ctx, decoder_key, vae_path, latent_h, latent_w,
            params->gpu_options,
            h3_vae_progress_bridge, &progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (preview_decoder && ctx->video_decoder == preview_decoder)
            h3_progress_emit(&progress, "video VAE load", 36, 36);
        if (!preview_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    int video_ok = 0;
    if (use_taeh3) {
        h3_progress_emit(&progress, "TAEH3 load", 0, 1);
        if (h3_decoder_cache_enabled(ctx) && ctx->taeh3_decoder &&
            ctx->taeh3_decoder_key && taeh3_key &&
            !strcmp(ctx->taeh3_decoder_key, taeh3_key)) {
            taeh3_decoder = ctx->taeh3_decoder;
            taeh3_is_cached = 1;
            fprintf(stderr, "h3: TAEH3 decoder cache hit\n");
        } else {
            taeh3_decoder = h3_taeh3_decoder_load(
                taeh3_weights, "h3_shaders.metal", latent_h, latent_w,
                detail, sizeof(detail));
            if (taeh3_decoder && h3_decoder_cache_enabled(ctx)) {
                char *key_copy = strdup(taeh3_key);
                if (key_copy) {
                    ctx->taeh3_decoder = taeh3_decoder;
                    ctx->taeh3_decoder_key = key_copy;
                    taeh3_is_cached = 1;
                    fprintf(stderr,
                            "h3: TAEH3 decoder cache miss; retained\n");
                } else {
                    fprintf(stderr,
                            "h3: warning: could not retain TAEH3 key\n");
                }
            }
        }
        if (taeh3_decoder) {
            h3_progress_emit(&progress, "TAEH3 load", 1, 1);
            video_ok = h3_taeh3_decoder_decode(
                taeh3_decoder, video, temporal.video_t, &frames,
                detail, sizeof(detail));
        }
    } else if (preview_decoder) {
        video_ok = h3_video_vae_decoder_decode(
            preview_decoder, video, temporal.video_t, &frames,
            detail, sizeof(detail));
    } else {
        video_ok = h3_video_vae_decode_with_options(
            vae_path, "h3_shaders.metal", video,
            temporal.video_t, latent_h, latent_w, params->gpu_options,
            h3_vae_progress_bridge, &progress, &frames,
            detail, sizeof(detail));
    }
    if (!video_ok) {
        if (taeh3_is_cached) {
            ctx->taeh3_decoder = NULL;
            free(ctx->taeh3_decoder_key);
            ctx->taeh3_decoder_key = NULL;
            taeh3_is_cached = 0;
        }
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    uint64_t actual_decoded_output_bytes = 0;
    if (!h3_checked_frame_bytes(
            frames.frames, frames.width, frames.height,
            UINT64_C(3), (uint64_t)sizeof(float),
            &actual_decoded_output_bytes)) {
        h3_set_error(ctx,
                     "h3_host_allocation_overflow: decoded frame output");
        goto cleanup;
    }
    if (actual_decoded_output_bytes > decoded_host_upper_bytes) {
        h3_set_error(ctx,
            "memory_envelope_violation: decoded frames exceed reserved upper");
        goto cleanup;
    }
    if (!h3_commit_host_envelope(
            ctx, params, &decoded_host_envelope_token,
            (uint64_t)(uintptr_t)frames.rgb, actual_decoded_output_bytes,
            &decoded_host_envelope_committed))
        goto cleanup;
    h3_accounted_host_free(params, video, &video_memory_token);
    video = NULL;
    if (progress.cancelled) goto cleanup;
    int output_width = frames.width;
    int output_height = frames.height;
    int need_rgb8 = params->on_frame ||
        (params->output_path && *params->output_path);
    if (need_rgb8) {
        size_t rgb_count = (size_t)frames.frames * (size_t)frames.height *
                           (size_t)frames.width * 3;
        rgb8 = h3_accounted_host_malloc(
            ctx, params, H3_HOST_MEMORY_OUTPUT, rgb_count,
            "h3.output.rgb8", &rgb8_memory_token);
        if (!rgb8) {
            if (!ctx->error[0])
                h3_set_error(ctx,
                             "out of memory converting generated RGB frames");
            goto cleanup;
        }
        h3_rgb_f32_to_u8_into(frames.rgb, rgb8, rgb_count);
        if (output_width != params->width || output_height != params->height) {
            if (params->host_memory_hooks) {
                h3_set_error(ctx,
                    "constrained H3 output resize is not allocation-guarded");
                goto cleanup;
            }
            uint8_t *resized = NULL;
            if (!h3_resize_rgb24_high_quality(
                    rgb8, frames.frames, output_width, output_height,
                    params->width, params->height, &resized)) {
                h3_set_error(ctx, "cannot resize generated RGB frames");
                goto cleanup;
            }
            h3_accounted_host_free(params, rgb8, &rgb8_memory_token);
            rgb8 = resized;
            output_width = params->width;
            output_height = params->height;
        }
    }
    if (params->on_frame) {
        size_t frame_bytes = (size_t)output_width * (size_t)output_height * 3;
        for (int index = 0; index < frames.frames; index++) {
            h3_frame frame = {output_width, output_height, output_width * 3,
                              rgb8 + (size_t)index * frame_bytes,
                              index, frames.frames, -1, 0};
            if (params->on_frame(&frame, params->callback_opaque)) {
                h3_set_error(ctx, "generation cancelled while delivering frame %d",
                             index);
                goto cleanup;
            }
        }
    }
    if (params->output_path && *params->output_path) {
        h3_progress_emit(&progress, "FFmpeg", 0, frames.frames);
        if (progress.cancelled) goto cleanup;
        if (!h3_ffmpeg_write_av_rgb24_f32(
                params->output_path, rgb8, frames.frames, output_width,
                output_height, H3_FPS, h3_runtime_getenv("H3_OUTPUT_SILENT") ? NULL : waveform.pcm, waveform.samples,
                waveform.channels, waveform.sample_rate,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_progress_emit(&progress, "FFmpeg", frames.frames, frames.frames);
    }
    result = calloc(1, sizeof(*result));
    if (!result) {
        h3_set_error(ctx, "out of memory creating generation result");
        goto cleanup;
    }
    result->width = output_width;
    result->height = output_height;
    result->frames = frames.frames;
    result->fps = H3_FPS;
    result->sample_rate = waveform.sample_rate;
    result->seed = params->seed;
    result->ssd_streaming = streaming_info.enabled;
    result->ssd_quantized = streaming_info.quantized;
    result->ssd_pinned_blocks = (int)streaming_info.pinned_blocks;
    result->ssd_streamed_blocks = (int)streaming_info.streamed_blocks;
    result->ssd_memory_budget_bytes = streaming_info.memory_budget_bytes;
    result->ssd_block_bytes = streaming_info.block_bytes;
    result->ssd_activation_reserve_bytes =
        streaming_info.activation_reserve_bytes;
    result->ssd_bytes_read = streaming_info.bytes_read;
    result->ssd_read_seconds = streaming_info.read_seconds;
    result->ssd_wait_seconds = streaming_info.wait_seconds;
    result->ssd_request_bytes_read = streaming_info.bytes_read >=
            streaming_before.bytes_read ?
        streaming_info.bytes_read - streaming_before.bytes_read :
        streaming_info.bytes_read;
    result->ssd_request_read_seconds = streaming_info.read_seconds >=
            streaming_before.read_seconds ?
        streaming_info.read_seconds - streaming_before.read_seconds :
        streaming_info.read_seconds;
    result->ssd_request_wait_seconds = streaming_info.wait_seconds >=
            streaming_before.wait_seconds ?
        streaming_info.wait_seconds - streaming_before.wait_seconds :
        streaming_info.wait_seconds;
    result->exact_streaming = exact_streaming_info.enabled;
    result->exact_streaming_finished = exact_streaming_info.finished;
    result->exact_streaming_poisoned = exact_streaming_info.poisoned;
    result->exact_completed_passes = exact_streaming_info.completed_passes;
    result->exact_pool_creates = exact_streaming_info.pool_creates;
    result->exact_slot_bundles = exact_streaming_info.slot_bundles;
    result->exact_fills = exact_streaming_info.fills;
    result->exact_content_bytes_loaded =
        exact_streaming_info.content_bytes_loaded;
    result->exact_groups_submitted = exact_streaming_info.groups_submitted;
    result->exact_refill_load_seconds =
        exact_streaming_info.refill_load_seconds;
    result->exact_max_refill_seconds =
        exact_streaming_info.max_refill_seconds;
    result->exact_max_refill_block =
        exact_streaming_info.max_refill_block;
    result->exact_wait_seconds = exact_streaming_info.wait_seconds;
    result->exact_receipt = exact_receipt;
    exact_receipt = NULL;
    result->denoise_seconds = denoise_seconds;
    if (params->retain_decoded) {
        result->decoded_width = frames.width;
        result->decoded_height = frames.height;
        result->decoded_frames = frames.frames;
        result->decoded_rgb = frames.rgb;
        frames.rgb = NULL;
        result->audio_channels = waveform.channels;
        result->audio_samples = waveform.samples;
        result->audio_pcm = waveform.pcm;
        waveform.pcm = NULL;
    }

cleanup:
    ;
    /* Close every GPU queue while its allocator hooks and request context are
     * still alive.  This is deliberately before any h3_*_free() call so an
     * asynchronous completion can publish to the owner-thread mailbox rather
     * than releasing a lease from a late Metal callback. */
    int cleanup_gpu_drain_ok = 1;
    char cleanup_gpu_error[512] = {0};
    if (dit && !h3_dit_drain_gpu(
            dit, cleanup_gpu_error, sizeof(cleanup_gpu_error)))
        cleanup_gpu_drain_ok = 0;
    if (preview_decoder && !h3_video_vae_decoder_drain_gpu(
            preview_decoder, cleanup_gpu_error, sizeof(cleanup_gpu_error)))
        cleanup_gpu_drain_ok = 0;
    if (taeh3_decoder && !h3_taeh3_decoder_drain_gpu(
            taeh3_decoder, cleanup_gpu_error, sizeof(cleanup_gpu_error)))
        cleanup_gpu_drain_ok = 0;
    if (ctx->dit && ctx->dit != dit &&
        !h3_dit_drain_gpu(ctx->dit, cleanup_gpu_error,
                          sizeof(cleanup_gpu_error)))
        cleanup_gpu_drain_ok = 0;
    if (ctx->video_decoder && ctx->video_decoder != preview_decoder &&
        !h3_video_vae_decoder_drain_gpu(
            ctx->video_decoder, cleanup_gpu_error,
            sizeof(cleanup_gpu_error)))
        cleanup_gpu_drain_ok = 0;
    if (ctx->taeh3_decoder && ctx->taeh3_decoder != taeh3_decoder &&
        !h3_taeh3_decoder_drain_gpu(
            ctx->taeh3_decoder, cleanup_gpu_error,
            sizeof(cleanup_gpu_error)))
        cleanup_gpu_drain_ok = 0;
    if (!cleanup_gpu_drain_ok && !ctx->error[0])
        h3_set_error(ctx, "%s", cleanup_gpu_error[0] ? cleanup_gpu_error :
                     "H3 GPU completion drain failed");
    if (!cleanup_gpu_drain_ok && result) {
        h3_result_free(result);
        result = NULL;
    }
    if (exact_receipt) {
        free(exact_receipt->groups);
        free(exact_receipt->pool_selections);
        free(exact_receipt->carries);
        free(exact_receipt);
        exact_receipt = NULL;
    }
    if (parallel_prepare.started) {
        h3_dit *prepared = h3_parallel_prepare_join(
            &parallel_prepare, NULL, 0);
        if (prepared)
            (void)h3_dit_drain_gpu(prepared, NULL, 0);
        h3_dit_free(prepared);
    }
    if (parallel_prepare.dit)
        (void)h3_dit_drain_gpu(parallel_prepare.dit, NULL, 0);
    h3_dit_free(parallel_prepare.dit);
    free(conditioning_key);
    free(prepared_key);
    free(resident_key);
    free(decoder_key);
    free(taeh3_key);
    free(tokenizer_path); free(text_path); free(dit_path); free(dit_index);
    free(vae_path);
    free(audio_vae_path);
    h3_tokenizer_free(tokenizer);
    h3_tokenizer_ids_free(ids);
    for (size_t image = 0; image < visual_capacity; image++) {
        if (condition_pixels) free(condition_pixels[image]);
    }
    for (size_t image = 0; image < vision_output_count; image++)
        if (vision_outputs) h3_vision_output_free(&vision_outputs[image]);
    for (size_t index = 0; index < params->reference_count; index++)
        if (presentation_timestamps) free(presentation_timestamps[index]);
    free(condition_pixels);
    free(condition_widths);
    free(condition_heights);
    free(condition_frames);
    free(visual_reference_indices);
    free(reference_visual_indices);
    free(vision_outputs);
    free(presentations);
    free(presentation_timestamps);
    free(layout_references);
    free(condition_video_rows);
    free(condition_audio_rows);
    h3_text_embedding_free(&text);
    h3_layout_free(&layout);
    if (!dit_is_cached && dit) {
        char destroy_error[1024] = {0};
        if (!h3_dit_destroy(&dit, destroy_error, sizeof(destroy_error))) {
            if (ctx->exact_dit_quarantine) abort();
            ctx->exact_dit_quarantine = dit;
            dit = NULL;
            if (!ctx->error[0])
                h3_set_error(ctx,
                    "memory_lifetime_violation: H3 exact cleanup is unsafe%s%s",
                    destroy_error[0] ? ": " : "", destroy_error);
            if (result) {
                h3_result_free(result);
                result = NULL;
            }
        }
    }
    progress.dit = NULL;
    if (!decoder_is_cached) h3_video_vae_decoder_free(preview_decoder);
    if (!taeh3_is_cached) h3_taeh3_decoder_free(taeh3_decoder);
    h3_accounted_host_free(params, video, &video_memory_token);
    h3_accounted_host_free(params, audio, &audio_memory_token);
    h3_accounted_host_free(params, rgb8, &rgb8_memory_token);
    h3_video_frames_free(&frames);
    h3_release_or_cancel_host_envelope(
        params, &decoded_host_envelope_token,
        decoded_host_envelope_committed);
    h3_audio_waveform_free(&waveform);
    return result;
}

int h3_drain(h3_ctx *ctx, h3_drain_info *info,
             char *error, size_t error_size) {
    if (info) memset(info, 0, sizeof(*info));
    if (!ctx) {
        if (error && error_size)
            snprintf(error, error_size, "invalid H3 drain context");
        return 0;
    }
    uint64_t drained = 0;
    if (ctx->dit) {
        if (!h3_dit_drain_gpu(ctx->dit, error, error_size)) return 0;
        drained++;
    }
    if (ctx->exact_dit_quarantine) {
        if (!h3_dit_drain_gpu(
                ctx->exact_dit_quarantine, error, error_size)) return 0;
        drained++;
    }
    if (ctx->video_decoder) {
        if (!h3_video_vae_decoder_drain_gpu(
                ctx->video_decoder, error, error_size)) return 0;
        drained++;
    }
    if (ctx->taeh3_decoder) {
        if (!h3_taeh3_decoder_drain_gpu(
                ctx->taeh3_decoder, error, error_size)) return 0;
        drained++;
    }
    if (info) info->components_drained = drained;
    return 1;
}

void h3_result_free(h3_result *result) {
    if (!result) return;
    if (result->exact_receipt) {
        free(result->exact_receipt->groups);
        free(result->exact_receipt->pool_selections);
        free(result->exact_receipt->carries);
        free(result->exact_receipt);
    }
    free(result->decoded_rgb);
    free(result->audio_pcm);
    free(result);
}
