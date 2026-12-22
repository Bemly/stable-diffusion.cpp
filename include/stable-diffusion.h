#ifndef __STABLE_DIFFUSION_H__
#define __STABLE_DIFFUSION_H__

#if defined(_WIN32) || defined(__CYGWIN__)
#ifndef SD_BUILD_SHARED_LIB
#define SD_API
#else
#ifdef SD_BUILD_DLL
#define SD_API __declspec(dllexport)
#else
#define SD_API __declspec(dllimport)
#endif
#endif
#else
#if __GNUC__ >= 4
#define SD_API __attribute__((visibility("default")))
#else
#define SD_API
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum rng_type_t {
    STD_DEFAULT_RNG,
    CUDA_RNG,
    CPU_RNG,
    RNG_TYPE_COUNT
};

enum sample_method_t {
    EULER_SAMPLE_METHOD,
    EULER_A_SAMPLE_METHOD,
    HEUN_SAMPLE_METHOD,
    DPM2_SAMPLE_METHOD,
    DPMPP2S_A_SAMPLE_METHOD,
    DPMPP2M_SAMPLE_METHOD,
    DPMPP2Mv2_SAMPLE_METHOD,
    IPNDM_SAMPLE_METHOD,
    IPNDM_V_SAMPLE_METHOD,
    LCM_SAMPLE_METHOD,
    DDIM_TRAILING_SAMPLE_METHOD,
    TCD_SAMPLE_METHOD,
    RES_MULTISTEP_SAMPLE_METHOD,
    RES_2S_SAMPLE_METHOD,
    ER_SDE_SAMPLE_METHOD,
    EULER_CFG_PP_SAMPLE_METHOD,
    EULER_A_CFG_PP_SAMPLE_METHOD,
    EULER_GE_SAMPLE_METHOD,
    DPMPP2M_SDE_SAMPLE_METHOD,
    DPMPP2M_SDE_BT_SAMPLE_METHOD,
    LMS_SAMPLE_METHOD,
    SAMPLE_METHOD_COUNT
};

typedef struct sd_tensor_t sd_tensor_t;
typedef struct sd_ctx_t sd_ctx_t;
typedef struct sd_result sd_result_t;
typedef struct sd_opt sd_opt_t;
typedef struct sd_upscaler sd_upscaler_t;
typedef struct sd_dgl_ctx_t sd_dgl_ctx_t;
typedef struct sd_dgl_result_t sd_dgl_result_t;
typedef struct sd_dgl_value_t sd_dgl_value_t;

// Status and diagnostics

typedef enum {
    SD_STATUS_OK                = 0,
    SD_STATUS_INVALID_ARGUMENT  = 1,
    SD_STATUS_UNKNOWN_KEY       = 2,
    SD_STATUS_TYPE_MISMATCH     = 3,
    SD_STATUS_OUT_OF_RANGE      = 4,
    SD_STATUS_UNSUPPORTED       = 5,
    SD_STATUS_OUT_OF_MEMORY     = 6,
    SD_STATUS_LOAD_FAILED       = 7,
    SD_STATUS_GENERATION_FAILED = 8,
    SD_STATUS_BUSY              = 9,
    SD_STATUS_CANCELLED         = 10,
} sd_status_t;

// Thread-local diagnostic, cleared by successful status/accessor calls.
// Valid until the next API call; free functions and tensor retain preserve it.
SD_API const char* sd_get_last_error(void);

// Generation metadata

// Returns inferred image parameters and infotext as UTF-8 JSON, or {} when no
// image parameters can be inferred. Does not execute source or read files.
// Borrowed until the next call to this function on the same thread.
// Returns NULL on failure; see sd_get_last_error().
SD_API const char* sd_get_generation_metadata(const char* source);

// Reads container metadata from an encoded image or video held in memory.
// Returns UTF-8 JSON with "format", "entries" and "dgl". dgl.status is
// "found" (with "source"), "missing", "invalid" or, with format "unknown",
// "unsupported". Does not execute the embedded source. Borrowed until the next
// call to this function on the same thread. Returns NULL for malformed
// containers or invalid arguments; see sd_get_last_error().
SD_API const char* sd_read_media_metadata(const void* data, size_t size, bool include_raw);

// File access for generation and DGL contexts

typedef enum {
    SD_DGL_FILE_READ,
    SD_DGL_FILE_READ_MODEL,
    SD_DGL_FILE_WRITE,
} sd_dgl_file_access_t;

// Return false to reject the access. The UTF-8 path is valid only during the callback.
typedef bool (*sd_dgl_file_access_cb_t)(const char* path, sd_dgl_file_access_t access, void* userdata);

// Tensors and media

typedef int32_t sd_tensor_type_t;
#define SD_TENSOR_U8 1
#define SD_TENSOR_I32 2
#define SD_TENSOR_I64 3
#define SD_TENSOR_F32 4
#define SD_TENSOR_F64 5

extern SD_API const char* scheduler_to_str[];

enum prediction_t {
    EPS_PRED,
    V_PRED,
    EDM_V_PRED,
    FLOW_PRED,
    FLUX_FLOW_PRED,
    SEFI_FLOW_PRED,
    MINIT2I_FLOW_PRED,
    SENSENOVA_U1_FLOW_PRED,
    FLUX3_FLOW_PRED,
    H3_AV_FLOW_PRED,
    MING_IMAGE_FLOW_PRED,
    PREDICTION_COUNT
};

// same as enum ggml_type
enum sd_type_t {
    SD_TYPE_F32  = 0,
    SD_TYPE_F16  = 1,
    SD_TYPE_Q4_0 = 2,
    SD_TYPE_Q4_1 = 3,
    // SD_TYPE_Q4_2 = 4, support has been removed
    // SD_TYPE_Q4_3 = 5, support has been removed
    SD_TYPE_Q5_0    = 6,
    SD_TYPE_Q5_1    = 7,
    SD_TYPE_Q8_0    = 8,
    SD_TYPE_Q8_1    = 9,
    SD_TYPE_Q2_K    = 10,
    SD_TYPE_Q3_K    = 11,
    SD_TYPE_Q4_K    = 12,
    SD_TYPE_Q5_K    = 13,
    SD_TYPE_Q6_K    = 14,
    SD_TYPE_Q8_K    = 15,
    SD_TYPE_IQ2_XXS = 16,
    SD_TYPE_IQ2_XS  = 17,
    SD_TYPE_IQ3_XXS = 18,
    SD_TYPE_IQ1_S   = 19,
    SD_TYPE_IQ4_NL  = 20,
    SD_TYPE_IQ3_S   = 21,
    SD_TYPE_IQ2_S   = 22,
    SD_TYPE_IQ4_XS  = 23,
    SD_TYPE_I8      = 24,
    SD_TYPE_I16     = 25,
    SD_TYPE_I32     = 26,
    SD_TYPE_I64     = 27,
    SD_TYPE_F64     = 28,
    SD_TYPE_IQ1_M   = 29,
    SD_TYPE_BF16    = 30,
    // SD_TYPE_Q4_0_4_4 = 31, support has been removed from gguf files
    // SD_TYPE_Q4_0_4_8 = 32,
    // SD_TYPE_Q4_0_8_8 = 33,
    SD_TYPE_TQ1_0 = 34,
    SD_TYPE_TQ2_0 = 35,
    // SD_TYPE_IQ4_NL_4_4 = 36,
    // SD_TYPE_IQ4_NL_4_8 = 37,
    // SD_TYPE_IQ4_NL_8_8 = 38,
    SD_TYPE_MXFP4   = 39,  // MXFP4 (1 block)
    SD_TYPE_NVFP4   = 40,  // NVFP4 (4 blocks, E4M3 scale)
    SD_TYPE_Q1_0    = 41,
    SD_TYPE_Q2_0    = 42,
    SD_TYPE_F8_E4M3 = 43,
    SD_TYPE_F8_E5M2 = 44,
    SD_TYPE_COUNT   = 45,
};

enum sd_log_level_t {
    SD_LOG_DEBUG,
    SD_LOG_VERBOSE,
    SD_LOG_INFO,
    SD_LOG_WARN,
    SD_LOG_ERROR
};

enum preview_t {
    PREVIEW_NONE,
    PREVIEW_PROJ,
    PREVIEW_TAE,
    PREVIEW_VAE,
    PREVIEW_COUNT
};

enum lora_apply_mode_t {
    LORA_APPLY_AUTO,
    LORA_APPLY_IMMEDIATELY,
    LORA_APPLY_AT_RUNTIME,
    LORA_APPLY_MODE_COUNT,
};

typedef struct {
    const sd_tensor_t* data;
    int fps;
    sd_audio_t audio;
} sd_video_t;

// Contiguous dimension first. Images: U8 [C,W,H], audio: F32 [C,N], video: U8 [C,W,H,T].
// create copies data; data_size must exactly match type and shape. Rank <= 8.
// Rank zero is a scalar; zero dimensions represent empty tensors.
SD_API sd_tensor_t* sd_tensor_create(
    sd_tensor_type_t type,
    size_t rank,
    const int64_t* shape,
    const void* data,
    size_t data_size);

// Creates an immutable tensor by copying consecutive equal-sized chunks.
SD_API sd_tensor_t* sd_tensor_create_from_chunks(sd_tensor_type_t type, size_t rank, const int64_t* shape, const void* const* chunks, size_t chunk_count, size_t chunk_bytes);

// retain returns the same immutable handle with one additional ownership reference.
SD_API sd_tensor_t* sd_tensor_retain(const sd_tensor_t* tensor);
SD_API void sd_tensor_free(sd_tensor_t* tensor);
SD_API sd_tensor_type_t sd_tensor_type(const sd_tensor_t* tensor);
SD_API size_t sd_tensor_rank(const sd_tensor_t* tensor);
SD_API int64_t sd_tensor_dim(const sd_tensor_t* tensor, size_t axis);
SD_API size_t sd_tensor_byte_size(const sd_tensor_t* tensor);
SD_API const void* sd_tensor_data(const sd_tensor_t* tensor);

// Saves a NumPy .npy file. NumPy shape is the reverse of sd_tensor shape.
// Failures use sd_get_last_error().
SD_API bool sd_tensor_save(const sd_tensor_t* tensor, const char* path);

// Decodes a video held in memory as the DGL video::load operation reads a file: AVI (RGB or
// MJPEG), animated WebP and independent-frame VP8 WebM are built in, and other formats use
// the FFmpeg fallback when it is available. fps is at most 1000000; 0 keeps the source
// frame rate and fails when the input has no fixed rate. max_frames 0 keeps every frame.
// frames_out receives U8 [3,W,H,T]. With samples_out, the soundtrack is returned as
// F32 [C,N] with its rate in *sample_rate_out, or NULL when the input has none.
// Free returned tensors with sd_tensor_free. Failures use sd_get_last_error().
SD_API sd_status_t sd_video_decode(const void* data,
                                   size_t size,
                                   int fps,
                                   size_t max_frames,
                                   sd_tensor_t** frames_out,
                                   sd_tensor_t** samples_out,
                                   uint32_t* sample_rate_out);

// Options

typedef struct {
    const char* name;
    const char* path;
} sd_embedding_t;

enum sd_vae_format_t {
    SD_VAE_FORMAT_AUTO = -1,
    SD_VAE_FORMAT_FLUX,
    SD_VAE_FORMAT_SD3,
    SD_VAE_FORMAT_FLUX2,
    SD_VAE_FORMAT_WAN,
    SD_VAE_FORMAT_COUNT,
};

typedef struct {
    const char* model_path;
    const char* clip_l_path;
    const char* clip_g_path;
    const char* clip_vision_path;
    const char* t5xxl_path;
    const char* llm_path;
    const char* llm_vision_path;
    const char* diffusion_model_path;
    const char* high_noise_diffusion_model_path;
    const char* uncond_diffusion_model_path;
    const char* embeddings_connectors_path;
    const char* vae_path;
    const char* audio_vae_path;
    const char* audio_encoder_path;
    const char* taesd_path;
    const char* control_net_path;
    const char* ip_adapter_path;
    const char* motion_module_path;
    const sd_embedding_t* embeddings;
    uint32_t embedding_count;
    const char* photo_maker_path;
    const char* pulid_weights_path;
    const char* tensor_type_rules;
    int n_threads;
    enum sd_type_t wtype;
    enum rng_type_t rng_type;
    enum rng_type_t sampler_rng_type;
    enum prediction_t prediction;
    enum lora_apply_mode_t lora_apply_mode;
    bool enable_mmap;
    bool flash_attn;
    bool diffusion_flash_attn;
    bool tae_preview_only;
    bool diffusion_conv_direct;
    bool vae_conv_direct;
    bool force_sdxl_vae_conv_scale;
    enum sd_vae_format_t vae_format;
    const char* max_vram;  // Optional per-device GiB budget for managed weights and runner buffers; 0 uses live free VRAM without an explicit budget
    bool disable_prefetch;  // Disable asynchronous next-segment weight prefetch
    bool eager_load;  // Load all params into the params backend at model-load time instead of lazily on first use
    // After prompt conditioning, unload TE/conditioner params from VRAM so diffusion can use the card.
    // Encode still runs on the TE runtime backend (GPU by default); only residency is released.
    bool release_te_after_encode;
    const char* backend;
    const char* params_backend;
    const char* split_mode;  // weight distribution for multi-device modules: layer (default) or row, or per-module assignments e.g. "diffusion=row"
    bool auto_fit;
    const char* rpc_servers;
    const char* model_args;
    bool disable_segmented_compute;  // Force monolithic graph execution even when automatic graph cutting would fit memory better
    bool batched_cfg;                // Run the conditional and unconditional CFG branches in one batched UNet forward when supported
    float linear_scale;              // Override linear input scaling; 0 keeps the model default
    float attn_scale;                // Override flash-attention K/V scaling; 0 keeps the model default
    const char* tokenizer;           // tokenizer.json path or main=FILE,clip-l=FILE,clip-g=FILE assignments; required for PiD and Lens
    bool sage_attn;
    int conditioning_cache_size;  // Maximum cached conditioning entries per context; 0 disables caching (default: 4)
    const char* flash_attn_mode;  // on/off/auto or module assignments (e.g. "auto,te=off"); NULL/empty honors legacy flags.
    const char* conv_direct_mode;  // on/off/auto or diffusion/vae/controlnet assignments; NULL/empty honors legacy flags.
    const char* conditioning_cache_dir;  // Optional directory for persisted text-conditioning cache entries.
} sd_ctx_params_t;

typedef sd_opt_t sd_ctx_opt_t;
typedef sd_opt_t sd_img_gen_opt_t;
typedef sd_opt_t sd_vid_gen_opt_t;
typedef sd_opt_t sd_upscaler_opt_t;
typedef sd_opt_t sd_upscale_opt_t;

// Parameter keys and types are documented in docs/guides/c_api.md.
// Setters replace values atomically; a failed setter preserves the previous value.
// Strings, arrays and media descriptors are copied. Tensor storage is retained;
// callers may free their tensor handles after a successful setter.
// Do not mutate/free params concurrently with an operation using them.
// The aliases share one C type; constructors bind their purpose at runtime.
SD_API sd_ctx_opt_t* sd_ctx_opt_create(void);
SD_API sd_img_gen_opt_t* sd_img_gen_opt_create(void);
SD_API sd_vid_gen_opt_t* sd_vid_gen_opt_create(void);
SD_API sd_upscaler_opt_t* sd_upscaler_opt_create(void);
SD_API sd_upscale_opt_t* sd_upscale_opt_create(void);
SD_API void sd_opt_free(sd_opt_t* params);

SD_API sd_status_t sd_opt_set_bool(sd_opt_t* params, const char* key, bool value);
SD_API sd_status_t sd_opt_set_int(sd_opt_t* params, const char* key, int64_t value);
SD_API sd_status_t sd_opt_set_float(sd_opt_t* params, const char* key, double value);
SD_API sd_status_t sd_opt_set_string(sd_opt_t* params, const char* key, const char* value);
SD_API sd_status_t sd_opt_set_tensor(sd_opt_t* params, const char* key, const sd_tensor_t* tensor);
SD_API sd_status_t sd_opt_set_tensors(
    sd_opt_t* params,
    const char* key,
    const sd_tensor_t* const* tensors,
    size_t count);
SD_API sd_status_t sd_opt_set_floats(sd_opt_t* params, const char* key, const float* values, size_t count);
SD_API sd_status_t sd_opt_set_ints(sd_opt_t* params, const char* key, const int32_t* values, size_t count);
SD_API sd_status_t sd_opt_set_loras(sd_opt_t* params, const char* key, const sd_lora_t* values, size_t count);
SD_API sd_status_t sd_opt_set_embeddings(
    sd_opt_t* params,
    const char* key,
    const sd_embedding_t* values,
    size_t count);
SD_API sd_status_t sd_opt_set_audios(sd_opt_t* params, const char* key, const sd_audio_t* values, size_t count);
SD_API sd_status_t sd_opt_set_videos(sd_opt_t* params, const char* key, const sd_video_t* values, size_t count);

// Setters/unset reject keys for another purpose. Unsetting an applicable known
// absent key succeeds; unknown keys fail. NULL is not a string value.
SD_API sd_status_t sd_opt_unset(sd_opt_t* params, const char* key);

// Context and generation

// Output pointers are required and set to NULL on failure. Context creation retains
// its own configuration; params may be freed immediately after the call returns.
SD_API sd_status_t sd_ctx_create(const sd_ctx_opt_t* params, sd_ctx_t** ctx_out);
SD_API void sd_ctx_free(sd_ctx_t* ctx);
// Borrows the context used for generation, or returns NULL if ctx is NULL.
// It shares component caches and callback registrations for progress and file
// access. It can run scripts between generation calls.
// Its lifetime is tied to ctx. Do not pass it to sd_dgl_ctx_free().
SD_API sd_dgl_ctx_t* sd_ctx_get_dgl_ctx(sd_ctx_t* ctx);
// Load the configured generation components into the cache without sampling.
// Weight placement follows eager_load and the memory budgets. Requires an idle
// context created without run_once.
SD_API sd_status_t sd_ctx_preload_models(sd_ctx_t* ctx);
// Copies the new model configuration into an idle context. The execution
// settings, callbacks, and DGL component cache belong to the existing context.
// Returns SD_STATUS_BUSY during generation, DGL execution, or a model probe.
SD_API sd_status_t sd_ctx_set_model_options(sd_ctx_t* ctx, const sd_ctx_opt_t* params);
// Applies to generated programs, model probing and scripts run on the borrowed
// DGL context. Register or clear while idle. Returns SD_STATUS_BUSY during
// generation, script execution or model probing. A NULL callback clears it.
SD_API sd_status_t sd_ctx_set_file_access_callback(sd_ctx_t* ctx, sd_dgl_file_access_cb_t callback, void* userdata);

SD_API sd_status_t sd_generate_image(sd_ctx_t* ctx, const sd_img_gen_opt_t* params, sd_result_t** result_out);
SD_API sd_status_t sd_generate_video(sd_ctx_t* ctx, const sd_vid_gen_opt_t* params, sd_result_t** result_out);

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t channel;
    uint8_t* data;
} sd_image_t;

// Probes model metadata lazily; returns a static string, or "Unknown" on error.
SD_API const char* sd_get_model_version_name(const sd_ctx_t* sd_ctx);
// Returns the frame count a video request for `frames` produces (Wan, for example, aligns
// 6 to 9), or 0 on error or when it does not fit in an int. model_options NULL uses the
// context's model; otherwise those model options are inspected without changing the context.
SD_API int sd_ctx_get_video_frame_count(sd_ctx_t* sd_ctx, const sd_ctx_opt_t* model_options, int frames);

typedef struct {
    sd_image_result_t* items;
    int count;
} sd_image_generation_result_t;

typedef struct {
    sd_image_t* frames;
    int frame_count;
    sd_audio_t* audio;
    int fps;
    char* generation_info;
} sd_video_generation_result_t;

typedef struct {
    // Semicolon-separated target=...,key=value rules. NULL preserves defaults.
    const char* rules;
} sd_image_preprocess_params_t;

typedef struct {
    sd_image_t* frames;
    int frame_count;
    int fps;
    sd_audio_t audio;
} sd_ref_video_t;

typedef struct {
    int* layers;
    size_t layer_count;
    float layer_start;
    float layer_end;
    float scale;
} sd_slg_params_t;

typedef struct {
    float txt_cfg;
    float img_cfg;
    float distilled_guidance;
    sd_slg_params_t slg;
} sd_guidance_params_t;

typedef struct {
    sd_guidance_params_t guidance;
    enum scheduler_t scheduler;
    enum sample_method_t sample_method;
    int sample_steps;
    float eta;
    int shifted_timestep;
    float* custom_sigmas;
    int custom_sigmas_count;
    float flow_shift;
    const char* extra_sample_args;
} sd_sample_params_t;

typedef struct {
    sd_image_t* id_images;
    int id_images_count;
    const char* id_embed_path;
    float style_strength;
} sd_pm_params_t;  // photo maker

typedef struct {
    const char* id_embedding_path;
    float id_weight;
} sd_pulid_params_t;

enum sd_cache_mode_t {
    SD_CACHE_DISABLED = 0,
    SD_CACHE_EASYCACHE,
    SD_CACHE_UCACHE,
    SD_CACHE_DBCACHE,
    SD_CACHE_TAYLORSEER,
    SD_CACHE_CACHE_DIT,
    SD_CACHE_SPECTRUM,
};

typedef struct {
    enum sd_cache_mode_t mode;
    float reuse_threshold;
    float start_percent;
    float end_percent;
    float error_decay_rate;
    bool use_relative_threshold;
    bool reset_error_on_compute;
    int Fn_compute_blocks;
    int Bn_compute_blocks;
    float residual_diff_threshold;
    int max_warmup_steps;
    int max_cached_steps;
    int max_continuous_cached_steps;
    int taylorseer_n_derivatives;
    int taylorseer_skip_interval;
    const char* scm_mask;
    bool scm_policy_dynamic;
    float spectrum_w;
    int spectrum_m;
    float spectrum_lam;
    int spectrum_window_size;
    float spectrum_flex_window;
    int spectrum_warmup_steps;
    float spectrum_stop_percent;
} sd_cache_params_t;

typedef struct {
    bool is_high_noise;
    float multiplier;
    const char* path;
} sd_lora_t;

enum sd_hires_upscaler_t {
    SD_HIRES_UPSCALER_NONE,
    SD_HIRES_UPSCALER_LATENT,
    SD_HIRES_UPSCALER_LATENT_NEAREST,
    SD_HIRES_UPSCALER_LATENT_NEAREST_EXACT,
    SD_HIRES_UPSCALER_LATENT_ANTIALIASED,
    SD_HIRES_UPSCALER_LATENT_BICUBIC,
    SD_HIRES_UPSCALER_LATENT_BICUBIC_ANTIALIASED,
    SD_HIRES_UPSCALER_LANCZOS,
    SD_HIRES_UPSCALER_NEAREST,
    SD_HIRES_UPSCALER_MODEL,
    SD_HIRES_UPSCALER_COUNT,
};

typedef void (*sd_log_cb_t)(enum sd_log_level_t level, const char* text, void* data);
// Set use_output_thread to queue callbacks on the library's output thread.
// Otherwise, each callback runs on its emitting thread and may run concurrently
// with other log callbacks. A NULL callback clears the registration.
// Ordinary calls drain queued logs and wait for the previous callback to finish.
// Calls from a log callback or the output thread skip these waits and discard
// pending deliveries to the previous callback. Keep its data valid until any
// invocations already in flight finish. Call outside locks the callback may need.
SD_API void sd_set_log_callback(sd_log_cb_t sd_log_cb, void* data, bool use_output_thread);

typedef struct {
    int frame_count;
    const sd_tensor_t* const* frames;
} sd_progress_frames_t;

typedef struct {
    int sample_pass;
    float step_seconds;
    sd_progress_frames_t denoised;
    sd_progress_frames_t noisy;
} sd_sampling_progress_t;

typedef struct {
    uint64_t bytes_processed;
    float elapsed_seconds;
} sd_loading_progress_t;

typedef struct {
    const sd_lora_t* loras;
    uint32_t lora_count;
    const char* prompt;
    const char* negative_prompt;
    int clip_skip;
    sd_image_t init_image;
    sd_image_t end_image;
    sd_image_t* ref_images;
    int ref_images_count;
    sd_ref_video_t* ref_videos;
    int ref_videos_count;
    sd_audio_t* ref_audios;
    int ref_audios_count;
    sd_image_t* control_frames;
    int control_frames_size;
    int width;
    int height;
    sd_sample_params_t sample_params;
    sd_sample_params_t high_noise_sample_params;
    float moe_boundary;
    float strength;
    int64_t seed;
    int video_frames;
    int fps;
    float vace_strength;
    sd_tiling_params_t vae_tiling_params;
    sd_cache_params_t cache;
    sd_hires_params_t hires;
    bool circular_x;
    bool circular_y;
    sd_image_preprocess_params_t image_preprocess;
    const char* ref_image_args;
} sd_vid_gen_params_t;

typedef struct sd_ctx_t sd_ctx_t;
struct ggml_tensor;

typedef void (*sd_log_cb_t)(enum sd_log_level_t level, const char* text, void* data);
typedef void (*sd_progress_cb_t)(int step, int steps, float time, void* data);
typedef struct {
    const char* stage;
    const char* detail;
    const char* unit;
    int64_t completed;
    int64_t total;
    // "sampling" carries sd_sampling_progress_t. Counted "loading" carries
    // sd_loading_progress_t.
    // NULL when there is no payload. Only interpret data for a recognized stage.
    const void* stage_data;
} sd_generation_progress_t;
typedef void (*sd_generation_progress_cb_t)(const sd_generation_progress_t* progress, void* data);

typedef struct {
    // NULL or "none" disables previews. Other modes are "proj", "tae" and "vae".
    const char* mode;
    // A positive interval N selects every Nth logical step. A negative interval
    // selects logical step -interval. Zero selects the first pass's final step.
    int interval;
    bool denoised;
    bool noisy;
} sd_preview_options_t;

typedef struct {
    bool console_progress;
    sd_preview_options_t preview;
} sd_progress_options_t;

// Register or clear while idle. A NULL callback clears registration and ignores
// options. When registering, a NULL options pointer uses defaults. Options are
// copied. Invalid options preserve the previous registration. Built-in progress
// is shown when no callback is registered or console_progress is true.
// Callbacks run synchronously on the executing thread and must not throw.
// The event, strings, payloads and frames are borrowed until the callback
// returns. Use sd_tensor_retain() to keep a frame. total == 0 means unknown.
// Each sampling pass starts at completed == 0 and reports each completed logical
// step once. sample_pass counts from 1 per request, including across batch images.
SD_API sd_status_t sd_ctx_set_progress_callback(
    sd_ctx_t* ctx,
    sd_generation_progress_cb_t callback,
    void* userdata,
    const sd_progress_options_t* options);

// ControlNet hot-swap APIs are not safe to call while generation is in flight.
SD_API bool sd_ctx_load_control_net(sd_ctx_t* sd_ctx, const char* path);
SD_API bool sd_ctx_unload_control_net(sd_ctx_t* sd_ctx);
SD_API bool sd_ctx_has_control_net(const sd_ctx_t* sd_ctx);

SD_API const char* sd_type_name(enum sd_type_t type);
SD_API enum sd_type_t str_to_sd_type(const char* str);
SD_API const char* sd_rng_type_name(enum rng_type_t rng_type);
SD_API enum rng_type_t str_to_rng_type(const char* str);
SD_API const char* sd_sample_method_name(enum sample_method_t sample_method);
SD_API enum sample_method_t str_to_sample_method(const char* str);
SD_API const char* sd_scheduler_name(enum scheduler_t scheduler);
SD_API enum scheduler_t str_to_scheduler(const char* str);
SD_API const char* sd_prediction_name(enum prediction_t prediction);
SD_API enum prediction_t str_to_prediction(const char* str);
SD_API const char* sd_preview_name(enum preview_t preview);
SD_API enum preview_t str_to_preview(const char* str);
SD_API const char* sd_lora_apply_mode_name(enum lora_apply_mode_t mode);
SD_API enum lora_apply_mode_t str_to_lora_apply_mode(const char* str);
SD_API const char* sd_hires_upscaler_name(enum sd_hires_upscaler_t upscaler);
SD_API enum sd_hires_upscaler_t str_to_sd_hires_upscaler(const char* str);
SD_API const char* sd_control_type_name(enum sd_control_type_t control_type);
// Also accepts the names of the kinds a type stands for (hed, lineart, mlsd, ...);
// returns SD_CONTROL_TYPE_COUNT when the name is unknown.
SD_API enum sd_control_type_t str_to_sd_control_type(const char* str);

SD_API void sd_cache_params_init(sd_cache_params_t* cache_params);
SD_API void sd_hires_params_init(sd_hires_params_t* hires_params);

SD_API void sd_ctx_params_init(sd_ctx_params_t* sd_ctx_params);
SD_API char* sd_ctx_params_to_str(const sd_ctx_params_t* sd_ctx_params);

SD_API sd_ctx_t* new_sd_ctx(const sd_ctx_params_t* sd_ctx_params);
SD_API void free_sd_ctx(sd_ctx_t* sd_ctx);
SD_API void free_sd_audio(sd_audio_t* audio);

SD_API void sd_sample_params_init(sd_sample_params_t* sample_params);
SD_API char* sd_sample_params_to_str(const sd_sample_params_t* sample_params);

// Requires a loaded context; returns a static string owned by the library, or "Unknown".
SD_API const char* sd_get_model_version_name(const sd_ctx_t* sd_ctx);

SD_API enum sample_method_t sd_get_default_sample_method(const sd_ctx_t* sd_ctx);
SD_API enum scheduler_t sd_get_default_scheduler(const sd_ctx_t* sd_ctx, enum sample_method_t sample_method);

// Image upscaling

SD_API sd_status_t sd_upscaler_create(const sd_upscaler_opt_t* opt, sd_upscaler_t** out);
SD_API void sd_upscaler_free(sd_upscaler_t* upscaler);
// Same registration and console progress options as sd_ctx_set_progress_callback.
SD_API sd_status_t sd_upscaler_set_progress_callback(
    sd_upscaler_t* upscaler,
    sd_generation_progress_cb_t callback,
    void* userdata,
    const sd_progress_options_t* options);
SD_API sd_status_t sd_upscale(sd_upscaler_t* upscaler, const sd_upscale_opt_t* opt, sd_result_t** out);
SD_API int sd_upscaler_get_scale(const sd_upscaler_t* upscaler);

// Reads model metadata only; returns 0 if it is not a recognized RGB upscaler.
SD_API int sd_upscaler_probe_scale(const char* model_path);

// DGL (Diffusion Graph Language)

SD_API const char* sd_dgl_builtin_catalog(void);

// A context shares loaded components across scripts and runs one script at a time.
// Keep the context alive until all calls using it return.
SD_API sd_dgl_ctx_t* sd_dgl_ctx_create(void);
// Creates a context that releases models after their last use in each run.
SD_API sd_dgl_ctx_t* sd_dgl_ctx_create_once(void);
SD_API void sd_dgl_ctx_free(sd_dgl_ctx_t* ctx);
// Sets options on an idle context: max_vram, max_ram, conditioning_cache_size, batched_cfg,
// n_threads, auto_fit, enable_mmap, eager_load, disable_prefetch, disable_segmented_compute,
// embed_metadata (default on for DGL image/video saves) and log_execution_time
// (default on for total DGL graph execution time).
// Threading, placement and weight-loading options invalidate cached models when changed.
SD_API bool sd_dgl_ctx_set(sd_dgl_ctx_t* ctx, const char* key, const char* value);

// Unloads cached model components and clears idle buffer caches on supported backends.
// The context keeps its settings and callbacks.
// Subsequent requests reload components as needed. Returns SD_STATUS_BUSY during execution.
SD_API sd_status_t sd_dgl_ctx_unload_models(sd_dgl_ctx_t* ctx);

// Same registration contract as sd_ctx_set_file_access_callback. A NULL
// callback restores file access according to the process's permissions.
SD_API sd_status_t sd_dgl_ctx_set_file_access_callback(sd_dgl_ctx_t* ctx, sd_dgl_file_access_cb_t callback, void* userdata);

// Same callback contract as sd_ctx_set_progress_callback. In DGL scripts,
// supply preview(decoder=...) for decoder-based previews.
SD_API sd_status_t sd_dgl_ctx_set_progress_callback(
    sd_dgl_ctx_t* ctx,
    sd_generation_progress_cb_t callback,
    void* userdata,
    const sd_progress_options_t* options);

typedef enum {
    SD_DGL_INPUT_TENSOR,
    SD_DGL_INPUT_BYTES,
    SD_DGL_INPUT_STRING,
} sd_dgl_input_kind_t;

typedef struct {
    const char* name;
    sd_dgl_input_kind_t kind;
    union {
        const sd_tensor_t* tensor;
        struct {
            const void* data;
            size_t size;
        } bytes;
        const char* string;
    } value;
} sd_dgl_input_t;

// Checks syntax and types without creating a context or loading models.
// Set allow_tensor_inputs to accept named tensor parameters in fn main(name, ...).
SD_API sd_status_t sd_dgl_check(const char* source, bool allow_tensor_inputs);

// Checks source with the same named bindings as sd_dgl_run, without a context,
// copying input values, or loading models.
SD_API sd_status_t sd_dgl_check_inputs(const char* source, const sd_dgl_input_t* inputs, size_t input_count);

// Compiles source once per call, binds inputs and executes in the required context.
// Supply every main parameter exactly once, or NULL, 0 for no inputs.
// The run retains tensors and copies strings and byte inputs. Strings are
// NUL-terminated. Byte inputs can contain NUL.
// On failure, *result_out is NULL. Compare the return value with SD_STATUS_OK.
SD_API sd_status_t sd_dgl_run(
    sd_dgl_ctx_t* ctx,
    const char* source,
    const sd_dgl_input_t* inputs,
    size_t input_count,
    sd_dgl_result_t** result_out);
// Thread-safe. Requests cooperative cancellation of the current run only,
// including during compilation; it is checked before execution begins.
// An idle context accepts the request without queuing it for the next run.
SD_API sd_status_t sd_dgl_ctx_cancel(sd_dgl_ctx_t* ctx);
// Alias for sd_get_last_error().
SD_API const char* sd_dgl_error(void);

SD_API void sd_dgl_result_free(sd_dgl_result_t* result);

typedef enum {
    SD_DGL_VALUE_INVALID = 0,
    SD_DGL_VALUE_BOOL,
    SD_DGL_VALUE_INT,
    SD_DGL_VALUE_NUMBER,
    SD_DGL_VALUE_STRING,
    SD_DGL_VALUE_TENSOR,
    SD_DGL_VALUE_LIST,
    SD_DGL_VALUE_DICT,
    SD_DGL_VALUE_OPAQUE = 11,
    SD_DGL_VALUE_VOID = 12,
    SD_DGL_VALUE_BYTES = 13,
} sd_dgl_value_kind_t;

// Structured values, names and tensor handles are borrowed from the result.
// Retain tensors to use them after the result is freed.
SD_API const sd_dgl_value_t* sd_dgl_result_root(const sd_dgl_result_t* result);
SD_API sd_dgl_value_kind_t sd_dgl_value_kind(const sd_dgl_value_t* value);
SD_API size_t sd_dgl_value_count(const sd_dgl_value_t* value);
SD_API const sd_dgl_value_t* sd_dgl_value_at(const sd_dgl_value_t* value, size_t index);
SD_API const char* sd_dgl_value_name(const sd_dgl_value_t* value);
SD_API const sd_dgl_value_t* sd_dgl_value_field(const sd_dgl_value_t* value, const char* name);
SD_API sd_status_t sd_dgl_value_get_bool(const sd_dgl_value_t* value, bool* out);
SD_API sd_status_t sd_dgl_value_get_int(const sd_dgl_value_t* value, int64_t* out);
SD_API sd_status_t sd_dgl_value_get_number(const sd_dgl_value_t* value, double* out);
SD_API sd_status_t sd_dgl_value_get_string(const sd_dgl_value_t* value, const char** out, size_t* size);
// Borrowed immutable bytes, valid until the result is freed. No NUL terminator.
SD_API sd_status_t sd_dgl_value_get_bytes(const sd_dgl_value_t* value, const void** out, size_t* size);
SD_API const sd_tensor_t* sd_dgl_value_tensor(const sd_dgl_value_t* value);

// Flat tensor convenience access. Scalar values are materialized as tensors on demand.
SD_API const char* sd_dgl_result_type(const sd_dgl_result_t* result);
SD_API size_t sd_dgl_result_count(const sd_dgl_result_t* result);
SD_API const char* sd_dgl_result_name(const sd_dgl_result_t* result, size_t index);
// Borrowed read-only tensor. Use sd_tensor_retain() to keep it past result free.
SD_API const sd_tensor_t* sd_dgl_result_tensor(const sd_dgl_result_t* result, const char* name);

// Weight types and model conversion

enum sd_cancel_mode_t {
    // Stop the current generation as soon as possible.
    SD_CANCEL_ALL,
    // Finish the current image sample, then skip additional batch latents and return completed images.
    SD_CANCEL_NEW_LATENTS,
    // Clear a pending cancellation request.
    SD_CANCEL_RESET
};

SD_API void sd_cancel_generation(sd_ctx_t* sd_ctx, enum sd_cancel_mode_t mode);

// Warm text-encoder conditioning cache (prompt embeddings kept after encode).
// sd_conditioning_cache_to_json returns a malloc'd UTF-8 object the caller frees with free().
// Returns NULL when the context is missing.
SD_API char* sd_conditioning_cache_to_json(const sd_ctx_t* sd_ctx);
SD_API void sd_conditioning_cache_clear(sd_ctx_t* sd_ctx);
SD_API bool sd_conditioning_cache_erase(sd_ctx_t* sd_ctx, const char* id);
// Drops entries older than max_age_seconds. Negative ages are ignored. Returns removed count, or -1.
SD_API int sd_conditioning_cache_purge_older_than(sd_ctx_t* sd_ctx, int64_t max_age_seconds);

SD_API void sd_vid_gen_params_init(sd_vid_gen_params_t* sd_vid_gen_params);
SD_API bool generate_video(sd_ctx_t* sd_ctx,
                           const sd_vid_gen_params_t* sd_vid_gen_params,
                           sd_video_generation_result_t** result_out);

typedef struct upscaler_ctx_t upscaler_ctx_t;

SD_API upscaler_ctx_t* new_upscaler_ctx(const char* esrgan_path,
                                        bool direct,
                                        int n_threads,
                                        int tile_size,
                                        const char* backend,
                                        const char* params_backend);
SD_API void free_upscaler_ctx(upscaler_ctx_t* upscaler_ctx);

SD_API bool upscale(upscaler_ctx_t* upscaler_ctx,
                    sd_image_t input_image,
                    uint32_t upscale_factor,
                    sd_image_generation_result_t** result_out);

SD_API int get_upscale_factor(upscaler_ctx_t* upscaler_ctx);
// Reads model metadata only; returns 0 if the file is not a recognized RGB ESRGAN model.
SD_API int get_upscaler_model_scale(const char* model_path);

typedef struct video_upscaler_ctx_t video_upscaler_ctx_t;

typedef struct {
    const char* diffusion_model_path;
    const char* vae_path;
    // Explicit output scale; RelayVSR requires 2 or 4 matching both checkpoints.
    int upscale_factor;
    int n_threads;
    const char* backend;
    const char* params_backend;
    // auto/on/off or diffusion/vae assignments; null selects auto.
    const char* flash_attn_mode;
    const char* conv_direct_mode;
} sd_video_upscaler_ctx_params_t;

typedef struct {
    const sd_image_t* frames;
    int frame_count;
    int fps;
    int64_t seed;
    // RelayVSR reference window, including both endpoints; defaults to 16.
    int window_size;
    // SeedVR2 independent temporal chunks in input frames (1 or 4n+1); defaults to 5.
    int temporal_chunk_size;
} sd_video_upscale_params_t;

SD_API void sd_video_upscaler_ctx_params_init(sd_video_upscaler_ctx_params_t* params);
SD_API void sd_video_upscale_params_init(sd_video_upscale_params_t* params);
SD_API video_upscaler_ctx_t* new_video_upscaler_ctx(const sd_video_upscaler_ctx_params_t* params);
SD_API void free_video_upscaler_ctx(video_upscaler_ctx_t* ctx);
// Frames are RGB, have equal dimensions, and remain owned by the caller.
// Free the result with free_sd_video_generation_result().
SD_API bool upscale_video(video_upscaler_ctx_t* ctx,
                          const sd_video_upscale_params_t* params,
                          sd_video_generation_result_t** result_out);

typedef struct adetailer_ctx_t adetailer_ctx_t;

typedef struct {
    const char* prompt;
    const char* negative_prompt;
    const char* extra_ad_args;
} sd_adetailer_params_t;

SD_API adetailer_ctx_t* new_adetailer_ctx(const char* detector_path,
                                          int n_threads,
                                          const char* backend,
                                          const char* params_backend);
SD_API void free_adetailer_ctx(adetailer_ctx_t* adetailer_ctx);
SD_API bool adetail_image(adetailer_ctx_t* adetailer_ctx,
                          sd_ctx_t* sd_ctx,
                          sd_image_t input_image,
                          const sd_adetailer_params_t* adetailer_params,
                          const sd_img_gen_params_t* inpaint_params,
                          sd_image_generation_result_t** result_out);

SD_API bool convert(const char* input_path,
                    const char* vae_path,
                    const char* output_path,
                    enum sd_type_t output_type,
                    const char* tensor_type_rules,
                    bool convert_name);

SD_API bool convert_with_components(const char* model_path,
                                    const char* clip_l_path,
                                    const char* clip_g_path,
                                    const char* t5xxl_path,
                                    const char* diffusion_model_path,
                                    const char* vae_path,
                                    const char* output_path,
                                    enum sd_type_t output_type,
                                    const char* tensor_type_rules,
                                    bool convert_name,
                                    int n_threads,
                                    const sd_lora_t* loras,
                                    int lora_count);

SD_API bool preprocess_canny(sd_image_t image,
                             float high_threshold,
                             float low_threshold,
                             float weak,
                             float strong,
                             bool inverse);

SD_API bool load_imatrix(const char* imatrix_path);
SD_API void save_imatrix(const char* imatrix_path);
SD_API void enable_imatrix_collection(void);
SD_API void disable_imatrix_collection(void);

SD_API const char* sd_commit(void);
SD_API const char* sd_version(void);

// List available ggml backend devices, one `name<TAB>description` per line.
// The names are the device names accepted by the --backend / --params-backend
// assignment specs. Returns the number of bytes required, excluding the null
// terminator. Passing nullptr or buffer_size 0 only queries the required size.
SD_API size_t sd_list_devices(char* buffer, size_t buffer_size);
// Report the free and total memory in bytes of the device named `device`, a
// name from sd_list_devices such as CUDA0. The figures come from the backend
// and may be estimates; both are zero when the backend has none available.
// Returns false if the device is not found or a pointer is null.
SD_API bool sd_device_memory(const char* device, size_t* free_bytes, size_t* total_bytes);

// Register comma-separated RPC endpoints (host:port) before listing devices.
// Repeated endpoints are safe; nullptr or an empty string is a no-op.
// Returns false if RPC is unavailable or an endpoint has no usable devices.
SD_API bool sd_add_rpc_servers(const char* servers);

// for C API, caller needs to call free_sd_images to free the memory after use
// This helps avoid CRT problems on Windows when memory is allocated in the library but freed in the caller, which may use a different CRT.
SD_API void free_sd_images(sd_image_t* result_images, int num_images);

#ifdef __cplusplus
}
#endif

#endif  // __STABLE_DIFFUSION_H__
