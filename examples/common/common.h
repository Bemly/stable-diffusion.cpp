#ifndef __EXAMPLES_COMMON_COMMON_H__
#define __EXAMPLES_COMMON_COMMON_H__

#include "generation_metadata.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "log.h"
#include "resource_owners.hpp"
#include "stable-diffusion.h"

// The command-line argument at `index` as UTF-8 (on Windows, read again from
// the UTF-16 command line: argv itself is in the ANSI code page).
std::string argv_to_utf8(int index, const char** argv);

#define SAFE_STR(s) ((s) ? (s) : "")
#define BOOL_STR(b) ((b) ? "true" : "false")

extern const char* const modes_str[];
#define SD_ALL_MODES_STR "img_gen, adetailer, vid_gen, convert, upscale, metadata, vid_upscale"

enum SDMode {
    IMG_GEN,
    ADETAILER,
    VID_GEN,
    CONVERT,
    UPSCALE,
    METADATA,
    VID_UPSCALE,
    MODE_COUNT
};

struct StringOption {
    std::string short_name;
    std::string long_name;
    std::string desc;
    int concat;
    std::string* target;
};

struct IntOption {
    std::string short_name;
    std::string long_name;
    std::string desc;
    int* target;
};

struct FloatOption {
    std::string short_name;
    std::string long_name;
    std::string desc;
    float* target;
};

struct BoolOption {
    std::string short_name;
    std::string long_name;
    std::string desc;
    bool keep_true;
    bool* target;
};

struct ManualFunction {
    std::function<int(int, const char**, int, bool&)> _func;

    ManualFunction() = default;

    ManualFunction(std::function<int(int argc, const char** argv, int index, bool& valid)> func)
        : _func(std::move(func)) {
    }

    template <typename F>
    ManualFunction(F func)
        : _func(make_function(func)) {
    }

    int operator()(int argc, const char** argv, int index, bool& valid) const {
        return _func(argc, argv, index, valid);
    }

private:
    template <typename F>
    static std::function<int(int, const char**, int, bool&)> make_function(F func) {
        if constexpr (std::is_invocable_v<F, int, const char**, int, bool&>) {
            return func;
        } else {
            return [func](int argc, const char** argv, int index, bool&) {
                return func(argc, argv, index);
            };
        }
    }
};

struct ManualOption {
    std::string short_name;
    std::string long_name;
    std::string desc;
    ManualFunction cb;
};

struct ArgOptions {
    std::vector<StringOption> string_options;
    std::vector<IntOption> int_options;
    std::vector<FloatOption> float_options;
    std::vector<BoolOption> bool_options;
    std::vector<ManualOption> manual_options;

    static std::string wrap_text(const std::string& text, size_t width, size_t indent);
    void print() const;
};

void add_log_options(ArgOptions& options, sd_log_level_t& level);
bool parse_options(int argc, const char** argv, const std::vector<ArgOptions>& options_list);
bool decode_base64_bytes_strict(std::string_view encoded, std::vector<uint8_t>& bytes);
bool decode_base64_image(const std::string& encoded_input,
                         int target_channels,
                         int expected_width,
                         int expected_height,
                         SDImageOwner& out_image);

struct SDContextParams {
    int n_threads               = -1;
    int conditioning_cache_size = 4;
    std::string conditioning_cache_dir;
    std::string model_path;
    std::string clip_l_path;
    std::string clip_g_path;
    std::string clip_vision_path;
    std::string t5xxl_path;
    std::string llm_path;
    std::string llm_vision_path;
    std::string tokenizer;
    std::string diffusion_model_path;
    std::string high_noise_diffusion_model_path;
    std::string uncond_diffusion_model_path;
    std::string embeddings_connectors_path;
    std::string vae_path;
    std::string vae_format = "auto";
    std::string audio_vae_path;
    std::string audio_encoder_path;
    std::string taesd_path;
    std::string esrgan_path;
    std::string control_net_path;
    std::string ip_adapter_path;
    std::string motion_module_path;
    std::string embedding_dir;
    std::string photo_maker_path;
    std::string pulid_weights_path;
    sd_type_t wtype = SD_TYPE_COUNT;
    std::string tensor_type_rules;
    std::string lora_model_dir = ".";
    std::string hires_upscalers_dir;

    std::map<std::string, std::string> embedding_map;
    std::vector<sd_embedding_t> embedding_vec;

    std::optional<std::string> rng_type;
    std::optional<std::string> sampler_rng_type;
    bool offload_params_to_cpu = false;
    std::optional<std::string> max_vram;
    std::optional<std::string> max_ram;
    std::optional<bool> disable_prefetch;
    std::optional<bool> disable_segmented_compute;
    std::optional<bool> eager_load;
    std::optional<bool> run_once;
    std::optional<bool> batched_cfg;
    std::optional<std::string> backend;
    std::optional<std::string> params_backend;
    std::optional<std::string> split_mode;
    std::optional<std::string> model_args;
    std::optional<bool> auto_fit;
    std::optional<std::string> rpc_servers;
    bool list_devices = false;
    std::string effective_backend;
    std::string effective_params_backend;
    std::optional<bool> enable_mmap;
    bool control_net_cpu = false;
    bool clip_on_cpu     = false;
    bool vae_on_cpu      = false;
    // --attn-type and its aliases append to this spec in command-line order; later defaults
    // and module assignments override earlier ones.
    std::optional<std::string> attn_type;
    std::optional<std::string> conv_direct_mode;
    std::optional<std::string> linear_type;
    std::optional<bool> diffusion_conv_direct;
    std::optional<bool> vae_conv_direct;
    std::optional<bool> taesd_preview_only;

    std::optional<std::string> prediction;
    std::optional<std::string> lora_apply_mode;

    std::optional<bool> force_sdxl_vae_conv_scale;
    std::optional<float> linear_scale;
    std::optional<float> attn_scale;

    ArgOptions get_options();
    bool print_devices() const;
    void build_embedding_map();
    void prepare_backend_assignments();
    bool resolve(SDMode mode);
    bool validate(SDMode mode);
    bool resolve_and_validate(SDMode mode);
    std::string to_string() const;
    SDOptPtr to_context_opt();
    bool configure_dgl(sd_dgl_ctx_t* ctx) const;
    bool register_rpc_devices() const;
    bool append_attn_type(const char* option, const std::string& spec);
};

struct SDGenerationParams {
    // User-facing input fields.
    std::string prompt;
    std::string negative_prompt;
    std::string ad_model_path;
    std::string ad_prompt;
    std::string ad_negative_prompt;
    std::string extra_ad_args;
    int clip_skip             = -1;  // <= 0 represents unspecified
    int width                 = -1;
    int height                = -1;
    int batch_count           = 1;
    int qwen_image_layers     = 3;
    int64_t seed              = 42;
    float strength            = 0.75f;
    float control_strength    = 0.9f;
    float ip_adapter_strength = 1.0f;
    bool increase_ref_index   = false;
    bool embed_image_metadata = true;

    std::string init_image_path;
    std::string latent_in_path;
    std::string latent_out_path;
    int start_at_step = 0;
    int end_at_step   = -1;
    std::string add_noise = "on";
    std::string end_image_path;
    std::string mask_image_path;
    std::string control_image_path;
    std::string control_type;
    std::string ip_adapter_image_path;
    std::vector<std::string> ref_image_paths;
    std::vector<std::string> ref_video_paths;
    std::vector<std::string> ref_video_audio_paths;
    std::vector<std::string> ref_audio_paths;
    std::string control_video_path;
    std::string control_video;

    sd_sample_params_t sample_params;
    sd_sample_params_t high_noise_sample_params;
    std::string extra_sample_args;
    std::string high_noise_extra_sample_args;
    std::vector<int> skip_layers            = {7, 8, 9};
    std::vector<int> high_noise_skip_layers = {7, 8, 9};

    std::vector<float> custom_sigmas;

    std::string cache_mode;
    std::string cache_option;
    std::string scm_mask;
    bool scm_policy_dynamic = true;
    sd_cache_params_t cache_params{};

    float moe_boundary                   = 0.875f;
    int video_frames                     = 1;
    int fps                              = 16;
    float vace_strength                  = 1.f;
    sd_tiling_params_t vae_tiling_params = {false, false, 0, 0, 0.5f, 0.0f, 0.0f, nullptr};
    std::string extra_tiling_args;

    std::string ref_image_args;
    std::string image_preprocess;

    std::string pm_id_images_dir;
    std::string pm_id_embed_path;
    float pm_style_strength = 20.f;

    std::string pulid_id_embedding_path;
    float pulid_id_weight = 1.0f;

    int upscale_repeats   = 1;
    int upscale_tile_size = 128;

    bool circular   = false;
    bool circular_x = false;
    bool circular_y = false;

    bool hires_enabled         = false;
    std::string hires_upscaler = "Latent";
    std::string hires_upscaler_model_path;
    float hires_scale              = 2.f;
    int hires_width                = 0;
    int hires_height               = 0;
    int hires_steps                = 0;
    float hires_denoising_strength = 0.7f;
    int hires_upscale_tile_size    = 128;
    std::vector<float> hires_custom_sigmas;

    std::map<std::string, float> lora_map;
    std::map<std::string, float> high_noise_lora_map;

    // Derived and normalized fields.
    std::string prompt_with_lora;  // for metadata record only
    std::vector<sd_lora_t> lora_vec;
    sd_hires_upscaler_t resolved_hires_upscaler;
    sd_control_type_t resolved_control_type = SD_CONTROL_TYPE_NONE;

    // Owned execution payload.
    SDImageOwner init_image;
    SDImageOwner end_image;
    std::vector<SDImageOwner> ref_images;
    std::map<std::string, SDImageOwner> prompt_images;
    std::vector<std::vector<SDImageOwner>> ref_videos;
    std::vector<SDAudioOwner> ref_video_audios;
    std::vector<SDAudioOwner> ref_video_file_audios;
    std::vector<SDAudioOwner> ref_audios;
    SDImageOwner mask_image;
    SDImageOwner control_image;
    SDImageOwner ip_adapter_image;
    std::vector<SDImageOwner> pm_id_images;
    std::vector<SDImageOwner> control_frames;

    // Backing storage for sd_img_gen_params_t view fields.
    std::vector<sd_image_t> ref_image_views;
    std::vector<std::vector<sd_image_t>> ref_video_frame_views;
    std::vector<sd_ref_video_t> ref_video_views;
    std::vector<sd_audio_t> ref_audio_views;
    std::vector<sd_image_t> pm_id_image_views;
    std::vector<sd_image_t> control_frame_views;

    SDGenerationParams();
    SDGenerationParams(const SDGenerationParams& other)                = default;
    SDGenerationParams& operator=(const SDGenerationParams& other)     = default;
    SDGenerationParams(SDGenerationParams&& other) noexcept            = default;
    SDGenerationParams& operator=(SDGenerationParams&& other) noexcept = default;
    ArgOptions get_options();
    bool from_json_str(const std::string& json_str,
                       const std::function<std::string(const std::string&)>& lora_path_resolver = {});
    bool parse_image_preprocess_json(const std::string& json_str);
    bool parse_prompt_images_json(const std::string& json_str);
    bool decode_control_video(sd_ctx_t* ctx, const sd_ctx_opt_t* model_options = nullptr);
    bool initialize_cache_params();
    bool extract_and_remove_lora(const std::string& lora_model_dir);
    bool width_and_height_are_set() const;
    void set_width_and_height_if_unset(int w, int h);
    int get_resolved_width() const;
    int get_resolved_height() const;
    bool resolve(const std::string& lora_model_dir, const std::string& hires_upscalers_dir, bool strict = false, bool validate_missing_loras = false);
    bool validate(SDMode mode);
    bool resolve_and_validate(SDMode mode,
                              const std::string& lora_model_dir,
                              const std::string& hires_upscalers_dir,
                              bool strict = false);
    sd_img_gen_params_t to_sd_img_gen_params_t();
    sd_vid_gen_params_t to_sd_vid_gen_params_t();
    std::string to_string() const;
};

std::string version_string();
#endif  // __EXAMPLES_COMMON_COMMON_H__
