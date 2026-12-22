#include <stdio.h>
#include <string.h>
#include <time.h>
#include <algorithm>
#include <cctype>
#include <climits>
#include <filesystem>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

// #include "preprocessing.hpp"
#include "stable-diffusion.h"

#include "common/common.h"
#include "common/media_io.h"
#include "common/resource_owners.hpp"
#include "dgl.h"
#include "media_input.h"
#include "metadata_report.h"

namespace fs = std::filesystem;

const char* previews_str[] = {
    "none",
    "proj",
    "tae",
    "vae",
};

std::regex format_specifier_regex("(?:[^%]|^)(?:%%)*(%\\d{0,3}d)");

struct SDCliParams {
    std::string input_frames;
    int video_upscale_factor    = 0;
    int vsr_window_size         = 16;
    int vsr_temporal_chunk_size = 5;
    SDMode mode                 = IMG_GEN;
    std::string output_path     = "output.png";
    int output_begin_idx        = -1;
    int compression_quality     = 90;
    std::string image_path;
    std::string metadata_format = "text";

    sd_log_level_t log_level = SD_LOG_INFO;
    bool convert_name        = false;

    std::string preview_method = "none";
    int preview_interval       = 1;
    std::string preview_path;
    int preview_fps     = 16;
    bool preview_noisy  = false;
    bool color          = false;
    bool metadata_raw   = false;
    bool metadata_brief = false;
    bool metadata_all   = false;

    std::string imatrix_out;
    std::vector<std::string> imatrix_in;

    bool normal_exit = false;

    ArgOptions get_options() {
        ArgOptions options;

        options.string_options = {
            {"", "--input-frames", "directory of ordered RGB frames for vid_upscale (use -i for a single image)", 0, &input_frames},
            {"-o",
             "--output",
             "path to write result image to. you can use printf-style %d format specifiers for image sequences (default: ./output.png) (eg. output_%03d.png). Single-file video outputs support .avi, .webm, animated .webp, and .mp4 (FFmpeg)",
             0,
             &output_path},
            {"",
             "--image",
             "path to the image or video to inspect (for metadata mode)",
             0,
             &image_path},
            {"",
             "--metadata-format",
             "metadata output format, one of [text, json] (default: text)",
             0,
             &metadata_format},
            {"",
             "--preview-path",
             "preview output path (default: preview.png for one frame, preview.avi for multiple frames). Image paths can use %03d for sequential numbering. Multi-frame previews support .avi, .webm, animated .webp, and .mp4 (FFmpeg)",
             0,
             &preview_path},
            {"",
             "--imat-out",
             "compute the imatrix for this run and save it to the provided path",
             0,
             &imatrix_out},
        };

        options.int_options = {
            {"", "--upscale-factor", "required positive video upscale factor (RelayVSR: 2 or 4; SeedVR2: integer)", &video_upscale_factor},
            {"", "--vsr-window-size", "RelayVSR window including both endpoints (default: 16)", &vsr_window_size},
            {"", "--vsr-temporal-chunk-size", "SeedVR2 input frames per independent chunk: 1 or 4n+1 (default: 5)", &vsr_temporal_chunk_size},
            {"",
             "--preview-interval",
             "preview interval: in each sampling pass, positive N updates every Nth denoiser step and -N previews only completed logical step N; 0 previews the final completed step of the first pass (base-resolution or high-noise). Default: 1",
             &preview_interval},
            {"",
             "--output-begin-idx",
             "starting index for output image sequence, must be non-negative (default 0 if specified %d in output path, 1 otherwise)",
             &output_begin_idx},
            {"",
             "--compression-quality",
             "compression quality of video and JPEG / WebP images (90 by default, 100 for lossless WebP images)",
             &compression_quality},
        };

        options.bool_options = {
            {"",
             "--convert-name",
             "convert tensor name (for convert mode)",
             true, &convert_name},
            {"",
             "--color",
             "colors the logging tags according to level",
             true, &color},
            {"",
             "--preview-noisy",
             "enables previewing noisy inputs of the models rather than the denoised outputs",
             true, &preview_noisy},
            {"",
             "--metadata-raw",
             "include raw hex previews for unparsed metadata payloads",
             true, &metadata_raw},
            {"",
             "--metadata-brief",
             "truncate long metadata text values in text output",
             true, &metadata_brief},
            {"",
             "--metadata-all",
             "include structural/container entries such as IHDR, IDAT, and non-metadata JPEG segments",
             true, &metadata_all},

        };

        auto on_mode_arg = [&](int argc, const char** argv, int index) {
            if (++index >= argc) {
                return -1;
            }
            const char* mode_c_str = argv[index];
            if (mode_c_str != nullptr) {
                int mode_found = -1;
                for (int i = 0; i < MODE_COUNT; i++) {
                    if (!strcmp(mode_c_str, modes_str[i])) {
                        mode_found = i;
                    }
                }
                if (mode_found == -1) {
                    LOG_ERROR("error: invalid mode %s, must be one of [%s]\n",
                              mode_c_str, SD_ALL_MODES_STR);
                    exit(1);
                }
                mode = (SDMode)mode_found;
            }
            return 1;
        };

        auto on_preview_arg = [&](int argc, const char** argv, int index) {
            if (++index >= argc || argv[index][0] == '-') {
                LOG_ERROR("--preview requires a value");
                return -1;
            }
            std::string value      = argv[index];
            const auto preview_end = std::end(previews_str);
            if (std::find(std::begin(previews_str), preview_end, value) == preview_end) {
                std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
                    return static_cast<char>(std::tolower(c));
                });
                if (value == "on" || value == "true" || value == "yes" || value == "1") {
                    value = "on";
                } else if (value == "off" || value == "false" || value == "no" || value == "0") {
                    value = "off";
                } else {
                    LOG_ERROR("invalid value '%s' for --preview", argv[index]);
                    return -1;
                }
            }
            preview_method = value;
            return 1;
        };

        auto on_help_arg = [&](int argc, const char** argv, int index, bool& valid) {
            normal_exit = true;
            valid       = true;
            return -1;
        };

        auto on_imatrix_in_arg = [&](int argc, const char** argv, int index) {
            if (++index >= argc) {
                return -1;
            }
            imatrix_in.push_back(argv_to_utf8(index, argv));
            return 1;
        };

        options.manual_options = {
            {"-M",
             "--mode",
             "run mode, one of [img_gen, adetailer, vid_gen, vid_upscale, upscale, convert, metadata], default: img_gen",
             on_mode_arg},
            {"",
             "--preview",
             std::string("preview method, one of [") + previews_str[0] + ", " + previews_str[1] + ", " + previews_str[2] + ", " + previews_str[3] + "] (default " + previews_str[0] + "). In DGL mode, use on to enable or off to disable.",
             on_preview_arg},
            {"-h",
             "--help",
             "show this help message and exit",
             on_help_arg},
            {"",
             "--imat-in",
             "load an imatrix file for quantization or continued collection; can be specified multiple times",
             on_imatrix_in_arg},
        };

        add_log_options(options, log_level);
        return options;
    };

    bool resolve() {
        if (mode == CONVERT) {
            if (output_path == "output.png") {
                output_path = "output.gguf";
            }
        }
        return true;
    }

    bool validate() {
        if (mode == VID_UPSCALE && video_upscale_factor <= 0) {
            LOG_ERROR("vid_upscale requires a positive --upscale-factor");
            return false;
        }
        if (mode != METADATA) {
            if (output_path.length() == 0) {
                LOG_ERROR("error: the following arguments are required: output_path");
                return false;
            }
        } else {
            if (image_path.empty()) {
                LOG_ERROR("error: metadata mode needs an image or video path (--image)");
                return false;
            }
            if (metadata_format != "text" && metadata_format != "json") {
                LOG_ERROR("error: invalid metadata format %s, must be one of [text, json]",
                          metadata_format.c_str());
                return false;
            }
        }
        return true;
    }

    bool resolve_and_validate() {
        if (!resolve()) {
            return false;
        }
        if (!validate()) {
            return false;
        }
        return true;
    }

    std::string to_string() const {
        std::ostringstream oss;
        oss << "SDCliParams {\n"
            << "  mode: " << modes_str[mode] << ",\n"
            << "  output_path: \"" << output_path << "\",\n"
            << "  image_path: \"" << image_path << "\",\n"
            << "  metadata_format: \"" << metadata_format << "\",\n"
            << "  log_level: " << log_level_name(log_level) << ",\n"
            << "  color: " << (color ? "true" : "false") << ",\n"
            << "  convert_name: " << (convert_name ? "true" : "false") << ",\n"
            << "  preview_method: " << previews_str[preview_method] << ",\n"
            << "  preview_interval: " << preview_interval << ",\n"
            << "  preview_path: \"" << preview_path << "\",\n"
            << "  preview_fps: " << preview_fps << ",\n"
            << "  preview_noisy: " << (preview_noisy ? "true" : "false") << ",\n"
            << "  imatrix_out: \"" << imatrix_out << "\",\n"
            << "  metadata_raw: " << (metadata_raw ? "true" : "false") << ",\n"
            << "  metadata_brief: " << (metadata_brief ? "true" : "false") << ",\n"
            << "  metadata_all: " << (metadata_all ? "true" : "false") << "\n"
            << "}";
        return oss.str();
    }
};

void print_usage(int argc, const char* argv[], const std::vector<ArgOptions>& options_list) {
    std::cout << version_string() << "\n";
    std::cout << "Usage: " << argv[0] << " [options]\n\n";
    std::cout << "CLI Options:\n";
    options_list[0].print();
    std::cout << "\nContext Options:\n";
    options_list[1].print();
    std::cout << "\nGeneration Options:\n";
    options_list[2].print();
}

void parse_args(int argc, const char** argv, SDCliParams& cli_params, SDContextParams& ctx_params, SDGenerationParams& gen_params) {
    std::vector<ArgOptions> options_vec = {cli_params.get_options(), ctx_params.get_options(), gen_params.get_options()};

    if (!parse_options(argc, argv, options_vec)) {
        print_usage(argc, argv, options_vec);
        exit(cli_params.normal_exit ? 0 : 1);
    }

    log_level = cli_params.log_level;
    log_color = cli_params.color;

    if (ctx_params.list_devices) {
        exit(ctx_params.print_devices() ? 0 : 1);
    }

    bool valid = cli_params.resolve_and_validate();
    if (valid && cli_params.mode != METADATA) {
        valid = ctx_params.resolve_and_validate(cli_params.mode) &&
                gen_params.resolve_and_validate(cli_params.mode,
                                                ctx_params.lora_model_dir,
                                                ctx_params.hires_upscalers_dir);
    }

    if (!valid) {
        print_usage(argc, argv, options_vec);
        exit(1);
    }
}

void sd_log_cb(enum sd_log_level_t level, const char* log, void* data) {
    SDCliParams* cli_params = (SDCliParams*)data;
    log_print(level, log, cli_params->log_level, cli_params->color);
}

bool load_images_from_dir(const std::string dir,
                          std::vector<SDImageOwner>& images,
                          int max_image_num = 0) {
    const fs::path dir_path = fs::u8path(dir);
    if (!fs::exists(dir_path) || !fs::is_directory(dir_path)) {
        LOG_ERROR("'%s' is not a valid directory\n", dir.c_str());
        return false;
    }

    std::vector<fs::directory_entry> entries;
    for (const auto& entry : fs::directory_iterator(dir_path)) {
        if (entry.is_regular_file()) {
            entries.push_back(entry);
        }
    }

    std::sort(entries.begin(), entries.end(),
              [](const fs::directory_entry& a, const fs::directory_entry& b) {
                  return a.path().filename().u8string() < b.path().filename().u8string();
              });

    for (const auto& entry : entries) {
        std::string path = entry.path().u8string();
        std::string ext  = entry.path().extension().u8string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".webp") {
            LOG_VERBOSE("load image %zu from '%s'", images.size(), path.c_str());
            int width             = 0;
            int height            = 0;
            int loaded_channel    = 0;
            uint8_t* image_buffer = load_image_from_file(path.c_str(), width, height, loaded_channel, 0, 0);
            if (image_buffer == nullptr) {
                LOG_ERROR("load image from '%s' failed", path.c_str());
                return false;
            }

            images.emplace_back(sd_image_t{(uint32_t)width,
                                           (uint32_t)height,
                                           (uint32_t)loaded_channel,
                                           image_buffer});

            if (max_image_num > 0 && static_cast<int>(images.size()) >= max_image_num) {
                break;
            }
        }
    }
    return true;
}

std::string format_frame_idx(std::string pattern, int frame_idx) {
    std::smatch match;
    std::string result = pattern;
    while (std::regex_search(result, match, format_specifier_regex)) {
        std::string specifier = match.str(1);
        char buffer[32];
        snprintf(buffer, sizeof(buffer), specifier.c_str(), frame_idx);
        result.replace(match.position(1), match.length(1), buffer);
    }

    // Then replace all '%%' with '%'
    size_t pos = 0;
    while ((pos = result.find("%%", pos)) != std::string::npos) {
        result.replace(pos, 2, "%");
        pos += 1;
    }
    return result;
}

int continuous_preview_counter = 0;

static void preview_progress(const sd_generation_progress_t* progress, void* data) noexcept try {
    if (strcmp(progress->stage, "sampling") != 0 || !progress->stage_data)
        return;
    const auto& sampling   = *static_cast<const sd_sampling_progress_t*>(progress->stage_data);
    const auto* cli_params = static_cast<const SDCliParams*>(data);
    const auto& frames     = cli_params->preview_noisy ? sampling.noisy : sampling.denoised;
    const int frame_count  = frames.frame_count;
    if (frame_count == 0)
        return;
    std::vector<SDImage> views;
    for (int i = 0; i < frame_count; ++i)
        views.push_back(tensor_image_view(frames.frames[i]));
    SDImage* image = views.data();
    if (frame_count == 1) {
        fs::path path = fs::u8path(cli_params->preview_path.empty() ? "preview.png" : cli_params->preview_path);
        if (encoded_image_format_from_path(path.u8string()) == EncodedImageFormat::UNKNOWN)
            path += ".png";
        if (std::regex_search(path.u8string(), format_specifier_regex))
            path = fs::u8path(format_frame_idx(path.u8string(), continuous_preview_counter++));
        if (!write_image_to_file(path.u8string(),
                                 image->data,
                                 image->width,
                                 image->height,
                                 image->channel,
                                 "",
                                 cli_params->compression_quality)) {
            LOG_ERROR("save preview image to '%s' failed", path.u8string().c_str());
        }
    } else {
        // DGL preview methods are selected in the script, so the --preview proj slowdown does not apply.
        const bool proj_slowdown = cli_params->mode != DGL && cli_params->preview_method == "proj";
        const int fps            = proj_slowdown ? cli_params->preview_fps / 4 : cli_params->preview_fps;
        auto path                = fs::u8path(cli_params->preview_path.empty() ? "preview.avi" : cli_params->preview_path);
        auto extension           = path.extension().u8string();
        std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        if (extension != ".avi" && extension != ".webm" && extension != ".webp" && extension != ".mp4")
            path.replace_extension(".avi");
        if (create_video_from_sd_images(path.u8string().c_str(), image, frame_count, fps, cli_params->compression_quality) != 0) {
            LOG_ERROR("save preview video to '%s' failed", path.u8string().c_str());
        }
    }
} catch (const std::exception& error) {
    LOG_ERROR("preview failed: %s", error.what());
}

static fs::path get_video_audio_sidecar_path(const SDCliParams& cli_params) {
    fs::path out_path     = fs::u8path(cli_params.output_path);
    fs::path base_path    = out_path;
    fs::path ext          = out_path.has_extension() ? out_path.extension() : fs::path{};
    std::string ext_lower = ext.u8string();
    std::transform(ext_lower.begin(), ext_lower.end(), ext_lower.begin(), ::tolower);
    const EncodedImageFormat output_format = encoded_image_format_from_path(out_path.u8string());
    if (!ext.empty()) {
        if (output_format == EncodedImageFormat::JPEG ||
            output_format == EncodedImageFormat::PNG ||
            output_format == EncodedImageFormat::WEBP ||
            ext_lower == ".avi" ||
            ext_lower == ".webm" || ext_lower == ".mp4") {
            base_path.replace_extension();
        }
    }
    base_path += ".wav";
    return base_path;
}

bool save_results(const SDCliParams& cli_params,
                  const SDContextParams& ctx_params,
                  const SDGenerationParams& gen_params,
                  SDImageVec& results,
                  int num_results,
                  const sd_audio_t* generated_audio,
                  const std::string& video_info) {
    if (results.empty() || num_results <= 0) {
        return false;
    }

    namespace fs      = std::filesystem;
    fs::path out_path = fs::u8path(cli_params.output_path);

    if (!out_path.parent_path().empty()) {
        std::error_code ec;
        fs::create_directories(out_path.parent_path(), ec);
        if (ec) {
            LOG_ERROR("failed to create directory '%s': %s",
                      out_path.parent_path().u8string().c_str(), ec.message().c_str());
            return false;
        }
    }

    fs::path base_path = out_path;
    fs::path ext       = out_path.has_extension() ? out_path.extension() : fs::path{};

    std::string ext_lower = ext.u8string();
    std::transform(ext_lower.begin(), ext_lower.end(), ext_lower.begin(), ::tolower);
    const EncodedImageFormat output_format = encoded_image_format_from_path(out_path.u8string());
    if (!ext.empty()) {
        if (output_format == EncodedImageFormat::JPEG ||
            output_format == EncodedImageFormat::PNG ||
            output_format == EncodedImageFormat::WEBP ||
            ext_lower == ".avi" ||
            ext_lower == ".webm" || ext_lower == ".mp4") {
            base_path.replace_extension();
        }
    }

    int output_begin_idx = cli_params.output_begin_idx;
    if (output_begin_idx < 0) {
        output_begin_idx = 0;
    }

    auto write_image = [&](const fs::path& path, int idx) {
        const sd_image_t& img = results[idx];
        if (!img.data)
            return false;

        std::string params = gen_params.embed_image_metadata
                                 ? results.generation_info(idx)
                                 : "";
        const bool ok      = write_image_to_file(path.u8string(), img.data, img.width, img.height, img.channel, params, cli_params.compression_quality);
        LOG_INFO("save result image %d to '%s' (%s)", idx, path.u8string().c_str(), ok ? "success" : "failure");
        return ok;
    };

    auto write_audio_sidecar = [&](const fs::path& wav_path) {
        if (generated_audio == nullptr) {
            return;
        }
        if (write_wav_to_file(wav_path.u8string(),
                              generated_audio->data,
                              generated_audio->sample_count,
                              generated_audio->channels,
                              generated_audio->sample_rate)) {
            LOG_INFO("save result audio to '%s'", wav_path.u8string().c_str());
        } else {
            LOG_WARN("failed to save result audio to '%s'", wav_path.u8string().c_str());
        }
    };

    int sucessful_reults = 0;

    if (std::regex_search(cli_params.output_path, format_specifier_regex)) {
        if (output_format == EncodedImageFormat::UNKNOWN)
            ext = ".png";
        fs::path pattern = base_path;
        pattern += ext;

        for (int i = 0; i < num_results; ++i) {
            fs::path img_path = fs::u8path(format_frame_idx(pattern.u8string(), output_begin_idx + i));
            if (write_image(img_path, i)) {
                sucessful_reults++;
            }
        }
        LOG_INFO("%d/%d images saved", sucessful_reults, num_results);
        return sucessful_reults != 0;
    }

    if (cli_params.mode == VID_GEN && num_results > 1) {
        if (ext_lower != ".avi" && ext_lower != ".webp" && ext_lower != ".webm" && ext_lower != ".mp4")
            ext = ".avi";
        std::string params = gen_params.embed_image_metadata
                                 ? video_info
                                 : "";

        fs::path video_path = base_path;
        video_path += ext;
        std::string final_ext_lower = ext.u8string();
        std::transform(final_ext_lower.begin(), final_ext_lower.end(), final_ext_lower.begin(), ::tolower);
        const bool mux_audio = generated_audio != nullptr && (final_ext_lower == ".avi" || final_ext_lower == ".webm" || final_ext_lower == ".mp4");
        if (create_video_from_sd_images(video_path.u8string().c_str(), results.data(), num_results, gen_params.fps.value(), cli_params.compression_quality, mux_audio ? generated_audio : nullptr, params, results.video_frames()) == 0) {
            LOG_INFO("save result video to '%s'", video_path.u8string().c_str());
            if (generated_audio != nullptr && !mux_audio) {
                fs::path wav_path = video_path;
                wav_path.replace_extension(".wav");
                write_audio_sidecar(wav_path);
            }
            return true;
        } else {
            LOG_ERROR("Failed to save result video to '%s'", video_path.u8string().c_str());
            return false;
        }
    }

    if (output_format == EncodedImageFormat::UNKNOWN)
        ext = ".png";

    for (int i = 0; i < num_results; ++i) {
        fs::path img_path = base_path;
        if (num_results > 1) {
            img_path += "_" + std::to_string(output_begin_idx + i);
        }
        img_path += ext;
        if (write_image(img_path, i)) {
            sucessful_reults++;
        }
    }
    LOG_INFO("%d/%d images saved", sucessful_reults, num_results);
    if (generated_audio != nullptr) {
        write_audio_sidecar(get_video_audio_sidecar_path(cli_params));
    }
    return sucessful_reults != 0;
}

static bool apply_adetailer(sd_ctx_t* sd_ctx,
                            const sd_ctx_params_t& sd_ctx_params,
                            const SDContextParams& ctx_params,
                            const SDGenerationParams& gen_params,
                            const sd_img_gen_params_t& img_gen_params,
                            SDMode mode,
                            SDImageVec& results,
                            int num_results) {
    if (gen_params.ad_model_path.empty()) {
        return true;
    }

    sd_adetailer_params_t ad_params{};
    ad_params.prompt          = gen_params.ad_prompt.empty() ? nullptr : gen_params.ad_prompt.c_str();
    ad_params.negative_prompt = gen_params.ad_negative_prompt.empty() ? nullptr : gen_params.ad_negative_prompt.c_str();
    ad_params.extra_ad_args   = gen_params.extra_ad_args.c_str();

    ADetailerCtxPtr ad_ctx(new_adetailer_ctx(gen_params.ad_model_path.c_str(),
                                             ctx_params.n_threads,
                                             sd_ctx_params.backend,
                                             sd_ctx_params.params_backend));
    if (ad_ctx == nullptr) {
        LOG_ERROR("new_adetailer_ctx failed");
        return false;
    }

    for (int i = 0; i < num_results; ++i) {
        if (results[i].data == nullptr) {
            continue;
        }
        sd_img_gen_params_t ad_generation_params = img_gen_params;
        ad_generation_params.seed                = generation_seed(results.generation_info(i), img_gen_params.seed);
        if (mode == IMG_GEN) {
            ad_generation_params.width    = 512;
            ad_generation_params.height   = 512;
            ad_generation_params.strength = 0.4f;
        }
        sd_image_generation_result_t* detailed = nullptr;
        if (!adetail_image(ad_ctx.get(),
                           sd_ctx,
                           results[i],
                           &ad_params,
                           &ad_generation_params,
                           &detailed) ||
            detailed == nullptr || detailed->count <= 0 || detailed->items[0].image.data == nullptr) {
            free_sd_image_generation_result(detailed);
            LOG_ERROR("ADetailer failed for image %d", i + 1);
            return false;
        }
        results.append_generation_info(i, detailed->items[0].generation_info, ctx_params.lora_model_dir);
        free(results[i].data);
        results[i]               = detailed->items[0].image;
        detailed->items[0].image = {};
        free_sd_image_generation_result(detailed);
    }
    return true;
}

int main(int argc, const char* argv[]) {
    if (argc > 1 && std::string(argv[1]) == "--version") {
        std::cout << version_string() << "\n";
        return EXIT_SUCCESS;
    }

    SDCliParams cli_params;
    SDContextParams ctx_params;
    ctx_params.conditioning_cache_size = 0;
    SDGenerationParams gen_params;

    parse_args(argc, argv, cli_params, ctx_params, gen_params);
    const LogCallbackRegistration log_callback(sd_log_cb, &cli_params);

    const bool preview_enabled = cli_params.preview_method != "none" && cli_params.preview_method != "off";
    sd_progress_options_t progress_options{
        true, {cli_params.preview_method.c_str(), cli_params.preview_interval, !cli_params.preview_noisy, cli_params.preview_noisy}};
    if (cli_params.mode == DGL) {
        if (preview_enabled && cli_params.preview_method != "on")
            LOG_WARN("DGL previews use the method selected by the script. Use --preview on to enable previews without this warning.");
        // A decoder supplied by the script takes precedence over projection.
        progress_options.preview.mode = "tae";
        return cli_params.dgl.run(ctx_params, gen_params.embed_image_metadata,
                                  preview_enabled ? preview_progress : nullptr, &cli_params, progress_options, log_callback);
    }

    if (cli_params.mode == METADATA) {
        const auto output = read_media_metadata(cli_params.image_path, cli_params.metadata_format,
                                                cli_params.metadata_raw, cli_params.metadata_brief, cli_params.metadata_all);
        if (!output)
            return 1;
        print_utf8(stdout, output->c_str());
        return 0;
    }

    if (cli_params.mode == VID_UPSCALE) {
        if (cli_params.input_frames.empty() == gen_params.init_image_path.empty()) {
            LOG_ERROR("vid_upscale requires exactly one input: -i/--init-img or --input-frames");
            return 1;
        }
        ctx_params.prepare_backend_assignments();
        if (ctx_params.diffusion_model_path.empty() || ctx_params.vae_path.empty() || gen_params.fps <= 0) {
            LOG_ERROR("vid_upscale requires --diffusion-model, --vae and positive --fps");
            return 1;
        }
        std::vector<SDImageOwner> owned_frames;
        if (!gen_params.init_image_path.empty()) {
            owned_frames.emplace_back();
            if (!load_sd_image_from_file(owned_frames.back().put(), gen_params.init_image_path.c_str(), 0, 0, 3)) {
                LOG_ERROR("load image from '%s' failed", gen_params.init_image_path.c_str());
                return 1;
            }
        } else if (!load_images_from_dir(cli_params.input_frames, owned_frames) || owned_frames.empty()) {
            LOG_ERROR("vid_upscale input contains no readable frames");
            return 1;
        }
        if (owned_frames.size() > size_t(INT_MAX))
            return 1;
        std::vector<sd_image_t> frames;
        for (const auto& frame : owned_frames)
            frames.push_back(frame.get());
        sd_video_upscaler_ctx_params_t params;
        sd_video_upscaler_ctx_params_init(&params);
        params.diffusion_model_path  = ctx_params.diffusion_model_path.c_str();
        params.vae_path              = ctx_params.vae_path.c_str();
        params.upscale_factor        = cli_params.video_upscale_factor;
        params.n_threads             = ctx_params.n_threads;
        params.backend               = ctx_params.effective_backend.c_str();
        params.params_backend        = ctx_params.effective_params_backend.c_str();
        params.flash_attn_mode       = ctx_params.flash_attn_mode.c_str();
        std::string conv_direct_mode = ctx_params.conv_direct_mode;
        if (conv_direct_mode.empty()) {
            conv_direct_mode = "auto";
            if (ctx_params.diffusion_conv_direct)
                conv_direct_mode += ",diffusion=on";
            if (ctx_params.vae_conv_direct)
                conv_direct_mode += ",vae=on";
        }
        params.conv_direct_mode = conv_direct_mode.c_str();
        std::unique_ptr<video_upscaler_ctx_t, decltype(&free_video_upscaler_ctx)> upscaler(
            new_video_upscaler_ctx(&params),
            free_video_upscaler_ctx);
        if (!upscaler)
            return 1;
        sd_video_generation_result_t* output = nullptr;
        sd_video_upscale_params_t upscale_params;
        sd_video_upscale_params_init(&upscale_params);
        upscale_params.frames              = frames.data();
        upscale_params.frame_count         = int(frames.size());
        upscale_params.fps                 = gen_params.fps;
        upscale_params.window_size         = cli_params.vsr_window_size;
        upscale_params.temporal_chunk_size = cli_params.vsr_temporal_chunk_size;
        upscale_params.seed                = gen_params.seed;
        if (!upscale_video(upscaler.get(), &upscale_params, &output))
            return 1;
        std::string video_info = output->generation_info;
        SDImageVec results;
        results.adopt_video(output);
        return save_results(cli_params, ctx_params, gen_params, results, int(results.size()), nullptr, video_info) ? 0 : 1;
    }

    if (!gen_params.ad_model_path.empty() && cli_params.mode != IMG_GEN && cli_params.mode != ADETAILER) {
        LOG_ERROR("--ad-model is only supported in image generation and adetailer modes");
        return 1;
    }

    if (gen_params.fps)
        cli_params.preview_fps = *gen_params.fps;

    LOG_VERBOSE("version: %s", version_string().c_str());
    LOG_VERBOSE("%s", sd_get_system_info());
    LOG_DEBUG("%s", cli_params.to_string().c_str());
    LOG_DEBUG("%s", ctx_params.to_string().c_str());
    LOG_DEBUG("%s", gen_params.to_string().c_str());

    if (!cli_params.imatrix_out.empty()) {
        if (fs::exists(fs::u8path(cli_params.imatrix_out)) &&
            std::find(cli_params.imatrix_in.begin(), cli_params.imatrix_in.end(), cli_params.imatrix_out) == cli_params.imatrix_in.end()) {
            LOG_WARN("imatrix file '%s' already exists and will be overwritten", cli_params.imatrix_out.c_str());
        }
        enable_imatrix_collection();
    }

    for (const auto& in_file : cli_params.imatrix_in) {
        LOG_INFO("loading imatrix from '%s'", in_file.c_str());
        if (!load_imatrix(in_file.c_str())) {
            LOG_WARN("failed to load imatrix from '%s'", in_file.c_str());
        }
    }

    if (cli_params.mode == CONVERT) {
        std::vector<sd_lora_t> loras;
        loras.reserve(gen_params.lora_map.size() + gen_params.high_noise_lora_map.size());
        for (const auto& [path, multiplier] : gen_params.lora_map) {
            loras.push_back({false, multiplier, path.c_str()});
        }
        for (const auto& [path, multiplier] : gen_params.high_noise_lora_map) {
            loras.push_back({true, multiplier, path.c_str()});
        }

        bool success = convert_with_components(ctx_params.model_path.c_str(),
                                               ctx_params.clip_l_path.c_str(),
                                               ctx_params.clip_g_path.c_str(),
                                               ctx_params.t5xxl_path.c_str(),
                                               ctx_params.diffusion_model_path.c_str(),
                                               ctx_params.vae_path.c_str(),
                                               cli_params.output_path.c_str(),
                                               ctx_params.wtype,
                                               ctx_params.tensor_type_rules.c_str(),
                                               cli_params.convert_name,
                                               ctx_params.n_threads,
                                               loras.empty() ? nullptr : loras.data(),
                                               (int)loras.size());
        log_callback.flush();
        if (!success) {
            LOG_ERROR("convert '%s'/'%s' to '%s' failed",
                      ctx_params.model_path.c_str(),
                      ctx_params.vae_path.c_str(),
                      cli_params.output_path.c_str());
            return 1;
        } else {
            LOG_INFO("convert '%s'/'%s' to '%s' success",
                     ctx_params.model_path.c_str(),
                     ctx_params.vae_path.c_str(),
                     cli_params.output_path.c_str());
            return 0;
        }
    }

    auto load_image_and_update_size = [&](const std::string& path,
                                          SDImageOwner& image,
                                          int expected_channel = 3) -> bool {
        if (!load_sd_image_from_file(image.put(), path.c_str(), 0, 0, expected_channel)) {
            LOG_ERROR("load image from '%s' failed", path.c_str());
            return false;
        }

        gen_params.set_width_and_height_if_unset(image.get().width, image.get().height);
        return true;
    };

    auto load_audio = [&](const std::string& path, SDAudioOwner& audio) -> bool {
        std::vector<float> samples;
        uint32_t sample_rate = 0;
        uint32_t channels    = 0;
        if (!load_audio_from_file(path, samples, sample_rate, channels)) {
            LOG_ERROR("load audio from '%s' failed", path.c_str());
            return false;
        }
        audio.reset(std::move(samples), sample_rate, channels);
        return true;
    };

    if (gen_params.init_image_path.size() > 0) {
        const bool native_init = cli_params.mode == IMG_GEN || cli_params.mode == ADETAILER;
        if (!load_image_and_update_size(gen_params.init_image_path, gen_params.init_image, native_init ? 0 : 3)) {
            return 1;
        }
    }

    if (gen_params.end_image_path.size() > 0) {
        if (!load_image_and_update_size(gen_params.end_image_path, gen_params.end_image)) {
            return 1;
        }
    }

    if (gen_params.ref_image_paths.size() > 0) {
        gen_params.ref_images.clear();
        for (auto& path : gen_params.ref_image_paths) {
            SDImageOwner ref_image({0, 0, 0, nullptr});
            if (!load_image_and_update_size(path, ref_image, 0)) {
                return 1;
            }
            gen_params.ref_images.push_back(std::move(ref_image));
        }
    }

    if (!gen_params.ref_video_paths.empty()) {
        gen_params.ref_videos.clear();
        gen_params.ref_videos.reserve(gen_params.ref_video_paths.size());
        for (const auto& path : gen_params.ref_video_paths) {
            std::vector<SDImageOwner> frames;
            if (!load_images_from_dir(path, frames) || frames.empty()) {
                LOG_ERROR("load reference video frames from '%s' failed", path.c_str());
                return 1;
            }
            gen_params.ref_videos.push_back(std::move(frames));
        }

        gen_params.ref_video_audios.clear();
        gen_params.ref_video_audios.resize(gen_params.ref_videos.size());
        for (size_t i = 0; i < gen_params.ref_video_audio_paths.size(); ++i) {
            if (!load_audio(gen_params.ref_video_audio_paths[i], gen_params.ref_video_audios[i])) {
                return 1;
            }
        }
    }

    if (!gen_params.ref_audio_paths.empty()) {
        gen_params.ref_audios.clear();
        gen_params.ref_audios.resize(gen_params.ref_audio_paths.size());
        for (size_t i = 0; i < gen_params.ref_audio_paths.size(); ++i) {
            if (!load_audio(gen_params.ref_audio_paths[i], gen_params.ref_audios[i])) {
                return 1;
            }
        }
    }

    if (gen_params.mask_image_path.size() > 0) {
        if (!load_sd_image_from_file(gen_params.mask_image.put(),
                                     gen_params.mask_image_path.c_str(),
                                     0,
                                     0,
                                     1)) {
            LOG_ERROR("load image from '%s' failed", gen_params.mask_image_path.c_str());
            return 1;
        }
    }

    if (gen_params.control_image_path.size() > 0) {
        if (!load_sd_image_from_file(gen_params.control_image.put(),
                                     gen_params.control_image_path.c_str(),
                                     0,
                                     0)) {
            LOG_ERROR("load image from '%s' failed", gen_params.control_image_path.c_str());
            return 1;
        }
    }

    // A single generation run needs no component cache; each model is released after its last use.
    if (cli_params.mode == VID_GEN || (cli_params.mode == IMG_GEN && gen_params.batch_count.value_or(1) <= 1))
        ctx_params.run_once = true;
    SDOptPtr sd_ctx_params = ctx_params.to_context_opt();

    SDImageVec results;
    int num_results             = 0;
    sd_audio_t* generated_audio = nullptr;
    std::string video_info;

    if (cli_params.mode == UPSCALE) {
        num_results = 1;
        results.push_back(gen_params.init_image.release());
    } else {
        SDCtxPtr sd_ctx(new_sd_ctx(&sd_ctx_params));

        if (sd_ctx == nullptr) {
            log_callback.flush();
            LOG_ERROR("sd_ctx_create failed: %s", sd_get_last_error());
            return 1;
        }

        if (preview_enabled &&
            sd_ctx_set_progress_callback(sd_ctx.get(), preview_progress, &cli_params, &progress_options) != SD_STATUS_OK) {
            LOG_ERROR("%s", sd_get_last_error());
            return 1;
        }

        SDImageOwner prompt_image;
        sd_set_prompt_image_callback(
            sd_ctx.get(), [](const char* source, void* data, sd_image_t* image_out) -> bool {
                auto& image = *static_cast<SDImageOwner*>(data);
                sd_image_t loaded{};
                if (!load_sd_image_from_file(&loaded, source, 0, 0, 3)) {
                    return false;
                }
                image.reset(loaded);
                *image_out = loaded;
                return true;
            },
            &prompt_image);

        sd_img_gen_params_t img_gen_params{};
        const bool use_img_gen_params = cli_params.mode == IMG_GEN || cli_params.mode == ADETAILER;
        if (use_img_gen_params) {
            img_gen_params = gen_params.to_sd_img_gen_params_t();
        }

        if (cli_params.mode == IMG_GEN) {
            sd_image_generation_result_t* generated = nullptr;
            generate_image(sd_ctx.get(), &img_gen_params, &generated);
            results.adopt(generated, ctx_params.lora_model_dir);
            num_results = results.count();
        } else if (cli_params.mode == ADETAILER) {
            num_results = 1;
            results.push_back(gen_params.init_image.release());
        } else if (cli_params.mode == VID_GEN) {
            VideoInput control_video_input;
            if (!gen_params.control_video_path.empty()) {
                // The model aligns the frame count (Wan turns 6 into 9), so read up to the count it generates.
                const int frames = sd_ctx_get_video_frame_count(sd_ctx.get(), nullptr, gen_params.video_frames.value_or(6));
                if (frames <= 0) {
                    LOG_ERROR("invalid video frame count");
                    return 1;
                }
                gen_params.control_frames.clear();
                if (fs::is_directory(fs::u8path(gen_params.control_video_path))) {
                    if (!load_images_from_dir(gen_params.control_video_path, gen_params.control_frames, frames))
                        return 1;
                } else if (!load_video_input(gen_params.control_video_path, gen_params.fps.value_or(16),
                                             size_t(frames), false, control_video_input)) {
                    return 1;
                }
            }
            SDOptPtr vid_gen_params = gen_params.to_video_opt();
            if (!vid_gen_params || !set_video_inputs(vid_gen_params.get(), reference_video_inputs, control_video_input.frames.get()))
                return 1;
            sd_result_t* generated = nullptr;
            if (generate_sd_video(sd_ctx.get(), vid_gen_params, &generated)) {
                gen_params.fps = cli_params.preview_fps = sd_result_get_fps(generated);
                generated_audio                         = retain_result_audio(generated);

                num_results = sd_result_get_image_count(generated);
                results.adopt_video(generated);
                video_info = results.generation_info(0);
            }
        }

        if (!results) {
            log_callback.flush();
            LOG_ERROR("generate failed: %s", sd_get_last_error());
            return 1;
        }
    }

    int upscale_factor = 4;  // unused for RealESRGAN_x4plus_anime_6B.pth
    if (ctx_params.esrgan_path.size() > 0 && gen_params.upscale_repeats > 0) {
        results.release_video_result();
        UpscalerCtxPtr upscaler_ctx(create_sd_upscaler(ctx_params.esrgan_path.c_str(),
                                                       ctx_params.diffusion_conv_direct,
                                                       ctx_params.n_threads,
                                                       gen_params.upscale_tile_size,
                                                       ctx_params.effective_backend.c_str(),
                                                       ctx_params.effective_params_backend.c_str(),
                                                       ctx_params.linear_type));

        if (upscaler_ctx == nullptr) {
            LOG_ERROR("new_upscaler_ctx failed");
        } else {
            for (int i = 0; i < num_results; i++) {
                if (results[i].data == nullptr) {
                    continue;
                }
                SDImageOwner current_image(results[i]);
                results[i] = {0, 0, 0, nullptr};
                for (int u = 0; u < gen_params.upscale_repeats; ++u) {
                    sd_image_generation_result_t* upscaled = nullptr;
                    bool upscale_ok                        = upscale(upscaler_ctx.get(),
                                                                     current_image.get(),
                                                                     upscale_factor,
                                                                     &upscaled);
                    if (!upscale_ok || !upscaled || upscaled->count <= 0 || upscaled->items[0].image.data == nullptr) {
                        free_sd_image_generation_result(upscaled);
                        LOG_ERROR("upscale failed");
                        break;
                    }
                    results.append_generation_info(i, upscaled->items[0].generation_info);
                    sd_image_t upscaled_image = upscaled->items[0].image;
                    upscaled->items[0].image  = {};
                    free_sd_image_generation_result(upscaled);
                    current_image.reset(upscaled_image);
                }
                results[i] = current_image.release();  // Set the final upscaled image as the result
            }
        }
    }

    if (!video_info.empty() && results.count() > 0)
        video_info = results.generation_info(0);
    log_callback.flush();
    if (!save_results(cli_params, ctx_params, gen_params, results, num_results, generated_audio, video_info)) {
        free_sd_audio(generated_audio);
        return 1;
    }

    if (!cli_params.imatrix_out.empty()) {
        LOG_INFO("saving imatrix to '%s'", cli_params.imatrix_out.c_str());
        save_imatrix(cli_params.imatrix_out.c_str());
    }

    free_sd_audio(generated_audio);

    return 0;
}
