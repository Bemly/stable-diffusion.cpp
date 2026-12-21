#include "media_io.h"
#include "generation_metadata.h"
#include "log.h"
#include "media_metadata.h"
#include "resource_owners.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <sstream>

#include "json.hpp"

#define STB_IMAGE_RESIZE_STATIC
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize.h"

using MediaResult = std::unique_ptr<sd_dgl_result_t, decltype(&sd_dgl_result_free)>;

static MediaResult run_media(const std::string& source, const sd_dgl_input_t* inputs = nullptr, size_t count = 0) {
    std::unique_ptr<sd_dgl_ctx_t, decltype(&sd_dgl_ctx_free)> context(sd_dgl_ctx_create_once(), sd_dgl_ctx_free);
    sd_dgl_result_t* result = nullptr;
    if (!context || !sd_dgl_ctx_set(context.get(), "log_execution_time", "off") ||
        sd_dgl_run(context.get(), source.c_str(), inputs, count, &result) != SD_STATUS_OK)
        LOG_ERROR("media I/O failed: %s", sd_dgl_error());
    return MediaResult(result, sd_dgl_result_free);
}

static sd_dgl_input_t tensor_input(const char* name, const sd_tensor_t* tensor) {
    sd_dgl_input_t input{};
    input.name         = name;
    input.kind         = SD_DGL_INPUT_TENSOR;
    input.value.tensor = tensor;
    return input;
}

static sd_dgl_input_t bytes_input(const char* name, const void* data, size_t size) {
    sd_dgl_input_t input{};
    input.name        = name;
    input.kind        = SD_DGL_INPUT_BYTES;
    input.value.bytes = {data, size};
    return input;
}

int stbi_ext_write_png_to_func(stbi_write_func* func,
                               void* context,
                               int x,
                               int y,
                               int comp,
                               const void* data,
                               int stride_bytes,
                               const char* parameters) {
    int len            = 0;
    unsigned char* png = stbi_write_png_to_mem((const unsigned char*)data, stride_bytes, x, y, comp, &len, parameters);
    if (png == nullptr) {
        return 0;
    }
    func(context, png, len);
    STBIW_FREE(png);
    return 1;
}

bool is_webp_signature(const uint8_t* data, size_t size) {
    return size >= 12 &&
           memcmp(data, "RIFF", 4) == 0 &&
           memcmp(data + 8, "WEBP", 4) == 0;
}

std::string xml_escape(const std::string& value) {
    std::string escaped;
    escaped.reserve(value.size());

    for (char ch : value) {
        switch (ch) {
            case '&':
                escaped += "&amp;";
                break;
            case '<':
                escaped += "&lt;";
                break;
            case '>':
                escaped += "&gt;";
                break;
            case '"':
                escaped += "&quot;";
                break;
            case '\'':
                escaped += "&apos;";
                break;
            default:
                escaped += ch;
                break;
        }
    }

    return escaped;
}

#ifdef SD_USE_WEBP
uint8_t* decode_webp_image_to_buffer(const uint8_t* data,
                                     size_t size,
                                     int& width,
                                     int& height,
                                     int expected_channel,
                                     int& source_channel_count) {
    WebPBitstreamFeatures features;
    if (WebPGetFeatures(data, size, &features) != VP8_STATUS_OK) {
        return nullptr;
    }

    width                = features.width;
    height               = features.height;
    source_channel_count = features.has_alpha ? 4 : 3;

    if (expected_channel == 0) {
        expected_channel = source_channel_count;
    }

    const size_t pixel_count = static_cast<size_t>(width) * static_cast<size_t>(height);

    if (expected_channel == 1) {
        int decoded_width  = width;
        int decoded_height = height;
        WebPBufferPtr decoded(features.has_alpha
                                  ? WebPDecodeRGBA(data, size, &decoded_width, &decoded_height)
                                  : WebPDecodeRGB(data, size, &decoded_width, &decoded_height));
        if (decoded == nullptr) {
            return nullptr;
        }

        FreeUniquePtr<uint8_t> grayscale((uint8_t*)malloc(pixel_count));
        if (grayscale == nullptr) {
            return nullptr;
        }

        const int decoded_channels = features.has_alpha ? 4 : 3;
        for (size_t i = 0; i < pixel_count; ++i) {
            const uint8_t* src = decoded.get() + i * decoded_channels;
            grayscale.get()[i] = static_cast<uint8_t>((77 * src[0] + 150 * src[1] + 29 * src[2] + 128) >> 8);
        }

        return grayscale.release();
    }

    if (expected_channel != 3 && expected_channel != 4) {
        return nullptr;
    }

    int decoded_width  = width;
    int decoded_height = height;
    WebPBufferPtr decoded((expected_channel == 4)
                              ? WebPDecodeRGBA(data, size, &decoded_width, &decoded_height)
                              : WebPDecodeRGB(data, size, &decoded_width, &decoded_height));
    if (decoded == nullptr) {
        return nullptr;
    }

    const size_t out_size = pixel_count * static_cast<size_t>(expected_channel);
    FreeUniquePtr<uint8_t> output((uint8_t*)malloc(out_size));
    if (output == nullptr) {
        return nullptr;
    }

    memcpy(output.get(), decoded.get(), out_size);
    return output.release();
}

static bool embed_webp_metadata(std::vector<uint8_t>& image, const std::string& parameters) {
    if (parameters.empty())
        return true;
    WebPData data{image.data(), image.size()};
    WebPMuxPtr mux(WebPMuxCreate(&data, 1));
    if (!mux)
        return false;
    const auto xmp = generation_xmp(parameters);
    WebPData xmp_data{reinterpret_cast<const uint8_t*>(xmp.data()), xmp.size()};
    if (WebPMuxSetChunk(mux.get(), "XMP ", &xmp_data, 1) != WEBP_MUX_OK)
        return false;
    WebPDataGuard assembled;
    if (WebPMuxAssemble(mux.get(), &assembled.data) != WEBP_MUX_OK)
        return false;
    image.assign(assembled.data.bytes, assembled.data.bytes + assembled.data.size);
    return true;
}

bool encode_webp_image_to_vector(const uint8_t* image,
                                 int width,
                                 int height,
                                 int channels,
                                 const std::string& parameters,
                                 int quality,
                                 std::vector<uint8_t>& out) {
    if (image == nullptr || width <= 0 || height <= 0) {
        return false;
    }

    std::vector<uint8_t> rgb_image;
    const uint8_t* input_image = image;
    int input_channels         = channels;

    if (channels == 1) {
        rgb_image.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
        for (int i = 0; i < width * height; ++i) {
            rgb_image[i * 3 + 0] = image[i];
            rgb_image[i * 3 + 1] = image[i];
            rgb_image[i * 3 + 2] = image[i];
        }
        input_image    = rgb_image.data();
        input_channels = 3;
    }

    if (input_channels != 3 && input_channels != 4) {
        return false;
    }

    uint8_t* encoded_raw = nullptr;
    size_t encoded_size  = (input_channels == 4)
                               ? WebPEncodeRGBA(input_image, width, height, width * input_channels, static_cast<float>(quality), &encoded_raw)
                               : WebPEncodeRGB(input_image, width, height, width * input_channels, static_cast<float>(quality), &encoded_raw);
    WebPBufferPtr encoded(encoded_raw);
    if (encoded == nullptr || encoded_size == 0) {
        return false;
    }

    out.assign(encoded.get(), encoded.get() + encoded_size);

    return embed_webp_metadata(out, generation_info_to_image_metadata(parameters));
}

#ifdef SD_USE_WEBM
bool extract_vp8_frame_from_webp(const std::vector<uint8_t>& webp_data, std::vector<uint8_t>& vp8_frame) {
    if (!is_webp_signature(webp_data.data(), webp_data.size())) {
        return false;
    }

    size_t offset = 12;
    while (offset + 8 <= webp_data.size()) {
        const uint8_t* chunk     = webp_data.data() + offset;
        const uint32_t chunk_len = read_u32_le_bytes(chunk + 4);
        const size_t chunk_start = offset + 8;
        const size_t padded_len  = static_cast<size_t>(chunk_len) + (chunk_len & 1u);

        if (chunk_start + chunk_len > webp_data.size()) {
            return false;
        }

        if (memcmp(chunk, "VP8 ", 4) == 0) {
            vp8_frame.assign(webp_data.data() + chunk_start,
                             webp_data.data() + chunk_start + chunk_len);
            return !vp8_frame.empty();
        }

        offset = chunk_start + padded_len;
    }

    return false;
}

bool encode_sd_image_to_vp8_frame(const sd_image_t& image, int quality, std::vector<uint8_t>& vp8_frame) {
    if (image.data == nullptr || image.width == 0 || image.height == 0) {
        return false;
    }

    const int width         = static_cast<int>(image.width);
    const int height        = static_cast<int>(image.height);
    const int input_channel = static_cast<int>(image.channel);
    if (input_channel != 1 && input_channel != 3 && input_channel != 4) {
        return false;
    }

    std::vector<uint8_t> rgb_buffer;
    const uint8_t* rgb_data = image.data;
    if (input_channel == 1) {
        rgb_buffer.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
        for (int i = 0; i < width * height; ++i) {
            rgb_buffer[i * 3 + 0] = image.data[i];
            rgb_buffer[i * 3 + 1] = image.data[i];
            rgb_buffer[i * 3 + 2] = image.data[i];
        }
        rgb_data = rgb_buffer.data();
    } else if (input_channel == 4) {
        rgb_buffer.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
        for (int i = 0; i < width * height; ++i) {
            rgb_buffer[i * 3 + 0] = image.data[i * 4 + 0];
            rgb_buffer[i * 3 + 1] = image.data[i * 4 + 1];
            rgb_buffer[i * 3 + 2] = image.data[i * 4 + 2];
        }
        rgb_data = rgb_buffer.data();
    }

    std::vector<uint8_t> encoded_webp;
    if (!encode_webp_image_to_vector(rgb_data, width, height, 3, "", quality, encoded_webp)) {
        return false;
    }

    return extract_vp8_frame_from_webp(encoded_webp, vp8_frame);
}
#endif
#endif

uint8_t* load_image_common(bool from_memory,
                           const char* image_path_or_bytes,
                           int len,
                           int& width,
                           int& height,
                           int expected_width,
                           int expected_height,
                           int expected_channel,
                           int& out_channel) {
    const char* image_path;
    FreeUniquePtr<uint8_t> image_buffer;
    int source_channel_count = 0;

#ifdef SD_USE_WEBP
    if (from_memory) {
        image_path = "memory";
        if (len > 0 && is_webp_signature(reinterpret_cast<const uint8_t*>(image_path_or_bytes), static_cast<size_t>(len))) {
            image_buffer.reset(decode_webp_image_to_buffer(reinterpret_cast<const uint8_t*>(image_path_or_bytes),
                                                           static_cast<size_t>(len),
                                                           width,
                                                           height,
                                                           expected_channel,
                                                           source_channel_count));
        }
    } else {
        image_path = image_path_or_bytes;
        if (encoded_image_format_from_path(image_path_or_bytes) == EncodedImageFormat::WEBP) {
            std::vector<uint8_t> file_bytes;
            if (!read_binary_file_bytes(image_path_or_bytes, file_bytes)) {
                LOG_ERROR("load image from '%s' failed", image_path_or_bytes);
                return nullptr;
            }
            if (!is_webp_signature(file_bytes.data(), file_bytes.size())) {
                LOG_ERROR("load image from '%s' failed", image_path_or_bytes);
                return nullptr;
            }
            image_buffer.reset(decode_webp_image_to_buffer(file_bytes.data(),
                                                           file_bytes.size(),
                                                           width,
                                                           height,
                                                           expected_channel,
                                                           source_channel_count));
        }
    }
#endif

    if (from_memory) {
        image_path = "memory";
        if (image_buffer == nullptr) {
            int c = 0;
            image_buffer.reset((uint8_t*)stbi_load_from_memory((const stbi_uc*)image_path_or_bytes, len, &width, &height, &c, expected_channel));
            source_channel_count = c;
        }
    } else {
        image_path = image_path_or_bytes;
        if (image_buffer == nullptr) {
            int c = 0;
            image_buffer.reset((uint8_t*)stbi_load(image_path_or_bytes, &width, &height, &c, expected_channel));
            source_channel_count = c;
        }
    }
    if (image_buffer == nullptr) {
        LOG_ERROR("load image from '%s' failed", image_path);
        return nullptr;
    }
    if (expected_channel == 0) {
        expected_channel = source_channel_count == 2 ? 4 : (source_channel_count == 1 ? 3 : source_channel_count);
        if (expected_channel != source_channel_count) {
            FreeUniquePtr<uint8_t> promoted((uint8_t*)malloc((size_t)width * height * expected_channel));
            if (promoted == nullptr) {
                LOG_ERROR("error: allocate memory for channel promotion, image_path = %s", image_path);
                return nullptr;
            }
            const size_t pixel_count = (size_t)width * (size_t)height;
            for (size_t i = 0; i < pixel_count; ++i) {
                if (source_channel_count == 1) {
                    promoted.get()[i * 3 + 0] = image_buffer.get()[i];
                    promoted.get()[i * 3 + 1] = image_buffer.get()[i];
                    promoted.get()[i * 3 + 2] = image_buffer.get()[i];
                } else {
                    promoted.get()[i * 4 + 0] = image_buffer.get()[i * 2];
                    promoted.get()[i * 4 + 1] = image_buffer.get()[i * 2];
                    promoted.get()[i * 4 + 2] = image_buffer.get()[i * 2];
                    promoted.get()[i * 4 + 3] = image_buffer.get()[i * 2 + 1];
                }
            }
            image_buffer         = std::move(promoted);
            source_channel_count = expected_channel;
        }
    }
    // stb reports the source channel count even when it converts the output.
    if (source_channel_count < expected_channel) {
        fprintf(stderr,
                "the number of channels for the input image must be >= %d,"
                "but got %d channels, image_path = %s",
                expected_channel,
                source_channel_count,
                image_path);
        return nullptr;
    }
    if (width <= 0) {
        LOG_ERROR("error: the width of image must be greater than 0, image_path = %s", image_path);
        return nullptr;
    }
    if (height <= 0) {
        LOG_ERROR("error: the height of image must be greater than 0, image_path = %s", image_path);
        return nullptr;
    }

    if ((expected_width > 0 && expected_height > 0) && (height != expected_height || width != expected_width)) {
        float dst_aspect = (float)expected_width / (float)expected_height;
        float src_aspect = (float)width / (float)height;

        int crop_x = 0, crop_y = 0;
        int crop_w = width, crop_h = height;

        if (src_aspect > dst_aspect) {
            crop_w = (int)(height * dst_aspect);
            crop_x = (width - crop_w) / 2;
        } else if (src_aspect < dst_aspect) {
            crop_h = (int)(width / dst_aspect);
            crop_y = (height - crop_h) / 2;
        }

        if (crop_x != 0 || crop_y != 0) {
            LOG_INFO("crop input image from %dx%d to %dx%d, image_path = %s", width, height, crop_w, crop_h, image_path);
            FreeUniquePtr<uint8_t> cropped_image_buffer((uint8_t*)malloc(crop_w * crop_h * expected_channel));
            if (cropped_image_buffer == nullptr) {
                LOG_ERROR("error: allocate memory for crop\n");
                return nullptr;
            }
            for (int row = 0; row < crop_h; row++) {
                uint8_t* src = image_buffer.get() + ((crop_y + row) * width + crop_x) * expected_channel;
                uint8_t* dst = cropped_image_buffer.get() + (row * crop_w) * expected_channel;
                memcpy(dst, src, crop_w * expected_channel);
            }

            width        = crop_w;
            height       = crop_h;
            image_buffer = std::move(cropped_image_buffer);
        }

        LOG_INFO("resize input image from %dx%d to %dx%d", width, height, expected_width, expected_height);
        FreeUniquePtr<uint8_t> resized_image_buffer((uint8_t*)malloc(expected_height * expected_width * expected_channel));
        if (resized_image_buffer == nullptr) {
            LOG_ERROR("error: allocate memory for resize input image\n");
            return nullptr;
        }
        stbir_resize(image_buffer.get(), width, height, 0,
                     resized_image_buffer.get(), expected_width, expected_height, 0, STBIR_TYPE_UINT8,
                     expected_channel, expected_channel == 4 ? 3 : STBIR_ALPHA_CHANNEL_NONE, 0,
                     STBIR_EDGE_CLAMP, STBIR_EDGE_CLAMP,
                     STBIR_FILTER_BOX, STBIR_FILTER_BOX,
                     STBIR_COLORSPACE_SRGB, nullptr);
        width        = expected_width;
        height       = expected_height;
        image_buffer = std::move(resized_image_buffer);
    }
    out_channel = expected_channel;
    return image_buffer.release();
}

typedef struct {
    uint32_t offset;
    uint32_t size;
} avi_index_entry;

typedef struct {
    char fourcc[4];
    uint32_t flags;
    uint32_t offset;
    uint32_t size;
} avi_chunk_index_entry;

void write_u32_le(FILE* f, uint32_t val) {
    fwrite(&val, 4, 1, f);
}

void write_u16_le(FILE* f, uint16_t val) {
    fwrite(&val, 2, 1, f);
}

void write_u32_le(std::vector<uint8_t>& data, uint32_t val) {
    data.push_back(static_cast<uint8_t>(val & 0xFF));
    data.push_back(static_cast<uint8_t>((val >> 8) & 0xFF));
    data.push_back(static_cast<uint8_t>((val >> 16) & 0xFF));
    data.push_back(static_cast<uint8_t>((val >> 24) & 0xFF));
}

void write_u16_le(std::vector<uint8_t>& data, uint16_t val) {
    data.push_back(static_cast<uint8_t>(val & 0xFF));
    data.push_back(static_cast<uint8_t>((val >> 8) & 0xFF));
}

void patch_u32_le(std::vector<uint8_t>& data, size_t offset, uint32_t val) {
    if (offset + 4 > data.size()) {
        return;
    }
    data[offset + 0] = static_cast<uint8_t>(val & 0xFF);
    data[offset + 1] = static_cast<uint8_t>((val >> 8) & 0xFF);
    data[offset + 2] = static_cast<uint8_t>((val >> 16) & 0xFF);
    data[offset + 3] = static_cast<uint8_t>((val >> 24) & 0xFF);
}

void write_fourcc(std::vector<uint8_t>& data, const char* fourcc) {
    data.insert(data.end(), fourcc, fourcc + 4);
}

static std::vector<uint8_t> audio_to_pcm16_bytes(const sd_audio_t* audio) {
    if (audio == nullptr || audio->data == nullptr || audio->sample_count == 0 || audio->channels == 0 || audio->sample_rate == 0) {
        return {};
    const auto* root  = sd_dgl_result_root(result.get());
    const void* bytes = nullptr;
    size_t size       = 0;
    if (sd_dgl_value_get_bytes(sd_dgl_value_field(root, "data"), &bytes, &size) != SD_STATUS_OK || !size)
        return {};
    if (mime_type) {
        const char* mime = nullptr;
        size_t length    = 0;
        if (sd_dgl_value_get_string(sd_dgl_value_field(root, "mime_type"), &mime, &length) != SD_STATUS_OK)
            return {};
        mime_type->assign(mime, length);
    }
    const auto* first = static_cast<const uint8_t*>(bytes);
    return {first, first + size};
}

static std::pair<uint64_t, uint64_t> audio_sample_range_for_video_frame(const sd_audio_t* audio, int frame_idx, int num_frames, int fps) {
    if (audio == nullptr || fps <= 0 || num_frames <= 0) {
        return {0, 0};
    }
    return names;
}

EncodedImageFormat encoded_image_format_from_path(const std::string& path) {
    auto ext = std::filesystem::u8path(path).extension().u8string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (ext == ".jpg" || ext == ".jpeg" || ext == ".jpe")
        return EncodedImageFormat::JPEG;
    if (ext == ".png")
        return EncodedImageFormat::PNG;
    if (ext == ".webp")
        return EncodedImageFormat::WEBP;
    return EncodedImageFormat::UNKNOWN;
}

std::vector<uint8_t> encode_image_to_vector(EncodedImageFormat format,
                                            const uint8_t* image,
                                            int width,
                                            int height,
                                            int channels,
                                            const std::string& parameters,
                                            int quality) {
    std::vector<uint8_t> buffer;
    const auto metadata = format == EncodedImageFormat::WEBP ? std::string() : generation_info_to_image_metadata(parameters);

bool write_image_to_file(const std::string& path, const uint8_t* image, int width, int height, int channels, const std::string& parameters, int quality) {
    if (!image || width < 1 || height < 1 || (channels != 1 && channels != 3 && channels != 4))
        return false;
    const auto tensor = image_tensor({uint32_t(width), uint32_t(height), uint32_t(channels), const_cast<uint8_t*>(image)});
    if (!tensor)
        return false;
    const sd_dgl_input_t inputs[] = {tensor_input("pixels", tensor.get()), media_path_input(path.c_str())};
    const auto source             = "fn main(pixels,path) { image::save(path, pixels, metadata=" + nlohmann::json(parameters).dump() +
                                    ", quality=" + std::to_string(std::clamp(quality, 1, 100)) + ") }";
    return bool(run_media(source, inputs, 2));
}

    struct ContextWrapper {
        decltype(write_func)& func;
    } ctx{write_func};

    auto c_func = [](void* context, void* data, int size) {
        auto* wrapper = reinterpret_cast<ContextWrapper*>(context);
        wrapper->func(context, data, size);
    };

    int result = 0;
    switch (format) {
        case EncodedImageFormat::JPEG:
            result = stbi_write_jpg_to_func(c_func, &ctx, width, height, channels, image, quality);
            break;
        case EncodedImageFormat::PNG:
            result = stbi_ext_write_png_to_func(c_func, &ctx, width, height, channels, image, width * channels, metadata.empty() ? nullptr : metadata.c_str());
            break;
        case EncodedImageFormat::WEBP:
#ifdef SD_USE_WEBP
            if (!encode_webp_image_to_vector(image, width, height, channels, parameters, quality, buffer)) {
                buffer.clear();
            }
            result = buffer.empty() ? 0 : 1;
            break;
#else
            result = 0;
            break;
#endif
        default:
            result = 0;
            break;
    }

    if (result && format == EncodedImageFormat::JPEG && !embed_jpeg_metadata(buffer, metadata)) {
        LOG_ERROR("generation metadata exceeds the container capacity or the encoded image is invalid");
        result = 0;
    }
    if (!result)
        buffer.clear();
    return buffer;
}

bool write_image_to_file(const std::string& path,
                         const uint8_t* image,
                         int width,
                         int height,
                         int channels,
                         const std::string& parameters,
                         int quality) {
    const EncodedImageFormat format = encoded_image_format_from_path(path);

    const auto encoded = encode_image_to_vector(format, image, width, height, channels, parameters, quality);
    return !encoded.empty() && write_binary_file_bytes(path, encoded);
}

uint8_t* load_image_from_file(const char* image_path,
                              int& width,
                              int& height,
                              int& out_channel,
                              int expected_width,
                              int expected_height,
                              int expected_channel) {
    return load_image_common(false, image_path, 0, width, height, expected_width, expected_height, expected_channel, out_channel);
}

bool load_sd_image_from_file(sd_image_t* image,
                             const char* image_path,
                             int expected_width,
                             int expected_height,
                             int expected_channel) {
    int width;
    int height;
    int resolved_channel = expected_channel;
    image->data          = load_image_common(false, image_path, 0, width, height, expected_width, expected_height, expected_channel, resolved_channel);
    if (image->data == nullptr) {
        return false;
    }

    const uint8_t* pixels = view.data;
    std::vector<uint8_t> rgb;
    if (view.channel == 1 && channels == 3) {
        rgb.resize(size_t(width) * height * 3);
        for (size_t i = 0; i < rgb.size(); ++i)
            rgb[i] = pixels[i / 3];
        pixels = rgb.data();
    }
    pixels += (size_t(crop_y) * width + crop_x) * channels;
    const int out_width  = resize ? expected_width : width;
    const int out_height = resize ? expected_height : height;
    if (out_width > 16384 || out_height > 16384 || uint64_t(out_width) * out_height > 64 * 1024 * 1024)
        return nullptr;
    std::unique_ptr<uint8_t, FreeDeleter> out(static_cast<uint8_t*>(malloc(size_t(out_width) * out_height * channels)));
    if (!out)
        return nullptr;
    if (resize) {
        if (!stbir_resize(pixels, crop_w, crop_h, width * channels, out.get(), out_width, out_height, 0, STBIR_TYPE_UINT8,
                          channels, channels == 4 ? 3 : STBIR_ALPHA_CHANNEL_NONE, 0,
                          STBIR_EDGE_CLAMP, STBIR_EDGE_CLAMP, STBIR_FILTER_BOX, STBIR_FILTER_BOX, STBIR_COLORSPACE_SRGB, nullptr))
            return nullptr;
    } else {
        std::memcpy(out.get(), pixels, size_t(width) * height * channels);
    }
    width  = out_width;
    height = out_height;
    return out.release();
}

uint8_t* load_image_from_file(const char* path, int& width, int& height, int& out_channel, int expected_width, int expected_height, int expected_channel) {
    const auto input  = media_path_input(path);
    const auto source = "fn main(path) { return { image=image::load(path, channels=" +
                        std::to_string(expected_channel) + ", strict_channels=true) } }";
    return image_pixels(run_media(source, &input, 1), width, height, out_channel, expected_width, expected_height, expected_channel == 0);
}

bool load_sd_image_from_file(SDImage* image, const char* path, int expected_width, int expected_height, int expected_channel) {
    int width = 0, height = 0, channels = 0;
    auto* pixels = load_image_from_file(path, width, height, channels, expected_width, expected_height, expected_channel);
    if (!pixels)
        return false;
    *image = {uint32_t(width), uint32_t(height), uint32_t(channels), pixels};
    return true;
}

uint8_t* load_image_from_memory(const char* bytes, size_t size, int& width, int& height, int& out_channel, int expected_width, int expected_height, int expected_channel) {
    const auto input  = bytes_input("data", bytes, size);
    const auto source = "fn main(data) { return { image=image::decode(data, channels=" +
                        std::to_string(expected_channel) + ", strict_channels=true) } }";
    return image_pixels(run_media(source, &input, 1), width, height, out_channel, expected_width, expected_height, expected_channel == 0);
}

static void append_avi_metadata(std::vector<uint8_t>& data, const std::string& parameters) {
    if (parameters.empty()) {
        return;
    }

    std::vector<uint8_t> info_content;

    write_fourcc(info_content, "INFO");

    const size_t comment_size = parameters.size() + 1;
    write_fourcc(info_content, "ICMT");
    write_u32_le(info_content, static_cast<uint32_t>(comment_size));
    info_content.insert(info_content.end(), parameters.begin(), parameters.end());
    info_content.push_back(0);
    if (comment_size & 1u) {
        info_content.push_back(0);
    }

    write_fourcc(data, "LIST");
    write_u32_le(data, static_cast<uint32_t>(info_content.size()));
    data.insert(data.end(), info_content.begin(), info_content.end());
    size_t start_pos = data.size();
}

std::vector<uint8_t> create_mjpg_avi_from_sd_images_to_vector(sd_image_t* images, int num_images, int fps, int quality, const sd_audio_t* audio, const std::string& parameters) {
    if (num_images == 0) {
        fprintf(stderr, "Error: Image array is empty.\n");
        return {};
    }

    uint32_t width    = images[0].width;
    uint32_t height   = images[0].height;
    uint32_t channels = images[0].channel;
    if (channels != 3 && channels != 4) {
        fprintf(stderr, "Error: Unsupported channel count: %u\n", channels);
        return {};
    }

    // stb_image_write changes JPEG sampling behavior above quality 90.
    // MJPG AVI playback is more compatible when we keep the encoder on the
    // <= 90 path.
    const int mjpg_quality               = std::clamp(quality, 1, 90);
    const bool has_audio                 = audio != nullptr && audio->data != nullptr && audio->sample_count > 0 && audio->channels > 0 && audio->sample_rate > 0;
    const std::vector<uint8_t> audio_pcm = audio_to_pcm16_bytes(audio);
    const uint16_t audio_bits_per_sample = 16;
    const uint16_t audio_block_align     = has_audio ? static_cast<uint16_t>(audio->channels * (audio_bits_per_sample / 8)) : 0;
    const uint32_t audio_byte_rate       = has_audio ? static_cast<uint32_t>(audio->sample_rate * audio_block_align) : 0;
    const uint32_t audio_data_size       = has_audio ? static_cast<uint32_t>(audio_pcm.size()) : 0;

    if (mjpg_quality != quality)
        LOG_VERBOSE("create_mjpg_avi...(): compression quality was limited from %i to %i", quality, mjpg_quality);

    std::vector<uint8_t> avi_data;
    avi_data.reserve(static_cast<size_t>(num_images) * 1024);

    write_fourcc(avi_data, "RIFF");
    const size_t riff_size_pos = avi_data.size();
    write_u32_le(avi_data, 0);
    write_fourcc(avi_data, "AVI ");

    write_fourcc(avi_data, "LIST");
    uint32_t hdrl_size = 4 + 8 + 56 + 8 + 4 + 8 + 56 + 8 + 40;
    if (has_audio) {
        hdrl_size += 8 + (4 + 8 + 56 + 8 + 16);
    }
    write_u32_le(avi_data, hdrl_size);
    write_fourcc(avi_data, "hdrl");

    write_fourcc(avi_data, "avih");
    write_u32_le(avi_data, 56);
    write_u32_le(avi_data, 1000000 / fps);
    write_u32_le(avi_data, 0);
    write_u32_le(avi_data, 0);
    write_u32_le(avi_data, 0x110);
    write_u32_le(avi_data, num_images);
    write_u32_le(avi_data, 0);
    write_u32_le(avi_data, has_audio ? 2 : 1);
    write_u32_le(avi_data, width * height * 3);
    write_u32_le(avi_data, width);
    write_u32_le(avi_data, height);
    write_u32_le(avi_data, 0);
    write_u32_le(avi_data, 0);
    write_u32_le(avi_data, 0);
    write_u32_le(avi_data, 0);

    write_fourcc(avi_data, "LIST");
    write_u32_le(avi_data, 4 + 8 + 56 + 8 + 40);
    write_fourcc(avi_data, "strl");

    write_fourcc(avi_data, "strh");
    write_u32_le(avi_data, 56);
    write_fourcc(avi_data, "vids");
    write_fourcc(avi_data, "MJPG");
    write_u32_le(avi_data, 0);
    write_u16_le(avi_data, 0);
    write_u16_le(avi_data, 0);
    write_u32_le(avi_data, 0);
    write_u32_le(avi_data, 1);
    write_u32_le(avi_data, fps);
    write_u32_le(avi_data, 0);
    write_u32_le(avi_data, num_images);
    write_u32_le(avi_data, width * height * 3);
    write_u32_le(avi_data, static_cast<uint32_t>(-1));
    write_u32_le(avi_data, 0);
    write_u16_le(avi_data, 0);
    write_u16_le(avi_data, 0);
    write_u16_le(avi_data, 0);
    write_u16_le(avi_data, 0);

    write_fourcc(avi_data, "strf");
    write_u32_le(avi_data, 40);
    write_u32_le(avi_data, 40);
    write_u32_le(avi_data, width);
    write_u32_le(avi_data, height);
    write_u16_le(avi_data, 1);
    write_u16_le(avi_data, 24);
    write_fourcc(avi_data, "MJPG");
    write_u32_le(avi_data, width * height * 3);
    write_u32_le(avi_data, 0);
    write_u32_le(avi_data, 0);
    write_u32_le(avi_data, 0);
    write_u32_le(avi_data, 0);

    if (has_audio) {
        write_fourcc(avi_data, "LIST");
        write_u32_le(avi_data, 4 + 8 + 56 + 8 + 16);
        write_fourcc(avi_data, "strl");

        write_fourcc(avi_data, "strh");
        write_u32_le(avi_data, 56);
        write_fourcc(avi_data, "auds");
        write_u32_le(avi_data, 0);
        write_u32_le(avi_data, 0);
        write_u16_le(avi_data, 0);
        write_u16_le(avi_data, 0);
        write_u32_le(avi_data, 0);
        write_u32_le(avi_data, audio_block_align);
        write_u32_le(avi_data, audio_byte_rate);
        write_u32_le(avi_data, 0);
        write_u32_le(avi_data, static_cast<uint32_t>(audio->sample_count));
        write_u32_le(avi_data, audio_data_size);
        write_u32_le(avi_data, static_cast<uint32_t>(-1));
        write_u32_le(avi_data, audio_block_align);
        write_u16_le(avi_data, 0);
        write_u16_le(avi_data, 0);
        write_u16_le(avi_data, 0);
        write_u16_le(avi_data, 0);

        write_fourcc(avi_data, "strf");
        write_u32_le(avi_data, 16);
        write_u16_le(avi_data, 1);
        write_u16_le(avi_data, static_cast<uint16_t>(audio->channels));
        write_u32_le(avi_data, audio->sample_rate);
        write_u32_le(avi_data, audio_byte_rate);
        write_u16_le(avi_data, audio_block_align);
        write_u16_le(avi_data, audio_bits_per_sample);
    }

    write_fourcc(avi_data, "LIST");
    const size_t movi_size_pos = avi_data.size();
    write_u32_le(avi_data, 0);
    write_fourcc(avi_data, "movi");

    std::vector<avi_chunk_index_entry> index;
    index.reserve(static_cast<size_t>(num_images) + (has_audio ? 1 : 0));
    std::vector<uint8_t> jpeg_data;

    for (int i = 0; i < num_images; i++) {
        jpeg_data.clear();

        auto write_to_buf = [](void* context, void* data, int size) {
            auto* buffer       = reinterpret_cast<std::vector<uint8_t>*>(context);
            const uint8_t* src = reinterpret_cast<const uint8_t*>(data);
            buffer->insert(buffer->end(), src, src + size);
        };

        if (!stbi_write_jpg_to_func(write_to_buf, &jpeg_data, images[i].width, images[i].height, channels, images[i].data, mjpg_quality)) {
            fprintf(stderr, "Error: Failed to encode JPEG frame.\n");
            return {};
        }

        avi_chunk_index_entry video_entry = {};
        memcpy(video_entry.fourcc, "00dc", 4);
        video_entry.flags  = 0x10;
        video_entry.offset = static_cast<uint32_t>(avi_data.size());
        write_fourcc(avi_data, "00dc");
        write_u32_le(avi_data, static_cast<uint32_t>(jpeg_data.size()));
        video_entry.size = static_cast<uint32_t>(jpeg_data.size());
        avi_data.insert(avi_data.end(), jpeg_data.begin(), jpeg_data.end());
        index.push_back(video_entry);

        if (jpeg_data.size() % 2) {
            avi_data.push_back(0);
        }
    }

    if (has_audio && !audio_pcm.empty()) {
        avi_chunk_index_entry audio_entry = {};
        memcpy(audio_entry.fourcc, "01wb", 4);
        audio_entry.flags  = 0;
        audio_entry.offset = static_cast<uint32_t>(avi_data.size());
        audio_entry.size   = static_cast<uint32_t>(audio_pcm.size());
        write_fourcc(avi_data, "01wb");
        write_u32_le(avi_data, static_cast<uint32_t>(audio_pcm.size()));
        avi_data.insert(avi_data.end(), audio_pcm.begin(), audio_pcm.end());
        index.push_back(audio_entry);
        if (audio_pcm.size() % 2 != 0) {
            avi_data.push_back(0);
        }
    }

    const size_t movi_size = avi_data.size() - movi_size_pos - 4;
    patch_u32_le(avi_data, movi_size_pos, static_cast<uint32_t>(movi_size));

    append_avi_metadata(avi_data, parameters);

    write_fourcc(avi_data, "idx1");
    write_u32_le(avi_data, static_cast<uint32_t>(index.size() * 16));
    for (const auto& entry : index) {
        write_fourcc(avi_data, entry.fourcc);
        write_u32_le(avi_data, entry.flags);
        write_u32_le(avi_data, entry.offset);
        write_u32_le(avi_data, entry.size);
    }

    const size_t file_size = avi_data.size() - riff_size_pos - 4;
    patch_u32_le(avi_data, riff_size_pos, static_cast<uint32_t>(file_size));

    return avi_data;
}

int create_mjpg_avi_from_sd_images(const char* filename, sd_image_t* images, int num_images, int fps, int quality, const sd_audio_t* audio, const std::string& parameters) {
    std::vector<uint8_t> avi_data = create_mjpg_avi_from_sd_images_to_vector(images, num_images, fps, quality, audio, parameters);
    if (avi_data.empty()) {
        return -1;
    }
    if (!write_binary_file_bytes(filename, avi_data)) {
        perror("Error opening file for writing");
        return -1;
    }
    return 0;
}

#ifdef SD_USE_WEBP
std::vector<uint8_t> create_animated_webp_from_sd_images_to_vector(sd_image_t* images, int num_images, int fps, int quality) {
    if (num_images == 0) {
        fprintf(stderr, "Error: Image array is empty.\n");
        return {};
    }
    if (fps <= 0) {
        fprintf(stderr, "Error: FPS must be positive.\n");
        return {};
    }

    const int width    = static_cast<int>(images[0].width);
    const int height   = static_cast<int>(images[0].height);
    const int channels = static_cast<int>(images[0].channel);
    if (channels != 1 && channels != 3 && channels != 4) {
        fprintf(stderr, "Error: Unsupported channel count: %d\n", channels);
        return {};
    }

    WebPAnimEncoderOptions anim_options;
    WebPConfig config;
    if (!WebPAnimEncoderOptionsInit(&anim_options) || !WebPConfigInit(&config)) {
        fprintf(stderr, "Error: Failed to initialize WebP animation encoder.\n");
        return {};
    }

    config.quality      = static_cast<float>(quality);
    config.method       = 4;
    config.thread_level = 1;
    if (channels == 4) {
        config.exact = 1;
    }
    if (!WebPValidateConfig(&config)) {
        fprintf(stderr, "Error: Invalid WebP encoder configuration.\n");
        return {};
    }

    WebPAnimEncoderPtr enc(WebPAnimEncoderNew(width, height, &anim_options));
    if (enc == nullptr) {
        fprintf(stderr, "Error: Could not create WebPAnimEncoder object.\n");
        return {};
    }

    const int frame_duration_ms = std::max(1, static_cast<int>(std::lround(1000.0 / static_cast<double>(fps))));
    int timestamp_ms            = 0;

    for (int i = 0; i < num_images; ++i) {
        const sd_image_t& image = images[i];
        if (static_cast<int>(image.width) != width || static_cast<int>(image.height) != height) {
            fprintf(stderr, "Error: Frame dimensions do not match.\n");
            return {};
        }

        WebPPictureGuard picture;
        if (!picture.initialized) {
            fprintf(stderr, "Error: Failed to initialize WebPPicture.\n");
            return {};
        }
        picture.picture.use_argb = 1;
        picture.picture.width    = width;
        picture.picture.height   = height;

        bool picture_ok = false;
        std::vector<uint8_t> rgb_buffer;
        if (image.channel == 1) {
            rgb_buffer.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
            for (int p = 0; p < width * height; ++p) {
                rgb_buffer[p * 3 + 0] = image.data[p];
                rgb_buffer[p * 3 + 1] = image.data[p];
                rgb_buffer[p * 3 + 2] = image.data[p];
            }
            picture_ok = WebPPictureImportRGB(&picture.picture, rgb_buffer.data(), width * 3) != 0;
        } else if (image.channel == 4) {
            picture_ok = WebPPictureImportRGBA(&picture.picture, image.data, width * 4) != 0;
        } else {
            picture_ok = WebPPictureImportRGB(&picture.picture, image.data, width * 3) != 0;
        }

        if (!picture_ok) {
            fprintf(stderr, "Error: Failed to import frame into WebPPicture.\n");
            return {};
        }

        if (!WebPAnimEncoderAdd(enc.get(), &picture.picture, timestamp_ms, &config)) {
            fprintf(stderr, "Error: Failed to add frame to animated WebP: %s\n", WebPAnimEncoderGetError(enc.get()));
            return {};
        }

        timestamp_ms += frame_duration_ms;
    }

    if (!WebPAnimEncoderAdd(enc.get(), nullptr, timestamp_ms, nullptr)) {
        fprintf(stderr, "Error: Failed to finalize animated WebP frames: %s\n", WebPAnimEncoderGetError(enc.get()));
        return {};
    }

    WebPDataGuard webp_data;
    if (!WebPAnimEncoderAssemble(enc.get(), &webp_data.data)) {
        fprintf(stderr, "Error: Failed to assemble animated WebP: %s\n", WebPAnimEncoderGetError(enc.get()));
        return {};
    }

    return std::vector<uint8_t>(webp_data.data.bytes, webp_data.data.bytes + webp_data.data.size);
}

int create_animated_webp_from_sd_images(const char* filename, sd_image_t* images, int num_images, int fps, int quality) {
    std::vector<uint8_t> webp_data = create_animated_webp_from_sd_images_to_vector(images, num_images, fps, quality);
    if (webp_data.empty()) {
        return -1;
    }
    if (!write_binary_file_bytes(filename, webp_data)) {
        perror("Error opening file for writing");
        return -1;
    }
    return 0;
}
#endif

#ifdef SD_USE_WEBM
std::vector<uint8_t> create_webm_from_sd_images_to_vector(sd_image_t* images, int num_images, int fps, int quality, const sd_audio_t* audio, const std::string& parameters) {
    if (num_images == 0) {
        fprintf(stderr, "Error: Image array is empty.\n");
        return {};
    }
    if (fps <= 0) {
        fprintf(stderr, "Error: FPS must be positive.\n");
        return {};
    }

    const int width  = static_cast<int>(images[0].width);
    const int height = static_cast<int>(images[0].height);
    if (width <= 0 || height <= 0) {
        fprintf(stderr, "Error: Invalid frame dimensions.\n");
        return {};
    }

    MemoryMkvWriter writer;

    const int ret = [&]() -> int {
        mkvmuxer::Segment segment;
        if (!segment.Init(&writer)) {
            fprintf(stderr, "Error: Failed to initialize WebM muxer.\n");
            return -1;
        }

        segment.set_mode(mkvmuxer::Segment::kFile);
        segment.OutputCues(true);

        const uint64_t track_number = segment.AddVideoTrack(width, height, 0);
        if (track_number == 0) {
            fprintf(stderr, "Error: Failed to add VP8 video track.\n");
            return -1;
        }
        if (!segment.CuesTrack(track_number)) {
            fprintf(stderr, "Error: Failed to set WebM cues track.\n");
            return -1;
        }

        mkvmuxer::VideoTrack* video_track = static_cast<mkvmuxer::VideoTrack*>(segment.GetTrackByNumber(track_number));
        if (video_track != nullptr) {
            video_track->set_display_width(static_cast<uint64_t>(width));
            video_track->set_display_height(static_cast<uint64_t>(height));
            video_track->set_frame_rate(static_cast<double>(fps));
        }

        uint64_t audio_track_number    = 0;
        std::vector<uint8_t> audio_pcm = audio_to_pcm16_bytes(audio);
        if (audio != nullptr && !audio_pcm.empty()) {
            audio_track_number = segment.AddAudioTrack(static_cast<int32_t>(audio->sample_rate), static_cast<int32_t>(audio->channels), 0);
            if (audio_track_number == 0) {
                fprintf(stderr, "Error: Failed to add audio track.\n");
                return -1;
            }
            auto* audio_track = static_cast<mkvmuxer::AudioTrack*>(segment.GetTrackByNumber(audio_track_number));
            if (audio_track == nullptr) {
                fprintf(stderr, "Error: Failed to get audio track.\n");
                return -1;
            }
            audio_track->set_codec_id("A_PCM/INT/LIT");
            audio_track->set_bit_depth(16);
            audio_track->set_sample_rate(static_cast<double>(audio->sample_rate));
            audio_track->set_channels(audio->channels);
        }
        segment.GetSegmentInfo()->set_writing_app("stable-diffusion.cpp");
        segment.GetSegmentInfo()->set_muxing_app("stable-diffusion.cpp");

        LOG_DEBUG("Embedding parameters to metadata: %s", parameters.c_str());
        if (!parameters.empty()) {
            mkvmuxer::Tag* tag = segment.AddTag();

            if (tag) {
                if (!tag->add_simple_tag("COMMENT", parameters.c_str())) {
                    LOG_WARN("Failed to add COMMENT simple tag.");
                }
            } else {
                LOG_WARN("Failed to add tag to segment.");
            }
        } else {
            LOG_INFO("Paramaters is empty, COMMENT tag not embedded.\n");
        }

        const uint64_t frame_duration_ns = std::max<uint64_t>(
            1, static_cast<uint64_t>(std::llround(1000000000.0 / static_cast<double>(fps))));
        uint64_t timestamp_ns = 0;

        for (int i = 0; i < num_images; ++i) {
            const sd_image_t& image = images[i];
            if (static_cast<int>(image.width) != width || static_cast<int>(image.height) != height) {
                fprintf(stderr, "Error: Frame dimensions do not match.\n");
                return -1;
            }

            std::vector<uint8_t> vp8_frame;
            if (!encode_sd_image_to_vp8_frame(image, quality, vp8_frame)) {
                fprintf(stderr, "Error: Failed to encode frame %d as VP8.\n", i);
                return -1;
            }

            if (!segment.AddFrame(vp8_frame.data(),
                                  static_cast<uint64_t>(vp8_frame.size()),
                                  track_number,
                                  timestamp_ns,
                                  true)) {
                fprintf(stderr, "Error: Failed to mux frame %d into WebM.\n", i);
                return -1;
            }

            if (audio_track_number != 0) {
                auto [audio_begin, audio_end] = audio_sample_range_for_video_frame(audio, i, num_images, fps);
                const uint64_t frame_samples  = audio_end - audio_begin;
                if (frame_samples > 0) {
                    const uint64_t frame_bytes = frame_samples * audio->channels * sizeof(int16_t);
                    const uint8_t* frame_ptr   = audio_pcm.data() + audio_begin * audio->channels * sizeof(int16_t);
                    if (!segment.AddFrame(frame_ptr,
                                          frame_bytes,
                                          audio_track_number,
                                          timestamp_ns,
                                          true)) {
                        fprintf(stderr, "Error: Failed to mux audio chunk %d into WebM.\n", i);
                        return -1;
                    }
                }
            }

            timestamp_ns += frame_duration_ns;
        }

        if (!segment.Finalize()) {
            fprintf(stderr, "Error: Failed to finalize WebM output.\n");
            return -1;
        }
        return 0;
    }();
    if (ret != 0) {
        return {};
    }
    return writer.data();
}

int create_webm_from_sd_images(const char* filename, sd_image_t* images, int num_images, int fps, int quality, const sd_audio_t* audio, const std::string& parameters) {
    std::vector<uint8_t> webm_data = create_webm_from_sd_images_to_vector(images, num_images, fps, quality, audio, parameters);
    if (webm_data.empty()) {
        return -1;
    }
    if (!write_binary_file_bytes(filename, webm_data)) {
        perror("Error opening file for writing");
        return -1;
    }
    return 0;
}
#endif

std::vector<uint8_t> create_video_from_sd_images_to_vector(const std::string& output_format,
                                                           sd_image_t* images,
                                                           int num_images,
                                                           int fps,
                                                           int quality,
                                                           const sd_audio_t* audio,
                                                           const std::string& parameters) {
    std::string format = output_format;
    std::transform(format.begin(), format.end(), format.begin(),
                   [](unsigned char c) { return static_cast<char>(tolower(c)); });
    if (!format.empty() && format[0] == '.') {
        format.erase(format.begin());
    }

#ifdef SD_USE_WEBM
    if (format == "webm") {
        return create_webm_from_sd_images_to_vector(images, num_images, fps, quality, audio, parameters);
    }
#endif

#ifdef SD_USE_WEBP
    if (format == "webp") {
        auto data = create_animated_webp_from_sd_images_to_vector(images, num_images, fps, quality);
        if (!data.empty() && !embed_webp_metadata(data, parameters))
            return {};
        return data;
    }
#endif

    return create_mjpg_avi_from_sd_images_to_vector(images, num_images, fps, quality, audio, parameters);
}

int create_video_from_sd_images(const char* filename, sd_image_t* images, int num_images, int fps, int quality, const sd_audio_t* audio, const std::string& parameters) {
    std::string path                = filename ? filename : "";
    auto pos                        = path.find_last_of('.');
    std::string ext                 = pos == std::string::npos ? "" : path.substr(pos);
    std::vector<uint8_t> video_data = create_video_from_sd_images_to_vector(ext, images, num_images, fps, quality, audio, parameters);
    if (video_data.empty()) {
        return -1;
    }
    if (!write_binary_file_bytes(filename, video_data)) {
        perror("Error opening file for writing");
        return -1;
    }
    return 0;
}

bool write_wav_to_file(const std::string& path,
                       const float* interleaved_samples,
                       uint64_t sample_count,
                       uint32_t channels,
                       uint32_t sample_rate) {
    if (interleaved_samples == nullptr || sample_count == 0 || channels == 0 || sample_rate == 0) {
        return false;
    const sd_dgl_input_t inputs[] = {tensor_input("samples", tensor.get()), media_path_input(path.c_str())};
    const auto source             = "fn main(samples,path) { audio::save(path, { samples=samples, sample_rate=" +
                                    std::to_string(rate) + " }, format=\"pcm16\") }";
    return bool(run_media(source, inputs, 2));
}

static bool read_audio_result(const MediaResult& result, std::vector<float>& samples, uint32_t& rate, uint32_t& channels) {
    if (!result)
        return false;
    const auto* tensor  = sd_dgl_result_tensor(result.get(), "samples");
    int64_t sample_rate = 0;
    if (!tensor || sd_dgl_value_get_int(sd_dgl_value_field(sd_dgl_result_root(result.get()), "sample_rate"), &sample_rate) != SD_STATUS_OK)
        return false;
    const auto* first = static_cast<const float*>(sd_tensor_data(tensor));
    const auto count  = sd_tensor_byte_size(tensor) / sizeof(*first);
    if (!count)
        return false;
    samples.assign(first, first + count);
    rate     = uint32_t(sample_rate);
    channels = uint32_t(sd_tensor_dim(tensor, 0));
    return true;
}

bool load_audio_from_file(const std::string& path, std::vector<float>& samples, uint32_t& rate, uint32_t& channels) {
    const auto input = media_path_input(path.c_str());
    return read_audio_result(run_media("fn main(path) { return audio::load(path) }", &input, 1), samples, rate, channels);
}

bool load_audio_from_memory(const uint8_t* data, size_t size, std::vector<float>& samples, uint32_t& rate, uint32_t& channels) {
    const auto input = bytes_input("data", data, size);
    return read_audio_result(run_media("fn main(data) { return audio::decode(data) }", &input, 1), samples, rate, channels);
}
