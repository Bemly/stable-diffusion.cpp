#ifndef __EXAMPLE_RESOURCE_OWNERS_H__
#define __EXAMPLE_RESOURCE_OWNERS_H__

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "generation_metadata.h"
#include "stable-diffusion.h"

struct SDImage {
    uint32_t width;
    uint32_t height;
    uint32_t channel;
    uint8_t* data;
    sd_tensor_t* storage = nullptr;
};

struct SDAudio {
    uint32_t sample_rate;
    uint32_t channels;
    uint64_t sample_count;
    float* data;
    sd_tensor_t* storage = nullptr;
};

struct SDReferenceVideo {
    SDImage* frames;
    int frame_count;
    int fps;
    SDAudio audio;
};

struct SDTensorDeleter {
    void operator()(sd_tensor_t* tensor) const { sd_tensor_free(tensor); }
};
using SDTensorPtr = std::unique_ptr<sd_tensor_t, SDTensorDeleter>;

static inline SDImage tensor_image_view(const sd_tensor_t* tensor) {
    if (!tensor)
        return {};
    return {uint32_t(sd_tensor_dim(tensor, 1)), uint32_t(sd_tensor_dim(tensor, 2)), uint32_t(sd_tensor_dim(tensor, 0)),
            const_cast<uint8_t*>(static_cast<const uint8_t*>(sd_tensor_data(tensor)))};
}

static inline void sd_image_free(SDImage* image) {
    if (!image)
        return;
    if (image->storage)
        sd_tensor_free(image->storage);
    else
        free(image->data);
    *image = {};
}

static inline void free_sd_audio(SDAudio* audio) {
    if (!audio)
        return;
    if (audio->storage)
        sd_tensor_free(audio->storage);
    else
        free(audio->data);
    free(audio);
}

static inline SDTensorPtr image_tensor(const SDImage& image) {
    if (!image.data)
        return {};
    if (image.storage && sd_tensor_data(image.storage) == image.data &&
        sd_tensor_dim(image.storage, 0) == image.channel && sd_tensor_dim(image.storage, 1) == image.width && sd_tensor_dim(image.storage, 2) == image.height)
        return SDTensorPtr(sd_tensor_retain(image.storage));
    const int64_t shape[] = {image.channel, image.width, image.height};
    return SDTensorPtr(sd_tensor_create(SD_TENSOR_U8, 3, shape, image.data, size_t(image.width) * image.height * image.channel));
}

static inline SDTensorPtr audio_tensor(const SDAudio& audio) {
    if (!audio.data)
        return {};
    if (audio.storage)
        return SDTensorPtr(sd_tensor_retain(audio.storage));
    const int64_t shape[] = {audio.channels, static_cast<int64_t>(audio.sample_count)};
    return SDTensorPtr(sd_tensor_create(SD_TENSOR_F32, 2, shape, audio.data, size_t(audio.sample_count) * audio.channels * sizeof(float)));
}

static inline SDTensorPtr frames_tensor(const SDImage* frames, size_t count) {
    if (!frames || !count)
        return {};
    const auto& first        = frames[0];
    const size_t frame_bytes = size_t(first.width) * first.height * first.channel;
    if (!frame_bytes || count > SIZE_MAX / frame_bytes) {
        LOG_ERROR("invalid video frame storage size");
        return {};
    }
    std::vector<const void*> pixels;
    pixels.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (!frames[i].data || frames[i].width != first.width || frames[i].height != first.height || frames[i].channel != first.channel) {
            LOG_ERROR("video frames must have matching dimensions and channels");
            return {};
        }
        pixels.push_back(frames[i].data);
    }
    const int64_t shape[] = {first.channel, first.width, first.height, static_cast<int64_t>(count)};
    return SDTensorPtr(sd_tensor_create_from_chunks(SD_TENSOR_U8, 4, shape, pixels.data(), pixels.size(), frame_bytes));
}

static inline SDAudio* retain_result_audio(const sd_result_t* result) {
    const auto* audio = sd_result_get_audio(result);
    if (!audio)
        return nullptr;
    auto* view = static_cast<SDAudio*>(malloc(sizeof(SDAudio)));
    if (!view)
        return nullptr;
    *view = {audio->sample_rate, uint32_t(sd_tensor_dim(audio->data, 0)), uint64_t(sd_tensor_dim(audio->data, 1)),
             const_cast<float*>(static_cast<const float*>(sd_tensor_data(audio->data))), sd_tensor_retain(audio->data)};
    return view;
}

struct FreeDeleter {
    void operator()(void* ptr) const {
        free(ptr);
    }
};

struct FileCloser {
    void operator()(FILE* file) const {
        if (file != nullptr) {
            fclose(file);
        }
    }
};

struct SDCtxDeleter {
    void operator()(sd_ctx_t* ctx) const {
        if (ctx != nullptr) {
            free_sd_ctx(ctx);
        }
    }
};

struct UpscalerCtxDeleter {
    void operator()(upscaler_ctx_t* ctx) const {
        if (ctx != nullptr) {
            free_upscaler_ctx(ctx);
        }
    }
};

struct ADetailerCtxDeleter {
    void operator()(adetailer_ctx_t* ctx) const {
        if (ctx != nullptr) {
            free_adetailer_ctx(ctx);
        }
    }
};

static inline sd_ctx_t* create_sd_context(const SDOptPtr& opt) {
    sd_ctx_t* ctx = nullptr;
    if (opt)
        sd_ctx_create(opt.get(), &ctx);
    return ctx;
}

static inline bool generate_sd_image(sd_ctx_t* ctx, const SDOptPtr& opt, sd_result_t** result) {
    if (result)
        *result = nullptr;
    return opt && sd_generate_image(ctx, opt.get(), result) == SD_STATUS_OK;
}

static inline bool generate_sd_video(sd_ctx_t* ctx, const SDOptPtr& opt, sd_result_t** result) {
    if (result)
        *result = nullptr;
    return opt && sd_generate_video(ctx, opt.get(), result) == SD_STATUS_OK;
}

static inline sd_upscaler_t* create_sd_upscaler(const char* path, std::optional<bool> direct, std::optional<int> threads, std::optional<int> tile, const char* backend, const char* params_backend, const std::optional<std::string>& linear_type) {
    SDOptPtr opt(sd_upscaler_opt_create());
    if (!opt || sd_opt_set_string(opt.get(), "model_path", path) != SD_STATUS_OK ||
        (direct && sd_opt_set_bool(opt.get(), "conv_direct", *direct) != SD_STATUS_OK) ||
        (tile && sd_opt_set_int(opt.get(), "tile_size", *tile) != SD_STATUS_OK) ||
        (threads && sd_opt_set_int(opt.get(), "n_threads", *threads) != SD_STATUS_OK) ||
        (backend && sd_opt_set_string(opt.get(), "backend", backend) != SD_STATUS_OK) ||
        (params_backend && sd_opt_set_string(opt.get(), "params_backend", params_backend) != SD_STATUS_OK) ||
        (linear_type && sd_opt_set_string(opt.get(), "linear_type", linear_type->c_str()) != SD_STATUS_OK))
        return nullptr;
    sd_upscaler_t* result = nullptr;
    sd_upscaler_create(opt.get(), &result);
    return result;
}

static inline bool upscale_sd_image(sd_upscaler_t* ctx, SDImage image, sd_result_t** result, int repeats = 1) {
    if (result)
        *result = nullptr;
    SDOptPtr opt(sd_upscale_opt_create());
    auto tensor = image_tensor(image);
    return opt && tensor && sd_opt_set_tensor(opt.get(), "image", tensor.get()) == SD_STATUS_OK &&
           sd_opt_set_int(opt.get(), "repeats", repeats) == SD_STATUS_OK && sd_upscale(ctx, opt.get(), result) == SD_STATUS_OK;
}

static inline SDImage take_result_image(sd_result_t* result, size_t index) {
    const auto* tensor = sd_result_get_image(result, index);
    auto image         = tensor_image_view(tensor);
    image.storage      = sd_tensor_retain(tensor);
    return image;
}

class SDImageOwner {
private:
    static sd_image_t copy_image(const sd_image_t& image) {
        if (image.data == nullptr) {
            return {image.width, image.height, image.channel, nullptr};
        }

        const size_t byte_count = static_cast<size_t>(image.width) * image.height * image.channel;
        uint8_t* raw_copy       = static_cast<uint8_t*>(malloc(byte_count));
        if (raw_copy == nullptr) {
            return {0, 0, 0, nullptr};
        }

        std::memcpy(raw_copy, image.data, byte_count);
        return {image.width, image.height, image.channel, raw_copy};
    }

    sd_image_t image_ = {0, 0, 0, nullptr};

public:
    SDImageOwner() = default;
    explicit SDImageOwner(sd_image_t image)
        : image_(image) {
    }

    SDImageOwner(const SDImageOwner& other)
        : image_(copy_image(other.image_)) {
    }

    SDImageOwner& operator=(const SDImageOwner& other) {
        if (this != &other) {
            reset(copy_image(other.image_));
        }
        return *this;
    }

    SDImageOwner(SDImageOwner&& other) noexcept
        : image_(other.release()) {
    }

    SDImageOwner& operator=(SDImageOwner&& other) noexcept {
        if (this != &other) {
            reset();
            image_ = other.release();
        }
        return *this;
    }

    ~SDImageOwner() {
        reset();
    }

    sd_image_t* put() {
        if (image_.data != nullptr) {
            free(image_.data);
            image_.data = nullptr;
        }
        image_.width   = 0;
        image_.height  = 0;
        image_.channel = 0;
        return &image_;
    }

    sd_image_t& get() {
        return image_;
    }

    const sd_image_t& get() const {
        return image_;
    }

    sd_image_t release() {
        sd_image_t image = image_;
        image_           = {0, 0, 0, nullptr};
        return image;
    }

    void reset(sd_image_t image = {0, 0, 0, nullptr}) {
        if (image_.data != nullptr) {
            free(image_.data);
        }
        image_ = image;
    }
};

class SDAudioOwner {
private:
    uint32_t sample_rate_ = 0;
    uint32_t channels_    = 0;
    std::vector<float> samples_;

public:
    SDAudioOwner() = default;

    void reset(std::vector<float> samples = {}, uint32_t sample_rate = 0, uint32_t channels = 0) {
        samples_     = std::move(samples);
        sample_rate_ = sample_rate;
        channels_    = channels;
    }

    bool empty() const {
        return samples_.empty();
    }

    sd_audio_t get() {
        return {sample_rate_,
                channels_,
                channels_ == 0 ? 0 : static_cast<uint64_t>(samples_.size() / channels_),
                samples_.empty() ? nullptr : samples_.data()};
    }

    const std::vector<float>& samples() const {
        return samples_;
    }
};

class SDImageVec {
private:
    std::vector<sd_image_t> images_;
    std::vector<std::string> generation_infos_;
    SDResultPtr video_result_;

public:
    SDImageVec() = default;

    SDImageVec(const SDImageVec&)            = delete;
    SDImageVec& operator=(const SDImageVec&) = delete;

    SDImageVec(SDImageVec&& other) noexcept
        : images_(std::move(other.images_)), generation_infos_(std::move(other.generation_infos_)), video_result_(std::move(other.video_result_)) {
    }

    SDImageVec& operator=(SDImageVec&& other) noexcept {
        if (this != &other) {
            clear();
            images_           = std::move(other.images_);
            generation_infos_ = std::move(other.generation_infos_);
            video_result_     = std::move(other.video_result_);
        }
        return *this;
    }

    ~SDImageVec() {
        clear();
    }

    void push_back(sd_image_t image) {
        images_.push_back(image);
    }

    void push_back(SDImageOwner&& image) {
        images_.push_back(image.release());
    }

    void reserve(size_t count) {
        images_.reserve(count);
    }

    const std::string& generation_info(size_t index) const {
        static const std::string empty;
        return index < generation_infos_.size() ? generation_infos_[index] : empty;
    }

    void append_generation_info(size_t index, const std::string& info, const std::string& lora_model_dir = {}) {
        generation_infos_.resize(images_.size());
        generation_infos_.at(index) = merge_generation_info(generation_infos_.at(index), generation_info_with_relative_lora_paths(info, lora_model_dir));
    }

    void adopt(sd_image_generation_result_t* result, const std::string& lora_model_dir = {}) {
        clear();
        if (!result)
            return;
        for (int i = 0; i < result->count; ++i) {
            images_.push_back(result->items[i].image);
            result->items[i].image = {};
            generation_infos_.push_back(generation_info_with_relative_lora_paths(result->items[i].generation_info, lora_model_dir));
        }
        free_sd_image_generation_result(result);
    }

    void adopt_video(sd_result_t* result) {
        if (!result) {
            clear();
            return;
        }
        clear();
        video_result_.reset(result);
        const size_t count = sd_result_get_image_count(result);
        images_.reserve(count);
        for (size_t i = 0; i < count; ++i)
            images_.push_back(take_result_image(result, i));
        const auto* source = count ? sd_result_get_generation_info(result, 0) : nullptr;
        generation_infos_.resize(count, source ? source : "");
    }

    const sd_tensor_t* video_frames() const {
        if (!video_result_)
            return nullptr;
        const auto* video = sd_result_get_video(video_result_.get());
        return video ? video->data : nullptr;
    }

    void release_video_result() {
        video_result_.reset();
    }

    void adopt(sd_image_t* images, int count) {
        clear();
        if (images == nullptr || count <= 0) {
            free(images);
            return;
        }

        images_.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            images_.push_back(images[i]);
        }
        free(images);
    }

    size_t size() const {
        return images_.size();
    }

    bool empty() const {
        return images_.empty();
    }

    int count() const {
        return static_cast<int>(images_.size());
    }

    explicit operator bool() const {
        return !images_.empty();
    }

    sd_image_t* data() {
        return images_.data();
    }

    const sd_image_t* data() const {
        return images_.data();
    }

    sd_image_t& operator[](size_t index) {
        return images_[index];
    }

    const sd_image_t& operator[](size_t index) const {
        return images_[index];
    }

    std::vector<sd_image_t>& raw() {
        return images_;
    }

    const std::vector<sd_image_t>& raw() const {
        return images_;
    }

    void clear() {
        for (sd_image_t& image : images_) {
            free(image.data);
            image.data = nullptr;
        }
        images_.clear();
        generation_infos_.clear();
        video_result_.reset();
    }
};

#endif  // __EXAMPLE_RESOURCE_OWNERS_H__
