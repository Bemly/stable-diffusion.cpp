// Extracted from main.cpp during server refactor.

#include "async_jobs.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <thread>
#include <unordered_set>
#include <utility>

#include "common/log.h"
#include "common/media_io.h"
#include "common/resource_owners.hpp"

class JobCancellationMonitor {
    std::mutex mutex_;
    std::condition_variable cv_;
    bool done_ = false;
    std::thread thread_;

public:
    // The caller holds sd_ctx_mutex until this monitor has joined, keeping the
    // context alive and preventing cancellation from reaching another request.
    template <typename Cancel>
    JobCancellationMonitor(const AsyncGenerationJob& job, Cancel cancel)
        : thread_([this, &job, cancel = std::move(cancel)]() {
              std::unique_lock<std::mutex> lock(mutex_);
              while (!done_) {
                  if (job.cancel_requested.load()) {
                      cancel();
                  }
                  cv_.wait_for(lock, std::chrono::milliseconds(10), [this]() { return done_; });
              }
          }) {}

    JobCancellationMonitor(sd_ctx_t* ctx, const AsyncGenerationJob& job)
        : JobCancellationMonitor(job, [ctx]() {
              // Each generation pass resets the library flag, including ADetailer.
              sd_cancel_generation(ctx, SD_CANCEL_ALL);
          }) {}

    ~JobCancellationMonitor() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_ = true;
        }
        cv_.notify_one();
        thread_.join();
    }
};

static void preview_callback(int step, int frame_count, sd_image_t* frames, bool is_noisy, void* data) {
    (void)is_noisy;
    if (frame_count <= 0 || frames == nullptr || frames[0].data == nullptr) {
        return;
    }

    AsyncGenerationJob* job      = static_cast<AsyncGenerationJob*>(data);
    const sd_image_t& frame      = frames[0];
    const sd_preview_info_t info = sd_get_preview_info();

    auto image_bytes = encode_image_to_vector(EncodedImageFormat::PNG,
                                              frame.data,
                                              frame.width,
                                              frame.height,
                                              frame.channel,
                                              "",
                                              80);
    if (image_bytes.empty()) {
        return;
    }

    std::string b64 = base64_encode(image_bytes);
    std::lock_guard<std::mutex> lock(job->preview_mutex);
    job->preview_b64         = std::move(b64);
    job->preview_step        = step < 0 ? -step : step;
    job->preview_pass        = info.sample_pass;
    job->preview_total_steps = info.total_steps;
}

static void clear_preview_callback() {
    sd_set_preview_callback(nullptr, PREVIEW_NONE, 1, false, false, nullptr);
}

static void set_preview_callback(AsyncGenerationJob& job) {
    preview_t mode = str_to_preview(job.kind == AsyncJobKind::ImgGen
                                        ? job.img_gen.preview_mode.c_str()
                                        : job.vid_gen.preview_mode.c_str());
    if (mode == PREVIEW_COUNT || mode == PREVIEW_NONE) {
        return;
    }
    int interval = job.kind == AsyncJobKind::ImgGen
                       ? job.img_gen.preview_interval
                       : job.vid_gen.preview_interval;
    if (interval <= 0) {
        interval = 1;
    }
    sd_set_preview_callback(preview_callback, mode, interval, true, false, &job);
}

static void update_job_progress(AsyncGenerationJob& job, const char* stage, const char* detail = "", int sample_pass = -1, int64_t completed = 0, int64_t total = 0, const char* unit = "") {
    std::lock_guard<std::mutex> lock(job.progress_mutex);
    auto& progress = job.progress;
    if (sample_pass < 0) {
        sample_pass = progress.sample_pass;
    }
    if (progress.stage != stage || progress.detail != detail || progress.sample_pass != sample_pass) {
        progress.stage_started = std::chrono::steady_clock::now();
    }
    progress.stage       = stage;
    progress.detail      = detail;
    progress.sample_pass = sample_pass;
    progress.completed   = completed;
    progress.total       = total;
    progress.unit        = unit;
}

// Reports download progress with a smoothed transfer rate. Reused checkpoint bytes count as
// completed but not as transferred, so they do not inflate the rate.
static std::function<void(const sd::download::Progress&)> download_progress(AsyncGenerationJob& job) {
    struct Sample {
        std::chrono::steady_clock::time_point at{};
        uint64_t transferred = 0;
        double rate          = 0;
        // Retries and checkpoints report without new bytes; only new bytes keep the rate fresh.
        std::chrono::steady_clock::time_point received{};
        uint64_t latest = 0;
    };
    return [&job, sample = Sample{}](const sd::download::Progress& progress) mutable {
        const auto now = std::chrono::steady_clock::now();
        if (sample.at == std::chrono::steady_clock::time_point{} || progress.transferred < sample.transferred) {
            sample = {now, progress.transferred, 0, now, progress.transferred};
        } else if (const auto seconds = std::chrono::duration<double>(now - sample.at).count(); seconds >= 0.5) {
            const double current = double(progress.transferred - sample.transferred) / seconds;
            sample.rate          = sample.rate > 0 ? sample.rate * 0.7 + current * 0.3 : current;
            sample.at            = now;
            sample.transferred   = progress.transferred;
        }
        if (progress.transferred > sample.latest) {
            sample.latest   = progress.transferred;
            sample.received = now;
        }
        update_job_progress(job, "downloading", progress.detail.c_str(), 0, progress.completed, progress.total, "bytes");
        std::lock_guard<std::mutex> lock(job.progress_mutex);
        job.progress.rate         = sample.rate;
        job.progress.rate_updated = sample.received;
    };
}

static void finish_job_progress(AsyncGenerationJob& job) {
    std::lock_guard<std::mutex> lock(job.progress_mutex);
    job.progress.finished = std::chrono::steady_clock::now();
}

class JobCallbacksGuard {
    sd_ctx_t* ctx_;
    AsyncGenerationJob& job_;
    ServerRuntime& runtime_;
    bool detailing_ = false;
    std::string cache_stage_;
    std::string cache_detail_;

    static void progress_callback(const sd_generation_progress_t* progress, void* data) {
        auto& guard = *static_cast<JobCallbacksGuard*>(data);
        if (guard.cache_stage_ != progress->stage || guard.cache_detail_ != progress->detail) {
            guard.cache_stage_ = progress->stage;
            guard.cache_detail_ = progress->detail;
            guard.runtime_.update_conditioning_snapshot(guard.ctx_);
        }
        update_job_progress(guard.job_, guard.detailing_ ? "adetailer" : progress->stage,
                            guard.detailing_ ? progress->stage : progress->detail,
                            progress->sample_pass, progress->completed, progress->total, progress->unit);
    }
}

class JobProgressGuard {
    sd_ctx_t* ctx_;
    sd_status_t status_;

public:
    JobCallbacksGuard(sd_ctx_t* ctx, AsyncGenerationJob& job, ServerRuntime& runtime)
        : ctx_(ctx), job_(job), runtime_(runtime) {
        runtime_.update_conditioning_snapshot(ctx_);
        clear_preview_callback();
        set_preview_callback(job);
        sd_set_generation_progress_callback(ctx_, progress_callback, this);
    }

    ~JobProgressGuard() {
        if (status_ == SD_STATUS_OK && sd_ctx_set_progress_callback(ctx_, nullptr, nullptr, nullptr) != SD_STATUS_OK)
            LOG_WARN("could not clear job progress callback: %s", sd_get_last_error());
    }

    void begin_detailing() {
        clear_preview_callback();
        detailing_ = true;
        update_job_progress(job_, "adetailer");
    }

    JobCallbacksGuard(const JobCallbacksGuard&)            = delete;
    JobCallbacksGuard& operator=(const JobCallbacksGuard&) = delete;
};

const char* async_job_kind_name(AsyncJobKind kind) {
    switch (kind) {
        case AsyncJobKind::ImgGen:
            return "img_gen";
        case AsyncJobKind::VidGen:
            return "vid_gen";
        default:
            return "img_gen";
    }
}

const char* async_job_status_name(AsyncJobStatus status) {
    switch (status) {
        case AsyncJobStatus::Queued:
            return "queued";
        case AsyncJobStatus::Generating:
            return "generating";
        case AsyncJobStatus::Completed:
            return "completed";
        case AsyncJobStatus::Failed:
            return "failed";
        case AsyncJobStatus::Cancelled:
            return "cancelled";
        default:
            return "failed";
    }
}

void purge_expired_jobs(AsyncJobManager& manager) {
    const int64_t now = unix_timestamp_now_ms();

    for (auto it = manager.expired_jobs.begin(); it != manager.expired_jobs.end();) {
        if (it->second <= now) {
            it = manager.expired_jobs.erase(it);
        } else {
            ++it;
        }
    }

    for (auto it = manager.jobs.begin(); it != manager.jobs.end();) {
        const auto& job = it->second;
        if (job->completed_at == 0) {
            ++it;
            continue;
        }

        int64_t ttl_seconds = job->status == AsyncJobStatus::Completed
                                  ? manager.completed_ttl_seconds
                                  : manager.failed_ttl_seconds;
        if (now - job->completed_at >= ttl_seconds * 1000) {
            manager.expired_jobs[job->id] = now + std::max<int64_t>(ttl_seconds, 60) * 1000;
            it                            = manager.jobs.erase(it);
        } else {
            ++it;
        }
    }
}

size_t count_pending_jobs(const AsyncJobManager& manager) {
    size_t pending = 0;
    for (const auto& entry : manager.jobs) {
        if (entry.second->status == AsyncJobStatus::Queued ||
            entry.second->status == AsyncJobStatus::Generating) {
            ++pending;
        }
    }
    return pending;
}

std::string make_async_job_id(AsyncJobManager& manager) {
    std::ostringstream oss;
    oss << "job_" << std::hex << unix_timestamp_now_ms() << "_" << std::setw(8)
        << std::setfill('0') << manager.next_id++;
    return oss.str();
}

bool cancel_queued_job(AsyncJobManager& manager, AsyncGenerationJob& job) {
    auto& queue  = job.kind == AsyncJobKind::DglDownload ? manager.download_queue : manager.queue;
    auto new_end = std::remove(queue.begin(), queue.end(), job.id);
    if (new_end == queue.end()) {
        return false;
    }

    manager.queue.erase(new_end, manager.queue.end());
    job.cancel_requested.store(true);
    job.status       = AsyncJobStatus::Cancelled;
    job.completed_at = unix_timestamp_now_ms();
    job.result_images_b64.clear();
    job.result_generation_info = nullptr;
    job.result_media_b64.clear();
    job.result_media_mime_type.clear();
    job.result_frame_count = 0;
    job.result_fps         = 0;
    job.error_code         = "cancelled";
    job.error_message      = "job cancelled by client";
    finish_job_progress(job);
    return true;
}

json make_async_job_json(const AsyncJobManager& manager, const AsyncGenerationJob& job) {
    json result;
    result["id"]               = job.id;
    result["kind"]             = async_job_kind_name(job.kind);
    result["status"]           = async_job_status_name(job.status);
    result["cancel_requested"] = job.cancel_requested.load();
    result["created"]          = job.created_at;
    result["started"]          = job.started_at == 0 ? json(nullptr) : json(job.started_at);
    result["completed"]        = job.completed_at == 0 ? json(nullptr) : json(job.completed_at);
    result["queue_position"]   = 0;

    {
        std::lock_guard<std::mutex> lock(job.progress_mutex);
        const auto& progress = job.progress;
        const auto end       = progress.finished == std::chrono::steady_clock::time_point{}
                                   ? std::chrono::steady_clock::now()
                                   : progress.finished;
        result["progress"]   = {
            {"stage", progress.stage},
            {"detail", progress.detail},
            {"pass", progress.sample_pass},
            {"completed", progress.total > 0 || progress.unit == "bytes" ? json(progress.completed) : json(nullptr)},
            {"total", progress.total > 0 ? json(progress.total) : json(nullptr)},
            {"unit", progress.unit.empty() ? json(nullptr) : json(progress.unit)},
            {"rate", progress.unit == "bytes" && progress.rate > 0 && job.completed_at == 0 &&
                             std::chrono::steady_clock::now() - progress.rate_updated < std::chrono::seconds(3)
                         ? json(progress.rate)
                         : json(nullptr)},
            {"stage_elapsed_ms", std::chrono::duration_cast<std::chrono::milliseconds>(end - progress.stage_started).count()},
            {"elapsed_ms", job.started_at == 0 ? 0 : std::max<int64_t>(0, (job.completed_at == 0 ? unix_timestamp_now_ms() : job.completed_at) - job.started_at)},
        };
    }

    if (job.status == AsyncJobStatus::Queued) {
        size_t position = 1;
        const auto& queue = job.kind == AsyncJobKind::DglDownload ? manager.download_queue : manager.queue;
        for (const auto& queued_id : queue) {
            if (queued_id == job.id) {
                result["queue_position"] = position;
                break;
            }
            ++position;
        }
    }

    if (job.status == AsyncJobStatus::Completed) {
        if (job.kind == AsyncJobKind::VidGen) {
            result["result"] = {
                {"output_format", job.vid_gen.output_format},
                {"mime_type", job.result_media_mime_type},
                {"fps", job.result_fps},
                {"frame_count", job.result_frame_count},
                {"b64_json", job.result_media_b64},
                {"generation_info", job.result_generation_info},
            };
        } else {
            json images = json::array();
            for (size_t i = 0; i < job.result_images_b64.size(); ++i) {
                images.push_back({{"index", i}, {"b64_json", job.result_images_b64[i]}, {"generation_info", job.result_generation_info.at(i)}});
            }
            result["result"] = {
                {"output_format", job.img_gen.output_format},
                {"images", images},
            };
        }
        result["error"] = nullptr;
    } else if (job.status == AsyncJobStatus::Failed ||
               job.status == AsyncJobStatus::Cancelled) {
        result["result"] = nullptr;
        result["error"]  = {
            {"code",
             job.error_code.empty()
                 ? (job.status == AsyncJobStatus::Cancelled ? "cancelled" : "generation_failed")
                 : job.error_code},
            {"message", job.error_message},
        };
    } else {
        result["result"] = nullptr;
        result["error"]  = nullptr;
    }

    if (job.status == AsyncJobStatus::Generating) {
        std::lock_guard<std::mutex> lock(job.preview_mutex);
        if (!job.preview_b64.empty()) {
            result["preview"] = {
                {"pass", job.preview_pass},
                {"step", job.preview_step},
                {"total_steps", job.preview_total_steps},
                {"b64_json", job.preview_b64},
            };
        }
    }

    return result;
}

bool execute_img_gen_job(ServerRuntime& runtime,
                         AsyncGenerationJob& job,
                         std::vector<std::string>& output_images,
                         json& output_info,
                         std::string& error_message) {
    output_info                = json::array();
    sd_img_gen_params_t params = job.img_gen.to_sd_img_gen_params_t();

    SDImageVec results;

    {
        std::lock_guard<std::mutex> lock(*runtime.sd_ctx_mutex);
        if (job.cancel_requested.load()) {
            return false;
        }
        JobProgressGuard progress(runtime.sd_ctx, job);
        if (progress.status() != SD_STATUS_OK) {
            error_message = sd_get_last_error();
            return false;
        }
        JobCancellationMonitor cancellation(runtime.sd_ctx, job);
        JobCallbacksGuard callbacks(runtime.sd_ctx, job, runtime);
        PromptImageCallbackGuard prompt_images(runtime.sd_ctx, job.img_gen.gen_params);
        sd_image_generation_result_t* generated = nullptr;
        generate_image(runtime.sd_ctx, &params, &generated);
        results.adopt(generated, runtime.ctx_params->lora_model_dir);
        if (job.cancel_requested.load()) {
            return false;
        }
        if (!results.empty() && job.img_gen.adetailer_enabled && !runtime.default_gen_params->ad_model_path.empty()) {
            callbacks.begin_detailing();
            if (!apply_server_adetailer(runtime, job.img_gen, params, results)) {
                error_message = "ADetailer failed";
                return false;
            }
        }
    }

    const int num_results = results.count();
    if (job.cancel_requested.load() || num_results <= 0) {
        std::lock_guard<std::mutex> lock(job.progress_mutex);
        error_message = job.progress.stage == "error" && job.progress.detail == "INVALID_MOSS_TEXT_ENCODING"
                            ? job.progress.detail
                            : "generate_image returned no results";
        return false;
    }

    EncodedImageFormat encoded_format = EncodedImageFormat::PNG;
    if (job.img_gen.output_format == "jpeg") {
        encoded_format = EncodedImageFormat::JPEG;
    } else if (job.img_gen.output_format == "webp") {
        encoded_format = EncodedImageFormat::WEBP;
    }

    update_job_progress(job, "encoding", "image", -1, 0, num_results, "images");
    for (int i = 0; i < num_results; ++i) {
        if (results[i].data == nullptr) {
            continue;
        }

        const std::string metadata = job.img_gen.gen_params.embed_image_metadata
                                         ? results.generation_info(i)
                                         : "";
        auto image_bytes           = encode_image_to_vector(encoded_format,
                                                            results[i].data,
                                                            results[i].width,
                                                            results[i].height,
                                                            results[i].channel,
                                                            metadata,
                                                            job.img_gen.output_compression);
        if (image_bytes.empty()) {
            continue;
        }
        output_images.push_back(base64_encode(image_bytes));
        output_info.push_back(json::parse(results.generation_info(i)));
        update_job_progress(job, "encoding", "image", -1, i + 1, num_results, "images");
    }

    if (output_images.empty()) {
        error_message = "generate_image returned empty encoded outputs";
        return false;
    }

    return true;
}

bool execute_vid_gen_job(ServerRuntime& runtime,
                         AsyncGenerationJob& job,
                         std::string& output_media_b64,
                         std::string& output_media_mime_type,
                         int& output_frame_count,
                         int& output_fps,
                         json& output_info,
                         std::string& error_message) {
    sd_vid_gen_params_t params = job.vid_gen.to_sd_vid_gen_params_t();
    std::string str_params;

    SDImageVec results;
    int num_results             = 0;
    sd_audio_t* generated_audio = nullptr;

    {
        std::lock_guard<std::mutex> lock(*runtime.sd_ctx_mutex);
        if (job.cancel_requested.load()) {
            return false;
        }
        JobCancellationMonitor cancellation(runtime.sd_ctx, job);
        JobCallbacksGuard callbacks(runtime.sd_ctx, job, runtime);
        PromptImageCallbackGuard prompt_images(runtime.sd_ctx, job.vid_gen.gen_params);
        sd_video_generation_result_t* generated = nullptr;
        if (generate_video(runtime.sd_ctx, &params, &generated)) {
            output_fps       = generated->fps;
            generated_audio  = generated->audio;
            generated->audio = nullptr;
            results.adopt_video(generated, runtime.ctx_params->lora_model_dir);
            output_info = json::parse(results.generation_info(0));
            if (job.vid_gen.gen_params.embed_image_metadata)
                str_params = results.generation_info(0);
        }
    }

    num_results = results.count();
    if (job.cancel_requested.load() || num_results <= 0) {
        free_sd_audio(generated_audio);
        error_message = "generate_video returned no results";
        return false;
    }

    update_job_progress(job, "encoding", "video");
    std::vector<uint8_t> video_bytes = create_video_from_sd_images_to_vector(job.vid_gen.output_format,
                                                                             results.data(),
                                                                             num_results,
                                                                             output_fps,
                                                                             job.vid_gen.output_compression,
                                                                             generated_audio,
                                                                             str_params,
                                                                             &output_media_mime_type,
                                                                             results.video_frames());
    free_sd_audio(generated_audio);
    if (video_bytes.empty()) {
        const auto* detail = sd_dgl_error();
        error_message      = detail && *detail ? detail : "failed to encode generated video container";
        return false;
    }

    output_media_b64       = base64_encode(video_bytes);
    output_frame_count     = num_results;
    return true;
}

void async_job_worker(ServerRuntime& runtime) {
    AsyncJobManager& manager = *runtime.async_job_manager;

    while (true) {
        std::shared_ptr<AsyncGenerationJob> job;
        {
            std::unique_lock<std::mutex> lock(manager.mutex);
            manager.cv.wait(lock, [&]() { return manager.stop || !manager.queue.empty(); });

            if (manager.stop && manager.queue.empty()) {
                break;
            }

            purge_expired_jobs(manager);
            if (manager.queue.empty()) {
                continue;
            }

            const std::string job_id = manager.queue.front();
            manager.queue.pop_front();

            auto it = manager.jobs.find(job_id);
            if (it == manager.jobs.end()) {
                continue;
            }

            job             = it->second;
            job->status     = AsyncJobStatus::Generating;
            job->started_at = unix_timestamp_now_ms();
            update_job_progress(*job, "waiting");
        }

        std::vector<std::string> output_images;
        json output_info;
        std::string output_media_b64;
        std::string output_media_mime_type;
        int output_frame_count = 0;
        int output_fps         = 0;
        std::string error_message;
        const char* error_code = "generation_failed";
        bool ok = false;

        if (job->kind == AsyncJobKind::ImgGen) {
            ok = execute_img_gen_job(runtime, *job, output_images, output_info, error_message);
        } else if (job->kind == AsyncJobKind::VidGen) {
            ok = execute_vid_gen_job(runtime,
                                     *job,
                                     output_media_b64,
                                     output_media_mime_type,
                                     output_frame_count,
                                     output_fps,
                                     output_info,
                                     error_message);
        } else {
            error_message = "unsupported job kind";
        }

        {
            std::lock_guard<std::mutex> lock(manager.mutex);
            auto it = manager.jobs.find(job->id);
            if (it == manager.jobs.end()) {
                continue;
            }

            job->completed_at = unix_timestamp_now_ms();
            job->download_reservation.release();
            finish_job_progress(*job);
            if (job->cancel_requested.load()) {
                job->status        = AsyncJobStatus::Cancelled;
                job->error_code    = "cancelled";
                job->error_message = "job cancelled by client";
            } else if (ok) {
                job->status                 = AsyncJobStatus::Completed;
                job->result_images_b64      = std::move(output_images);
                job->result_generation_info = std::move(output_info);
                job->result_media_b64       = std::move(output_media_b64);
                job->result_media_mime_type = std::move(output_media_mime_type);
                job->result_frame_count     = output_frame_count;
                job->result_fps             = output_fps;
                job->error_code.clear();
                job->error_message.clear();
            } else {
                job->status        = AsyncJobStatus::Failed;
                job->error_code    = error_code;
                job->error_message = error_message.empty() ? "unknown generation error" : error_message;
                job->result_images_b64.clear();
                job->result_generation_info = nullptr;
                job->result_media_b64.clear();
                job->result_media_mime_type.clear();
                job->result_frame_count = 0;
                job->result_fps         = 0;
            }

            purge_expired_jobs(manager);
        }
    }
}

static bool execute_download_job(ServerRuntime& runtime, AsyncGenerationJob& job, std::string& error_message) {
    try {
        sd::download::Events events;
        events.cancelled = [&job] { return job.cancel_requested.load(); };
        events.log       = [](const std::string& message) { LOG_INFO("%s", message.c_str()); };
        events.progress  = download_progress(job);
        update_job_progress(job, "downloading", "", 0, 0, 0, "bytes");
        const bool prepared = runtime.models->dgl_model_sources->prepare(job.dgl_source, events, job.download_paths);
        refresh_catalog_after_download(runtime);
        return prepared;
    } catch (const std::exception& error) {
        refresh_catalog_after_download(runtime);
        error_message = error.what();
        return false;
    }
}

void download_job_worker(ServerRuntime& runtime) {
    AsyncJobManager& manager = *runtime.async_job_manager;
    while (true) {
        std::shared_ptr<AsyncGenerationJob> job;
        {
            std::unique_lock<std::mutex> lock(manager.mutex);
            manager.download_cv.wait(lock, [&] { return manager.stop || !manager.download_queue.empty(); });
            if (manager.stop)
                break;
            const auto job_id = manager.download_queue.front();
            manager.download_queue.pop_front();
            auto it = manager.jobs.find(job_id);
            if (it == manager.jobs.end())
                continue;
            job             = it->second;
            job->status     = AsyncJobStatus::Generating;
            job->started_at = unix_timestamp_now_ms();
        }

        std::string error_message;
        const bool ok = execute_download_job(runtime, *job, error_message);

        std::lock_guard<std::mutex> lock(manager.mutex);
        job->dgl_source.clear();
        job->download_reservation.release();
        job->completed_at = unix_timestamp_now_ms();
        finish_job_progress(*job);
        if (job->cancel_requested.load()) {
            job->status        = AsyncJobStatus::Cancelled;
            job->error_code    = "cancelled";
            job->error_message = "job cancelled by client";
        } else if (ok) {
            job->status = AsyncJobStatus::Completed;
        } else {
            job->status        = AsyncJobStatus::Failed;
            job->error_code    = "download_failed";
            job->error_message = error_message.empty() ? "download failed" : error_message;
        }
        purge_expired_jobs(manager);
    }
}
