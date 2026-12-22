// TOSH-PORT: text-encoder conditioning-cache surface used by sd-server.
// Upstream keeps the cache private inside dgl::models::TextEncoder; these entry
// points expose the same operations the legacy API had (json / clear / erase /
// purge) plus a one-shot option setter for the server's CLI flags.

#include "stable-diffusion.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>

#include "api.h"
#include "generation.h"

namespace {
    sd::api::GenerationContext* engine(const sd_ctx_t* ctx) {
        return ctx == nullptr ? nullptr : ctx->engine.get();
    }
}

SD_API bool sd_ctx_set_conditioning_cache(sd_ctx_t* sd_ctx, int capacity, const char* directory) {
    auto* context = engine(sd_ctx);
    if (context == nullptr) {
        return false;
    }
    return sd::api::call([&] {
               std::lock_guard<std::recursive_mutex> lock(context->mutex);
               if (capacity >= 0) {
                   context->execution.set("conditioning_cache_size", std::to_string(capacity));
               }
               if (directory != nullptr && directory[0] != '\0') {
                   context->execution.set("conditioning_cache_dir", directory);
               }
               return SD_STATUS_OK;
           }) == SD_STATUS_OK;
}

SD_API char* sd_conditioning_cache_to_json(const sd_ctx_t* sd_ctx) {
    auto* context = engine(sd_ctx);
    if (context == nullptr) {
        return nullptr;
    }
    char* out = nullptr;
    sd::api::call([&] {
        std::lock_guard<std::recursive_mutex> lock(const_cast<sd::api::GenerationContext*>(context)->mutex);
        const auto json = const_cast<sd_dgl_ctx_t&>(context->execution).conditioning_cache_json();
        out             = static_cast<char*>(std::malloc(json.size() + 1));
        if (out == nullptr) {
            throw std::bad_alloc();
        }
        std::memcpy(out, json.c_str(), json.size() + 1);
        return SD_STATUS_OK;
    });
    return out;
}

SD_API void sd_conditioning_cache_clear(sd_ctx_t* sd_ctx) {
    auto* context = engine(sd_ctx);
    if (context == nullptr) {
        return;
    }
    sd::api::call([&] {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        context->execution.conditioning_cache_clear();
        return SD_STATUS_OK;
    });
}

SD_API bool sd_conditioning_cache_erase(sd_ctx_t* sd_ctx, const char* id) {
    auto* context = engine(sd_ctx);
    if (context == nullptr || id == nullptr || id[0] == '\0') {
        return false;
    }
    bool erased = false;
    sd::api::call([&] {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        erased = context->execution.conditioning_cache_erase(id) > 0;
        return SD_STATUS_OK;
    });
    return erased;
}

SD_API int sd_conditioning_cache_purge_older_than(sd_ctx_t* sd_ctx, int64_t max_age_seconds) {
    auto* context = engine(sd_ctx);
    if (context == nullptr || max_age_seconds < 0) {
        return 0;
    }
    int removed = 0;
    sd::api::call([&] {
        std::lock_guard<std::recursive_mutex> lock(context->mutex);
        removed = context->execution.conditioning_cache_purge_older_than(max_age_seconds);
        return SD_STATUS_OK;
    });
    return removed;
}
