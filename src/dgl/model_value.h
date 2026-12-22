#ifndef __SD_DGL_MODEL_VALUE_H__
#define __SD_DGL_MODEL_VALUE_H__

#include "value.h"

namespace sd::dgl {
    struct Context;

    models::Model& model_from_value(const Value& value);
    void set_conditioning_cache_size(const Value& value, size_t capacity);
    // TOSH-PORT: conditioning-cache inspection/persistence for sd-server.
    void configure_conditioning_cache(const Value& value, const std::string& directory,
                                      const std::pair<std::string, std::string>& identity);
    std::string conditioning_cache_json(const Value& value);
    int conditioning_cache_erase(const Value& value, const std::string& id);
    int conditioning_cache_purge_older_than(const Value& value, int64_t max_age_seconds);
    void conditioning_cache_clear(const Value& value);
    Value build_model_variant(Context& context, const Value& base, const std::shared_ptr<const models::LoraConfig>& loras);
    Value bind_model_variant(const Value& base, Value variant);
    Value with_animatediff(const Value& base, const std::shared_ptr<models::AnimateDiff>& motion);
}

#endif  // __SD_DGL_MODEL_VALUE_H__
