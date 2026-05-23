#pragma once

#include <filesystem>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>

#include <nlohmann/json.hpp>

namespace rtcv {

class ConfigManager {
  public:
    explicit ConfigManager(std::filesystem::path config_path);

    void load();
    bool reload_if_changed();

    [[nodiscard]] nlohmann::json snapshot() const;

    template <typename T>
    [[nodiscard]] T value_or(const std::string& dotted_key, T fallback) const {
        std::shared_lock lock(mutex_);
        const nlohmann::json* node = find_path(config_, dotted_key);
        if (node == nullptr || node->is_null()) {
            return fallback;
        }
        try {
            return node->get<T>();
        } catch (...) {
            return fallback;
        }
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

  private:
    [[nodiscard]] static const nlohmann::json* find_path(
        const nlohmann::json& root,
        const std::string& dotted_key);

    std::filesystem::path path_;
    mutable std::shared_mutex mutex_;
    nlohmann::json config_;
    std::filesystem::file_time_type last_write_time_ {};
};

}  // namespace rtcv
