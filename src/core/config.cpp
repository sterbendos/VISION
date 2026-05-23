#include "rtcv/core/config.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace rtcv {

ConfigManager::ConfigManager(std::filesystem::path config_path) : path_(std::move(config_path)) {}

void ConfigManager::load() {
    std::ifstream stream(path_);
    if (!stream.is_open()) {
        throw std::runtime_error("Failed to open config file: " + path_.string());
    }

    nlohmann::json loaded;
    stream >> loaded;

    std::unique_lock lock(mutex_);
    config_ = std::move(loaded);
    last_write_time_ = std::filesystem::last_write_time(path_);
}

bool ConfigManager::reload_if_changed() {
    const auto current_write_time = std::filesystem::last_write_time(path_);
    std::shared_lock read_lock(mutex_);
    if (current_write_time == last_write_time_) {
        return false;
    }
    read_lock.unlock();
    load();
    return true;
}

nlohmann::json ConfigManager::snapshot() const {
    std::shared_lock lock(mutex_);
    return config_;
}

const nlohmann::json* ConfigManager::find_path(
    const nlohmann::json& root,
    const std::string& dotted_key) {
    const nlohmann::json* node = &root;
    std::size_t start = 0;
    while (start < dotted_key.size()) {
        const auto end = dotted_key.find('.', start);
        const auto token = dotted_key.substr(start, end == std::string::npos ? end : (end - start));
        if (!node->contains(token)) {
            return nullptr;
        }
        node = &(*node)[token];
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }
    return node;
}

}  // namespace rtcv
