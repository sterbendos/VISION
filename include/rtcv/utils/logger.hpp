#pragma once

#include <mutex>
#include <string>

namespace rtcv {

enum class LogLevel {
    Debug,
    Info,
    Warning,
    Error
};

class Logger {
  public:
    static Logger& instance();

    void set_level(LogLevel level);
    void log(LogLevel level, const std::string& message);

  private:
    Logger() = default;

    std::mutex mutex_;
    LogLevel level_ {LogLevel::Info};
};

}  // namespace rtcv
