#pragma once

#include <filesystem>

namespace rtcv {

class ReplayAnalyzer {
  public:
    explicit ReplayAnalyzer(std::filesystem::path output_dir);
    void write_summary() const;

  private:
    std::filesystem::path output_dir_;
};

}  // namespace rtcv
