#pragma once

#include <string>

#include "rtcv/core/interfaces.hpp"

namespace rtcv {

class StandaloneRenderer final : public IRenderer {
  public:
    StandaloneRenderer(std::string window_name, bool enabled, bool telemetry_mode);

    [[nodiscard]] std::string name() const override;
    void render(const PipelineOutput& output) override;
    void shutdown() override;

  private:
    std::string window_name_;
    bool enabled_ {true};
    bool telemetry_mode_ {true};
};

}  // namespace rtcv
