#pragma once

#include <string>

#include "rtcv/core/interfaces.hpp"

namespace rtcv {

class TrainingArenaRenderer final : public IRenderer {
  public:
    TrainingArenaRenderer(std::string window_name, bool enabled, bool telemetry_mode, bool overlay_assist);

    [[nodiscard]] std::string name() const override;
    void render(const PipelineOutput& output) override;
    void shutdown() override;

  private:
    std::string window_name_;
    bool enabled_ {true};
    bool telemetry_mode_ {true};
    bool overlay_assist_ {true};
};

}  // namespace rtcv
