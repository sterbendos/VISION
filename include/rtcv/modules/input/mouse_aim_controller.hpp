#pragma once

#include <string>

#include "rtcv/core/interfaces.hpp"

namespace rtcv {

class MouseAimController final : public IMouseActuator {
  public:
    MouseAimController(bool enabled, float smooth_factor, float confidence_threshold, float deadzone_pixels);

    [[nodiscard]] std::string name() const;
    void act(const PipelineOutput& output) override;

  private:
    bool enabled_ {false};
    float smooth_factor_ {0.25F};
    float confidence_threshold_ {0.5F};
    float deadzone_pixels_ {8.0F};
};

}  // namespace rtcv
