#pragma once

#include "rtcv/core/interfaces.hpp"

namespace rtcv {

class KalmanPredictor final : public IPredictor {
  public:
    KalmanPredictor(float horizon_seconds, float aggressiveness, float hfov_deg, float vfov_deg);

    [[nodiscard]] std::string name() const override;
    std::vector<Prediction> predict(
        const FramePacket& frame,
        const std::vector<TrackState>& tracks) override;

  private:
    float horizon_seconds_ {0.08F};
    float aggressiveness_ {1.0F};
    float hfov_deg_ {90.0F};
    float vfov_deg_ {60.0F};
};

}  // namespace rtcv
