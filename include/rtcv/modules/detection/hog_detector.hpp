#pragma once

#include <opencv2/objdetect.hpp>

#include "rtcv/core/interfaces.hpp"

namespace rtcv {

class HogPeopleDetector final : public IDetector {
  public:
    explicit HogPeopleDetector(float confidence_threshold, float scale_factor);

    [[nodiscard]] std::string name() const override;
    std::vector<Detection> detect(const FramePacket& frame) override;

  private:
    float confidence_threshold_ {0.5F};
    float scale_factor_ {1.0F};
    cv::HOGDescriptor hog_;
};

}  // namespace rtcv
