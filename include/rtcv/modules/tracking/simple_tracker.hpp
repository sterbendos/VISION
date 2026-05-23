#pragma once

#include <vector>

#include "rtcv/core/interfaces.hpp"

namespace rtcv {

class SimpleTracker final : public ITracker {
  public:
    SimpleTracker(int max_missed, float min_iou, float smoothing_alpha, int history_size);

    [[nodiscard]] std::string name() const override;
    std::vector<TrackState> update(
        const FramePacket& frame,
        const std::vector<Detection>& detections) override;

  private:
    static float iou(const cv::Rect2f& lhs, const cv::Rect2f& rhs);
    void update_kinematics(TrackState& track, const cv::Point2f& new_center, std::int64_t timestamp_ns);

    int max_missed_ {10};
    float min_iou_ {0.2F};
    float smoothing_alpha_ {0.4F};
    int history_size_ {32};
    int next_track_id_ {1};
    std::vector<TrackState> tracks_;
};

}  // namespace rtcv
