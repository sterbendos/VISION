#include "rtcv/modules/prediction/kalman_predictor.hpp"

#include <algorithm>
#include <utility>

namespace rtcv {

KalmanPredictor::KalmanPredictor(
    const float horizon_seconds,
    const float aggressiveness,
    const float hfov_deg,
    const float vfov_deg)
    : horizon_seconds_(horizon_seconds),
      aggressiveness_(aggressiveness),
      hfov_deg_(hfov_deg),
      vfov_deg_(vfov_deg) {}

std::string KalmanPredictor::name() const { return "constant_accel_predictor"; }

std::vector<Prediction> KalmanPredictor::predict(
    const FramePacket& frame,
    const std::vector<TrackState>& tracks) {
    std::vector<Prediction> predictions;
    predictions.reserve(tracks.size());

    const cv::Point2f frame_center(
        static_cast<float>(frame.image.cols) * 0.5F,
        static_cast<float>(frame.image.rows) * 0.5F);

    for (const auto& track : tracks) {
        if (!track.confirmed) {
            continue;
        }

        const cv::Point2f current_center = track.last_detection.center();
        const auto future_center = current_center + (track.velocity * horizon_seconds_ * aggressiveness_) +
                                   (track.acceleration * 0.5F * horizon_seconds_ * horizon_seconds_);

        Prediction prediction;
        prediction.track_id = track.track_id;
        prediction.horizon_seconds = horizon_seconds_;
        prediction.future_center = future_center;
        prediction.future_bbox = track.smoothed_bbox;
        prediction.future_bbox.x = future_center.x - (prediction.future_bbox.width * 0.5F);
        prediction.future_bbox.y = future_center.y - (prediction.future_bbox.height * 0.5F);
        prediction.confidence = std::clamp(track.confidence - (track.missed * 0.05F), 0.0F, 1.0F);

        const cv::Point2f delta = future_center - frame_center;
        prediction.angular_delta_deg_x =
            (delta.x / static_cast<float>(std::max(1, frame.image.cols))) * hfov_deg_;
        prediction.angular_delta_deg_y =
            (delta.y / static_cast<float>(std::max(1, frame.image.rows))) * vfov_deg_;

        constexpr int steps = 6;
        prediction.path.reserve(steps);
        for (int step = 1; step <= steps; ++step) {
            const float step_horizon = horizon_seconds_ * (static_cast<float>(step) / static_cast<float>(steps));
            prediction.path.push_back(
                current_center + (track.velocity * step_horizon * aggressiveness_) +
                (track.acceleration * 0.5F * step_horizon * step_horizon));
        }

        predictions.push_back(std::move(prediction));
    }

    return predictions;
}

}  // namespace rtcv
