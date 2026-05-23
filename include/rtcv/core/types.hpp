#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace rtcv {

struct FramePacket {
    std::uint64_t frame_id {};
    std::int64_t timestamp_ns {};
    cv::Mat image;
    cv::Size source_size {};
    double capture_fps {0.0};
    std::string source_tag;
    cv::Point source_origin {0, 0};
};

enum class DetectionClass : int {
    Humanoid = 0,
    Head = 1,
    Torso = 2,
    Unknown = 255
};

struct Detection {
    DetectionClass class_id {DetectionClass::Unknown};
    std::string label {"unknown"};
    float confidence {0.0f};
    cv::Rect2f bbox;

    [[nodiscard]] cv::Point2f center() const {
        return {bbox.x + (bbox.width * 0.5F), bbox.y + (bbox.height * 0.5F)};
    }
};

struct TrackState {
    int track_id {-1};
    Detection last_detection {};
    cv::Rect2f smoothed_bbox;
    cv::Point2f velocity {};
    cv::Point2f acceleration {};
    std::int64_t last_timestamp_ns {0};
    int age {0};
    int hits {0};
    int missed {0};
    bool confirmed {false};
    float confidence {0.0f};
    std::deque<cv::Point2f> history;
};

struct Prediction {
    int track_id {-1};
    cv::Point2f future_center {};
    cv::Rect2f future_bbox;
    float horizon_seconds {0.0f};
    float confidence {0.0f};
    float angular_delta_deg_x {0.0f};
    float angular_delta_deg_y {0.0f};
    std::vector<cv::Point2f> path;
};

struct TelemetrySnapshot {
    std::uint64_t frame_id {};
    double capture_ms {0.0};
    double detect_ms {0.0};
    double track_ms {0.0};
    double predict_ms {0.0};
    double render_ms {0.0};
    double total_ms {0.0};
    double fps {0.0};
    std::size_t detection_count {0};
    std::size_t track_count {0};
    std::size_t dropped_frames {0};
    std::size_t queue_depth {0};
};

struct PipelineOutput {
    FramePacket frame;
    std::vector<Detection> detections;
    std::vector<TrackState> tracks;
    std::vector<Prediction> predictions;
    TelemetrySnapshot telemetry;
};

inline std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace rtcv
