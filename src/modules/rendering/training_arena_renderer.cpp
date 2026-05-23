#include "rtcv/modules/rendering/training_arena_renderer.hpp"

#include <utility>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace rtcv {

TrainingArenaRenderer::TrainingArenaRenderer(
    std::string window_name,
    const bool enabled,
    const bool telemetry_mode,
    const bool overlay_assist)
    : window_name_(std::move(window_name)),
      enabled_(enabled),
      telemetry_mode_(telemetry_mode),
      overlay_assist_(overlay_assist) {
    if (enabled_) {
        cv::namedWindow(window_name_, cv::WINDOW_NORMAL);
    }
}

std::string TrainingArenaRenderer::name() const { return "training_arena_renderer"; }

void TrainingArenaRenderer::render(const PipelineOutput& output) {
    if (!enabled_) {
        return;
    }

    cv::Mat canvas = output.frame.image.clone();
    const auto center = cv::Point(canvas.cols / 2, canvas.rows / 2);

    cv::drawMarker(canvas, center, cv::Scalar(240, 240, 240), cv::MARKER_CROSS, 24, 2, cv::LINE_AA);
    cv::circle(canvas, center, 64, cv::Scalar(120, 180, 255), 1, cv::LINE_AA);

    if (overlay_assist_) {
        if (!output.predictions.empty()) {
            const auto& prediction = output.predictions.front();
            const auto target = prediction.future_center;
            const auto target_point = cv::Point(static_cast<int>(target.x), static_cast<int>(target.y));
            cv::line(canvas, center, target_point, cv::Scalar(80, 255, 120), 2, cv::LINE_AA);
            cv::circle(canvas, target_point, 10, cv::Scalar(80, 255, 120), 2, cv::LINE_AA);
            cv::putText(
                canvas,
                "Predicted target",
                {target_point.x + 12, target_point.y - 12},
                cv::FONT_HERSHEY_SIMPLEX,
                0.45,
                cv::Scalar(80, 255, 120),
                1,
                cv::LINE_AA);
        } else if (!output.detections.empty()) {
            const auto target_point = cv::Point(
                static_cast<int>(output.detections.front().center().x),
                static_cast<int>(output.detections.front().center().y));
            cv::line(canvas, center, target_point, cv::Scalar(220, 120, 30), 2, cv::LINE_AA);
            cv::circle(canvas, target_point, 8, cv::Scalar(220, 120, 30), 2, cv::LINE_AA);
            cv::putText(
                canvas,
                "Detected target",
                {target_point.x + 10, target_point.y - 10},
                cv::FONT_HERSHEY_SIMPLEX,
                0.45,
                cv::Scalar(220, 120, 30),
                1,
                cv::LINE_AA);
        }
    }

    for (const auto& detection : output.detections) {
        cv::rectangle(canvas, detection.bbox, cv::Scalar(0, 180, 255), 2, cv::LINE_AA);
    }

    if (telemetry_mode_) {
        cv::rectangle(canvas, {12, 12, 420, 132}, cv::Scalar(10, 10, 10), cv::FILLED);
        cv::putText(
            canvas,
            "TRAINING ARENA MODE",
            {24, 34},
            cv::FONT_HERSHEY_SIMPLEX,
            0.7,
            cv::Scalar(200, 230, 255),
            1,
            cv::LINE_AA);
        cv::putText(
            canvas,
            cv::format("frame=%llu fps=%.1f total=%.2fms", static_cast<unsigned long long>(output.telemetry.frame_id),
                       output.telemetry.fps, output.telemetry.total_ms),
            {24, 58},
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            cv::Scalar(240, 240, 240),
            1,
            cv::LINE_AA);
        cv::putText(
            canvas,
            cv::format("detect=%.2fms track=%.2fms predict=%.2fms render=%.2fms", output.telemetry.detect_ms,
                       output.telemetry.track_ms, output.telemetry.predict_ms, output.telemetry.render_ms),
            {24, 82},
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            cv::Scalar(200, 200, 220),
            1,
            cv::LINE_AA);
        cv::putText(
            canvas,
            cv::format("targets=%zu tracks=%zu dropped=%zu", output.telemetry.detection_count,
                       output.telemetry.track_count, output.telemetry.dropped_frames),
            {24, 106},
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            cv::Scalar(200, 200, 220),
            1,
            cv::LINE_AA);
        cv::putText(
            canvas,
            overlay_assist_ ? "Assist: ON" : "Assist: OFF",
            {24, 130},
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            overlay_assist_ ? cv::Scalar(100, 255, 140) : cv::Scalar(180, 180, 180),
            1,
            cv::LINE_AA);
    }

    cv::imshow(window_name_, canvas);
    cv::waitKey(1);
}

void TrainingArenaRenderer::shutdown() {
    if (enabled_) {
        cv::destroyWindow(window_name_);
    }
}

}  // namespace rtcv
