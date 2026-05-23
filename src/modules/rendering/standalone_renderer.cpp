#include "rtcv/modules/rendering/standalone_renderer.hpp"

#include <utility>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace rtcv {

StandaloneRenderer::StandaloneRenderer(
    std::string window_name,
    const bool enabled,
    const bool telemetry_mode)
    : window_name_(std::move(window_name)), enabled_(enabled), telemetry_mode_(telemetry_mode) {
    if (enabled_) {
        cv::namedWindow(window_name_, cv::WINDOW_NORMAL);
    }
}

std::string StandaloneRenderer::name() const { return "standalone_renderer"; }

void StandaloneRenderer::render(const PipelineOutput& output) {
    if (!enabled_) {
        return;
    }

    cv::Mat canvas = output.frame.image.clone();
    for (const auto& detection : output.detections) {
        cv::rectangle(canvas, detection.bbox, cv::Scalar(0, 180, 255), 2, cv::LINE_AA);
        const auto detection_text =
            detection.label + " " + std::string(cv::format("%.2f", detection.confidence).c_str());
        cv::putText(
            canvas,
            detection_text,
            {static_cast<int>(detection.bbox.x), static_cast<int>(detection.bbox.y) - 8},
            cv::FONT_HERSHEY_SIMPLEX,
            0.45,
            cv::Scalar(0, 180, 255),
            1,
            cv::LINE_AA);
    }

    for (const auto& track : output.tracks) {
        const auto color = track.confirmed ? cv::Scalar(80, 255, 120) : cv::Scalar(140, 140, 140);
        cv::rectangle(canvas, track.smoothed_bbox, color, 2, cv::LINE_AA);
        cv::putText(
            canvas,
            cv::format(
                "T%03d v(%.1f,%.1f)",
                track.track_id,
                track.velocity.x,
                track.velocity.y),
            {
                static_cast<int>(track.smoothed_bbox.x),
                static_cast<int>(track.smoothed_bbox.br().y) + 16,
            },
            cv::FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv::LINE_AA);

        for (std::size_t index = 1; index < track.history.size(); ++index) {
            cv::line(canvas, track.history[index - 1], track.history[index], color, 1, cv::LINE_AA);
        }
    }

    for (const auto& prediction : output.predictions) {
        for (std::size_t index = 1; index < prediction.path.size(); ++index) {
            cv::line(
                canvas,
                prediction.path[index - 1],
                prediction.path[index],
                cv::Scalar(255, 180, 0),
                2,
                cv::LINE_AA);
        }
        cv::circle(canvas, prediction.future_center, 4, cv::Scalar(255, 180, 0), -1, cv::LINE_AA);
    }

    if (telemetry_mode_) {
        cv::rectangle(canvas, {12, 12, 390, 112}, cv::Scalar(10, 10, 10), cv::FILLED);
        cv::putText(
            canvas,
            cv::format(
                "frame=%llu fps=%.1f total=%.2fms",
                static_cast<unsigned long long>(output.telemetry.frame_id),
                output.telemetry.fps,
                output.telemetry.total_ms),
            {24, 36},
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            cv::Scalar(255, 255, 255),
            1,
            cv::LINE_AA);
        cv::putText(
            canvas,
            cv::format(
                "capture=%.2f detect=%.2f track=%.2f predict=%.2f render=%.2f",
                output.telemetry.capture_ms,
                output.telemetry.detect_ms,
                output.telemetry.track_ms,
                output.telemetry.predict_ms,
                output.telemetry.render_ms),
            {24, 60},
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            cv::Scalar(210, 210, 210),
            1,
            cv::LINE_AA);
        cv::putText(
            canvas,
            cv::format(
                "detections=%zu tracks=%zu dropped=%zu queue=%zu",
                output.telemetry.detection_count,
                output.telemetry.track_count,
                output.telemetry.dropped_frames,
                output.telemetry.queue_depth),
            {24, 84},
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            cv::Scalar(210, 210, 210),
            1,
            cv::LINE_AA);
        cv::putText(
            canvas,
            "Research-only visualization window",
            {24, 108},
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            cv::Scalar(120, 220, 255),
            1,
            cv::LINE_AA);
    }

    cv::imshow(window_name_, canvas);
    cv::waitKey(1);
}

void StandaloneRenderer::shutdown() {
    if (enabled_) {
        cv::destroyWindow(window_name_);
    }
}

}  // namespace rtcv
