#include "rtcv/modules/input/mouse_aim_controller.hpp"

#include <algorithm>
#include <cmath>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace rtcv {

MouseAimController::MouseAimController(
    const bool enabled,
    const float smooth_factor,
    const float confidence_threshold,
    const float deadzone_pixels)
    : enabled_(enabled),
      smooth_factor_(std::clamp(smooth_factor, 0.0F, 1.0F)),
      confidence_threshold_(std::max(0.0F, confidence_threshold)),
      deadzone_pixels_(std::max(0.0F, deadzone_pixels)) {}

std::string MouseAimController::name() const { return "mouse_aim_controller"; }

#if defined(_WIN32)

void MouseAimController::act(const PipelineOutput& output) {
    if (!enabled_ || output.frame.source_tag != "game_window") {
        return;
    }

    cv::Point2f target_point;
    bool has_target = false;

    if (!output.predictions.empty()) {
        for (const auto& prediction : output.predictions) {
            if (prediction.confidence >= confidence_threshold_) {
                target_point = prediction.future_center;
                has_target = true;
                break;
            }
        }
    }

    if (!has_target && !output.detections.empty()) {
        target_point = output.detections.front().center();
        has_target = true;
    }

    if (!has_target) {
        return;
    }

    const cv::Point absolute_target(
        static_cast<int>(std::round(target_point.x)) + output.frame.source_origin.x,
        static_cast<int>(std::round(target_point.y)) + output.frame.source_origin.y);

    POINT current_position;
    if (!GetCursorPos(&current_position)) {
        return;
    }

    const float dx = static_cast<float>(absolute_target.x - current_position.x);
    const float dy = static_cast<float>(absolute_target.y - current_position.y);
    const float distance = std::hypot(dx, dy);
    if (distance <= deadzone_pixels_) {
        return;
    }

    const float factor = smooth_factor_;
    const int move_x = current_position.x + static_cast<int>(std::round(dx * factor));
    const int move_y = current_position.y + static_cast<int>(std::round(dy * factor));

    const int screen_width = GetSystemMetrics(SM_CXSCREEN);
    const int screen_height = GetSystemMetrics(SM_CYSCREEN);
    const int clamped_x = std::clamp(move_x, 0, screen_width - 1);
    const int clamped_y = std::clamp(move_y, 0, screen_height - 1);

    SetCursorPos(clamped_x, clamped_y);
}

#else

void MouseAimController::act(const PipelineOutput& output) {
    (void)output;
}

#endif

}  // namespace rtcv
