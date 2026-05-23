#include "rtcv/modules/capture/synthetic_source.hpp"

#include <thread>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace rtcv {

SyntheticFrameSource::SyntheticFrameSource(
    const int width,
    const int height,
    const double fps_limit,
    const int actor_count)
    : width_(width), height_(height), fps_limit_(fps_limit), actor_count_(actor_count) {}

std::string SyntheticFrameSource::name() const { return "synthetic"; }

bool SyntheticFrameSource::open() {
    std::uniform_real_distribution<float> x_dist(80.0F, static_cast<float>(width_ - 80));
    std::uniform_real_distribution<float> y_dist(120.0F, static_cast<float>(height_ - 120));
    std::uniform_real_distribution<float> v_dist(-6.0F, 6.0F);
    std::uniform_int_distribution<int> c_dist(80, 255);

    actors_.clear();
    actors_.reserve(static_cast<std::size_t>(actor_count_));
    for (int index = 0; index < actor_count_; ++index) {
        actors_.push_back(Actor {
            .center = {x_dist(rng_), y_dist(rng_)},
            .velocity = {v_dist(rng_), v_dist(rng_)},
            .color = cv::Scalar(c_dist(rng_), c_dist(rng_), c_dist(rng_)),
        });
    }
    frame_id_ = 0;
    last_frame_ns_ = 0;
    return true;
}

void SyntheticFrameSource::step_simulation() {
    for (auto& actor : actors_) {
        actor.center += actor.velocity;

        if (actor.center.x < 40.0F || actor.center.x > static_cast<float>(width_ - 40)) {
            actor.velocity.x *= -1.0F;
        }
        if (actor.center.y < 80.0F || actor.center.y > static_cast<float>(height_ - 80)) {
            actor.velocity.y *= -1.0F;
        }
    }
}

bool SyntheticFrameSource::read(FramePacket& frame) {
    if (fps_limit_ > 0.0) {
        const auto target_delta_ns = static_cast<std::int64_t>(1.0e9 / fps_limit_);
        const auto now = now_ns();
        if (last_frame_ns_ != 0 && now - last_frame_ns_ < target_delta_ns) {
            std::this_thread::sleep_for(
                std::chrono::nanoseconds(target_delta_ns - (now - last_frame_ns_)));
        }
    }

    step_simulation();

    cv::Mat image(height_, width_, CV_8UC3, cv::Scalar(20, 20, 20));
    cv::line(image, {0, height_ - 80}, {width_, height_ - 80}, cv::Scalar(90, 90, 90), 2);

    for (const auto& actor : actors_) {
        const cv::Point head(
            static_cast<int>(actor.center.x),
            static_cast<int>(actor.center.y - 28.0F));
        const cv::Point torso_top(
            static_cast<int>(actor.center.x),
            static_cast<int>(actor.center.y - 8.0F));
        const cv::Point torso_bottom(
            static_cast<int>(actor.center.x),
            static_cast<int>(actor.center.y + 32.0F));
        cv::circle(image, head, 10, actor.color, -1, cv::LINE_AA);
        cv::line(image, torso_top, torso_bottom, actor.color, 4, cv::LINE_AA);
        cv::line(
            image,
            {torso_top.x - 16, torso_top.y + 8},
            {torso_top.x + 16, torso_top.y + 8},
            actor.color,
            3,
            cv::LINE_AA);
        cv::line(
            image,
            torso_bottom,
            {torso_bottom.x - 12, torso_bottom.y + 22},
            actor.color,
            3,
            cv::LINE_AA);
        cv::line(
            image,
            torso_bottom,
            {torso_bottom.x + 12, torso_bottom.y + 22},
            actor.color,
            3,
            cv::LINE_AA);
    }

    last_frame_ns_ = now_ns();
    frame.frame_id = frame_id_++;
    frame.timestamp_ns = last_frame_ns_;
    frame.source_size = image.size();
    frame.capture_fps = fps_limit_;
    frame.source_tag = "synthetic_scene";
    frame.image = std::move(image);
    return true;
}

void SyntheticFrameSource::close() {}

}  // namespace rtcv
