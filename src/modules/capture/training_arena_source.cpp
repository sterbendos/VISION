#include "rtcv/modules/capture/training_arena_source.hpp"

#include <thread>

#include <opencv2/imgproc.hpp>

namespace rtcv {

TrainingArenaFrameSource::TrainingArenaFrameSource(
    const int width,
    const int height,
    const double fps_limit,
    const int actor_count)
    : width_(width), height_(height), fps_limit_(fps_limit), actor_count_(actor_count) {}

std::string TrainingArenaFrameSource::name() const { return "training_arena"; }

bool TrainingArenaFrameSource::open() {
    std::uniform_real_distribution<float> x_dist(120.0F, static_cast<float>(width_ - 120));
    std::uniform_real_distribution<float> y_dist(160.0F, static_cast<float>(height_ - 160));
    std::uniform_real_distribution<float> v_dist(-8.0F, 8.0F);
    std::uniform_int_distribution<int> c_dist(90, 255);

    actors_.clear();
    actors_.reserve(static_cast<std::size_t>(actor_count_));
    for (int index = 0; index < actor_count_; ++index) {
        actors_.push_back(Actor {
            .center = {x_dist(rng_), y_dist(rng_)},
            .velocity = {v_dist(rng_), v_dist(rng_)},
            .color = cv::Scalar(c_dist(rng_), c_dist(rng_), c_dist(rng_)),
            .primary = (index == 0),
        });
    }

    frame_id_ = 0;
    last_frame_ns_ = 0;
    return true;
}

void TrainingArenaFrameSource::step_simulation() {
    for (auto& actor : actors_) {
        actor.center += actor.velocity;

        if (actor.center.x < 80.0F || actor.center.x > static_cast<float>(width_ - 80)) {
            actor.velocity.x *= -1.0F;
        }
        if (actor.center.y < 120.0F || actor.center.y > static_cast<float>(height_ - 120)) {
            actor.velocity.y *= -1.0F;
        }
    }
}

void TrainingArenaFrameSource::render_arena(cv::Mat& image) const {
    cv::rectangle(image, {40, 40, width_ - 80, height_ - 120}, cv::Scalar(58, 62, 90), 2, cv::LINE_AA);
    for (int x = 80; x < width_ - 80; x += 160) {
        cv::line(image, {x, 40}, {x, height_ - 80}, cv::Scalar(48, 52, 80), 1, cv::LINE_AA);
    }
    for (int y = 80; y < height_ - 120; y += 120) {
        cv::line(image, {40, y}, {width_ - 40, y}, cv::Scalar(48, 52, 80), 1, cv::LINE_AA);
    }
    cv::putText(
        image,
        "TRAINING ARENA",
        {48, 30},
        cv::FONT_HERSHEY_SIMPLEX,
        0.9,
        cv::Scalar(200, 220, 255),
        2,
        cv::LINE_AA);
    cv::rectangle(image, {40, height_ - 120, width_ - 80, 80}, cv::Scalar(40, 40, 55), cv::FILLED);
    cv::putText(
        image,
        "Aim at moving targets. Predictions show future path.",
        {52, height_ - 80},
        cv::FONT_HERSHEY_SIMPLEX,
        0.55,
        cv::Scalar(200, 200, 220),
        1,
        cv::LINE_AA);
}

void TrainingArenaFrameSource::render_actor(cv::Mat& image, const Actor& actor) const {
    const auto head_center = cv::Point(static_cast<int>(actor.center.x), static_cast<int>(actor.center.y - 24.0F));
    const auto torso_top = cv::Point(static_cast<int>(actor.center.x), static_cast<int>(actor.center.y - 6.0F));
    const auto torso_bottom = cv::Point(static_cast<int>(actor.center.x), static_cast<int>(actor.center.y + 34.0F));
    cv::circle(image, head_center, 12, actor.color, cv::FILLED, cv::LINE_AA);
    cv::line(image, torso_top, torso_bottom, actor.color, 5, cv::LINE_AA);
    cv::line(image, {torso_top.x - 18, torso_top.y + 10}, {torso_top.x + 18, torso_top.y + 10}, actor.color, 4, cv::LINE_AA);
    cv::line(image, torso_bottom, {torso_bottom.x - 16, torso_bottom.y + 28}, actor.color, 4, cv::LINE_AA);
    cv::line(image, torso_bottom, {torso_bottom.x + 16, torso_bottom.y + 28}, actor.color, 4, cv::LINE_AA);

    const int ring_radius = actor.primary ? 36 : 28;
    const cv::Scalar ring_color = actor.primary ? cv::Scalar(64, 220, 255) : cv::Scalar(160, 160, 160);
    cv::circle(image, head_center, ring_radius, ring_color, 2, cv::LINE_AA);
    cv::circle(image, head_center, ring_radius + 12, ring_color, 1, cv::LINE_AA);
}

bool TrainingArenaFrameSource::read(FramePacket& frame) {
    if (fps_limit_ > 0.0) {
        const auto target_delta_ns = static_cast<std::int64_t>(1.0e9 / fps_limit_);
        const auto now = now_ns();
        if (last_frame_ns_ != 0 && now - last_frame_ns_ < target_delta_ns) {
            std::this_thread::sleep_for(
                std::chrono::nanoseconds(target_delta_ns - (now - last_frame_ns_)));
        }
    }

    step_simulation();

    cv::Mat image(height_, width_, CV_8UC3, cv::Scalar(20, 24, 38));
    render_arena(image);
    for (const auto& actor : actors_) {
        render_actor(image, actor);
    }

    last_frame_ns_ = now_ns();
    frame.frame_id = frame_id_++;
    frame.timestamp_ns = last_frame_ns_;
    frame.source_size = image.size();
    frame.capture_fps = fps_limit_;
    frame.source_tag = "training_arena";
    frame.image = std::move(image);
    return true;
}

void TrainingArenaFrameSource::close() {}

}  // namespace rtcv
