#pragma once

#include <random>
#include <vector>

#include "rtcv/core/interfaces.hpp"

namespace rtcv {

class TrainingArenaFrameSource final : public IFrameSource {
  public:
    TrainingArenaFrameSource(int width, int height, double fps_limit, int actor_count);

    [[nodiscard]] std::string name() const override;
    bool open() override;
    bool read(FramePacket& frame) override;
    void close() override;

  private:
    struct Actor {
        cv::Point2f center;
        cv::Point2f velocity;
        cv::Scalar color;
        bool primary {false};
    };

    void step_simulation();
    void render_arena(cv::Mat& image) const;
    void render_actor(cv::Mat& image, const Actor& actor) const;

    int width_ {1280};
    int height_ {720};
    double fps_limit_ {120.0};
    int actor_count_ {8};
    std::uint64_t frame_id_ {0};
    std::int64_t last_frame_ns_ {0};
    std::vector<Actor> actors_;
    std::mt19937 rng_ {1337U};
};

}  // namespace rtcv
