#pragma once

#include <filesystem>

#include <opencv2/videoio.hpp>

#include "rtcv/core/interfaces.hpp"

namespace rtcv {

class VideoFrameSource final : public IFrameSource {
  public:
    VideoFrameSource(
        std::filesystem::path input_path,
        int target_width,
        int target_height,
        double fps_limit,
        bool loop);

    [[nodiscard]] std::string name() const override;
    bool open() override;
    bool read(FramePacket& frame) override;
    void close() override;

  private:
    std::filesystem::path input_path_;
    int target_width_ {0};
    int target_height_ {0};
    double fps_limit_ {0.0};
    bool loop_ {false};
    std::uint64_t frame_id_ {0};
    cv::VideoCapture capture_;
    std::int64_t last_frame_ns_ {0};
};

}  // namespace rtcv
