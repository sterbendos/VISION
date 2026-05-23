#pragma once

#include <string>

#include "rtcv/core/interfaces.hpp"

namespace rtcv {

class GameWindowFrameSource final : public IFrameSource {
  public:
    GameWindowFrameSource(
        std::string window_title_contains,
        int target_width,
        int target_height,
        double fps_limit,
        bool capture_client_area);

    [[nodiscard]] std::string name() const override;
    bool open() override;
    bool read(FramePacket& frame) override;
    void close() override;

  private:
    struct CaptureRect {
        int left;
        int top;
        int right;
        int bottom;
    };

    bool find_window();
    bool capture_window(cv::Mat& image, CaptureRect& capture_rect);

    std::string window_title_contains_;
    int target_width_ {0};
    int target_height_ {0};
    double fps_limit_ {0.0};
    bool capture_client_area_ {true};
    std::uint64_t frame_id_ {0};
    std::int64_t last_frame_ns_ {0};
    void* hwnd_ {nullptr};
};

}  // namespace rtcv
