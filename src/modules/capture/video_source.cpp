#include "rtcv/modules/capture/video_source.hpp"

#include <thread>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace rtcv {

VideoFrameSource::VideoFrameSource(
    std::filesystem::path input_path,
    int target_width,
    int target_height,
    double fps_limit,
    bool loop)
    : input_path_(std::move(input_path)),
      target_width_(target_width),
      target_height_(target_height),
      fps_limit_(fps_limit),
      loop_(loop) {}

std::string VideoFrameSource::name() const { return "video"; }

bool VideoFrameSource::open() {
    frame_id_ = 0;
    last_frame_ns_ = 0;
    return capture_.open(input_path_.string());
}

bool VideoFrameSource::read(FramePacket& frame) {
    if (!capture_.isOpened()) {
        return false;
    }

    cv::Mat image;
    if (!capture_.read(image)) {
        if (!loop_) {
            return false;
        }
        capture_.release();
        if (!capture_.open(input_path_.string()) || !capture_.read(image)) {
            return false;
        }
    }

    if (fps_limit_ > 0.0) {
        const auto target_delta_ns = static_cast<std::int64_t>(1.0e9 / fps_limit_);
        const auto now = now_ns();
        if (last_frame_ns_ != 0 && now - last_frame_ns_ < target_delta_ns) {
            std::this_thread::sleep_for(
                std::chrono::nanoseconds(target_delta_ns - (now - last_frame_ns_)));
        }
    }

    if (target_width_ > 0 && target_height_ > 0 &&
        (image.cols != target_width_ || image.rows != target_height_)) {
        cv::resize(image, image, cv::Size(target_width_, target_height_), 0.0, 0.0, cv::INTER_LINEAR);
    }

    last_frame_ns_ = now_ns();
    frame.frame_id = frame_id_++;
    frame.timestamp_ns = last_frame_ns_;
    frame.source_size = image.size();
    frame.capture_fps = fps_limit_ > 0.0 ? fps_limit_ : capture_.get(cv::CAP_PROP_FPS);
    frame.source_tag = input_path_.string();
    frame.image = std::move(image);
    return true;
}

void VideoFrameSource::close() { capture_.release(); }

}  // namespace rtcv
