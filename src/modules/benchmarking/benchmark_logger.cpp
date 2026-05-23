#include "rtcv/modules/benchmarking/benchmark_logger.hpp"

#include <filesystem>
#include <iomanip>
#include <sstream>
#include <utility>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

namespace rtcv {

CsvBenchmarkLogger::CsvBenchmarkLogger(std::filesystem::path output_path)
    : output_path_(std::move(output_path)) {
    std::filesystem::create_directories(output_path_.parent_path());
    stream_.open(output_path_);
    stream_ << "frame_id,capture_ms,detect_ms,track_ms,predict_ms,render_ms,total_ms,fps,detection_count,"
               "track_count,dropped_frames,queue_depth\n";
}

CsvBenchmarkLogger::~CsvBenchmarkLogger() { flush(); }

void CsvBenchmarkLogger::on_sample(const TelemetrySnapshot& telemetry) {
    std::scoped_lock lock(mutex_);
    stream_ << telemetry.frame_id << ',' << telemetry.capture_ms << ',' << telemetry.detect_ms << ','
            << telemetry.track_ms << ',' << telemetry.predict_ms << ',' << telemetry.render_ms << ','
            << telemetry.total_ms << ',' << telemetry.fps << ',' << telemetry.detection_count << ','
            << telemetry.track_count << ',' << telemetry.dropped_frames << ',' << telemetry.queue_depth
            << '\n';
}

void CsvBenchmarkLogger::flush() {
    std::scoped_lock lock(mutex_);
    if (stream_.is_open()) {
        stream_.flush();
    }
}

CsvDatasetRecorder::CsvDatasetRecorder(std::filesystem::path output_dir, const bool enabled)
    : enabled_(enabled), output_dir_(std::move(output_dir)) {
    if (!enabled_) {
        return;
    }
    std::filesystem::create_directories(output_dir_ / "frames");
    manifest_.open(output_dir_ / "manifest.csv");
    manifest_ << "frame_id,image_path,track_count,detection_count\n";
}

CsvDatasetRecorder::~CsvDatasetRecorder() { flush(); }

void CsvDatasetRecorder::record(const PipelineOutput& output) {
    if (!enabled_) {
        return;
    }

    std::ostringstream image_name;
    image_name << std::setw(8) << std::setfill('0')
               << static_cast<unsigned long long>(output.frame.frame_id) << ".png";
    const auto image_path = output_dir_ / "frames" / image_name.str();
    cv::imwrite(image_path.string(), output.frame.image);

    std::scoped_lock lock(mutex_);
    manifest_ << output.frame.frame_id << ',' << image_path.string() << ',' << output.tracks.size() << ','
              << output.detections.size() << '\n';
}

void CsvDatasetRecorder::flush() {
    std::scoped_lock lock(mutex_);
    if (manifest_.is_open()) {
        manifest_.flush();
    }
}

}  // namespace rtcv
