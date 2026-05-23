#include <filesystem>
#include <iostream>
#include <memory>
#include <string>

#include "rtcv/core/pipeline.hpp"
#include "rtcv/modules/benchmarking/benchmark_logger.hpp"
#include "rtcv/modules/capture/synthetic_source.hpp"
#include "rtcv/modules/capture/training_arena_source.hpp"
#include "rtcv/modules/capture/video_source.hpp"
#include "rtcv/modules/detection/hog_detector.hpp"
#include "rtcv/modules/input/mouse_aim_controller.hpp"
#include "rtcv/modules/prediction/kalman_predictor.hpp"
#include "rtcv/modules/rendering/standalone_renderer.hpp"
#include "rtcv/modules/rendering/training_arena_renderer.hpp"
#include "rtcv/modules/replay/replay_analyzer.hpp"
#include "rtcv/modules/tracking/simple_tracker.hpp"
#include "rtcv/utils/logger.hpp"

#if defined(_WIN32)
#include "rtcv/modules/capture/game_window_source.hpp"
#endif

namespace {

std::unique_ptr<rtcv::IFrameSource> build_source(const rtcv::ConfigManager& config) {
    const auto type = config.value_or<std::string>("capture.type", "synthetic");
    if (type == "video") {
        return std::make_unique<rtcv::VideoFrameSource>(
            config.value_or<std::string>("capture.input_path", "data/sample.mp4"),
            config.value_or<int>("capture.width", 1280),
            config.value_or<int>("capture.height", 720),
            config.value_or<double>("capture.fps_limit", 120.0),
            config.value_or<bool>("capture.loop", false));
    }

    if (type == "training_arena") {
        return std::make_unique<rtcv::TrainingArenaFrameSource>(
            config.value_or<int>("capture.width", 1280),
            config.value_or<int>("capture.height", 720),
            config.value_or<double>("capture.fps_limit", 120.0),
            config.value_or<int>("capture.training_actor_count", 10));
    }

#if defined(_WIN32)
    if (type == "game_window") {
        return std::make_unique<rtcv::GameWindowFrameSource>(
            config.value_or<std::string>("capture.window_title_contains", "Game"),
            config.value_or<int>("capture.width", 1280),
            config.value_or<int>("capture.height", 720),
            config.value_or<double>("capture.fps_limit", 60.0),
            config.value_or<bool>("capture.capture_client_area", true));
    }
#endif

    return std::make_unique<rtcv::SyntheticFrameSource>(
        config.value_or<int>("capture.width", 1280),
        config.value_or<int>("capture.height", 720),
        config.value_or<double>("capture.fps_limit", 120.0),
        config.value_or<int>("capture.synthetic_actor_count", 8));
}

std::unique_ptr<rtcv::IRenderer> build_renderer(const rtcv::ConfigManager& config) {
    const auto type = config.value_or<std::string>("renderer.type", "standalone");
    const auto enabled = config.value_or<bool>("renderer.enabled", true);
    const auto telemetry_mode = config.value_or<bool>("renderer.telemetry_mode", true);
    const auto window_name = config.value_or<std::string>("renderer.window_name", "RTCV Lab");

    if (type == "training_arena") {
        return std::make_unique<rtcv::TrainingArenaRenderer>(
            window_name,
            enabled,
            telemetry_mode,
            config.value_or<bool>("renderer.overlay_assist", true));
    }

    return std::make_unique<rtcv::StandaloneRenderer>(window_name, enabled, telemetry_mode);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::filesystem::path config_path =
            argc > 1 ? std::filesystem::path(argv[1]) : std::filesystem::path("configs/synthetic_benchmark.json");

        auto config = std::make_shared<rtcv::ConfigManager>(config_path);
        config->load();

        rtcv::Logger::instance().log(rtcv::LogLevel::Info, "Loaded config: " + config_path.string());

        auto pipeline = rtcv::Pipeline(
            config,
            build_source(*config),
            std::make_unique<rtcv::HogPeopleDetector>(
                config->value_or<float>("detection.confidence_threshold", 0.35F),
                config->value_or<float>("detection.scale_factor", 1.0F)),
            std::make_unique<rtcv::SimpleTracker>(
                config->value_or<int>("tracking.max_missed", 12),
                config->value_or<float>("tracking.min_iou", 0.18F),
                config->value_or<float>("tracking.smoothing_alpha", 0.35F),
                config->value_or<int>("tracking.history_size", 32)),
            std::make_unique<rtcv::KalmanPredictor>(
                config->value_or<float>("prediction.horizon_seconds", 0.08F),
                config->value_or<float>("prediction.aggressiveness", 1.0F),
                config->value_or<float>("prediction.hfov_deg", 90.0F),
                config->value_or<float>("prediction.vfov_deg", 60.0F)),
            std::make_unique<rtcv::MouseAimController>(
                config->value_or<bool>("mouse_aim.enabled", false),
                config->value_or<float>("mouse_aim.smooth_factor", 0.25F),
                config->value_or<float>("mouse_aim.confidence_threshold", 0.5F),
                config->value_or<float>("mouse_aim.deadzone_pixels", 8.0F)),
            build_renderer(*config),
            std::make_unique<rtcv::CsvBenchmarkLogger>(
                config->value_or<std::string>("output.metrics_csv", "artifacts/benchmarks/metrics.csv")),
            std::make_unique<rtcv::CsvDatasetRecorder>(
                config->value_or<std::string>("output.dataset_dir", "artifacts/datasets/session"),
                config->value_or<bool>("output.record_dataset", false)));

        const int exit_code = pipeline.run();

        rtcv::ReplayAnalyzer analyzer(
            std::filesystem::path(config->value_or<std::string>("output.replay_dir", "artifacts/replay")));
        analyzer.write_summary();
        return exit_code;
    } catch (const std::exception& error) {
        std::cerr << "rtcv_runner failed: " << error.what() << '\n';
        return 1;
    }
}
