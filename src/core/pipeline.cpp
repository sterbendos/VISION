#include "rtcv/core/pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <thread>
#include <utility>

#include "rtcv/core/concurrent_queue.hpp"
#include "rtcv/utils/logger.hpp"

namespace rtcv {

namespace {

double elapsed_ms(const std::int64_t start_ns, const std::int64_t end_ns) {
    return static_cast<double>(end_ns - start_ns) / 1.0e6;
}

}  // namespace

Pipeline::Pipeline(
    std::shared_ptr<ConfigManager> config,
    std::unique_ptr<IFrameSource> source,
    std::unique_ptr<IDetector> detector,
    std::unique_ptr<ITracker> tracker,
    std::unique_ptr<IPredictor> predictor,
    std::unique_ptr<IRenderer> renderer,
    std::unique_ptr<IMouseActuator> mouse_actuator,
    std::unique_ptr<IBenchmarkSink> benchmark_sink,
    std::unique_ptr<IDatasetRecorder> dataset_recorder)
    : config_(std::move(config)),
      source_(std::move(source)),
      detector_(std::move(detector)),
      tracker_(std::move(tracker)),
      predictor_(std::move(predictor)),
      renderer_(std::move(renderer)),
      mouse_actuator_(std::move(mouse_actuator)),
      benchmark_sink_(std::move(benchmark_sink)),
      dataset_recorder_(std::move(dataset_recorder)) {}

int Pipeline::run() {
    if (!source_->open()) {
        Logger::instance().log(LogLevel::Error, "Failed to open frame source: " + source_->name());
        return 1;
    }

    const auto max_frames = config_->value_or<int>("runtime.max_frames", 1000);
    const auto queue_capacity = config_->value_or<int>("runtime.capture_queue_capacity", 4);
    const auto frame_skip = config_->value_or<int>("runtime.frame_skip", 0);
    const auto reload_interval = config_->value_or<int>("runtime.reload_interval_frames", 120);

    BoundedQueue<FramePacket> queue(static_cast<std::size_t>(std::max(1, queue_capacity)));
    std::atomic<bool> capture_finished {false};
    std::atomic<std::size_t> dropped_frames {0};

    std::thread capture_thread([&]() {
        FramePacket frame;
        while (source_->read(frame)) {
            if (frame_skip > 0 && (frame.frame_id % static_cast<std::uint64_t>(frame_skip + 1)) != 0U) {
                continue;
            }

            if (!queue.try_push(frame)) {
                dropped_frames.fetch_add(1, std::memory_order_relaxed);
            }

            if (max_frames > 0 &&
                (frame.frame_id + 1U) >= static_cast<std::uint64_t>(max_frames)) {
                break;
            }
        }
        capture_finished.store(true, std::memory_order_release);
        queue.shutdown();
    });

    const auto pipeline_start_ns = now_ns();
    int processed_frames = 0;

    while (true) {
        auto packet = queue.wait_pop();
        if (!packet.has_value()) {
            break;
        }

        const auto process_start_ns = now_ns();
        auto frame = std::move(packet.value());

        if (reload_interval > 0 && processed_frames > 0 && processed_frames % reload_interval == 0) {
            if (config_->reload_if_changed()) {
                Logger::instance().log(LogLevel::Info, "Reloaded configuration from disk");
            }
        }

        const auto detect_start_ns = now_ns();
        auto detections = detector_->detect(frame);
        const auto detect_end_ns = now_ns();

        auto tracks = tracker_->update(frame, detections);
        const auto track_end_ns = now_ns();

        auto predictions = predictor_->predict(frame, tracks);
        const auto predict_end_ns = now_ns();

        PipelineOutput output;
        output.frame = frame;
        output.detections = std::move(detections);
        output.tracks = std::move(tracks);
        output.predictions = std::move(predictions);

        if (mouse_actuator_) {
            mouse_actuator_->act(output);
        }

        const auto render_start_ns = now_ns();
        output.telemetry.frame_id = output.frame.frame_id;
        output.telemetry.capture_ms = elapsed_ms(output.frame.timestamp_ns, process_start_ns);
        output.telemetry.detect_ms = elapsed_ms(detect_start_ns, detect_end_ns);
        output.telemetry.track_ms = elapsed_ms(detect_end_ns, track_end_ns);
        output.telemetry.predict_ms = elapsed_ms(track_end_ns, predict_end_ns);
        output.telemetry.detection_count = output.detections.size();
        output.telemetry.track_count = output.tracks.size();
        output.telemetry.dropped_frames = dropped_frames.load(std::memory_order_relaxed);
        output.telemetry.queue_depth = queue.size();
        output.telemetry.fps =
            static_cast<double>(processed_frames + 1) /
            std::max(0.001, elapsed_ms(pipeline_start_ns, predict_end_ns) / 1000.0);

        renderer_->render(output);
        const auto render_end_ns = now_ns();
        output.telemetry.render_ms = elapsed_ms(render_start_ns, render_end_ns);
        output.telemetry.total_ms = elapsed_ms(process_start_ns, render_end_ns);

        benchmark_sink_->on_sample(output.telemetry);
        dataset_recorder_->record(output);
        processed_frames += 1;

        if (max_frames > 0 && processed_frames >= max_frames) {
            break;
        }
    }

    queue.shutdown();
    if (capture_thread.joinable()) {
        capture_thread.join();
    }

    source_->close();
    renderer_->shutdown();
    benchmark_sink_->flush();
    dataset_recorder_->flush();

    Logger::instance().log(
        LogLevel::Info,
        "Pipeline completed: processed_frames=" + std::to_string(processed_frames) +
            " dropped_frames=" + std::to_string(dropped_frames.load(std::memory_order_relaxed)) +
            " capture_finished=" + (capture_finished.load(std::memory_order_acquire) ? std::string("true")
                                                                                     : std::string("false")));
    return 0;
}

}  // namespace rtcv
