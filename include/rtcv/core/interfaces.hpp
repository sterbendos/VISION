#pragma once

#include <string>
#include <vector>

#include "rtcv/core/types.hpp"

namespace rtcv {

class IFrameSource {
  public:
    virtual ~IFrameSource() = default;
    [[nodiscard]] virtual std::string name() const = 0;
    virtual bool open() = 0;
    virtual bool read(FramePacket& frame) = 0;
    virtual void close() = 0;
};

class IDetector {
  public:
    virtual ~IDetector() = default;
    [[nodiscard]] virtual std::string name() const = 0;
    virtual std::vector<Detection> detect(const FramePacket& frame) = 0;
};

class ITracker {
  public:
    virtual ~ITracker() = default;
    [[nodiscard]] virtual std::string name() const = 0;
    virtual std::vector<TrackState> update(
        const FramePacket& frame,
        const std::vector<Detection>& detections) = 0;
};

class IPredictor {
  public:
    virtual ~IPredictor() = default;
    [[nodiscard]] virtual std::string name() const = 0;
    virtual std::vector<Prediction> predict(
        const FramePacket& frame,
        const std::vector<TrackState>& tracks) = 0;
};

class IRenderer {
  public:
    virtual ~IRenderer() = default;
    [[nodiscard]] virtual std::string name() const = 0;
    virtual void render(const PipelineOutput& output) = 0;
    virtual void shutdown() = 0;
};

class IBenchmarkSink {
  public:
    virtual ~IBenchmarkSink() = default;
    virtual void on_sample(const TelemetrySnapshot& telemetry) = 0;
    virtual void flush() = 0;
};

class IMouseActuator {
  public:
    virtual ~IMouseActuator() = default;
    virtual void act(const PipelineOutput& output) = 0;
};

class IDatasetRecorder {
  public:
    virtual ~IDatasetRecorder() = default;
    virtual void record(const PipelineOutput& output) = 0;
    virtual void flush() = 0;
};

}  // namespace rtcv
