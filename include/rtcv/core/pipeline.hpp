#pragma once

#include <memory>
#include <optional>

#include "rtcv/core/config.hpp"
#include "rtcv/core/interfaces.hpp"

namespace rtcv {

class Pipeline {
  public:
    Pipeline(
        std::shared_ptr<ConfigManager> config,
        std::unique_ptr<IFrameSource> source,
        std::unique_ptr<IDetector> detector,
        std::unique_ptr<ITracker> tracker,
        std::unique_ptr<IPredictor> predictor,
        std::unique_ptr<IRenderer> renderer,
    std::unique_ptr<IMouseActuator> mouse_actuator,

    int run();

  private:
    std::shared_ptr<ConfigManager> config_;
    std::unique_ptr<IFrameSource> source_;
    std::unique_ptr<IDetector> detector_;
    std::unique_ptr<ITracker> tracker_;
    std::unique_ptr<IPredictor> predictor_;
    std::unique_ptr<IRenderer> renderer_;
    std::unique_ptr<IMouseActuator> mouse_actuator_;
    std::unique_ptr<IBenchmarkSink> benchmark_sink_;
    std::unique_ptr<IDatasetRecorder> dataset_recorder_;
};

}  // namespace rtcv
