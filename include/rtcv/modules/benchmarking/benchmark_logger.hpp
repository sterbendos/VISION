#pragma once

#include <filesystem>
#include <fstream>
#include <mutex>

#include "rtcv/core/interfaces.hpp"

namespace rtcv {

class CsvBenchmarkLogger final : public IBenchmarkSink {
  public:
    explicit CsvBenchmarkLogger(std::filesystem::path output_path);
    ~CsvBenchmarkLogger() override;

    void on_sample(const TelemetrySnapshot& telemetry) override;
    void flush() override;

  private:
    std::filesystem::path output_path_;
    std::ofstream stream_;
    std::mutex mutex_;
};

class CsvDatasetRecorder final : public IDatasetRecorder {
  public:
    CsvDatasetRecorder(std::filesystem::path output_dir, bool enabled);
    ~CsvDatasetRecorder() override;

    void record(const PipelineOutput& output) override;
    void flush() override;

  private:
    bool enabled_ {false};
    std::filesystem::path output_dir_;
    std::ofstream manifest_;
    std::mutex mutex_;
};

}  // namespace rtcv
