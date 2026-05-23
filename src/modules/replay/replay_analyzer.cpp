#include "rtcv/modules/replay/replay_analyzer.hpp"

#include <filesystem>
#include <fstream>
#include <utility>

namespace rtcv {

ReplayAnalyzer::ReplayAnalyzer(std::filesystem::path output_dir) : output_dir_(std::move(output_dir)) {}

void ReplayAnalyzer::write_summary() const {
    std::filesystem::create_directories(output_dir_);
    std::ofstream stream(output_dir_ / "replay_summary.txt");
    stream << "Replay analysis artifacts are written to this directory.\n";
    stream << "Use benchmarks/metrics.csv and the Streamlit dashboard for deeper inspection.\n";
}

}  // namespace rtcv
