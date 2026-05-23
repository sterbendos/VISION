import os

class ReplayAnalyzer:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir

    def write_summary(self) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        summary_path = os.path.join(self.output_dir, "replay_summary.txt")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("Replay analysis artifacts are written to this directory.\n")
            f.write("Use benchmarks/metrics.csv and the Streamlit dashboard for deeper inspection.\n")
