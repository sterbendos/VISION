import os
import csv
import threading
import cv2
from rtcv.core.interfaces import IBenchmarkSink, IDatasetRecorder
from rtcv.core.types import TelemetrySnapshot, PipelineOutput

class CsvBenchmarkLogger(IBenchmarkSink):
    def __init__(self, output_path: str):
        self.output_path = output_path
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        self.file = open(self.output_path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow([
            "frame_id", "capture_ms", "detect_ms", "track_ms", "predict_ms", "render_ms",
            "total_ms", "fps", "detection_count", "track_count", "dropped_frames", "queue_depth"
        ])
        self.mutex = threading.Lock()

    def on_sample(self, telemetry: TelemetrySnapshot) -> None:
        with self.mutex:
            if not self.file.closed:
                self.writer.writerow([
                    telemetry.frame_id,
                    telemetry.capture_ms,
                    telemetry.detect_ms,
                    telemetry.track_ms,
                    telemetry.predict_ms,
                    telemetry.render_ms,
                    telemetry.total_ms,
                    telemetry.fps,
                    telemetry.detection_count,
                    telemetry.track_count,
                    telemetry.dropped_frames,
                    telemetry.queue_depth
                ])

    def flush(self) -> None:
        with self.mutex:
            if not self.file.closed:
                self.file.flush()

    def close(self) -> None:
        with self.mutex:
            if not self.file.closed:
                self.file.close()

    def __del__(self):
        try:
            self.close()
        except:
            pass


class CsvDatasetRecorder(IDatasetRecorder):
    def __init__(self, output_dir: str, enabled: bool):
        self.output_dir = output_dir
        self.enabled = enabled
        self.mutex = threading.Lock()
        self.file = None
        self.writer = None
        if self.enabled:
            os.makedirs(os.path.join(self.output_dir, "frames"), exist_ok=True)
            self.file = open(os.path.join(self.output_dir, "manifest.csv"), "w", newline="", encoding="utf-8")
            self.writer = csv.writer(self.file)
            self.writer.writerow(["frame_id", "image_path", "track_count", "detection_count"])

    def record(self, output: PipelineOutput) -> None:
        if not self.enabled:
            return
        image_name = f"{output.frame.frame_id:08d}.png"
        image_path = os.path.join(self.output_dir, "frames", image_name)
        # Using forward slashes for consistency in cross-platform paths
        normalized_path = image_path.replace("\\", "/")
        
        cv2.imwrite(image_path, output.frame.image)
        
        with self.mutex:
            if self.writer and not self.file.closed:
                self.writer.writerow([
                    output.frame.frame_id,
                    normalized_path,
                    len(output.tracks),
                    len(output.detections)
                ])

    def flush(self) -> None:
        with self.mutex:
            if self.file and not self.file.closed:
                self.file.flush()

    def close(self) -> None:
        with self.mutex:
            if self.file and not self.file.closed:
                self.file.close()

    def __del__(self):
        try:
            self.close()
        except:
            pass
