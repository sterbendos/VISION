import threading
import time
from typing import Optional
from rtcv.core.config import ConfigManager
from rtcv.core.interfaces import (
    IFrameSource, IDetector, ITracker, IPredictor, IRenderer,
    IMouseActuator, IBenchmarkSink, IDatasetRecorder
)
from rtcv.core.types import FramePacket, PipelineOutput, TelemetrySnapshot, now_ns
from rtcv.utils.logger import Logger, LogLevel
import queue

class BoundedQueue:
    def __init__(self, maxsize: int):
        self._queue = queue.Queue(maxsize=maxsize)
        self._shutdown = False
        self._lock = threading.Lock()

    def try_push(self, item: FramePacket) -> bool:
        with self._lock:
            if self._shutdown:
                return False
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            return False

    def wait_pop(self) -> Optional[FramePacket]:
        while True:
            with self._lock:
                if self._shutdown and self._queue.empty():
                    return None
            try:
                # Use a small timeout to allow checking shutdown state
                return self._queue.get(block=True, timeout=0.05)
            except queue.Empty:
                continue

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown = True

    def qsize(self) -> int:
        return self._queue.qsize()


def elapsed_ms(start_ns: int, end_ns: int) -> float:
    return float(end_ns - start_ns) / 1.0e6


class Pipeline:
    def __init__(
        self,
        config: ConfigManager,
        source: IFrameSource,
        detector: IDetector,
        tracker: ITracker,
        predictor: IPredictor,
        renderer: IRenderer,
        mouse_actuator: Optional[IMouseActuator] = None,
        benchmark_sink: Optional[IBenchmarkSink] = None,
        dataset_recorder: Optional[IDatasetRecorder] = None
    ):
        self.config = config
        self.source = source
        self.detector = detector
        self.tracker = tracker
        self.predictor = predictor
        self.renderer = renderer
        self.mouse_actuator = mouse_actuator
        self.benchmark_sink = benchmark_sink
        self.dataset_recorder = dataset_recorder

    def run(self) -> int:
        if not self.source.open():
            Logger.instance().log(LogLevel.Error, f"Failed to open frame source: {self.source.name()}")
            return 1

        max_frames = self.config.value_or("runtime.max_frames", 1000)
        queue_capacity = self.config.value_or("runtime.capture_queue_capacity", 4)
        frame_skip = self.config.value_or("runtime.frame_skip", 0)
        reload_interval = self.config.value_or("runtime.reload_interval_frames", 120)

        q = BoundedQueue(max(1, queue_capacity))
        capture_finished = threading.Event()
        dropped_frames = 0
        dropped_lock = threading.Lock()

        def capture_worker():
            nonlocal dropped_frames
            while True:
                frame = FramePacket()
                success = self.source.read(frame)
                if not success:
                    break

                if frame_skip > 0 and (frame.frame_id % (frame_skip + 1)) != 0:
                    continue

                pushed = q.try_push(frame)
                if not pushed:
                    with dropped_lock:
                        dropped_frames += 1

                if max_frames > 0 and (frame.frame_id + 1) >= max_frames:
                    break

            capture_finished.set()
            q.shutdown()

        capture_thread = threading.Thread(target=capture_worker, name="CaptureThread", daemon=True)
        capture_thread.start()

        pipeline_start_ns = now_ns()
        processed_frames = 0

        try:
            while True:
                packet = q.wait_pop()
                if packet is None:
                    break

                process_start_ns = now_ns()
                frame = packet

                if reload_interval > 0 and processed_frames > 0 and processed_frames % reload_interval == 0:
                    if self.config.reload_if_changed():
                        Logger.instance().log(LogLevel.Info, "Reloaded configuration from disk")

                detect_start_ns = now_ns()
                detections = self.detector.detect(frame)
                detect_end_ns = now_ns()

                tracks = self.tracker.update(frame, detections)
                track_end_ns = now_ns()

                predictions = self.predictor.predict(frame, tracks)
                predict_end_ns = now_ns()

                output = PipelineOutput()
                output.frame = frame
                output.detections = detections
                output.tracks = tracks
                output.predictions = predictions

                if self.mouse_actuator:
                    self.mouse_actuator.act(output)

                render_start_ns = now_ns()
                output.telemetry.frame_id = output.frame.frame_id
                output.telemetry.capture_ms = elapsed_ms(output.frame.timestamp_ns, process_start_ns)
                output.telemetry.detect_ms = elapsed_ms(detect_start_ns, detect_end_ns)
                output.telemetry.track_ms = elapsed_ms(detect_end_ns, track_end_ns)
                output.telemetry.predict_ms = elapsed_ms(track_end_ns, predict_end_ns)
                output.telemetry.detection_count = len(output.detections)
                output.telemetry.track_count = len(output.tracks)
                
                with dropped_lock:
                    output.telemetry.dropped_frames = dropped_frames
                output.telemetry.queue_depth = q.qsize()
                
                output.telemetry.fps = float(processed_frames + 1) / max(
                    0.001, elapsed_ms(pipeline_start_ns, predict_end_ns) / 1000.0
                )

                self.renderer.render(output)
                render_end_ns = now_ns()
                output.telemetry.render_ms = elapsed_ms(render_start_ns, render_end_ns)
                output.telemetry.total_ms = elapsed_ms(process_start_ns, render_end_ns)

                if self.benchmark_sink:
                    self.benchmark_sink.on_sample(output.telemetry)
                if self.dataset_recorder:
                    self.dataset_recorder.record(output)

                processed_frames += 1

                if max_frames > 0 and processed_frames >= max_frames:
                    break
        finally:
            q.shutdown()
            if capture_thread.is_alive():
                capture_thread.join(timeout=1.0)

            self.source.close()
            self.renderer.shutdown()
            if self.benchmark_sink:
                self.benchmark_sink.flush()
                if hasattr(self.benchmark_sink, 'close'):
                    self.benchmark_sink.close()
            if self.dataset_recorder:
                self.dataset_recorder.flush()
                if hasattr(self.dataset_recorder, 'close'):
                    self.dataset_recorder.close()

            capture_completed_str = "true" if capture_finished.is_set() else "false"
            Logger.instance().log(
                LogLevel.Info,
                f"Pipeline completed: processed_frames={processed_frames} "
                f"dropped_frames={dropped_frames} capture_finished={capture_completed_str}"
            )

        return 0
