import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Tuple, Deque
from collections import deque
import numpy as np

def now_ns() -> int:
    return time.perf_counter_ns()

class DetectionClass(IntEnum):
    Humanoid = 0
    Head = 1
    Torso = 2
    Unknown = 255

@dataclass
class FramePacket:
    frame_id: int = 0
    timestamp_ns: int = 0
    image: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 3), dtype=np.uint8))
    source_size: Tuple[int, int] = (0, 0)
    capture_fps: float = 0.0
    source_tag: str = ""
    source_origin: Tuple[int, int] = (0, 0)
    original_size: Tuple[int, int] = (0, 0)

@dataclass
class Detection:
    class_id: DetectionClass = DetectionClass.Unknown
    label: str = "unknown"
    confidence: float = 0.0
    bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0) # (x, y, w, h)

    def center(self) -> Tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w * 0.5, y + h * 0.5)

@dataclass
class TrackState:
    track_id: int = -1
    last_detection: Detection = field(default_factory=Detection)
    smoothed_bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0) # (x, y, w, h)
    velocity: Tuple[float, float] = (0.0, 0.0)
    acceleration: Tuple[float, float] = (0.0, 0.0)
    last_timestamp_ns: int = 0
    age: int = 0
    hits: int = 0
    missed: int = 0
    confirmed: bool = False
    confidence: float = 0.0
    history: Deque[Tuple[float, float]] = field(default_factory=deque)

@dataclass
class Prediction:
    track_id: int = -1
    future_center: Tuple[float, float] = (0.0, 0.0)
    future_bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0) # (x, y, w, h)
    horizon_seconds: float = 0.0
    confidence: float = 0.0
    angular_delta_deg_x: float = 0.0
    angular_delta_deg_y: float = 0.0
    path: List[Tuple[float, float]] = field(default_factory=list)

@dataclass
class TelemetrySnapshot:
    frame_id: int = 0
    capture_ms: float = 0.0
    detect_ms: float = 0.0
    track_ms: float = 0.0
    predict_ms: float = 0.0
    render_ms: float = 0.0
    total_ms: float = 0.0
    fps: float = 0.0
    detection_count: int = 0
    track_count: int = 0
    dropped_frames: int = 0
    queue_depth: int = 0

@dataclass
class PipelineOutput:
    frame: FramePacket = field(default_factory=FramePacket)
    detections: List[Detection] = field(default_factory=list)
    tracks: List[TrackState] = field(default_factory=list)
    predictions: List[Prediction] = field(default_factory=list)
    telemetry: TelemetrySnapshot = field(default_factory=TelemetrySnapshot)
