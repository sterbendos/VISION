import numpy as np
from collections import deque
from typing import List, Tuple
from rtcv.core.interfaces import ITracker
from rtcv.core.types import FramePacket, Detection, TrackState

def iou(box1: Tuple[float, float, float, float], box2: Tuple[float, float, float, float]) -> float:
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    
    inter_area = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
    if inter_area <= 0.0:
        return 0.0
        
    area1 = w1 * h1
    area2 = w2 * h2
    union_area = area1 + area2 - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0

class SimpleTracker(ITracker):
    def __init__(self, max_missed: int, min_iou: float, smoothing_alpha: float, history_size: int):
        self.max_missed = max_missed
        self.min_iou = min_iou
        self.smoothing_alpha = smoothing_alpha
        self.history_size = history_size
        self.tracks: List[TrackState] = []
        self.next_track_id = 0

    def name(self) -> str:
        return "simple_tracker"

    def _update_kinematics(self, track: TrackState, new_center: Tuple[float, float], timestamp_ns: int) -> None:
        if len(track.history) > 0:
            prev_center = track.history[-1]
            prev_velocity = track.velocity
            
            if track.last_timestamp_ns > 0:
                dt_seconds = max(1, timestamp_ns - track.last_timestamp_ns) / 1.0e9
            else:
                dt_seconds = 1.0 / 60.0
                
            dx = new_center[0] - prev_center[0]
            dy = new_center[1] - prev_center[1]
            
            dt_clamped = max(1.0e-3, dt_seconds)
            vx = dx / dt_clamped
            vy = dy / dt_clamped
            track.velocity = (vx, vy)
            
            ax = (vx - prev_velocity[0]) / dt_clamped
            ay = (vy - prev_velocity[1]) / dt_clamped
            track.acceleration = (ax, ay)

        track.history.append(new_center)
        while len(track.history) > self.history_size:
            track.history.popleft()
        track.last_timestamp_ns = timestamp_ns

    def update(self, frame: FramePacket, detections: List[Detection]) -> List[TrackState]:
        # Decay existing tracks
        for track in self.tracks:
            track.age += 1
            track.missed += 1
            track.confidence *= 0.94

        # Generate candidates matching
        candidates = []
        for track_idx, track in enumerate(self.tracks):
            for det_idx, det in enumerate(detections):
                score = iou(track.smoothed_bbox, det.bbox)
                if score >= self.min_iou:
                    candidates.append((track_idx, det_idx, score))

        # Sort candidates by score descending
        candidates.sort(key=lambda x: x[2], reverse=True)

        matched_tracks = [False] * len(self.tracks)
        matched_detections = [False] * len(detections)

        for track_idx, det_idx, score in candidates:
            if matched_tracks[track_idx] or matched_detections[det_idx]:
                continue

            track = self.tracks[track_idx]
            det = detections[det_idx]
            center = det.center()

            self._update_kinematics(track, center, frame.timestamp_ns)
            track.last_detection = det
            
            # Smooth bounding box
            tx, ty, tw, th = track.smoothed_bbox
            dx, dy, dw, dh = det.bbox
            alpha = self.smoothing_alpha
            track.smoothed_bbox = (
                tx * (1.0 - alpha) + dx * alpha,
                ty * (1.0 - alpha) + dy * alpha,
                tw * (1.0 - alpha) + dw * alpha,
                th * (1.0 - alpha) + dh * alpha
            )
            
            track.hits += 1
            track.missed = 0
            track.confirmed = track.hits >= 2
            track.confidence = min(1.0, track.confidence * 0.5 + det.confidence * 0.5)

            matched_tracks[track_idx] = True
            matched_detections[det_idx] = True

        # Create new tracks for unmatched detections
        for det_idx, det in enumerate(detections):
            if matched_detections[det_idx]:
                continue

            track = TrackState(
                track_id=self.next_track_id,
                last_detection=det,
                smoothed_bbox=det.bbox,
                hits=1,
                age=1,
                missed=0,
                confirmed=False,
                confidence=det.confidence
            )
            self.next_track_id += 1
            self._update_kinematics(track, det.center(), frame.timestamp_ns)
            self.tracks.append(track)

        # Remove stale tracks
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        
        return self.tracks
