from typing import List, Tuple
from rtcv.core.interfaces import IPredictor
from rtcv.core.types import FramePacket, TrackState, Prediction

class KalmanPredictor(IPredictor):
    def __init__(self, horizon_seconds: float, aggressiveness: float, hfov_deg: float, vfov_deg: float):
        self.horizon_seconds = horizon_seconds
        self.aggressiveness = aggressiveness
        self.hfov_deg = hfov_deg
        self.vfov_deg = vfov_deg

    def name(self) -> str:
        return "constant_accel_predictor"

    def predict(self, frame: FramePacket, tracks: List[TrackState]) -> List[Prediction]:
        predictions: List[Prediction] = []
        
        h, w = frame.image.shape[:2]
        frame_center = (w * 0.5, h * 0.5)

        for track in tracks:
            if not track.confirmed:
                continue

            current_center = track.last_detection.center()
            vx, vy = track.velocity
            ax, ay = track.acceleration
            hz = self.horizon_seconds
            aggr = self.aggressiveness

            # future_center = current_center + v * t * aggr + 0.5 * a * t^2
            future_cx = current_center[0] + (vx * hz * aggr) + (ax * 0.5 * hz * hz)
            future_cy = current_center[1] + (vy * hz * aggr) + (ay * 0.5 * hz * hz)
            future_center = (future_cx, future_cy)

            # future_bbox centered on future_center
            bx, by, bw, bh = track.smoothed_bbox
            future_bbox = (
                future_cx - bw * 0.5,
                future_cy - bh * 0.5,
                bw,
                bh
            )

            # confidence = track.confidence - track.missed * 0.05
            confidence = max(0.0, min(1.0, track.confidence - track.missed * 0.05))

            # angular delta
            dx = future_cx - frame_center[0]
            dy = future_cy - frame_center[1]
            angular_delta_deg_x = (dx / max(1, w)) * self.hfov_deg
            angular_delta_deg_y = (dy / max(1, h)) * self.vfov_deg

            # steps path
            path = []
            steps = 6
            for step in range(1, steps + 1):
                step_horizon = hz * (step / float(steps))
                step_cx = current_center[0] + (vx * step_horizon * aggr) + (ax * 0.5 * step_horizon * step_horizon)
                step_cy = current_center[1] + (vy * step_horizon * aggr) + (ay * 0.5 * step_horizon * step_horizon)
                path.append((step_cx, step_cy))

            predictions.append(Prediction(
                track_id=track.track_id,
                future_center=future_center,
                future_bbox=future_bbox,
                horizon_seconds=hz,
                confidence=confidence,
                angular_delta_deg_x=angular_delta_deg_x,
                angular_delta_deg_y=angular_delta_deg_y,
                path=path
            ))

        return predictions
