import cv2
import numpy as np
from rtcv.core.interfaces import IRenderer
from rtcv.core.types import PipelineOutput

class TrainingArenaRenderer(IRenderer):
    def __init__(self, window_name: str, enabled: bool, telemetry_mode: bool, overlay_assist: bool,
                 fov_radius: float = 150.0, smooth_factor: float = 0.25, max_step: float = 20.0,
                 deadzone_pixels: float = 8.0, confidence_threshold: float = 0.5):
        self.window_name = window_name
        self.enabled = enabled
        self.telemetry_mode = telemetry_mode
        self.overlay_assist = overlay_assist
        self.fov_radius = fov_radius
        self.smooth_factor = smooth_factor
        self.max_step = max_step
        self.deadzone_pixels = deadzone_pixels
        self.confidence_threshold = confidence_threshold

        if self.enabled:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            # Create trackbars for on-the-fly adjustment
            cv2.createTrackbar("FOV Radius", self.window_name, int(self.fov_radius), 500, lambda x: None)
            cv2.createTrackbar("Sensitivity %", self.window_name, int(self.smooth_factor * 100), 100, lambda x: None)
            cv2.createTrackbar("Max Step", self.window_name, int(self.max_step), 100, lambda x: None)
            cv2.createTrackbar("Deadzone", self.window_name, int(self.deadzone_pixels), 50, lambda x: None)
            cv2.createTrackbar("Min Conf %", self.window_name, int(self.confidence_threshold * 100), 100, lambda x: None)

    def name(self) -> str:
        return "training_arena_renderer"

    def render(self, output: PipelineOutput) -> None:
        if not self.enabled:
            return

        canvas = output.frame.image.copy()
        h, w = canvas.shape[:2]
        center = (int(w / 2), int(h / 2))

        # Central Crosshair Reticle
        cv2.drawMarker(canvas, center, (240, 240, 240), cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
        
        # Dynamic FOV circle based on trackbar
        try:
            fov_r = cv2.getTrackbarPos("FOV Radius", self.window_name)
            if fov_r > 0:
                cv2.circle(canvas, center, fov_r, (120, 180, 255), 1, cv2.LINE_AA)
        except Exception:
            cv2.circle(canvas, center, int(self.fov_radius), (120, 180, 255), 1, cv2.LINE_AA)

        # Dynamic Aim Assist Line
        if self.overlay_assist:
            if len(output.predictions) > 0:
                prediction = output.predictions[0]
                target_cx, target_cy = prediction.future_center
                target_pt = (int(target_cx), int(target_cy))
                
                # Draw green aim assist line
                cv2.line(canvas, center, target_pt, (80, 255, 120), 2, cv2.LINE_AA)
                cv2.circle(canvas, target_pt, 10, (80, 255, 120), 2, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    "Predicted target",
                    (target_pt[0] + 12, target_pt[1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (80, 255, 120),
                    1,
                    cv2.LINE_AA
                )
            elif len(output.detections) > 0:
                detection = output.detections[0]
                target_cx, target_cy = detection.center()
                target_pt = (int(target_cx), int(target_cy))
                
                # Draw orange/blue aim assist line
                cv2.line(canvas, center, target_pt, (220, 120, 30), 2, cv2.LINE_AA)
                cv2.circle(canvas, target_pt, 8, (220, 120, 30), 2, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    "Detected target",
                    (target_pt[0] + 10, target_pt[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (220, 120, 30),
                    1,
                    cv2.LINE_AA
                )

        # Draw Detections
        for detection in output.detections:
            x, y, w_box, h_box = detection.bbox
            pt1 = (int(x), int(y))
            pt2 = (int(x + w_box), int(y + h_box))
            cv2.rectangle(canvas, pt1, pt2, (0, 180, 255), 2, cv2.LINE_AA)

        # Training Arena Mode Telemetry HUD
        if self.telemetry_mode:
            # Filled black box
            cv2.rectangle(canvas, (12, 12), (432, 144), (10, 10, 10), cv2.FILLED)
            
            # Title
            cv2.putText(canvas, "TRAINING ARENA MODE", (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 230, 255), 1, cv2.LINE_AA)
            
            # Text lines
            line1 = f"frame={output.telemetry.frame_id} fps={output.telemetry.fps:.1f} total={output.telemetry.total_ms:.2f}ms"
            cv2.putText(canvas, line1, (24, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
            
            line2 = f"detect={output.telemetry.detect_ms:.2f}ms track={output.telemetry.track_ms:.2f}ms predict={output.telemetry.predict_ms:.2f}ms render={output.telemetry.render_ms:.2f}ms"
            cv2.putText(canvas, line2, (24, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 220), 1, cv2.LINE_AA)
            
            line3 = f"targets={output.telemetry.detection_count} tracks={output.telemetry.track_count} dropped={output.telemetry.dropped_frames}"
            cv2.putText(canvas, line3, (24, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 220), 1, cv2.LINE_AA)
            
            line4 = "Assist: ON" if self.overlay_assist else "Assist: OFF"
            assist_color = (100, 255, 140) if self.overlay_assist else (180, 180, 180)
            cv2.putText(canvas, line4, (24, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, assist_color, 1, cv2.LINE_AA)

        cv2.imshow(self.window_name, canvas)
        cv2.waitKey(1)

    def shutdown(self) -> None:
        if self.enabled:
            cv2.destroyWindow(self.window_name)
