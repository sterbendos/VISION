import cv2
import numpy as np
from rtcv.core.interfaces import IRenderer
from rtcv.core.types import PipelineOutput
from rtcv.modules.rendering.overlay import FOVOverlay

class StandaloneRenderer(IRenderer):
    def __init__(self, window_name: str, enabled: bool, telemetry_mode: bool,
                 fov_radius: float = 150.0, smooth_factor: float = 0.25, max_step: float = 20.0,
                 deadzone_pixels: float = 8.0, confidence_threshold: float = 0.5,
                 screen_overlay: bool = True, glide_duration: float = 0.5, offset_x: float = 0.0, offset_y: float = 0.0):
        self.window_name = window_name
        self.enabled = enabled
        self.telemetry_mode = telemetry_mode
        self.fov_radius = fov_radius
        self.smooth_factor = smooth_factor
        self.max_step = max_step
        self.deadzone_pixels = deadzone_pixels
        self.confidence_threshold = confidence_threshold
        
        # Initialize screen overlay
        self.overlay = None
        if screen_overlay:
            self.overlay = FOVOverlay(self.fov_radius)
            self.overlay.start()

        if self.enabled:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            # Create trackbars for on-the-fly adjustment
            cv2.createTrackbar("FOV Radius", self.window_name, int(self.fov_radius), 500, lambda x: None)
            cv2.createTrackbar("Sensitivity %", self.window_name, int(self.smooth_factor * 100), 100, lambda x: None)
            cv2.createTrackbar("Max Step", self.window_name, int(self.max_step), 100, lambda x: None)
            cv2.createTrackbar("Deadzone", self.window_name, int(self.deadzone_pixels), 50, lambda x: None)
            cv2.createTrackbar("Min Conf %", self.window_name, int(self.confidence_threshold * 100), 100, lambda x: None)
            # Glide duration (ms) and signed pixel offsets for quick tuning
            cv2.createTrackbar("Glide ms", self.window_name, int(glide_duration * 1000), 2000, lambda x: None)
            cv2.createTrackbar("Offset X", self.window_name, int(offset_x + 200), 400, lambda x: None)
            cv2.createTrackbar("Offset Y", self.window_name, int(offset_y + 200), 400, lambda x: None)

    def name(self) -> str:
        return "standalone_renderer"

    def render(self, output: PipelineOutput) -> None:
        fov_r = int(self.fov_radius)
        if self.enabled:
            try:
                val = cv2.getTrackbarPos("FOV Radius", self.window_name)
                if val >= 0:
                    fov_r = val
            except Exception:
                pass
                
        if self.overlay:
            # Send window coordinates to overlay
            orig_x, orig_y = output.frame.source_origin
            orig_w, orig_h = output.frame.original_size
            cx = orig_x + (orig_w // 2)
            cy = orig_y + (orig_h // 2)
            self.overlay.update_fov(fov_r, cx, cy)

        if not self.enabled:
            return

        canvas = output.frame.image.copy()

        # Draw FOV Circle
        h_img, w_img = canvas.shape[:2]
        center = (int(w_img / 2), int(h_img / 2))
        fov_r = int(self.fov_radius)
        if fov_r > 0:
            cv2.circle(canvas, center, fov_r, (0, 255, 255), 1, cv2.LINE_AA)

        # Draw Detections
        for detection in output.detections:
            x, y, w, h = detection.bbox
            pt1 = (int(x), int(y))
            pt2 = (int(x + w), int(y + h))
            cv2.rectangle(canvas, pt1, pt2, (0, 180, 255), 2, cv2.LINE_AA)
            
            text = f"{detection.label} {detection.confidence:.2f}"
            cv2.putText(
                canvas,
                text,
                (int(x), int(y) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 180, 255),
                1,
                cv2.LINE_AA
            )

        # Draw Tracks
        for track in output.tracks:
            color = (80, 255, 120) if track.confirmed else (140, 140, 140)
            x, y, w, h = track.smoothed_bbox
            pt1 = (int(x), int(y))
            pt2 = (int(x + w), int(y + h))
            cv2.rectangle(canvas, pt1, pt2, color, 2, cv2.LINE_AA)
            
            text = f"T{track.track_id:03d} v({track.velocity[0]:.1f},{track.velocity[1]:.1f})"
            cv2.putText(
                canvas,
                text,
                (int(x), int(y + h) + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA
            )

            # History path
            history = list(track.history)
            for idx in range(1, len(history)):
                pt_prev = (int(history[idx - 1][0]), int(history[idx - 1][1]))
                pt_curr = (int(history[idx][0]), int(history[idx][1]))
                cv2.line(canvas, pt_prev, pt_curr, color, 1, cv2.LINE_AA)

        # Draw Predictions
        for prediction in output.predictions:
            path = prediction.path
            for idx in range(1, len(path)):
                pt_prev = (int(path[idx - 1][0]), int(path[idx - 1][1]))
                pt_curr = (int(path[idx][0]), int(path[idx][1]))
                cv2.line(canvas, pt_prev, pt_curr, (255, 180, 0), 2, cv2.LINE_AA)
                
            future_pt = (int(prediction.future_center[0]), int(prediction.future_center[1]))
            cv2.circle(canvas, future_pt, 4, (255, 180, 0), -1, cv2.LINE_AA)

        # Telemetry HUD
        if self.telemetry_mode:
            # Filled black rectangle
            cv2.rectangle(canvas, (12, 12), (402, 124), (10, 10, 10), cv2.FILLED)
            
            # Text lines
            line1 = f"frame={output.telemetry.frame_id} fps={output.telemetry.fps:.1f} total={output.telemetry.total_ms:.2f}ms"
            cv2.putText(canvas, line1, (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            
            line2 = f"capture={output.telemetry.capture_ms:.2f} detect={output.telemetry.detect_ms:.2f} track={output.telemetry.track_ms:.2f} predict={output.telemetry.predict_ms:.2f} render={output.telemetry.render_ms:.2f}"
            cv2.putText(canvas, line2, (24, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1, cv2.LINE_AA)
            
            line3 = f"detections={output.telemetry.detection_count} tracks={output.telemetry.track_count} dropped={output.telemetry.dropped_frames} queue={output.telemetry.queue_depth}"
            cv2.putText(canvas, line3, (24, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1, cv2.LINE_AA)
            
            line4 = "Research-only visualization window"
            cv2.putText(canvas, line4, (24, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 220, 255), 1, cv2.LINE_AA)

        cv2.imshow(self.window_name, canvas)
        cv2.waitKey(1)

    def shutdown(self) -> None:
        if self.overlay:
            self.overlay.stop()
        if self.enabled:
            cv2.destroyWindow(self.window_name)
