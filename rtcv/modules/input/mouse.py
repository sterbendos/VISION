import sys
import math
import time
from typing import Tuple, Optional
from rtcv.core.interfaces import IMouseActuator
from rtcv.core.types import PipelineOutput
from rtcv.utils.logger import Logger, LogLevel
import cv2

# Import ctypes only on Windows
if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    def get_cursor_pos() -> Tuple[int, int]:
        pt = wintypes.POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return (pt.x, pt.y)
        return (0, 0)

    def set_cursor_pos(x: int, y: int) -> None:
        ctypes.windll.user32.SetCursorPos(x, y)

    def get_screen_size() -> Tuple[int, int]:
        w = ctypes.windll.user32.GetSystemMetrics(0)  # SM_CXSCREEN
        h = ctypes.windll.user32.GetSystemMetrics(1)  # SM_CYSCREEN
        return (w, h)
else:
    def get_cursor_pos() -> Tuple[int, int]:
        return (0, 0)

    def set_cursor_pos(x: int, y: int) -> None:
        pass

    def get_screen_size() -> Tuple[int, int]:
        return (1920, 1080)


class MouseAimController(IMouseActuator):
    def __init__(self, enabled: bool, mode: str, serial_port: str, baudrate: int,
                 smooth_factor: float, confidence_threshold: float, deadzone_pixels: float,
                 fov_radius: float = 150.0, max_step: float = 20.0,
                 glide_duration: float = 0.5, offset_x: float = 0.0, offset_y: float = 0.0):
        self.enabled = enabled
        self.mode = mode.lower()  # "software" or "hardware"
        self.serial_port = serial_port
        self.baudrate = baudrate
        self.smooth_factor = max(0.0, min(1.0, smooth_factor))
        self.confidence_threshold = max(0.0, confidence_threshold)
        self.deadzone_pixels = max(0.0, deadzone_pixels)
        self.fov_radius = max(0.0, fov_radius)
        self.max_step = max(1.0, max_step)

        self.serial_conn = None
        self._serial_failed = False
        self.window_name = None  # Updated by runner/renderer to enable trackbars

        # --- Glide state ---
        # Locked target position in absolute screen coords
        self._target_x: Optional[float] = None
        self._target_y: Optional[float] = None
        # The locked track ID — we prefer to stick to one track once acquired
        self._locked_track_id: Optional[int] = None
        # Sub-pixel accumulator so fractional movement is never lost
        self._accum_x: float = 0.0
        self._accum_y: float = 0.0
        # Timestamp when this target was first acquired
        self._acquire_time: float = 0.0
        # How long (seconds) to ease into the target
        self._glide_duration: float = max(0.0, glide_duration)
        # Manual pixel offsets to tune alignment (screen pixels)
        self._offset_x: float = float(offset_x)
        self._offset_y: float = float(offset_y)

        if self.enabled and self.mode == "hardware":
            self._init_serial()

    def _init_serial(self) -> None:
        try:
            import serial
            self.serial_conn = serial.Serial(self.serial_port, self.baudrate, timeout=0.01)
            Logger.instance().log(LogLevel.Info, f"Mouse HID Serial connected on {self.serial_port} ({self.baudrate})")
            self._serial_failed = False
        except Exception as e:
            Logger.instance().log(LogLevel.Error, f"Failed to initialize serial port {self.serial_port}: {e}. Falling back to software mode.")
            self._serial_failed = True
            self.mode = "software"

    def name(self) -> str:
        return "mouse_aim_controller"

    def _update_from_trackbars(self) -> None:
        """Read live slider adjustments from OpenCV window if it exists."""
        if not self.window_name:
            return
        try:
            if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                return
        except Exception:
            return
        try:
            val = cv2.getTrackbarPos("FOV Radius", self.window_name)
            if val >= 0:
                self.fov_radius = float(val)
            val = cv2.getTrackbarPos("Sensitivity %", self.window_name)
            if val >= 0:
                self.smooth_factor = float(val) / 100.0
            val = cv2.getTrackbarPos("Max Step", self.window_name)
            if val >= 1:
                self.max_step = float(val)
            val = cv2.getTrackbarPos("Deadzone", self.window_name)
            if val >= 0:
                self.deadzone_pixels = float(val)
            val = cv2.getTrackbarPos("Min Conf %", self.window_name)
            if val >= 0:
                self.confidence_threshold = float(val) / 100.0
            # Glide duration (ms)
            try:
                val = cv2.getTrackbarPos("Glide ms", self.window_name)
                if val >= 0:
                    self._glide_duration = float(val) / 1000.0
            except Exception:
                pass

            # Offset trackbars (stored as signed value: raw-200)
            try:
                ox = cv2.getTrackbarPos("Offset X", self.window_name)
                oy = cv2.getTrackbarPos("Offset Y", self.window_name)
                self._offset_x = float(ox - 200)
                self._offset_y = float(oy - 200)
            except Exception:
                pass
        except Exception:
            pass

    def _to_screen(self, px: float, py: float, output: PipelineOutput) -> Tuple[float, float]:
        """Convert a point in frame-pixel space to absolute screen coordinates."""
        frame_w, frame_h = output.frame.source_size
        orig_w, orig_h = output.frame.original_size
        origin_x, origin_y = output.frame.source_origin

        if orig_w > 0 and orig_h > 0 and (orig_w != frame_w or orig_h != frame_h):
            px = px * (orig_w / frame_w)
            py = py * (orig_h / frame_h)

        return origin_x + px + self._offset_x, origin_y + py + self._offset_y

    def _crosshair_screen(self, output: PipelineOutput) -> Tuple[float, float]:
        """Return the crosshair (frame center) in absolute screen coordinates."""
        frame_w, frame_h = output.frame.source_size
        orig_w, orig_h = output.frame.original_size
        origin_x, origin_y = output.frame.source_origin

        cx = frame_w / 2.0
        cy = frame_h / 2.0

        if orig_w > 0 and orig_h > 0 and (orig_w != frame_w or orig_h != frame_h):
            cx = cx * (orig_w / frame_w)
            cy = cy * (orig_h / frame_h)

        return origin_x + cx, origin_y + cy

    def act(self, output: PipelineOutput) -> None:
        if not self.enabled:
            return

        self._update_from_trackbars()

        # Only act during game capture or training simulation
        if output.frame.source_tag not in ("game_window", "training_arena"):
            return

        crosshair_x, crosshair_y = self._crosshair_screen(output)

        # Scale fov_radius from frame-pixel space → screen-pixel space
        frame_w, frame_h = output.frame.source_size
        orig_w, orig_h = output.frame.original_size
        if frame_w > 0 and orig_w > 0:
            fov_screen = self.fov_radius * (orig_w / frame_w)
        else:
            fov_screen = self.fov_radius

        # ------------------------------------------------------------------ #
        # 1. Find the best in-FOV target                                      #
        # ------------------------------------------------------------------ #
        best_target_x: Optional[float] = None
        best_target_y: Optional[float] = None
        best_track_id: Optional[int] = None
        best_dist = float("inf")

        # Prefer confirmed tracks
        for track in output.tracks:
            if not track.confirmed:
                continue
            if track.confidence < self.confidence_threshold:
                continue

            bx, by, bw, bh = track.smoothed_bbox
            # Aim at upper-body / head area (25% from top of bounding box)
            aim_px = bx + bw * 0.5
            aim_py = by + bh * 0.25
            sx, sy = self._to_screen(aim_px, aim_py, output)

            dist = math.hypot(sx - crosshair_x, sy - crosshair_y)
            if dist > fov_screen:
                continue  # Outside FOV circle

            # Sticky lock: if this is already our locked track, take it immediately
            if track.track_id == self._locked_track_id:
                best_target_x, best_target_y = sx, sy
                best_track_id = track.track_id
                best_dist = dist
                break

            if dist < best_dist:
                best_dist = dist
                best_target_x, best_target_y = sx, sy
                best_track_id = track.track_id

        # Fall back to raw detections if no confirmed track found
        if best_target_x is None:
            for det in output.detections:
                if det.confidence < self.confidence_threshold:
                    continue
                bx, by, bw, bh = det.bbox
                sx, sy = self._to_screen(bx + bw * 0.5, by + bh * 0.25, output)
                dist = math.hypot(sx - crosshair_x, sy - crosshair_y)
                if dist > fov_screen:
                    continue
                if dist < best_dist:
                    best_dist = dist
                    best_target_x, best_target_y = sx, sy
                    best_track_id = None

        # ------------------------------------------------------------------ #
        # 2. Update glide state                                               #
        # ------------------------------------------------------------------ #
        now = time.perf_counter()

        if best_target_x is None:
            # Lost target — clear lock
            self._locked_track_id = None
            self._target_x = None
            self._target_y = None
            return

        if self._locked_track_id != best_track_id or self._target_x is None:
            # New acquisition — reset glide clock and accumulators
            self._target_x = best_target_x
            self._target_y = best_target_y
            self._locked_track_id = best_track_id
            self._acquire_time = now
            self._accum_x = 0.0
            self._accum_y = 0.0
        else:
            # Same target — blend position update so we track movement without jumping
            blend = 0.25  # How quickly we follow a moving target (lower = smoother)
            self._target_x = self._target_x * (1.0 - blend) + best_target_x * blend
            self._target_y = self._target_y * (1.0 - blend) + best_target_y * blend

        # ------------------------------------------------------------------ #
        # 3. Compute per-frame glide step                                     #
        # ------------------------------------------------------------------ #
        curr_x, curr_y = get_cursor_pos()

        dx = self._target_x - curr_x
        dy = self._target_y - curr_y
        distance = math.hypot(dx, dy)

        if distance <= self.deadzone_pixels:
            return  # Already on target

        # Easing: t goes 0→1 over _glide_duration seconds
        elapsed = now - self._acquire_time
        t = min(elapsed / self._glide_duration, 1.0)
        # Quadratic ease-in: starts slow, speeds up — no snap at the beginning
        eased_t = t * t

        # Pull strength ramps from 50% → 100% of smooth_factor during the glide
        pull = self.smooth_factor * (0.5 + eased_t * 0.5)

        # Add accumulated sub-pixel remainder
        raw_dx = dx * pull + self._accum_x
        raw_dy = dy * pull + self._accum_y

        move_x = int(raw_dx)
        move_y = int(raw_dy)

        # Preserve fractional part for next frame
        self._accum_x = raw_dx - move_x
        self._accum_y = raw_dy - move_y

        # Clamp to max_step (prevents large jumps if target is far away)
        step_len = math.hypot(move_x, move_y)
        if step_len > self.max_step:
            scale = self.max_step / step_len
            move_x = int(move_x * scale)
            move_y = int(move_y * scale)

        if move_x == 0 and move_y == 0:
            return

        # ------------------------------------------------------------------ #
        # 4. Send movement                                                    #
        # ------------------------------------------------------------------ #
        if self.mode == "hardware" and self.serial_conn and not self._serial_failed:
            hx = max(-127, min(127, move_x))
            hy = max(-127, min(127, move_y))
            packet = f"{hx},{hy}\n".encode("utf-8")
            try:
                self.serial_conn.write(packet)
            except Exception as e:
                Logger.instance().log(LogLevel.Warning, f"Serial write failed: {e}. Reverting to software mode.")
                self._serial_failed = True
                self.mode = "software"

        if self.mode == "software" or self._serial_failed:
            mx = max(-int(self.max_step), min(int(self.max_step), move_x))
            my = max(-int(self.max_step), min(int(self.max_step), move_y))
            if mx == 0 and my == 0:
                return
            screen_w, screen_h = get_screen_size()
            new_x = max(0, min(screen_w - 1, curr_x + mx))
            new_y = max(0, min(screen_h - 1, curr_y + my))
            set_cursor_pos(new_x, new_y)

    def close(self) -> None:
        if self.serial_conn is not None:
            try:
                self.serial_conn.close()
            except Exception:
                pass
            self.serial_conn = None
