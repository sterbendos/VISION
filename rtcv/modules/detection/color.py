import os
import time
import cv2
import numpy as np
from typing import List, Tuple
from rtcv.core.interfaces import IDetector
from rtcv.core.types import FramePacket, Detection, DetectionClass


def _contour_metrics(image_shape: Tuple[int, int], contour) -> dict:
    x, y, w, h = cv2.boundingRect(contour)
    frame_area = float(image_shape[0] * image_shape[1])
    bbox_area = float(max(1, w * h))
    contour_area = float(cv2.contourArea(contour))
    if contour_area <= 0.0:
        return None

    solidity = contour_area / bbox_area
    # Keep aspect as max/min (taller or wider shapes yield >1)
    aspect_ratio = max(w, h) / float(max(1, min(w, h)))
    bbox_ratio = bbox_area / frame_area
    perimeter = float(cv2.arcLength(contour, True))
    compactness = (perimeter * perimeter) / (4.0 * np.pi * contour_area)

    return {
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "area": bbox_area,
        "contour_area": contour_area,
        "solidity": solidity,
        "aspect_ratio": aspect_ratio,
        "bbox_ratio": bbox_ratio,
        "compactness": compactness,
    }


class ColorDetector(IDetector):
    def __init__(self, color_mode: str = "purple", confidence_threshold: float = 0.5):
        self.color_mode = color_mode.lower()
        self.confidence_threshold = confidence_threshold

        # Tighten the outline pass: keep the mask cleaner so we do less work downstream.
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        self.purple_lower = np.array([125, 60, 60], dtype=np.uint8)
        self.purple_upper = np.array([170, 255, 255], dtype=np.uint8)

        self.yellow_lower = np.array([20, 80, 80], dtype=np.uint8)
        self.yellow_upper = np.array([40, 255, 255], dtype=np.uint8)

        # Broadened red ranges to better capture game outlines (handles orange/red shifts)
        self.red_lower1 = np.array([0, 70, 60], dtype=np.uint8)
        self.red_upper1 = np.array([15, 255, 255], dtype=np.uint8)
        self.red_lower2 = np.array([165, 60, 60], dtype=np.uint8)
        self.red_upper2 = np.array([180, 255, 255], dtype=np.uint8)

        self.debug = os.environ.get("RTCV_DEBUG_DETECTION", "0") in ("1", "true", "True")
        self.debug_dir = os.environ.get("RTCV_DEBUG_DIR", "artifacts/debug_detection")

    def name(self) -> str:
        return "color_outline"

    def _build_mask(self, hsv: np.ndarray) -> np.ndarray:
        if self.color_mode == "yellow":
            mask = cv2.inRange(hsv, self.yellow_lower, self.yellow_upper)
        elif self.color_mode == "red":
            mask1 = cv2.inRange(hsv, self.red_lower1, self.red_upper1)
            mask2 = cv2.inRange(hsv, self.red_lower2, self.red_upper2)
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            mask = cv2.inRange(hsv, self.purple_lower, self.purple_upper)

        # One small clean-up pass is enough to preserve thin outlines while keeping it fast.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel, iterations=1)
        return mask

    def detect(self, frame: FramePacket) -> List[Detection]:
        image = frame.image
        if image is None or image.size == 0:
            return []

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = self._build_mask(hsv)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections: List[Detection] = []
        seen_bboxes = []

        def _add_from_contour(contour):
            metrics = _contour_metrics(image.shape[:2], contour)
            if metrics is None:
                return

            # Tighten the shape filters so we keep thin humanoid outlines and reject filled blobs.
            if metrics["area"] < 250 or metrics["area"] > 30000:
                return

            if metrics["bbox_ratio"] < 0.0001 or metrics["bbox_ratio"] > 0.20:
                return

            if metrics["aspect_ratio"] < 0.50 or metrics["aspect_ratio"] > 4.50:
                return

            if metrics["solidity"] < 0.12 or metrics["solidity"] > 0.90:
                return

            if metrics["compactness"] < 0.90 or metrics["compactness"] > 40.0:
                return

            confidence = min(0.35 + (metrics["solidity"] * 0.65), 1.0)
            if confidence < self.confidence_threshold:
                return

            bbox = (float(metrics["x"]), float(metrics["y"]), float(metrics["w"]), float(metrics["h"]))

            # Simple deduplication by bbox overlap
            for bx in seen_bboxes:
                xa, ya, wa, ha = bx
                xb, yb, wb, hb = bbox
                ix = max(0, min(xa + wa, xb + wb) - max(xa, xb))
                iy = max(0, min(ya + ha, yb + hb) - max(ya, yb))
                if ix * iy > 0:
                    return

            seen_bboxes.append(bbox)
            detections.append(
                Detection(
                    class_id=DetectionClass.Humanoid,
                    label=f"color_{self.color_mode}",
                    confidence=confidence,
                    bbox=bbox,
                )
            )

        for c in contours:
            _add_from_contour(c)

        # Sort results by proximity to center
        img_h, img_w = image.shape[:2]
        cx, cy = img_w / 2.0, img_h / 2.0

        def dist_to_center(det):
            det_cx = det.bbox[0] + det.bbox[2] / 2.0
            det_cy = det.bbox[1] + det.bbox[3] / 2.0
            return (det_cx - cx) ** 2 + (det_cy - cy) ** 2

        detections.sort(key=dist_to_center)

        # Optionally write debug visuals
        if self.debug:
            try:
                os.makedirs(self.debug_dir, exist_ok=True)
                debug_img = image.copy()
                mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                # draw detections
                for d in detections:
                    x, y, w, h = map(int, d.bbox)
                    cv2.rectangle(debug_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(debug_img, f"{d.confidence:.2f}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                fname_base = f"detect_{int(time.time() * 1000)}"
                cv2.imwrite(os.path.join(self.debug_dir, fname_base + "_overlay.png"), debug_img)
                cv2.imwrite(os.path.join(self.debug_dir, fname_base + "_mask.png"), mask_vis)
            except Exception:
                pass

        return detections
