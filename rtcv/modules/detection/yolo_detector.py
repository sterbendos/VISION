import os
from typing import List, Optional

import numpy as np
from rtcv.core.interfaces import IDetector
from rtcv.core.types import FramePacket, Detection, DetectionClass


class YoloDetector(IDetector):
    """Lightweight wrapper around Ultralytics YOLO for quick integration.

    Falls back to raising a clear error if `ultralytics` is not installed.
    """

    def __init__(self, weights: str = "yolov8n.pt", imgsz: int = 640, conf: float = 0.25, iou: float = 0.45, device: Optional[str] = None, allowed_classes: Optional[list] = None, exclude_bottom_fraction: float = 0.22, exclude_center_width: float = 0.5, exclude_max_height: float = 0.6, exclusion_zones: Optional[list] = None):
        self.weights = weights
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        # By default only return COCO 'person' class (0)
        self.allowed_classes = allowed_classes if allowed_classes is not None else [0]
        # Exclusion parameters for local player hands/weapon area (fractions of image)
        self.exclude_bottom_fraction = float(exclude_bottom_fraction)
        self.exclude_center_width = float(exclude_center_width)
        # Maximum relative bbox height to consider for exclusion (don't exclude large bboxes)
        self.exclude_max_height = float(exclude_max_height)
        # Optional explicit exclusion zones: list of [cx_norm, cy_norm, w_norm, h_norm]
        # If provided, these zones are used instead of the single bottom-center zone.
        self.exclusion_zones = exclusion_zones if exclusion_zones is not None else None

        try:
            from ultralytics import YOLO
        except Exception as e:
            raise RuntimeError("Ultralytics YOLO not available. Install 'ultralytics' to use YoloDetector") from e

        # instantiate model (will download weights if needed)
        self._model = YOLO(str(self.weights))

    def name(self) -> str:
        return "yolov8"

    def detect(self, frame: FramePacket) -> List[Detection]:
        img = frame.image
        if img is None or img.size == 0:
            return []

        # Run inference (ultralytics handles preprocessing, NMS, scaling)
        results = self._model.predict(source=img, imgsz=self.imgsz, conf=self.conf, iou=self.iou, device=self.device, verbose=False)

        detections: List[Detection] = []
        if results is None:
            return detections

        # results is an iterable of Results (one per image). We passed a single image.
        res = results[0] if isinstance(results, (list, tuple)) else results

        boxes = getattr(res, "boxes", None)
        if boxes is None:
            return detections

        # extract arrays safely
        try:
            xyxy = boxes.xyxy.cpu().numpy()
        except Exception:
            try:
                xyxy = np.array(boxes.xyxy)
            except Exception:
                xyxy = np.zeros((0, 4))

        try:
            confs = boxes.conf.cpu().numpy()
        except Exception:
            try:
                confs = np.array(boxes.conf)
            except Exception:
                confs = np.zeros((xyxy.shape[0],))

        try:
            cls = boxes.cls.cpu().numpy().astype(int)
        except Exception:
            try:
                cls = np.array(boxes.cls).astype(int)
            except Exception:
                cls = np.zeros((xyxy.shape[0],), dtype=int)

        img_h, img_w = img.shape[:2]
        for i in range(xyxy.shape[0]):
            x1, y1, x2, y2 = xyxy[i]
            w = max(1.0, x2 - x1)
            h = max(1.0, y2 - y1)
            label = f"yolo:{int(cls[i])}"
            # filter by allowed classes
            if (self.allowed_classes is not None) and (int(cls[i]) not in self.allowed_classes):
                continue

            # map person class (COCO class 0) to Humanoid when possible
            if int(cls[i]) == 0:
                class_id = DetectionClass.Humanoid
            else:
                class_id = DetectionClass.Unknown

            # optionally exclude detections that are in the bottom-center region (local hands)
            try:
                cx = (x1 + x2) * 0.5 / float(img_w)
                cy = (y1 + y2) * 0.5 / float(img_h)
                height_norm = h / float(img_h)
                skip = False
                if self.exclusion_zones:
                    for z in self.exclusion_zones:
                        # zone can be list-like [cx, cy, w, h]
                        try:
                            zcx, zcy, zw, zh = float(z[0]), float(z[1]), float(z[2]), float(z[3])
                        except Exception:
                            continue
                        left = zcx - zw * 0.5
                        right = zcx + zw * 0.5
                        top = zcy - zh * 0.5
                        bottom = zcy + zh * 0.5
                        if (cx >= left and cx <= right and cy >= top and cy <= bottom and height_norm <= self.exclude_max_height):
                            skip = True
                            break
                else:
                    left = 0.5 - (self.exclude_center_width * 0.5)
                    right = 0.5 + (self.exclude_center_width * 0.5)
                    bottom_thresh = 1.0 - self.exclude_bottom_fraction
                    if (cy > bottom_thresh) and (cx >= left and cx <= right) and (height_norm <= self.exclude_max_height):
                        skip = True

                if skip:
                    continue
            except Exception:
                pass

            detections.append(
                Detection(
                    class_id=class_id,
                    label=label,
                    confidence=float(confs[i]),
                    bbox=(float(x1), float(y1), float(w), float(h)),
                )
            )

        # sort by center proximity to frame center
        img_h, img_w = img.shape[:2]
        cx, cy = img_w / 2.0, img_h / 2.0

        def dist_to_center(det: Detection):
            det_cx = det.bbox[0] + det.bbox[2] / 2.0
            det_cy = det.bbox[1] + det.bbox[3] / 2.0
            return (det_cx - cx) ** 2 + (det_cy - cy) ** 2

        detections.sort(key=dist_to_center)
        return detections
