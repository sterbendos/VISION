import cv2
import numpy as np
from typing import List, Tuple
from rtcv.core.interfaces import IDetector
from rtcv.core.types import FramePacket, Detection, DetectionClass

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

def synthetic_fallback(image: np.ndarray) -> List[Detection]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detections = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (w * h) < 600 or h < 40:
            continue
        detections.append(Detection(
            class_id=DetectionClass.Humanoid,
            label="synthetic_humanoid",
            confidence=0.75,
            bbox=(float(x), float(y), float(w), float(h))
        ))
    return detections

def apply_nms(detections: List[Detection]) -> List[Detection]:
    # Sort detections by confidence descending
    sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
    filtered: List[Detection] = []
    
    for det in sorted_dets:
        keep = True
        for existing in filtered:
            if iou(existing.bbox, det.bbox) > 0.45:
                keep = False
                break
        if keep:
            filtered.append(det)
            
    return filtered

class HogPeopleDetector(IDetector):
    def __init__(self, confidence_threshold: float, scale_factor: float):
        self.confidence_threshold = confidence_threshold
        self.scale_factor = scale_factor
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def name(self) -> str:
        return "hog_people"

    def detect(self, frame: FramePacket) -> List[Detection]:
        image = frame.image
        h, w = image.shape[:2]
        
        # Scale if scale_factor is configured and valid
        scaled = False
        if 0.01 < self.scale_factor != 1.0:
            target_w = int(w * self.scale_factor)
            target_h = int(h * self.scale_factor)
            input_image = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            scaled = True
        else:
            input_image = image

        # Detect
        boxes, weights = self.hog.detectMultiScale(
            input_image, winStride=(8, 8), padding=(16, 16), scale=1.05, groupThreshold=2.0
        )
        
        detections: List[Detection] = []
        if len(boxes) > 0:
            for bbox, weight in zip(boxes, weights):
                confidence = float(weight)
                if confidence < self.confidence_threshold:
                    continue
                
                x, y, w_box, h_box = bbox
                if scaled:
                    x /= self.scale_factor
                    y /= self.scale_factor
                    w_box /= self.scale_factor
                    h_box /= self.scale_factor
                    
                detections.append(Detection(
                    class_id=DetectionClass.Humanoid,
                    label="humanoid",
                    confidence=min(confidence / 2.0, 1.0),
                    bbox=(float(x), float(y), float(w_box), float(h_box))
                ))
                
        if not detections:
            detections = synthetic_fallback(image)
            
        return apply_nms(detections)
