#!/usr/bin/env python3
import sys
import os
import argparse
from pathlib import Path

import cv2
import numpy as np
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtcv.core.types import FramePacket
from rtcv.modules.detection.yolo_detector import YoloDetector


def main():
    parser = argparse.ArgumentParser(description="Run YOLO detector on an image and save overlay")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--weights", default="yolov8n.pt", help="YOLO weights (.pt or .onnx). Default downloads yolov8n.pt")
    parser.add_argument("-o", "--outdir", default="artifacts/debug_yolo")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(f"Failed to read image: {args.image}")
        return 2

    # Try to load detection config (exclusion zones) from project config if present
    config_path = Path("configs/game_window.json")
    exclusion_zones = None
    if config_path.exists():
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            det_cfg = cfg.get("detection", {})
            exclusion_zones = det_cfg.get("exclusion_zones", None)
        except Exception:
            exclusion_zones = None

    det = YoloDetector(weights=args.weights, imgsz=args.imgsz, conf=args.conf, iou=args.iou, exclusion_zones=exclusion_zones)
    frame = FramePacket(image=img, source_size=(img.shape[1], img.shape[0]))
    detections = det.detect(frame)

    overlay = img.copy()
    for d in detections:
        x, y, w, h = map(int, d.bbox)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(overlay, f"{d.label} {d.confidence:.2f}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    os.makedirs(args.outdir, exist_ok=True)
    base = Path(args.image).stem
    out_overlay = os.path.join(args.outdir, f"{base}_yolo_overlay.png")
    cv2.imwrite(out_overlay, overlay)
    print(f"Wrote overlay to {out_overlay}")
    print(f"Detections: {len(detections)}")
    for i, d in enumerate(detections[:50]):
        print(i, d)

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
