#!/usr/bin/env python3
import sys
import os
import argparse
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtcv.core.types import FramePacket
from rtcv.modules.detection.color import ColorDetector


def main():
    parser = argparse.ArgumentParser(description="Debug ColorDetector on a saved image")
    parser.add_argument("image", help="Path to input image (screenshot)")
    parser.add_argument("-o", "--outdir", default="artifacts/debug_detection", help="Directory to write debug images")
    parser.add_argument("--color", default="purple", help="Color mode: purple|yellow|red")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(f"Failed to read image: {args.image}")
        return 2

    det = ColorDetector(color_mode=args.color, confidence_threshold=args.conf)
    det.debug = True
    det.debug_dir = args.outdir

    frame = FramePacket(image=img, source_size=(img.shape[1], img.shape[0]))
    detections = det.detect(frame)

    mask = det._build_mask(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    edges = cv2.Canny(mask, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    os.makedirs(args.outdir, exist_ok=True)
    base = Path(args.image).stem
    overlay = img.copy()
    for d in detections:
        x, y, w, h = map(int, d.bbox)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(overlay, f"{d.confidence:.2f}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imwrite(os.path.join(args.outdir, f"{base}_overlay.png"), overlay)
    cv2.imwrite(os.path.join(args.outdir, f"{base}_mask.png"), cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    cv2.imwrite(os.path.join(args.outdir, f"{base}_edges.png"), cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))

    print(f"Wrote debug images to {args.outdir}")
    print("Detections:")
    for i, d in enumerate(detections):
        print(i, d)


if __name__ == "__main__":
    sys.exit(main() or 0)
