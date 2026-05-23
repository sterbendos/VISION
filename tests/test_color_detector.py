import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtcv.core.types import FramePacket
from rtcv.modules.detection.color import ColorDetector


def make_frame(height=720, width=1280):
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    return FramePacket(image=canvas, source_size=(width, height))


def make_purple_hsv(h, s, v):
    hsv = np.zeros((1, 1, 3), dtype=np.uint8)
    hsv[0, 0] = (h, s, v)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].tolist()


class TestColorDetector(unittest.TestCase):
    def test_filled_purple_block_is_rejected(self):
        detector = ColorDetector(color_mode="purple", confidence_threshold=0.5)
        frame = make_frame()

        purple = make_purple_hsv(150, 200, 200)
        cv2.rectangle(frame.image, (540, 280), (740, 420), purple, thickness=-1)

        detections = detector.detect(frame)

        self.assertEqual(detections, [])

    def test_thin_purple_humanoid_shape_is_kept(self):
        detector = ColorDetector(color_mode="purple", confidence_threshold=0.5)
        frame = make_frame()

        purple = make_purple_hsv(150, 200, 200)
        cv2.ellipse(frame.image, (640, 320), (30, 90), 0, 0, 360, purple, 5)

        detections = detector.detect(frame)

        self.assertEqual(len(detections), 1)
