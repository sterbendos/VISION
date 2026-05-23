import time
import os
import cv2
from rtcv.core.interfaces import IFrameSource
from rtcv.core.types import FramePacket, now_ns

class VideoFrameSource(IFrameSource):
    def __init__(self, input_path: str, target_width: int, target_height: int, fps_limit: float, loop: bool):
        self.input_path = input_path
        self.target_width = target_width
        self.target_height = target_height
        self.fps_limit = fps_limit
        self.loop = loop
        self.capture = None
        self.frame_id = 0
        self.last_frame_ns = 0

    def name(self) -> str:
        return "video"

    def open(self) -> bool:
        self.frame_id = 0
        self.last_frame_ns = 0
        self.capture = cv2.VideoCapture(self.input_path)
        return self.capture.isOpened()

    def read(self, frame: FramePacket) -> bool:
        if self.capture is None or not self.capture.isOpened():
            return False

        ret, image = self.capture.read()
        if not ret:
            if not self.loop:
                return False
            self.capture.release()
            self.capture = cv2.VideoCapture(self.input_path)
            ret, image = self.capture.read()
            if not ret:
                return False

        if self.fps_limit > 0.0:
            target_delta_ns = int(1.0e9 / self.fps_limit)
            now = now_ns()
            if self.last_frame_ns != 0 and now - self.last_frame_ns < target_delta_ns:
                time.sleep((target_delta_ns - (now - self.last_frame_ns)) / 1.0e9)

        if self.target_width > 0 and self.target_height > 0:
            h, w = image.shape[:2]
            if w != self.target_width or h != self.target_height:
                image = cv2.resize(image, (self.target_width, self.target_height), interpolation=cv2.INTER_LINEAR)

        self.last_frame_ns = now_ns()
        frame.frame_id = self.frame_id
        self.frame_id += 1
        frame.timestamp_ns = self.last_frame_ns
        frame.source_size = (image.shape[1], image.shape[0])
        frame.capture_fps = self.fps_limit if self.fps_limit > 0.0 else float(self.capture.get(cv2.CAP_PROP_FPS))
        frame.source_tag = self.input_path
        frame.image = image
        return True

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
