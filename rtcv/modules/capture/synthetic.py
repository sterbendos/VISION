import time
import random
import cv2
import numpy as np
from typing import List
from rtcv.core.interfaces import IFrameSource
from rtcv.core.types import FramePacket, now_ns

class Actor:
    def __init__(self, x: float, y: float, vx: float, vy: float, color: tuple):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.color = color

class SyntheticFrameSource(IFrameSource):
    def __init__(self, width: int, height: int, fps_limit: float, actor_count: int):
        self.width = width
        self.height = height
        self.fps_limit = fps_limit
        self.actor_count = actor_count
        self.actors: List[Actor] = []
        self.frame_id = 0
        self.last_frame_ns = 0

    def name(self) -> str:
        return "synthetic"

    def open(self) -> bool:
        self.actors = []
        self.frame_id = 0
        self.last_frame_ns = 0
        
        for _ in range(self.actor_count):
            x = random.uniform(80.0, float(self.width - 80))
            y = random.uniform(120.0, float(self.height - 120))
            vx = random.uniform(-6.0, 6.0)
            vy = random.uniform(-6.0, 6.0)
            color = (random.randint(80, 255), random.randint(80, 255), random.randint(80, 255))
            self.actors.append(Actor(x, y, vx, vy, color))
        return True

    def step_simulation(self):
        for actor in self.actors:
            actor.x += actor.vx
            actor.y += actor.vy
            
            # Bounce width boundaries
            if actor.x < 40.0 or actor.x > float(self.width - 40):
                actor.vx *= -1.0
            # Bounce height boundaries
            if actor.y < 80.0 or actor.y > float(self.height - 80):
                actor.vy *= -1.0

    def read(self, frame: FramePacket) -> bool:
        if self.fps_limit > 0.0:
            target_delta_ns = int(1.0e9 / self.fps_limit)
            now = now_ns()
            if self.last_frame_ns != 0 and now - self.last_frame_ns < target_delta_ns:
                time.sleep((target_delta_ns - (now - self.last_frame_ns)) / 1.0e9)

        self.step_simulation()

        image = np.full((self.height, self.width, 3), 20, dtype=np.uint8)
        cv2.line(image, (0, self.height - 80), (self.width, self.height - 80), (90, 90, 90), 2)

        for actor in self.actors:
            color = actor.color
            head = (int(actor.x), int(actor.y - 28))
            torso_top = (int(actor.x), int(actor.y - 8))
            torso_bottom = (int(actor.x), int(actor.y + 32))
            
            cv2.circle(image, head, 10, color, -1, cv2.LINE_AA)
            cv2.line(image, torso_top, torso_bottom, color, 4, cv2.LINE_AA)
            cv2.line(image, (torso_top[0] - 16, torso_top[1] + 8), (torso_top[0] + 16, torso_top[1] + 8), color, 3, cv2.LINE_AA)
            cv2.line(image, torso_bottom, (torso_bottom[0] - 12, torso_bottom[1] + 22), color, 3, cv2.LINE_AA)
            cv2.line(image, torso_bottom, (torso_bottom[0] + 12, torso_bottom[1] + 22), color, 3, cv2.LINE_AA)

        self.last_frame_ns = now_ns()
        frame.frame_id = self.frame_id
        self.frame_id += 1
        frame.timestamp_ns = self.last_frame_ns
        frame.source_size = (self.width, self.height)
        frame.capture_fps = self.fps_limit
        frame.source_tag = "synthetic_scene"
        frame.image = image
        return True

    def close(self) -> None:
        pass
