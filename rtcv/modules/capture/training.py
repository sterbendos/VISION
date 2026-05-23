import time
import random
import cv2
import numpy as np
from typing import List
from rtcv.core.interfaces import IFrameSource
from rtcv.core.types import FramePacket, now_ns

class TrainingActor:
    def __init__(self, x: float, y: float, vx: float, vy: float, color: tuple, primary: bool):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.color = color
        self.primary = primary

class TrainingArenaFrameSource(IFrameSource):
    def __init__(self, width: int, height: int, fps_limit: float, actor_count: int):
        self.width = width
        self.height = height
        self.fps_limit = fps_limit
        self.actor_count = actor_count
        self.actors: List[TrainingActor] = []
        self.frame_id = 0
        self.last_frame_ns = 0

    def name(self) -> str:
        return "training_arena"

    def open(self) -> bool:
        self.actors = []
        self.frame_id = 0
        self.last_frame_ns = 0
        
        for i in range(self.actor_count):
            x = random.uniform(120.0, float(self.width - 120))
            y = random.uniform(160.0, float(self.height - 160))
            vx = random.uniform(-8.0, 8.0)
            vy = random.uniform(-8.0, 8.0)
            color = (random.randint(90, 255), random.randint(90, 255), random.randint(90, 255))
            self.actors.append(TrainingActor(x, y, vx, vy, color, i == 0))
        return True

    def step_simulation(self):
        for actor in self.actors:
            actor.x += actor.vx
            actor.y += actor.vy
            
            # Bounce width boundaries (margin 80)
            if actor.x < 80.0 or actor.x > float(self.width - 80):
                actor.vx *= -1.0
            # Bounce height boundaries (margin 120)
            if actor.y < 120.0 or actor.y > float(self.height - 120):
                actor.vy *= -1.0

    def render_arena(self, image: np.ndarray) -> None:
        # Outer boundary rectangle
        cv2.rectangle(image, (40, 40), (self.width - 40, self.height - 80), (58, 62, 90), 2, cv2.LINE_AA)
        
        # Vertical grid lines
        for x in range(80, self.width - 80, 160):
            cv2.line(image, (x, 40), (x, self.height - 80), (48, 52, 80), 1, cv2.LINE_AA)
            
        # Horizontal grid lines
        for y in range(80, self.height - 120, 120):
            cv2.line(image, (40, y), (self.width - 40, y), (48, 52, 80), 1, cv2.LINE_AA)
            
        # Title Text
        cv2.putText(image, "TRAINING ARENA", (48, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 220, 255), 2, cv2.LINE_AA)
        
        # Bottom status bar
        cv2.rectangle(image, (40, self.height - 80), (self.width - 40, self.height - 40), (40, 40, 55), cv2.FILLED)
        cv2.putText(image, "Aim at moving targets. Predictions show future path.", (52, self.height - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 220), 1, cv2.LINE_AA)

    def render_actor(self, image: np.ndarray, actor: TrainingActor) -> None:
        color = actor.color
        head_center = (int(actor.x), int(actor.y - 24))
        torso_top = (int(actor.x), int(actor.y - 6))
        torso_bottom = (int(actor.x), int(actor.y + 34))
        
        # Draw stick figure body
        cv2.circle(image, head_center, 12, color, -1, cv2.LINE_AA)
        cv2.line(image, torso_top, torso_bottom, color, 5, cv2.LINE_AA)
        cv2.line(image, (torso_top[0] - 18, torso_top[1] + 10), (torso_top[0] + 18, torso_top[1] + 10), color, 4, cv2.LINE_AA)
        cv2.line(image, torso_bottom, (torso_bottom[0] - 16, torso_bottom[1] + 28), color, 4, cv2.LINE_AA)
        cv2.line(image, torso_bottom, (torso_bottom[0] + 16, torso_bottom[1] + 28), color, 4, cv2.LINE_AA)
        
        # Target reticles (concentric circles)
        ring_radius = 36 if actor.primary else 28
        ring_color = (64, 220, 255) if actor.primary else (160, 160, 160)
        cv2.circle(image, head_center, ring_radius, ring_color, 2, cv2.LINE_AA)
        cv2.circle(image, head_center, ring_radius + 12, ring_color, 1, cv2.LINE_AA)

    def read(self, frame: FramePacket) -> bool:
        if self.fps_limit > 0.0:
            target_delta_ns = int(1.0e9 / self.fps_limit)
            now = now_ns()
            if self.last_frame_ns != 0 and now - self.last_frame_ns < target_delta_ns:
                time.sleep((target_delta_ns - (now - self.last_frame_ns)) / 1.0e9)

        self.step_simulation()

        image = np.full((self.height, self.width, 3), (38, 24, 20), dtype=np.uint8) # cv::Scalar(20, 24, 38) BGR is (38, 24, 20) RGB
        # Wait, cv::Scalar(20, 24, 38) means: B=20, G=24, R=38. In Python/numpy layout (H, W, 3), the channels are BGR:
        # np.full((H, W, 3), (20, 24, 38), dtype=np.uint8) creates B=20, G=24, R=38.
        # Let's write (20, 24, 38) as the BGR tuple in np.full!
        # Correct, numpy full takes a tuple which represents BGR when cv2 processes it.
        # So we write np.full((self.height, self.width, 3), (20, 24, 38), dtype=np.uint8).
        image = np.full((self.height, self.width, 3), (20, 24, 38), dtype=np.uint8)
        
        self.render_arena(image)
        for actor in self.actors:
            self.render_actor(image, actor)

        self.last_frame_ns = now_ns()
        frame.frame_id = self.frame_id
        self.frame_id += 1
        frame.timestamp_ns = self.last_frame_ns
        frame.source_size = (self.width, self.height)
        frame.capture_fps = self.fps_limit
        frame.source_tag = "training_arena"
        frame.image = image
        return True

    def close(self) -> None:
        pass
