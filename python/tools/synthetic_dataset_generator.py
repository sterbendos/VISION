from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Actor:
    cx: float
    cy: float
    scale: float
    vx: float
    vy: float
    color: tuple[int, int, int]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def draw_actor(image: np.ndarray, actor: Actor) -> tuple[int, int, int, int]:
    head_radius = int(10 * actor.scale)
    torso_height = int(40 * actor.scale)
    shoulder_half = int(16 * actor.scale)
    leg_len = int(22 * actor.scale)

    head = (int(actor.cx), int(actor.cy - 28 * actor.scale))
    torso_top = (int(actor.cx), int(actor.cy - 8 * actor.scale))
    torso_bottom = (int(actor.cx), int(actor.cy + 32 * actor.scale))

    cv2.circle(image, head, head_radius, actor.color, -1, lineType=cv2.LINE_AA)
    cv2.line(image, torso_top, torso_bottom, actor.color, 4, lineType=cv2.LINE_AA)
    cv2.line(
        image,
        (torso_top[0] - shoulder_half, torso_top[1] + int(8 * actor.scale)),
        (torso_top[0] + shoulder_half, torso_top[1] + int(8 * actor.scale)),
        actor.color,
        3,
        lineType=cv2.LINE_AA,
    )
    cv2.line(
        image,
        torso_bottom,
        (torso_bottom[0] - int(12 * actor.scale), torso_bottom[1] + leg_len),
        actor.color,
        3,
        lineType=cv2.LINE_AA,
    )
    cv2.line(
        image,
        torso_bottom,
        (torso_bottom[0] + int(12 * actor.scale), torso_bottom[1] + leg_len),
        actor.color,
        3,
        lineType=cv2.LINE_AA,
    )

    x1 = int(actor.cx - 24 * actor.scale)
    y1 = int(actor.cy - 42 * actor.scale)
    x2 = int(actor.cx + 24 * actor.scale)
    y2 = int(actor.cy + 58 * actor.scale)
    return x1, y1, x2, y2


def make_scene(width: int, height: int) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (18, 18, 18)
    cv2.rectangle(image, (0, height - 96), (width, height), (30, 45, 30), -1)
    cv2.line(image, (0, height - 96), (width, height - 96), (110, 110, 110), 2)
    return image


def to_yolo_bbox(width: int, height: int, bbox: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) * 0.5) / width
    cy = ((y1 + y2) * 0.5) / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    return cx, cy, w, h


def generate_dataset(output_dir: Path, samples: int, width: int, height: int, actors_per_frame: int) -> None:
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "humanoid"}],
    }

    annotation_id = 1
    rng = random.Random(1337)

    for frame_index in range(samples):
        image = make_scene(width, height)
        yolo_lines: list[str] = []
        actor_count = rng.randint(max(1, actors_per_frame - 2), actors_per_frame + 2)
        for _ in range(actor_count):
            actor = Actor(
                cx=rng.uniform(64, width - 64),
                cy=rng.uniform(120, height - 120),
                scale=rng.uniform(0.8, 1.4),
                vx=rng.uniform(-3.0, 3.0),
                vy=rng.uniform(-1.0, 1.0),
                color=(rng.randint(80, 255), rng.randint(80, 255), rng.randint(80, 255)),
            )

            bbox = draw_actor(image, actor)
            x1 = clamp(bbox[0], 0, width - 1)
            y1 = clamp(bbox[1], 0, height - 1)
            x2 = clamp(bbox[2], 1, width - 1)
            y2 = clamp(bbox[3], 1, height - 1)
            clipped_bbox = (int(x1), int(y1), int(x2), int(y2))

            yolo_bbox = to_yolo_bbox(width, height, clipped_bbox)
            yolo_lines.append(f"0 {yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} {yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}")

            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": frame_index,
                    "category_id": 1,
                    "bbox": [
                        clipped_bbox[0],
                        clipped_bbox[1],
                        clipped_bbox[2] - clipped_bbox[0],
                        clipped_bbox[3] - clipped_bbox[1],
                    ],
                    "area": (clipped_bbox[2] - clipped_bbox[0]) * (clipped_bbox[3] - clipped_bbox[1]),
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

        image_name = f"{frame_index:06d}.png"
        cv2.imwrite(str(images_dir / image_name), image)
        (labels_dir / f"{frame_index:06d}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")
        coco["images"].append({"id": frame_index, "file_name": image_name, "width": width, "height": height})

    (output_dir / "annotations_coco.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
    (output_dir / "dataset.yaml").write_text(
        "\n".join(
            [
                f"path: {output_dir.resolve().as_posix()}",
                "train: images",
                "val: images",
                "names:",
                "  0: humanoid",
            ]
        ),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic humanoid detection dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/synthetic_dataset"))
    parser.add_argument("--samples", type=int, default=250)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--actors-per-frame", type=int, default=8)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_dataset(args.output_dir, args.samples, args.width, args.height, args.actors_per_frame)
