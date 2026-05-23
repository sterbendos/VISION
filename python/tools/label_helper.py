from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lightweight frame browser for manual label QA")
    parser.add_argument("--images-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images = sorted(args.images_dir.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"No PNG files found in {args.images_dir}")

    index = 0
    while True:
        image = cv2.imread(str(images[index]))
        cv2.putText(
            image,
            f"{index + 1}/{len(images)} {images[index].name}",
            (20, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("Label Helper", image)
        key = cv2.waitKey(0)
        if key in (27, ord("q")):
            break
        if key in (ord("d"), 83):
            index = min(index + 1, len(images) - 1)
        if key in (ord("a"), 81):
            index = max(index - 1, 0)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
