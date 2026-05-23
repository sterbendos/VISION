from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def preprocess(image: np.ndarray, input_size: int) -> np.ndarray:
    resized = cv2.resize(image, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
    return tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark an ONNX detector")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--input-size", type=int, default=960)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument(
        "--provider",
        default="CUDAExecutionProvider",
        choices=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(args.image)

    tensor = preprocess(image, args.input_size)
    session = ort.InferenceSession(str(args.model), providers=[args.provider])
    input_name = session.get_inputs()[0].name

    for _ in range(args.warmup):
        session.run(None, {input_name: tensor})

    samples_ms: list[float] = []
    for _ in range(args.runs):
        start = time.perf_counter()
        session.run(None, {input_name: tensor})
        end = time.perf_counter()
        samples_ms.append((end - start) * 1000.0)

    print(f"provider={args.provider}")
    print(f"runs={args.runs}")
    print(f"mean_ms={statistics.mean(samples_ms):.3f}")
    print(f"p50_ms={statistics.median(samples_ms):.3f}")
    print(f"p95_ms={np.percentile(samples_ms, 95):.3f}")
    print(f"min_ms={min(samples_ms):.3f}")
    print(f"max_ms={max(samples_ms):.3f}")


if __name__ == "__main__":
    main()
