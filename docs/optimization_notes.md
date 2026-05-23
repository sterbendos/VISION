# Optimization Notes

## Baseline reality

The current repository proves the pipeline shape and telemetry flow. It is not a final high-refresh GPU path yet because:

- HOG is CPU-bound
- `cv::imshow` is convenience rendering
- dataset PNG writes are expensive
- queueing uses a mutex-backed bounded queue rather than a specialized lock-free ring

## Recommended GPU migration order

1. Detector backend
   Replace `HogPeopleDetector` with a YOLOv8 ONNX Runtime backend using CUDA execution provider.

2. TensorRT path
   Add offline engine build scripts for FP16 and optional INT8 calibration.

3. Memory layout
   Preallocate detector inputs and outputs.
   Use pinned host memory for staged frames.
   Keep postprocess buffers reused across frames.

4. Async overlap
   Use separate CUDA streams for preprocess, inference, and device-to-host metadata copies.
   Avoid full-stream synchronizations except at frame ownership boundaries.

5. Rendering
   Move from OpenCV UI to a dedicated GPU compositor if display jitter becomes material.

## Tuning knobs that matter most

- `capture.width` and `capture.height`
- detector input size
- queue depth
- frame skip policy
- dataset recording on/off
- tracker missed-frame budget
- prediction horizon

## Metrics to watch

- p95 `detect_ms`
- p95 `total_ms`
- dropped frame count
- queue depth drift over time
- render time spikes when the window is visible
