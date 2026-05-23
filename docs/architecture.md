# Architecture

## Scope

This system is a sandboxed perception and replay-analysis platform for synthetic scenes and prerecorded footage. It is intended for:

- detector and tracker benchmarking
- latency profiling
- motion forecasting experiments
- dataset generation and replay annotation

It is not intended to drive input automation or couple to commercial game processes.

## Module map

### 1. Capture Engine

- `IFrameSource`
- `VideoFrameSource`
- `SyntheticFrameSource`
- `TrainingArenaFrameSource`
- `GameWindowFrameSource`

Responsibilities:

- open a feed
- enforce optional frame pacing
- resize frames to configured analysis resolution
- publish `FramePacket` objects with timestamps and source metadata

Current implementation notes:

- uses an async capture thread and bounded queue
- keeps the capture path isolated from inference/render work
- supports prerecorded videos and synthetic scenes now
- is ready for DXGI, Spout, shared memory, or simulator-native GPU handles later

### 2. Detection Engine

- `IDetector`
- `HogPeopleDetector`

Responsibilities:

- convert frames into humanoid detections
- apply confidence filtering and simple NMS
- expose a backend-neutral detection contract

Current implementation notes:

- baseline uses OpenCV HOG for immediate portability
- includes a synthetic-scene contour fallback so the sample config produces visible detections
- designed to be replaced by YOLOv8 ONNX Runtime or TensorRT backends

Recommended production upgrade path:

1. Add `OnnxYoloDetector` with preallocated tensors and batched inference.
2. Add TensorRT engine loading with FP16 and optional INT8 calibration.
3. Move preprocessing and NMS onto CUDA streams.
4. Introduce adaptive ROI cropping and multi-resolution passes.

### 3. Tracking Engine

- `ITracker`
- `SimpleTracker`

Responsibilities:

- associate detections across frames
- estimate velocity and acceleration
- maintain track history and decay confidence during occlusion

Current implementation notes:

- uses greedy IoU matching plus temporal smoothing
- computes velocity and acceleration from history
- drops stale tracks after a configurable missed-frame budget

Upgrade path:

- ByteTrack two-stage association
- DeepSORT embeddings
- camera-motion compensation
- transformer-based association for crowded scenes

### 4. Prediction Engine

- `IPredictor`
- `KalmanPredictor`

Responsibilities:

- forecast future positions
- compute screen-space angular offsets
- emit path visualizations and confidence scores

Current implementation notes:

- constant-acceleration forecast
- configurable horizon and aggressiveness
- prediction confidence decays with stale tracks

Upgrade path:

- optical flow fusion
- neural motion forecasting
- scene-context conditioning
- depth-aware motion compensation

### 5. Renderer

- `IRenderer`
- `StandaloneRenderer`

Responsibilities:

- visualize detections, tracks, forecast paths, and telemetry
- stay out of the target process
- operate as a debugging and replay-analysis surface

Current implementation notes:

- OpenCV window for portability
- telemetry HUD for end-to-end timing
- clear separation between analysis output and source process

Upgrade path:

- dedicated DirectX/Vulkan analysis compositor
- GPU text rendering
- heatmaps and temporal histograms
- offline report frame dumping

### 6. Benchmarking System

- `IBenchmarkSink`
- `CsvBenchmarkLogger`

Responsibilities:

- export per-frame timings and counters
- support downstream dashboards and regression tracking

Metrics emitted today:

- capture delay
- detection latency
- tracking latency
- prediction latency
- render latency
- total pipeline latency
- fps
- detection count
- track count
- dropped frames
- queue depth

### 7. Dataset Recorder

- `IDatasetRecorder`
- `CsvDatasetRecorder`

Responsibilities:

- save analyzed frames
- record simple manifests for later labeling or replay audits

Current implementation notes:

- frame dump plus CSV manifest
- intentionally simple so it can be replaced by COCO/YOLO writers or Parquet pipelines

### 8. Replay Analysis Module

- `ReplayAnalyzer`

Responsibilities:

- prepare replay artifact directories
- act as the anchor point for future summaries, diagnostics, and aggregate reports

### 9. Configuration Manager

- `ConfigManager`

Responsibilities:

- load JSON configs
- expose dotted-path accessors
- support file-change polling for hot reload

Current limitation:

- modules are instantiated at startup, so hot reload currently refreshes the config store and is best suited for orchestration values. Full runtime retuning should be implemented by making modules subscribe to config snapshots.

### 10. Logging and Telemetry

- `Logger`

Responsibilities:

- consistent console logging
- explicit stage transitions and failure surfaces

## Pipeline flow

```text
Frame Source -> Capture Queue -> Detector -> Tracker -> Predictor -> Renderer
                                                |             |
                                                |             +-> Dataset Recorder
                                                +----------------> Benchmark Logger
```

## Performance guidance

### CPU baseline

- Keep `capture_queue_capacity` small to avoid latency hiding
- Lower `capture.width` and `capture.height` before adjusting tracker settings
- Disable `output.record_dataset` during raw latency sweeps

### GPU migration plan

1. Use pinned host buffers for frame staging.
2. Convert detector preprocess to CUDA kernels.
3. Run detector and postprocess on separate CUDA streams.
4. Replace the queue with an SPSC ring buffer once memory ownership is fixed.
5. Keep render and analysis in separate threads or processes if the display path becomes dominant.

### Bottleneck expectations

- HOG is detector-bound and will not meet high-refresh production targets.
- `cv::imshow` is convenient but not low-jitter.
- PNG dataset dumps are heavy and distort frame timing if left enabled.

## Config profiles

- `configs/low_end_gpu.json`: conservative resolution and lower frame rate
- `configs/high_refresh_lab.json`: small queue, high pacing target, dataset recording off
- `configs/max_accuracy.json`: larger frame size and more stable tracking settings
- `configs/replay_analysis.json`: renderer off, longer run, artifact-heavy output
- `configs/synthetic_benchmark.json`: immediate bring-up on generated scenes
