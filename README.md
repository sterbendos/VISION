# RTCV Lab

`RTCV Lab` is a research-only real-time computer vision framework for synthetic environments, prerecorded footage, and replay analysis. It is designed for benchmarking detection, tracking, motion forecasting, and visualization pipelines in sandboxed settings.

This repository intentionally does not implement live input automation, memory modification, anti-cheat bypassing, or coupling to commercial multiplayer titles. The default visualization path is a standalone analysis window, not an in-process game overlay.

## What is included

- Modular C++20 pipeline with clean interfaces for capture, detection, tracking, prediction, rendering, telemetry, and dataset recording
- Async capture plus bounded queue orchestration
- OpenCV baseline detector and tracker for immediate bring-up
- Game window capture backend for real game-title feeds
- Training arena synthetic capture with aim-assist visualization
- CSV telemetry export and replay artifact generation
- Python tooling for synthetic dataset generation, YOLO training/export helpers, ONNX benchmarking, and a Streamlit dashboard
- Docker environment for reproducible builds and experiments
- Config-driven profiles for synthetic benchmarking, replay analysis, low-end hardware, and high-refresh lab runs

## Quick start

### Native build

```bash
cmake -S . -B build
cmake --build build --config Release
./build/rtcv_runner configs/synthetic_benchmark.json
./build/rtcv_runner configs/game_window.json
./build/rtcv_runner configs/training_arena.json
```

On Windows with Visual Studio:

```powershell
cmake -S . -B build
cmake --build build --config Release
.\build\Release\rtcv_runner.exe configs\synthetic_benchmark.json
```

### Python tools

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run python/dashboard/telemetry_dashboard.py
```

## Repository layout

```text
apps/                      Executable entrypoints
configs/                   Runtime profiles
docs/                      Architecture and optimization notes
include/rtcv/              Public C++ interfaces and module headers
src/                       C++ implementations
python/training/           Training and export helpers
python/tools/              Dataset and benchmarking utilities
python/dashboard/          Streamlit telemetry viewer
scripts/                   Convenience launch scripts
```

## Current baseline vs extension points

The repository is structured so faster backends can be dropped in behind stable interfaces:

- `IDetector`: swap the OpenCV baseline for ONNX Runtime, TensorRT, or Triton
- `IRenderer`: replace the analysis window with a dedicated GPU HUD inside a sandboxed visualization process
- `IFrameSource`: add DXGI, Vulkan, or shared-memory simulation feeds
- `IPredictor`: replace constant-acceleration forecasting with optical flow, learned motion models, or transformers

## Recommended next steps

1. Export a YOLOv8 model to ONNX using `python/training/export_yolo_onnx.py`.
2. Replace `HogPeopleDetector` with an ONNX Runtime backend.
3. Add GPU-side post-processing and pinned-memory staging.
4. Move telemetry emission to a lock-free ring buffer once the GPU path is stable.

More detail lives in `docs/architecture.md` and `docs/optimization_notes.md`.
