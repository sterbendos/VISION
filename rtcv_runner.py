#!/usr/bin/env python3
import sys
import os
import argparse
from rtcv.core.config import ConfigManager
from rtcv.core.pipeline import Pipeline
from rtcv.utils.logger import Logger, LogLevel
from rtcv.modules.capture.synthetic import SyntheticFrameSource
from rtcv.modules.capture.training import TrainingArenaFrameSource
from rtcv.modules.capture.video import VideoFrameSource
from rtcv.modules.detection.hog import HogPeopleDetector
from rtcv.modules.tracking.simple import SimpleTracker
from rtcv.modules.prediction.kalman import KalmanPredictor
from rtcv.modules.input.mouse import MouseAimController
from rtcv.modules.rendering.standalone import StandaloneRenderer
from rtcv.modules.rendering.training import TrainingArenaRenderer
from rtcv.modules.benchmarking.logger import CsvBenchmarkLogger, CsvDatasetRecorder
from rtcv.modules.replay.analyzer import ReplayAnalyzer

# Check win32 specific capture source
if sys.platform == "win32":
    from rtcv.modules.capture.window import GameWindowFrameSource
else:
    GameWindowFrameSource = None


def build_source(config: ConfigManager):
    source_type = config.value_or("capture.type", "synthetic").lower()
    width = config.value_or("capture.width", 1280)
    height = config.value_or("capture.height", 720)
    fps_limit = config.value_or("capture.fps_limit", 120.0)

    if source_type == "video":
        input_path = config.value_or("capture.input_path", "data/sample.mp4")
        loop = config.value_or("capture.loop", False)
        return VideoFrameSource(input_path, width, height, fps_limit, loop)

    elif source_type == "training_arena":
        actor_count = config.value_or("capture.training_actor_count", 10)
        return TrainingArenaFrameSource(width, height, fps_limit, actor_count)

    elif source_type == "game_window":
        if sys.platform != "win32" or GameWindowFrameSource is None:
            Logger.instance().log(
                LogLevel.Warning,
                "Game Window capture is only supported on Windows. Falling back to synthetic source."
            )
            actor_count = config.value_or("capture.synthetic_actor_count", 8)
            return SyntheticFrameSource(width, height, fps_limit, actor_count)
        
        window_title = config.value_or("capture.window_title_contains", "Game")
        capture_client = config.value_or("capture.capture_client_area", True)
        return GameWindowFrameSource(window_title, width, height, fps_limit, capture_client)

    # Fallback to synthetic
    actor_count = config.value_or("capture.synthetic_actor_count", 8)
    return SyntheticFrameSource(width, height, fps_limit, actor_count)


def build_renderer(config: ConfigManager):
    renderer_type = config.value_or("renderer.type", "standalone").lower()
    enabled = config.value_or("renderer.enabled", True)
    telemetry_mode = config.value_or("renderer.telemetry_mode", True)
    window_name = config.value_or("renderer.window_name", "RTCV Lab")

    fov_radius = config.value_or("mouse_aim.fov_radius", 150.0)
    smooth_factor = config.value_or("mouse_aim.smooth_factor", 0.25)
    max_step = config.value_or("mouse_aim.max_step", 20.0)
    deadzone_pixels = config.value_or("mouse_aim.deadzone_pixels", 8.0)
    confidence_threshold = config.value_or("mouse_aim.confidence_threshold", 0.5)
    glide_duration = config.value_or("mouse_aim.glide_duration", 0.5)
    offset_x = config.value_or("mouse_aim.offset_x", 0.0)
    offset_y = config.value_or("mouse_aim.offset_y", 10.0)
    screen_overlay = config.value_or("renderer.screen_overlay", True)

    if renderer_type == "training_arena":
        overlay_assist = config.value_or("renderer.overlay_assist", True)
        return TrainingArenaRenderer(
            window_name, enabled, telemetry_mode, overlay_assist,
            fov_radius=fov_radius, smooth_factor=smooth_factor, max_step=max_step,
            deadzone_pixels=deadzone_pixels, confidence_threshold=confidence_threshold
        )

    return StandaloneRenderer(
        window_name, enabled, telemetry_mode,
        fov_radius=fov_radius, smooth_factor=smooth_factor, max_step=max_step,
        deadzone_pixels=deadzone_pixels, confidence_threshold=confidence_threshold,
        screen_overlay=screen_overlay
        , glide_duration=glide_duration, offset_x=offset_x, offset_y=offset_y
    )


def build_detector(config: ConfigManager):
    det_type = config.value_or("detection.type", "color").lower()
    conf_thresh = config.value_or("detection.confidence_threshold", 0.5)
    
    if det_type == "color":
        from rtcv.modules.detection.color import ColorDetector
        color_mode = config.value_or("detection.color_mode", "purple")
        return ColorDetector(color_mode=color_mode, confidence_threshold=conf_thresh)
    elif det_type in ("yolo", "yolov8", "yolo_detector"):
        # Yolo detector: supports weights path and allowed classes
        weights = config.value_or("detection.weights", "yolov8n.pt")
        imgsz = config.value_or("detection.imgsz", 640)
        iou = config.value_or("detection.iou", 0.45)
        allowed = config.value_or("detection.allowed_classes", [0])
        exclude_bottom_fraction = config.value_or("detection.exclude_bottom_fraction", 0.22)
        exclude_center_width = config.value_or("detection.exclude_center_width", 0.5)
        exclude_max_height = config.value_or("detection.exclude_max_height", 0.6)
        exclusion_zones = config.value_or("detection.exclusion_zones", None)
        from rtcv.modules.detection.yolo_detector import YoloDetector
        return YoloDetector(weights=weights, imgsz=imgsz, conf=conf_thresh, iou=iou, allowed_classes=allowed, exclude_bottom_fraction=exclude_bottom_fraction, exclude_center_width=exclude_center_width, exclude_max_height=exclude_max_height, exclusion_zones=exclusion_zones)
    else:
        return HogPeopleDetector(
            confidence_threshold=conf_thresh,
            scale_factor=config.value_or("detection.scale_factor", 1.0)
        )


def main():
    parser = argparse.ArgumentParser(description="RTCV Vision Pipeline Python Runner")
    parser.add_argument(
        "config_path",
        nargs="?",
        default="configs/synthetic_benchmark.json",
        help="Path to the JSON configuration profile"
    )
    args = parser.parse_args()

    config_path = args.config_path
    if not os.path.exists(config_path):
        print(f"Error: Configuration file not found at {config_path}", file=sys.stderr)
        sys.exit(1)

    try:
        config = ConfigManager(config_path)
        config.load()

        Logger.instance().log(LogLevel.Info, f"Loaded config: {config_path}")

        # Construct modules
        source = build_source(config)
        detector = build_detector(config)
        
        tracker = SimpleTracker(
            max_missed=config.value_or("tracking.max_missed", 12),
            min_iou=config.value_or("tracking.min_iou", 0.18),
            smoothing_alpha=config.value_or("tracking.smoothing_alpha", 0.35),
            history_size=config.value_or("tracking.history_size", 32)
        )
        
        predictor = KalmanPredictor(
            horizon_seconds=config.value_or("prediction.horizon_seconds", 0.08),
            aggressiveness=config.value_or("prediction.aggressiveness", 1.0),
            hfov_deg=config.value_or("prediction.hfov_deg", 90.0),
            vfov_deg=config.value_or("prediction.vfov_deg", 60.0)
        )

        mouse_actuator = MouseAimController(
            enabled=config.value_or("mouse_aim.enabled", False),
            mode=config.value_or("mouse_aim.mode", "software"),
            serial_port=config.value_or("mouse_aim.serial_port", "COM3"),
            baudrate=config.value_or("mouse_aim.baudrate", 115200),
            smooth_factor=config.value_or("mouse_aim.smooth_factor", 0.25),
            confidence_threshold=config.value_or("mouse_aim.confidence_threshold", 0.5),
            deadzone_pixels=config.value_or("mouse_aim.deadzone_pixels", 8.0),
            fov_radius=config.value_or("mouse_aim.fov_radius", 150.0),
            max_step=config.value_or("mouse_aim.max_step", 20.0),
            glide_duration=config.value_or("mouse_aim.glide_duration", 0.5),
            offset_x=config.value_or("mouse_aim.offset_x", 0.0),
            offset_y=config.value_or("mouse_aim.offset_y", 10.0)
        )


        renderer = build_renderer(config)
        if mouse_actuator:
            mouse_actuator.window_name = renderer.window_name

        benchmark_sink = CsvBenchmarkLogger(
            output_path=config.value_or("output.metrics_csv", "artifacts/benchmarks/metrics.csv")
        )

        dataset_recorder = CsvDatasetRecorder(
            output_dir=config.value_or("output.dataset_dir", "artifacts/datasets/session"),
            enabled=config.value_or("output.record_dataset", False)
        )

        # Build and run pipeline
        pipeline = Pipeline(
            config=config,
            source=source,
            detector=detector,
            tracker=tracker,
            predictor=predictor,
            renderer=renderer,
            mouse_actuator=mouse_actuator,
            benchmark_sink=benchmark_sink,
            dataset_recorder=dataset_recorder
        )

        exit_code = pipeline.run()

        # Run replay analysis
        replay_dir = config.value_or("output.replay_dir", "artifacts/replay")
        analyzer = ReplayAnalyzer(replay_dir)
        analyzer.write_summary()

        sys.exit(exit_code)

    except Exception as e:
        Logger.instance().log(LogLevel.Error, f"rtcv_runner failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
