cmake_minimum_required(VERSION 3.23)

project(
    RTCVLab
    VERSION 0.1.0
    DESCRIPTION "Research-only real-time computer vision tracking lab for synthetic and replay analysis"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(RTCV_ENABLE_ONNXRUNTIME "Enable ONNX Runtime detector backend" OFF)
option(RTCV_ENABLE_CUDA "Enable CUDA-specific code paths" OFF)
option(RTCV_ENABLE_TENSORRT "Enable TensorRT-specific code paths" OFF)

include(FetchContent)

FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
FetchContent_MakeAvailable(nlohmann_json)

find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio objdetect)

set(RTCV_HEADERS
    include/rtcv/core/config.hpp
    include/rtcv/core/concurrent_queue.hpp
    include/rtcv/core/interfaces.hpp
    include/rtcv/core/pipeline.hpp
    include/rtcv/core/types.hpp
    include/rtcv/modules/benchmarking/benchmark_logger.hpp
    include/rtcv/modules/capture/synthetic_source.hpp
    include/rtcv/modules/capture/training_arena_source.hpp
    include/rtcv/modules/capture/game_window_source.hpp
    include/rtcv/modules/capture/video_source.hpp
    include/rtcv/modules/detection/hog_detector.hpp
    include/rtcv/modules/prediction/kalman_predictor.hpp
    include/rtcv/modules/rendering/standalone_renderer.hpp
    include/rtcv/modules/rendering/training_arena_renderer.hpp
    include/rtcv/modules/input/mouse_aim_controller.hpp
    include/rtcv/modules/replay/replay_analyzer.hpp
    include/rtcv/modules/tracking/simple_tracker.hpp
    include/rtcv/utils/logger.hpp)

set(RTCV_SOURCES
    src/core/config.cpp
    src/core/pipeline.cpp
    src/modules/benchmarking/benchmark_logger.cpp
    src/modules/capture/synthetic_source.cpp
    src/modules/capture/training_arena_source.cpp
    src/modules/capture/game_window_source.cpp
    src/modules/capture/video_source.cpp
    src/modules/detection/hog_detector.cpp
    src/modules/input/mouse_aim_controller.cpp
    src/modules/prediction/kalman_predictor.cpp
    src/modules/rendering/standalone_renderer.cpp
    src/modules/rendering/training_arena_renderer.cpp
    src/modules/replay/replay_analyzer.cpp
    src/modules/tracking/simple_tracker.cpp
    src/utils/logger.cpp)

if(NOT WIN32)
    list(REMOVE_ITEM RTCV_SOURCES src/modules/capture/game_window_source.cpp)
endif()

add_library(rtcv_core STATIC ${RTCV_HEADERS} ${RTCV_SOURCES})

target_include_directories(
    rtcv_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS})

target_link_libraries(
    rtcv_core
    PUBLIC
        nlohmann_json::nlohmann_json
        ${OpenCV_LIBS}
        $<$<BOOL:${WIN32}>:user32>)

target_compile_definitions(
    rtcv_core
    PUBLIC
        $<$<BOOL:${WIN32}>:NOMINMAX>
        $<$<BOOL:${RTCV_ENABLE_ONNXRUNTIME}>:RTCV_ENABLE_ONNXRUNTIME>
        $<$<BOOL:${RTCV_ENABLE_CUDA}>:RTCV_ENABLE_CUDA>
        $<$<BOOL:${RTCV_ENABLE_TENSORRT}>:RTCV_ENABLE_TENSORRT>)

add_executable(rtcv_runner apps/rtcv_runner.cpp)
target_link_libraries(rtcv_runner PRIVATE rtcv_core)

if(MSVC)
    target_compile_options(rtcv_core PRIVATE /W4 /permissive-)
    target_compile_options(rtcv_runner PRIVATE /W4 /permissive-)
else()
    target_compile_options(rtcv_core PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(rtcv_runner PRIVATE -Wall -Wextra -Wpedantic)
endif()
