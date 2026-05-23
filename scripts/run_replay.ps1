$ErrorActionPreference = "Stop"
cmake -S . -B build
cmake --build build --config Release
.\build\Release\rtcv_runner.exe configs\replay_analysis.json
