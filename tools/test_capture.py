import sys
import os

# Ensure project root is on sys.path for local imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from rtcv.modules.capture.window import GameWindowFrameSource
from rtcv.core.types import FramePacket
from rtcv.utils.logger import Logger, LogLevel
import cv2
import os

Logger.instance().set_level(LogLevel.Info)

os.makedirs('artifacts', exist_ok=True)

source = GameWindowFrameSource(window_title_contains='Valorant', target_width=1280, target_height=720, fps_limit=60.0, capture_client_area=True)
print('open ->', source.open())
frame = FramePacket()
ok = source.read(frame)
print('read ->', ok)
print('frame.source_size =', frame.source_size)
print('frame.original_size =', frame.original_size)
print('frame.source_origin =', frame.source_origin)
if ok and frame.image is not None:
    cv2.imwrite('artifacts/capture_test.png', frame.image)
    print('Wrote artifacts/capture_test.png')
source.close()
