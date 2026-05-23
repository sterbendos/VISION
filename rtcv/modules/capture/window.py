import sys
import time
import cv2
import numpy as np
from rtcv.core.interfaces import IFrameSource
from rtcv.core.types import FramePacket, now_ns
from rtcv.utils.logger import Logger, LogLevel

# Only import Win32-specific libraries if on Windows
if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ('biSize', wintypes.DWORD),
            ('biWidth', wintypes.LONG),
            ('biHeight', wintypes.LONG),
            ('biPlanes', wintypes.WORD),
            ('biBitCount', wintypes.WORD),
            ('biCompression', wintypes.DWORD),
            ('biSizeImage', wintypes.DWORD),
            ('biXPelsPerMeter', wintypes.LONG),
            ('biYPelsPerMeter', wintypes.LONG),
            ('biClrUsed', wintypes.DWORD),
            ('biClrImportant', wintypes.DWORD),
        ]

    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    PW_RENDERFULLCONTENT = 0x00000002


def _ensure_dpi_awareness():
    """Try to make this process DPI-aware so window coordinates map to physical pixels.

    Attempts a per-monitor DPI awareness first (Windows 8.1+), falls back to the
    legacy SetProcessDPIAware when unavailable. Silent no-op on failure.
    """
    if sys.platform != "win32":
        return
    try:
        # Windows 8.1+ (shcore.dll)
        shcore = ctypes.windll.shcore
        PROCESS_PER_MONITOR_DPI_AWARE = 2
        shcore.SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE)
        return
    except Exception:
        pass

    try:
        # Fallback to older API
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


class GameWindowFrameSource(IFrameSource):
    def __init__(self, window_title_contains: str, target_width: int, target_height: int, fps_limit: float, capture_client_area: bool):
        self.window_title_contains = window_title_contains
        self.target_width = target_width
        self.target_height = target_height
        self.fps_limit = fps_limit
        self.capture_client_area = capture_client_area
        self.hwnd = None
        self.frame_id = 0
        self.last_frame_ns = 0
        self._logged_capture_info = False

    def name(self) -> str:
        return "game_window"

    def open(self) -> bool:
        self.frame_id = 0
        self.last_frame_ns = 0
        # Ensure the process is DPI-aware so window/client coordinates map to
        # the same physical pixels that PrintWindow/bitmaps use. This helps
        # avoid captures that are scaled or clipped on high-DPI displays.
        try:
            _ensure_dpi_awareness()
        except Exception:
            pass
        if sys.platform != "win32":
            return False
        return self._find_window()

    def _find_window(self) -> bool:
        if not self.window_title_contains:
            return False

        found_hwnd = 0
        title_lower = self.window_title_contains.lower()

        def callback(hwnd, lparam):
            nonlocal found_hwnd
            if ctypes.windll.user32.IsWindowVisible(hwnd):
                class_buffer = ctypes.create_unicode_buffer(256)
                ctypes.windll.user32.GetClassNameW(hwnd, class_buffer, 256)
                class_name = class_buffer.value

                length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
                title = ""
                if length > 0:
                    buffer = ctypes.create_unicode_buffer(length + 1)
                    ctypes.windll.user32.GetWindowTextW(hwnd, buffer, length + 1)
                    title = buffer.value

                if class_name == "RiotWindowClass" or title == "VALORANT":
                    found_hwnd = hwnd
                    return False

                if title and title_lower in title.lower():
                    t_low = title.lower()
                    if "powershell" not in t_low and "cmd" not in t_low and "rtcv" not in t_low and "python" not in t_low:
                        found_hwnd = hwnd
                        return False
            return True

        ctypes.windll.user32.EnumWindows(WNDENUMPROC(callback), 0)

        if found_hwnd:
            self.hwnd = found_hwnd
            return True
        self.hwnd = None
        return False

    def _get_capture_rect(self):
        rect = wintypes.RECT()
        if self.capture_client_area:
            client_rect = wintypes.RECT()
            if not ctypes.windll.user32.GetClientRect(self.hwnd, ctypes.byref(client_rect)):
                return None

            pt = wintypes.POINT(client_rect.left, client_rect.top)
            if not ctypes.windll.user32.ClientToScreen(self.hwnd, ctypes.byref(pt)):
                return None

            w = client_rect.right - client_rect.left
            h = client_rect.bottom - client_rect.top
            if w <= 0 or h <= 0:
                return None

            rect.left = pt.x
            rect.top = pt.y
            rect.right = pt.x + w
            rect.bottom = pt.y + h
            return rect

        if not ctypes.windll.user32.GetWindowRect(self.hwnd, ctypes.byref(rect)):
            return None

        w = rect.right - rect.left
        h = rect.bottom - rect.top
        if w <= 0 or h <= 0:
            return None

        return rect

    def _capture(self):
        if not self.hwnd or not ctypes.windll.user32.IsWindow(self.hwnd):
            if not self._find_window():
                return None, None

        rect = self._get_capture_rect()
        if rect is None:
            return None, None

        w = rect.right - rect.left
        h = rect.bottom - rect.top

        screen_dc = None
        memory_dc = None
        bitmap = None
        old_bitmap = None
        scanlines = 0
        image = None

        try:
            # Use the window's DC rather than the entire screen DC. This
            # helps ensure the bitmap DPI and coordinate space match the
            # target window (important on multi-monitor / high-DPI setups).
            screen_dc = ctypes.windll.user32.GetWindowDC(self.hwnd)
            memory_dc = ctypes.windll.gdi32.CreateCompatibleDC(screen_dc)
            bitmap = ctypes.windll.gdi32.CreateCompatibleBitmap(screen_dc, w, h)
            old_bitmap = ctypes.windll.gdi32.SelectObject(memory_dc, bitmap)

            printed = ctypes.windll.user32.PrintWindow(self.hwnd, memory_dc, PW_RENDERFULLCONTENT)
            if not printed:
                return None, None

            # Log capture rect / sizes once to help debug DPI / scaling issues
            if not getattr(self, "_logged_capture_info", False):
                try:
                    Logger.instance().log(LogLevel.Info, f"Captured window rect: left={rect.left} top={rect.top} right={rect.right} bottom={rect.bottom} (w={w}, h={h})")
                except Exception:
                    pass
                self._logged_capture_info = True

            info = BITMAPINFOHEADER()
            info.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            info.biWidth = w
            info.biHeight = -h
            info.biPlanes = 1
            info.biBitCount = 32
            info.biCompression = 0

            buffer = ctypes.create_string_buffer(w * h * 4)
            scanlines = ctypes.windll.gdi32.GetDIBits(
                memory_dc,
                bitmap,
                0,
                h,
                buffer,
                ctypes.byref(info),
                0,
            )

            if scanlines != h:
                return None, None

            raw = np.frombuffer(buffer, dtype=np.uint8).reshape((h, w, 4))
            image = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        finally:
            if memory_dc and old_bitmap:
                ctypes.windll.gdi32.SelectObject(memory_dc, old_bitmap)
            if bitmap:
                ctypes.windll.gdi32.DeleteObject(bitmap)
            if memory_dc:
                ctypes.windll.gdi32.DeleteDC(memory_dc)
            if screen_dc:
                ctypes.windll.user32.ReleaseDC(self.hwnd, screen_dc)

        return image, rect

    def read(self, frame: FramePacket) -> bool:
        if sys.platform != "win32":
            return False

        image, rect = self._capture()
        if image is None:
            if self.target_width > 0 and self.target_height > 0:
                image = np.zeros((self.target_height, self.target_width, 3), dtype=np.uint8)
            else:
                image = np.zeros((720, 1280, 3), dtype=np.uint8)
            rect = wintypes.RECT()
            rect.left, rect.top, rect.right, rect.bottom = 0, 0, image.shape[1], image.shape[0]

        orig_h, orig_w = image.shape[:2]

        if self.target_width > 0 and self.target_height > 0:
            h, w = image.shape[:2]
            if w != self.target_width or h != self.target_height:
                image = cv2.resize(image, (self.target_width, self.target_height), interpolation=cv2.INTER_LINEAR)

        if self.fps_limit > 0.0:
            target_delta_ns = int(1.0e9 / self.fps_limit)
            now = now_ns()
            if self.last_frame_ns != 0 and now - self.last_frame_ns < target_delta_ns:
                time.sleep((target_delta_ns - (now - self.last_frame_ns)) / 1.0e9)

        self.last_frame_ns = now_ns()
        frame.frame_id = self.frame_id
        self.frame_id += 1
        frame.timestamp_ns = self.last_frame_ns
        frame.source_size = (image.shape[1], image.shape[0])
        frame.original_size = (orig_w, orig_h)
        frame.capture_fps = self.fps_limit
        frame.source_origin = (rect.left, rect.top)
        frame.source_tag = "game_window"
        frame.image = image
        return True

    def close(self) -> None:
        self.hwnd = None
