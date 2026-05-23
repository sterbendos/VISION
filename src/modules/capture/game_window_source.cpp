#include "rtcv/modules/capture/game_window_source.hpp"

#include <algorithm>
#include <cwctype>
#include <optional>
#include <string>

#include <opencv2/imgproc.hpp>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace rtcv {

#if defined(_WIN32)

namespace {

std::wstring to_lower(std::wstring value) {
    std::transform(value.begin(), value.end(), value.begin(), std::towlower);
    return value;
}

std::optional<HWND> find_window_by_title(const std::wstring& title_substr) {
    struct Context {
        const std::wstring* needle;
        HWND found;
    } context{&title_substr, nullptr};

    const auto callback = [](HWND hwnd, LPARAM param) -> BOOL {
        auto* context = reinterpret_cast<Context*>(param);
        if (!IsWindowVisible(hwnd)) {
            return TRUE;
        }

        const int length = GetWindowTextLengthW(hwnd);
        if (length <= 0) {
            return TRUE;
        }

        std::wstring title;
        title.resize(length);
        GetWindowTextW(hwnd, title.data(), length + 1);

        const auto lower_title = to_lower(title);
        const auto lower_needle = to_lower(*context->needle);
        if (lower_title.find(lower_needle) != std::wstring::npos) {
            context->found = hwnd;
            return FALSE;
        }
        return TRUE;
    };

    EnumWindows(callback, reinterpret_cast<LPARAM>(&context));
    return context.found ? std::optional<HWND>(context.found) : std::nullopt;
}

}  // namespace

GameWindowFrameSource::GameWindowFrameSource(
    std::string window_title_contains,
    const int target_width,
    const int target_height,
    const double fps_limit,
    const bool capture_client_area)
    : window_title_contains_(std::move(window_title_contains)),
      target_width_(target_width),
      target_height_(target_height),
      fps_limit_(fps_limit),
      capture_client_area_(capture_client_area) {}

std::string GameWindowFrameSource::name() const { return "game_window"; }

bool GameWindowFrameSource::open() {
    frame_id_ = 0;
    last_frame_ns_ = 0;
    return find_window();
}

bool GameWindowFrameSource::find_window() {
    if (window_title_contains_.empty()) {
        return false;
    }

    const std::wstring search = std::wstring(window_title_contains_.begin(), window_title_contains_.end());
    const auto found = find_window_by_title(search);
    if (!found.has_value()) {
        hwnd_ = nullptr;
        return false;
    }

    hwnd_ = found.value();
    return true;
}

bool GameWindowFrameSource::capture_window(cv::Mat& image, CaptureRect& capture_rect) {
    if (!hwnd_ || !IsWindow(static_cast<HWND>(hwnd_))) {
        if (!find_window()) {
            return false;
        }
    }

    RECT rect;
    if (capture_client_area_) {
        RECT client_rect;
        if (!GetClientRect(static_cast<HWND>(hwnd_), &client_rect)) {
            return false;
        }
        POINT top_left{client_rect.left, client_rect.top};
        if (!ClientToScreen(static_cast<HWND>(hwnd_), &top_left)) {
            return false;
        }
        const int width = client_rect.right - client_rect.left;
        const int height = client_rect.bottom - client_rect.top;
        rect.left = top_left.x;
        rect.top = top_left.y;
        rect.right = top_left.x + width;
        rect.bottom = top_left.y + height;
    } else {
        if (!GetWindowRect(static_cast<HWND>(hwnd_), &rect)) {
            return false;
        }
    }

    const int width = rect.right - rect.left;
    const int height = rect.bottom - rect.top;
    if (width <= 0 || height <= 0) {
        return false;
    }

    constexpr UINT pw_render_full_content = 0x00000002;
    const HDC screen_dc = GetDC(nullptr);
    const HDC memory_dc = CreateCompatibleDC(screen_dc);
    const HBITMAP bitmap = CreateCompatibleBitmap(screen_dc, width, height);
    const HGDIOBJ old_bitmap = SelectObject(memory_dc, bitmap);
    const bool printed = PrintWindow(hwnd_, memory_dc, pw_render_full_content) != 0;

    BITMAPINFO info{};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = width;
    info.bmiHeader.biHeight = -height;
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;

    cv::Mat raw(height, width, CV_8UC4);
    const int scanlines = GetDIBits(
        memory_dc,
        bitmap,
        0,
        static_cast<UINT>(height),
        raw.data,
        &info,
        DIB_RGB_COLORS);

    SelectObject(memory_dc, old_bitmap);
    DeleteObject(bitmap);
    DeleteDC(memory_dc);
    ReleaseDC(nullptr, screen_dc);

    if (!printed || scanlines != height) {
        return false;
    }

    capture_rect.left = rect.left;
    capture_rect.top = rect.top;
    capture_rect.right = rect.right;
    capture_rect.bottom = rect.bottom;

    cv::cvtColor(raw, image, cv::COLOR_BGRA2BGR);
    return true;
}

bool GameWindowFrameSource::read(FramePacket& frame) {
    cv::Mat image;
    CaptureRect rect;
    if (!capture_window(image, rect)) {
        return false;
    }

    if (target_width_ > 0 && target_height_ > 0 &&
        (image.cols != target_width_ || image.rows != target_height_)) {
        cv::resize(image, image, cv::Size(target_width_, target_height_), 0.0, 0.0, cv::INTER_LINEAR);
    }

    if (fps_limit_ > 0.0) {
        const auto target_delta_ns = static_cast<std::int64_t>(1.0e9 / fps_limit_);
        const auto now = now_ns();
        if (last_frame_ns_ != 0 && now - last_frame_ns_ < target_delta_ns) {
            std::this_thread::sleep_for(
                std::chrono::nanoseconds(target_delta_ns - (now - last_frame_ns_)));
        }
    }

    last_frame_ns_ = now_ns();
    frame.frame_id = frame_id_++;
    frame.timestamp_ns = last_frame_ns_;
    frame.source_size = image.size();
    frame.capture_fps = fps_limit_;
    frame.source_origin = {rect.left, rect.top};
    frame.source_tag = "game_window";
    frame.image = std::move(image);
    return true;
}

void GameWindowFrameSource::close() { hwnd_ = nullptr; }

#else

bool GameWindowFrameSource::open() {
    return false;
}

bool GameWindowFrameSource::find_window() {
    return false;
}

bool GameWindowFrameSource::capture_window(cv::Mat& image, CaptureRect& capture_rect) {
    (void)image;
    (void)capture_rect;
    return false;
}

bool GameWindowFrameSource::read(FramePacket& frame) {
    (void)frame;
    return false;
}

void GameWindowFrameSource::close() {}

#endif

}  // namespace rtcv
