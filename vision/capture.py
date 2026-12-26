from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import mss
import numpy as np


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


@dataclass
class CaptureRegion:
    left: int
    top: int
    width: int
    height: int
    window_title: str = ""


def _setup_user32():
    user32 = ctypes.windll.user32
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(_RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(_POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL
    return user32


_USER32 = None


def _get_user32():
    """模块级惰性初始化并缓存 user32：ctypes 原型只配置一次，DPI 感知只声明一次。"""
    global _USER32
    if _USER32 is None:
        user32 = _setup_user32()
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass
        _USER32 = user32
    return _USER32


def _find_game_hwnd() -> Tuple[Optional[int], str]:
    user32 = _get_user32()

    candidates: list[Tuple[int, int, str]] = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd: int, _lp: int) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        if "构筑大脑" in title or "巫数乱斗" in title or "助手" in title:
            return True
        if "云·终末地" in title or "云终末地" in title:
            candidates.append((0, hwnd, title))
        elif "明日方舟：终末地" in title or "Endfield" in title:
            candidates.append((1, hwnd, title))
        elif "终末地" in title and "DevTools" not in title:
            candidates.append((2, hwnd, title))
        return True

    user32.EnumWindows(WNDENUMPROC(_cb), 0)
    if not candidates:
        return None, ""
    candidates.sort(key=lambda x: x[0])
    _, hwnd, title = candidates[0]
    return hwnd, title


def _find_chromium_render_rect(parent_hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    """
    通过 Win32 EnumChildWindows 精确获取 Chrome/Edge 网页渲染子窗口 (Chrome_RenderWidgetHostHWND)
    的屏幕物理坐标，完美剔除顶部标签栏、地址栏与书签栏，不受 DPI 缩放或书签栏开关影响。
    """
    user32 = _get_user32()
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    found: List[Tuple[int, int, int, int]] = []

    def _cb(ch_hwnd: int, _lp: int) -> bool:
        cls_buf = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(ch_hwnd, cls_buf, 128)
        if cls_buf.value == "Chrome_RenderWidgetHostHWND":
            r = _RECT()
            if user32.GetWindowRect(ch_hwnd, ctypes.byref(r)):
                w = int(r.right - r.left)
                h = int(r.bottom - r.top)
                if w >= 640 and h >= 360:
                    found.append((int(r.left), int(r.top), w, h))
        return True

    user32.EnumChildWindows(parent_hwnd, WNDENUMPROC(_cb), 0)
    if not found:
        return None
    # Pick the largest render widget
    found.sort(key=lambda item: item[2] * item[3], reverse=True)
    return found[0]


def _resolve_region_from_hwnd(hwnd: Optional[int], title: str) -> Optional[CaptureRegion]:
    if not hwnd:
        return None
    user32 = _get_user32()
    if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
        return None
    crect = _RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(crect)):
        return None
    pt = _POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    cw = int(crect.right - crect.left)
    ch = int(crect.bottom - crect.top)
    if cw < 640 or ch < 360:
        return None
    is_browser = ("Chrome" in title) or ("Edge" in title) or ("Chromium" in title)
    if is_browser:
        render_rect = _find_chromium_render_rect(hwnd)
        if render_rect is not None:
            rx, ry, rw, rh = render_rect
            # 与浏览器客户区取交集，避免 Chrome 1px 隐藏边框越界
            left = max(int(pt.x), rx)
            top = max(int(pt.y), ry)
            right = min(int(pt.x) + cw, rx + rw)
            bottom = min(int(pt.y) + ch, ry + rh)
            if (right - left) >= 640 and (bottom - top) >= 360:
                return CaptureRegion(
                    left=left,
                    top=top,
                    width=right - left,
                    height=bottom - top,
                    window_title=title,
                )
    return CaptureRegion(left=int(pt.x), top=int(pt.y), width=cw, height=ch, window_title=title)


class ScreenCapturer:
    """可复用抓屏器：复用 mss.MSS() 实例，并对 hwnd 查找结果做 2 秒 TTL 缓存（供 watcher 后续使用）。"""

    def __init__(self, hwnd_ttl: float = 2.0) -> None:
        self.hwnd_ttl = max(0.0, float(hwnd_ttl))
        self._sct = None
        self._hwnd: Optional[int] = None
        self._hwnd_title: str = ""
        self._hwnd_ts: float = 0.0
        self._hwnd_cached: bool = False

    def _get_sct(self):
        if self._sct is None:
            self._sct = mss.MSS()
        return self._sct

    def _get_hwnd(self) -> Tuple[Optional[int], str]:
        now = time.monotonic()
        if self._hwnd_cached and (now - self._hwnd_ts) < self.hwnd_ttl:
            return self._hwnd, self._hwnd_title
        hwnd, title = _find_game_hwnd()
        self._hwnd = hwnd
        self._hwnd_title = title
        self._hwnd_ts = now
        self._hwnd_cached = True
        return hwnd, title

    def get_region(self, allow_fallback_monitor: bool = True) -> Optional[CaptureRegion]:
        hwnd, title = self._get_hwnd()
        region = _resolve_region_from_hwnd(hwnd, title)
        if region is not None:
            return region
        # 窗口不可见/最小化/句柄失效时清掉 TTL 缓存，方便恢复后立即重连
        self._hwnd_cached = False
        if not allow_fallback_monitor:
            return None
        mon = self._get_sct().monitors[1]
        return CaptureRegion(
            left=int(mon["left"]),
            top=int(mon["top"]),
            width=int(mon["width"]),
            height=int(mon["height"]),
            window_title="PrimaryMonitor",
        )

    def _grab_region(self, region: CaptureRegion) -> np.ndarray:
        raw = self._get_sct().grab(
            {
                "left": region.left,
                "top": region.top,
                "width": region.width,
                "height": region.height,
            }
        )
        arr = np.asarray(raw)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            return np.ascontiguousarray(arr[:, :, :3])
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)

    def capture(self) -> Tuple[np.ndarray, CaptureRegion]:
        region = self.get_region(allow_fallback_monitor=True)
        assert region is not None
        return self._grab_region(region), region

    def capture_game_only(self) -> Optional[Tuple[np.ndarray, CaptureRegion]]:
        """仅抓取真实且未最小化的游戏窗口；找不到或最小化时返回 None，绝不回退抓整个桌面。"""
        region = self.get_region(allow_fallback_monitor=False)
        if region is None:
            return None
        return self._grab_region(region), region

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None


_THREAD_LOCAL = threading.local()


def _get_default_capturer() -> ScreenCapturer:
    cap = getattr(_THREAD_LOCAL, "capturer", None)
    if cap is None:
        cap = ScreenCapturer()
        _THREAD_LOCAL.capturer = cap
    return cap


def get_game_viewport_region() -> CaptureRegion:
    """
    定位完整游戏渲染视口（物理像素）：
      - Chrome/Edge 云游戏：直接取 Chrome_RenderWidgetHostHWND 网页内容区（自动去顶栏，保留完整 4:3/16:10/16:9 画面）
      - PC 原生客户端：直接取游戏客户区
    """
    region = _get_default_capturer().get_region(allow_fallback_monitor=True)
    assert region is not None
    return region


def map_169_box_to_image(
    box: List[float],
    img_h: int,
    img_w: int,
    anchor: str = "center",
) -> List[float]:
    """
    将 16:9 基准下的相对坐标 [x1, y1, x2, y2] 映射到任意比例游戏视口（4:3 / 3:2 / 16:10 / 16:9 / 21:9）。
    Unity/终末地 UI 采用 Canvas Scaler 基准缩放：
      - 画面高于 16:9 (如 4:3/3:2)：按宽定高 h169 = w * 9 / 16；
          * anchor="center"：主体 UI 垂直居中于 [pad_y .. pad_y + h169]
          * anchor="top"   ：贴顶元素（轮次/玩家信息标）锚定在 [0 .. h169]
          * anchor="bottom"：贴底元素（抽牌/停牌/爆牌概率）锚定在 [h - h169 .. h]
      - 画面宽于 16:9 (如 21:9)：按高定宽 w169 = h * 16 / 9，水平居中/贴边同理。
      - 16:9 画面：退化为恒等映射。
    """
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if img_w <= 0 or img_h <= 0:
        return [x1, y1, x2, y2]

    h169 = img_w * 9.0 / 16.0
    w169 = img_h * 16.0 / 9.0

    if img_h > h169 + 6.0:
        if anchor in ("top", "top_left", "top_right"):
            y_off = 0.0
        elif anchor in ("bottom", "bottom_left", "bottom_right"):
            y_off = img_h - h169
        else:
            y_off = (img_h - h169) * 0.5
        ny1 = (y_off + y1 * h169) / img_h
        ny2 = (y_off + y2 * h169) / img_h
        return [max(0.0, min(1.0, x1)), max(0.0, min(1.0, ny1)), max(0.0, min(1.0, x2)), max(0.0, min(1.0, ny2))]

    if img_w > w169 + 6.0:
        if anchor in ("left", "top_left", "bottom_left"):
            x_off = 0.0
        elif anchor in ("right", "top_right", "bottom_right"):
            x_off = img_w - w169
        else:
            x_off = (img_w - w169) * 0.5
        nx1 = (x_off + x1 * w169) / img_w
        nx2 = (x_off + x2 * w169) / img_w
        return [max(0.0, min(1.0, nx1)), max(0.0, min(1.0, y1)), max(0.0, min(1.0, nx2)), max(0.0, min(1.0, y2))]

    return [x1, y1, x2, y2]


def capture_game_frame() -> Tuple[np.ndarray, CaptureRegion]:
    """抓取当前游戏完整渲染帧（BGR numpy 数组），纯外部读屏，不碰进程内存。"""
    return _get_default_capturer().capture()


def normalize_to_game_viewport(img_bgr: np.ndarray) -> np.ndarray:
    """
    保留完整渲染视口（不再强制裁成底部 16:9，避免 4:3 / 3:2 / 16:10 屏幕上丢失顶部轮次与造成 9% 垂直偏移）。
    坐标自适应由 map_169_box_to_image 精确处理。
    """
    return img_bgr


def imread_unicode(path: str) -> np.ndarray:
    """兼容 Windows 中文路径的图片读取函数。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图片文件: {path}")
    return img
