from __future__ import annotations

import copy
import threading
import time
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from core.models import GameState
from vision.capture import ScreenCapturer, map_169_box_to_image, normalize_to_game_viewport
from vision.parser import GameScreenParser, ParseReport, fast_detect_phase


class AutoScreenWatcher:
    """
    后台实时像素哨兵（~4 FPS）：
      - 零 OCR 极速判相 (<2ms)
      - 局部 ROI 帧差变化检测 + 动画防抖（静止时 CPU < 2%）
      - 检测到进入商店 / 商店刷新 / 点开己方祝福或牌库 / 牌桌轮到操作 时自动解析并回调 UI
    """

    def __init__(
        self,
        parser: GameScreenParser,
        state: GameState,
        on_parsed: Optional[Callable[[ParseReport, float], None]] = None,
        on_phase_hint: Optional[Callable[[str], None]] = None,
        poll_interval_sec: float = 0.25,
        on_parsed_snapshot: Optional[Callable[[ParseReport, GameState, float, int], None]] = None,
        capturer_factory: Optional[Callable[[], ScreenCapturer]] = None,
        on_frame_parsed: Optional[Callable[[np.ndarray, ParseReport, GameState], None]] = None,
        on_game_rect: Optional[Callable[[Optional[Tuple[int, int, int, int]]], None]] = None,
        on_raw_frame: Optional[Callable[[np.ndarray], None]] = None,
    ) -> None:
        self.parser = parser
        self.state_lock = threading.RLock()
        self._state = state
        self._generation: int = 0
        self.on_parsed = on_parsed
        self.on_parsed_snapshot = on_parsed_snapshot
        self.on_phase_hint = on_phase_hint
        self.poll_interval_sec = poll_interval_sec
        self._capturer_factory = capturer_factory
        self.on_frame_parsed = on_frame_parsed
        self.on_game_rect = on_game_rect
        self.on_raw_frame = on_raw_frame
        self._last_frame: Optional[np.ndarray] = None
        self._last_game_rect: Optional[Tuple[int, int, int, int]] = None

        self._enabled = True
        self._stop_evt = threading.Event()
        self._force_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._last_phase: str = "idle"
        self._last_parsed_sig: Optional[np.ndarray] = None
        self._pending_sig: Optional[np.ndarray] = None
        self._pending_since: float = 0.0
        self._first_pending_since: float = 0.0
        self._in_table_session: bool = False
        self._last_table_seen_at: float = 0.0
        self._startup_table_probe_hits: int = 0
        self._table_non_table_since: float = 0.0
        self._shop_exit_since: float = 0.0
        self._tab_blessings_recheck_at: float = 0.0

    @property
    def state(self) -> GameState:
        with self.state_lock:
            return self._state

    @state.setter
    def state(self, new_state: GameState) -> None:
        with self.state_lock:
            self._state = new_state

    @property
    def generation(self) -> int:
        with self.state_lock:
            return self._generation

    def reset_state(self, new_state: Optional[GameState] = None) -> int:
        """原子切换为新局状态并递增代际号，作废所有在途旧局 OCR 解析结果。"""
        with self.state_lock:
            self._state = new_state if new_state is not None else GameState()
            self._generation += 1
            self._last_phase = "idle"
            self._last_parsed_sig = None
            self._pending_sig = None
            self._pending_since = 0.0
            self._first_pending_since = 0.0
            self._in_table_session = False
            self._last_table_seen_at = 0.0
            self._startup_table_probe_hits = 0
            self._table_non_table_since = 0.0
            self._shop_exit_since = 0.0
            self._tab_blessings_recheck_at = 0.0
            return self._generation

    def update_manual_archetype(self, arch: Optional[str]) -> None:
        with self.state_lock:
            self._state.manual_archetype = arch

    def get_state_snapshot(self) -> Tuple[GameState, int]:
        with self.state_lock:
            return copy.deepcopy(self._state), self._generation

    @property
    def enabled(self) -> bool:
        return self._enabled

    def get_last_frame(self) -> Optional[np.ndarray]:
        """返回后台最近一次抓取并归一化的完整游戏帧（线程安全内存缓存）。"""
        with self.state_lock:
            return self._last_frame

    def get_game_rect(self) -> Optional[Tuple[int, int, int, int]]:
        """返回最近一次检测到的游戏窗口屏幕矩形 (left, top, width, height)，供多区贴合浮窗定位。"""
        with self.state_lock:
            return self._last_game_rect

    def set_enabled(self, flag: bool) -> None:
        self._enabled = flag
        if flag:
            self._last_phase = "idle"
            self._last_parsed_sig = None
            self._pending_sig = None
            self._first_pending_since = 0.0
            self._startup_table_probe_hits = 0
            self._table_non_table_since = 0.0
            self._shop_exit_since = 0.0
            self._tab_blessings_recheck_at = 0.0
            self._wake_evt.set()

    def trigger_force_scan(self) -> None:
        self._force_evt.set()
        self._wake_evt.set()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._wake_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="AutoScreenWatcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        self._wake_evt.set()
        if self._thread:
            self._thread.join(timeout=1.5)

    def _sleep_interruptible(self, sec: float) -> None:
        if self._stop_evt.is_set() or self._force_evt.is_set():
            return
        if self._wake_evt.wait(timeout=max(0.0, float(sec))):
            self._wake_evt.clear()

    @staticmethod
    def _compute_roi_signature(img_bgr: np.ndarray, phase: str) -> np.ndarray:
        """根据阶段提取核心内容区低分灰度图（自动适配 4:3 / 16:10 / 16:9 / 21:9 锚点），忽略倒计时跳动。"""
        h, w = img_bgr.shape[:2]
        if phase == "shop":
            # 商店：覆盖顶部金块/刷新 + 全部5张商品卡 + 左下角资源栏，并屏蔽顶部倒计时区
            top_b = map_169_box_to_image([0.005, 0.010, 0.980, 0.180], h, w, anchor="top")
            bot_b = map_169_box_to_image([0.005, 0.710, 0.980, 0.925], h, w, anchor="bottom")
            box = [min(top_b[0], bot_b[0]), top_b[1], max(top_b[2], bot_b[2]), bot_b[3]]
        elif phase.startswith("tab_"):
            # 盯左上玩家名 + 左侧资源栏 + 右侧牌库/祝福内容区（切换查看不同玩家时立即感知）
            box = map_169_box_to_image([0.05, 0.22, 0.94, 0.85], h, w, anchor="center")
        elif phase == "table":
            # 牌桌：覆盖完整手牌带 [0.24, 0.20, 0.76, 0.80] + 顶部轮次/惩罚/金块栏
            top_b = map_169_box_to_image([0.10, 0.01, 0.95, 0.08], h, w, anchor="top")
            mid_b = map_169_box_to_image([0.24, 0.20, 0.76, 0.80], h, w, anchor="center")
            box = [min(top_b[0], mid_b[0]), top_b[1], max(top_b[2], mid_b[2]), max(top_b[3], mid_b[3])]
        elif phase == "initial_deal":
            box = map_169_box_to_image([0.32, 0.63, 0.68, 0.85], h, w, anchor="center")
        else:
            box = [0.0, 0.0, 1.0, 1.0]
        x1, y1 = max(0, int(box[0] * w)), max(0, int(box[1] * h))
        x2, y2 = max(x1 + 1, min(w, int(box[2] * w))), max(y1 + 1, min(h, int(box[3] * h)))
        sub = img_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        sig = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        if phase == "shop":
            # 屏蔽商店顶部中央倒计时 [0.38, 0.01, 0.58, 0.09]，防止每秒跳字误触发刷新
            cd_b = map_169_box_to_image([0.38, 0.01, 0.58, 0.09], h, w, anchor="top")
            bw = max(1.0, float(x2 - x1))
            bh = max(1.0, float(y2 - y1))
            cx1 = max(0, min(160, int(((cd_b[0] * w) - x1) / bw * 160)))
            cx2 = max(0, min(160, int(((cd_b[2] * w) - x1) / bw * 160)))
            cy1 = max(0, min(90, int(((cd_b[1] * h) - y1) / bh * 90)))
            cy2 = max(0, min(90, int(((cd_b[3] * h) - y1) / bh * 90)))
            if cx2 > cx1 and cy2 > cy1:
                sig[cy1:cy2, cx1:cx2] = 0
        return sig

    @staticmethod
    def _diff_score(a: Optional[np.ndarray], b: np.ndarray) -> float:
        """4x3 分块最大变化检测 + <18 灰度噪点阈值滤波，兼顾局部灵敏度与粒子微闪免疫。"""
        if a is None or a.shape != b.shape:
            return 255.0
        diff = cv2.absdiff(a, b)
        diff[diff < 18] = 0
        h, w = diff.shape[:2]
        if h >= 3 and w >= 4:
            bh, bw = h // 3, w // 4
            trimmed = diff[: bh * 3, : bw * 4]
            blocks = trimmed.reshape(3, bh, 4, bw)
            return float(blocks.mean(axis=(1, 3)).max())
        return float(np.mean(diff))

    @staticmethod
    def _looks_like_active_table_animation(img_bgr: np.ndarray) -> bool:
        """
        <1ms 零 OCR 牌桌发牌动画探测：
        发牌动画期间官方「抽牌/停牌」按钮会灰隐 1.2~1.8s，但手牌区与中心分数会提前落位。
        通过排除黑屏/白闪并检测底部手牌带存在亮白卡面 + 桌面非纯亮背景，提前触发牌桌预计算。
        """
        if img_bgr is None or img_bgr.size == 0:
            return False
        h, w = img_bgr.shape[:2]
        if h < 40 or w < 60:
            return False
        # 1. 检查桌面中央区域既非黑屏过渡也非纯白闪
        cb = map_169_box_to_image([0.32, 0.34, 0.68, 0.62], h, w, anchor="center")
        cx1, cy1 = max(0, int(cb[0] * w)), max(0, int(cb[1] * h))
        cx2, cy2 = max(cx1 + 1, min(w, int(cb[2] * w))), max(cy1 + 1, min(h, int(cb[3] * h)))
        center_hsv = cv2.cvtColor(img_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2HSV)
        center_v = float(center_hsv[:, :, 2].mean())
        if center_v < 26.0 or center_v > 215.0:
            return False

        # 2. 检查底部手牌带 [0.26, 0.66, 0.74, 0.80] 是否已有清晰可见的亮白手牌卡面
        hb = map_169_box_to_image([0.26, 0.66, 0.74, 0.80], h, w, anchor="center")
        hx1, hy1 = max(0, int(hb[0] * w)), max(0, int(hb[1] * h))
        hx2, hy2 = max(hx1 + 1, min(w, int(hb[2] * w))), max(hy1 + 1, min(h, int(hb[3] * h)))
        hand_hsv = cv2.cvtColor(img_bgr[hy1:hy2, hx1:hx2], cv2.COLOR_BGR2HSV)
        white_card_ratio = float(((hand_hsv[:, :, 2] >= 165) & (hand_hsv[:, :, 1] <= 65)).mean())
        return white_card_ratio >= 0.05

    def _active_poll_interval(self) -> float:
        """牌桌/商店/TAB/开局发牌活跃态高频 0.10s 轮询，发牌后立刻感知；空闲态回落省 CPU。"""
        if self._in_table_session or self._last_phase in ("table", "shop", "tab_deck", "tab_blessings", "initial_deal"):
            return min(float(self.poll_interval_sec), 0.10)
        return float(self.poll_interval_sec)

    def _parse_and_commit(
        self,
        norm: np.ndarray,
        hint_phase: Optional[str],
        forced: bool,
        detected_phase: str,
        sig: Optional[np.ndarray],
    ) -> bool:
        with self.state_lock:
            gen = self._generation
            work_state = copy.deepcopy(self._state)

        t0 = time.perf_counter()
        rep = self.parser.parse_into_state(norm, work_state, hint_phase=hint_phase)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        with self.state_lock:
            if gen != self._generation:
                # 慢 OCR 期间主线程触发了 reset_state (F10 新局)，丢弃过期结果避免 ABA 串局
                self._pending_sig = None
                self._first_pending_since = 0.0
                return False
            work_state.manual_archetype = self._state.manual_archetype
            self._state = work_state
            committed = copy.deepcopy(work_state)
            committed_gen = self._generation

        if forced:
            self._last_phase = rep.phase
            self._last_parsed_sig = self._compute_roi_signature(norm, rep.phase)
        else:
            self._last_phase = detected_phase
            self._last_parsed_sig = sig
        self._pending_sig = None
        self._first_pending_since = 0.0

        if self.on_parsed_snapshot is not None:
            self.on_parsed_snapshot(rep, committed, dt_ms, committed_gen)
        if self.on_parsed is not None:
            self.on_parsed(rep, dt_ms)
        if self.on_frame_parsed is not None:
            try:
                self.on_frame_parsed(norm, rep, committed)
            except Exception as exc:
                print(f"[AutoScreenWatcher] on_frame_parsed 回调异常: {exc}", flush=True)
        return True

    @staticmethod
    def _coerce_rect_tuple(raw_rect: object) -> Optional[Tuple[int, int, int, int]]:
        """兼容 CaptureRegion dataclass、4 元组/列表与 dict，提取 (left, top, width, height)。"""
        if raw_rect is None:
            return None
        if isinstance(raw_rect, (tuple, list)) and len(raw_rect) == 4:
            return (int(raw_rect[0]), int(raw_rect[1]), int(raw_rect[2]), int(raw_rect[3]))
        if isinstance(raw_rect, dict) and all(k in raw_rect for k in ("left", "top", "width", "height")):
            return (
                int(raw_rect["left"]),
                int(raw_rect["top"]),
                int(raw_rect["width"]),
                int(raw_rect["height"]),
            )
        if all(hasattr(raw_rect, attr) for attr in ("left", "top", "width", "height")):
            return (
                int(getattr(raw_rect, "left")),
                int(getattr(raw_rect, "top")),
                int(getattr(raw_rect, "width")),
                int(getattr(raw_rect, "height")),
            )
        return None

    def _loop(self) -> None:
        capturer = self._capturer_factory() if self._capturer_factory is not None else ScreenCapturer()
        try:
            while not self._stop_evt.is_set():
                forced = self._force_evt.is_set()
                if forced:
                    self._force_evt.clear()

                if not self._enabled and not forced:
                    self._sleep_interruptible(0.15)
                    continue

                try:
                    grabbed = capturer.capture_game_only()
                    if grabbed is None:
                        self._pending_sig = None
                        self._first_pending_since = 0.0
                        self._in_table_session = False
                        if self._last_game_rect is not None:
                            with self.state_lock:
                                self._last_game_rect = None
                            if self.on_game_rect:
                                try:
                                    self.on_game_rect(None)
                                except Exception:
                                    pass
                        if forced or self._last_phase != "no_window":
                            self._last_phase = "no_window"
                            if self.on_phase_hint:
                                self.on_phase_hint("no_window")
                        self._sleep_interruptible(1.0)
                        continue

                    frame, raw_rect = grabbed
                    rect_tuple = self._coerce_rect_tuple(raw_rect)
                    if rect_tuple != self._last_game_rect:
                        with self.state_lock:
                            self._last_game_rect = rect_tuple
                        if self.on_game_rect:
                            try:
                                self.on_game_rect(rect_tuple)
                            except Exception:
                                pass
                    norm = normalize_to_game_viewport(frame)
                    with self.state_lock:
                        self._last_frame = norm
                    if self.on_raw_frame is not None:
                        try:
                            self.on_raw_frame(norm)
                        except Exception:
                            pass
                    phase = fast_detect_phase(norm, self.parser.roi)
                    now_loop = time.monotonic()

                    if phase == "table":
                        self._in_table_session = True
                        self._last_table_seen_at = now_loop
                        self._table_non_table_since = 0.0
                        self._shop_exit_since = 0.0
                    elif phase == "shop":
                        self._in_table_session = False
                        self._table_non_table_since = 0.0
                        self._shop_exit_since = 0.0
                    elif (phase.startswith("tab_") or phase == "initial_deal") and phase != self._last_phase:
                        self._table_non_table_since = 0.0
                        self._shop_exit_since = 0.0
                        # 进 TAB / 开局摊牌前抢先通知 UI 隐藏牌桌/商店贴合浮窗，既不挡视线又防自污染
                        if self.on_phase_hint:
                            try:
                                self.on_phase_hint(phase)
                            except Exception:
                                pass

                    if forced:
                        self._pending_sig = None
                        self._first_pending_since = 0.0
                        self._parse_and_commit(
                            norm,
                            hint_phase=None if phase == "idle" else phase,
                            forced=True,
                            detected_phase=phase,
                            sig=None,
                        )
                        continue

                    # 发牌动画期预判 & 牌桌防闪消保持：
                    # 1) 抽牌后 3.5s 内若桌面有手牌，提前走牌桌 OCR 预计算；
                    # 2) 抽牌后等对手操作/动画期间（手牌仍在，≤20s）发 table_wait 保持牌桌浮窗稳定显示，绝不抽完秒消；
                    # 3) 仅当手牌带连续消失 ≥2.5s（结算收牌切场）或离开商店 ≥0.35s 时才发 idle 彻底清场。
                    is_draw_prefetch = False
                    if phase == "idle":
                        looks_table = self._looks_like_active_table_animation(norm)
                        elapsed_btn = now_loop - self._last_table_seen_at
                        in_recent_table = (
                            self._in_table_session
                            and elapsed_btn <= 3.5
                            and looks_table
                        )
                        startup_table_hit = False
                        if not in_recent_table and self._last_parsed_sig is None and looks_table:
                            self._startup_table_probe_hits += 1
                            if self._startup_table_probe_hits >= 2:
                                startup_table_hit = True
                        else:
                            self._startup_table_probe_hits = 0

                        if in_recent_table or startup_table_hit:
                            phase = "table"
                            is_draw_prefetch = True
                            self._table_non_table_since = 0.0
                            if startup_table_hit:
                                self._in_table_session = True
                                self._last_table_seen_at = now_loop
                        elif self._in_table_session:
                            # 牌桌回合中（按钮暂暗：正在等对手决策/播翻牌动画），保留浮窗继续显示直到真正收牌离桌
                            if looks_table:
                                self._table_non_table_since = 0.0
                            elif self._table_non_table_since <= 0.0:
                                self._table_non_table_since = now_loop
                            left_table = (
                                elapsed_btn > 20.0
                                or (
                                    self._table_non_table_since > 0.0
                                    and (now_loop - self._table_non_table_since) >= 2.5
                                )
                            )
                            self._pending_sig = None
                            self._first_pending_since = 0.0
                            if left_table:
                                self._in_table_session = False
                                self._table_non_table_since = 0.0
                                if self._last_phase != "idle":
                                    self._last_phase = "idle"
                                    if self.on_phase_hint:
                                        self.on_phase_hint("idle")
                            elif self._last_phase != "table_wait":
                                self._last_phase = "table_wait"
                                if self.on_phase_hint:
                                    self.on_phase_hint("table_wait")
                            self._sleep_interruptible(self._active_poll_interval())
                            continue
                        elif self._last_phase == "shop":
                            # 商店退出 0.35s 确认后立刻清场不挡手
                            if self._shop_exit_since <= 0.0:
                                self._shop_exit_since = now_loop
                            if (now_loop - self._shop_exit_since) >= 0.35:
                                self._shop_exit_since = 0.0
                                self._pending_sig = None
                                self._first_pending_since = 0.0
                                self._last_phase = "idle"
                                if self.on_phase_hint:
                                    self.on_phase_hint("idle")
                            self._sleep_interruptible(self._active_poll_interval())
                            continue
                        else:
                            self._shop_exit_since = 0.0
                            self._pending_sig = None
                            self._first_pending_since = 0.0
                            if self._last_phase != "idle":
                                self._last_phase = "idle"
                                if self.on_phase_hint:
                                    self.on_phase_hint("idle")
                            self._sleep_interruptible(self._active_poll_interval())
                            continue
                    else:
                        self._startup_table_probe_hits = 0
                        self._table_non_table_since = 0.0
                        self._shop_exit_since = 0.0

                    sig = self._compute_roi_signature(norm, phase)
                    phase_changed = (phase != self._last_phase) and (not is_draw_prefetch)
                    # 商店/TAB/开局发牌灵敏度高，牌桌稍高避免微弱粒子特效误触发
                    diff_thresh = 4.5 if phase in ("shop", "tab_deck", "tab_blessings", "initial_deal") else 6.0
                    content_changed = self._diff_score(self._last_parsed_sig, sig) >= diff_thresh

                    if not phase_changed and not content_changed:
                        # 停留在祝福面板 0.8s 后安静补扫 1 次清晰静帧，用于覆盖切页残影或纠错旧的误识别祝福
                        if (
                            phase == "tab_blessings"
                            and self._tab_blessings_recheck_at > 0.0
                            and now_loop >= self._tab_blessings_recheck_at
                        ):
                            self._tab_blessings_recheck_at = 0.0
                            self._parse_and_commit(
                                norm,
                                hint_phase=phase,
                                forced=False,
                                detected_phase=phase,
                                sig=sig,
                            )
                            self._sleep_interruptible(self._active_poll_interval())
                            continue
                        self._pending_sig = None
                        self._first_pending_since = 0.0
                        self._sleep_interruptible(self._active_poll_interval())
                        continue

                    now = time.monotonic()
                    if self._first_pending_since <= 0.0:
                        self._first_pending_since = now
                    # 商店滑入防抖 0.30s；TAB 祝福 0.10s 避开切页残影；TAB 牌库 0.04s；开局发牌 0.08s；牌桌 0.08s~0.14s
                    if phase == "shop":
                        need_settle_sec = 0.30
                        stable_eps = 2.5
                        max_wait_sec = 0.75
                    elif phase == "tab_blessings":
                        need_settle_sec = 0.10
                        stable_eps = 3.0
                        max_wait_sec = 0.30
                    elif phase.startswith("tab_"):
                        need_settle_sec = 0.04
                        stable_eps = 3.5
                        max_wait_sec = 0.25
                    elif phase == "initial_deal":
                        need_settle_sec = 0.08
                        stable_eps = 3.0
                        max_wait_sec = 0.28
                    elif is_draw_prefetch:
                        need_settle_sec = 0.14
                        stable_eps = 2.8
                        max_wait_sec = 0.36
                    else:
                        need_settle_sec = 0.08
                        stable_eps = 3.2
                        max_wait_sec = 0.30

                    timed_out = (now - self._first_pending_since) >= max_wait_sec
                    if need_settle_sec > 0.0 and not timed_out:
                        if self._pending_sig is None or self._diff_score(self._pending_sig, sig) > stable_eps:
                            self._pending_sig = sig
                            self._pending_since = now
                            self._sleep_interruptible(0.05)
                            continue
                        if (now - self._pending_since) < need_settle_sec:
                            self._sleep_interruptible(0.04)
                            continue

                    committed_ok = self._parse_and_commit(
                        norm,
                        hint_phase=phase,
                        forced=False,
                        detected_phase=phase,
                        sig=sig,
                    )
                    if committed_ok and phase == "tab_blessings":
                        self._tab_blessings_recheck_at = time.monotonic() + 0.80
                    elif phase != "tab_blessings":
                        self._tab_blessings_recheck_at = 0.0
                except Exception as exc:
                    print(f"[AutoScreenWatcher] 监控轮询异常: {exc}", flush=True)
                    if self.on_phase_hint:
                        try:
                            self.on_phase_hint(f"error:{exc}")
                        except Exception:
                            pass
                    self._sleep_interruptible(0.5)
                    continue

                self._sleep_interruptible(self._active_poll_interval())
        finally:
            capturer.close()
