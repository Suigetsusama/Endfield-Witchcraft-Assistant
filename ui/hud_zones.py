from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
from typing import Any, Dict, List, Optional, Tuple

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from core.models import GameState
from core.opponent_tracker import PassiveOpponentTracker
from core.solver import (
    SolveResult,
    format_ace_status,
    format_next_draw_probs,
    format_next_limit_text,
)
from vision.capture import map_169_box_to_image


class _ClickThroughHudBox(QWidget):
    """无边框、不抢焦点、全程 Win32 鼠标穿透的游戏贴合悬浮小卡。"""

    def __init__(self, border_color: str = "#38BDF8", bg_rgba: str = "rgba(11, 16, 27, 215)") -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        self.card = QFrame()
        self.card.setObjectName("hudCard")
        self._apply_card_style(border_color, bg_rgba)
        root.addWidget(self.card)

        self.inner_layout = QVBoxLayout(self.card)
        self.inner_layout.setContentsMargins(8, 5, 8, 5)
        self.inner_layout.setSpacing(3)

    def _apply_card_style(self, border_color: str, bg_rgba: str = "rgba(11, 16, 27, 218)") -> None:
        self.card.setStyleSheet(
            f"""
            QFrame#hudCard {{
                background-color: {bg_rgba};
                border: 1px solid rgba(148, 163, 184, 110);
                border-left: 3px solid {border_color};
                border-radius: 6px;
            }}
            QLabel {{
                background: transparent;
                color: #F8FAFC;
                font-family: "Microsoft YaHei UI", "Segoe UI";
            }}
            """
        )

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._apply_win32_transparent()

    def _apply_win32_transparent(self) -> None:
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            GWL_EXSTYLE = -20
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_LAYERED = 0x00080000
            WS_EX_NOACTIVATE = 0x08000000

            get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
            set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
            get_long.argtypes = [wintypes.HWND, ctypes.c_int]
            get_long.restype = ctypes.c_ssize_t
            set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
            set_long.restype = ctypes.c_ssize_t

            style = int(get_long(hwnd, GWL_EXSTYLE))
            style |= WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE
            set_long(hwnd, GWL_EXSTYLE, style)
            # 强制刷新 DWM 命中测试，确保全 Windows 版本鼠标穿透稳定生效
            set_pos = user32.SetWindowPos
            set_pos.argtypes = [
                wintypes.HWND,
                wintypes.HWND,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
            ]
            set_pos.restype = wintypes.BOOL
            SWP_NOSIZE = 0x0001
            SWP_NOMOVE = 0x0002
            SWP_NOZORDER = 0x0004
            SWP_NOACTIVATE = 0x0010
            SWP_FRAMECHANGED = 0x0020
            set_pos(
                hwnd,
                0,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            )
            # 对游戏贴合浮标启用 WDA_EXCLUDEFROMCAPTURE (0x11)：玩家肉眼 100% 可见，
            # 但对 mss.grab 抓屏彻底透明，根除自身浮窗文本（如「容器扩张」「停牌·爆100%」）反串进 OCR 的自污染！
            try:
                set_aff = user32.SetWindowDisplayAffinity
                set_aff.argtypes = [wintypes.HWND, wintypes.DWORD]
                set_aff.restype = wintypes.BOOL
                set_aff(hwnd, 0x00000011)
            except Exception:
                pass
        except Exception:
            pass


class MultiZoneHudManager:
    """
    游戏原生空位多区贴合悬浮 HUD 管理器（全部鼠标穿透，无内容/非对应阶段时 0 像素完全隐藏）：
      1. 牌桌抽牌按钮正上方主决断浮窗（紧贴官方「爆牌概率」条上方空位）
      2. 对手左/上/右名牌正下方构筑小浮标（仅在被动推理出祝福或 TAB 侦察到祝福时浮出）
      3. 商店卡顶小角标 + 商店右下精简主推卡（进店自动浮出，牌桌自动隐藏）
    """

    # 16:9 基准空位锚点（实测基于 03_turn_draw_stand.png & 02_training_dealt.png）
    TABLE_DRAW_BOX = [0.764, 0.610, 0.992, 0.828]
    OPP_SEAT_BOXES: Dict[str, List[float]] = {
        "top": [0.528, 0.106, 0.760, 0.152],
        "left": [0.020, 0.612, 0.236, 0.660],
        "right": [0.766, 0.582, 0.990, 0.628],
    }
    SHOP_SUMMARY_BOX = [0.530, 0.832, 0.785, 0.960]

    def __init__(self, roi: Dict[str, Any], enabled: bool = True) -> None:
        self.roi = roi
        self.enabled = bool(enabled)
        self._game_rect: Optional[Tuple[int, int, int, int]] = None
        self._active_phase: str = "idle"

        # 1. 牌桌抽牌按钮旁浮窗
        self.table_card = _ClickThroughHudBox(border_color="#4ADE80")
        self.tbl_main_lbl = QLabel("")
        self.tbl_main_lbl.setFont(QFont("Microsoft YaHei UI", 11, QFont.Weight.Bold))
        self.tbl_main_lbl.setWordWrap(True)
        self.table_card.inner_layout.addWidget(self.tbl_main_lbl)

        self.tbl_limit_lbl = QLabel("")
        self.tbl_limit_lbl.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
        self.tbl_limit_lbl.setStyleSheet("color: #7DD3FC; background: transparent;")
        self.tbl_limit_lbl.setWordWrap(True)
        self.tbl_limit_lbl.hide()
        self.table_card.inner_layout.addWidget(self.tbl_limit_lbl)

        self.tbl_revive_lbl = QLabel("")
        self.tbl_revive_lbl.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
        self.tbl_revive_lbl.setStyleSheet("color: #FDE047; background: transparent;")
        self.tbl_revive_lbl.setWordWrap(True)
        self.tbl_revive_lbl.hide()
        self.table_card.inner_layout.addWidget(self.tbl_revive_lbl)

        self.tbl_next_lbl = QLabel("")
        self.tbl_next_lbl.setFont(QFont("Microsoft YaHei UI", 9))
        self.tbl_next_lbl.setStyleSheet("color: #E2E8F0; background: transparent;")
        self.tbl_next_lbl.setWordWrap(True)
        self.tbl_next_lbl.hide()
        self.table_card.inner_layout.addWidget(self.tbl_next_lbl)

        self.tbl_tags_lbl = QLabel("")
        self.tbl_tags_lbl.setFont(QFont("Microsoft YaHei UI", 8))
        self.tbl_tags_lbl.setStyleSheet("color: #93C5FD; background: transparent;")
        self.tbl_tags_lbl.setWordWrap(True)
        self.tbl_tags_lbl.hide()
        self.table_card.inner_layout.addWidget(self.tbl_tags_lbl)
        self.table_card.hide()

        # 2. 对手 3 席名牌下方浮标：左侧纯流派胶囊 + 右侧独立圆角方框祝福芯片
        self.opp_pills: Dict[str, Tuple[_ClickThroughHudBox, QLabel]] = {}
        self._opp_chip_widgets: Dict[str, Tuple[QLabel, List[QLabel]]] = {}
        for seat in ("left", "top", "right"):
            box = _ClickThroughHudBox(border_color="#F59E0B", bg_rgba="rgba(22, 19, 14, 218)")
            box.inner_layout.setContentsMargins(6, 4, 6, 4)
            box.inner_layout.setSpacing(2)

            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)

            arch_lbl = QLabel("")
            arch_lbl.setFont(QFont("Microsoft YaHei UI", 8, QFont.Weight.Bold))
            arch_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row.addWidget(arch_lbl, 0)

            chips: List[QLabel] = []
            for _ in range(4):
                c_lbl = QLabel("")
                c_lbl.setFont(QFont("Microsoft YaHei UI", 8, QFont.Weight.Bold))
                c_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                c_lbl.hide()
                row.addWidget(c_lbl, 0)
                chips.append(c_lbl)
            row.addStretch(1)
            box.inner_layout.addLayout(row)

            # 保留隐藏的纯文本汇总 lbl，确保 opp_pills[seat] = (box, lbl) 与历史断言兼容
            summary_lbl = QLabel("")
            summary_lbl.hide()
            box.inner_layout.addWidget(summary_lbl)

            box.hide()
            self.opp_pills[seat] = (box, summary_lbl)
            self._opp_chip_widgets[seat] = (arch_lbl, chips)

        # 3. 商店卡顶 5 枚小角标 + 右下主推精简卡
        self.shop_slot_pills: List[Tuple[_ClickThroughHudBox, QLabel]] = []
        for _ in range(5):
            box = _ClickThroughHudBox(border_color="#A78BFA", bg_rgba="rgba(28, 19, 48, 222)")
            lbl = QLabel("")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
            box.inner_layout.addWidget(lbl)
            box.hide()
            self.shop_slot_pills.append((box, lbl))

        self.shop_summary_card = _ClickThroughHudBox(border_color="#A78BFA", bg_rgba="rgba(18, 15, 34, 220)")
        self.shop_sum_title = QLabel("")
        self.shop_sum_title.setFont(QFont("Microsoft YaHei UI", 10, QFont.Weight.Bold))
        self.shop_sum_title.setStyleSheet("color: #DDD6FE; background: transparent;")
        self.shop_sum_title.setWordWrap(True)
        self.shop_sum_body = QLabel("")
        self.shop_sum_body.setFont(QFont("Microsoft YaHei UI", 9))
        self.shop_sum_body.setStyleSheet("color: #CBD5E1; background: transparent;")
        self.shop_sum_body.setWordWrap(True)
        self.shop_summary_card.inner_layout.addWidget(self.shop_sum_title)
        self.shop_summary_card.inner_layout.addWidget(self.shop_sum_body)
        self.shop_summary_card.hide()

        self._last_table_args: Optional[Tuple[GameState, SolveResult, PassiveOpponentTracker]] = None
        self._last_shop_args: Optional[Tuple[GameState, Any, Any]] = None

    def _map_box_to_logical_rect(
        self,
        box_169: List[float],
        anchor: str = "center",
    ) -> Optional[Tuple[int, int, int, int]]:
        if self._game_rect is None:
            return None
        gx, gy, gw, gh = self._game_rect
        if gw < 200 or gh < 150:
            return None
        mapped = map_169_box_to_image(box_169, gh, gw, anchor=anchor)
        px = gx + int(round(mapped[0] * gw))
        py = gy + int(round(mapped[1] * gh))
        pw = max(80, int(round((mapped[2] - mapped[0]) * gw)))
        ph = max(24, int(round((mapped[3] - mapped[1]) * gh)))

        # 将物理像素换算为 Qt 逻辑像素（兼容多屏与 125%/150%/200% Windows DPI 缩放）
        dpr = 1.0
        app = QApplication.instance()
        if app is not None:
            cx_phys = gx + gw * 0.5
            cy_phys = gy + gh * 0.5
            matched_scr = None
            for s in QApplication.screens():
                sdpr = max(1.0, float(s.devicePixelRatio()))
                sg = s.geometry()
                sx1 = sg.x() * sdpr
                sy1 = sg.y() * sdpr
                sx2 = (sg.x() + sg.width()) * sdpr
                sy2 = (sg.y() + sg.height()) * sdpr
                if sx1 <= cx_phys <= sx2 and sy1 <= cy_phys <= sy2:
                    matched_scr = s
                    dpr = sdpr
                    break
            if matched_scr is None:
                scr = QApplication.primaryScreen()
                if scr is not None:
                    dpr = max(1.0, float(scr.devicePixelRatio()))
        return (
            int(round(px / dpr)),
            int(round(py / dpr)),
            int(round(pw / dpr)),
            int(round(ph / dpr)),
        )

    def set_enabled(self, flag: bool) -> None:
        self.enabled = bool(flag)
        if not self.enabled:
            self.hide_all()
        elif self._active_phase == "table" and self._last_table_args is not None:
            self.update_table(*self._last_table_args)
        elif self._active_phase == "shop" and self._last_shop_args is not None:
            self.update_shop(*self._last_shop_args)

    def set_game_rect(self, rect: Optional[Tuple[int, int, int, int]]) -> None:
        was_none = self._game_rect is None
        self._game_rect = rect
        if rect is None or not self.enabled:
            self.hide_all()
            return
        if self._active_phase == "table" and self._last_table_args is not None:
            if was_none or self.table_card.isHidden():
                self.update_table(*self._last_table_args)
            else:
                self._reposition_table_widgets()
        elif self._active_phase == "shop" and self._last_shop_args is not None:
            if was_none or self.shop_summary_card.isHidden():
                self.update_shop(*self._last_shop_args)
            else:
                self._reposition_shop_widgets()

    def hide_shop(self) -> None:
        self.shop_summary_card.hide()
        for pill, _ in self.shop_slot_pills:
            pill.hide()

    def hide_table(self) -> None:
        self.table_card.hide()
        for box, _ in self.opp_pills.values():
            box.hide()

    def hide_all(self) -> None:
        self._active_phase = "idle"
        self.hide_table()
        self.hide_shop()

    def close_all(self) -> None:
        self.table_card.close()
        self.shop_summary_card.close()
        for box, _ in self.opp_pills.values():
            box.close()
        for box, _ in self.shop_slot_pills:
            box.close()

    def _reposition_table_widgets(self) -> None:
        rect = self._map_box_to_logical_rect(self.TABLE_DRAW_BOX, anchor="bottom_right")
        if rect is not None:
            rx, ry, rw, rh = rect
            self.table_card.setFixedWidth(rw)
            self.table_card.adjustSize()
            need_h = max(44, min(int(rh * 1.45), int(self.table_card.sizeHint().height())))
            # 底部紧贴官方青绿「爆牌概率」条上方，高度随行数自适应不截字也不遮挡下方按钮
            bottom_y = ry + rh
            self.table_card.setGeometry(rx, max(0, bottom_y - need_h), rw, need_h)
        for seat, box_169 in self.OPP_SEAT_BOXES.items():
            srect = self._map_box_to_logical_rect(box_169, anchor="center")
            if srect is not None:
                sx, sy, sw, sh = srect
                box = self.opp_pills[seat][0]
                box.setMinimumWidth(sw)
                box.setMaximumWidth(int(sw * 1.35))
                box.adjustSize()
                hint_w = max(sw, min(int(sw * 1.35), int(box.sizeHint().width())))
                need_sh = max(sh, min(int(sh * 1.6), int(box.sizeHint().height())))
                box.setGeometry(sx, sy, hint_w, need_sh)

    def _reposition_shop_widgets(self) -> None:
        srect = self._map_box_to_logical_rect(self.SHOP_SUMMARY_BOX, anchor="bottom")
        if srect is not None:
            self.shop_summary_card.setGeometry(*srect)
        if self._last_shop_args is None:
            return
        state = self._last_shop_args[0]
        raw_items = list(state.shop_items or [])
        has_outer = any(int(it.slot_index) >= 3 for it in raw_items)
        shop_cfg = self.roi.get("shop_phase") or {}
        slots_cfg = (
            shop_cfg.get("slots_5")
            if (has_outer or len(raw_items) > 3)
            else shop_cfg.get("slots")
        ) or []
        for idx, slot_c in enumerate(slots_cfg[:5]):
            cb = slot_c.get("card_box")
            if not cb or len(cb) < 4:
                continue
            pill_box = [float(cb[0]) + 0.008, 0.236, float(cb[2]) - 0.008, 0.278]
            prect = self._map_box_to_logical_rect(pill_box, anchor="center")
            if prect is not None:
                self.shop_slot_pills[idx][0].setGeometry(*prect)

    def update_table(
        self,
        state: GameState,
        res: SolveResult,
        tracker: PassiveOpponentTracker,
    ) -> None:
        self._active_phase = "table"
        self._last_table_args = (state, res, tracker)
        self.hide_shop()

        bust_pct = int(round(res.immediate_bust_prob * 100))
        ace_str = format_ace_status(res.soft_aces, getattr(res, "hard_aces", 0))
        ace_tag = f" · {ace_str}" if ace_str else ""
        if res.recommendation == "DRAW":
            action_str = f"🟢 抽牌 · 爆 {bust_pct}%{ace_tag}"
            border = "#4ADE80"
            txt_color = "#86EFAC"
        elif res.recommendation == "RISK_DRAW":
            opp_s = f"追{res.max_opponent_visible}" if res.max_opponent_visible is not None else "搏高分"
            action_str = f"🟠 搏命抽 · 爆 {bust_pct}% · {opp_s}{ace_tag}"
            border = "#FB923C"
            txt_color = "#FDBA74"
        else:
            action_str = f"🔴 停牌 · 爆 {bust_pct}%{ace_tag}"
            border = "#F87171"
            txt_color = "#FCA5A5"

        self.table_card._apply_card_style(border)
        self.tbl_main_lbl.setText(action_str)
        self.tbl_main_lbl.setStyleSheet(f"color: {txt_color}; background: transparent;")

        # 下一张抽牌后的点数上限（含虚张/忌惮/夺城/王国/花色上限变动与对手忌惮提示）
        opp_dread = tracker.has_active_opponent_blessing(state, "dread_limit")
        lim_txt = format_next_limit_text(res, opp_dread_active=opp_dread)
        lo_l = res.next_limit_min if res.next_limit_min is not None else res.current_limit
        hi_l = res.next_limit_max if res.next_limit_max is not None else res.current_limit
        lim_changed = (lo_l != res.current_limit) or (hi_l != res.current_limit) or opp_dread
        lim_color = "#FDE047" if lim_changed else "#94A3B8"
        self.tbl_limit_lbl.setText(lim_txt)
        self.tbl_limit_lbl.setStyleSheet(f"color: {lim_color}; background: transparent;")
        self.tbl_limit_lbl.show()

        # 复生三态拆解（安全 / 复生不死 / 复生爆牌）
        if res.revive_safe_prob is not None and res.revive_survive_prob is not None and res.revive_bust_prob is not None:
            s_p = int(round(res.revive_safe_prob * 100))
            v_p = int(round(res.revive_survive_prob * 100))
            b_p = int(round(res.revive_bust_prob * 100))
            self.tbl_revive_lbl.setText(f"复生：安全 {s_p}% ｜ 不死 {v_p}% ｜ 爆牌 {b_p}%")
            self.tbl_revive_lbl.show()
        else:
            self.tbl_revive_lbl.hide()

        # 下张牌概率 / 顶背彩皮具体牌（彩皮强制高亮直报具体牌，普通全同牌>3张自动隐藏）
        next_txt = format_next_draw_probs(res, state, max_items=5)
        if next_txt:
            self.tbl_next_lbl.setText(next_txt)
            if next_txt.startswith("顶·"):
                self.tbl_next_lbl.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
                self.tbl_next_lbl.setStyleSheet("color: #FDE047; background: transparent;")
            else:
                self.tbl_next_lbl.setFont(QFont("Microsoft YaHei UI", 9))
                self.tbl_next_lbl.setStyleSheet("color: #E2E8F0; background: transparent;")
            self.tbl_next_lbl.show()
        else:
            self.tbl_next_lbl.hide()

        # 核心生效祝福小标签（避免与顶背彩皮/对手忌惮行重复）
        tags: List[str] = []
        raw_ench = (state.next_card_enchantment or "").strip().lower()
        ench_map = {"gold": "顶·黄金", "wild": "顶·多彩", "rewind": "顶·回溯", "kingdom": "顶·国王"}
        ench_s = ench_map.get(raw_ench, "")
        if ench_s and not (next_txt and next_txt.startswith("顶·")):
            tags.append(ench_s)
        for h in res.active_blessing_hooks:
            if h.startswith("顶牌") or h.startswith("下张咒符"):
                continue
            name = h.split("(", 1)[0].strip()
            if name and name not in tags:
                tags.append(name)
            if len(tags) >= 3:
                break
        if tags:
            self.tbl_tags_lbl.setText("生效：" + " · ".join(tags))
            self.tbl_tags_lbl.show()
        else:
            self.tbl_tags_lbl.hide()

        # 对手席位浮标：左侧纯流派徽章（绝不与祝福名冲突，杂牌标「不确定」）+ 右侧独立圆角方框祝福
        badge_styles = {
            "tab": ("#F59E0B", "rgba(24, 18, 12, 226)", "#F59E0B", "#111827", "#FDE68A", "rgba(245, 158, 11, 165)"),
            "confirmed": ("#38BDF8", "rgba(12, 24, 38, 226)", "#0284C7", "#F8FAFC", "#BAE6FD", "rgba(56, 189, 248, 165)"),
            "suspected": ("#94A3B8", "rgba(18, 24, 38, 218)", "#475569", "#F1F5F9", "#CBD5E1", "rgba(148, 163, 184, 140)"),
        }
        visible_seats: List[str] = []
        for seat in ("left", "top", "right"):
            box, summary_lbl = self.opp_pills[seat]
            arch_lbl, chips = self._opp_chip_widgets[seat]
            parts = tracker.get_seat_badge_parts(seat)
            if parts is None:
                box.hide()
                continue
            arch_tag, chip_names, level = parts
            badge_plain = tracker.get_seat_badge(seat)
            summary_lbl.setText(badge_plain[0] if badge_plain else "")

            b_col, bg_col, pill_bg, pill_fg, chip_fg, chip_bd = badge_styles.get(
                level, badge_styles["suspected"]
            )
            # 若为「不确定」，左侧流派胶囊改用中性深灰，视觉一眼区分已成型流派与未成型/杂牌
            if arch_tag == "不确定":
                pill_bg = "#475569"
                pill_fg = "#F1F5F9"
            box._apply_card_style(b_col, bg_col)
            arch_lbl.setText(arch_tag)
            arch_lbl.setStyleSheet(
                f"background-color: {pill_bg}; color: {pill_fg}; "
                "border-radius: 3px; padding: 1px 5px; font-weight: bold;"
            )
            for idx, c_lbl in enumerate(chips):
                if idx < len(chip_names):
                    c_lbl.setText(chip_names[idx])
                    c_lbl.setStyleSheet(
                        f"background-color: rgba(15, 23, 42, 210); color: {chip_fg}; "
                        f"border: 1px solid {chip_bd}; border-radius: 3px; padding: 1px 4px;"
                    )
                    c_lbl.show()
                else:
                    c_lbl.hide()
            visible_seats.append(seat)

        if self.enabled and self._game_rect is not None:
            self._reposition_table_widgets()
            self.table_card.show()
            for seat in visible_seats:
                self.opp_pills[seat][0].show()
        else:
            self.hide_table()

    def update_shop(
        self,
        state: GameState,
        plan: Any,
        go_advice: Any = None,
    ) -> None:
        self._active_phase = "shop"
        self._last_shop_args = (state, plan, go_advice)
        self.hide_table()

        for pill, _ in self.shop_slot_pills:
            pill.hide()

        # 主推标题 & 精简理由
        if go_advice is not None and getattr(go_advice, "options", None):
            top = go_advice.options[0]
            self.shop_sum_title.setText(f"★ 主推：{top.label} ({top.prob * 100:.0f}%)")
            alt_hints = list(getattr(go_advice, "alt_archetype_hints", None) or [])
            ref_s = getattr(plan, "refresh_advice", "") if plan is not None else ""
            if alt_hints:
                self.shop_sum_body.setText(alt_hints[0])
            else:
                self.shop_sum_body.setText(ref_s or getattr(go_advice, "summary", ""))
        elif plan is not None:
            self.shop_sum_title.setText(f"★ {plan.headline}")
            self.shop_sum_body.setText(plan.refresh_advice)
        else:
            self.shop_sum_title.setText("🛒 等待商店识别")
            self.shop_sum_body.setText("")

        # 按槽位展示卡顶小角标（只给「必买/强烈推荐/推荐/锁」贴标，跳过项不贴标降噪）
        active_pills: List[int] = []
        go_top_slot: Optional[int] = None
        go_top_prob: float = 0.0
        go_top_is_lock = False
        if go_advice is not None and getattr(go_advice, "options", None):
            top_opt = go_advice.options[0]
            act = getattr(top_opt, "action", None)
            if act is not None and getattr(act, "arg", None) is not None:
                kind_name = str(getattr(act.kind, "name", ""))
                if kind_name in ("BUY_SLOT", "TOGGLE_LOCK"):
                    go_top_slot = int(act.arg)
                    go_top_prob = float(top_opt.prob) * 100.0
                    go_top_is_lock = kind_name == "TOGGLE_LOCK"

        recs = list(getattr(plan, "recommendations", None) or []) if plan is not None else []
        for r in recs:
            sidx = int(getattr(r, "slot_index", -1))
            if not (0 <= sidx < 5):
                continue
            pill, lbl = self.shop_slot_pills[sidx]
            act_txt = str(getattr(r, "action", ""))
            if sidx == go_top_slot:
                tag = f"🔒 锁 ({go_top_prob:.0f}%)" if go_top_is_lock else f"★ 主推 ({go_top_prob:.0f}%)"
                pill._apply_card_style("#FDE047", "rgba(76, 29, 149, 232)")
                lbl.setText(tag)
                lbl.setStyleSheet("color: #FEF08A; background: transparent;")
                active_pills.append(sidx)
            elif "锁" in act_txt:
                pill._apply_card_style("#FB923C", "rgba(67, 20, 7, 225)")
                lbl.setText("🔒 锁定")
                lbl.setStyleSheet("color: #FDBA74; background: transparent;")
                active_pills.append(sidx)
            elif act_txt in ("必买", "强烈推荐"):
                pill._apply_card_style("#4ADE80", "rgba(6, 78, 59, 225)")
                lbl.setText(f"✓ {act_txt}")
                lbl.setStyleSheet("color: #86EFAC; background: transparent;")
                active_pills.append(sidx)

        if self.enabled and self._game_rect is not None:
            self._reposition_shop_widgets()
            self.shop_summary_card.show()
            for sidx in active_pills:
                self.shop_slot_pills[sidx][0].show()
        else:
            self.hide_shop()
