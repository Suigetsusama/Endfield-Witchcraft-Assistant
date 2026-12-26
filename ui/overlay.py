from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
import platform
import re
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PyQt6.QtCore import Qt, QAbstractNativeEventFilter, QEvent, QPoint, QTimer, QUrl, pyqtSignal, QObject
from PyQt6.QtGui import QDesktopServices, QFont
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizeGrip,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.models import GameState
from core.opponent_tracker import PassiveOpponentTracker
from core.shop_advisor import (
    BlessingDB,
    OpponentIntel,
    ShopPlan,
    analyze_build,
    build_llm_shop_payload,
    diagnose_opponent,
    evaluate_shop_plan,
)
from core.solver import format_ace_status, format_next_draw_probs, solve_turn
from ui.hud_zones import MultiZoneHudManager
from vision.parser import GameScreenParser, ParseReport
from vision.watcher import AutoScreenWatcher

PROJECT_REPO_URL = "https://github.com/Suigetsusama/Endfield-Witchcraft-Assistant"
PROJECT_ISSUES_URL = f"{PROJECT_REPO_URL}/issues/new"


class AssistantFeedbackDialog(QDialog):
    """关于与 Bug 反馈弹窗：附开源项目地址、Issues 入口及脱敏诊断摘要复制。"""

    def __init__(self, parent: Optional[QWidget] = None, project_root: Optional[Path] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("关于与 Bug 反馈 · 终末地巫数乱斗小助手")
        self.setWindowFlags(
            self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint
        )
        self.resize(560, 360)
        self.setStyleSheet(
            """
            QDialog { background-color: #0F131C; color: #E2E8F0; font-family: "Microsoft YaHei UI", "Segoe UI"; }
            QLabel { color: #E2E8F0; }
            QPushButton {
                background-color: #1E293B; color: #F8FAFC; border: 1px solid #475569;
                border-radius: 5px; padding: 5px 10px; font-size: 12px; font-weight: bold;
            }
            QPushButton:hover { border-color: #F0D228; color: #F0D228; }
            """
        )
        self._diag_getter = None
        root = project_root or Path(__file__).resolve().parent.parent
        crash_path = root / "crash.log"

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        lbl_title = QLabel("💬 开源项目地址与 Bug 反馈指引")
        lbl_title.setStyleSheet("color: #F0D228; font-size: 15px; font-weight: bold;")
        lay.addWidget(lbl_title)

        info = QLabel(
            f"<p style='line-height:160%;'>"
            f"<b>开源主页：</b><a style='color:#38BDF8;' href='{PROJECT_REPO_URL}'>{PROJECT_REPO_URL}</a><br>"
            f"<b>Bug 反馈：</b><a style='color:#FACC15;' href='{PROJECT_ISSUES_URL}'>{PROJECT_ISSUES_URL}</a>"
            f"</p>"
            f"<p style='line-height:160%; color:#CBD5E1;'>"
            f"<b>遇到问题请按以下方式反馈：</b><br>"
            f"1. <b>闪退 / 报错</b>：异常时会在程序同目录自动生成 <code>{crash_path.name}</code>，请将其中内容粘贴到 GitHub Issue。<br>"
            f"2. <b>识别不准 / 浮窗错位 / 规则异常</b>：点下方「📋 复制诊断摘要」（仅含系统、屏幕分辨率、当前阶段与模型等脱敏信息，不含玩家昵称），并附上当时游戏画面截图提交 Issue。<br>"
            f"3. <b>隐私承诺</b>：本开源版纯内存只读分析，不自动录屏、不存图、不写对局日志。"
            f"</p>"
        )
        info.setWordWrap(True)
        info.setTextFormat(Qt.TextFormat.RichText)
        info.setOpenExternalLinks(True)
        info.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
            | Qt.TextInteractionFlag.TextSelectableByMouse
        )
        info.setStyleSheet(
            "background-color: #111827; border: 1px solid #334155; "
            "border-radius: 6px; padding: 10px; font-size: 12px;"
        )
        lay.addWidget(info, 1)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        btn_repo = QPushButton("🌐 打开项目主页")
        btn_repo.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(PROJECT_REPO_URL)))
        btn_issue = QPushButton("🐛 提交 Bug (Issues)")
        btn_issue.setStyleSheet(
            "QPushButton { background-color: #92400E; color: #FEF3C7; border: 1px solid #F59E0B; "
            "border-radius: 5px; padding: 5px 10px; font-size: 12px; font-weight: bold; } "
            "QPushButton:hover { background-color: #B45309; }"
        )
        btn_issue.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(PROJECT_ISSUES_URL)))
        self.btn_copy_diag = QPushButton("📋 复制诊断摘要")
        self.btn_copy_diag.clicked.connect(self._copy_diag)
        row1.addWidget(btn_repo)
        row1.addWidget(btn_issue)
        row1.addWidget(self.btn_copy_diag)
        lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addStretch(1)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.hide)
        row2.addWidget(btn_close)
        lay.addLayout(row2)

    def set_diag_getter(self, getter) -> None:
        self._diag_getter = getter
        self.btn_copy_diag.setText("📋 复制诊断摘要")

    def _copy_diag(self) -> None:
        text = str(self._diag_getter() or "") if callable(self._diag_getter) else ""
        app = QApplication.instance()
        if app is not None and hasattr(app, "clipboard"):
            cb = app.clipboard()
            if cb is not None:
                cb.setText(text)
                self.btn_copy_diag.setText("已复制 ✓")


ARCHETYPE_QUICK_BUTTONS: List[Tuple[Optional[str], str]] = [
    (None, "自动"),
    ("scavenger_big", "大牌"),
    ("flush", "同花"),
    ("multicolor_enchant", "多彩"),
    ("swarm_deck", "堆牌"),
    ("goliath_aggro", "快攻"),
    ("small_infinite", "无限"),
    ("portrait", "肖像"),
    ("all_seven", "全7"),
]


class _UIBridge(QObject):
    parsed_signal = pyqtSignal(object, float)
    parsed_snapshot_signal = pyqtSignal(object, object, float, int)
    phase_hint_signal = pyqtSignal(str)
    hotkey_collapse = pyqtSignal()
    hotkey_minimize = pyqtSignal()
    hotkey_scan = pyqtSignal()
    hotkey_clickthrough = pyqtSignal()
    hotkey_toggle_watch = pyqtSignal()
    hotkey_new_game = pyqtSignal()
    game_rect_signal = pyqtSignal(object)


class _HotkeyNativeEventFilter(QAbstractNativeEventFilter):
    """接收 Win32 RegisterHotKey 派发的 WM_HOTKEY，避免 F5 等热键透传触发云游戏浏览器刷新。"""

    WM_HOTKEY = 0x0312

    def __init__(self, window: "OverlayWindow") -> None:
        super().__init__()
        self._win_ref = weakref.ref(window)

    def nativeEventFilter(self, event_type, message):
        win = self._win_ref()
        if win is None or win._closing:
            return False, 0
        try:
            if bytes(event_type) == b"windows_generic_MSG" and message is not None:
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == self.WM_HOTKEY:
                    hk_id = int(msg.wParam)
                    sig = win._registered_hotkey_signals.get(hk_id)
                    if sig is not None:
                        sig.emit()
                        return True, 0
        except Exception as exc:
            print(f"[OverlayWindow] nativeEventFilter 异常: {exc}", file=sys.stderr, flush=True)
        return False, 0


class OverlayWindow(QWidget):
    def __init__(
        self,
        project_root: Path,
        start_collapsed: bool = True,
        auto_start_watcher: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.project_root = project_root
        self.db = BlessingDB(project_root / "data" / "blessings.json")
        self.parser = GameScreenParser(
            roi_path=project_root / "config" / "roi_config.json",
            blessing_db=self.db,
            discovered_path=None,
            player_config_path=project_root / "config" / "player_config.json",
        )
        self.state = GameState()
        self.opponent_tracker = PassiveOpponentTracker()
        self.hud_zones = MultiZoneHudManager(
            roi=self.parser.roi,
            enabled=("PYTEST_CURRENT_TEST" not in os.environ),
        )
        # 「巫术乱斗Go」实时 RL 大脑（安全导入，缺权重时优雅降级为规则启发）
        self.go_coach = None
        self._go_net_cls = None
        self._discover_go_models = None
        self._go_model_path: Optional[Path] = None
        self._go_model_mtime: Optional[float] = None
        self._go_model_key: Optional[Tuple[str, int, int]] = None
        self._last_go_advice: Optional[Any] = None
        self._last_go_model_scan_ts: float = 0.0
        self._last_elapsed_ms: float = 0.0
        self._last_phase_name: str = "idle"
        self._last_sys_notice: str = "⏳ 监控中 · 等待识别游戏画面（发牌/进店自动开始）"
        self._last_sys_color: str = "#93C5FD"
        self._last_mini_advice_text: str = "等待入局（按 F5 展开工具/牌库）"
        self._last_mini_advice_color: str = "#C4B5FD"
        self._last_mini_next_text: Optional[str] = None
        try:
            from sim.coach import WitchcraftGoCoach
            from sim.config import SimRulesConfig
            from sim.rl_agent import ActorCriticNet
            from ui.asset_loader import discover_rl_checkpoints

            self._go_net_cls = ActorCriticNet
            self._discover_go_models = discover_rl_checkpoints
            self.go_coach = WitchcraftGoCoach(
                db=self.db,
                config=SimRulesConfig(blessing_pool_mode="full51"),
            )
        except Exception as exc:
            print(
                f"[OverlayWindow] 初始化巫术乱斗Go失败（已优雅降级）: {exc}",
                file=sys.stderr,
                flush=True,
            )
        self._generation: int = 0
        self._closing: bool = False
        self._click_through = False
        self._collapsed = False
        self._default_width = 460
        self._default_expanded_height = 560
        self._user_width = self._default_width
        self._expanded_height = self._default_expanded_height
        self._layout_transitioning = False
        self._drag_pos: Optional[QPoint] = None
        self._active_scout_key: Optional[str] = None
        self._body_dirty: bool = False
        self._last_body_render_kind: str = "build"
        self._last_just_synced: Optional[str] = None
        self._pending_scout_dirty: bool = False
        self._registered_hotkey_signals: Dict[int, object] = {}
        self._fallback_hotkeys: Dict[int, object] = {}
        self._key_was_down: Dict[int, bool] = {}
        self._native_hotkey_filter: Optional[_HotkeyNativeEventFilter] = None
        self.arch_buttons: Dict[Optional[str], QPushButton] = {}
        self.scout_tab_buttons: Dict[str, QPushButton] = {}

        self.bridge = _UIBridge()
        self.bridge.parsed_signal.connect(self._on_parsed_result)
        self.bridge.parsed_snapshot_signal.connect(self._on_parsed_snapshot)
        self.bridge.phase_hint_signal.connect(self._on_phase_hint)
        self.bridge.hotkey_collapse.connect(self.toggle_collapse)
        self.bridge.hotkey_minimize.connect(self.toggle_minimize_restore)
        self.bridge.hotkey_scan.connect(self.on_force_scan)
        self.bridge.hotkey_clickthrough.connect(self.toggle_click_through)
        self.bridge.hotkey_toggle_watch.connect(self.toggle_auto_watch)
        self.bridge.hotkey_new_game.connect(self.on_new_game)
        self.bridge.game_rect_signal.connect(self._on_game_rect_changed)

        self.watcher = AutoScreenWatcher(
            parser=self.parser,
            state=self.state,
            on_parsed=None,
            on_parsed_snapshot=self._emit_parsed_snapshot,
            on_phase_hint=self._emit_phase_hint,
            poll_interval_sec=0.25,
            on_game_rect=self._emit_game_rect,
        )

        self._init_ui()
        self._maybe_reload_go_model(force=True)
        self._start_hotkeys()
        self._refresh_build_view()
        if start_collapsed:
            self.set_collapsed(True)
        should_start = ("PYTEST_CURRENT_TEST" not in os.environ) if auto_start_watcher is None else bool(auto_start_watcher)
        if should_start:
            self.watcher.start()

    def _emit_parsed_snapshot(self, rep: ParseReport, snap: GameState, ms: float, gen: int) -> None:
        if self._closing:
            return
        try:
            self.bridge.parsed_snapshot_signal.emit(rep, snap, ms, gen)
        except RuntimeError:
            pass

    def _maybe_reload_go_model(self, force: bool = False) -> bool:
        """最多每 10 秒扫描一次 models/*.npz，发现新权重或更新时自动无感热切换。"""
        if self.go_coach is None or self._go_net_cls is None or self._discover_go_models is None:
            return False
        now = time.monotonic()
        if not force and (now - float(self._last_go_model_scan_ts or 0.0)) < 10.0:
            return False
        self._last_go_model_scan_ts = now
        models_dir = Path(self.project_root) / "models"
        try:
            checkpoints = self._discover_go_models(models_dir)
        except Exception:
            return False
        for ckpt in checkpoints:
            try:
                stat = ckpt.stat()
            except OSError:
                continue
            key = (str(ckpt), int(stat.st_mtime_ns), int(stat.st_size))
            if not force and key == self._go_model_key:
                return False
            try:
                net = self._go_net_cls.load(ckpt)
            except Exception as exc:
                print(
                    f"[OverlayWindow] 加载 RL 权重失败（{ckpt.name}）: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            self.go_coach.set_model(net, model_name=ckpt.name)
            self._go_model_path = ckpt
            self._go_model_mtime = float(stat.st_mtime)
            self._go_model_key = key
            return True
        return False

    def _go_model_tag(self) -> str:
        if self._go_model_path is not None:
            stem = Path(self._go_model_path).stem
            m = re.search(r"v\d+", stem)
            return m.group(0) if m else stem[:12]
        adv = self._last_go_advice
        if adv is not None and getattr(adv, "model_name", ""):
            name = str(adv.model_name)
            if name == "规则启发":
                return "规则"
            if name == "Expectimax":
                return "Expectimax"
            stem = Path(name).stem
            m = re.search(r"v\d+", stem)
            return m.group(0) if m else stem[:12]
        if self.go_coach is not None and getattr(self.go_coach, "net", None) is None:
            return "规则"
        return ""

    def _emit_game_rect(self, rect: Optional[Tuple[int, int, int, int]]) -> None:
        if self._closing:
            return
        try:
            self.bridge.game_rect_signal.emit(rect)
        except RuntimeError:
            pass

    def _on_game_rect_changed(self, rect: Optional[Tuple[int, int, int, int]]) -> None:
        if self._closing:
            return
        self.hud_zones.set_game_rect(rect)

    def _set_system_status_mini(self, text: str, color: str = "#93C5FD") -> None:
        """更新系统运行状态文案；当多区浮窗开启时直接显示在左上主迷你栏，避免与右下浮窗内容重叠。"""
        self._last_sys_notice = text
        self._last_sys_color = color
        if self.hud_zones.enabled:
            self.mini_go_lbl.setText(text)
            self.mini_go_lbl.setToolTip(text)
            self.mini_go_lbl.setStyleSheet(f"color: {color}; background: transparent;")
            self.mini_next_lbl.hide()
            self._sync_collapsed_height_if_needed()

    def _apply_mini_hud_mode(self) -> None:
        """根据多区浮窗开关，切换左上迷你窗为「系统运行状态」或「单指令+下张牌概率」。"""
        if self.hud_zones.enabled:
            self.mini_go_lbl.setText(self._last_sys_notice)
            self.mini_go_lbl.setToolTip(self._last_sys_notice)
            self.mini_go_lbl.setStyleSheet(f"color: {self._last_sys_color}; background: transparent;")
            self.mini_next_lbl.hide()
        else:
            self.mini_go_lbl.setText(self._last_mini_advice_text)
            self.mini_go_lbl.setToolTip(self._last_mini_advice_text)
            self.mini_go_lbl.setStyleSheet(f"color: {self._last_mini_advice_color}; background: transparent;")
            if self._last_mini_next_text:
                self.mini_next_lbl.setText(self._last_mini_next_text)
                self.mini_next_lbl.setToolTip(self._last_mini_next_text)
                self.mini_next_lbl.show()
            else:
                self.mini_next_lbl.hide()
        self._sync_collapsed_height_if_needed()

    def toggle_hud_zones(self) -> None:
        """一键开关游戏原生空位多区贴合浮窗。"""
        new_flag = not self.hud_zones.enabled
        self.hud_zones.set_enabled(new_flag)
        if hasattr(self, "btn_hud_zones"):
            self.btn_hud_zones.setText("浮窗:开" if new_flag else "浮窗:关")
        self._apply_mini_hud_mode()
        self.status_lbl.setText(
            "已开启多区穿透浮窗（左上专注系统状态，右下/对手/商店贴合显示）"
            if new_flag
            else "已关闭多区贴合浮窗（已切回左上小窗显示指令与下张概率）"
        )

    def _format_go_shop_mini(self, advice: Any) -> str:
        if advice is None:
            return "🛒 等待进店"
        tag = self._go_model_tag()
        tag_str = f"({tag}) " if tag else ""
        if not getattr(advice, "options", None):
            return f"🛒 {tag_str}{getattr(advice, 'headline', '等待进店')}"
        top = advice.options[0]
        return f"🛒 {tag_str}{top.label} ({top.prob * 100:.0f}%)"

    def _format_go_table_mini(self, advice: Any, solve_result: Optional[Any] = None) -> str:
        if advice is None and solve_result is None:
            return "等待出牌回合"
        options = list(getattr(advice, "options", None) or []) if advice is not None else []
        if solve_result is not None:
            rec = getattr(solve_result, "recommendation", "")
            if rec == "RISK_DRAW":
                action_cn = "🟠 搏命抽"
            elif rec == "DRAW":
                action_cn = "🟢 抽牌"
            elif rec == "STAND":
                action_cn = "🔴 停牌"
            else:
                action_cn = options[0].label if options else "等待"
            bust_pct = float(getattr(solve_result, "immediate_bust_prob", 0.0)) * 100.0
            score = int(getattr(solve_result, "current_score", 0))
            lim = int(getattr(solve_result, "current_limit", 21))
            soft_aces = int(getattr(solve_result, "soft_aces", 0))
            hard_aces = int(getattr(solve_result, "hard_aces", 0))
            ace_str = format_ace_status(soft_aces, hard_aces)
            a11_tag = f" · {ace_str}" if ace_str else ""

            rev_s = getattr(solve_result, "revive_safe_prob", None)
            rev_v = getattr(solve_result, "revive_survive_prob", None)
            rev_b = getattr(solve_result, "revive_bust_prob", None)
            if rev_s is not None and rev_v is not None and rev_b is not None:
                prob_str = (
                    f"安{rev_s * 100:.0f}%/复生不死{rev_v * 100:.0f}%/爆{rev_b * 100:.0f}%"
                )
            else:
                prob_str = f"爆{bust_pct:.0f}%"

            hooks = list(getattr(solve_result, "active_blessing_hooks", None) or [])
            short_hooks = []
            for h in hooks:
                if h.startswith("顶牌") or h.startswith("下张咒符"):
                    continue
                name = h.split("(", 1)[0].strip()
                if name and name not in short_hooks:
                    short_hooks.append(name)
                if len(short_hooks) >= 2:
                    break
            hook_tag = f" · {'/'.join(short_hooks)}" if short_hooks else ""
            return f"{action_cn}({score}/{lim}) · {prob_str}{a11_tag}{hook_tag}"
        action_cn = options[0].label if options else "等待"
        bust_pct = float(getattr(advice, "bust_rate", None) or 0.0) * 100.0
        return f"{action_cn} · 爆{bust_pct:.0f}%"

    def _emit_phase_hint(self, phase: str) -> None:
        if self._closing:
            return
        try:
            self.bridge.phase_hint_signal.emit(phase)
        except RuntimeError:
            pass

    def _init_ui(self) -> None:
        self.setWindowTitle("终末地 · 巫数乱斗 开源只读小助手")
        # 去掉 Qt.WindowType.Tool，使窗口显示在任务栏中，支持标准最小化/点击任务栏或按 F6 恢复
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        # 停靠在屏幕上边缘靠左空白区，彻底避开 TAB 玩家名、左侧青色条与右侧商店卡片
        self.setWindowOpacity(0.93)
        self.setStyleSheet("background-color: #0F131C;")
        self.setMinimumSize(400, 62)
        self.setMaximumSize(680, 900)
        self.resize(self._user_width, self._expanded_height)
        self.move(180, 6)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)

        self.container = QFrame()
        self.container.setObjectName("container")
        self.container.setStyleSheet(
            """
            QFrame#container {
                background-color: #0F131C;
                border: 1px solid rgba(240, 210, 40, 210);
            }
            QLabel {
                color: #EAECEF;
                font-family: "Microsoft YaHei UI", "Segoe UI";
            }
            QPushButton {
                background-color: rgba(42, 52, 70, 225);
                color: #F8FAFC;
                border: 1px solid rgba(120, 140, 170, 140);
                border-radius: 4px;
                padding: 3px 6px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: rgba(66, 82, 110, 240);
                border-color: #F0D228;
            }
            QTextEdit {
                background-color: rgba(10, 13, 20, 220);
                color: #E2E8F0;
                border: 1px solid rgba(100, 116, 139, 120);
                border-radius: 5px;
                padding: 6px;
                font-family: "Microsoft YaHei UI", "Consolas";
                font-size: 12px;
            }
            """
        )
        root_layout.addWidget(self.container)

        layout = QVBoxLayout(self.container)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        # Header (always visible)
        hdr = QHBoxLayout()
        hdr.setSpacing(4)
        title_lbl = QLabel("巫数乱斗")
        title_lbl.setFont(QFont("Microsoft YaHei UI", 10, QFont.Weight.Bold))
        title_lbl.setStyleSheet("color: #F0D228;")
        hdr.addWidget(title_lbl)

        self.route_badge = QLabel("未定型")
        self.route_badge.setStyleSheet(
            "background-color: rgba(71, 85, 105, 220); color: #F8FAFC; padding: 2px 6px; border-radius: 3px; font-size: 11px; font-weight: bold;"
        )
        hdr.addWidget(self.route_badge)
        hdr.addStretch()

        self.watch_badge = QLabel("● 监控")
        self.watch_badge.setStyleSheet(
            "background-color: rgba(16, 185, 129, 190); color: white; padding: 2px 5px; border-radius: 3px; font-size: 11px; font-weight: bold;"
        )
        hdr.addWidget(self.watch_badge)

        self.mode_badge = QLabel("可点击")
        self.mode_badge.setStyleSheet(
            "background-color: rgba(59, 130, 246, 180); color: white; padding: 2px 5px; border-radius: 3px; font-size: 11px;"
        )
        hdr.addWidget(self.mode_badge)

        self.btn_help = QPushButton("?")
        self.btn_help.setToolTip(f"关于与 Bug 反馈（项目主页 / 提交日志指引：{PROJECT_REPO_URL}）")
        self.btn_help.setFixedSize(22, 22)
        self.btn_help.clicked.connect(self.open_feedback_dialog)
        hdr.addWidget(self.btn_help)

        self.btn_collapse = QPushButton("▴")
        self.btn_collapse.setToolTip("收起/展开详细面板 (快捷键 F5)")
        self.btn_collapse.setFixedSize(22, 22)
        self.btn_collapse.clicked.connect(self.toggle_collapse)
        hdr.addWidget(self.btn_collapse)

        self.btn_min = QPushButton("—")
        self.btn_min.setToolTip("最小化到任务栏 (快捷键 F6)")
        self.btn_min.setFixedSize(22, 22)
        self.btn_min.clicked.connect(self.toggle_minimize_restore)
        hdr.addWidget(self.btn_min)

        btn_close = QPushButton("×")
        btn_close.setToolTip("关闭助手")
        btn_close.setFixedSize(22, 22)
        btn_close.clicked.connect(self.close)
        hdr.addWidget(btn_close)
        layout.addLayout(hdr)

        # Always-visible Compact Mini Single-Advice HUD (stays on screen even when collapsed!)
        self.mini_hud = QFrame()
        self.mini_hud.setObjectName("miniHud")
        self.mini_hud.setStyleSheet(
            """
            QFrame#miniHud {
                background-color: rgba(18, 25, 39, 235);
                border: 1px solid rgba(100, 116, 139, 140);
                border-radius: 5px;
            }
            """
        )
        mini_layout = QVBoxLayout(self.mini_hud)
        mini_layout.setContentsMargins(7, 4, 7, 4)
        mini_layout.setSpacing(2)

        # 旧双行标签保留对象作向后兼容，但默认隐藏，界面只保留唯一主建议 mini_go_lbl，彻底消除双建议混乱
        self.mini_table_lbl = QLabel("🎴 牌桌：等待出牌回合")
        self.mini_table_lbl.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
        self.mini_table_lbl.setStyleSheet("color: #93C5FD; background: transparent;")
        self.mini_table_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.mini_table_lbl.hide()
        mini_layout.addWidget(self.mini_table_lbl)

        self.mini_shop_lbl = QLabel("🛒 商店：等待进店（按 F5 展开/收起详情）")
        self.mini_shop_lbl.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
        self.mini_shop_lbl.setStyleSheet("color: #FDE047; background: transparent;")
        self.mini_shop_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.mini_shop_lbl.hide()
        mini_layout.addWidget(self.mini_shop_lbl)

        init_mini_txt = (
            self._last_sys_notice if self.hud_zones.enabled else "等待入局（按 F5 展开工具/牌库）"
        )
        init_mini_col = self._last_sys_color if self.hud_zones.enabled else "#C4B5FD"
        self.mini_go_lbl = QLabel(init_mini_txt)
        self.mini_go_lbl.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
        self.mini_go_lbl.setStyleSheet(f"color: {init_mini_col}; background: transparent;")
        self.mini_go_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.mini_go_lbl.setFixedHeight(20)
        mini_layout.addWidget(self.mini_go_lbl)

        # 第 2 行：牌桌下张牌概率（仅在牌库可信且非全同牌>3张时显示，其余时候彻底隐藏）
        self.mini_next_lbl = QLabel("")
        self.mini_next_lbl.setFont(QFont("Microsoft YaHei UI", 8))
        self.mini_next_lbl.setStyleSheet("color: #CBD5E1; background: transparent;")
        self.mini_next_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.mini_next_lbl.setFixedHeight(17)
        self.mini_next_lbl.hide()
        mini_layout.addWidget(self.mini_next_lbl)
        layout.addWidget(self.mini_hud)

        # Collapsible body container (compact tool & deck verification drawer)
        self.body_widget = QWidget()
        self.body_widget.setStyleSheet("background-color: transparent;")
        body_layout = QVBoxLayout(self.body_widget)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(6)
        layout.addWidget(self.body_widget)

        # Compact Toolbar + Archetype ComboBox (replaces bulky 9-button row)
        bar = QHBoxLayout()
        bar.setSpacing(4)
        self.arch_combo = QComboBox()
        self.arch_combo.setToolTip("自动识别或手动锁定构筑流派")
        self.arch_combo.setStyleSheet(
            "QComboBox { background-color: rgba(30, 41, 59, 230); color: #F8FAFC; "
            "border: 1px solid rgba(120, 140, 170, 150); border-radius: 4px; "
            "padding: 2px 6px; font-size: 11px; }"
            "QComboBox QAbstractItemView { background-color: #1E293B; color: #F8FAFC; selection-background-color: #D97706; }"
        )
        for arch_id, label in ARCHETYPE_QUICK_BUTTONS:
            self.arch_combo.addItem(f"流派:{label}", arch_id)
        self.arch_combo.currentIndexChanged.connect(self._on_arch_combo_changed)
        bar.addWidget(self.arch_combo)

        self.btn_hud_zones = QPushButton("浮窗:开" if self.hud_zones.enabled else "浮窗:关")
        self.btn_hud_zones.setToolTip("开关游戏贴合多区穿透浮窗（抽牌旁 / 对手下方 / 商店卡顶）")
        self.btn_hud_zones.clicked.connect(self.toggle_hud_zones)
        self.btn_watch = QPushButton("暂停(F7)")
        self.btn_watch.clicked.connect(self.toggle_auto_watch)
        self.btn_scan = QPushButton("重扫(F8)")
        self.btn_scan.clicked.connect(self.on_force_scan)
        self.btn_pass = QPushButton("穿透(F9)")
        self.btn_pass.clicked.connect(self.toggle_click_through)
        self.btn_new = QPushButton("新局(F10)")
        self.btn_new.clicked.connect(self.on_new_game)
        bar.addWidget(self.btn_hud_zones)
        bar.addWidget(self.btn_watch)
        bar.addWidget(self.btn_scan)
        bar.addWidget(self.btn_pass)
        bar.addWidget(self.btn_new)
        body_layout.addLayout(bar)
        self._update_archetype_buttons()

        # Primary Build Route Strip
        self.route_card = QLabel("当前路线：尚未定型（进商店看发牌，或点上方流派按钮锁定）")
        self.route_card.setWordWrap(True)
        self.route_card.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        self.route_card.setMaximumHeight(86)
        self.route_card.setStyleSheet(
            "background-color: rgba(30, 41, 59, 220); border-left: 3px solid #F0D228; padding: 6px 8px; font-size: 12px; color: #F8FAFC;"
        )
        body_layout.addWidget(self.route_card)

        # Headline Action Banner (unified single recommendation, synced with Go)
        self.banner = QLabel("已开启实时监控：按 F5 收起为极窄单指令顶栏，不挡画面")
        self.banner.setWordWrap(True)
        self.banner.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        self.banner.setMaximumHeight(52)
        self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner.setFont(QFont("Microsoft YaHei UI", 11, QFont.Weight.Bold))
        self.banner.setStyleSheet(
            "background-color: rgba(109, 40, 217, 210); color: #FFFFFF; padding: 7px; border-radius: 6px;"
        )
        body_layout.addWidget(self.banner)

        # Compact 21-point secondary strip (hidden by default to avoid duplicate advice clutter)
        self.blackjack_strip = QLabel("牌桌速览：等待进入出牌回合")
        self.blackjack_strip.setWordWrap(True)
        self.blackjack_strip.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        self.blackjack_strip.setStyleSheet(
            "background-color: rgba(15, 23, 42, 200); color: #93C5FD; padding: 5px 8px; border-radius: 4px; font-size: 11px;"
        )
        self.blackjack_strip.hide()
        body_layout.addWidget(self.blackjack_strip)

        # Main detail area
        self.detail_box = QTextEdit()
        self.detail_box.setReadOnly(True)
        self.detail_box.setMinimumHeight(180)
        body_layout.addWidget(self.detail_box, 1)

        # Dedicated Opponent Scout Panel (supports switching across all 3 scouted opponents + full-table overview)
        self.scout_panel = QFrame()
        self.scout_panel.setObjectName("scoutPanel")
        self.scout_panel.setStyleSheet(
            """
            QFrame#scoutPanel {
                background-color: rgba(45, 29, 14, 235);
                border: 1px solid rgba(245, 158, 11, 175);
                border-left: 4px solid #F59E0B;
                border-radius: 5px;
            }
            """
        )
        scout_layout = QVBoxLayout(self.scout_panel)
        scout_layout.setContentsMargins(8, 6, 8, 6)
        scout_layout.setSpacing(4)

        # Row 1: Opponent switcher tabs bar (up to 3 opponents + "全桌" overview + hide button)
        scout_tabs_row = QHBoxLayout()
        scout_tabs_row.setSpacing(4)

        self.scout_count_lbl = QLabel("🕵️ 0/3")
        self.scout_count_lbl.setStyleSheet(
            "color: #F59E0B; font-size: 11px; font-weight: bold; background: transparent;"
        )
        scout_tabs_row.addWidget(self.scout_count_lbl)

        self.scout_tabs_container = QWidget()
        self.scout_tabs_container.setStyleSheet("background: transparent;")
        self.scout_tabs_layout = QHBoxLayout(self.scout_tabs_container)
        self.scout_tabs_layout.setContentsMargins(0, 0, 0, 0)
        self.scout_tabs_layout.setSpacing(3)
        scout_tabs_row.addWidget(self.scout_tabs_container, 1)

        self.btn_scout_all = QPushButton("全桌")
        self.btn_scout_all.setToolTip("一屏总览所有已侦察对手的流派与弱点")
        self.btn_scout_all.setFixedHeight(20)
        self.btn_scout_all.clicked.connect(lambda: self.select_scout_opponent("__ALL__"))
        self.btn_scout_all.hide()
        scout_tabs_row.addWidget(self.btn_scout_all)

        btn_hide_scout = QPushButton("×")
        btn_hide_scout.setToolTip("收起对手情报栏（可点右下角「对手」按钮随时复看）")
        btn_hide_scout.setFixedSize(18, 18)
        btn_hide_scout.clicked.connect(self.scout_panel.hide)
        scout_tabs_row.addWidget(btn_hide_scout)
        scout_layout.addLayout(scout_tabs_row)

        # Row 2: Active opponent headline / archetype verdict
        self.scout_title_lbl = QLabel("🕵️ 对手情报侦察")
        self.scout_title_lbl.setWordWrap(True)
        self.scout_title_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        self.scout_title_lbl.setFont(QFont("Microsoft YaHei UI", 9, QFont.Weight.Bold))
        self.scout_title_lbl.setStyleSheet("color: #FBBF24; background: transparent;")
        scout_layout.addWidget(self.scout_title_lbl)

        # Row 3: Key facts, threat peak, weakness / counter advice
        self.scout_body_lbl = QLabel("")
        self.scout_body_lbl.setWordWrap(True)
        self.scout_body_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        self.scout_body_lbl.setStyleSheet("color: #FDE68A; font-size: 11px; background: transparent;")
        scout_layout.addWidget(self.scout_body_lbl)

        self.scout_panel.hide()
        body_layout.addWidget(self.scout_panel)

        # Footer (with QSizeGrip so user can freely resize expanded window anytime)
        foot = QHBoxLayout()
        foot.setSpacing(4)
        owner_tag = self.parser.my_player_name or "自动识别"
        self.status_lbl = QLabel(f"已绑定[{owner_tag}] · F5收起 · F6最小化 · F8重扫 · F9穿透")
        self.status_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.status_lbl.setStyleSheet("font-size: 11px; color: #94A3B8;")
        foot.addWidget(self.status_lbl, 1)

        self.btn_scout_toggle = QPushButton("对手(0/3)")
        self.btn_scout_toggle.setToolTip("展开/收起底部全桌对手侦察栏，随时复看已侦察对手阵容与弱点")
        self.btn_scout_toggle.clicked.connect(self.toggle_scout_panel)
        self._update_scout_toggle_badge()
        foot.addWidget(self.btn_scout_toggle)

        btn_copy = QPushButton("复制局面JSON")
        btn_copy.clicked.connect(self.on_copy_json)
        foot.addWidget(btn_copy)

        self.size_grip = QSizeGrip(self)
        self.size_grip.setFixedSize(14, 14)
        self.size_grip.setToolTip("拖拽调整窗口大小（双击顶部标题栏可恢复默认尺寸）")
        foot.addWidget(self.size_grip, 0, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight)
        body_layout.addLayout(foot)

    def _start_hotkeys(self) -> None:
        """
        优先使用 Win32 RegisterHotKey + QAbstractNativeEventFilter 接收 WM_HOTKEY，
        成功注册的热键会被系统直接消费（防止云游戏浏览器中按 F5 刷新页面掉线）；
        若某个热键被系统占用注册失败，则仅对失败键优雅回退到 GetAsyncKeyState 轮询（检查 0x8000 | 0x0001）。
        """
        user32 = ctypes.windll.user32
        user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        user32.RegisterHotKey.restype = wintypes.BOOL
        user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.UnregisterHotKey.restype = wintypes.BOOL
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short
        self._user32 = user32

        # VK_F5=0x74, VK_F6=0x75, VK_F7=0x76, VK_F8=0x77, VK_F9=0x78, VK_F10=0x79
        hotkey_defs = [
            (1001, 0x74, self.bridge.hotkey_collapse),
            (1002, 0x75, self.bridge.hotkey_minimize),
            (1003, 0x76, self.bridge.hotkey_toggle_watch),
            (1004, 0x77, self.bridge.hotkey_scan),
            (1005, 0x78, self.bridge.hotkey_clickthrough),
            (1006, 0x79, self.bridge.hotkey_new_game),
        ]
        MOD_NOREPEAT = 0x4000
        self._registered_hotkey_signals.clear()
        self._fallback_hotkeys.clear()
        for hk_id, vk, sig in hotkey_defs:
            try:
                ok = bool(user32.RegisterHotKey(None, hk_id, MOD_NOREPEAT, vk))
            except Exception:
                ok = False
            if ok:
                self._registered_hotkey_signals[hk_id] = sig
            else:
                self._fallback_hotkeys[vk] = sig
                try:
                    user32.GetAsyncKeyState(vk)
                except Exception:
                    pass

        app = QApplication.instance()
        if self._registered_hotkey_signals and app is not None:
            self._native_hotkey_filter = _HotkeyNativeEventFilter(self)
            app.installNativeEventFilter(self._native_hotkey_filter)

        if self._fallback_hotkeys:
            self._key_was_down = {vk: False for vk in self._fallback_hotkeys}
            self._hotkey_timer = QTimer(self)
            self._hotkey_timer.setInterval(40)
            self._hotkey_timer.timeout.connect(self._poll_global_hotkeys)
            self._hotkey_timer.start()

    def _poll_global_hotkeys(self) -> None:
        if self._closing:
            return
        for vk, sig in self._fallback_hotkeys.items():
            raw_state = int(self._user32.GetAsyncKeyState(vk))
            is_down = bool(raw_state & 0x8000)
            was_pressed = bool(raw_state & 0x0001)
            if is_down:
                if not self._key_was_down[vk]:
                    sig.emit()
                self._key_was_down[vk] = True
            else:
                if was_pressed and not self._key_was_down[vk]:
                    sig.emit()
                self._key_was_down[vk] = False

    def _cleanup_hotkeys(self) -> None:
        if hasattr(self, "_hotkey_timer") and self._hotkey_timer is not None:
            self._hotkey_timer.stop()
        app = QApplication.instance()
        if app is not None and self._native_hotkey_filter is not None:
            try:
                app.removeNativeEventFilter(self._native_hotkey_filter)
            except Exception as exc:
                print(f"[OverlayWindow] removeNativeEventFilter 失败: {exc}", file=sys.stderr, flush=True)
            self._native_hotkey_filter = None
        if hasattr(self, "_user32") and self._registered_hotkey_signals:
            for hk_id in list(self._registered_hotkey_signals.keys()):
                try:
                    self._user32.UnregisterHotKey(None, hk_id)
                except Exception as exc:
                    print(f"[OverlayWindow] UnregisterHotKey({hk_id}) 失败: {exc}", file=sys.stderr, flush=True)
            self._registered_hotkey_signals.clear()

    def _on_arch_combo_changed(self, idx: int) -> None:
        if not hasattr(self, "arch_combo") or idx < 0:
            return
        aid = self.arch_combo.itemData(idx)
        if aid != self.state.manual_archetype:
            self.select_archetype(aid)

    def _update_archetype_buttons(self) -> None:
        cur = self.state.manual_archetype
        if hasattr(self, "arch_combo"):
            self.arch_combo.blockSignals(True)
            for i in range(self.arch_combo.count()):
                if self.arch_combo.itemData(i) == cur:
                    self.arch_combo.setCurrentIndex(i)
                    break
            self.arch_combo.blockSignals(False)
        if self._collapsed:
            self._body_dirty = True
            return
        for arch_id, btn in self.arch_buttons.items():
            if arch_id == cur:
                btn.setStyleSheet(
                    "background-color: rgba(217, 119, 6, 235); color: #FFFFFF; "
                    "border: 1px solid #FDE047; border-radius: 4px; padding: 2px 4px; "
                    "font-size: 11px; font-weight: bold;"
                )
            else:
                btn.setStyleSheet(
                    "background-color: rgba(30, 41, 59, 220); color: #CBD5E1; "
                    "border: 1px solid rgba(100, 116, 139, 130); border-radius: 4px; padding: 2px 4px; "
                    "font-size: 11px;"
                )

    def select_archetype(self, arch_id: Optional[str]) -> None:
        """一键手动锁定流派或切回自动识别，并立即刷新构筑与商店评分。"""
        self.state.manual_archetype = arch_id
        self.watcher.update_manual_archetype(arch_id)
        self._update_archetype_buttons()
        if arch_id is None:
            self.status_lbl.setText("已切回【自动识别流派】模式")
        else:
            acfg = self.db.archetypes.get(arch_id, {})
            self.status_lbl.setText(f"已手动锁定构筑路线：【{acfg.get('label', arch_id)}】")

        if self.state.shop_items:
            self._render_shop_view()
        else:
            self._refresh_build_view()

    def _flush_dirty_body(self) -> None:
        self._update_archetype_buttons()
        if self._last_body_render_kind == "shop" and self.state.shop_items:
            self._render_shop_view()
        else:
            self._refresh_build_view(just_synced=self._last_just_synced)
        if self._pending_scout_dirty or (self._active_scout_key and self.state.scouted_opponents):
            self._pending_scout_dirty = False
            self._rebuild_scout_tabs()
            if self._active_scout_key:
                self.select_scout_opponent(self._active_scout_key)
        else:
            self._update_scout_toggle_badge()
        self._body_dirty = False

    def reset_window_size(self) -> None:
        """一键恢复默认舒适宽高，防止任何异常缩放。"""
        self._user_width = self._default_width
        self._expanded_height = self._default_expanded_height
        self.set_collapsed(self._collapsed, preserve_current_size=False)

    def _max_allowed_expanded_height(self) -> int:
        scr = self.screen() or QApplication.primaryScreen()
        if scr is not None:
            avail_h = int(scr.availableGeometry().height())
            return max(480, min(860, avail_h - 60))
        return 760

    def _collapsed_target_height(self) -> int:
        if hasattr(self, "mini_next_lbl") and not self.mini_next_lbl.isHidden():
            return 84
        return 66

    def _sync_collapsed_height_if_needed(self) -> None:
        if not self._collapsed:
            return
        th = self._collapsed_target_height()
        if self.height() != th:
            self._layout_transitioning = True
            try:
                self.setMinimumSize(0, 0)
                self.setMaximumSize(16777215, 16777215)
                if self.container.layout() is not None:
                    self.container.layout().activate()
                if self.layout() is not None:
                    self.layout().activate()
                self.setFixedSize(self._user_width, th)
                self.resize(self._user_width, th)
            finally:
                self._layout_transitioning = False

    def set_collapsed(self, collapsed: bool, *, preserve_current_size: bool = True) -> None:
        """设置收起/展开状态：原子刷新零抖动、锁定合理宽高绝不被长文案撑宽拉长。"""
        self._collapsed = bool(collapsed)
        self._layout_transitioning = True
        self.setUpdatesEnabled(False)
        try:
            if self._collapsed:
                if preserve_current_size:
                    if self.height() > 160:
                        self._expanded_height = max(
                            400, min(self._max_allowed_expanded_height(), int(self.height()))
                        )
                    if 380 <= self.width() <= 680:
                        self._user_width = int(self.width())
                self.body_widget.hide()
                self.btn_collapse.setText("▾")
                self.container.layout().setContentsMargins(10, 6, 10, 6)
                self.container.layout().setSpacing(4)
                # 先清掉展开态的 minimumHeight 并激活布局，再锁定紧凑高度，避免 Windows Qt 高度卡在旧值
                self.setMinimumSize(0, 0)
                self.setMaximumSize(16777215, 16777215)
                if self.container.layout() is not None:
                    self.container.layout().activate()
                if self.layout() is not None:
                    self.layout().activate()
                target_h = self._collapsed_target_height()
                self.setFixedSize(self._user_width, target_h)
                self.resize(self._user_width, target_h)
            else:
                max_h = self._max_allowed_expanded_height()
                target_h = max(440, min(max_h, int(self._expanded_height)))
                self.setMinimumSize(400, 380)
                self.setMaximumSize(680, max_h)
                self.container.layout().setContentsMargins(10, 8, 10, 8)
                self.container.layout().setSpacing(6)
                if self._body_dirty:
                    self._flush_dirty_body()
                self.body_widget.show()
                self.btn_collapse.setText("▴")
                if self.container.layout() is not None:
                    self.container.layout().activate()
                if self.layout() is not None:
                    self.layout().activate()
                self.resize(self._user_width, target_h)
        finally:
            self.setUpdatesEnabled(True)
            self._layout_transitioning = False
            self.update()
        QTimer.singleShot(
            20,
            lambda: (not self._closing) and self._apply_win32_click_through(self._click_through),
        )

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self._layout_transitioning and not self._collapsed:
            w = int(self.width())
            h = int(self.height())
            if 400 <= w <= 680:
                self._user_width = w
            if 420 <= h <= self._max_allowed_expanded_height():
                self._expanded_height = h

    def toggle_collapse(self) -> None:
        """收起/展开切换（F5 快捷键或点击标题栏 ▾/▴ 按钮触发）。"""
        self.set_collapsed(not self._collapsed)

    def toggle_minimize_restore(self) -> None:
        """最小化到 Windows 任务栏，或从任务栏恢复置顶显示（F6 快捷键触发）。"""
        if self.isMinimized():
            self.showNormal()
            self.raise_()
            QTimer.singleShot(
                30,
                lambda: (not self._closing) and self._apply_win32_click_through(self._click_through),
            )
        else:
            self.showMinimized()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and not self.isMinimized():
            QTimer.singleShot(
                30,
                lambda: (not self._closing) and self._apply_win32_click_through(self._click_through),
            )

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # 默认关闭抓屏隐身（确保远程桌面/串流/录屏下都能正常看到悬浮窗）
        self._apply_capture_exclusion(False)
        self._apply_win32_click_through(self._click_through)

    def closeEvent(self, event) -> None:
        self._closing = True
        self._cleanup_hotkeys()
        self.watcher.stop()
        try:
            self.hud_zones.close_all()
        except Exception:
            pass
        super().closeEvent(event)

    def _apply_capture_exclusion(self, enable: bool = False) -> bool:
        """可选开关 WDA_EXCLUDEFROMCAPTURE（默认关闭，防止远程串流/投屏下窗口不可见）。"""
        try:
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            fn = user32.SetWindowDisplayAffinity
            fn.argtypes = [wintypes.HWND, wintypes.DWORD]
            fn.restype = wintypes.BOOL
            affinity = 0x00000011 if enable else 0x00000000
            return bool(fn(hwnd, affinity))
        except Exception as exc:
            print(f"[OverlayWindow] _apply_capture_exclusion 失败: {exc}", file=sys.stderr, flush=True)
            return False

    def _apply_win32_click_through(self, enable: bool) -> bool:
        """
        64 位兼容 Win32 鼠标穿透 + SetWindowPos(SWP_FRAMECHANGED) 强制刷新 DWM 命中测试。
        """
        try:
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            GWL_EXSTYLE = -20
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_LAYERED = 0x00080000

            get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
            set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
            get_long.argtypes = [wintypes.HWND, ctypes.c_int]
            get_long.restype = ctypes.c_ssize_t
            set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
            set_long.restype = ctypes.c_ssize_t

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

            style = int(get_long(hwnd, GWL_EXSTYLE))
            if enable:
                style |= WS_EX_TRANSPARENT | WS_EX_LAYERED
            else:
                style &= ~WS_EX_TRANSPARENT
            set_long(hwnd, GWL_EXSTYLE, style)

            SWP_NOMOVE = 0x0002
            SWP_NOSIZE = 0x0001
            SWP_NOZORDER = 0x0004
            SWP_NOACTIVATE = 0x0010
            SWP_FRAMECHANGED = 0x0020
            set_pos(hwnd, 0, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED)

            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, enable)
            new_style = int(get_long(hwnd, GWL_EXSTYLE))
            return bool(new_style & WS_EX_TRANSPARENT) == enable
        except Exception as exc:
            print(f"[OverlayWindow] _apply_win32_click_through 失败: {exc}", file=sys.stderr, flush=True)
            return False

    def toggle_click_through(self) -> None:
        self._click_through = not self._click_through
        if self._click_through:
            self.setWindowOpacity(0.80)
            self.mode_badge.setText("穿透中(F9解)")
            self.mode_badge.setStyleSheet(
                "background-color: rgba(234, 179, 8, 220); color: #111827; padding: 2px 5px; border-radius: 3px; font-size: 11px; font-weight: bold;"
            )
            self.btn_pass.setText("解锁(F9)")
            self.status_lbl.setText("已开启鼠标穿透（鼠标点击将直接落到游戏，按 F9 解锁 / F5 展开）")
        else:
            self.setWindowOpacity(0.93)
            self.mode_badge.setText("可点击")
            self.mode_badge.setStyleSheet(
                "background-color: rgba(59, 130, 246, 180); color: white; padding: 2px 5px; border-radius: 3px; font-size: 11px;"
            )
            self.btn_pass.setText("穿透(F9)")
            self.status_lbl.setText("已关闭鼠标穿透（当前可拖动/点击悬浮窗按钮）")
        # 必须在 setWindowOpacity 之后设置 Win32 扩展样式，防止 Qt 重写窗口样式标志
        self._apply_win32_click_through(self._click_through)

    def toggle_auto_watch(self) -> None:
        new_flag = not self.watcher.enabled
        self.watcher.set_enabled(new_flag)
        if new_flag:
            self.watch_badge.setText("● 监控")
            self.watch_badge.setStyleSheet(
                "background-color: rgba(16, 185, 129, 190); color: white; padding: 2px 5px; border-radius: 3px; font-size: 11px; font-weight: bold;"
            )
            self.btn_watch.setText("暂停(F7)")
            self.status_lbl.setText("已恢复后台全自动实时监控")
            self._set_system_status_mini("⏳ 监控中 · 正在扫描当前游戏画面...", "#6EE7B7")
        else:
            self.watch_badge.setText("⏸ 暂停")
            self.watch_badge.setStyleSheet(
                "background-color: rgba(100, 116, 139, 190); color: white; padding: 2px 5px; border-radius: 3px; font-size: 11px;"
            )
            self.btn_watch.setText("恢复(F7)")
            self.status_lbl.setText("实时监控已暂停（可按 F8 单次扫描或 F7 恢复）")
            self.hud_zones.hide_all()
            self._set_system_status_mini("⏸ 监控已暂停（按 F7 恢复 / F8 单次重扫）", "#94A3B8")

    def on_force_scan(self) -> None:
        self.status_lbl.setText("正在强制刷新当前游戏画面...")
        self._set_system_status_mini("🔄 正在强制重扫当前游戏画面...", "#FDE047")
        self.watcher.trigger_force_scan()

    def on_new_game(self) -> None:
        new_state = GameState()
        self._generation = self.watcher.reset_state(new_state)
        self.state = new_state
        self.opponent_tracker.reset()
        self.hud_zones.hide_all()
        self._pending_scout_dirty = False
        self._active_scout_key = None
        self._clear_scout_tabs()
        self.scout_panel.hide()
        self._update_scout_toggle_badge()
        self._update_archetype_buttons()
        self.mini_table_lbl.setText("🎴 牌桌：等待出牌回合")
        self.mini_table_lbl.setStyleSheet("color: #93C5FD; background: transparent;")
        self.mini_shop_lbl.setText("🛒 商店：等待进店（按 F5 展开/收起详情）")
        self.mini_shop_lbl.setStyleSheet("color: #FDE047; background: transparent;")
        self._last_mini_advice_text = "等待入局（按 F5 展开工具/牌库）"
        self._last_mini_advice_color = "#C4B5FD"
        self._last_mini_next_text = None
        self._last_sys_notice = "⏳ 新局就绪 · 等待发牌（自动识别）"
        self._last_sys_color = "#93C5FD"
        self._apply_mini_hud_mode()
        self._last_go_advice = None
        self.status_lbl.setText("已开启新对局状态（已清空祝福、牌库、商店与对手侦察缓存）")
        self._refresh_build_view()

    def on_copy_json(self) -> None:
        payload = build_llm_shop_payload(self.state, self.db)
        QApplication.clipboard().setText(json.dumps(payload, ensure_ascii=False, indent=2))
        self.status_lbl.setText("已复制当前局面 JSON 到剪贴板")

    def _on_phase_hint(self, phase: str) -> None:
        if self._closing:
            return
        self._last_phase_name = phase
        if phase == "table_wait":
            # 抽牌阶段中按钮暂暗（等对手/开牌动画）：保持牌桌主浮窗与对手浮标继续稳稳显示，绝不抽完秒消
            r_tag = f"R{self.state.round_num} " if self.state.round_num else ""
            self.status_lbl.setText("牌桌回合等待中（保持浮窗显示，方便核对下张牌与对手祝福）")
            self._set_system_status_mini(f"⏳ 监控中 · {r_tag}等待对手 / 下一手", "#7DD3FC")
        elif phase == "idle":
            # 确认已离开当前阶段（退出商店或结算收牌离桌）后彻底清掉上一阶段浮窗，不残留挡手
            self.hud_zones.hide_all()
            r_tag = f"R{self.state.round_num} " if self.state.round_num else ""
            self.status_lbl.setText("监控待机中（动画/结算过渡，浮窗已自动隐藏）")
            self._set_system_status_mini(f"⏳ 监控中 · {r_tag}等待发牌 / 下一阶段", "#94A3B8")
        elif phase == "no_window":
            self.hud_zones.hide_all()
            self.status_lbl.setText("未检测到游戏窗口或已最小化，低耗等待中...")
            self._set_system_status_mini("⚠️ 未检测到游戏窗口（请切回游戏或勿最小化）", "#FBBF24")
        elif phase == "initial_deal":
            self.hud_zones.hide_all()
            self._set_system_status_mini("🔄 监控中 · 检测到开局发牌，自动读取10牌...", "#7DD3FC")
        elif phase.startswith("tab_"):
            self.hud_zones.hide_all()
            self._set_system_status_mini("🔄 监控中 · 正在读取牌库 / 祝福面板...", "#7DD3FC")
        elif phase.startswith("error:"):
            err_msg = phase[6:].strip()[:48]
            self.status_lbl.setText(f"抓图/监控异常：{err_msg}")
            self._set_system_status_mini(f"⚠️ 抓图异常：{err_msg}", "#F87171")

    def _clear_scout_tabs(self) -> None:
        for btn in self.scout_tab_buttons.values():
            self.scout_tabs_layout.removeWidget(btn)
            btn.deleteLater()
        self.scout_tab_buttons.clear()
        self.scout_count_lbl.setText("🕵️ 0/3")
        self.btn_scout_all.hide()

    def _update_scout_toggle_badge(self) -> None:
        n = len(self.state.scouted_opponents)
        label = f"对手({n}/3)" if n <= 3 else f"对手({n})"
        self.btn_scout_toggle.setText(label)
        if n > 0:
            self.btn_scout_toggle.setStyleSheet(
                "background-color: rgba(146, 64, 14, 230); color: #FEF3C7; "
                "border: 1px solid rgba(245, 158, 11, 200); border-radius: 4px; "
                "padding: 3px 6px; font-size: 11px; font-weight: bold;"
            )
        else:
            self.btn_scout_toggle.setStyleSheet(
                "background-color: rgba(30, 41, 59, 180); color: #94A3B8; "
                "border: 1px solid rgba(100, 116, 139, 110); border-radius: 4px; "
                "padding: 3px 6px; font-size: 11px;"
            )

    def _short_opponent_tab_label(self, name: str, intel: OpponentIntel) -> str:
        clean = re.sub(r"[#＃]\d+.*$", "", name).strip() or name.strip()
        if len(clean) > 4:
            if "的" in clean:
                tail = clean.rsplit("的", 1)[-1].strip()
                if 2 <= len(tail) <= 4:
                    clean = tail
                else:
                    clean = clean[:4]
            else:
                clean = clean[:4]
        if intel.arch_id and intel.arch_id in self.db.archetypes:
            short_arch = self.db.archetypes[intel.arch_id].get("short_label", intel.archetype_label[:3])
            short_arch = short_arch.rstrip("流")
        else:
            short_arch = "待看"
        return f"{clean}·{short_arch}"

    def _update_scout_tab_styles(self) -> None:
        active_css = (
            "background-color: rgba(217, 119, 6, 240); color: #FFFFFF; "
            "border: 1px solid #FDE047; border-radius: 4px; padding: 1px 5px; "
            "font-size: 11px; font-weight: bold;"
        )
        idle_css = (
            "background-color: rgba(78, 45, 16, 215); color: #FDE68A; "
            "border: 1px solid rgba(245, 158, 11, 120); border-radius: 4px; padding: 1px 5px; "
            "font-size: 11px;"
        )
        for key, btn in self.scout_tab_buttons.items():
            btn.setStyleSheet(active_css if key == self._active_scout_key else idle_css)
        self.btn_scout_all.setStyleSheet(active_css if self._active_scout_key == "__ALL__" else idle_css)

    def _rebuild_scout_tabs(self) -> None:
        self._clear_scout_tabs()
        scouts = list(self.state.scouted_opponents.items())
        n = len(scouts)
        self.scout_count_lbl.setText(f"🕵️ {n}/3" if n <= 3 else f"🕵️ {n}人")
        for key, sc in scouts:
            intel = diagnose_opponent(sc, self.db)
            btn = QPushButton(self._short_opponent_tab_label(sc.name, intel))
            btn.setFixedHeight(20)
            btn.setToolTip(f"{sc.name} ｜ {intel.archetype_label}（{intel.confidence}）\n{intel.key_facts}")
            btn.clicked.connect(lambda _checked=False, k=key: self.select_scout_opponent(k))
            self.scout_tab_buttons[key] = btn
            self.scout_tabs_layout.addWidget(btn)
        if n >= 2:
            self.btn_scout_all.show()
        else:
            self.btn_scout_all.hide()
        self._update_scout_tab_styles()
        self._update_scout_toggle_badge()

    def select_scout_opponent(self, scout_key: Optional[str]) -> None:
        """在底部对手侦察栏中切换查看指定对手，或传 '__ALL__' 查看全桌总览。"""
        if not self.state.scouted_opponents:
            self.scout_panel.hide()
            return

        if scout_key == "__ALL__":
            self._active_scout_key = "__ALL__"
            n = len(self.state.scouted_opponents)
            self.scout_title_lbl.setText(f"🕵️ 全桌对手阵容总览（已侦察 {n}/3 人）")
            rows: List[str] = []
            for sc in self.state.scouted_opponents.values():
                intel = diagnose_opponent(sc, self.db)
                short_arch = (
                    self.db.archetypes[intel.arch_id].get("short_label", intel.archetype_label)
                    if intel.arch_id and intel.arch_id in self.db.archetypes
                    else intel.archetype_label
                )
                weak_short = intel.weakness.split("；")[0]
                if len(weak_short) > 42:
                    weak_short = weak_short[:41] + "…"
                rows.append(f"• 【{intel.player_name}】{short_arch}({intel.confidence}) ｜ {intel.key_facts}")
                rows.append(f"   怕什么：{weak_short}")
            self.scout_body_lbl.setText("\n".join(rows))
            self._update_scout_tab_styles()
            self.scout_panel.show()
            return

        if scout_key not in self.state.scouted_opponents:
            scout_key = next(reversed(self.state.scouted_opponents.keys()))

        self._active_scout_key = scout_key
        scout = self.state.scouted_opponents[scout_key]
        intel: OpponentIntel = diagnose_opponent(scout, self.db)
        tier_tag = f" {intel.tier}" if intel.tier and intel.tier != "-" else ""
        self.scout_title_lbl.setText(
            f"🕵️ 对手【{intel.player_name}】→ {intel.archetype_label}{tier_tag}（{intel.confidence}）"
        )
        self.scout_body_lbl.setText(
            f"情报：{intel.key_facts} ｜ 威胁：{intel.threat_peak}\n"
            f"怕什么：{intel.weakness}"
        )
        self._update_scout_tab_styles()
        self.scout_panel.show()

    def toggle_scout_panel(self) -> None:
        """点击右下角「对手(n/3)」按钮随时展开或收起底部对手侦察栏。"""
        if not self.state.scouted_opponents:
            self.status_lbl.setText("尚未侦察对手：点开对手头像看一眼祝福或牌库即可自动记录")
            return
        if self.scout_panel.isHidden():
            self._rebuild_scout_tabs()
            target = self._active_scout_key
            if target != "__ALL__" and target not in self.state.scouted_opponents:
                target = next(reversed(self.state.scouted_opponents.keys()))
            self.select_scout_opponent(target)
        else:
            self.scout_panel.hide()

    def _render_opponent_scout(self, scout_key: str) -> None:
        if scout_key not in self.state.scouted_opponents:
            return
        scout = self.state.scouted_opponents[scout_key]
        # 同步给席位被动推理器（仅含祝福时才会绑定并浮出席位浮标；仅看牌库无祝福则隐藏不打扰）
        self.opponent_tracker.sync_all_tab_scouts(self.state, db=self.db)
        if scout.blessing_ids and self.hud_zones._last_table_args is not None:
            st_prev, res_prev, _ = self.hud_zones._last_table_args
            self.hud_zones.update_table(st_prev, res_prev, self.opponent_tracker)
        if not scout.blessing_ids:
            self._update_scout_toggle_badge()
            return
        self._active_scout_key = scout_key
        if self._collapsed:
            self._pending_scout_dirty = True
            self._body_dirty = True
            return
        self._rebuild_scout_tabs()
        self.select_scout_opponent(scout_key)

    def _on_parsed_snapshot(
        self,
        report: ParseReport,
        snapshot_state: GameState,
        elapsed_ms: float,
        gen: int,
    ) -> None:
        self._on_parsed_result(report, elapsed_ms, snapshot_state=snapshot_state, gen=gen)

    def _on_parsed_result(
        self,
        report: ParseReport,
        elapsed_ms: float,
        snapshot_state: Optional[GameState] = None,
        gen: Optional[int] = None,
    ) -> None:
        if self._closing:
            return
        if gen is not None and gen != self._generation:
            return
        if snapshot_state is not None:
            self.state = snapshot_state
        if self.hud_zones._game_rect is None:
            cur_rect = self.watcher.get_game_rect()
            if cur_rect is not None:
                self.hud_zones.set_game_rect(cur_rect)

        self._last_elapsed_ms = float(elapsed_ms)
        self._last_phase_name = report.phase
        self.status_lbl.setText(f"[{elapsed_ms:.0f}ms 自动] {report.summary}")
        if report.phase == "shop":
            plan = evaluate_shop_plan(self.state, self.db)
            self._render_shop_view(plan=plan)
            return

        if report.phase == "table":
            res = solve_turn(self.state)
            self._render_table_compact_view(solve_result=res)
            return

        if report.phase == "opponent_tab":
            if report.scout_player_key:
                self._render_opponent_scout(report.scout_player_key)
                sc = self.state.scouted_opponents.get(report.scout_player_key)
                if sc is not None:
                    b_cnt = len(sc.blessing_ids)
                    self._set_system_status_mini(
                        f"✅ 已侦察对手「{sc.name}」· 祝福{b_cnt} ({elapsed_ms:.0f}ms)",
                        "#FDE68A",
                    )
            return
        if report.phase == "tab_unverified":
            return
        if report.phase in ("tab_deck", "tab_blessings", "tab_hand", "initial_deal"):
            self._refresh_build_view(just_synced=report.phase)
            if report.phase == "initial_deal":
                self._set_system_status_mini(
                    f"✅ 开局已直读 {len(self.state.remaining_deck)} 张牌（免按TAB · {elapsed_ms:.0f}ms）",
                    "#86EFAC",
                )
            elif report.phase == "tab_deck":
                warn = " ⚠️残缺" if getattr(self.state, "deck_read_incomplete", False) else ""
                self._set_system_status_mini(
                    f"✅ 已同步己方牌库：{len(self.state.remaining_deck)} 张{warn} ({elapsed_ms:.0f}ms)",
                    "#86EFAC" if not warn else "#FBBF24",
                )
            elif report.phase == "tab_blessings":
                self._set_system_status_mini(
                    f"✅ 已同步己方祝福：{len(self.state.blessing_ids)} 条 ({elapsed_ms:.0f}ms)",
                    "#86EFAC",
                )
        else:
            self._refresh_build_view()

    def _update_route_header(self) -> None:
        diag = analyze_build(self.state, self.db)
        pr = diag.primary_route
        bless_txt = "、".join(self.state.blessing_names) if self.state.blessing_names else "未同步(点开左下「巫术祝福」)"
        mode_tag = "🔒手动" if diag.manual_override else ("自动" if diag.is_committed else "待定")
        short_name = pr.short_label or pr.label[:4]
        self.route_badge.setText(f"{'🔒' if diag.manual_override else ''}{short_name}")
        if diag.manual_override:
            self.route_badge.setStyleSheet(
                "background-color: rgba(217, 119, 6, 225); color: #FFFFFF; padding: 2px 6px; border-radius: 3px; font-size: 11px; font-weight: bold;"
            )
        elif diag.is_committed:
            self.route_badge.setStyleSheet(
                "background-color: rgba(124, 58, 237, 220); color: #FFFFFF; padding: 2px 6px; border-radius: 3px; font-size: 11px; font-weight: bold;"
            )
        else:
            self.route_badge.setStyleSheet(
                "background-color: rgba(71, 85, 105, 220); color: #E2E8F0; padding: 2px 6px; border-radius: 3px; font-size: 11px; font-weight: bold;"
            )

        prog_str = f" · 成型{pr.progress_pct}%" if diag.is_committed else ""
        ex_str = f"+{self.state.extra_points}额" if self.state.extra_points > 0 else ""
        ref_str = (
            " ｜ 刷新免费"
            if self.state.shop_refresh_cost == 0
            else (f" ｜ 刷新¥{self.state.shop_refresh_cost}" if self.state.shop_refresh_cost is not None else "")
        )
        pen_str = f" ｜ 罚×{self.state.failure_penalty}" if self.state.failure_penalty > 1 else ""
        self.route_card.setText(
            f"【{diag.stage_cn} · {mode_tag}】{pr.label} ({pr.tier}{prog_str})\n"
            f"资源：¥{self.state.gold} ｜ 萝卜 {self.state.hp_carrot}/{self.state.hp_max} ｜ 上限 {self.state.point_limit}{ex_str}{ref_str}{pen_str}\n"
            f"常规祝福 ({diag.slots_used}/{diag.slots_max})：{bless_txt}\n"
            f"{diag.deck_stats_summary}"
        )

    def _render_shop_view(self, plan: Optional[ShopPlan] = None) -> None:
        self._maybe_reload_go_model()
        self._update_route_header()
        if plan is None:
            plan = evaluate_shop_plan(self.state, self.db)

        # Update always-visible mini top bar shop action line (include live gold & free-refresh cue)
        compact_shop = plan.compact_action or plan.headline
        gold_tag = f"¥{self.state.gold}" if self.state.gold > 0 else ""
        free_tag = "免费刷" if self.state.shop_refresh_cost == 0 else ""
        prefix_tags = "·".join(t for t in (gold_tag, free_tag) if t)
        prefix_str = f"[{prefix_tags}] " if prefix_tags else ""
        self.mini_shop_lbl.setText(f"🛒 商店：{prefix_str}{compact_shop}")
        if "锁" in compact_shop:
            self.mini_shop_lbl.setStyleSheet("color: #FDBA74; background: transparent;")
        elif "抢" in compact_shop or "买" in compact_shop:
            self.mini_shop_lbl.setStyleSheet("color: #86EFAC; background: transparent;")
        else:
            self.mini_shop_lbl.setStyleSheet("color: #CBD5E1; background: transparent;")

        # 「巫术乱斗Go」实机 RL 大脑建议（收起态也在 mini_go_lbl 常驻可见）
        go_advice = None
        if self.go_coach is not None:
            try:
                go_advice = self.go_coach.advise_from_game_state(self.state, phase="shop")
            except Exception as exc:
                print(
                    f"[OverlayWindow] 巫术乱斗Go商店建议失败（已降级）: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
        self._last_go_advice = go_advice
        if go_advice is not None:
            go_mini = self._format_go_shop_mini(go_advice)
            self._last_mini_advice_text = go_mini
            self._last_mini_advice_color = "#C4B5FD"
        else:
            fallback_mini = f"🛒 {prefix_str}{compact_shop}"
            self._last_mini_advice_text = fallback_mini
            self._last_mini_advice_color = "#FDE047"
        self._last_mini_next_text = None
        n_slots = len(self.state.shop_items)
        b_cnt = len(self.state.blessing_ids)
        ms_s = f" · {self._last_elapsed_ms:.0f}ms" if self._last_elapsed_ms > 0 else ""
        self._last_sys_notice = (
            f"✅ 监控中 · R{self.state.round_num} 商店 ｜ {n_slots}槽 · ¥{self.state.gold} · 祝福{b_cnt}{ms_s}"
        )
        self._last_sys_color = "#DDD6FE"
        self._apply_mini_hud_mode()
        self.hud_zones.update_shop(self.state, plan, go_advice)

        self._last_body_render_kind = "shop"
        self._last_just_synced = None
        if self._collapsed:
            self._body_dirty = True
            return

        if go_advice is not None and getattr(go_advice, "options", None):
            top = go_advice.options[0]
            banner_txt = f"🧠 商店主推：{top.label}（{top.prob * 100:.0f}%）"
        else:
            banner_txt = f"商店决策：{plan.headline}"
        self.banner.setText(banner_txt)
        self.banner.setToolTip(banner_txt)
        self.banner.setStyleSheet(
            "background-color: rgba(124, 58, 237, 225); color: #FFFFFF; padding: 7px; border-radius: 6px;"
        )

        pr = plan.diagnosis.primary_route
        lines: List[str] = []
        if go_advice is not None:
            model_tag = str(getattr(go_advice, "model_name", "") or self._go_model_tag() or "规则启发")
            lines.append(f"🧠 巫术乱斗Go 实机建议（{model_tag}）")
            lines.append(f"★ 主推：{go_advice.headline}")
            lines.append(f"  理由：{go_advice.summary}")
            if go_advice.options:
                for idx, opt in enumerate(go_advice.options[:3], start=1):
                    val_note = (
                        f" · V(s)={go_advice.state_value:+.2f}"
                        if idx == 1 and go_advice.state_value is not None
                        else ""
                    )
                    lines.append(
                        f"  Top{idx}. {opt.label} — {opt.prob * 100:.0f}%{val_note}"
                    )
            elif go_advice.detail_lines:
                lines.append(f"  {go_advice.detail_lines[0]}")
            alt_hints = list(getattr(go_advice, "alt_archetype_hints", None) or [])
            if alt_hints:
                for ah in alt_hints[:2]:
                    lines.append(f"  🧭 {ah}")
            lines.append("────────────────────────")
        lines.extend([
            f"★ 刷新/留钱建议：{plan.refresh_advice}",
            f"★ 阶段铁律：{plan.diagnosis.stage_advice}",
            "",
        ])
        for r in plan.recommendations:
            slot_tag = "" if r.occupies_slot else " [不占槽!]"
            price_tag = f" ¥{r.price}" if r.price is not None else ""
            lines.append(f"【槽位{r.slot_index + 1} · {r.action} · {r.score:.1f}/10】{r.title}{price_tag}{slot_tag}")
            lines.append(f"  → {r.reason}")
        if pr.missing_cores:
            lines.append("")
            lines.append(f"🎯 当前「{pr.label}」核心缺口：{'、'.join(pr.missing_cores)}")
            lines.append(f"📦 卡包优先级：{' ＞ '.join(pr.pack_priority)}")
        self.detail_box.setPlainText("\n".join(lines))

    def _refresh_build_view(self, just_synced: Optional[str] = None) -> None:
        self._update_route_header()
        self._last_body_render_kind = "build"
        self._last_just_synced = just_synced
        if self._collapsed:
            self._body_dirty = True
            return
        diag = analyze_build(self.state, self.db)
        pr = diag.primary_route

        if just_synced == "tab_blessings":
            self.banner.setText(f"✅ 已自动同步祝福！当前路线：{pr.label}")
            self.banner.setStyleSheet(
                "background-color: rgba(16, 185, 129, 215); color: #FFFFFF; padding: 7px; border-radius: 6px;"
            )
        elif just_synced == "tab_deck":
            self.banner.setText(f"✅ 已自动同步牌库！当前路线：{pr.label}")
            self.banner.setStyleSheet(
                "background-color: rgba(16, 185, 129, 215); color: #FFFFFF; padding: 7px; border-radius: 6px;"
            )
        elif diag.manual_override:
            self.banner.setText(f"🔒 已锁定【{pr.label}】— 商店评分与 AI 点评已同步切换")
            self.banner.setStyleSheet(
                "background-color: rgba(217, 119, 6, 220); color: #FFFFFF; padding: 7px; border-radius: 6px;"
            )

        if diag.is_committed:
            lines = [
                f"【当前路线】{pr.label} ({pr.tier} · 匹配度 {pr.fit_score})",
                f"  思路：{pr.gameplan}",
                f"  已有核心：{'、'.join(pr.owned_cores) if pr.owned_cores else '暂无（进店重点找下方核心件）'}",
                f"  急缺核心：{'、'.join(pr.missing_cores) if pr.missing_cores else '核心齐备！主抓卡包与附术拉上限'}",
                f"  优先卡包：{' ＞ '.join(pr.pack_priority)}",
                "",
            ]
            if diag.secondary_route:
                sr = diag.secondary_route
                lines.append(f"【备选转型】{sr.label} ({sr.tier}) — 缺口：{'、'.join(sr.missing_cores[:3])}")
                lines.append("")
        else:
            lines = [
                f"【当前状态】{pr.label}",
                f"  说明：{pr.gameplan}",
                f"  通用优先：{' ＞ '.join(pr.pack_priority)}",
                "",
            ]
        lines.append(f"【本阶段宏策略】{diag.stage_advice}")
        # 展示当前已识别牌库明牌一览（方便一眼核对 TAB 读牌是否准确）
        if self.state.remaining_deck:
            from collections import defaultdict as _dd

            by_suit: Dict[str, List[str]] = _dd(list)
            for c in self.state.remaining_deck:
                by_suit[c.suit.symbol].append(c.rank)
            deck_parts = [f"{sym}({len(rks)}):{' '.join(rks)}" for sym, rks in by_suit.items()]
            warn_s = " ⚠️读不全" if getattr(self.state, "deck_read_incomplete", False) else ""
            lines.append(f"【已同步牌库{warn_s}】" + " ｜ ".join(deck_parts))
        self.detail_box.setPlainText("\n".join(lines))

    def _render_table_compact_view(self, solve_result: Optional[Any] = None) -> None:
        self._maybe_reload_go_model()
        self._update_route_header()
        self.opponent_tracker.observe_table(self.state, db=self.db)
        res = solve_result if solve_result is not None else solve_turn(self.state)
        opp_txt = f"对手最高:{res.max_opponent_visible}" if res.max_opponent_visible is not None else "对手等待中"
        score_tag = f"{res.current_score}"
        a11_note = f"({res.soft_aces} A-11)" if res.soft_aces > 0 else ""
        pen_strip = f" ｜ 惩罚×{self.state.failure_penalty}" if self.state.failure_penalty > 1 else ""
        pen_mini = f" · 罚×{self.state.failure_penalty}" if self.state.failure_penalty > 1 else ""
        ench_labels = {"gold": "黄金", "wild": "多彩", "rewind": "回溯", "kingdom": "国王"}
        ench_cn = ench_labels.get((self.state.next_card_enchantment or "").strip().lower(), "")
        ench_strip = f" ｜ 下张咒符:{ench_cn}" if ench_cn else ""
        ench_mini = f" · 符:{ench_cn}" if ench_cn else ""
        hooks_strip = f" ｜ 生效:{'、'.join(res.active_blessing_hooks[:2])}" if res.active_blessing_hooks else ""
        self.blackjack_strip.setText(
            f"牌桌速览：{res.recommendation_cn} ｜ 点数 {score_tag}/{res.current_limit}{a11_note}{pen_strip}{ench_strip} ｜ "
            f"爆牌 {res.immediate_bust_prob*100:.0f}% ｜ {opp_txt}{hooks_strip}"
        )

        # Update always-visible mini top bar table action line
        bust_pct = int(round(res.immediate_bust_prob * 100))
        if res.recommendation == "DRAW":
            self.mini_table_lbl.setText(f"🟢 抽牌({score_tag}/{res.current_limit}) · 爆{bust_pct}%{ench_mini}{pen_mini}")
            self.mini_table_lbl.setStyleSheet("color: #4ADE80; background: transparent;")
        elif res.recommendation == "RISK_DRAW":
            opp_s = f"追{res.max_opponent_visible}" if res.max_opponent_visible is not None else "搏高分"
            self.mini_table_lbl.setText(
                f"🟠 搏命抽({score_tag}/{res.current_limit}) · 爆{bust_pct}% · {opp_s}{ench_mini}{pen_mini}"
            )
            self.mini_table_lbl.setStyleSheet("color: #FDBA74; background: transparent;")
        else:
            self.mini_table_lbl.setText(f"🔴 停牌({score_tag}/{res.current_limit}) · 爆{bust_pct}%{ench_mini}{pen_mini}")
            self.mini_table_lbl.setStyleSheet("color: #FCA5A5; background: transparent;")

        # 牌桌 Expectimax 精确算牌建议同步到常驻迷你顶栏与多区贴合浮窗（复用 res 避免重复求解）
        go_advice = None
        if self.go_coach is not None:
            try:
                try:
                    go_advice = self.go_coach.advise_from_game_state(
                        self.state, phase="table", solve_result=res
                    )
                except TypeError:
                    go_advice = self.go_coach.advise_from_game_state(self.state, phase="table")
            except Exception as exc:
                print(
                    f"[OverlayWindow] 牌桌建议失败（已降级）: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
        self._last_go_advice = go_advice
        go_table_mini = self._format_go_table_mini(go_advice, solve_result=res) + ench_mini
        self._last_mini_advice_text = go_table_mini
        if res.recommendation == "DRAW":
            self._last_mini_advice_color = "#4ADE80"
        elif res.recommendation == "RISK_DRAW":
            self._last_mini_advice_color = "#FDBA74"
        else:
            self._last_mini_advice_color = "#FCA5A5"

        # 小窗第 2 行：下张牌概率（仅在关闭多区浮窗时显示；开启多区浮窗时左上专注系统状态，杜绝重复）
        next_probs = format_next_draw_probs(res, self.state, max_items=5)
        self._last_mini_next_text = next_probs

        # 左上系统状态摘要（让玩家一眼确认抓图正常、牌库/手牌是否已同步）
        if not res.deck_exact:
            deck_tag = "牌库未同步(按TAB)"
            sys_col = "#FBBF24"
        elif getattr(self.state, "deck_read_incomplete", False):
            deck_tag = f"⚠️牌库残缺({res.remaining_count}张)"
            sys_col = "#FBBF24"
        else:
            hand_tag = "手牌已核" if res.hand_verified else "手牌估算"
            deck_tag = f"牌库{res.remaining_count}张·{hand_tag}"
            sys_col = "#86EFAC" if res.hand_verified else "#7DD3FC"
        ms_s = f" · {self._last_elapsed_ms:.0f}ms" if self._last_elapsed_ms > 0 else ""
        self._last_sys_notice = (
            f"✅ 监控中 · R{self.state.round_num} 牌桌 ｜ {deck_tag} · 祝福{len(self.state.blessing_ids)}{ms_s}"
        )
        self._last_sys_color = sys_col
        self._apply_mini_hud_mode()

        # 同步更新游戏贴合多区穿透浮窗（抽牌按钮旁主卡 + 对手 3 席被动/侦察浮标）
        self.hud_zones.update_table(self.state, res, self.opponent_tracker)

        # Keep the main area showing build roadmap (or last shop advice) so build focus stays front-and-center
        if not self.state.shop_items:
            self._refresh_build_view()
        if go_advice is not None and not self._collapsed:
            self.banner.setText(f"🧠 牌桌主推：{go_advice.headline}")
            self.banner.setToolTip(go_advice.headline)
            if res.recommendation == "DRAW":
                b_bg = "rgba(22, 163, 74, 220)"
            elif res.recommendation == "RISK_DRAW":
                b_bg = "rgba(217, 119, 6, 225)"
            else:
                b_bg = "rgba(220, 38, 38, 220)"
            self.banner.setStyleSheet(
                f"background-color: {b_bg}; color: #FFFFFF; padding: 7px; border-radius: 6px;"
            )
            existing = self.detail_box.toPlainText()
            model_tag = str(getattr(go_advice, "model_name", "") or "Expectimax")
            go_lines = [
                f"🧠 巫术乱斗Go 牌桌建议（{model_tag}）",
                f"★ 主推：{go_advice.headline}",
                f"  理由：{go_advice.summary}",
            ]
            for line in go_advice.detail_lines[:5]:
                go_lines.append(f"  {line}")
            go_lines.append("────────────────────────")
            if existing:
                go_lines.append(existing)
            self.detail_box.setPlainText("\n".join(go_lines))

    def open_feedback_dialog(self) -> None:
        if not hasattr(self, "_feedback_dialog") or self._feedback_dialog is None:
            self._feedback_dialog = AssistantFeedbackDialog(self, project_root=self.project_root)
        self._feedback_dialog.set_diag_getter(self._build_sanitized_diag_text)
        self._feedback_dialog.show()
        self._feedback_dialog.raise_()
        self._feedback_dialog.activateWindow()

    def _build_sanitized_diag_text(self) -> str:
        """构建纯脱敏诊断摘要（绝不包含玩家昵称、截图或本机绝对路径）。"""
        scr_txt = "unknown"
        try:
            app = QApplication.instance()
            if app is not None and app.primaryScreen() is not None:
                g = app.primaryScreen().geometry()
                dpr = app.primaryScreen().devicePixelRatio()
                scr_txt = f"{g.width()}x{g.height()} (scale={dpr:.2f})"
        except Exception:
            pass
        rect_txt = "未捕获"
        if getattr(self, "_last_game_rect", None):
            r = self._last_game_rect
            try:
                rect_txt = f"{r[2]}x{r[3]}"
            except Exception:
                rect_txt = "已捕获"
        phase = getattr(self, "_last_known_phase", "unknown")
        model_tag = self._go_model_tag() or "none"
        hud_on = bool(getattr(self.hud_zones, "enabled", False))
        blessing_cnt = len(getattr(self.state, "active_blessings", []) or [])
        deck_cnt = len(getattr(self.state, "deck", []) or [])
        return (
            "### Endfield-Witchcraft-Assistant 诊断摘要（已脱敏）\n"
            f"- 项目地址: {PROJECT_REPO_URL}\n"
            f"- 操作系统: {platform.platform()}\n"
            f"- Python: {sys.version.split()[0]} (frozen={getattr(sys, 'frozen', False)})\n"
            f"- 屏幕分辨率: {scr_txt} | 游戏窗口尺寸: {rect_txt}\n"
            f"- 当前阶段: {phase} | 多区浮窗: {'开' if hud_on else '关'} | RL模型: {model_tag}\n"
            f"- 识别状态: 己方祝福数={blessing_cnt}, 牌库张数={deck_cnt}\n"
            "- 问题描述 & 复现步骤: （请在此补充，并附上当时游戏画面截图）\n"
        )

    # Drag window & double-click header to reset default size
    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() <= 34:
            self.reset_window_size()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._drag_pos = None


def run_overlay(project_root: Path) -> None:
    app = QApplication([])
    win = OverlayWindow(project_root)
    win.show()
    app.exec()
