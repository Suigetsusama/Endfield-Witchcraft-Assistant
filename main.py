from __future__ import annotations

import datetime
import os
import platform
import sys
import traceback
from pathlib import Path

PROJECT_URL = "https://github.com/Suigetsusama/Endfield-Witchcraft-Assistant"
ISSUES_URL = f"{PROJECT_URL}/issues/new"


def _app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _write_crash_log(root: Path, tb_text: str) -> Path:
    crash_path = root / "crash.log"
    header = (
        f"=== Endfield-Witchcraft-Assistant Crash Log ===\n"
        f"Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"OS: {platform.platform()}\n"
        f"Python: {sys.version.split()[0]} (frozen={getattr(sys, 'frozen', False)})\n"
        f"Project: {PROJECT_URL}\n"
        f"Report Bug: {ISSUES_URL}\n"
        f"===============================================\n\n"
    )
    try:
        crash_path.write_text(header + tb_text, encoding="utf-8")
    except Exception:
        pass
    return crash_path


def _show_crash_dialog(crash_path: Path, tb_text: str) -> None:
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        return
    try:
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication([])
        box = QMessageBox()
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("助手发生异常 · Bug 反馈指引")
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(
            "<b>小助手遇到未预期错误，已自动保存崩溃日志：</b><br>"
            f"<code>{crash_path}</code><br><br>"
            "<b>请按以下方式反馈 Bug（方便作者快速定位）：</b><br>"
            f"1. 前往 GitHub Issues：<a href='{ISSUES_URL}'>{ISSUES_URL}</a><br>"
            "2. 附上同目录生成的 <code>crash.log</code>，并简述游戏分辨率/窗口模式与触发场景。<br><br>"
            f"项目主页：<a href='{PROJECT_URL}'>{PROJECT_URL}</a>"
        )
        box.setDetailedText(tb_text)
        box.exec()
    except Exception:
        pass


def _install_excepthook(root: Path) -> None:
    orig_hook = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            orig_hook(exc_type, exc_value, exc_tb)
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        crash_path = _write_crash_log(root, tb_text)
        try:
            print(f"\n[CRASH] 日志已写入: {crash_path}\n反馈地址: {ISSUES_URL}\n{tb_text}", file=sys.stderr, flush=True)
        except Exception:
            pass
        _show_crash_dialog(crash_path, tb_text)

    sys.excepthook = _hook


def main() -> int:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    root = _app_root()

    if "--smoke-test" in sys.argv[1:]:
        try:
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
            from PyQt6.QtWidgets import QApplication
            from ui.overlay import OverlayWindow

            app = QApplication.instance() or QApplication(["smoke"])
            win = OverlayWindow(
                project_root=root,
                start_collapsed=True,
                auto_start_watcher=False,
            )
            assert len(win.db.blessings) == 55, f"expected 55 blessings, got {len(win.db.blessings)}"
            assert win.parser.ocr is not None, "RapidOCR failed to initialize"
            assert win.go_coach is not None, "WitchcraftGoCoach failed to initialize"
            win.close()
            app.processEvents()
            print("SMOKE_OK", flush=True)
            return 0
        except Exception:
            tb = traceback.format_exc()
            print(tb, file=sys.stderr, flush=True)
            return 1

    _install_excepthook(root)

    print("正在启动《终末地 · 巫数乱斗》纯只读开源小助手...", flush=True)
    print(f"开源主页: {PROJECT_URL}  |  Bug 反馈: {ISSUES_URL}", flush=True)
    print("纯本地内存分析：不录屏、不存图、不写日志、不联网、绝不模拟点击或注入游戏。", flush=True)
    print("热键: F5=收起/展开  F6=最小化/恢复  F7=暂停/恢复监控  F8=立即重扫  F9=鼠标穿透  F10=新对局", flush=True)

    try:
        from ui.overlay import run_overlay

        run_overlay(root)
        return 0
    except Exception:
        tb = traceback.format_exc()
        crash_path = _write_crash_log(root, tb)
        print(f"\n[启动/运行异常] 日志已写入: {crash_path}\n反馈地址: {ISSUES_URL}\n{tb}", file=sys.stderr, flush=True)
        _show_crash_dialog(crash_path, tb)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
