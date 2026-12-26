from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path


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

    if getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent
    else:
        root = Path(__file__).resolve().parent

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

    print("正在启动《终末地 · 巫数乱斗》纯只读开源小助手...", flush=True)
    print("纯本地内存分析：不录屏、不存图、不写日志、不联网、绝不模拟点击或注入游戏。", flush=True)
    print("热键: F5=收起/展开  F6=最小化/恢复  F7=暂停/恢复监控  F8=立即重扫  F9=鼠标穿透  F10=新对局", flush=True)

    try:
        from ui.overlay import run_overlay

        run_overlay(root)
        return 0
    except Exception:
        tb = traceback.format_exc()
        print("\n[启动/运行异常]\n" + tb, file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
