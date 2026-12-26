from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.models import Card, GameState, OpponentScout, OpponentState, ShopItem, Suit
from core.opponent_tracker import PassiveOpponentTracker
from core.shop_advisor import BlessingDB, evaluate_shop_plan
from core.solver import (
    format_ace_status,
    format_next_draw_probs,
    format_next_limit_text,
    solve_turn,
)


def test_pure_readonly_architecture_and_no_recording_modules() -> None:
    """1. 确认开源版已彻底移除录屏、录帧、抓图、对局日志与 LLM 依赖，纯只读零落盘。"""
    forbidden_files = [
        ROOT / "vision" / "ring_recorder.py",
        ROOT / "vision" / "asset_harvester.py",
        ROOT / "vision" / "match_replay.py",
        ROOT / "core" / "match_logger.py",
        ROOT / "core" / "llm_advisor.py",
        ROOT / "config" / "player_config.json",
        ROOT / "config" / "llm_config.json",
        ROOT / "data" / "discovered_blessings.json",
    ]
    for fp in forbidden_files:
        assert not fp.exists(), f"Forbidden private/recording file present: {fp}"

    proc = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "--smoke-test"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SMOKE_OK" in proc.stdout
    assert not (ROOT / "data" / "discovered_blessings.json").exists()
    assert not (ROOT / "data" / "match_logs").exists()
    assert not (ROOT / "data" / "replays").exists()


def test_solver_aces_revive_fate_knot_and_enchant_reveal() -> None:
    """2. 牌桌求解器验收：n A-11 · m A-1、复生三态、命结+复生同持与顶背彩皮直报。"""
    assert format_ace_status(1, 1) == "1 A-11 · 1 A-1"
    assert format_ace_status(0, 2) == "2 A-1"
    assert format_ace_status(0, 0) == ""

    st = GameState(
        round_num=5,
        point_limit=51,
        current_score_ocr=46,
        hand=[Card("10", Suit.SPADES), Card("10", Suit.HEARTS), Card("10", Suit.DIAMONDS), Card("10", Suit.CLUBS), Card("6", Suit.SPADES)],
        remaining_deck=[Card("7", Suit.HEARTS, enchantment="gold"), Card("2", Suit.CLUBS)],
        blessing_ids=["revive_buff", "fate_knot"],
        next_card_enchantment="gold",
    )
    res = solve_turn(st)
    assert res.immediate_bust_prob == 0.0
    nxt_txt = format_next_draw_probs(res, st)
    assert nxt_txt.startswith("顶·黄金") and "7" in nxt_txt

    st_rev = GameState(
        round_num=3,
        point_limit=21,
        current_score_ocr=19,
        hand=[Card("A", Suit.SPADES), Card("8", Suit.HEARTS)],
        remaining_deck=[Card("2", Suit.CLUBS), Card("5", Suit.DIAMONDS), Card("10", Suit.SPADES)],
        blessing_ids=["revive_buff"],
    )
    res_rev = solve_turn(st_rev)
    assert res_rev.revive_safe_prob is not None
    assert res_rev.revive_survive_prob is not None
    assert res_rev.revive_bust_prob is not None
    assert abs(res_rev.revive_safe_prob + res_rev.revive_survive_prob + res_rev.revive_bust_prob - 1.0) < 1e-6
    assert "下抽上限" in format_next_limit_text(res_rev)


def test_opponent_tracker_stale_seat_recovery_and_blessing_reconcile() -> None:
    """3. 对手席位追踪验收：弱名牌纠偏、#尾号容错、唯一余位绑定与祝福覆盖纠错（全脱敏）。"""
    from vision.parser import GameScreenParser, OcrBox

    db = BlessingDB(ROOT / "data" / "blessings.json")
    parser = GameScreenParser.__new__(GameScreenParser)
    parser.db = db

    # 3a. 弱名牌纠偏
    st = GameState(
        round_num=3,
        current_score_ocr=12,
        opponents={
            "left": OpponentState("left", name="杂字", visible_score=10, point_limit=23),
            "top": OpponentState("top", name="玩家A#1001", visible_score=8, point_limit=21),
            "right": OpponentState("right", name="玩家B#2002", visible_score=9, point_limit=25),
        },
    )
    assert parser._is_strong_table_seat_name("杂字", st) is False
    assert parser._is_strong_table_seat_name("玩家A#1001", st) is True

    called = []

    def _fake_batched(_img, regions):
        called.extend([r[0] for r in regions])
        return {"left": [OcrBox("玩家C#3003", 0.96, 0.03, 0.55, 0.18, 0.59)]}

    parser._ocr_regions_batched = _fake_batched  # type: ignore[method-assign]
    parser._read_table_opponent_names(np.zeros((100, 100, 3), dtype=np.uint8), st)
    assert called == ["left"]
    assert st.opponents["left"].name == "玩家C#3003"

    # 3b. 唯一余位排除法 + #尾号容错
    st_dirty = GameState(
        round_num=4,
        opponents={
            "left": OpponentState("left", name="杂字", visible_score=12, point_limit=23),
            "top": OpponentState("top", name="玩家A#1001", visible_score=8, point_limit=21),
            "right": OpponentState("right", name="玩家B#2002", visible_score=9, point_limit=25),
        },
        scouted_opponents={
            "玩家a#1001": OpponentScout(name="玩家A#1001", blessing_ids=["value_inflation"], blessing_names=["数值膨胀"]),
            "玩B#2002": OpponentScout(name="玩B#2002", blessing_ids=["parade_float", "grow_strong"], blessing_names=["花车游行", "壮大"]),
            "玩家c#3003": OpponentScout(name="玩家C#3003", blessing_ids=["revive_buff", "siege_city"], blessing_names=["复生", "夺城"]),
        },
    )
    tracker = PassiveOpponentTracker()
    tracker.observe_table(st_dirty, db=db)
    tracker.seats["left"].suspected_tags = ["食腐/兵员?"]
    tracker.sync_all_tab_scouts(st_dirty, db=db)

    b_right = tracker.get_seat_badge("right")
    assert b_right is not None and b_right[1] == "tab" and "花车游行" in b_right[0]
    b_left = tracker.get_seat_badge("left")
    assert b_left is not None and b_left[1] == "tab" and "复生" in b_left[0]
    assert tracker.seats["left"].name == "玩家C#3003"

    # 3c. 快速切页防 >4 常规祝福串页 + 停留 2 帧一致清除假祝福
    ids_out, _, pend = parser._reconcile_opponent_blessings(
        ["revive_buff", "siege_city", "rose_interfere", "attrition"],
        ["复生", "夺城", "玫瑰", "消耗战"],
        ["parade_float", "gold_proliferation", "grow_strong"],
        ["花车游行", "金块增殖", "壮大"],
        pending_sig=None,
    )
    assert len(ids_out) == 4 and pend == ("parade_float", "gold_proliferation", "grow_strong")

    ids_fix, _, pend2 = parser._reconcile_opponent_blessings(
        ["revive_buff", "siege_city", "goliath"],
        ["复生", "夺城", "歌莉娅"],
        ["revive_buff", "siege_city"],
        ["复生", "夺城"],
        pending_sig=("revive_buff", "siege_city"),
    )
    assert ids_fix == ["revive_buff", "siege_city"] and pend2 is None


def test_shop_buy_gold_delay_and_overlay_hud_offscreen() -> None:
    """4. 商店金币延迟防漏记 + v10 RL 教练多流派建议 + OverlayWindow/MultiZoneHudManager 离屏闭环。"""
    from PyQt6.QtWidgets import QApplication
    from ui.overlay import OverlayWindow
    from vision.parser import GameScreenParser, ParseReport

    db = BlessingDB(ROOT / "data" / "blessings.json")
    parser = GameScreenParser.__new__(GameScreenParser)
    parser.db = db

    st_r1 = GameState(round_num=1)
    bought = parser._infer_bought_blessing_from_shop(
        prev_round=1,
        new_round=1,
        prev_gold=8,
        new_gold=8,
        prev_bc=0,
        new_bc=1,
        prev_items=[
            ShopItem(0, "“汇聚”", "", price=3),
            ShopItem(1, "歌利亚", "", price=3),
            ShopItem(2, "永续支票", "", price=3),
        ],
        cur_items=[
            ShopItem(0, "“汇聚”", "", price=6),
            ShopItem(2, "永续支票", "", price=6),
        ],
        state=st_r1,
    )
    assert bought == ("goliath", "歌莉娅")

    app = QApplication.instance() or QApplication([])
    win = OverlayWindow(ROOT, start_collapsed=True, auto_start_watcher=False)
    try:
        # 确认无录帧/抓图/录局按钮
        assert not hasattr(win, "btn_dump_rec")
        assert not hasattr(win, "btn_snap_asset")
        assert not hasattr(win, "btn_match_replay")
        assert not hasattr(win, "match_logger")
        assert win.go_coach is not None and win.go_coach.net is not None

        win.hud_zones.set_enabled(True)
        win.hud_zones.set_game_rect((0, 0, 1920, 1080))
        shop_state = GameState(
            round_num=3,
            gold=9,
            hp_carrot=10,
            point_limit=21,
            blessing_ids=["kings_portrait"],
            blessing_names=["列王"],
            shop_items=[
                ShopItem(0, "歌莉娅", db.by_id["goliath"]["description"], price=3, discount_pct=50),
                ShopItem(1, "授勋", db.by_id["award_medal"]["description"], price=3, discount_pct=50),
                ShopItem(2, "变形", db.by_id["morph_suit"]["description"], price=3, discount_pct=50),
                ShopItem(3, "肖像牌包", "卡包", price=1),
                ShopItem(4, "花色变化", "变化", price=2),
            ],
            shop_refresh_cost=0,
        )
        win._on_parsed_result(ParseReport(phase="shop", summary="R3 商店", raw_texts={}), 12.0, snapshot_state=shop_state)
        app.processEvents()
        assert win._last_go_advice is not None
        assert win._last_go_advice.options
        assert win._last_go_advice.alt_archetype_hints
        assert win.hud_zones.shop_summary_card.isHidden() is False

        # table_wait 保活不闪消
        tbl_state = GameState(
            round_num=3,
            point_limit=25,
            current_score_ocr=18,
            hand=[Card("10", Suit.SPADES), Card("8", Suit.HEARTS)],
            remaining_deck=[Card("2", Suit.CLUBS), Card("9", Suit.DIAMONDS)],
        )
        win._on_parsed_result(ParseReport(phase="table", summary="R3 牌桌", raw_texts={}), 10.0, snapshot_state=tbl_state)
        app.processEvents()
        assert win.hud_zones.table_card.isHidden() is False
        win._on_phase_hint("table_wait")
        app.processEvents()
        assert win.hud_zones.table_card.isHidden() is False
        win._on_phase_hint("idle")
        app.processEvents()
        assert win.hud_zones.table_card.isHidden() is True
    finally:
        win.close()
        app.processEvents()
