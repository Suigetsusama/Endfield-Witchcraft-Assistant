from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from core.models import (
    Card,
    GameState,
    OpponentScout,
    OpponentState,
    ShopItem,
    Suit,
    calc_hand_value,
    calc_hand_value_with_blessings,
)
from core.shop_advisor import BlessingDB, diagnose_opponent
from vision.capture import map_169_box_to_image, normalize_to_game_viewport


@dataclass
class OcrBox:
    text: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)


@dataclass
class ParseReport:
    phase: str  # "table" | "shop" | "tab_deck" | "tab_blessings" | "tab_hand" | "opponent_tab" | "tab_unverified" | "unknown"
    summary: str
    raw_texts: Dict[str, str]
    scout_player_key: Optional[str] = None
    harvest_hints: Optional[Dict[str, Any]] = None


def fast_detect_phase(img_bgr: np.ndarray, roi: Dict[str, Any]) -> str:
    """
    零 OCR 像素指纹判相（耗时 < 2ms，支持 4:3 / 3:2 / 16:10 / 16:9 / 21:9 任意比例锚点映射）：
      - TAB 玩家信息面板：左侧特征亮青色色条 (B>155, G>120, R<95) [居中锚点]
      - 巫术商店：右上「结束购买」红紫按钮 [贴顶或居中] & 商品卡片区亮灰白底 [居中]
      - 牌桌操作回合：右下「抽牌」明黄按钮 & 左下「停牌」明蓝按钮 [贴底或居中]
    """
    img = normalize_to_game_viewport(img_bgr)
    h, w = img.shape[:2]

    def region_mean(box: List[float], anchor: str = "center") -> Tuple[np.ndarray, np.ndarray]:
        mb = map_169_box_to_image(box, h, w, anchor=anchor)
        x1, y1 = max(0, int(mb[0] * w)), max(0, int(mb[1] * h))
        x2, y2 = max(x1 + 1, min(w, int(mb[2] * w))), max(y1 + 1, min(h, int(mb[3] * h)))
        c = img[y1:y2, x1:x2]
        bgr = c.mean(axis=(0, 1))
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).mean(axis=(0, 1))
        return bgr, hsv

    # 1. Check TAB panel distinctive cyan left strip (check upper & lower halves independently)
    def _is_cyan(box: List[float]) -> bool:
        bgr, hsv = region_mean(box, anchor="center")
        return bool(bgr[0] > 155 and bgr[1] > 120 and bgr[2] < 95 and hsv[1] > 110)

    if _is_cyan([0.015, 0.36, 0.055, 0.56]) or _is_cyan([0.015, 0.58, 0.055, 0.78]):
        tabs = roi["tab_panel"]["tabs"]
        best_tab = "deck"
        best_v = -1.0
        for name, box in tabs.items():
            _, thsv = region_mean(box, anchor="center")
            if float(thsv[2]) > best_v:
                best_v = float(thsv[2])
                best_tab = name
        return f"tab_{best_tab}"

    # 2. Check Shop phase: red-purple "结束购买" button (top/center/top_right for 4:3..21:9) & any unbought bright shop card
    def _is_red_finish(anchor: str) -> bool:
        fin_bgr, fin_hsv = region_mean([0.90, 0.12, 0.98, 0.16], anchor=anchor)
        return bool(fin_bgr[2] > 115 and (fin_bgr[2] - fin_bgr[0]) > 30 and fin_hsv[1] > 90)

    # 遍历 slots_5（R2+ 五槽）或 slots（R1 三槽）：只要任意槽位仍有亮白卡片即可判商店，
    # 防止 R2+ 买空中间 3 槽后因外槽仍有商品而误判 idle。
    shop_cfg = roi.get("shop_phase") or {}
    shop_slots = shop_cfg.get("slots_5") or shop_cfg.get("slots") or []
    is_bright_card = False
    for slot in shop_slots:
        cb = slot.get("card_box") if isinstance(slot, dict) else None
        if not cb or len(cb) < 4:
            continue
        card_box = [float(cb[0]) + 0.005, 0.50, float(cb[2]) - 0.005, 0.64]
        if card_box[2] <= card_box[0]:
            card_box = [float(cb[0]), 0.50, float(cb[2]), 0.64]
        _, chsv = region_mean(card_box, anchor="center")
        if chsv[2] > 130 and chsv[1] < 45:
            is_bright_card = True
            break
    red_finish = _is_red_finish("top") or _is_red_finish("center") or _is_red_finish("top_right")
    if red_finish and is_bright_card:
        return "shop"

    # 3. Check Table active decision turn: yellow Draw btn & blue Stand btn (bottom anchored on 4:3/3:2, center on 16:9)
    def _table_btn_state(anchor: str) -> Tuple[bool, bool]:
        draw_bgr, draw_hsv = region_mean([0.83, 0.92, 0.93, 0.97], anchor=anchor)
        stand_bgr, stand_hsv = region_mean([0.07, 0.92, 0.16, 0.97], anchor=anchor)
        is_yellow_draw = bool(
            draw_bgr[2] > 130 and draw_bgr[1] > 125 and draw_bgr[0] < 70 and draw_hsv[1] > 130
        )
        is_blue_stand = bool(
            stand_bgr[0] > 165 and stand_bgr[1] > 100 and stand_bgr[2] < 100 and stand_hsv[1] > 130
        )
        return is_yellow_draw, is_blue_stand

    single_side_btn = False
    for anchor in ("bottom", "center"):
        is_yellow_draw, is_blue_stand = _table_btn_state(anchor)
        # 双侧按钮同时亮起才可无条件判牌桌；动画渐入仅单边亮起时，必须排除商店亮白卡片与顶部红紫结束购买按钮
        if is_yellow_draw and is_blue_stand:
            return "table"
        if is_yellow_draw or is_blue_stand:
            single_side_btn = True
    if single_side_btn and not is_bright_card and not red_finish:
        return "table"

    # 4. Check R1 initial 10-card deal showcase: bottom & top both fanned bright white cards,
    #    no blue card backs left flipping, and empty dark circular table center (<1ms zero-OCR)
    def _crop_hsv(box: List[float]) -> Optional[np.ndarray]:
        mb = map_169_box_to_image(box, h, w, anchor="center")
        x1, y1 = max(0, int(mb[0] * w)), max(0, int(mb[1] * h))
        x2, y2 = min(w, int(mb[2] * w)), min(h, int(mb[3] * h))
        if x2 <= x1 + 4 or y2 <= y1 + 4:
            return None
        return cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)

    bot_hsv = _crop_hsv([0.32, 0.63, 0.68, 0.85])
    if bot_hsv is not None:
        bot_w = float(((bot_hsv[:, :, 2] >= 180) & (bot_hsv[:, :, 1] <= 50)).mean())
        bot_blue = float(
            (
                (bot_hsv[:, :, 0] >= 100)
                & (bot_hsv[:, :, 0] <= 125)
                & (bot_hsv[:, :, 1] >= 80)
                & (bot_hsv[:, :, 2] >= 70)
            ).mean()
        )
        if 0.38 <= bot_w <= 0.78 and bot_blue <= 0.015:
            top_hsv = _crop_hsv([0.36, 0.12, 0.64, 0.26])
            mid_hsv = _crop_hsv([0.40, 0.34, 0.60, 0.56])
            if top_hsv is not None and mid_hsv is not None:
                top_w = float(((top_hsv[:, :, 2] >= 180) & (top_hsv[:, :, 1] <= 50)).mean())
                mid_v = float(mid_hsv[:, :, 2].mean())
                mid_w = float(((mid_hsv[:, :, 2] >= 170) & (mid_hsv[:, :, 1] <= 55)).mean())
                if 0.30 <= top_w <= 0.78 and 25.0 <= mid_v <= 75.0 and mid_w <= 0.015:
                    return "initial_deal"

    return "idle"


class GameScreenParser:
    def __init__(
        self,
        roi_path: Path,
        blessing_db: BlessingDB,
        discovered_path: Optional[Path] = None,
        player_config_path: Optional[Path] = None,
        suit_templates_path: Optional[Path] = None,
    ) -> None:
        self.roi: Dict[str, Any] = json.loads(roi_path.read_text(encoding="utf-8"))
        self.db = blessing_db
        self.discovered_path = discovered_path
        self.player_config_path = player_config_path or (roi_path.parent / "player_config.json")
        self.suit_templates_path = suit_templates_path or (roi_path.parent.parent / "data" / "suit_templates.json")
        self.suit_templates: Dict[str, np.ndarray] = self._load_suit_templates(self.suit_templates_path)
        self.my_player_name: str = ""
        self.my_match_prefix: str = ""
        self._load_player_config()
        self.ocr = RapidOCR(
            use_cls=False,
            det_box_thresh=0.25,
            det_limit_type="max",
            det_limit_side_len=960,
            text_score=0.25,
            intra_op_num_threads=4,
        )

    @staticmethod
    def _load_suit_templates(path: Optional[Path]) -> Dict[str, np.ndarray]:
        """加载实机提取的 24x24 四花色归一化模板（data/suit_templates.json）。"""
        if not path or not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw_tmpls = payload.get("templates") or {}
            out: Dict[str, np.ndarray] = {}
            for suit_name in ("spades", "clubs", "hearts", "diamonds"):
                rows = raw_tmpls.get(suit_name)
                if not isinstance(rows, list) or not rows:
                    continue
                arr = np.array(
                    [[int(ch, 16) * 17.0 for ch in str(row).strip()] for row in rows],
                    dtype=np.float32,
                )
                if arr.ndim == 2 and arr.shape == (24, 24):
                    out[suit_name] = arr
            return out
        except Exception:
            return {}

    def _load_player_config(self) -> None:
        if self.player_config_path and self.player_config_path.exists():
            try:
                cfg = json.loads(self.player_config_path.read_text(encoding="utf-8"))
                self.my_player_name = str(cfg.get("my_player_name", "")).strip()
                self.my_match_prefix = str(cfg.get("match_prefix", "")).strip()
            except Exception:
                pass

    def _save_player_config(self) -> None:
        if not self.player_config_path:
            return
        try:
            self.player_config_path.parent.mkdir(parents=True, exist_ok=True)
            self.player_config_path.write_text(
                json.dumps(
                    {
                        "my_player_name": self.my_player_name,
                        "match_prefix": self.my_match_prefix,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    @staticmethod
    def _norm_player_name(name: str) -> str:
        s = name.strip().lower()
        s = s.replace("＃", "#").replace(" ", "")
        return s

    def _verify_tab_owner(self, boxes: List[OcrBox], state: GameState) -> Tuple[bool, str]:
        """
        严格校验 //玩家信息 面板归属权（Fail-Closed）：
          - 识别到 AI 标识、训练电脑（萝卜）或已记录的对手名 -> 立即拦截
          - 已绑定本人账号名（config/player_config.json）时，必须明确匹配才允许写入己方状态
          - 过渡帧未读出玩家名 -> 保守跳过，绝不盲覆盖
        """
        tcfg = self.roi["tab_panel"]
        name_box = tcfg.get("player_name_box", [0.105, 0.220, 0.365, 0.288])
        ai_box = tcfg.get("player_ai_badge_box", [0.105, 0.280, 0.365, 0.345])

        raw_inspected = self._join_in_box(boxes, name_box).strip()
        badge_txt = self._join_in_box(boxes, ai_box).strip()
        has_ai_tag = bool(
            re.search(r"\bai\b", badge_txt, flags=re.I) or re.search(r"\bai\b", raw_inspected, flags=re.I)
        )
        # 剥离可能粘连在昵称末尾的孤立 AI 徽章字样、`#数字` 后的 UI 箭头噪点与中文前的孤立 'A'（AI图标误读）
        inspected_name = re.sub(r"\s*\bai\b\s*$", "", raw_inspected, flags=re.I).strip() or raw_inspected
        inspected_name = re.sub(r"(#\d{3,8}).*$", r"\1", inspected_name.replace("＃", "#")).strip()
        inspected_name = re.sub(r"^A(?=[\u4e00-\u9fff])", "", inspected_name).strip() or inspected_name
        norm_inspected = self._norm_player_name(inspected_name)

        # 1. Fail-closed if name couldn't be read clearly (e.g. animation frame)
        if not norm_inspected:
            return False, ""

        # 2. Reject obvious AI / bot opponents
        if has_ai_tag:
            return False, inspected_name
        if "萝卜" in norm_inspected and "萝卜" not in self._norm_player_name(self.my_player_name):
            return False, inspected_name

        # 3. Reject if matches any recorded opponent name
        for opp in state.opponents.values():
            opp_norm = self._norm_player_name(opp.name)
            if opp_norm and opp_norm == norm_inspected and opp_norm != self._norm_player_name(self.my_player_name):
                return False, inspected_name

        # 4. Compare against configured self player identity
        self._load_player_config()
        my_norm = self._norm_player_name(self.my_player_name)
        prefix_norm = self._norm_player_name(self.my_match_prefix)
        if my_norm:
            if norm_inspected == my_norm:
                return True, inspected_name
            # Match by #xxxx tag or nickname prefix (tolerant to slight OCR noise on '#')
            m_tag = re.search(r"#(\d{3,6})", my_norm)
            if m_tag and m_tag.group(1) in norm_inspected:
                return True, inspected_name
            if prefix_norm and len(prefix_norm) >= 2 and prefix_norm in norm_inspected:
                return True, inspected_name
            return False, inspected_name

        # 5. If no player identity configured yet and panel has real player '#digits' tag, auto-bind once
        if re.search(r"#\d{3,6}", norm_inspected):
            self.my_player_name = inspected_name
            self.my_match_prefix = inspected_name.split("#")[0].strip()
            self._save_player_config()
            return True, inspected_name

        return False, inspected_name

    @staticmethod
    def _crop(img: np.ndarray, box: List[float], pad_px: int = 0, anchor: str = "center") -> np.ndarray:
        h, w = img.shape[:2]
        mb = map_169_box_to_image(box, h, w, anchor=anchor)
        x1 = max(0, min(w - 1, int(round(mb[0] * w)) - pad_px))
        y1 = max(0, min(h - 1, int(round(mb[1] * h)) - pad_px))
        x2 = max(x1 + 1, min(w, int(round(mb[2] * w)) + pad_px))
        y2 = max(y1 + 1, min(h, int(round(mb[3] * h)) + pad_px))
        return img[y1:y2, x1:x2]

    def _ocr_region_as_global_boxes(
        self,
        img: np.ndarray,
        region_box: List[float],
        max_w: int = 960,
        anchor: str = "center",
    ) -> List[OcrBox]:
        """
        按 16:9 逻辑坐标 + 锚点映射裁切目标区域运行一次 RapidOCR，
        并将识别框无损还原回标准 16:9 [0,1] 相对坐标系（天然兼容 4:3 / 3:2 / 16:10 / 16:9 / 21:9）。
        """
        h, w = img.shape[:2]
        rx1, ry1, rx2, ry2 = region_box
        mb = map_169_box_to_image(region_box, h, w, anchor=anchor)
        px1, py1 = max(0, int(round(mb[0] * w))), max(0, int(round(mb[1] * h)))
        px2, py2 = max(px1 + 1, min(w, int(round(mb[2] * w)))), max(py1 + 1, min(h, int(round(mb[3] * h))))
        sub = img[py1:py2, px1:px2]
        sh, sw = sub.shape[:2]
        if sw > max_w:
            scale = max_w / float(sw)
            work = cv2.resize(sub, (max_w, max(16, int(round(sh * scale)))), interpolation=cv2.INTER_AREA)
        else:
            work = sub
        wh, ww = work.shape[:2]
        res, _ = self.ocr(work)
        boxes: List[OcrBox] = []
        for pts, txt, sc in (res or []):
            t = txt.strip()
            if not t:
                continue
            xs = [rx1 + (p[0] / ww) * (rx2 - rx1) for p in pts]
            ys = [ry1 + (p[1] / wh) * (ry2 - ry1) for p in pts]
            boxes.append(OcrBox(text=t, score=float(sc), x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)))
        return boxes

    def _ocr_regions_batched(
        self,
        img: np.ndarray,
        regions: List[Tuple[str, List[float], int, str]],
        pad: int = 16,
    ) -> Dict[str, List[OcrBox]]:
        """
        将多个不同锚点（top/center/bottom）的 ROI 拼合到一张紧凑画布上，
        仅调用 1 次 RapidOCR 即可同时读取全部区域（将 3~4 次 OCR 耗时压缩为 1 次），
        并按各自区域无损还原回标准 16:9 [0,1] 逻辑坐标。
        regions: [(key, [rx1, ry1, rx2, ry2], max_w, anchor), ...]
        """
        h, w = img.shape[:2]
        tiles: List[Tuple[str, List[float], np.ndarray]] = []
        for key, region_box, max_w, anchor in regions:
            mb = map_169_box_to_image(region_box, h, w, anchor=anchor)
            px1, py1 = max(0, int(round(mb[0] * w))), max(0, int(round(mb[1] * h)))
            px2, py2 = max(px1 + 1, min(w, int(round(mb[2] * w)))), max(py1 + 1, min(h, int(round(mb[3] * h))))
            sub = img[py1:py2, px1:px2]
            sh, sw = sub.shape[:2]
            if sw > max_w:
                scale = max_w / float(sw)
                work = cv2.resize(sub, (max_w, max(16, int(round(sh * scale)))), interpolation=cv2.INTER_AREA)
            else:
                work = sub
            tiles.append((key, region_box, work))

        if not tiles:
            return {}

        # Pack tiles into rows with width <= max(first_tile_w, 820)
        canvas_w = max(820, max(t[2].shape[1] for t in tiles))
        placements: List[Tuple[str, List[float], int, int, int, int]] = []  # (key, box, ox, oy, tw, th)
        cur_x, cur_y, row_h = 0, 0, 0
        for key, region_box, work in tiles:
            th, tw = work.shape[:2]
            if cur_x > 0 and cur_x + tw > canvas_w:
                cur_x = 0
                cur_y += row_h + pad
                row_h = 0
            placements.append((key, region_box, cur_x, cur_y, tw, th))
            cur_x += tw + pad
            row_h = max(row_h, th)

        canvas_h = max(16, cur_y + row_h)
        canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)
        for (_, _, ox, oy, tw, th), (_, _, work) in zip(placements, tiles):
            canvas[oy : oy + th, ox : ox + tw] = work

        res, _ = self.ocr(canvas)
        out: Dict[str, List[OcrBox]] = {key: [] for key, _, _, _ in regions}
        for pts, txt, sc in (res or []):
            t = txt.strip()
            if not t:
                continue
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            for key, region_box, ox, oy, tw, th in placements:
                if ox <= cx <= ox + tw and oy <= cy <= oy + th:
                    rx1, ry1, rx2, ry2 = region_box
                    xs = [rx1 + max(0.0, min(1.0, (p[0] - ox) / tw)) * (rx2 - rx1) for p in pts]
                    ys = [ry1 + max(0.0, min(1.0, (p[1] - oy) / th)) * (ry2 - ry1) for p in pts]
                    out[key].append(OcrBox(text=t, score=float(sc), x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)))
                    break
        return out

    def _ocr_roi_padded(
        self,
        img: np.ndarray,
        box: List[float],
        pad_px: int = 20,
        scale: float = 1.4,
        anchor: str = "center",
    ) -> str:
        sub = self._crop(img, box, pad_px=pad_px, anchor=anchor)
        if sub.size == 0 or sub.shape[0] < 2 or sub.shape[1] < 2:
            return ""
        # 亮度能量预检：全黑/空框/低对比纯色框直接返回，避免白跑一次 DBNet + CRNN
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        if int(gray.max()) < 28 or int(np.count_nonzero(gray > 35)) < 6:
            return ""
        sh, sw = sub.shape[:2]
        if sw > 260:
            r = 260.0 / sw
            sub = cv2.resize(sub, (260, max(16, int(round(sh * r)))), interpolation=cv2.INTER_AREA)
        elif scale != 1.0:
            sub = cv2.resize(sub, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        res, _ = self.ocr(sub)
        return " ".join(t.strip() for _, t, _ in (res or []) if t.strip())

    @staticmethod
    def _collect_rec_text(res: Any) -> str:
        """兼容 RapidOCR 两种返回格式：det+rec [(pts, text, score)] 与 rec-only [(text, score)]。"""
        parts: List[str] = []
        for item in (res or []):
            if not item:
                continue
            if isinstance(item, str):
                t = item.strip()
            elif isinstance(item, (list, tuple)):
                if len(item) >= 3 and isinstance(item[1], str):
                    t = item[1].strip()
                elif isinstance(item[0], str):
                    t = item[0].strip()
                elif len(item) >= 2 and isinstance(item[1], str):
                    t = item[1].strip()
                else:
                    continue
            else:
                continue
            if t:
                parts.append(t)
        return " ".join(parts)

    @staticmethod
    def _texts_in_box(boxes: List[OcrBox], roi_box: List[float]) -> List[OcrBox]:
        rx1, ry1, rx2, ry2 = roi_box
        hits = [b for b in boxes if rx1 <= b.cx <= rx2 and ry1 <= b.cy <= ry2]
        hits.sort(key=lambda b: (round(b.cy, 2), b.cx))
        return hits

    @staticmethod
    def _join_in_box(boxes: List[OcrBox], roi_box: List[float]) -> str:
        return " ".join(b.text for b in GameScreenParser._texts_in_box(boxes, roi_box))

    @staticmethod
    def _first_int(text: str) -> Optional[int]:
        fixed = text.replace("O", "0").replace("o", "0")
        m = re.search(r"\d+", fixed)
        return int(m.group(0)) if m else None

    @staticmethod
    def _clean_score_int(text: str, max_val: int = 300) -> Optional[int]:
        """严格提取点数数字：拒绝从无关汉字/英文乱码（如 '安X PR2C'）里误抠数字。"""
        s = text.strip().replace("O", "0").replace("o", "0")
        if not s:
            return None
        # 允许纯数字或仅夹杂少量标点/斜杠，不允许包含中文或超过1个英文字母
        if re.search(r"[\u4e00-\u9fff]", s):
            return None
        if len(re.findall(r"[A-Za-z]", s)) > 1:
            return None
        m = re.search(r"\d+", s)
        if not m:
            return None
        val = int(m.group(0))
        return val if 0 <= val <= max_val else None

    @classmethod
    def _parse_score_and_extra(cls, text: str, max_val: int = 300) -> Tuple[Optional[int], Optional[int]]:
        """
        解析牌桌分数区同时出现的「额外点数 (+N) + 当前点数 (M)」：
          例如 '+3 21' -> (21, 3)、'+5 9 M' -> (9, 5)、'18 +4' -> (18, 4)、'21' -> (21, None)。
        彻底避免把额外点数 '+3' 误当作当前主点数 '3'，同时拦截中英文乱码。
        """
        s = text.strip().replace("O", "0").replace("o", "0")
        if not s or re.search(r"[\u4e00-\u9fff]", s):
            return None, None
        # 容错：分数旁偶发混入的独立图标/状态词（如 '5 MXE' / '8 X'）在数字后剥离，避免把图标拼进分数
        s = re.sub(r"(?<=\d)\s+[A-Za-z]{1,4}$", "", s).strip()
        if not s:
            return None, None
        if len(re.findall(r"[A-Za-z]", s)) > 1:
            return None, None

        extra_val: Optional[int] = None
        m_ex = re.search(r"\+\s*(\d+)", s)
        if m_ex:
            ev = int(m_ex.group(1))
            if 0 <= ev <= max_val:
                extra_val = ev
            # 去掉 '+N' 后再提取真正的主点数
            rem = (s[: m_ex.start()] + " " + s[m_ex.end() :]).strip()
            score_val = cls._clean_score_int(rem, max_val=max_val)
            return score_val, extra_val

        return cls._clean_score_int(s, max_val=max_val), None

    @staticmethod
    def _clean_rank(text: str) -> Optional[str]:
        t = text.upper().strip()
        t = re.sub(r"[^A-Z0-9]", "", t)
        if not t:
            return None
        if t in ("10", "IO", "1O", "I0") or t.startswith("10"):
            return "10"
        if t[0] in ("A", "J", "Q", "K"):
            return t[0]
        if t in ("1", "I", "L"):
            return "A"
        if t[0] in "23456789":
            return t[0]
        return None

    def parse_into_state(self, img_bgr: np.ndarray, state: GameState, hint_phase: Optional[str] = None) -> ParseReport:
        img = normalize_to_game_viewport(img_bgr)
        phase = hint_phase or fast_detect_phase(img, self.roi)

        # Fallback to full-frame OCR phase detection only when pixel fingerprint is uncertain
        if phase == "idle":
            boxes = self._ocr_region_as_global_boxes(img, [0.0, 0.0, 1.0, 1.0], max_w=1200, anchor="center")
            all_text = " ".join(b.text for b in boxes)
            img_h, img_w = img.shape[:2]
            is_tall_viewport = img_h > img_w * 9.0 / 16.0 + 6.0
            if "结束购买" in all_text or "商店即将关闭" in all_text:
                # 4:3 / 3:2 等高视口下，中心锚点全图 OCR 会裁掉贴顶区域；改走正常 batched 锚点解析，避免丢顶栏
                return self._parse_shop(img, state) if is_tall_viewport else self._parse_shop(img, state, pre_boxes=boxes)
            if "抽牌" in all_text or "停牌" in all_text or "点数上限" in all_text:
                return self._parse_table(img, state) if is_tall_viewport else self._parse_table(img, state, pre_boxes=boxes)
            if "玩家信息" in all_text or "巫术祝福" in all_text:
                return self._parse_tab_blessings(img, state, pre_boxes=boxes) if "常规祝福" in all_text else self._parse_tab_deck(img, state, pre_boxes=boxes)
            return ParseReport(phase="unknown", summary="等待进入商店 / 牌桌操作回合 / TAB 面板", raw_texts={})

        if phase == "shop":
            return self._parse_shop(img, state)
        if phase == "table":
            return self._parse_table(img, state)
        if phase == "initial_deal":
            return self._parse_initial_deal(img, state)
        if phase == "tab_deck":
            return self._parse_tab_deck(img, state)
        if phase == "tab_blessings":
            return self._parse_tab_blessings(img, state)
        if phase == "tab_hand":
            left_boxes = self._ocr_region_as_global_boxes(img, [0.055, 0.215, 0.365, 0.650], max_w=460, anchor="left")
            is_mine, inspected_name = self._verify_tab_owner(left_boxes, state)
            if not is_mine:
                if inspected_name:
                    return self._scout_opponent_tab(img, "hand", inspected_name, left_boxes, state)
                return ParseReport(
                    phase="tab_unverified",
                    summary="面板玩家名未读清（已跳过写入以防误覆盖）",
                    raw_texts={},
                )
            self._parse_tab_left_info(left_boxes, state)
            return ParseReport(phase="tab_hand", summary=f"已同步己方资源栏【{inspected_name}】（切「牌库」或「巫术祝福」自动同步）", raw_texts={"inspected_player": inspected_name})
        return ParseReport(phase="unknown", summary="未识别到已知游戏界面", raw_texts={})

    def parse_image(
        self,
        img_bgr: np.ndarray,
        state: Optional[GameState] = None,
        hint_phase: Optional[str] = None,
    ):
        """便捷端到端解析入口。

        - 传入 state 时原地更新并返回 ParseReport（与 parse_into_state 一致）；
        - 未传入 state 时自动新建 GameState 并返回 (ParseReport, GameState)。
        """
        owns_state = state is None
        work_state = state if state is not None else GameState()
        rep = self.parse_into_state(img_bgr, work_state, hint_phase=hint_phase)
        if owns_state:
            return rep, work_state
        return rep

    def _ocr_round_tag(self, img: np.ndarray) -> str:
        """兼容旧调用：读取左上角轮次/回合与失败惩罚条（贴顶锚点，兼容 4:3 / 3:2 / 16:9 屏幕）。"""
        boxes = self._ocr_top_left_bar(img)
        return " ".join(b.text for b in boxes)

    def _ocr_top_left_bar(self, img: np.ndarray, roi_box: Optional[List[float]] = None) -> List[OcrBox]:
        """单次 OCR 读取左上角「轮次/回合 + 本轮失败惩罚xN」区域（贴顶锚点）。"""
        box = roi_box or self.roi.get("table_phase", {}).get("top_left_bar", [0.100, 0.010, 0.355, 0.072])
        return self._ocr_region_as_global_boxes(img, box, max_w=600, anchor="top_left")

    def _ocr_bright_digit_fast(
        self,
        img: np.ndarray,
        box: List[float],
        anchor: str = "top",
        min_thresh: int = 145,
        split_rows: bool = False,
    ) -> str:
        """
        暗底亮字单字段极速识别（跳过 DBNet 检测，直接裁亮字包围盒送 RapidOCR 识别头，耗时 ~12ms）。
        专治大图拼接时孤立单个数字（如右上角金块 '7'、左下角额外点数 '0'）被检测器漏掉的问题。
        split_rows=True 时（牌桌分数区，可能上下两行 '+N' 额外点数 + 主点数）按水平投影检测纵向空白间隙，
        拆成 2 个行带分别直识并用空格拼合，仍只耗时 ~20ms。
        """
        sub = self._crop(img, box, pad_px=0, anchor=anchor)
        if sub.size == 0:
            return ""
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        bg = float(np.median(gray))
        thr = max(min_thresh, int(bg + 55))
        mask = gray >= thr
        if int(mask.sum()) < 6:
            return ""

        if split_rows:
            row_has = mask.any(axis=1)
            runs: List[Tuple[int, int]] = []
            start: Optional[int] = None
            for y, flag in enumerate(row_has):
                if flag and start is None:
                    start = y
                elif not flag and start is not None:
                    runs.append((start, y))
                    start = None
            if start is not None:
                runs.append((start, len(row_has)))

            # 合并字内极小断裂，只保留明显的两行亮字带
            gap_tol = max(2, int(round(sub.shape[0] * 0.04)))
            merged_runs: List[Tuple[int, int]] = []
            for a, b in runs:
                if merged_runs and a - merged_runs[-1][1] <= gap_tol:
                    merged_runs[-1] = (merged_runs[-1][0], b)
                else:
                    merged_runs.append((a, b))

            bands: List[Tuple[int, int]] = []
            for a, b in merged_runs:
                if b - a < 3:
                    continue
                if int(mask[a:b].sum()) < 6:
                    continue
                bands.append((a, b))
            if len(bands) > 2:
                bands = sorted(
                    sorted(bands, key=lambda r: int(mask[r[0] : r[1]].sum()) * (r[1] - r[0]), reverse=True)[:2]
                )
            if len(bands) == 2:
                band_texts: List[str] = []
                pad = max(4, int(min(sub.shape[:2]) * 0.10))
                for a, b in bands:
                    ys_b, xs_b = np.where(mask[a:b])
                    if len(xs_b) < 4:
                        continue
                    bx1 = max(0, int(xs_b.min()) - pad)
                    bx2 = min(sub.shape[1], int(xs_b.max()) + pad)
                    by1 = max(0, a - pad)
                    by2 = min(sub.shape[0], b + pad)
                    crop = sub[by1:by2, bx1:bx2]
                    if crop.size == 0:
                        continue
                    res, _ = self.ocr(crop, use_det=False, use_cls=False, use_rec=True)
                    t = self._collect_rec_text(res)
                    if t:
                        band_texts.append(t)
                if band_texts:
                    return " ".join(band_texts)

        ys, xs = np.where(mask)
        if len(xs) < 6:
            return ""
        pad = max(6, int(min(sub.shape[:2]) * 0.14))
        x1 = max(0, int(xs.min()) - pad)
        y1 = max(0, int(ys.min()) - pad)
        x2 = min(sub.shape[1], int(xs.max()) + pad)
        y2 = min(sub.shape[0], int(ys.max()) + pad)
        crop = sub[y1:y2, x1:x2]
        if crop.size == 0:
            return ""
        res, _ = self.ocr(crop, use_det=False, use_cls=False, use_rec=True)
        return self._collect_rec_text(res)

    def _ocr_dark_digit_fast(
        self,
        img: np.ndarray,
        box: List[float],
        anchor: str = "center",
    ) -> str:
        """
        白底黑字 / 缺钱红字单字段极速直识（跳过 DBNet 检测，耗时 ~12ms）。
        专治商店卡片价格区单字符细长 '1'（牌包 1 金块）被 820px 拼图检测器漏检，
        同时通过亮度+色彩掩码自动滤除左侧浅黄金块图标与右侧浅灰删除线原价（防 '36' 粘连）。
        """
        sub = self._crop(img, box, pad_px=0, anchor=anchor)
        if sub.size == 0 or sub.shape[0] < 6 or sub.shape[1] < 6:
            return ""
        ch, cw = sub.shape[:2]
        mx = max(1, min(4, cw // 20))
        my = max(1, min(3, ch // 16))
        inner = sub[my : ch - my, mx : cw - mx]
        if inner.size == 0 or inner.shape[0] < 4 or inner.shape[1] < 4:
            return ""

        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        bg_med = float(np.median(gray))
        if bg_med < 165.0:
            return ""

        b_ch = inner[:, :, 0].astype(np.int16)
        g_ch = inner[:, :, 1].astype(np.int16)
        r_ch = inner[:, :, 2].astype(np.int16)
        dark_thresh = min(135.0, bg_med - 70.0)
        dark_ink = gray < dark_thresh
        red_ink = (r_ch >= 130) & (g_ch < 115) & (b_ch < 115) & ((r_ch - g_ch) >= 45)
        ink_mask = dark_ink | red_ink
        if int(ink_mask.sum()) < 10:
            return ""

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            ink_mask.astype(np.uint8), connectivity=8
        )
        ih_in, iw_in = ink_mask.shape
        min_bh = max(6, int(ih_in * 0.22))
        max_bh = int(ih_in * 0.92)
        max_bw = int(iw_in * 0.85)
        keep_ids: List[int] = []
        keep_boxes: List[Tuple[int, int, int, int]] = []
        for lid in range(1, n_labels):
            x, y, bw, bh, area = stats[lid]
            if bh < min_bh or bh > max_bh or bw > max_bw or area < 10:
                continue
            keep_ids.append(lid)
            keep_boxes.append((int(x), int(y), int(x + bw), int(y + bh)))
        if not keep_boxes:
            return ""

        x1 = min(b[0] for b in keep_boxes)
        y1 = min(b[1] for b in keep_boxes)
        x2 = max(b[2] for b in keep_boxes)
        y2 = max(b[3] for b in keep_boxes)
        clean = np.full((y2 - y1, x2 - x1), 255, dtype=np.uint8)
        sub_labels = labels[y1:y2, x1:x2]
        for lid in keep_ids:
            clean[sub_labels == lid] = 0

        cur_h, cur_w = clean.shape
        scale = 32.0 / max(1, cur_h)
        rw = max(8, int(round(cur_w * scale)))
        resized = cv2.resize(
            clean,
            (rw, 32),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
        )
        padded = cv2.copyMakeBorder(resized, 8, 8, 16, 16, cv2.BORDER_CONSTANT, value=255)
        bgr = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
        res, _ = self.ocr(bgr, use_det=False, use_cls=False, use_rec=True)
        return self._collect_rec_text(res)

    @staticmethod
    def _parse_extra_points_text(text: str) -> Optional[int]:
        """解析商店左下角「额外点数 0」文本，兼容小字号下 0 被 OCR 误识为 O/o/Q。"""
        if not text:
            return None
        s = text.replace("额外点数", "").replace("十", "").replace("+", "").strip()
        if not s:
            return None
        fixed = s.replace("O", "0").replace("o", "0").replace("Q", "0")
        m = re.search(r"\d+", fixed)
        if not m:
            return None
        val = int(m.group(0))
        return val if 0 <= val <= 500 else None

    @staticmethod
    def _parse_refresh_cost_text(text: str) -> Optional[int]:
        """解析商店右上角「0 刷新」按钮的刷新费用（0=免费刷新）。"""
        if not text:
            return None
        s = text.replace("刷新", "").strip()
        if not s:
            return None
        fixed = s.replace("O", "0").replace("o", "0").replace("Q", "0")
        m = re.search(r"\d+", fixed)
        if not m:
            return None
        val = int(m.group(0))
        return val if 0 <= val <= 99 else None

    @staticmethod
    def _parse_shop_price_text(text: str, discount_pct: int = 0) -> Optional[int]:
        """严格解析商店槽位价格：过滤空值、中文/UI 噪声，仅接受合理金块价格档位（1..99）。
        -50% 折扣卡常把「现价 + 原价」OCR 粘连成单个数字串（如 '36'=3/6、'1224'=12/24），
        当 discount_pct == 50 且可拆为 left/right 且 left*2 == right 时返回真实半价现价 left。
        """
        if not text:
            return None
        s = text.strip().replace("O", "0").replace("o", "0").replace("Q", "0")
        if not s or re.search(r"[\u4e00-\u9fff]", s):
            return None
        if len(re.findall(r"[A-Za-z]", s)) > 1:
            return None
        nums = re.findall(r"\d+", s)
        if not nums:
            return None
        first_val = int(nums[0])
        if len(nums) >= 2:
            if discount_pct in (40, 50) and 1 <= first_val <= 99:
                return first_val
            return first_val if 1 <= first_val <= 99 else None
        raw_num = nums[0]
        if discount_pct in (40, 50) and len(raw_num) >= 2:
            for cut in range(1, len(raw_num)):
                left, right = raw_num[:cut], raw_num[cut:]
                if (len(left) > 1 and left.startswith("0")) or (len(right) > 1 and right.startswith("0")):
                    continue
                lv, rv = int(left), int(right)
                if lv >= 1 and rv >= 1:
                    if discount_pct == 50 and lv * 2 == rv:
                        return lv if 1 <= lv <= 99 else None
                    if discount_pct == 40 and lv * 5 == rv * 3:
                        return lv if 1 <= lv <= 99 else None
        return first_val if 1 <= first_val <= 99 else None

    @staticmethod
    def _sanitize_shop_slot_price(price: Optional[int], discount_pct: int) -> Tuple[Optional[int], int]:
        """商店单槽上下文兜底：即使偶发漏读 -50%/-40% 角标，36（现价3+删除线6）与 610（现价6+删除线10）也绝非合法商品单价。"""
        if price == 36:
            return 3, max(discount_pct, 50)
        if price == 610:
            return 6, max(discount_pct, 40)
        return price, discount_pct

    @staticmethod
    def _is_valid_scout_player_name(name: str) -> bool:
        """过滤误读自悬浮窗/词条 UI 文本的假对手名（如『已有核心：』『优先卡包：』『巫数乱斗』）。"""
        clean = (name or "").strip()
        if not clean or len(clean) > 36:
            return False
        noise_tokens = (
            "已有核心",
            "急缺核心",
            "优先卡包",
            "备选转型",
            "本阶段宏策略",
            "通用神器",
            "买完祝福",
            "自动同步",
            "卡牌一览",
            "巫术祝福",
            "点数上限",
            "额外点数",
            "当前路线",
            "常规祝福",
            "巫数乱斗",
            "巫术乱斗",
            "实时构筑",
            "牌桌速览",
            "Clash",
            "模拟器",
            "Chrome",
            "Edge",
            "http",
            "停牌",
            "抽牌",
        )
        if any(tok in clean for tok in noise_tokens):
            return False
        if any(p in clean for p in ("：", ":", "＞", ">", "｜", "|", "【", "】", "[")):
            return False
        return True

    @staticmethod
    def _recycle_round_hand(state: GameState) -> None:
        """
        跨轮次或进商店时清空上一轮手牌，彻底避免旧 state.hand 残留覆盖新回合实时点数：
          - 若旧手牌来自 TAB 牌库（已从 remaining_deck 扣除），洗回 remaining_deck 保持牌库总数完整；
          - 若旧手牌来自牌桌底部识别（无论花色是否认出，均未从 remaining_deck 扣除），直接丢弃不重复叠加。
        """
        if state.hand:
            if state.hand_suits_known and state.remaining_deck and not getattr(state, "_hand_from_table", False):
                state.remaining_deck.extend(state.hand)
            state.hand = []
        state.hand_suits_known = True
        setattr(state, "_hand_from_table", False)

    @staticmethod
    def _preserve_precise_hand_cards(state: GameState) -> None:
        """在牌桌验证失败/覆盖前，把来自 TAB 的精确手牌先洗回本副牌余牌，避免牌库漂移丢牌。"""
        if (
            state.hand
            and state.hand_suits_known
            and state.remaining_deck
            and not getattr(state, "_hand_from_table", False)
        ):
            state.remaining_deck.extend(state.hand)

    @staticmethod
    def _reset_round_table_state(state: GameState) -> None:
        """跨轮/进商店统一清空上一轮牌桌瞬时状态，保留对手 seat/name/point_limit。"""
        GameScreenParser._recycle_round_hand(state)
        state.current_score_ocr = None
        state.builtin_bust_rate_ocr = None
        state.next_card_enchantment = None
        setattr(state, "_inferred_drawn_ranks", [])
        setattr(state, "_last_stable_table_score", None)
        for opp in state.opponents.values():
            opp.visible_score = None
            opp.extra_points = 0
            opp.decision_done = False
            opp.is_busted = False

    @staticmethod
    def _classify_deck_enchantment_patch(patch: np.ndarray) -> Optional[str]:
        """
        基于实机 13 组回溯样本（450 帧）标定的牌堆顶 4 种咒符 HSV 分类器（<1ms，零 OCR）：
          - gold    （黄金）：高饱和金黄（H∈[15,35], S≥80, V≥90 占比≥30%，mean_S≥90）
          - kingdom （国王）：青绿/青蓝牌背（H∈[84,103] 占比≥42%，med_S∈[45,95]，mean_V∈[105,165]，sat≥38%）
          - wild    （多彩）：亮淡紫/紫蓝呼吸牌背（mean_V≥156, med_V≥172, med_S∈[60,108], 蓝紫占比≥48%）
          - rewind  （回溯）：低饱和银灰卡面 + 暗灰边（mean_V∈[105,155], mean_S≤38, med_S≤72, med_V≤115）
          - None    （普通钴蓝牌背 / 悬停亮闪 / 黑屏过渡 / 纯白闪 / 青色全屏过场）
        """
        if patch is None or patch.size == 0:
            return None
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        mean_v = float(v.mean())
        mean_s = float(s.mean())
        # 拦截暗屏过渡、纯白闪烁与青色转场
        if mean_v < 85.0 or mean_v > 215.0:
            return None
        cyan_solid = float(((h >= 85) & (h <= 102) & (s >= 180) & (v >= 180)).mean())
        if cyan_solid > 0.50:
            return None

        # 1. 黄金 (gold)
        gold_ratio = float(((h >= 15) & (h <= 35) & (s >= 80) & (v >= 90)).mean())
        if gold_ratio >= 0.30 and mean_s >= 90.0:
            return "gold"

        m_sat = (s >= 40) & (v >= 60)
        sat_ratio = float(m_sat.mean())
        if sat_ratio < 0.12:
            return None

        hs = h[m_sat]
        ss = s[m_sat]
        vs = v[m_sat]
        med_h = float(np.median(hs))
        med_s = float(np.median(ss))
        med_v = float(np.median(vs))
        cyan_ratio = float(((hs >= 84) & (hs <= 103)).mean())
        ind_ratio = float(((hs >= 112) & (hs <= 165)).mean())
        cbl_ratio = float(((hs >= 98) & (hs <= 111)).mean())

        # 2. 国王 (kingdom)
        if (
            105.0 <= mean_v <= 165.0
            and 36.0 <= mean_s <= 95.0
            and sat_ratio >= 0.38
            and 84.0 <= med_h <= 103.0
            and 45.0 <= med_s <= 95.0
            and cyan_ratio >= 0.42
        ):
            return "kingdom"

        # 3. 多彩 (wild)
        if (
            mean_v >= 156.0
            and med_v >= 172.0
            and 60.0 <= med_s <= 108.0
            and (ind_ratio >= 0.48 or med_h >= 112.0)
            and cbl_ratio <= 0.52
        ):
            return "wild"

        # 4. 回溯 (rewind)
        if (
            105.0 <= mean_v <= 155.0
            and mean_s <= 38.0
            and med_s <= 72.0
            and med_v <= 115.0
            and sat_ratio <= 0.34
        ):
            return "rewind"

        # 5. 普通蓝背 / 未知
        return None

    def _detect_next_card_enchantment(self, img: np.ndarray) -> Optional[str]:
        """从完整牌桌帧截取牌堆顶牌背（3D center 锚点）并识别下一张咒符。"""
        if img is None or img.size == 0:
            return None
        ih, iw = img.shape[:2]
        deck_roi = self.roi.get("table_phase", {}).get("deck_top_card", [0.704, 0.795, 0.774, 0.905])
        mb = map_169_box_to_image(deck_roi, ih, iw, anchor="center")
        x1 = max(0, min(iw - 1, int(mb[0] * iw)))
        y1 = max(0, min(ih - 1, int(mb[1] * ih)))
        x2 = max(x1 + 1, min(iw, int(mb[2] * iw)))
        y2 = max(y1 + 1, min(ih, int(mb[3] * ih)))
        return self._classify_deck_enchantment_patch(img[y1:y2, x1:x2])

    @staticmethod
    def _extract_rank_tokens(text: str) -> List[str]:
        """严格解析牌桌手牌点数串（支持单张、空格分隔、或紧凑粘连如 'A7'/'10K'，拒绝英文乱码/中文）。"""
        if not text or re.search(r"[\u4e00-\u9fff]", text):
            return []
        tokens: List[str] = []
        for piece in re.split(r"[\s,/|]+", text.strip()):
            tok = re.sub(r"[^A-Z0-9]", "", piece.upper())
            if not tok:
                continue
            if tok in ("10", "IO", "1O", "I0"):
                tokens.append("10")
            elif tok in ("A", "J", "Q", "K") or (len(tok) == 1 and tok in "23456789"):
                tokens.append(tok)
            elif tok in ("1", "I", "L"):
                tokens.append("A")
            elif re.fullmatch(r"(?:10|[AJQK2-9]){2,6}", tok):
                tokens.extend(re.findall(r"10|[AJQK2-9]", tok))
            else:
                # 含非法字母/数字碎片（如 PR2C / END / LD / 0）直接整段判无效，避免误抠
                return []
        return tokens

    @classmethod
    def _extract_table_hand_rank_entries(
        cls, boxes: List[OcrBox], hand_roi: List[float]
    ) -> List[Tuple[str, float, float]]:
        """
        从牌桌底部手牌点数带提取从左到右的合法牌面点数及锚点坐标 (rank, cx, y1)：
          1) 过滤低置信度/过小图标/中文状态字
          2) 自动拼接被 OCR 拆开的 '1' + '0' -> '10'
          3) 同列去重（排除牌面点数正下方被误读成字母的花色图标）
          4) 多张紧凑粘连框（如 'Q5A9'）按水平等分推算各张牌中心 X，供花色角标采样使用
        """
        rx1, ry1, rx2, ry2 = hand_roi
        cand: List[OcrBox] = []
        for b in boxes:
            if not (rx1 <= b.cx <= rx2 and ry1 <= b.cy <= ry2):
                continue
            if b.score < 0.32:
                continue
            if (b.y2 - b.y1) < 0.018:
                continue
            if re.search(r"[\u4e00-\u9fff]", b.text):
                continue
            cand.append(b)

        if not cand:
            return []

        cand.sort(key=lambda b: (b.x1, b.y1))

        # Step 1: Merge horizontally split '1' + '0' -> '10'
        merged: List[OcrBox] = []
        i = 0
        while i < len(cand):
            cur = cand[i]
            if i + 1 < len(cand):
                nxt = cand[i + 1]
                t1 = re.sub(r"[^A-Z0-9]", "", cur.text.upper())
                t2 = re.sub(r"[^A-Z0-9]", "", nxt.text.upper())
                same_row = abs(cur.cy - nxt.cy) <= 0.024
                tight_gap = -0.005 <= (nxt.x1 - cur.x2) <= 0.018
                if t1 in ("1", "I", "L") and t2 in ("0", "O") and same_row and tight_gap:
                    merged.append(
                        OcrBox(
                            text="10",
                            score=min(cur.score, nxt.score),
                            x1=cur.x1,
                            y1=min(cur.y1, nxt.y1),
                            x2=nxt.x2,
                            y2=max(cur.y2, nxt.y2),
                        )
                    )
                    i += 2
                    continue
            merged.append(cur)
            i += 1

        # Step 2: Column dedup (if two boxes sit at nearly same X, keep the upper one = rank, drop lower = suit icon)
        deduped: List[OcrBox] = []
        for b in merged:
            if deduped and abs(b.cx - deduped[-1].cx) < 0.022:
                if b.cy < deduped[-1].cy:
                    deduped[-1] = b
            else:
                deduped.append(b)

        entries: List[Tuple[str, float, float]] = []
        for b in deduped:
            toks = cls._extract_rank_tokens(b.text)
            if not toks:
                continue
            n = len(toks)
            if n == 1:
                entries.append((toks[0], b.cx, b.y1))
            else:
                span = max(0.001, b.x2 - b.x1)
                for k, tok in enumerate(toks):
                    cx_k = b.x1 + ((k + 0.5) / n) * span
                    entries.append((tok, cx_k, b.y1))
        return entries

    @classmethod
    def _extract_table_hand_ranks(cls, boxes: List[OcrBox], hand_roi: List[float]) -> List[str]:
        return [r for r, _, _ in cls._extract_table_hand_rank_entries(boxes, hand_roi)]

    @staticmethod
    def _extract_suit_icon_mask(patch: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """
        从单张牌面花色角标区域提取居中归一化的 24x24 掩码与色系 ('red' | 'black')：
          - 校验白底牌面占比，拦截暗色桌布与黑屏过渡
          - HSV+RGB 精确分离红系（红桃/方片）与黑系（黑桃/梅花）
          - 剥离贴边牌框细线，用分辨率自适应小核膨胀统一 4K 抗锯齿断瓣后再回投未膨胀原墨迹
        """
        if patch is None or patch.size == 0 or patch.shape[0] < 6 or patch.shape[1] < 6:
            return None, None
        ih_p, iw_p = patch.shape[:2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        b_ch = patch[:, :, 0].astype(np.int16)
        g_ch = patch[:, :, 1].astype(np.int16)
        r_ch = patch[:, :, 2].astype(np.int16)

        light_ratio = float(((v >= 160) & (s <= 70)).mean())
        if light_ratio < 0.20:
            return None, None

        red_mask = (
            (((h <= 12) | (h >= 165)) & (s >= 65) & (v >= 65))
            | ((r_ch >= 120) & ((r_ch - g_ch) >= 40) & ((r_ch - b_ch) >= 35))
        )
        dark_mask = (v <= 155) & (s <= 85) & (~red_mask)

        red_cnt = int(red_mask.sum())
        dark_cnt = int(dark_mask.sum())
        min_px = max(12, int(ih_p * iw_p * 0.015))
        if red_cnt < min_px and dark_cnt < min_px:
            return None, None

        if red_cnt >= max(min_px, int(dark_cnt * 0.45)):
            color = "red"
            raw_mask = red_mask.astype(np.uint8)
        else:
            color = "black"
            raw_mask = dark_mask.astype(np.uint8)

        n0, lbl0, st0, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
        clean_raw = np.zeros_like(raw_mask)
        edge_x = max(3, int(round(iw_p * 0.14)))
        edge_y = max(3, int(round(ih_p * 0.14)))
        for lid in range(1, n0):
            x, y, bw, bh, area = st0[lid]
            if area < 4:
                continue
            if (x <= edge_x or x + bw >= iw_p - edge_x) and bh >= ih_p * 0.62 and bw <= max(4, iw_p * 0.22):
                continue
            if (y <= edge_y or y + bh >= ih_p - edge_y) and bw >= iw_p * 0.62 and bh <= max(4, ih_p * 0.22):
                continue
            clean_raw[lbl0 == lid] = 1

        if int(clean_raw.sum()) < min_px:
            return None, None

        k = max(3, int(round(min(ih_p, iw_p) * 0.14)) | 1)
        grouped = cv2.dilate(clean_raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(grouped, connectivity=8)
        best_cand: Optional[Tuple[float, int]] = None
        for lid in range(1, n_lbl):
            x, y, bw, bh, _area = stats[lid]
            cx_l, cy_l = centroids[lid]
            ink_in = int((clean_raw[y : y + bh, x : x + bw] & (labels[y : y + bh, x : x + bw] == lid)).sum())
            if ink_in < min_px:
                continue
            dist = ((cx_l - iw_p * 0.5) / max(1, iw_p)) ** 2 + ((cy_l - ih_p * 0.5) / max(1, ih_p)) ** 2
            score = ink_in / (1.0 + 3.0 * dist)
            if best_cand is None or score > best_cand[0]:
                best_cand = (score, lid)

        if best_cand is None:
            return None, None

        _, main_id = best_cand
        chosen_ink = (clean_raw > 0) & (labels == main_id)
        ys, xs = np.where(chosen_ink)
        if len(xs) < min_px:
            return None, None
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        bw_all, bh_all = x2 - x1, y2 - y1
        if bw_all < 5 or bh_all < 5:
            return None, None
        ar = bw_all / float(bh_all)
        if not (0.50 <= ar <= 1.90):
            return None, None

        fg = (chosen_ink[y1:y2, x1:x2].astype(np.uint8)) * 255
        side = max(bw_all, bh_all)
        sq = np.zeros((side, side), dtype=np.uint8)
        ox = (side - bw_all) // 2
        oy = (side - bh_all) // 2
        sq[oy : oy + bh_all, ox : ox + bw_all] = fg
        norm = cv2.resize(sq, (24, 24), interpolation=cv2.INTER_AREA)
        return norm, color

    def _classify_hand_suit_patch(
        self,
        patch: np.ndarray,
        min_score: float = 0.56,
        min_margin: float = 0.08,
    ) -> Tuple[Optional[Suit], float, float]:
        """零 OCR 花色分类：红黑二分后仅在同色 2 花色间做 24x24 模板匹配，带严格置信与差值门禁。"""
        if not self.suit_templates:
            return None, 0.0, 0.0
        mask24, color = self._extract_suit_icon_mask(patch)
        if mask24 is None or color is None:
            return None, 0.0, 0.0
        cands = ("hearts", "diamonds") if color == "red" else ("spades", "clubs")
        if any(c not in self.suit_templates for c in cands):
            return None, 0.0, 0.0
        mf = mask24.astype(np.float32)
        scored: List[Tuple[float, str]] = []
        for cname in cands:
            sim = float(cv2.matchTemplate(mf, self.suit_templates[cname], cv2.TM_CCOEFF_NORMED)[0, 0])
            scored.append((sim, cname))
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_name = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else -1.0
        margin = best_score - second_score
        if best_score >= min_score and margin >= min_margin:
            return Suit(best_name), best_score, margin
        return None, best_score, margin

    def _detect_table_hand_suits(
        self,
        img: np.ndarray,
        rank_entries: List[Tuple[str, float, float]],
    ) -> Tuple[List[Optional[Suit]], List[str]]:
        """按每张底部手牌点数锚点 (rank, cx, y1) 动态截取正下方花色角标并执行零 OCR 分类。"""
        if img is None or img.size == 0 or not rank_entries or not self.suit_templates:
            return [None] * len(rank_entries), []
        suits: List[Optional[Suit]] = []
        debug_tags: List[str] = []
        for rank, cx, y1 in rank_entries:
            sbox = [
                max(0.0, cx - 0.014),
                min(0.98, y1 + 0.044),
                min(1.0, cx + 0.014),
                min(1.0, y1 + 0.095),
            ]
            patch = self._crop(img, sbox, pad_px=0, anchor="center")
            suit, best_s, margin = self._classify_hand_suit_patch(patch)
            suits.append(suit)
            if suit is not None:
                debug_tags.append(f"{suit.symbol}{rank}({best_s:.2f},+{margin:.2f})")
            else:
                debug_tags.append(f"?{rank}({best_s:.2f},+{margin:.2f})")
        return suits, debug_tags

    def _parse_table(self, img: np.ndarray, state: GameState, pre_boxes: Optional[List[OcrBox]] = None) -> ParseReport:
        cfg = self.roi["table_phase"]
        raw: Dict[str, str] = {}

        gold_roi = cfg.get("hud_gold", [0.852, 0.014, 0.946, 0.064])
        top_left_roi = cfg.get("top_left_bar", [0.100, 0.010, 0.355, 0.072])
        if pre_boxes is not None:
            boxes = pre_boxes
            tl_boxes = pre_boxes
            bust_boxes = pre_boxes
        else:
            # Single-pass batched OCR: center arena+hand + top-left round/penalty in ONE call!
            batched = self._ocr_regions_batched(
                img,
                [
                    ("arena", [0.25, 0.20, 0.76, 0.80], 720, "center"),
                    ("top_left", top_left_roi, 440, "top_left"),
                    ("bust_rate", cfg["builtin_bust_rate"], 300, "bottom_right"),
                ],
            )
            boxes = batched["arena"]
            tl_boxes = batched["top_left"]
            bust_boxes = batched["bust_rate"]

        prev_round = state.round_num
        round_changed = False
        r_txt = self._join_in_box(tl_boxes, cfg["round_info"])
        pen_txt = self._join_in_box(tl_boxes, cfg["penalty_info"])
        if pre_boxes is None:
            if not r_txt:
                r_txt = " ".join(b.text for b in tl_boxes)
            if not pen_txt:
                pen_txt = " ".join(b.text for b in tl_boxes)

        raw["round_info"] = r_txt
        m_round = re.search(r"(\d+)\D{0,2}轮", r_txt)
        if m_round:
            new_round = int(m_round.group(1))
            if new_round != prev_round:
                self._reset_round_table_state(state)
                round_changed = True
            state.round_num = new_round
        m_turn = re.search(r"第\s*(\d+)\s*回合", r_txt)
        if m_turn:
            state.turn_num = int(m_turn.group(1))

        raw["penalty_info"] = pen_txt
        m_pen = re.search(r"[xX×]\s*(\d+)", pen_txt)
        if m_pen:
            pen_v = int(m_pen.group(1))
            if 1 <= pen_v <= 20:
                state.failure_penalty = pen_v

        # Read live gold from top-right HUD capsule (direct ~12ms rec when live, or pre_boxes in unit tests)
        if pre_boxes is not None:
            gold_txt = self._join_in_box(pre_boxes, gold_roi)
        else:
            gold_txt = self._ocr_bright_digit_fast(img, [0.862, 0.018, 0.946, 0.058], anchor="top_right")
        gold_val = self._clean_score_int(gold_txt, max_val=9999)
        if gold_val is not None:
            state.gold = gold_val
        raw["hud_gold"] = gold_txt

        prev_stable_score = getattr(state, "_last_stable_table_score", None)
        if prev_stable_score is None and not round_changed:
            prev_stable_score = state.current_score_ocr

        sc_txt = self._join_in_box(boxes, cfg["my_score"])
        my_score, my_extra = self._parse_score_and_extra(sc_txt)
        if my_score is None and pre_boxes is None:
            sc_txt = self._ocr_bright_digit_fast(img, cfg["my_score"], anchor="center", split_rows=True)
            my_score, my_extra = self._parse_score_and_extra(sc_txt)
        raw["my_score"] = sc_txt
        # 防发牌跳字瞬时截断（如 18 错读成 8 或 1，17 错读成 1）：同轮内非命结/挽歌的个位子串倒退直接丢弃
        score_glitched = (
            (not round_changed)
            and (my_score is not None)
            and (prev_stable_score is not None)
            and (prev_stable_score >= 10)
            and (my_score < 10)
            and (str(my_score) in str(prev_stable_score))
            and ("fate_knot" not in state.blessing_ids)
        )
        if score_glitched:
            raw["my_score_rejected"] = f"{my_score} (glitch vs {prev_stable_score})"
            my_score = prev_stable_score
        elif my_score is not None:
            state.current_score_ocr = my_score
        if my_extra is not None:
            state.extra_points = my_extra

        lim_txt = self._join_in_box(boxes, cfg["my_limit"])
        raw["my_limit"] = lim_txt
        lim_val = self._first_int(lim_txt)
        if lim_val is not None and 5 <= lim_val <= 300:
            state.point_limit = lim_val

        # Read bottom hand cards & run strict Total-Score Verification Loop (总分校验闭环)
        hand_roi = cfg.get("my_hand_ranks", [0.250, 0.678, 0.725, 0.798])
        rank_entries = self._extract_table_hand_rank_entries(boxes, hand_roi)
        parsed_ranks = [r for r, _, _ in rank_entries]
        effective_score = my_score if my_score is not None else state.current_score_ocr
        hand_verified_tag = ""
        hand_verified_now = False

        # 1080p/多牌/附魔卡面 DBNet 常漏单字符(8/A/Q/9)：若拼图手牌未通过总分校验，立即走 ~12ms 直切直识兜底！
        def _matches_effective_score(rks: List[str]) -> bool:
            if not rks or effective_score is None:
                return False
            cands = [Card(rank=r, suit=Suit.SPADES) for r in rks]
            return calc_hand_value_with_blessings(cands, state.point_limit, state.blessing_ids) == effective_score

        if pre_boxes is None and effective_score is not None and not _matches_effective_score(parsed_ranks):
            direct_entries = self._extract_table_hand_direct(img)
            direct_ranks = [r for r, _, _ in direct_entries]
            if _matches_effective_score(direct_ranks):
                rank_entries = direct_entries
                parsed_ranks = direct_ranks
                raw["hand_source"] = "direct_seg"

        if parsed_ranks and effective_score is not None:
            cand_cards = [Card(rank=r, suit=Suit.SPADES) for r in parsed_ranks]
            cand_val = calc_hand_value_with_blessings(cand_cards, state.point_limit, state.blessing_ids)
            if cand_val == effective_score:
                hand_verified_now = True
                # 若已有精确花色手牌且点数完全一致（如 TAB 同步或前帧已识别），直接保留（避免丢附魔/被抖动覆盖）
                if not (
                    state.hand
                    and state.hand_suits_known
                    and Counter(c.rank for c in state.hand) == Counter(parsed_ranks)
                ):
                    detected_suits, suit_debug = self._detect_table_hand_suits(img, rank_entries)
                    raw["hand_suits"] = " ".join(suit_debug)
                    all_suits_ok = bool(detected_suits) and all(s is not None for s in detected_suits)
                    self._preserve_precise_hand_cards(state)
                    if all_suits_ok:
                        state.hand = [
                            Card(rank=r, suit=s)  # type: ignore[arg-type]
                            for r, s in zip(parsed_ranks, detected_suits)
                        ]
                        state.hand_suits_known = True
                    else:
                        state.hand = cand_cards
                        state.hand_suits_known = False
                    setattr(state, "_hand_from_table", True)
                setattr(state, "_inferred_drawn_ranks", [])
                hand_verified_tag = "+".join(parsed_ranks)
                raw["hand_cards"] = f"VERIFIED({hand_verified_tag} == {effective_score})"
            else:
                # 总分不匹配 -> 丢弃本帧残缺手牌，并顺带清理已过期的旧 state.hand
                if (
                    state.hand
                    and calc_hand_value_with_blessings(state.hand, state.point_limit, state.blessing_ids)
                    != effective_score
                ):
                    self._preserve_precise_hand_cards(state)
                    state.hand = []
                    state.hand_suits_known = True
                    setattr(state, "_hand_from_table", False)
                raw["hand_cards"] = f"UNVERIFIED(ocr={'+'.join(parsed_ranks)}->{cand_val} != {effective_score})"
        else:
            # 未读到牌面时也要检查旧手牌是否与实时总分冲突，冲突立即清掉防残留
            if (
                state.hand
                and effective_score is not None
                and calc_hand_value_with_blessings(state.hand, state.point_limit, state.blessing_ids)
                != effective_score
            ):
                self._preserve_precise_hand_cards(state)
                state.hand = []
                state.hand_suits_known = True
                setattr(state, "_hand_from_table", False)
            raw["hand_cards"] = "NONE"

        # 牌桌底部手牌被遮挡时的「分数差反推扣牌」兜底：按稳态分数增量从剩余牌库反推刚摸到的点数
        if (
            (not hand_verified_now)
            and (not score_glitched)
            and effective_score is not None
            and state.remaining_deck
            and (not state.hand)
        ):
            base_prev = 0 if (round_changed or prev_stable_score is None) else int(prev_stable_score)
            delta = int(effective_score) - base_prev
            inferred_rank: Optional[str] = None
            has_gol = "goliath" in state.blessing_ids
            if has_gol and 12 <= delta <= 20:
                inferred_rank = str(delta - 10)
            elif 2 <= delta <= 9:
                inferred_rank = str(delta)
            elif delta == 10:
                deck_ranks = Counter(c.rank for c in state.remaining_deck)
                for cand_r in ("10", "J", "Q", "K"):
                    if deck_ranks.get(cand_r, 0) > 0:
                        inferred_rank = cand_r
                        break
            elif delta in (1, 11):
                inferred_rank = "A"
            if inferred_rank is not None:
                inferred_list = list(getattr(state, "_inferred_drawn_ranks", None) or [])
                if len(inferred_list) < max(0, len(state.remaining_deck) - 1):
                    inferred_list.append(inferred_rank)
                    setattr(state, "_inferred_drawn_ranks", inferred_list)
                    raw["inferred_drawn_rank"] = inferred_rank

        if effective_score is not None and not score_glitched:
            setattr(state, "_last_stable_table_score", int(effective_score))

        bust_txt = self._join_in_box(bust_boxes, cfg["builtin_bust_rate"])
        m_bust = re.search(r"(\d+(?:\.\d+)?)\s*%", bust_txt)
        if m_bust is None and pre_boxes is None:
            bust_fast = self._ocr_bright_digit_fast(img, cfg["builtin_bust_rate"], anchor="bottom_right")
            m_fast = re.search(r"(\d+(?:\.\d+)?)\s*%", bust_fast) or re.fullmatch(
                r"\s*(\d+(?:\.\d+)?)\s*", bust_fast
            )
            if m_fast:
                bust_txt = f"{bust_txt} [{bust_fast}]".strip()
                m_bust = m_fast
        raw["builtin_bust_rate"] = bust_txt
        if m_bust:
            state.builtin_bust_rate_ocr = float(m_bust.group(1)) / 100.0

        # 牌堆顶下一张牌咒符（零 OCR HSV 分类，仅实图路径执行，避免破坏合成 pre_boxes 单测）
        if pre_boxes is None:
            state.next_card_enchantment = self._detect_next_card_enchantment(img)
        raw["next_card_enchantment"] = state.next_card_enchantment or ""

        for seat, key in (("top", "top_opponent"), ("left", "left_opponent"), ("right", "right_opponent")):
            ocfg = cfg[key]
            st_txt = self._join_in_box(boxes, ocfg["status"])
            osc_txt = self._join_in_box(boxes, ocfg["score"])
            osc_val, osc_extra = self._parse_score_and_extra(osc_txt)
            if osc_val is None and pre_boxes is None:
                osc_txt = self._ocr_bright_digit_fast(img, ocfg["score"], anchor="center", split_rows=True)
                osc_val, osc_extra = self._parse_score_and_extra(osc_txt)
            olim_txt = self._join_in_box(boxes, ocfg["limit"])
            olim_val = self._first_int(olim_txt)
            raw[f"{seat}_opp"] = f"score={osc_txt} | lim={olim_txt} | status={st_txt}"

            opp = state.opponents.get(seat, OpponentState(seat=seat))
            if osc_val is not None:
                opp.visible_score = osc_val
                opp.extra_points = osc_extra if osc_extra is not None else 0
            elif osc_extra is not None:
                opp.extra_points = osc_extra
            if olim_val is not None and 5 <= olim_val <= 300:
                opp.point_limit = olim_val
            opp.decision_done = ("决策完成" in st_txt) or ("停牌" in st_txt)
            opp.is_busted = ("爆牌" in st_txt) or (
                opp.visible_score is not None and opp.visible_score > opp.point_limit
            )
            state.opponents[seat] = opp

        # 仅在确认是真实牌桌画面（己方或至少 1 名对手已读出有效点数）且仍有缺失/弱名牌时补扫三家名牌，
        # 彻底杜绝切屏桌面误判帧把「大会/测试」等杂字永久锁死在左/上/右席位名牌上！
        has_real_table = (state.current_score_ocr is not None) or any(
            o.visible_score is not None for o in state.opponents.values()
        )
        if pre_boxes is None and has_real_table and any(
            not self._is_strong_table_seat_name(
                state.opponents[s].name if s in state.opponents else "",
                state,
            )
            for s in ("top", "left", "right")
        ):
            self._read_table_opponent_names(img, state)

        opp_summary = ", ".join(
            f"{s}:{o.visible_score}{f'+{o.extra_points}' if o.extra_points > 0 else ''}/{o.point_limit}"
            for s, o in state.opponents.items()
            if o.visible_score is not None
        )
        hand_str = f" 手牌[{hand_verified_tag}]" if hand_verified_tag else ""
        pen_str = f" 罚×{state.failure_penalty}" if state.failure_penalty > 1 else ""
        ench_map = {"gold": "黄金", "wild": "多彩", "rewind": "回溯", "kingdom": "国王"}
        ench_str = f" 下张:{ench_map[state.next_card_enchantment]}" if state.next_card_enchantment in ench_map else ""
        summary = f"牌桌 R{state.round_num}-T{state.turn_num}{pen_str} | 己方 {state.current_score_ocr}/{state.point_limit}{hand_str}{ench_str} | ¥{state.gold} | 对手[{opp_summary}]"
        return ParseReport(phase="table", summary=summary, raw_texts=raw)

    def _ocr_card_rank_clean(self, cimg: np.ndarray, rbox: List[float]) -> Tuple[Optional[str], str]:
        """直接裁切单张卡左上点数角标，放大 2.5x + 浅卡底留白后跳过 DBNet 直识（~1.5ms/张，专治 1080p/附魔卡漏单字）。"""
        if cimg is None or cimg.size == 0:
            return None, ""
        ch, cw = cimg.shape[:2]
        x1 = max(0, int(cw * rbox[0]))
        y1 = max(0, int(ch * rbox[1]))
        x2 = min(cw, int(cw * rbox[2]))
        y2 = min(ch, int(ch * rbox[3]))
        crop = cimg[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 6:
            return None, ""
        up = cv2.resize(crop, (0, 0), fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        bg_bgr = tuple(int(np.percentile(up[:, :, c], 85)) for c in range(3))
        padded = cv2.copyMakeBorder(up, 12, 12, 14, 14, cv2.BORDER_CONSTANT, value=bg_bgr)
        res, _ = self.ocr(padded, use_det=False, use_cls=False, use_rec=True)
        raw = self._collect_rec_text(res)
        rk = self._clean_rank(raw)
        if rk is None:
            t = re.sub(r"[^A-Z0-9]", "", raw.upper())
            if t in ("10", "1O", "1U", "1C", "1D", "IU", "IC", "IO", "I0", "0", "O", "U"):
                rk = "10"
            elif raw.strip() in ("人", "八"):
                rk = "A"
        if rk is None:
            rk2, raw2 = self._ocr_tab_card_rank_fast(cimg, True, rbox)
            if rk2 is None:
                t2 = re.sub(r"[^A-Z0-9]", "", raw2.upper())
                if t2 in ("10", "1O", "1U", "1C", "1D", "IU", "IC", "IO", "I0", "0", "O", "U"):
                    rk2 = "10"
            return rk2, f"{raw}/{raw2}" if raw2 else raw
        return rk, raw

    def _extract_table_hand_direct(self, img: np.ndarray) -> List[Tuple[str, float, float]]:
        """
        零 DBNet 牌桌底部手牌直切直识（~12ms，专治 1080p 与 7+ 重叠/多彩/回溯手牌漏读）：
          1. 在 center 锚点底部手牌带 [0.29, 0.685, 0.72, 0.855] 提取亮卡面横向包络；
          2. 对多张重叠牌按牌左暗边框局部低谷精确切分单张；
          3. 对每张牌左上点数角标走 _ocr_card_rank_clean 直识并还原 16:9 (rank, cx, y1) 锚点供花色匹配。
        """
        if img is None or img.size == 0:
            return []
        h, w = img.shape[:2]
        roi_169 = [0.290, 0.685, 0.720, 0.855]
        hb = map_169_box_to_image(roi_169, h, w, anchor="center")
        px1 = max(0, int(round(hb[0] * w)))
        py1 = max(0, int(round(hb[1] * h)))
        px2 = min(w, int(round(hb[2] * w)))
        py2 = min(h, int(round(hb[3] * h)))
        if px2 - px1 < 40 or py2 - py1 < 30:
            return []
        band = img[py1:py2, px1:px2]
        bh, bw = band.shape[:2]
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        mid_v = hsv[int(bh * 0.15) : int(bh * 0.85), :, 2]
        active = (mid_v >= 120).mean(axis=0) >= 0.45

        runs: List[Tuple[int, int]] = []
        st: Optional[int] = None
        min_run = max(18, int(bh * 0.30))
        for i, flag in enumerate(active):
            if flag and st is None:
                st = i
            elif not flag and st is not None:
                if i - st >= min_run:
                    runs.append((st, i))
                st = None
        if st is not None and len(active) - st >= min_run:
            runs.append((st, len(active)))

        if not runs:
            return []

        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        cards_x: List[Tuple[int, int]] = []
        for rx1, rx2 in runs:
            rw = rx2 - rx1
            if rw <= int(bh * 0.85):
                cards_x.append((rx1, rx2))
            else:
                sub_g = gray[int(bh * 0.10) : int(bh * 0.88), rx1:rx2].astype(np.float32)
                col_m = sub_g.mean(axis=0)
                k = max(5, int(bh * 0.08) | 1)
                blur = cv2.blur(col_m.reshape(1, -1), (k, 1)).ravel()
                dark_dip = blur - col_m
                min_sp = max(25, int(bh * 0.34))
                cand_xs = np.where(dark_dip >= 12.0)[0]
                order = cand_xs[np.argsort(dark_dip[cand_xs])[::-1]]
                chosen: List[int] = []
                for cx in order:
                    if cx < min_sp or cx > rw - min_sp:
                        continue
                    if all(abs(int(cx) - p) >= min_sp for p in chosen):
                        chosen.append(int(cx))
                chosen.sort()
                pts = [0] + chosen + [rw]
                for a, b in zip(pts[:-1], pts[1:]):
                    if b - a >= int(bh * 0.28):
                        cards_x.append((rx1 + a, rx1 + b))

        entries: List[Tuple[str, float, float]] = []
        rx1_169, ry1_169, rx2_169, ry2_169 = roi_169
        for cx1, cx2 in cards_x[:15]:
            cw = cx2 - cx1
            card_slice = band[:, cx1:cx2]
            right_frac = min(0.88, max(0.45, (bh * 0.44) / float(max(1, cw))))
            rk, _ = self._ocr_card_rank_clean(card_slice, [0.00, 0.03, right_frac, 0.38])
            if not rk:
                continue
            # 估算角标中心 cx（靠牌左 22%）与顶部 y1，对齐 _detect_table_hand_suits
            cx_rel = rx1_169 + ((cx1 + min(cw * 0.24, bh * 0.17)) / float(bw)) * (rx2_169 - rx1_169)
            y1_rel = ry1_169 + 0.08 * (ry2_169 - ry1_169)
            entries.append((rk, cx_rel, y1_rel))
        return entries

    @staticmethod
    def _segment_tab_row_cards(
        img: np.ndarray,
        y1_rel: float,
        y2_rel: float,
    ) -> List[Tuple[int, int, int, int]]:
        """零漂移自动定位 TAB 牌库单花色行内所有牌的像素矩形 (x1, y1, x2, y2)，全比例免疫 16:9 / 1920x952 / 21:9。"""
        h, w = img.shape[:2]
        yb = map_169_box_to_image([0.30, y1_rel, 0.96, y2_rel], h, w, anchor="left")
        py1 = max(0, int(round(yb[1] * h)))
        py2 = min(h, int(round(yb[3] * h)))
        row_h = max(16, py2 - py1)
        est_card_w = max(18, int(round(row_h * 0.72)))
        px_start = int(round(0.355 * w)) if w > h * 16.0 / 9.0 + 6.0 else int(round(0.395 * w))
        px_end = min(w, int(round(0.955 * w)))
        if px_end <= px_start + est_card_w // 2:
            return []
        strip = img[py1 + int(row_h * 0.08) : py2 - int(row_h * 0.08), px_start:px_end]
        if strip.size == 0:
            return []
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        is_card_px = (hsv[:, :, 2] >= 78) | ((hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 40))
        active = is_card_px.mean(axis=0) >= 0.45

        runs: List[Tuple[int, int]] = []
        st: Optional[int] = None
        min_w = max(14, int(est_card_w * 0.55))
        for i, flag in enumerate(active):
            if flag and st is None:
                st = i
            elif not flag and st is not None:
                if i - st >= min_w:
                    runs.append((px_start + st, px_start + i))
                st = None
        if st is not None and len(active) - st >= min_w:
            runs.append((px_start + st, px_start + len(active)))

        cards_px: List[Tuple[int, int, int, int]] = []
        for rx1, rx2 in runs:
            rw = rx2 - rx1
            if rw <= int(est_card_w * 1.45):
                cards_px.append((rx1, py1, rx2, py2))
            else:
                n_cards = max(1, int(round(rw / (est_card_w * 1.08))))
                step = rw / float(n_cards)
                for k in range(n_cards):
                    cards_px.append(
                        (int(round(rx1 + k * step)), py1, int(round(rx1 + (k + 1) * step)), py2)
                    )
        return cards_px[:20]

    def _is_strong_table_seat_name(self, name: str, state: GameState) -> bool:
        """判断席位名牌是否已可靠锁定：含 #数字 真实后缀，或已匹配某条侦察记录。"""
        nm = (name or "").strip()
        if not nm:
            return False
        if re.search(r"#\d{3,6}\b", nm):
            return True
        norm_nm = self._norm_player_name(nm)
        if norm_nm and state.scouted_opponents:
            for sk, sc in state.scouted_opponents.items():
                sc_norm = self._norm_player_name(sc.name) or sk
                if sc_norm and (norm_nm == sc_norm or norm_nm in sc_norm or sc_norm in norm_nm):
                    return True
        return False

    def _read_table_opponent_names(self, img: np.ndarray, state: GameState) -> None:
        """单次轻量拼图 OCR 读取牌桌左/上/右三席对手名牌，支持对缺失或无 #数字 的弱名牌自动纠偏覆盖。"""
        if img is None or img.size == 0:
            return
        name_rois = {
            "top": [0.545, 0.038, 0.720, 0.095],
            "left": [0.025, 0.538, 0.210, 0.605],
            "right": [0.800, 0.538, 0.985, 0.605],
        }
        missing = [
            (seat, box, 420, "center")
            for seat, box in name_rois.items()
            if not self._is_strong_table_seat_name(
                state.opponents[seat].name if seat in state.opponents else "",
                state,
            )
        ]
        if not missing:
            return
        try:
            batched = self._ocr_regions_batched(img, missing)
        except Exception:
            return
        for seat, _, _, _ in missing:
            bs = batched.get(seat) or []
            cand_texts: List[str] = []
            for b in sorted(bs, key=lambda bb: (bb.y1, bb.x1)):
                t = b.text.strip()
                if not t or re.fullmatch(r"[AaIi0-9\W_]{1,2}", t):
                    continue
                cand_texts.append(t)
            raw_nm = " ".join(cand_texts).strip()
            raw_nm = re.sub(r"(#\d{3,8}).*$", r"\1", raw_nm.replace("＃", "#")).strip()
            raw_nm = re.sub(r"^A(?=[\u4e00-\u9fff])", "", raw_nm).strip()
            if raw_nm and self._is_valid_scout_player_name(raw_nm):
                opp = state.opponents.get(seat, OpponentState(seat=seat))
                old_nm = (opp.name or "").strip()
                # 空名直接写；若旧名为无 #数字 的弱名牌（如切屏残字「大会」），读到 #数字 或更长有效名立刻覆写纠偏！
                if (
                    not old_nm
                    or re.search(r"#\d{3,6}\b", raw_nm)
                    or len(raw_nm) > len(old_nm)
                ):
                    opp.name = raw_nm
                    state.opponents[seat] = opp

    def _parse_initial_deal(
        self,
        img: np.ndarray,
        state: GameState,
        pre_boxes: Optional[List[OcrBox]] = None,
    ) -> ParseReport:
        """
        首回合开局 10 张初始牌摊牌展示直读（免按 TAB）：
        底部展示区 8 后排 + 2 前排共 10 张超大高对比卡面，单次 ~30ms OCR 即可读全 10/10 点数 + 未遮挡花色。
        """
        roi_box = [0.32, 0.63, 0.68, 0.85]
        boxes = (
            pre_boxes
            if pre_boxes is not None
            else self._ocr_region_as_global_boxes(img, roi_box, max_w=1000, anchor="center")
        )
        raw: Dict[str, str] = {}
        cards: List[Card] = []
        exact_suits = 0

        # 按行（后排 y~0.65 / 前排 y~0.69）与横坐标排序，并去重重叠框
        cand = [
            b
            for b in boxes
            if (0.32 <= b.cx <= 0.68 and 0.63 <= b.y1 <= 0.78 and b.score >= 0.45 and not re.search(r"[\u4e00-\u9fff]", b.text))
        ]
        cand.sort(key=lambda b: (0 if b.y1 < 0.675 else 1, b.cx))

        deduped: List[OcrBox] = []
        for b in cand:
            if deduped and abs(b.cx - deduped[-1].cx) < 0.018 and abs(b.y1 - deduped[-1].y1) < 0.025:
                if b.score > deduped[-1].score:
                    deduped[-1] = b
            else:
                deduped.append(b)

        for b in deduped:
            txt_clean = re.sub(r"[^A-Za-z0-9]", "", b.text.upper())
            # 牌左边框偶发粘连字母如 "IK" -> "K"、"IQ" -> "Q"
            if len(txt_clean) == 2 and txt_clean[0] in ("I", "L", "1") and txt_clean[1] in ("A", "J", "Q", "K"):
                txt_clean = txt_clean[1]
            rk = self._clean_rank(txt_clean)
            if not rk:
                continue

            suit: Optional[Suit] = None
            if pre_boxes is None and img is not None and img.size > 0:
                sbox = [
                    max(0.0, b.cx - 0.015),
                    min(0.98, b.y2 + 0.002),
                    min(1.0, b.cx + 0.015),
                    min(1.0, b.y2 + 0.056),
                ]
                spatch = self._crop(img, sbox, anchor="center")
                suit, _, _ = self._classify_hand_suit_patch(spatch, min_score=0.50, min_margin=0.05)
                if suit is not None:
                    exact_suits += 1
                else:
                    # 前排 2 张牌可能遮挡后排对应 2 张卡的花色角标：按点数墨迹红/黑保底分色
                    rpatch = self._crop(img, [b.x1, b.y1, b.x2, b.y2], anchor="center")
                    if rpatch.size > 0:
                        rhsv = cv2.cvtColor(rpatch, cv2.COLOR_BGR2HSV)
                        red_px = float(
                            (
                                ((rhsv[:, :, 0] <= 12) | (rhsv[:, :, 0] >= 158))
                                & (rhsv[:, :, 1] >= 70)
                                & (rhsv[:, :, 2] >= 80)
                            ).mean()
                        )
                        suit = Suit.HEARTS if red_px >= 0.05 else Suit.SPADES
            cards.append(Card(rank=rk, suit=suit or Suit.SPADES))

        raw["initial_deal_cards"] = " ".join(c.short_str() for c in cards)
        if 8 <= len(cards) <= 12:
            state.round_num = 1
            state.remaining_deck = cards
            state.deck_count_ocr = len(cards)
            state.deck_read_incomplete = len(cards) < 10
            state.hand = []
            state.discarded = []
            state.current_score_ocr = None
            setattr(state, "_hand_from_table", True)
            setattr(state, "_inferred_drawn_ranks", [])
            if pre_boxes is None:
                self._read_table_opponent_names(img, state)
            summary = (
                f"R1开局发牌直读 {len(cards)}/10张（免按TAB · 精确花色{exact_suits}张）："
                f"{' '.join(c.short_str() for c in cards)}"
            )
        else:
            summary = f"开局摊牌过渡帧（识别到{len(cards)}张，等待翻牌完毕）"
        return ParseReport(phase="initial_deal", summary=summary, raw_texts=raw)

    @staticmethod
    def _merge_blessings_monotonic(
        existing_ids: List[str],
        existing_names: List[str],
        new_ids: List[str],
        new_names: List[str],
    ) -> Tuple[List[str], List[str]]:
        """
        同局内祝福单调保序并集合并：
          - 游戏内已获得的祝福不会减少，防止 5+ 祝福滚动条滚出视野或切页空帧覆写清空。
          - 已知祝福按 id 去重，未知祝福按名称去重，保留首次出现顺序。
        """
        merged_ids = list(existing_ids)
        merged_names = list(existing_names)
        seen_ids = set(merged_ids)
        seen_names = set(merged_names)

        for bid in new_ids:
            if bid and bid not in seen_ids:
                merged_ids.append(bid)
                seen_ids.add(bid)

        for bname in new_names:
            if bname and bname not in seen_names:
                merged_names.append(bname)
                seen_names.add(bname)

        return merged_ids, merged_names

    def _is_regular_blessing_id(self, bid: str) -> bool:
        entry = self.db.by_id.get(bid) if hasattr(self.db, "by_id") else None
        if entry is None:
            return True
        return entry.get("occupies_slot", True) is not False

    def _reconcile_opponent_blessings(
        self,
        existing_ids: List[str],
        existing_names: List[str],
        found_ids: List[str],
        found_names: List[str],
        pending_sig: Optional[Tuple[str, ...]] = None,
    ) -> Tuple[List[str], List[str], Optional[Tuple[str, ...]]]:
        """
        对手 TAB 祝福页纠错覆盖算法（解决误识别后停留重扫无法覆盖的问题，同时保护 5+ 滚动额外祝福）：
          - 同一玩家常规祝福上限为 4；若旧列表混入误识别：
            1) 本次扫到常规数 >= 旧常规数 且总条数 >= 旧常规数，或本次扫齐 4 个常规祝福，或旧常规数非法 (>4)
               -> 立刻以本次扫描权威覆盖常规祝福（若旧列表有已扫到的额外祝福且本次未滚到，予以保留）；
            2) 本次扫到条数少于旧列表（例如旧列表误多识了 1 个假祝福）-> 第 1 帧先记候选 pending_sig，
               停留/重扫连续 2 帧读到完全一致的 found_ids 时立刻全量权威覆盖，清掉错误项！
        """
        if not found_ids and not found_names:
            return list(existing_ids), list(existing_names), pending_sig

        cur_sig: Tuple[str, ...] = tuple(found_ids) if found_ids else tuple(found_names)

        # 建立 id -> name 映射，确保最终 ids 与 names 对齐
        name_map: Dict[str, str] = {}
        for bid, bname in zip(existing_ids, existing_names):
            if bid:
                name_map[bid] = bname
        for bid, bname in zip(found_ids, found_names):
            if bid:
                name_map[bid] = bname

        old_reg_ids = [bid for bid in existing_ids if self._is_regular_blessing_id(bid)]
        old_extra_ids = [bid for bid in existing_ids if not self._is_regular_blessing_id(bid)]
        new_reg_ids = [bid for bid in found_ids if self._is_regular_blessing_id(bid)]
        new_extra_ids = [bid for bid in found_ids if not self._is_regular_blessing_id(bid)]

        def _build_replaced(keep_unseen_extras: bool) -> Tuple[List[str], List[str]]:
            out_ids: List[str] = list(found_ids)
            out_names: List[str] = list(found_names)
            seen_i = set(out_ids)
            seen_n = set(out_names)
            if keep_unseen_extras and old_extra_ids:
                for ex_id in old_extra_ids:
                    if ex_id not in seen_i:
                        out_ids.append(ex_id)
                        seen_i.add(ex_id)
                        ex_name = name_map.get(ex_id)
                        if not ex_name:
                            ent = self.db.by_id.get(ex_id) if hasattr(self.db, "by_id") else None
                            ex_name = str(ent["name"]) if ent else ex_id
                        if ex_name not in seen_n:
                            out_names.append(ex_name)
                            seen_n.add(ex_name)
            return out_ids, out_names

        # 情况 1：旧列表为空，直接写入
        if not existing_ids and not existing_names:
            return list(found_ids), list(found_names), None

        # 情况 2：内容已经完全一致，清掉 pending
        if cur_sig == (tuple(existing_ids) if existing_ids else tuple(existing_names)):
            return list(existing_ids), list(existing_names), None

        # 情况 3：权威覆盖触发条件（1 帧秒纠错）
        #   a) 旧列表常规祝福数非法 (>4) 且本次常规数合法 (1..4)
        #   b) 本次完整读齐 4 个常规祝福（一屏全可见）
        #   c) 本次读到的常规祝福数 >= 旧常规祝福数 且总条数 >= 旧常规祝福数（如 3 个里有 1 个以前认错，现在 3 个全认对）
        immediate_replace = (
            (len(old_reg_ids) > 4 and 1 <= len(new_reg_ids) <= 4)
            or (len(new_reg_ids) >= 4)
            or (
                len(found_ids) > 0
                and len(new_reg_ids) >= len(old_reg_ids)
                and len(found_ids) >= len(old_reg_ids)
            )
        )
        if immediate_replace:
            # 若本次读到了 4 个常规祝福（可能把 5+ 滚动条里的额外祝福滚出屏幕），保留已扫过的额外祝福；
            # 若旧列表里多出的错误项本身是额外祝福且连续 2 帧未再出现，会在下面的确认分支被彻底清掉。
            keep_extras = bool(old_extra_ids) and (len(new_reg_ids) >= 4) and (cur_sig != pending_sig)
            out_ids, out_names = _build_replaced(keep_unseen_extras=keep_extras)
            next_pending = cur_sig if keep_extras else None
            return out_ids, out_names, next_pending

        # 情况 4：连续 2 帧稳定一致确认（用户停留或再次重扫对方祝福页，稳定读出更少但正确的祝福集，清掉多余误识别）
        if pending_sig is not None and cur_sig == pending_sig:
            # 确认旧列表中多出来的就是误识别，直接全量覆盖为稳定扫描结果
            return list(found_ids), list(found_names), None

        # 情况 5：首帧条数偏少（可能是快速切换不同对手祝福页的过渡残影）
        # -> 若单调合并会导致常规祝福数 > 4（串页污染），则暂保旧列表不变，仅记 pending_sig 等待复核帧确认！
        merged_ids, merged_names = self._merge_blessings_monotonic(
            existing_ids, existing_names, found_ids, found_names
        )
        merged_reg_cnt = sum(1 for bid in merged_ids if self._is_regular_blessing_id(bid))
        if merged_reg_cnt > 4 and len(old_reg_ids) <= 4:
            return list(existing_ids), list(existing_names), cur_sig
        return merged_ids, merged_names, cur_sig

    def _infer_bought_blessing_from_shop(
        self,
        prev_round: int,
        new_round: int,
        prev_gold: Optional[int],
        new_gold: Optional[int],
        prev_bc: Optional[int],
        new_bc: Optional[int],
        prev_items: List[ShopItem],
        cur_items: List[ShopItem],
        state: GameState,
    ) -> Optional[Tuple[str, str]]:
        """
        严格低误报商店购入祝福推断（支持常规祝福 + 满4槽后的额外祝福，并兼容金币数字滚动动画晚 ~0.3s 的实机帧）：
          - 常规祝福：同轮内 blessing_count_ocr 精确 +1、上一帧恰有 1 个常规祝福消失且至少 1 个其他槽位不变，
            且 (1 <= gold_spent <= 12) 或 (gold_spent == 0，实机常见：卡片先消失/槽位先+1/其余常规从¥3涨回¥6，金币滚动稍晚扣完)。
          - 额外祝福（命结/裁军/消费主义/孤注一掷，不占槽）：同轮内 blessing_count_ocr 不变、上一帧恰有 1 个额外祝福消失、
            至少 1 个其他槽位不变（gold_spent == 0 时要求至少 2 个其他槽位不变且前一帧该额外祝福有合法标价 6/10，防止误把刷新当购买）。
        """
        if new_round != prev_round or not prev_items or not cur_items:
            return None
        if prev_bc is None or new_bc is None:
            return None
        if prev_gold is None or new_gold is None:
            return None
        gold_spent = prev_gold - new_gold
        is_regular_buy = (new_bc == prev_bc + 1) and (0 <= gold_spent <= 12)
        is_extra_buy = (new_bc == prev_bc) and (gold_spent in (0, 6, 10))
        if not (is_regular_buy or is_extra_buy):
            return None

        def _match_shop_blessing(it: ShopItem) -> Optional[Dict[str, object]]:
            title = (it.title or "").strip()
            if not title or any(k in title for k in ("牌包", "卡包", "变化")):
                return None
            return self.db.match_name(title) or self.db.match_by_description(f"{title} {it.description or ''}")

        cur_by_slot: Dict[int, Tuple[ShopItem, Optional[str]]] = {}
        for it in cur_items:
            m = _match_shop_blessing(it)
            cur_by_slot[it.slot_index] = (it, str(m["id"]) if m else None)

        missing_blessings: List[Tuple[str, str, Optional[int]]] = []
        other_unchanged = 0
        for pit in prev_items:
            pm = _match_shop_blessing(pit)
            pid = str(pm["id"]) if pm else None
            cur_entry = cur_by_slot.get(pit.slot_index)
            if cur_entry is None:
                if pm is not None:
                    occ = pm.get("occupies_slot", True) is not False
                    if (is_regular_buy and occ) or (is_extra_buy and (not occ)):
                        missing_blessings.append((str(pm["id"]), str(pm["name"]), pit.price))
            else:
                cit, cid = cur_entry
                if (pid and cid == pid) or (cit.title.strip() == pit.title.strip()):
                    other_unchanged += 1

        if len(missing_blessings) != 1 or other_unchanged < 1:
            return None

        bid, bname, prev_price = missing_blessings[0]
        if is_extra_buy and gold_spent == 0:
            # 额外祝福无 bc+1 信号，金币尚未滚动扣减时要求至少 2 个其他槽位保持原样且前一帧标价为合法 6/10
            if other_unchanged < 2 or prev_price not in (6, 10):
                return None

        state.blessing_ids, state.blessing_names = self._merge_blessings_monotonic(
            state.blessing_ids,
            state.blessing_names,
            [bid],
            [bname],
        )
        return bid, bname

    def _parse_shop(self, img: np.ndarray, state: GameState, pre_boxes: Optional[List[OcrBox]] = None) -> ParseReport:
        cfg = self.roi["shop_phase"]
        raw: Dict[str, str] = {}
        items: List[ShopItem] = []

        # 快照上一帧商店状态，供本帧严格推断“唯一消失的已购祝福”
        prev_round = state.round_num
        prev_gold = state.gold
        prev_bc = state.blessing_count_ocr
        prev_items = list(state.shop_items)

        # 进入巫术商店代表上一轮出牌已结束：回收手牌并清空上一轮牌桌/Opponent 瞬时分数
        self._reset_round_table_state(state)

        gold_roi = cfg.get("hud_gold", [0.852, 0.014, 0.946, 0.064])
        refresh_roi = cfg.get("btn_refresh", [0.730, 0.115, 0.845, 0.168])
        top_left_roi = cfg.get("top_left_bar", [0.100, 0.010, 0.355, 0.072])
        top_right_roi = cfg.get("top_right_hud", [0.725, 0.010, 0.960, 0.172])
        bottom_left_roi = cfg.get("hud_bottom_left", [0.005, 0.718, 0.520, 0.922])

        if pre_boxes is not None:
            boxes = pre_boxes
            tl_boxes = pre_boxes
            tr_boxes = pre_boxes
            bl_boxes = pre_boxes
        else:
            # Single-pass batched OCR: 全部 5 张商店卡片 + bottom-left HUD + top-right refresh + top-left round in ONE call!
            batched = self._ocr_regions_batched(
                img,
                [
                    ("cards", [0.155, 0.270, 0.980, 0.720], 1080, "center"),
                    ("bottom_left", bottom_left_roi, 720, "bottom_left"),
                    ("top_right", top_right_roi, 480, "top_right"),
                    ("top_left", top_left_roi, 420, "top_left"),
                ],
            )
            boxes = batched["cards"]
            tl_boxes = batched["top_left"]
            tr_boxes = batched["top_right"]
            bl_boxes = batched["bottom_left"]

        r_txt = self._join_in_box(tl_boxes, top_left_roi)
        if not r_txt and pre_boxes is None:
            r_txt = " ".join(b.text for b in tl_boxes)
        m_round = re.search(r"(\d+)\D{0,2}轮", r_txt)
        if m_round:
            state.round_num = int(m_round.group(1))

        gold_txt = self._join_in_box(tr_boxes, gold_roi)
        gold_val = self._clean_score_int(gold_txt, max_val=9999)
        if gold_val is None and pre_boxes is None:
            gold_txt = self._ocr_bright_digit_fast(img, [0.862, 0.018, 0.946, 0.058], anchor="top_right")
            gold_val = self._clean_score_int(gold_txt, max_val=9999)
        if gold_val is not None:
            state.gold = gold_val

        ref_txt = self._join_in_box(tr_boxes, refresh_roi)
        ref_cost = self._parse_refresh_cost_text(ref_txt)
        if ref_cost is not None:
            state.shop_refresh_cost = ref_cost

        use_five_slots = self._should_use_five_shop_slots(boxes, cfg, img, pre_boxes, state)
        active_slots = (cfg.get("slots_5") if use_five_slots else cfg.get("slots")) or []
        for slot in active_slots:
            idx = int(slot["slot_index"])
            cx1, _, cx2, _ = slot["card_box"]

            # Hover-resilient text extraction: collect all boxes in the card's title+desc column
            # (covers both resting cards y~0.50..0.64 and mouse-hovered lifted cards y~0.46..0.61)
            col_boxes = self._texts_in_box(boxes, [cx1 - 0.006, 0.455, cx2 + 0.006, 0.655])
            cleaned_boxes: List[OcrBox] = []
            for b in col_boxes:
                t = re.sub(r"\s+[A-Za-z]{2,4}$", "", b.text).strip()
                # Skip stray badge/icon artifacts like "HC", "OHO", "AI", "口", "6"
                if not t or re.fullmatch(r"[A-Za-z0-9\W_]{1,4}", t) or t in ("口", "日", "目"):
                    continue
                cleaned_boxes.append(
                    OcrBox(text=t, score=b.score, x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2)
                )

            cleaned_boxes.sort(key=lambda b: (b.y1, b.x1))
            title = ""
            desc = ""
            if cleaned_boxes:
                top_y = cleaned_boxes[0].y1
                title_parts = [b.text for b in cleaned_boxes if abs(b.y1 - top_y) <= 0.022]
                desc_parts = [b.text for b in cleaned_boxes if abs(b.y1 - top_y) > 0.022]
                title = " ".join(title_parts).strip()
                desc = " ".join(desc_parts).strip()

            full_slot_text = f"{title} {desc}".strip()
            # If title looks clipped/shifted (description spilled into title line), recover via DB
            if title and (
                len(title) > 8
                or any(p in title for p in ("，", "。", "：", ",", "+"))
                or title.startswith(("若", "每", "抽牌", "结算", "首次", "将你", "赋予", "随机", "时", "牌时", "次获得"))
            ):
                recovered = self.db.match_by_description(full_slot_text)
                if recovered:
                    desc = full_slot_text
                    title = recovered["name"]
                else:
                    sig = self.db.match_desc_signature(full_slot_text)
                    if sig:
                        desc = full_slot_text
                        title = sig["title"]

            top_box = [cx1, 0.270, cx2, 0.350]
            card_top = self._join_in_box(boxes, top_box)
            if "50%" in card_top:
                disc = 50
            elif "40%" in card_top:
                disc = 40
            else:
                disc = 0

            # 价格优先读取槽位 price 区域（y 微扩以兼容鼠标悬停卡片整体抬升）
            px1, py1, px2, py2 = slot["price"]
            price_txt = self._join_in_box(boxes, [px1 - 0.015, py1 - 0.045, px2 + 0.015, py2 + 0.015])
            price_val = self._parse_shop_price_text(price_txt, discount_pct=disc)
            if price_val is None and pre_boxes is None:
                wide_price_txt = self._join_in_box(boxes, [cx1, 0.640, cx2, 0.720])
                if wide_price_txt:
                    price_txt = f"{price_txt} {wide_price_txt}".strip()
                    price_val = self._parse_shop_price_text(wide_price_txt, discount_pct=disc)
            if title and pre_boxes is None and (price_val is None or price_val > 15):
                dark_fast = self._ocr_dark_digit_fast(img, slot["price"], anchor="center")
                if not dark_fast:
                    lifted_box = [px1, max(0.0, py1 - 0.036), px2, max(0.0, py2 - 0.020)]
                    dark_fast = self._ocr_dark_digit_fast(img, lifted_box, anchor="center")
                if dark_fast:
                    dark_val = self._parse_shop_price_text(dark_fast, discount_pct=disc)
                    if dark_val is not None and (price_val is None or dark_val <= 15):
                        price_txt = f"{price_txt} [D:{dark_fast}]".strip()
                        price_val = dark_val
            if title and price_val is None and pre_boxes is None:
                price_fast = self._ocr_bright_digit_fast(img, slot["price"], anchor="center")
                if price_fast:
                    price_txt = f"{price_txt} [{price_fast}]".strip()
                    price_val = self._parse_shop_price_text(price_fast, discount_pct=disc)
            price_val, disc = self._sanitize_shop_slot_price(price_val, disc)
            raw[f"slot_{idx}"] = f"{title} | {desc} | price={price_txt} | top={card_top}"
            if title:
                items.append(
                    ShopItem(
                        slot_index=idx,
                        title=title.strip(),
                        description=desc.strip(),
                        price=price_val,
                        discount_pct=disc,
                        is_locked="已锁定" in card_top,
                    )
                )
                self._maybe_record_blessing(title.strip(), desc.strip())

        state.shop_items = items

        # Parse bottom-left shop resource HUD from the same single-pass batched OCR result
        lim_txt = self._join_in_box(bl_boxes, cfg["hud_limit"])
        lim_v = self._first_int(lim_txt)
        if lim_v is not None and 5 <= lim_v <= 300:
            state.point_limit = lim_v

        ex_txt = self._join_in_box(bl_boxes, cfg["hud_extra_points"])
        ex_v = self._parse_extra_points_text(ex_txt)
        if ex_v is None and pre_boxes is None:
            ex_fast = self._ocr_bright_digit_fast(img, [0.080, 0.768, 0.145, 0.806], anchor="bottom_left")
            ex_v = self._parse_extra_points_text(ex_fast)
            if ex_fast:
                ex_txt = f"{ex_txt} [{ex_fast}]".strip()
        if ex_v is not None:
            state.extra_points = ex_v

        hp_txt = self._join_in_box(bl_boxes, cfg["hud_hp_carrot"])
        m_hp = re.search(r"(\d+)\s*/\s*(\d+)", hp_txt)
        if m_hp:
            state.hp_carrot = int(m_hp.group(1))
            state.hp_max = int(m_hp.group(2))

        bc_txt = self._join_in_box(bl_boxes, cfg["hud_blessings_count"])
        bc_norm = bc_txt.replace("O", "0").replace("o", "0").replace("D", "0")
        m_bc = re.search(r"(\d+)\s*/\s*(\d+)", bc_norm)
        new_bc: Optional[int] = None
        if m_bc:
            new_bc = int(m_bc.group(1))
            state.blessing_count_ocr = new_bc
            state.blessing_count_max = int(m_bc.group(2))

        dk_txt = self._join_in_box(bl_boxes, cfg["hud_deck_count"])
        dk_v = self._first_int(dk_txt.replace("牌库", ""))
        if dk_v is not None and 0 <= dk_v <= 200:
            state.deck_count_ocr = dk_v

        inferred_bought = self._infer_bought_blessing_from_shop(
            prev_round=prev_round,
            new_round=state.round_num,
            prev_gold=prev_gold,
            new_gold=gold_val,
            prev_bc=prev_bc,
            new_bc=new_bc,
            prev_items=prev_items,
            cur_items=items,
            state=state,
        )
        if inferred_bought is not None:
            raw["inferred_bought_blessing"] = f"{inferred_bought[1]}({inferred_bought[0]})"

        raw["hud"] = (
            f"round={r_txt} | gold={gold_txt} | refresh={ref_txt} | "
            f"limit={lim_txt} | extra={ex_txt} | hp={hp_txt} | bless={bc_txt} | deck={dk_txt}"
        )
        titles = " / ".join(it.title for it in items)
        ref_str = f" · 刷新¥{state.shop_refresh_cost}" if state.shop_refresh_cost is not None else ""
        bought_str = f" · 已购【{inferred_bought[1]}】" if inferred_bought is not None else ""
        return ParseReport(
            phase="shop",
            summary=f"巫术商店 R{state.round_num} ¥{state.gold}{ref_str}{bought_str} ({len(items)}项): {titles}",
            raw_texts=raw,
            harvest_hints={"shop_slot_count": 5 if use_five_slots else 3},
        )

    @staticmethod
    def _should_use_five_shop_slots(
        boxes: List[OcrBox],
        cfg: Dict[str, Any],
        img: Optional[np.ndarray],
        pre_boxes: Optional[List[OcrBox]],
        state: GameState,
    ) -> bool:
        """智能判定当前商店是否使用 5 槽坐标（R1 3 槽 / R2+ 5 槽自适应）。

        1. 若 ``cfg["slots_5"]`` 不存在 -> False；
        2. OCR 框中左外槽/右外槽出现有效中文/词条文本 -> 立即 True；
        3. 否则仅在实拍图（``pre_boxes is None``）且 R2+ 时校验外槽亮白卡体 + 槽间暗缝对比；
        4. 其余情况（含 R1 与全部合成 pre_boxes 三槽测试）返回 False，保持 slot_index 0..2。
        """
        slots_5 = cfg.get("slots_5") or []
        if not slots_5:
            return False

        def _is_valid_slot_text(raw_text: str) -> bool:
            t = re.sub(r"\s+", "", str(raw_text or "")).strip()
            if not t:
                return False
            has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in t)
            if len(t) <= 4:
                if (not has_cjk) or t in ("口", "日", "目"):
                    return False
            if not has_cjk and re.fullmatch(r"[A-Za-z0-9\W_]+", t):
                return False
            return True

        for b in boxes or []:
            if not _is_valid_slot_text(getattr(b, "text", "")):
                continue
            cx = float(getattr(b, "cx", -1.0))
            cy = float(getattr(b, "cy", -1.0))
            if not (0.455 <= cy <= 0.655):
                continue
            if (0.160 <= cx <= 0.322) or (0.816 <= cx <= 0.978):
                return True

        if pre_boxes is not None or img is None or getattr(state, "round_num", 1) < 2:
            return False
        try:
            arr = img
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
            h, w = gray.shape[:2]
            if h <= 0 or w <= 0:
                return False

            def _gray_mean(box: List[float]) -> float:
                mb = map_169_box_to_image([float(v) for v in box], h, w, anchor="center")
                x1 = max(0, min(w - 1, int(round(mb[0] * w))))
                y1 = max(0, min(h - 1, int(round(mb[1] * h))))
                x2 = max(x1 + 1, min(w, int(round(mb[2] * w))))
                y2 = max(y1 + 1, min(h, int(round(mb[3] * h))))
                return float(gray[y1:y2, x1:x2].mean())

            s0 = slots_5[0]
            s4 = slots_5[-1]
            lx1, _, lx2, _ = s0["card_box"]
            rx1, _, rx2, _ = s4["card_box"]
            bright_left = _gray_mean([float(lx1), 0.500, float(lx2), 0.700])
            bright_right = _gray_mean([float(rx1), 0.500, float(rx2), 0.700])
            bright_mean = 0.5 * (bright_left + bright_right)
            dark_means = [
                _gray_mean([float(lx1), 0.270, float(rx2), 0.300]),
                _gray_mean([0.318, 0.400, 0.330, 0.710]),
                _gray_mean([0.809, 0.400, 0.821, 0.710]),
            ]
            dark_mean = sum(dark_means) / float(len(dark_means))
            return bool(bright_mean >= 170.0 and dark_mean < 125.0)
        except Exception:
            return False

    def _extract_left_info_values(self, boxes: List[OcrBox]) -> Tuple[Dict[str, Optional[int]], Dict[str, str]]:
        lcfg = self.roi["tab_panel"]["left_info"]
        raw: Dict[str, str] = {}
        vals: Dict[str, Optional[int]] = {
            "hp_carrot": None,
            "hp_max": None,
            "gold": None,
            "current_score": None,
            "point_limit": None,
            "extra_points": None,
        }

        hp_txt = self._join_in_box(boxes, lcfg["hp_carrot"])
        raw["hp"] = hp_txt
        m_hp = re.search(r"(\d+)\s*/\s*(\d+)", hp_txt)
        if m_hp:
            vals["hp_carrot"] = int(m_hp.group(1))
            vals["hp_max"] = int(m_hp.group(2))

        gold_txt = self._join_in_box(boxes, lcfg["gold"])
        raw["gold"] = gold_txt
        vals["gold"] = self._first_int(gold_txt)

        sl_txt = self._join_in_box(boxes, lcfg["score_and_limit"])
        raw["score_limit"] = sl_txt
        nums = [int(x) for x in re.findall(r"\d+", sl_txt)]
        if len(nums) >= 2:
            vals["current_score"] = nums[0]
            vals["point_limit"] = nums[1]
        elif len(nums) == 1:
            vals["current_score"] = nums[0]

        ex_txt = self._join_in_box(boxes, lcfg["extra_points"])
        raw["extra"] = ex_txt
        vals["extra_points"] = self._first_int(ex_txt)
        return vals, raw

    def _parse_tab_left_info(self, boxes: List[OcrBox], state: GameState) -> Dict[str, str]:
        vals, raw = self._extract_left_info_values(boxes)
        if vals["hp_carrot"] is not None and vals["hp_max"] is not None:
            state.hp_carrot = vals["hp_carrot"]
            state.hp_max = vals["hp_max"]
        if vals["gold"] is not None:
            state.gold = vals["gold"]
        if vals["current_score"] is not None:
            state.current_score_ocr = vals["current_score"]
        if vals["point_limit"] is not None:
            state.point_limit = vals["point_limit"]
        if vals["extra_points"] is not None:
            state.extra_points = vals["extra_points"]
        return raw

    def _extract_blessings_from_boxes(self, boxes: List[OcrBox]) -> Tuple[List[str], List[str], str]:
        bcfg = self.roi["tab_panel"]["blessings_view"]
        area = bcfg["list_text_area"]
        # 宽屏左锚点下祝福标题起始于 x~0.29，适当放宽左边界且保持 16:9 完全兼容
        wide_area = [min(0.285, float(area[0])), float(area[1]), max(0.955, float(area[2])), float(area[3])]
        items = self._texts_in_box(boxes, wide_area)
        # 过滤偶发自污染浮窗文本（如 "停牌·爆100%" / "复生：安全" / "猜:容器扩张?"）
        hud_noise = ("停牌", "抽牌", "爆100%", "复生：", "下张：", "猜:", "LOBBY")
        items = [b for b in items if not any(tok in b.text for tok in hud_noise)]
        raw_text = " | ".join(b.text for b in items)

        found_ids: List[str] = []
        found_names: List[str] = []

        for idx, b in enumerate(items):
            txt = b.text.strip()
            clean = txt.replace("“", "").replace("”", "").replace('"', "").strip()
            if not clean:
                continue
            has_quotes = ("“" in txt and "”" in txt) or ("\"" in txt)
            has_sentence_punct = any(p in clean for p in "，。；：、,.!！?？<>≥≤+")
            # 只有标题行（带引号，或短词且不含长句标点）才允许按祝福名匹配，防止描述正文里出现“壮大/复生/分支”等词导致误判！
            is_title_candidate = has_quotes or (len(clean) <= 8 and not has_sentence_punct)

            if is_title_candidate:
                matched = self.db.match_name(clean)
                if matched and matched["id"] not in found_ids:
                    found_ids.append(matched["id"])
                    found_names.append(matched["name"])
                elif has_quotes and clean not in found_names:
                    found_names.append(clean)
                    desc = items[idx + 1].text if idx + 1 < len(items) else ""
                    self._maybe_record_blessing(clean, desc)
            else:
                # 兜底：长描述行只走精确词条特征句反查，避免标题漏读，绝不按普通子串乱匹配
                by_desc = self.db.match_by_description(txt)
                if by_desc and by_desc["id"] not in found_ids:
                    found_ids.append(by_desc["id"])
                    found_names.append(by_desc["name"])

        return found_ids, found_names, raw_text

    def _scout_opponent_tab(
        self,
        img: np.ndarray,
        tab_type: str,
        inspected_name: str,
        left_boxes: List[OcrBox],
        state: GameState,
        pre_boxes: Optional[List[OcrBox]] = None,
    ) -> ParseReport:
        """
        非破坏性侦察对手面板：只读写 state.scouted_opponents[key]，
        绝不触碰己方 hand / remaining_deck / blessing_ids / gold / hp / point_limit！
        """
        key = self._norm_player_name(inspected_name)
        if not self._is_valid_scout_player_name(inspected_name) or not key:
            return ParseReport(
                phase="tab_unverified",
                summary=f"侦察昵称疑似悬浮窗 UI 文本（已拦截）：{inspected_name[:24]}",
                raw_texts={"inspected_player": inspected_name, "scout_key": key},
            )
        scout = state.scouted_opponents.get(key)
        if scout is None:
            # 若 OCR 少认 1 字但 #数字 尾号完全相同（如 玩家#1001 vs 玩家甲#1001），复用同一 OpponentScout 防分裂
            m_tag = re.search(r"#(\d{4,6})\b", key)
            if m_tag:
                tag_suffix = "#" + m_tag.group(1)
                for ex_key, ex_sc in state.scouted_opponents.items():
                    if ex_key.endswith(tag_suffix):
                        key = ex_key
                        scout = ex_sc
                        break
        if scout is None:
            scout = OpponentScout(name=inspected_name)
            state.scouted_opponents[key] = scout
        else:
            if len(inspected_name.strip()) >= len((scout.name or "").strip()):
                scout.name = inspected_name
        scout.last_tab = tab_type

        vals, raw = self._extract_left_info_values(left_boxes)
        raw["inspected_player"] = inspected_name
        raw["scout_key"] = key
        if vals["hp_carrot"] is not None and vals["hp_max"] is not None:
            scout.hp_carrot = vals["hp_carrot"]
            scout.hp_max = vals["hp_max"]
        if vals["gold"] is not None:
            scout.gold = vals["gold"]
        if vals["point_limit"] is not None:
            scout.point_limit = vals["point_limit"]
        if vals["extra_points"] is not None:
            scout.extra_points = vals["extra_points"]

        if tab_type == "blessings":
            boxes = pre_boxes if pre_boxes is not None else (
                list(left_boxes) + self._ocr_region_as_global_boxes(img, [0.285, 0.295, 0.960, 0.870], max_w=860, anchor="left")
            )
            found_ids, found_names, b_raw = self._extract_blessings_from_boxes(boxes)
            raw["opp_blessings"] = b_raw
            if found_ids or found_names:
                scout.blessing_ids, scout.blessing_names, scout._pending_blessing_sig = (
                    self._reconcile_opponent_blessings(
                        scout.blessing_ids,
                        scout.blessing_names,
                        found_ids,
                        found_names,
                        pending_sig=getattr(scout, "_pending_blessing_sig", None),
                    )
                )
        elif tab_type == "deck":
            boxes = pre_boxes if pre_boxes is not None else (
                list(left_boxes) + self._ocr_region_as_global_boxes(img, [0.320, 0.30, 0.96, 0.76], max_w=860, anchor="left")
            )
            dcfg = self.roi["tab_panel"]["deck_view"]
            tot_txt = self._join_in_box(boxes, dcfg["total_bar"])
            tot_v = self._first_int(tot_txt)
            suit_counts: Dict[str, int] = {}
            opp_cards: List[Card] = []
            for row_cfg in dcfg["suit_rows"]:
                suit = Suit(row_cfg["suit"])
                cnt_txt = self._join_in_box(boxes, row_cfg["count_box"])
                cnt_v = self._first_int(cnt_txt)
                if cnt_v is not None and 0 <= cnt_v <= 30:
                    suit_counts[suit.cn_name] = cnt_v
                # 零额外耗时：直接收集单次 OCR 已经扫到的点数标签，辅助判定肖像/大牌/全7倾向
                for b in self._texts_in_box(boxes, row_cfg["cards_box"]):
                    rk = self._clean_rank(b.text)
                    if rk:
                        opp_cards.append(Card(rank=rk, suit=suit))
            if suit_counts:
                scout.suit_counts = suit_counts
            if tot_v is not None and tot_v > 0:
                scout.deck_total = tot_v
            elif suit_counts:
                scout.deck_total = sum(suit_counts.values())
            if opp_cards:
                scout.deck_cards = opp_cards

        intel = diagnose_opponent(scout, self.db)
        summary = f"🕵️ 侦察【{inspected_name}】→ {intel.archetype_label}({intel.confidence}) ｜ 己方数据已保护"
        return ParseReport(
            phase="opponent_tab",
            summary=summary,
            raw_texts=raw,
            scout_player_key=key,
        )

    @staticmethod
    def _classify_tab_card_state_and_enchantment(card_img: np.ndarray) -> Tuple[bool, Optional[str], float]:
        """
        基于 5 组全桌实机 TAB 牌库样本（54 张卡，覆盖 4 花色 × 4 附魔 + 普通白卡 + 已出变暗卡）
        标定的单张牌库状态与附魔零 OCR HSV 分类器（<0.1ms/张）：
          1) 取卡片右上纯底色区 x=[0.46..0.90], y=[0.10..0.44] 亮部中位数 (bg_h, bg_s, bg_v)，
             彻底避开左上点数、左下小花色与右下大花色（红桃/方片红墨零干扰）。
          2) 在牌库判定 is_in_deck = (bg_v >= 178.0)：
             修复原整卡均值 v_mean>=140 把未出「黄金(mV~125)」「回溯(mV~100-120)」与高墨黑桃误判为已出的问题。
          3) 4 种附魔判定：
             - gold   （黄金）：整卡金黄，bg_H∈[15,38], bg_S≥75, 黄金像素占比≥25%
             - wild   （多彩）：上紫下蓝虹彩渐变，bg_H∈[122,162], bg_S≥42, 紫占比≥12%或非红饱和≥30%
             - kingdom（国王）：青蓝底色，bg_H∈[84,112], bg_S≥50, 青占比≥30%且青占比≥2×紫占比（兼容红桃青底抗锯齿）
             - rewind （回溯）：未出银灰卡底，is_in_deck 且 bg_S≤20, 非红饱和≤5%, bg_V∈[180,226]
        """
        if card_img is None or card_img.size == 0 or card_img.shape[0] < 12 or card_img.shape[1] < 10:
            return False, None, 0.0
        ch, cw = card_img.shape[:2]
        hsv = cv2.cvtColor(card_img, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        p90_v = float(np.percentile(v, 90))
        if p90_v < 110.0:
            return False, None, p90_v

        bg_roi = hsv[int(ch * 0.10) : int(ch * 0.44), int(cw * 0.46) : int(cw * 0.90)]
        if bg_roi.size == 0:
            bg_roi = hsv
        bg_v_arr = bg_roi[:, :, 2]
        bm = bg_v_arr >= np.percentile(bg_v_arr, 40)
        bg_h = float(np.median(bg_roi[:, :, 0][bm]))
        bg_s = float(np.median(bg_roi[:, :, 1][bm]))
        bg_v = float(np.median(bg_roi[:, :, 2][bm]))

        face = hsv[int(ch * 0.10) : int(ch * 0.90), int(cw * 0.08) : int(cw * 0.90)]
        if face.size == 0:
            face = hsv
        fh, fs, fv = face[:, :, 0], face[:, :, 1], face[:, :, 2]
        nr_pct = float(((fs >= 40) & (fv >= 65) & (fh > 12) & (fh < 162)).mean())
        gold_pct = float(((fh >= 15) & (fh <= 36) & (fs >= 80) & (fv >= 85)).mean())
        violet_pct = float(((fh >= 122) & (fh <= 160) & (fs >= 40) & (fv >= 85)).mean())
        cyan_pct = float(((fh >= 85) & (fh <= 112) & (fs >= 60) & (fv >= 85)).mean())

        is_in_deck = bg_v >= 178.0

        ench: Optional[str] = None
        if gold_pct >= 0.25 and (15.0 <= bg_h <= 38.0) and bg_s >= 75.0:
            ench = "gold"
        elif (122.0 <= bg_h <= 162.0) and bg_s >= 42.0 and (violet_pct >= 0.12 or nr_pct >= 0.30):
            ench = "wild"
        elif (84.0 <= bg_h <= 112.0) and bg_s >= 50.0 and cyan_pct >= 0.30 and cyan_pct >= violet_pct * 2.0:
            ench = "kingdom"
        elif is_in_deck and bg_s <= 20.0 and nr_pct <= 0.05 and (180.0 <= bg_v <= 226.0):
            ench = "rewind"

        return is_in_deck, ench, bg_v

    def _ocr_tab_card_rank_fast(
        self,
        card_img: np.ndarray,
        is_in_deck: bool,
        rbox: List[float],
    ) -> Tuple[Optional[str], str]:
        """
        TAB 牌库小卡左上角点数加固直识：
          1. 先剥离外边缘细框，用白底黑/红字连通域提取干净字形并归一化至 32px 高（专治 2~6/A/10 与方片漏读）；
          2. 若连通域未命中（如暗化已出牌或特殊附魔底色），回退高倍率插值裁切直识。
        """
        ch, cw = card_img.shape[:2]
        if ch < 8 or cw < 8:
            return None, ""
        y1 = max(0, int(max(0.05, float(rbox[1])) * ch))
        y2 = min(ch, max(y1 + 4, int(float(rbox[3]) * ch)))
        x1 = max(0, int(max(0.06, float(rbox[0])) * cw))
        x2 = min(cw, max(x1 + 4, int(float(rbox[2]) * cw)))
        rk_crop = card_img[y1:y2, x1:x2]
        if rk_crop.size == 0:
            return None, ""

        # 通道 1：亮底（含附魔卡底）连通域提字
        if is_in_deck:
            gray = cv2.cvtColor(rk_crop, cv2.COLOR_BGR2GRAY)
            bg_med = float(np.median(gray))
            if bg_med >= 120.0:
                b_ch = rk_crop[:, :, 0].astype(np.int16)
                g_ch = rk_crop[:, :, 1].astype(np.int16)
                r_ch = rk_crop[:, :, 2].astype(np.int16)
                dark_ink = gray < min(135.0, bg_med - 45.0)
                red_ink = (r_ch >= 110) & ((r_ch - g_ch) >= 35) & ((r_ch - b_ch) >= 30)
                ink = (dark_ink | red_ink).astype(np.uint8)
                n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
                ih, iw = ink.shape
                keep: List[int] = []
                boxes_cc: List[Tuple[int, int, int, int]] = []
                for lid in range(1, n_lbl):
                    x, y, bw, bh, area = stats[lid]
                    if area < 4 or bh < max(4, int(ih * 0.25)) or bh > int(ih * 0.96):
                        continue
                    if bw > int(iw * 0.92):
                        continue
                    keep.append(lid)
                    boxes_cc.append((int(x), int(y), int(x + bw), int(y + bh)))
                if boxes_cc:
                    bx1 = min(b[0] for b in boxes_cc)
                    by1 = min(b[1] for b in boxes_cc)
                    bx2 = max(b[2] for b in boxes_cc)
                    by2 = max(b[3] for b in boxes_cc)
                    clean = np.full((by2 - by1, bx2 - bx1), 255, dtype=np.uint8)
                    sub_l = labels[by1:by2, bx1:bx2]
                    for lid in keep:
                        clean[sub_l == lid] = 0
                    scale = 32.0 / max(1, clean.shape[0])
                    rw = max(8, int(round(clean.shape[1] * scale)))
                    rz = cv2.resize(clean, (rw, 32), interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA)
                    pad = cv2.copyMakeBorder(rz, 8, 8, 14, 14, cv2.BORDER_CONSTANT, value=255)
                    res, _ = self.ocr(cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False, use_rec=True)
                    raw_cc = self._collect_rec_text(res)
                    rk_cc = self._clean_rank(raw_cc)
                    if rk_cc is not None:
                        return rk_cc, raw_cc

        # 通道 2：原高倍放大兜底
        rk_up = cv2.resize(rk_crop, None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC)
        if not is_in_deck:
            rk_up = cv2.convertScaleAbs(rk_up, alpha=1.8, beta=30)
        rk_pad = cv2.copyMakeBorder(rk_up, 10, 10, 10, 10, cv2.BORDER_REPLICATE)
        res, _ = self.ocr(rk_pad, use_det=False, use_cls=False, use_rec=True)
        raw_fb = self._collect_rec_text(res)
        return self._clean_rank(raw_fb), raw_fb

    def _parse_tab_deck(self, img: np.ndarray, state: GameState, pre_boxes: Optional[List[OcrBox]] = None) -> ParseReport:
        right_boxes: List[OcrBox] = []
        if pre_boxes is not None:
            left_boxes = pre_boxes
        else:
            # TAB 面板在 1920x952 等宽屏下贴左锚定（16:9 下与 center 恒等）
            batched = self._ocr_regions_batched(
                img,
                [
                    ("left", [0.055, 0.215, 0.365, 0.650], 460, "left"),
                    ("right", [0.340, 0.34, 0.96, 0.76], 960, "left"),
                ],
            )
            left_boxes = batched["left"]
            right_boxes = batched["right"]

        is_mine, inspected_name = self._verify_tab_owner(left_boxes, state)
        if not is_mine:
            if inspected_name:
                scout_pre = pre_boxes if pre_boxes is not None else list(left_boxes) + right_boxes
                return self._scout_opponent_tab(img, "deck", inspected_name, left_boxes, state, pre_boxes=scout_pre)
            return ParseReport(
                phase="tab_unverified",
                summary="牌库面板玩家名未读清（已跳过写入以防误覆盖）",
                raw_texts={},
            )

        if pre_boxes is not None:
            boxes = pre_boxes
        else:
            boxes = list(left_boxes) + right_boxes

        raw = self._parse_tab_left_info(boxes, state)
        raw["inspected_player"] = inspected_name
        dcfg = self.roi["tab_panel"]["deck_view"]

        rem_cards: List[Card] = []
        drawn_cards: List[Card] = []
        discarded_cards: List[Card] = []
        tab_card_hints: List[Tuple[str, List[float]]] = []
        slot_w_rel = float(dcfg["card_slot_width"])
        rbox = dcfg["card_rank_subbox"]
        declared_counts: List[int] = []
        ih_full, iw_full = (img.shape[:2] if (img is not None and img.size > 0) else (0, 0))

        for row_cfg in dcfg["suit_rows"]:
            suit = Suit(row_cfg["suit"])
            cnt_txt = self._join_in_box(boxes, row_cfg["count_box"])
            declared_cnt = self._first_int(cnt_txt)
            if declared_cnt is None and pre_boxes is None:
                cnt_fast = self._ocr_bright_digit_fast(img, row_cfg["count_box"], anchor="left")
                declared_cnt = self._first_int(cnt_fast)
                if declared_cnt is not None:
                    cnt_txt = cnt_fast
            raw[f"count_{suit.value}"] = cnt_txt
            if declared_cnt is not None and 0 <= declared_cnt <= 25:
                declared_counts.append(declared_cnt)

            row_x1, row_y1, row_x2, row_y2 = row_cfg["cards_box"]
            if pre_boxes is None and ih_full > 0 and iw_full > 0:
                # 实机图路径：自动像素分割单花色行所有卡片矩形，彻底免疫宽屏水平偏移
                seg_boxes = self._segment_tab_row_cards(img, row_y1, row_y2)
                for idx, (px1, py1, px2, py2) in enumerate(seg_boxes):
                    card_img = img[py1:py2, px1:px2]
                    if card_img.size == 0:
                        continue
                    chsv = cv2.cvtColor(card_img, cv2.COLOR_BGR2HSV)
                    v_mean = float(np.mean(chsv[:, :, 2]))
                    is_in_deck, card_ench, bg_v = self._classify_tab_card_state_and_enchantment(card_img)
                    red_dark = float(
                        (
                            ((chsv[:, :, 0] <= 12) | (chsv[:, :, 0] >= 165))
                            & (chsv[:, :, 1] >= 70)
                            & (chsv[:, :, 2] <= 150)
                        ).mean()
                    )
                    is_discarded = (not is_in_deck) and (bg_v < 110.0 or red_dark > 0.28)
                    rank, rank_raw = self._ocr_card_rank_clean(card_img, [0.00, 0.00, 0.60, 0.35])
                    if rank:
                        card = Card(rank=rank, suit=suit, enchantment=card_ench)
                        if is_in_deck:
                            rem_cards.append(card)
                            tab_card_hints.append(
                                (
                                    f"{suit.value}_{rank}_{card_ench or 'plain'}",
                                    [px1 / float(iw_full), py1 / float(ih_full), px2 / float(iw_full), py2 / float(ih_full)],
                                    "raw",
                                )
                            )
                        elif is_discarded:
                            discarded_cards.append(card)
                        else:
                            drawn_cards.append(card)
                    st_lbl = "D" if is_discarded else ("R" if is_in_deck else "H")
                    raw[f"{suit.value}_{idx}"] = (
                        f"v={v_mean:.0f} bgV={bg_v:.0f} st={st_lbl} ench={card_ench} raw={rank_raw} -> {rank}"
                    )
                continue

            max_slots = declared_cnt if (declared_cnt is not None and 0 <= declared_cnt <= 20) else 18
            if max_slots == 0:
                continue

            for idx in range(max_slots):
                cx1 = row_x1 + idx * slot_w_rel
                cx2 = min(row_x2, cx1 + slot_w_rel * 0.94)
                if cx1 >= row_x2 - 0.01:
                    break
                card_img = self._crop(img, [cx1, row_y1, cx2, row_y2])
                hsv = cv2.cvtColor(card_img, cv2.COLOR_BGR2HSV)
                v_mean = float(np.mean(hsv[:, :, 2]))
                if declared_cnt is None and v_mean < 60:
                    break

                is_in_deck, card_ench, bg_v = self._classify_tab_card_state_and_enchantment(card_img)
                slot_rank_roi = [
                    cx1,
                    row_y1,
                    cx1 + (cx2 - cx1) * 0.65,
                    row_y1 + (row_y2 - row_y1) * 0.50,
                ]
                rank_raw = self._join_in_box(boxes, slot_rank_roi)
                rank = self._clean_rank(rank_raw)

                if rank is None:
                    rank, rank_raw = self._ocr_tab_card_rank_fast(card_img, is_in_deck, rbox)

                if rank:
                    card = Card(rank=rank, suit=suit, enchantment=card_ench)
                    if is_in_deck:
                        rem_cards.append(card)
                        tab_card_hints.append(
                            (
                                f"{suit.value}_{rank}_{card_ench or 'plain'}",
                                [cx1, row_y1, cx2, row_y2],
                            )
                        )
                    else:
                        drawn_cards.append(card)
                raw[f"{suit.value}_{idx}"] = (
                    f"v={v_mean:.0f} bgV={bg_v:.0f} in_deck={is_in_deck} ench={card_ench} raw={rank_raw} -> {rank}"
                )

        # 完整性校验：若读出张数明显少于已知牌库总张数（如已知10张却只读出3张），不覆盖旧牌库也不冲掉 deck_count_ocr
        parsed_total = len(rem_cards) + len(drawn_cards) + len(discarded_cards)
        expected_total: Optional[int] = None
        if len(declared_counts) >= 3 and sum(declared_counts) > 0:
            expected_total = sum(declared_counts)
        if state.deck_count_ocr is not None and state.deck_count_ocr > 0:
            expected_total = max(expected_total or 0, int(state.deck_count_ocr))

        is_incomplete = (
            expected_total is not None
            and expected_total >= 6
            and parsed_total < max(4, int(expected_total * 0.72))
        )
        if is_incomplete:
            state.deck_read_incomplete = True
            existing_total = len(state.remaining_deck) + (
                0 if getattr(state, "_hand_from_table", False) else (len(state.hand) + len(state.discarded))
            )
            if existing_total > parsed_total:
                summary = f"⚠️ TAB牌库读不全({parsed_total}/{expected_total}张)，已保留旧牌库"
                return ParseReport(
                    phase="tab_deck",
                    summary=summary,
                    raw_texts=raw,
                    harvest_hints={"tab_cards": tab_card_hints},
                )
        else:
            state.deck_read_incomplete = False

        state.remaining_deck = rem_cards
        state.hand = drawn_cards
        state.discarded = discarded_cards
        state.hand_suits_known = True
        if parsed_total > 0 and not is_incomplete:
            state.deck_count_ocr = parsed_total
        setattr(state, "_hand_from_table", False)
        setattr(state, "_inferred_drawn_ranks", [])
        ench_cn = {"gold": "黄金", "kingdom": "国王", "wild": "多彩", "rewind": "回溯"}
        ench_cnt = Counter(
            c.enchantment for c in (rem_cards + drawn_cards + discarded_cards) if c.enchantment in ench_cn
        )
        ench_note = ""
        if ench_cnt:
            parts = "/".join(f"{ench_cn[k]}{v}" for k, v in ench_cnt.items())
            ench_note = f" · 附魔({parts})"
        disc_note = f" · 已弃 {len(discarded_cards)} 张" if discarded_cards else ""
        warn_tag = f"（⚠️ 仅读出{parsed_total}/{expected_total}张）" if is_incomplete else ""
        summary = f"TAB牌库已自动同步 | 余牌 {len(rem_cards)} 张 · 手牌 {len(drawn_cards)} 张{disc_note}{ench_note}{warn_tag}"
        return ParseReport(
            phase="tab_deck",
            summary=summary,
            raw_texts=raw,
            harvest_hints={"tab_cards": tab_card_hints},
        )

    def _parse_tab_blessings(
        self, img: np.ndarray, state: GameState, pre_boxes: Optional[List[OcrBox]] = None
    ) -> ParseReport:
        right_boxes: List[OcrBox] = []
        if pre_boxes is not None:
            left_boxes = pre_boxes
        else:
            batched = self._ocr_regions_batched(
                img,
                [
                    ("left", [0.055, 0.215, 0.365, 0.650], 460, "left"),
                    ("right", [0.285, 0.295, 0.960, 0.870], 860, "left"),
                ],
            )
            left_boxes = batched["left"]
            right_boxes = batched["right"]

        is_mine, inspected_name = self._verify_tab_owner(left_boxes, state)
        if not is_mine:
            if inspected_name:
                scout_pre = pre_boxes if pre_boxes is not None else list(left_boxes) + right_boxes
                return self._scout_opponent_tab(
                    img, "blessings", inspected_name, left_boxes, state, pre_boxes=scout_pre
                )
            return ParseReport(
                phase="tab_unverified",
                summary="祝福面板玩家名未读清（已跳过写入以防误覆盖）",
                raw_texts={},
            )

        if pre_boxes is not None:
            boxes = pre_boxes
        else:
            boxes = list(left_boxes) + right_boxes

        raw = self._parse_tab_left_info(boxes, state)
        raw["inspected_player"] = inspected_name
        bcfg = self.roi["tab_panel"]["blessings_view"]

        cnt_txt = self._join_in_box(boxes, bcfg["count_bar"])
        raw["blessing_count"] = cnt_txt
        m_cnt = re.search(r"(\d+)\s*/\s*(\d+)", cnt_txt)
        cur_cnt: Optional[int] = None
        if m_cnt:
            cur_cnt = int(m_cnt.group(1))
            state.blessing_count_max = int(m_cnt.group(2))

        found_ids, found_names, blessings_raw = self._extract_blessings_from_boxes(boxes)
        raw["blessings_text"] = blessings_raw

        kept_existing_on_empty = False
        if found_ids or found_names:
            state.blessing_ids, state.blessing_names = self._merge_blessings_monotonic(
                state.blessing_ids, state.blessing_names, found_ids, found_names
            )
        elif state.blessing_ids or state.blessing_names:
            # 同局内祝福只增不减；仅在明确为新局 R1 且计数栏清晰读到 0/N 时允许清零，否则视为切页空帧保留已有
            if cur_cnt == 0 and state.round_num <= 1 and state.blessing_count_ocr in (None, 0):
                state.blessing_ids = []
                state.blessing_names = []
            else:
                kept_existing_on_empty = True

        kept_tag = "（空帧保留已有）" if kept_existing_on_empty else ""
        summary = f"TAB祝福已自动同步 ({len(state.blessing_names)}/{state.blessing_count_max}){kept_tag}: " + (
            "、".join(state.blessing_names) if state.blessing_names else "无"
        )
        return ParseReport(phase="tab_blessings", summary=summary, raw_texts=raw)

    def _maybe_record_blessing(self, name: str, desc: str) -> None:
        if not self.discovered_path or not name:
            return
        clean = name.replace("“", "").replace("”", "").replace('"', "").strip()
        if not clean:
            return
        # 1. 已收录在主库（按名称、词条反查或特征库）则不再重复记录
        full_txt = f"{clean} {desc}"
        if (
            self.db.match_name(clean) is not None
            or self.db.match_by_description(full_txt) is not None
            or self.db.match_desc_signature(full_txt) is not None
        ):
            return
        # 2. 过滤商店卡包/服务、自身UI文本与截断的描述句片段
        skip_keywords = (
            "牌包", "卡包", "附术变化", "花色变化", "随机变化", "点数变化", "删除", "移除", "刷新", "锁定", "结束购买",
            "复制", "JSON", "商店", "推荐", "监控", "穿透", "对局", "牌库", "点数上限",
            "未解锁", "已解锁", "绿色", "蓝色", "紫色", "金色",
        )
        if any(k in clean for k in skip_keywords):
            return
        if len(clean) < 2 or len(clean) > 8:
            return
        if any(p in clean for p in "，。；：、,.!！?？<>≥≤+()（）"):
            return
        desc_leadins = ("若", "当", "每", "首次", "次获得", "抽牌", "结算", "将你", "赋予", "随机", "本轮", "进入", "牌时", "时")
        if clean.startswith(desc_leadins):
            return
        if not re.search(r"[\u4e00-\u9fff]", clean):
            return

        records: Dict[str, str] = {}
        if self.discovered_path.exists():
            try:
                records = json.loads(self.discovered_path.read_text(encoding="utf-8"))
            except Exception:
                records = {}
        if clean not in records or len(desc) > len(records.get(clean, "")):
            records[clean] = desc
            self.discovered_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
