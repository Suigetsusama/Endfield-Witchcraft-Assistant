from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from core.models import GameState, OpponentScout, OpponentState


@dataclass
class SeatPassiveIntel:
    """单个牌桌席位（left / top / right）的零点击被动推理情报。"""

    seat: str
    name: str = ""
    confirmed_ids: List[str] = field(default_factory=list)
    suspected_tags: List[str] = field(default_factory=list)
    tab_blessing_ids: List[str] = field(default_factory=list)
    tab_blessing_names: List[str] = field(default_factory=list)
    tab_archetype_label: str = ""
    tab_archetype_short: str = ""  # 绝不含具体祝福名的纯流派简称（如 大牌流/同花流/肖像流/不确定）
    tab_weakness: str = ""

    # 内部差分基线
    last_round: int = 0
    round_start_limit: Optional[int] = None
    round_start_extra: Optional[int] = None
    prev_score: Optional[int] = None
    round_max_score: Optional[int] = None
    prev_limit: Optional[int] = None
    prev_extra: Optional[int] = None
    prev_busted: bool = False
    small_gain_hits: int = 0
    fate_knot_pending: bool = False


_CONFIRMED_CN: Dict[str, str] = {
    "bluff_high": "虚张",
    "siege_city": "夺城",
    "goliath": "歌莉娅",
    "dread_limit": "忌惮",
    "tyrant": "暴君",
    "revive_buff": "复生",
    "elegy_of_7": "7的挽歌",
    "fate_knot": "命结",
    "three_demon_kings": "三位魔王",
    "inheritance": "继承",
    "all_in": "孤注一掷",
}


class PassiveOpponentTracker:
    """
    零操作被动对手祝福推理引擎（纯内存，零 GUI/OCR 依赖）：
      - 第一档（实锤）：回合内上限/点数/额外点瞬时特征跳变（如 -5 虚张、+4 夺城、单张+12~20 歌莉娅、全场+2 忌惮、+10 暴君、+2 复生、22~24拉回21 挽歌、跳66 三位魔王、+3额 继承、开局+6/+6 孤注一掷）。
      - 第二档（疑似）：跨轮开局基础上限/额外点差值（+4 容器扩张?、+5 歌莉娅?、+3 玫瑰?、+2 食腐/兵员?、同增+k/+k 分支?、+8额 同化?、-4 新兵训练?）。
      - TAB 真实侦察覆盖：仅当点开对手看过「祝福」（blessing_ids 非空）时才以 100% 精确情报覆盖显示；只看过对手牌库未看祝福时不显示空噪音。
    """

    def __init__(self) -> None:
        self.seats: Dict[str, SeatPassiveIntel] = {
            seat: SeatPassiveIntel(seat=seat) for seat in ("left", "top", "right")
        }
        self._last_self_limit: Optional[int] = None
        self._last_round: int = 0

    def reset(self) -> None:
        self.seats = {
            seat: SeatPassiveIntel(seat=seat) for seat in ("left", "top", "right")
        }
        self._last_self_limit = None
        self._last_round = 0

    @staticmethod
    def _add_confirmed(intel: SeatPassiveIntel, bid: str) -> None:
        if bid not in intel.confirmed_ids:
            intel.confirmed_ids.append(bid)
        # 一旦实锤对应祝福，清除同源猜测
        drop_map = {
            "goliath": {"歌莉娅?"},
            "bluff_high": {"虚张?"},
            "dread_limit": {"忌惮?"},
            "revive_buff": {"食腐/兵员?"},
        }
        drops = drop_map.get(bid)
        if drops:
            intel.suspected_tags = [t for t in intel.suspected_tags if t not in drops]

    @staticmethod
    def _add_suspected(intel: SeatPassiveIntel, tag: str) -> None:
        if tag not in intel.suspected_tags and len(intel.suspected_tags) < 3:
            intel.suspected_tags.append(tag)

    @staticmethod
    def _clean_match_name(name: str) -> str:
        """统一规范化玩家/AI 昵称（去首尾空白、全角井号、AI 图标粘连前缀 'A' 及 '#数字' 后噪点）。"""
        import re as _re

        s = (name or "").strip().replace("＃", "#")
        s = _re.sub(r"(#\d{3,8}).*$", r"\1", s).strip()
        s = _re.sub(r"^A(?=[\u4e00-\u9fff])", "", s).strip()
        return s.replace(" ", "").lower()

    @staticmethod
    def _clean_archetype_short(archetype_label: str, arch_short: str = "") -> str:
        """提取绝不与具体祝福名混淆的纯流派简称；无明确流派返回「不确定」。"""
        s = (arch_short or "").strip()
        if s:
            return s
        lbl = (archetype_label or "").strip()
        if not lbl or "未定型" in lbl or "不确定" in lbl or "过渡" in lbl:
            return "不确定"
        # 优先取包含「流」的规范流派短名，避免取到「食腐夺城众魂」等祝福名拼接串
        known_map = (
            ("大牌", "大牌流"),
            ("同花", "同花流"),
            ("多彩", "多彩流"),
            ("附术", "多彩流"),
            ("堆牌", "堆牌流"),
            ("扩军", "堆牌流"),
            ("快攻", "快攻流"),
            ("无限", "无限流"),
            ("小牌", "无限流"),
            ("肖像", "肖像流"),
            ("全7", "全7流"),
        )
        for kw, short in known_map:
            if kw in lbl:
                return short
        return "不确定"

    @staticmethod
    def _extract_hash_tag(name: str) -> str:
        import re as _re

        m = _re.search(r"#(\d{4,6})\b", (name or "").replace("＃", "#"))
        return m.group(1) if m else ""

    def bind_tab_scout(
        self,
        scout: OpponentScout,
        archetype_label: str = "",
        weakness: str = "",
        preferred_seat: Optional[str] = None,
        archetype_short: str = "",
    ) -> Optional[str]:
        """仅当对手侦察到至少 1 条祝福时写入对应席位；仅看牌库无祝福则忽略。"""
        if not scout.blessing_ids:
            return None
        target_seat: Optional[str] = None
        if preferred_seat in self.seats:
            target_seat = preferred_seat
        else:
            clean_name = self._clean_match_name(scout.name)
            scout_tag = self._extract_hash_tag(scout.name)
            if clean_name or scout_tag:
                matches = []
                for s, info in self.seats.items():
                    seat_clean = self._clean_match_name(info.name)
                    seat_tag = self._extract_hash_tag(info.name)
                    if scout_tag and seat_tag and scout_tag == seat_tag:
                        matches.append(s)
                    elif seat_clean and clean_name and (
                        seat_clean == clean_name
                        or clean_name in seat_clean
                        or seat_clean in clean_name
                    ):
                        matches.append(s)
                if len(matches) == 1:
                    target_seat = matches[0]
        if target_seat is None:
            return None
        info = self.seats[target_seat]
        if scout.name and (
            not info.name or (self._extract_hash_tag(scout.name) and not self._extract_hash_tag(info.name))
        ):
            info.name = scout.name
        info.tab_blessing_ids = list(scout.blessing_ids)
        info.tab_blessing_names = list(scout.blessing_names)
        info.tab_archetype_label = archetype_label
        info.tab_archetype_short = self._clean_archetype_short(archetype_label, archetype_short)
        info.tab_weakness = weakness
        return target_seat

    def sync_all_tab_scouts(self, state: GameState, db=None) -> None:
        """将 state.scouted_opponents 中含祝福的侦察记录绑定到牌桌席位（支持 #尾号匹配 + 唯一余位排除法兜底）。"""
        if not state.scouted_opponents:
            return
        diagnose_fn = None
        if db is not None:
            try:
                from core.shop_advisor import diagnose_opponent

                diagnose_fn = diagnose_opponent
            except Exception:
                diagnose_fn = None

        def _diagnose_meta(sc: OpponentScout) -> Tuple[str, str, str]:
            arch_lbl = ""
            arch_short = ""
            weak = ""
            if diagnose_fn is not None and db is not None:
                try:
                    d = diagnose_fn(sc, db)
                    arch_lbl = d.archetype_label
                    if d.arch_id and d.arch_id in db.archetypes:
                        arch_short = str(db.archetypes[d.arch_id].get("short_label", "") or "")
                    else:
                        arch_short = "不确定"
                    weak = d.weakness.split("；")[0]
                except Exception:
                    pass
            return arch_lbl, arch_short, weak

        # 第一遍：优先按昵称 / #数字尾号精确绑定，并记录已占席位
        bound_seats: Set[str] = set()
        unbound_scouts: List[OpponentScout] = []
        for scout in state.scouted_opponents.values():
            if not scout.blessing_ids:
                continue
            arch_lbl, arch_short, weak = _diagnose_meta(scout)
            seat_hit = self.bind_tab_scout(
                scout,
                archetype_label=arch_lbl,
                weakness=weak,
                archetype_short=arch_short,
            )
            if seat_hit is not None:
                bound_seats.add(seat_hit)
            else:
                unbound_scouts.append(scout)

        if not unbound_scouts:
            return

        # 统计其余已被无祝福侦察记录匹配的席位（例如已看对方牌库）
        for scout in state.scouted_opponents.values():
            if scout.blessing_ids:
                continue
            cn = self._clean_match_name(scout.name)
            st = self._extract_hash_tag(scout.name)
            for s, info in self.seats.items():
                if s in bound_seats:
                    continue
                scn = self._clean_match_name(info.name)
                sst = self._extract_hash_tag(info.name)
                if (st and sst and st == sst) or (cn and scn and (cn == scn or cn in scn or scn in cn)):
                    bound_seats.add(s)

        # 第二遍：唯一余位排除法 + 上限唯一特征兜底（解决某席牌桌名牌被切屏/遮挡误读如「大会」导致永久无法绑定）
        rem_seats = [s for s in ("left", "top", "right") if s not in bound_seats]
        if len(rem_seats) == 1 and len(unbound_scouts) == 1:
            target_s = rem_seats[0]
            sc = unbound_scouts[0]
            # 仅当该唯一余位没有与之冲突的 #数字尾号名牌时才安全兜底绑定
            s_tag = self._extract_hash_tag(self.seats[target_s].name)
            sc_tag = self._extract_hash_tag(sc.name)
            if not (s_tag and sc_tag and s_tag != sc_tag):
                arch_lbl, arch_short, weak = _diagnose_meta(sc)
                self.bind_tab_scout(
                    sc,
                    archetype_label=arch_lbl,
                    weakness=weak,
                    preferred_seat=target_s,
                    archetype_short=arch_short,
                )
                return

        # 多余位时，若某未绑定侦察记录的 point_limit 唯一命中某个无 #尾号 弱名牌余位，亦可安全绑定
        if len(rem_seats) >= 2:
            for sc in list(unbound_scouts):
                if sc.point_limit is None:
                    continue
                lim_hits = []
                for s in rem_seats:
                    if s in bound_seats:
                        continue
                    if self._extract_hash_tag(self.seats[s].name):
                        continue
                    opp_st = state.opponents.get(s)
                    if opp_st is not None and opp_st.point_limit == sc.point_limit:
                        lim_hits.append(s)
                if len(lim_hits) == 1:
                    target_s = lim_hits[0]
                    arch_lbl, arch_short, weak = _diagnose_meta(sc)
                    self.bind_tab_scout(
                        sc,
                        archetype_label=arch_lbl,
                        weakness=weak,
                        preferred_seat=target_s,
                        archetype_short=arch_short,
                    )
                    bound_seats.add(target_s)

    def observe_table(self, state: GameState, db=None) -> None:
        """每帧牌桌状态更新后调用，执行零点击席位差分推理。"""
        round_num = int(state.round_num or 1)
        is_new_round = self._last_round > 0 and round_num != self._last_round
        if round_num < self._last_round:
            # 回到 R1 视为新局
            self.reset()
            is_new_round = False

        # 检测是否同帧内多名玩家同时上限 +2（忌惮的跨席位实锤信号）
        self_lim_delta = (
            (state.point_limit - self._last_self_limit)
            if (not is_new_round and self._last_self_limit is not None)
            else 0
        )
        plus2_seats: List[str] = []
        if not is_new_round:
            for seat in ("left", "top", "right"):
                opp = state.opponents.get(seat)
                info = self.seats[seat]
                if opp is None or info.prev_limit is None:
                    continue
                if opp.point_limit - info.prev_limit == 2:
                    plus2_seats.append(seat)

        for seat in ("left", "top", "right"):
            opp: Optional[OpponentState] = state.opponents.get(seat)
            info = self.seats[seat]
            if opp is None:
                continue
            if opp.name and opp.name.strip():
                info.name = opp.name.strip()

            cur_lim = int(opp.point_limit or 21)
            cur_ex = int(opp.extra_points or 0)
            cur_sc = opp.visible_score
            cur_bust = bool(opp.is_busted)

            # 1. 新一轮开局：对比上一轮开局基础上限与额外点数
            if info.last_round == 0:
                info.last_round = round_num
                info.round_start_limit = cur_lim
                info.round_start_extra = cur_ex
                info.prev_limit = cur_lim
                info.prev_extra = cur_ex
                info.prev_score = cur_sc
                info.round_max_score = cur_sc
                info.prev_busted = cur_bust
                info.fate_knot_pending = False
                continue

            if round_num != info.last_round:
                prev_base_lim = info.round_start_limit if info.round_start_limit is not None else 21
                prev_base_ex = info.round_start_extra if info.round_start_extra is not None else 0
                d_lim = cur_lim - prev_base_lim
                d_ex = cur_ex - prev_base_ex

                # 强特征（虚张 +25 / 孤注 +6+6 / 忌惮 -5）任意轮均高置信实锤；
                # 普通跨轮差值（+4 容器/+5 歌莉娅/+2 食腐等）仅在 R2 单祝福纯净期做二档猜测，
                # 避免 R3+ 多祝福叠加导致大面积误猜。
                if d_lim == 25:
                    self._add_confirmed(info, "bluff_high")
                elif d_lim == 6 and d_ex >= 6:
                    self._add_confirmed(info, "all_in")
                elif d_lim == -5:
                    self._add_confirmed(info, "dread_limit")
                elif round_num == 2:
                    if d_lim == -4:
                        self._add_suspected(info, "新兵训练?")
                    elif d_lim == 5 and d_ex == 0:
                        self._add_suspected(info, "歌莉娅?")
                    elif d_lim == 4 and d_ex == 0:
                        self._add_suspected(info, "容器扩张?")
                    elif d_lim == 3 and d_ex == 0:
                        self._add_suspected(info, "玫瑰?")
                    elif d_lim >= 2 and d_ex == d_lim:
                        self._add_suspected(info, "分支/同花?")
                    elif d_lim == 2 and d_ex == 0:
                        self._add_suspected(info, "食腐/兵员?")

                if round_num <= 3 and d_ex >= 8 and d_lim == 0:
                    self._add_suspected(info, "同化(纯色)?")

                info.last_round = round_num
                info.round_start_limit = cur_lim
                info.round_start_extra = cur_ex
                info.prev_limit = cur_lim
                info.prev_extra = cur_ex
                info.prev_score = cur_sc
                info.round_max_score = cur_sc
                info.prev_busted = cur_bust
                info.fate_knot_pending = False
                continue

            # 2. 同轮回合内瞬时跳变（第一档实锤推理）
            p_lim = info.prev_limit if info.prev_limit is not None else cur_lim
            p_ex = info.prev_extra if info.prev_extra is not None else cur_ex
            p_sc = info.prev_score
            peak_sc = info.round_max_score

            d_lim = cur_lim - p_lim
            d_ex = cur_ex - p_ex
            # 用本轮已见最高分 peak_sc 作为增量基准，彻底免疫 20->1->20 / 21->3->21 OCR 掉字反弹假跳分！
            ref_sc = peak_sc if peak_sc is not None else p_sc
            d_sc = (cur_sc - ref_sc) if (cur_sc is not None and ref_sc is not None) else None

            # 过滤 OCR 偶发个位截断（如 18->8、20->1、21->3、10->0），只在分数合理时判定
            score_looks_glitch = (
                cur_sc is not None
                and ref_sc is not None
                and ref_sc >= 10
                and cur_sc < 10
                and (not cur_bust)
                and (cur_sc == 0 or str(cur_sc) in str(ref_sc) or ref_sc < p_lim - 4)
            )
            if not score_looks_glitch:
                # 虚张声势：单抽本轮上限 -5
                if d_lim == -5:
                    self._add_confirmed(info, "bluff_high")
                # 夺城：单抽本轮上限 +4
                elif d_lim == 4:
                    self._add_confirmed(info, "siege_city")
                # 暴君：上限瞬间 +10 且未爆
                elif d_lim == 10 and (not cur_bust):
                    self._add_confirmed(info, "tyrant")
                # 复生：分数超原上限 1~2 点、上限 +2 且未爆（或触发复生保命）
                elif d_lim == 2 and cur_sc is not None and (p_lim < cur_sc <= p_lim + 2) and (not cur_bust):
                    self._add_confirmed(info, "revive_buff")
                # 忌惮：多席位同帧上限 +2（含己方 +2）且该席位分数上涨（表示是他刚抽牌触发）
                elif (
                    d_lim == 2
                    and (len(plus2_seats) >= 2 or (self_lim_delta == 2 and len(plus2_seats) >= 1))
                    and d_sc is not None
                    and d_sc > 0
                ):
                    self._add_confirmed(info, "dread_limit")
                elif d_lim == 1 and d_sc is not None and d_sc > 0:
                    info.small_gain_hits += 1
                    if info.small_gain_hits >= 2:
                        self._add_suspected(info, "花色/双生?")

                # 歌莉娅：严格相对本轮峰值单抽暴涨 12~20（绝不被 20->1->20 反弹误触发）
                if d_sc is not None and 12 <= d_sc <= 20 and (not cur_bust or cur_sc > p_lim):
                    self._add_confirmed(info, "goliath")

                # 三位魔王：分数直接跳 66
                if cur_sc == 66 and (ref_sc is None or ref_sc <= 35):
                    self._add_confirmed(info, "three_demon_kings")

                # 7的挽歌：22~24 点被拉回 21 且未爆
                if ref_sc is not None and 22 <= ref_sc <= 24 and cur_sc == 21 and (not cur_bust):
                    self._add_confirmed(info, "elegy_of_7")

                # 命结：爆牌后未死且分数连续 2 帧稳定回落为较小溢出值 (1..10)，杜绝单帧掉字误判
                if (
                    ref_sc is not None
                    and ref_sc >= p_lim - 4
                    and cur_sc is not None
                    and 1 <= cur_sc <= 10
                    and (not cur_bust)
                    and (cur_sc < ref_sc - 8)
                ):
                    if info.fate_knot_pending:
                        self._add_confirmed(info, "fate_knot")
                        info.round_max_score = cur_sc
                        info.fate_knot_pending = False
                    else:
                        info.fate_knot_pending = True
                else:
                    info.fate_knot_pending = False

                # 继承：单抽额外点 +3
                if d_ex == 3 and d_sc is not None and d_sc > 0:
                    self._add_confirmed(info, "inheritance")
                elif d_ex == 1 and d_sc is not None and d_sc > 0:
                    info.small_gain_hits += 1
                    if info.small_gain_hits >= 2:
                        self._add_suspected(info, "昭示/积累?")

                info.prev_limit = cur_lim
                info.prev_extra = cur_ex
                if cur_sc is not None:
                    info.prev_score = cur_sc
                    if info.round_max_score is None or cur_sc > info.round_max_score:
                        info.round_max_score = cur_sc
                info.prev_busted = cur_bust

        self._last_self_limit = int(state.point_limit or 21)
        self._last_round = round_num
        self.sync_all_tab_scouts(state, db=db)

    def get_seat_badge_parts(self, seat: str) -> Optional[Tuple[str, List[str], str]]:
        """
        返回该席位的结构化显示三元组 (流派名/状态标签, 祝福芯片列表, 颜色级别 'tab'|'confirmed'|'suspected')；
        左侧仅出现纯流派名（如「大牌流」「肖像流」「不确定」），绝不与具体祝福名混淆；
        右侧返回清晰独立的祝福名称列表，便于前端用独立圆角方框展示。
        """
        info = self.seats.get(seat)
        if info is None:
            return None
        # 1. TAB 真实祝福优先（必须看过祝福才展示）
        if info.tab_blessing_ids:
            arch = info.tab_archetype_short or self._clean_archetype_short(info.tab_archetype_label)
            chips = [str(n).strip() for n in info.tab_blessing_names[:4] if str(n).strip()]
            return arch, chips, "tab"
        # 2. 第一档被动实锤
        if info.confirmed_ids:
            chips = [_CONFIRMED_CN.get(bid, bid) for bid in info.confirmed_ids[:3]]
            if info.suspected_tags and len(chips) < 4:
                chips.append(info.suspected_tags[0])
            return "推断", chips, "confirmed"
        # 3. 第二档跨轮疑似
        if info.suspected_tags:
            return "不确定", list(info.suspected_tags[:2]), "suspected"
        return None

    def get_seat_badge(self, seat: str) -> Optional[Tuple[str, str]]:
        """
        返回该席位名牌下方应显示的 (纯文本摘要, 颜色级别 'tab'|'confirmed'|'suspected')；
        若既无 TAB 祝福侦察、又无任何被动推理信号，返回 None（前端必须彻底隐藏，0 像素）。
        """
        parts = self.get_seat_badge_parts(seat)
        if parts is None:
            return None
        arch, chips, level = parts
        chip_str = " ".join(f"[{c}]" for c in chips)
        if level == "tab":
            return f"流派:{arch} {chip_str}".strip(), "tab"
        if level == "confirmed":
            return f"推断 {chip_str}".strip(), "confirmed"
        return f"不确定 {chip_str}".strip(), "suspected"

    def has_active_opponent_blessing(self, state: GameState, blessing_id: str) -> bool:
        """判断当前牌桌上是否有尚未停牌/未爆牌的存活对手持有指定祝福（如忌惮）。"""
        for seat in ("left", "top", "right"):
            opp = state.opponents.get(seat)
            if opp is not None and (opp.is_busted or opp.decision_done):
                continue
            info = self.seats.get(seat)
            if info is None:
                continue
            if blessing_id in info.tab_blessing_ids or blessing_id in info.confirmed_ids:
                return True
        return False
