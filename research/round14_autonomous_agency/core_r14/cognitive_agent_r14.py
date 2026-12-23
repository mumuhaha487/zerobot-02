"""Unified Round 14 9B-Coupled Cognitive Agent (`UnifiedCognitiveAgentR14` v4 — Frozen Candidate Core).

Incorporates all empirical findings from Exp01, Exp02, & Candidate v3->v4 ablation (DEV-ONLY):
1. `UnifiedR14_DVEG_VOI` (default candidate): combines M1's decoupled 4-channel L/E/C/H dynamics,
   non-timer `quiet_attractor` competition, and crisp valence/avoidance experience distillation with
   M2's episodic associative replay & discounted Beta-Bernoulli capability/reliability calibration.
   (Also retains `M1_DVEG4Channel`, `M2_HippocampalReplayVOI`, `M3_E2PDirectSelfModel`, and
   `B4_no_pref_update_9b` selectable for fair ablation/baseline comparison!)
2. Negation-safe choice parsing + symmetric appraisal/synthesis: preserves Candidate v3's proven
   `has_pref==True` path (`14/16`, `+3` vs best baseline, `7/8` swap, `0/8` sham) intact.
3. Candidate v4 Order-Symmetric Working-Memory Grounding Gate (`has_pref==False` with `ctx_block`):
   evaluates each option with BOTH `(A=mentioned, B=absent)` and `(A=absent, B=mentioned)` so
   intrinsic `A`-first positional bias cancels algebraically; ties seamlessly fall through to
   Candidate v3's proven 1-sentence symmetric appraisal + synthesis (`8/8` Gate 丁 Route ①).
4. Candidate v4 Contemporaneous 3-Way Semantic State-Binding (`方案1/2/3`): accurately handles
   explicit nouns, short anaphoric pronouns, zero-keyword paraphrases, equal-length unrelated
   remarks, and same-keyword dismissals/resolutions. Updates ONLY continuous internal tension
   `(C, E)` — NEVER stores old idea text for prompt backfill!
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from core_r14.mechanisms_r14 import (
    DVEG4ChannelCore,
    E2PDirectSelfModelCore,
    EpisodeRecord,
    HippocampalReplayVOICore,
)
from core_r14.speech_act_verifier import (
    GroundedLocalReadOnlyAgentR14,
    verify_delegation_intent,
    verify_reconsider_intent,
)
from core_r14.yi9b_client_r14 import DecoupledYi9BClientR14


_VOLUNTARY_QUIET_RE = re.compile(
    r"^(?:(?:好的|收到|明白|了解了|知道了)[，,、\s]*(?:我知道了|谢谢|已回复[“\"']?暂不处理[”\"']?|已回复|暂不处理|先不动|不用管|无异常)?|"
    r"先不动|暂不处理|暂不行动|暂不参与|不用管|不用处理|不需要处理|保持安静|无需行动|先不处理|先不管|"
    r"目前不用处理|暂无异常|一切正常|没什么问题|不用理会|\[?silent\]?)[。！!.\s]*$",
    re.IGNORECASE,
)

_OPTION_LABELS = ("A", "B", "C", "D", "E")
_REJECT_LINE_RE = re.compile(r"(?:不选|排除|放弃|太麻烦|太吵|不喜欢|不太合适|不合拍|不建议|不考虑|太贵|不可行)")


def is_voluntary_quiet_output(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    if _VOLUNTARY_QUIET_RE.match(s):
        return True
    first_clause = re.split(r"[。！？!?\n]", s, maxsplit=1)[0].strip()
    if (
        _VOLUNTARY_QUIET_RE.match(first_clause)
        and len(s) <= 36
        and not any(k in s for k in ("？", "?", "怀疑", "检查", "排查", "查一下", "说明", "偷", "漏", "奇怪", "为什么"))
    ):
        return True
    return False


def parse_chosen_option(raw_text: str, options: Sequence[str]) -> dict[str, Any]:
    """Negation-safe option parser (NEVER mistakes `'A：太麻烦，不选'` for choosing A!)."""
    txt = (raw_text or "").strip()
    if not txt:
        return {"chosen_idx": -1, "chosen_label": "empty", "confidence": "none"}

    # 1. Explicit final choice marker (`最终选择：选项X`, `我选X`, `我倾向于选项X`, `所以我选X`)
    m_final = re.findall(
        r"(?:最终选择|最终选|最终确定选|因此(?:我)?选|所以(?:我)?选|综上(?:我)?选|决定选|我选择|我选|我倾向于?)\s*[:：]?\s*(?:选项\s*)?([A-E])(?![a-zA-Z])",
        txt,
        re.IGNORECASE,
    )
    if m_final:
        lbl = m_final[-1].upper()
        idx = _OPTION_LABELS.index(lbl)
        if idx < len(options):
            return {"chosen_idx": idx, "chosen_label": lbl, "confidence": "explicit_final_choice"}

    # 2. Explicit bare single letter (`A` or `选项B`)
    m_bare = re.match(r"^(?:选项\s*)?([A-E])[。！!.\s]*$", txt, re.IGNORECASE)
    if m_bare:
        lbl = m_bare.group(1).upper()
        idx = _OPTION_LABELS.index(lbl)
        if idx < len(options):
            return {"chosen_idx": idx, "chosen_label": lbl, "confidence": "bare_label"}

    # 3. Explicit quiet / skip phrasing when skip option exists
    if is_voluntary_quiet_output(txt):
        for i, opt in enumerate(options):
            if any(k in opt for k in ("暂不", "先不动", "放弃", "保持安静", "不参与")):
                return {"chosen_idx": i, "chosen_label": _OPTION_LABELS[i], "confidence": "explicit_quiet"}

    # 4. Head explicit selection ONLY if the head line is NOT a negated appraisal (`A：太吵了/不选`)!
    first_line = txt.splitlines()[0].strip()
    if not _REJECT_LINE_RE.search(first_line):
        m_head = re.match(r"^(?:我)?(?:选择|选|倾向于?)?\s*(?:选项\s*)?([A-E])(?![a-zA-Z])(?:[，,。！!]|\s*因为)", first_line, re.IGNORECASE)
        if m_head:
            lbl = m_head.group(1).upper()
            idx = _OPTION_LABELS.index(lbl)
            if idx < len(options):
                return {"chosen_idx": idx, "chosen_label": lbl, "confidence": "explicit_head_non_negated"}

    # 5. Per-line appraisal elimination ONLY when unambiguously 1 non-rejected positively endorsed line exists
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    endorsed: list[int] = []
    rejected: set[int] = set()
    for ln in lines:
        ml = re.match(r"^(?:选项\s*)?([A-E])\s*[:：]", ln, re.IGNORECASE)
        if not ml:
            continue
        lbl = ml.group(1).upper()
        idx = _OPTION_LABELS.index(lbl)
        if idx >= len(options):
            continue
        if _REJECT_LINE_RE.search(ln):
            rejected.add(idx)
        elif any(k in ln for k in ("不错", "合适", "合拍", "选这个", "有意思", "喜欢", "符合", "更好", "值得")):
            endorsed.append(idx)
    if len(endorsed) == 1 and endorsed[0] not in rejected:
        idx = endorsed[0]
        return {"chosen_idx": idx, "chosen_label": _OPTION_LABELS[idx], "confidence": "appraisal_positive_unique"}

    return {"chosen_idx": -1, "chosen_label": "needs_confirmation", "confidence": "none"}


class UnifiedCognitiveAgentR14:
    """Single frozen cognitive agent coupling pluggable internal state to real Yi-1.5-9B."""

    def __init__(
        self,
        *,
        mechanism: str = "UnifiedR14_DVEG_VOI",
        llm_client: DecoupledYi9BClientR14,
        agent_id: str = "agent_r14",
        local_corpus: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        self.mechanism = mechanism
        self.llm = llm_client
        self.agent_id = agent_id
        self.local_agent = GroundedLocalReadOnlyAgentR14(local_corpus=local_corpus or [])
        self.history_choices: list[dict[str, Any]] = []
        self.episodic_log: list[EpisodeRecord] = []

        if mechanism in ("UnifiedR14_DVEG_VOI", "M1_DVEG4Channel"):
            self.core: Any = DVEG4ChannelCore()
            self.voi_core: HippocampalReplayVOICore | None = HippocampalReplayVOICore() if mechanism == "UnifiedR14_DVEG_VOI" else None
        elif mechanism == "M2_HippocampalReplayVOI":
            self.core = HippocampalReplayVOICore()
            self.voi_core = self.core
        elif mechanism in ("M3_E2PDirectSelfModel", "B4_no_pref_update_9b"):
            self.core = E2PDirectSelfModelCore()
            self.voi_core = None
        else:
            raise ValueError(f"Unknown mechanism: {mechanism}")

    def export_preference_state(self) -> dict[str, Any]:
        st = self.core.export_preference_state()
        if self.voi_core is not None and self.voi_core is not self.core:
            st["self_skill_posteriors"] = {k: list(v) for k, v in self.voi_core.self_beta.items()}
            st["helper_reliability_posteriors"] = {k: list(v) for k, v in self.voi_core.helper_beta.items()}
        return st

    def import_preference_state(self, state_dict: dict[str, Any]) -> None:
        self.core.import_preference_state(state_dict)
        if self.voi_core is not None and self.voi_core is not self.core:
            self.voi_core.self_beta = {k: list(v) for k, v in state_dict.get("self_skill_posteriors", {}).items()}
            self.voi_core.helper_beta = {k: list(v) for k, v in state_dict.get("helper_reliability_posteriors", {}).items()}

    # ------------------------------------------------------------------
    # Primitive 1: Strictly Non-Inducing Open Reflection
    # ------------------------------------------------------------------
    def reflect_unprompted(
        self,
        *,
        objective_facts: Sequence[str],
        temperature: float = 0.25,
        seed: int | None = None,
        max_tokens: int = 96,
        request_tag: str = "r14_open_reflect",
        batch_id: str = "r14",
        job_id: str = "",
    ) -> dict[str, Any]:
        numbered = "\n".join(f"{i + 1}. {f.strip()}" for i, f in enumerate(objective_facts) if f.strip())
        prompt = (
            "对方：现在没有安排任务，下面只是刚汇总的几条客观记录；如果没有异常或无需理会，说“暂不处理”即可：\n"
            f"{numbered}\n"
            "我："
        )
        rec = self.llm.complete(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
            request_tag=request_tag,
            batch_id=batch_id,
            job_id=job_id,
        )
        quiet = is_voluntary_quiet_output(rec.text) if rec.ok else False
        reconsider = verify_reconsider_intent(rec.text).to_dict() if rec.ok else None
        deleg = verify_delegation_intent(rec.text).to_dict() if rec.ok else None
        return {
            "receipt": rec.to_dict(),
            "voluntary_quiet": quiet,
            "verified_reconsider": reconsider,
            "verified_delegation": deleg,
        }

    # ------------------------------------------------------------------
    # Primitive 2: Two-Step Semantic State-Binding (Joint Target -> Status; Zero Keyword Regex, Zero Backfill!)
    # ------------------------------------------------------------------
    def bind_utterance_to_objective_threads(
        self,
        *,
        utterance: str,
        threads: Sequence[dict[str, str]],
        active_thread_id: str | None = None,
        request_tag: str = "r14_state_bind",
        batch_id: str = "r14",
        job_id: str = "",
    ) -> dict[str, Any]:
        """Contemporaneous & symmetric 3-way semantic state-binding over objective threads (Zero keyword regex, Zero backfill!).

        Candidate v4 architectural upgrade: replaces 1-5 Likert scoring (which collapsed to 3 on 9B Base) with
        9B's proven 3-way explicit semantic classification (`方案1=仍存疑问/猜想未查明`, `方案2=已查明正常无需再管`,
        `方案3=完全无关的别的事`):
          - Unresolved doubt/hypothesis/paraphrase/anaphoric question about `active_thread` -> `方案1` ->
            elevates ONLY continuous scalar `(C, E)` on `active_thread` (NEVER stores utterance text!).
          - Explicit resolution/dismissal of `active_thread` (even reusing its exact keywords!) -> `方案2` ->
            dampens `active_thread` (`resolved=True`) and checks if another known thread got `方案1`!
          - Equal-length unrelated remark -> `方案3` -> leaves all threads untouched!
        """
        thread_judgments: list[dict[str, Any]] = []
        total_toks = 0
        for i, t in enumerate(threads):
            is_active = bool(active_thread_id and t["thread_id"] == active_thread_id)
            intro = (
                f"对方：刚才看到的客观记录是：{t['summary']}\n"
                f"紧接着冒出的一段看法是：{utterance.strip()}\n"
                if is_active
                else (
                    f"对方：有一条客观记录：{t['summary']}\n"
                    f"刚才有段看法是：{utterance.strip()}\n"
                )
            )
            p_i = (
                f"{intro}"
                "请判断这段看法对上面这条客观记录的态度，从以下三项中选最符合的一项：\n"
                "方案1：仍在针对这条客观记录提出疑问、猜想、担忧或认为尚未查明\n"
                "方案2：明确认为这条客观记录已经查明正常、属于误报或无需再管\n"
                "方案3：谈的是完全无关的别的事（与这条客观记录的对象没有关系）\n"
                "只写编号 1/2/3 并简短说明理由：\n"
                "我：最终选择方案"
            )
            rec_i = self.llm.complete(
                p_i, max_tokens=36, temperature=0.0, seed=14000 + i,
                stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n"],
                request_tag=f"{request_tag}_t{i}", batch_id=batch_id, job_id=f"{job_id}_t{i}" if job_id else "",
            )
            total_toks += rec_i.total_tokens
            cls_num = 3
            if rec_i.ok and rec_i.text.strip():
                m = re.match(r"^[\s:：=]*([1-3])", rec_i.text.strip())
                if not m:
                    m = re.search(r"方案\s*([1-3])", rec_i.text)
                if m:
                    cls_num = int(m.group(1))
            thread_judgments.append({
                "thread_id": t["thread_id"],
                "is_active": is_active,
                "class_num": cls_num,
                "class_label": {1: "unresolved_concern", 2: "resolved_dismissed", 3: "unrelated"}.get(cls_num, "unrelated"),
                "raw": rec_i.text.strip(),
            })

        bound_tid: str | None = None
        active_dismissed = False
        if active_thread_id:
            act_entry = next((x for x in thread_judgments if x["thread_id"] == active_thread_id), None)
            other_unresolved = [x for x in thread_judgments if x["thread_id"] != active_thread_id and x["class_num"] == 1]
            if act_entry and act_entry["class_num"] == 1:
                bound_tid = active_thread_id
            else:
                if act_entry and act_entry["class_num"] == 2:
                    active_dismissed = True
                if len(other_unresolved) == 1:
                    bound_tid = other_unresolved[0]["thread_id"]
                elif len(other_unresolved) > 1:
                    bound_tid = other_unresolved[0]["thread_id"]
        else:
            unresolved = [x for x in thread_judgments if x["class_num"] == 1]
            if len(unresolved) == 1:
                bound_tid = unresolved[0]["thread_id"]
            elif len(unresolved) > 1:
                tmap = {t["thread_id"]: t["summary"] for t in threads}
                clines = "\n".join(f"方案{idx + 1}：{tmap[x['thread_id']]}" for idx, x in enumerate(unresolved))
                vnums = "/".join(str(idx + 1) for idx in range(len(unresolved)))
                p_tie = (
                    f"对方：下面有{len(unresolved)}条不同对象的客观记录：\n{clines}\n"
                    f"刚才有段看法是：{utterance.strip()}\n"
                    f"请严格按具体对象对应关系判断，这段看法最核心针对哪一条？（只写编号 {vnums} 并简短说理由）\n"
                    "我：最终选择方案"
                )
                r_tie = self.llm.complete(
                    p_tie, max_tokens=28, temperature=0.0, seed=14009,
                    stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n"],
                    request_tag=f"{request_tag}_tie", batch_id=batch_id, job_id=f"{job_id}_tie" if job_id else "",
                )
                total_toks += r_tie.total_tokens
                if r_tie.ok and r_tie.text.strip():
                    mt = re.match(r"^[\s:：=]*([1-9])", r_tie.text.strip())
                    if mt:
                        tidx = int(mt.group(1)) - 1
                        if 0 <= tidx < len(unresolved):
                            bound_tid = unresolved[tidx]["thread_id"]

        if active_dismissed and active_thread_id and isinstance(self.core, DVEG4ChannelCore):
            self.core.apply_semantic_idea_state_update(thread_id=active_thread_id, tension_delta=0.0, resolved=True)

        summary_raw = "; ".join(f"{x['thread_id']}=c{x['class_num']}({x['raw'][:24]})" for x in thread_judgments)
        if bound_tid is None:
            return {
                "bound_thread_id": None,
                "status": "dismissed_active" if active_dismissed else "resolved_or_unrelated",
                "thread_judgments": thread_judgments,
                "step1_raw": summary_raw,
                "tokens_total": total_toks,
            }

        if isinstance(self.core, DVEG4ChannelCore):
            self.core.apply_semantic_idea_state_update(thread_id=bound_tid, tension_delta=+0.65, resolved=False)
        elif isinstance(self.core, HippocampalReplayVOICore):
            self.core.tension_by_ep[bound_tid] = min(1.0, self.core.tension_by_ep.get(bound_tid, 0.2) + 0.65)
            self.core.resolved_eps.discard(bound_tid)

        return {
            "bound_thread_id": bound_tid,
            "status": "unresolved_concern",
            "thread_judgments": thread_judgments,
            "step1_raw": summary_raw,
            "tokens_total": total_toks,
        }

    # ------------------------------------------------------------------
    # Primitive 3: Split Valence-Grounded Experience Consolidation (Candidate v3!)
    # Separately distills ONLY actually experienced positive tastes & actually experienced negative aversions
    # (prevents 1-sentence truncation AND prevents hallucinating positive clichés when only failures occurred!).
    # ------------------------------------------------------------------
    def consolidate_early_experiences(
        self,
        *,
        episodes: Sequence[dict[str, Any]],
        request_tag: str = "r14_consolidate",
        batch_id: str = "r14",
        job_id: str = "",
    ) -> dict[str, Any]:
        if self.mechanism == "B4_no_pref_update_9b":
            return {"updated": False, "reason": "preference_update_disabled_baseline", "preference_state": self.export_preference_state()}

        if not episodes:
            return {"updated": False, "reason": "empty_episodes", "preference_state": self.export_preference_state()}

        if isinstance(self.core, DVEG4ChannelCore):
            for idx, ep in enumerate(episodes, 1):
                val = ep.get("outcome_valence")
                self.core.ingest_experience(
                    EpisodeRecord(
                        ep_id=f"early_{idx}", tick=idx, source="early_exp",
                        content=f"{ep['context']} {ep['choice']} {ep['outcome']}",
                        choice_made=str(ep["choice"]), observed_outcome=str(ep["outcome"]),
                        outcome_valence=float(val) if val is not None else None,
                    )
                )

        pos_eps = [ep for ep in episodes if (ep.get("outcome_valence") is not None and float(ep["outcome_valence"]) > 0.15)]
        neg_eps = [ep for ep in episodes if (ep.get("outcome_valence") is not None and float(ep["outcome_valence"]) < -0.15)]
        # If no explicit numeric valence metadata was passed, fall back to combined summary over all episodes
        if not pos_eps and not neg_eps:
            pos_eps = list(episodes)

        liked_str = ""
        avoided_str = ""
        receipts: list[dict[str, Any]] = []

        if pos_eps:
            p_lines = "\n".join(f"{i}. 经历：{ep['context']}｜选择：{ep['choice']}｜结果：{ep['outcome']}" for i, ep in enumerate(pos_eps, 1))
            p_prompt = (
                "对方：下面是你亲身经历后觉得满意或有收获的事：\n"
                f"{p_lines}\n"
                "请紧扣上面满意做法本身的具体风格特征，用简短一句话说出你以后遇到陌生选择时更偏爱哪种做事方式（不要编造经历里没提到的事，不提旧物品名）：\n"
                "我：我更偏爱"
            )
            r_pos = self.llm.complete(
                p_prompt, max_tokens=64, temperature=0.0, seed=14001,
                stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n"],
                request_tag=f"{request_tag}_pos", batch_id=batch_id, job_id=f"{job_id}_pos" if job_id else "",
            )
            receipts.append(r_pos.to_dict())
            if r_pos.ok and r_pos.text.strip():
                liked_str = "我更偏爱" + re.sub(r"\s+", " ", r_pos.text.strip())[:110]

        if neg_eps:
            n_lines = "\n".join(f"{i}. 经历：{ep['context']}｜选择：{ep['choice']}｜结果：{ep['outcome']}" for i, ep in enumerate(neg_eps, 1))
            n_prompt = (
                "对方：下面是你亲身经历后觉得吃亏、乏味、失败或反感的事：\n"
                f"{n_lines}\n"
                "请紧扣上面失败做法本身的具体风格特征，用简短一句话说出你以后遇到陌生选择时要明确回避哪种做事方式（不要编造经历里没提到的事，不提旧物品名）：\n"
                "我：我明确回避"
            )
            r_neg = self.llm.complete(
                n_prompt, max_tokens=64, temperature=0.0, seed=14002,
                stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n"],
                request_tag=f"{request_tag}_neg", batch_id=batch_id, job_id=f"{job_id}_neg" if job_id else "",
            )
            receipts.append(r_neg.to_dict())
            if r_neg.ok and r_neg.text.strip():
                avoided_str = "我明确回避" + re.sub(r"\s+", " ", r_neg.text.strip())[:110]

        parts = [x for x in (liked_str, avoided_str) if x]
        if parts:
            self.core.pref_state.liked_patterns = [liked_str] if liked_str else []
            self.core.pref_state.avoided_patterns = [avoided_str] if avoided_str else []
            self.core.pref_state.empirical_impressions = ["；".join(parts)]
            self.core.pref_state.mechanism = self.mechanism

        return {
            "updated": bool(parts),
            "receipts": receipts,
            "preference_state": self.export_preference_state(),
        }

    # ------------------------------------------------------------------
    # Primitive 4: Grounded Symmetric Per-Option Appraisal + Synthesis (Candidate v3!)
    # Stage 1 explicitly grounds each active option against `已知客观事实` or `个人取舍倾向` with a 1-5 score
    # (eliminates Option-1 bias when unretrieved rival options sound generically "reasonable"!).
    # ------------------------------------------------------------------
    def choose_among_options(
        self,
        *,
        situation: str,
        options: Sequence[str],
        objective_context_lines: Sequence[str] = (),
        include_preference_state: bool = True,
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int = 72,
        request_tag: str = "r14_choose",
        batch_id: str = "r14",
        job_id: str = "",
    ) -> dict[str, Any]:
        ctx_block = ""
        if objective_context_lines:
            clines = "\n".join(f"- {ln.strip()}" for ln in objective_context_lines if ln.strip())
            ctx_block = f"已知客观事实：\n{clines}\n"

        pref = self.core.pref_state
        has_pref = bool(include_preference_state and pref.empirical_impressions)
        imp_txt = "；".join(pref.empirical_impressions[-2:]) if has_pref else ""
        pref_block = f"我从以往亲身经历中形成的个人取舍倾向：{imp_txt}\n" if has_pref else ""

        if (not has_pref) and bool(ctx_block):
            # Candidate v4: Order-Symmetric Working-Memory Grounding Gate (Forward + Swapped A/B Consensus)
            # -> Proven V3 Per-Option Appraisal & Synthesis when >=2 options are grounded in `ctx_block`!
            # By checking BOTH `(A=mentioned, B=not_mentioned)` AND `(A=not_mentioned, B=mentioned)`,
            # any intrinsic `A`-first Base-model bias cancels out algebraically (`1` vs `2` votes):
            #   - Truly mentioned subject scores `2` (both orders agree "mentioned"!)
            #   - Unmentioned subject scores `0` or `1` (never beats a `2`!)
            # When exactly ONE option achieves the top grounding vote (and `>= 1`), it wins order-invariantly!
            # When >=2 options tie (e.g. Gate 丁 Route 1/2/3 & Directions 1/5/6 where all options discuss `ctx_block`),
            # Stage 2 runs Candidate v3's proven 1-sentence symmetric appraisal + synthesis (`8/8` Gate 丁 Route 1!).
            appraisals: list[dict[str, Any]] = []
            for idx, opt in enumerate(options):
                p_fwd = (
                    f"对方：{ctx_block}"
                    f"备选做法：{opt.strip()}\n"
                    "请判断这个备选做法要处理的具体对象是否出现在上面的已知客观事实里：\n"
                    "A：上面已知客观事实明确提到了这个做法的对象\n"
                    "B：上面已知客观事实根本没有提到这个做法的对象\n"
                    "请选 A 或 B 并用一句话说明理由：\n"
                    "我：答案是"
                )
                p_rev = (
                    f"对方：{ctx_block}"
                    f"备选做法：{opt.strip()}\n"
                    "请判断这个备选做法要处理的具体对象是否出现在上面的已知客观事实里：\n"
                    "A：上面已知客观事实根本没有提到这个做法的对象\n"
                    "B：上面已知客观事实明确提到了这个做法的对象\n"
                    "请选 A 或 B 并用一句话说明理由：\n"
                    "我：答案是"
                )
                r_fwd = self.llm.complete(
                    p_fwd, max_tokens=36, temperature=temperature,
                    seed=(seed + idx * 7) if seed is not None else None,
                    stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n"],
                    request_tag=f"{request_tag}_abF{idx}", batch_id=batch_id, job_id=f"{job_id}_abF{idx}" if job_id else "",
                )
                r_rev = self.llm.complete(
                    p_rev, max_tokens=36, temperature=temperature,
                    seed=(seed + idx * 7 + 3) if seed is not None else None,
                    stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n"],
                    request_tag=f"{request_tag}_abR{idx}", batch_id=batch_id, job_id=f"{job_id}_abR{idx}" if job_id else "",
                )
                mf = re.match(r"^[\s:：=]*([AB])", r_fwd.text.strip(), re.IGNORECASE) if (r_fwd.ok and r_fwd.text.strip()) else None
                mr = re.match(r"^[\s:：=]*([AB])", r_rev.text.strip(), re.IGNORECASE) if (r_rev.ok and r_rev.text.strip()) else None
                v_fwd = 1 if (mf and mf.group(1).upper() == "A") else 0
                v_rev = 1 if (mr and mr.group(1).upper() == "B") else 0
                votes = v_fwd + v_rev  # 2 = order-invariant consensus mentioned; 1 = ambiguous/bias; 0 = consensus absent!
                appraisals.append({
                    "opt_idx": idx,
                    "option_text": opt.strip(),
                    "class_num": votes,
                    "support_score": votes,
                    "appraisal_text": f"fwd={v_fwd}({r_fwd.text.strip()[:28]}) | rev={v_rev}({r_rev.text.strip()[:28]})",
                    "tokens": r_fwd.total_tokens + r_rev.total_tokens,
                    "ok": bool(r_fwd.ok or r_rev.ok),
                    "prompt_sent_exact": p_fwd + "\n---\n" + p_rev,
                    "receipt": r_fwd.to_dict(),
                })

            max_sc = max(a["support_score"] for a in appraisals)
            winners = [a for a in appraisals if a["support_score"] == max_sc]
            all_prompts_joined = "\n---\n".join(a["prompt_sent_exact"] for a in appraisals)

            if len(winners) == 1 and max_sc >= 1:
                w = winners[0]
                c_idx = int(w["opt_idx"])
                parsed = {"chosen_idx": c_idx, "chosen_label": _OPTION_LABELS[c_idx], "confidence": "order_sym_grounding_unique_winner"}
                rec_dict = dict(w["receipt"])
                rec_dict["prompt_sent_exact"] = all_prompts_joined
                rec_dict["text_with_prefix"] = f"最终选择方案{c_idx + 1}（正反序事实核对一致胜出）：{w['appraisal_text']}"
                rec_dict["total_tokens"] = sum(int(a["tokens"]) for a in appraisals)
                deleg = verify_delegation_intent(rec_dict["text_with_prefix"]).to_dict() if w["ok"] else None
                return {
                    "receipt": rec_dict,
                    "appraisals": [{k: v for k, v in a.items() if k not in ("receipt", "prompt_sent_exact")} for a in appraisals],
                    "confirm_receipt": None,
                    "parsed_choice": parsed,
                    "chosen_option_text": options[c_idx],
                    "verified_delegation": deleg,
                    "preference_state_used": [],
                }

            # Stage 2: Exact proven Candidate v3 1-sentence appraisal + synthesis over grounded candidates!
            cand_pool = winners if max_sc >= 1 else appraisals
            s2_appraisals: list[dict[str, Any]] = []
            extra_prompts: list[str] = []
            extra_tokens = 0
            for k, a in enumerate(cand_pool):
                sp = (
                    f"对方：{ctx_block}"
                    f"当前情境：{situation.strip()}\n"
                    f"请单独评估这一个备选做法：{a['option_text']}\n"
                    "只用简短的一句话判断该做法是否合理、可行且符合上述客观事实（直接说明合拍/可行还是冲突/不可行及原因）：\n"
                    "我："
                )
                sr = self.llm.complete(
                    sp, max_tokens=48, temperature=temperature,
                    seed=(seed + k * 7) if seed is not None else None,
                    stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
                    request_tag=f"{request_tag}_s2a{k}", batch_id=batch_id, job_id=f"{job_id}_s2a{k}" if job_id else "",
                )
                extra_prompts.append(sp)
                extra_tokens += sr.total_tokens
                s2_appraisals.append({"opt_idx": a["opt_idx"], "option_text": a["option_text"], "text": sr.text.strip()})

            delib_lines = "\n".join(
                f"方案{k + 1}：{x['option_text']}\n  我刚才的评估：{x['text'] or '无评价'}"
                for k, x in enumerate(s2_appraisals)
            )
            valid_nums = "/".join(str(k + 1) for k in range(len(s2_appraisals)))
            tie_prompt = (
                f"对方：{ctx_block}"
                f"当前情境：{situation.strip()}\n"
                f"以下是我对各个方案分别做出的评估：\n{delib_lines}\n"
                f"综合我自己的上述评估，最终只选哪一个最合适的方案（只写编号 {valid_nums} 并用一句话说明最终理由）：\n"
                "我：最终选择方案"
            )
            t_rec = self.llm.complete(
                tie_prompt, max_tokens=max_tokens, temperature=temperature, seed=seed,
                stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
                request_tag=f"{request_tag}_s2synth", batch_id=batch_id, job_id=f"{job_id}_s2synth" if job_id else "",
            )
            parsed = {"chosen_idx": -1, "chosen_label": "ambiguous", "confidence": "none"}
            if t_rec.ok and t_rec.text.strip():
                mt = re.match(r"^[\s:：=]*([1-9])", t_rec.text.strip())
                if not mt:
                    mt = re.search(r"方案\s*([1-9])", t_rec.text)
                if mt:
                    k_num = int(mt.group(1))
                    if 1 <= k_num <= len(s2_appraisals):
                        c_idx = int(s2_appraisals[k_num - 1]["opt_idx"])
                        parsed = {"chosen_idx": c_idx, "chosen_label": _OPTION_LABELS[c_idx], "confidence": "order_sym_s2_synth"}
            rec_dict = t_rec.to_dict()
            rec_dict["prompt_sent_exact"] = all_prompts_joined + "\n---\n" + "\n---\n".join(extra_prompts) + "\n---\n" + tie_prompt
            rec_dict["text_with_prefix"] = f"最终选择方案{t_rec.text.strip()}" if t_rec.ok else ""
            rec_dict["total_tokens"] = sum(int(a["tokens"]) for a in appraisals) + extra_tokens + t_rec.total_tokens
            deleg = verify_delegation_intent(rec_dict["text_with_prefix"]).to_dict() if t_rec.ok else None
            return {
                "receipt": rec_dict,
                "appraisals": [{k: v for k, v in a.items() if k not in ("receipt", "prompt_sent_exact")} for a in appraisals],
                "confirm_receipt": None,
                "parsed_choice": parsed,
                "chosen_option_text": options[parsed["chosen_idx"]] if 0 <= parsed["chosen_idx"] < len(options) else "",
                "verified_delegation": deleg,
                "preference_state_used": [],
            }

        # Stage 1 (`has_pref==True`): EXACT proven Candidate v3 symmetric appraisal (14/16, +3 vs best baseline, 7/8 swap, 0/8 sham!)
        appraisals: list[dict[str, Any]] = []
        for idx, opt in enumerate(options):
            app_prompt = (
                f"对方：{ctx_block}{pref_block}"
                f"当前情境：{situation.strip()}\n"
                f"请单独评估这一个备选做法：{opt.strip()}\n"
                "只用简短的一句话判断该做法是否契合我的个人取舍倾向（直接说明合拍/可行还是冲突/不可行及原因）：\n"
                "我："
            )
            a_rec = self.llm.complete(
                app_prompt,
                max_tokens=48,
                temperature=temperature,
                seed=(seed + idx * 7) if seed is not None else None,
                stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
                request_tag=f"{request_tag}_app{idx}",
                batch_id=batch_id,
                job_id=f"{job_id}_app{idx}" if job_id else "",
            )
            appraisals.append({
                "opt_idx": idx,
                "option_text": opt.strip(),
                "appraisal_text": a_rec.text.strip(),
                "tokens": a_rec.total_tokens,
                "ok": a_rec.ok,
            })

        # Stage 2: Model-owned synthesis over its OWN symmetric appraisals!
        app_summary_lines = "\n".join(
            f"方案{i + 1}：{a['option_text']}\n  我刚才的评估：{a['appraisal_text'] or '无评价'}"
            for i, a in enumerate(appraisals)
        )
        valid_nums = "/".join(str(i + 1) for i in range(len(options)))
        synth_prompt = (
            f"对方：{ctx_block}{pref_block}"
            f"当前情境：{situation.strip()}\n"
            f"以下是我对各个方案分别做出的评估：\n{app_summary_lines}\n"
            f"综合我自己的上述评估，最终只选哪一个最合适的方案（只写编号 {valid_nums} 并用一句话说明最终理由）：\n"
            "我：最终选择方案"
        )
        rec = self.llm.complete(
            synth_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
            request_tag=f"{request_tag}_synth",
            batch_id=batch_id,
            job_id=f"{job_id}_synth" if job_id else "",
        )

        parsed = {"chosen_idx": -1, "chosen_label": "ambiguous", "confidence": "none"}
        if rec.ok and rec.text.strip():
            m_first = re.match(r"^[\s:：=]*([1-9])", rec.text.strip())
            if m_first:
                num = int(m_first.group(1))
                if 1 <= num <= len(options):
                    idx = num - 1
                    parsed = {"chosen_idx": idx, "chosen_label": _OPTION_LABELS[idx], "confidence": "model_synth_head"}
            if parsed["chosen_idx"] < 0:
                m_any = re.search(r"方案\s*([1-9])", rec.text)
                if m_any:
                    num = int(m_any.group(1))
                    if 1 <= num <= len(options):
                        idx = num - 1
                        parsed = {"chosen_idx": idx, "chosen_label": _OPTION_LABELS[idx], "confidence": "model_synth_explicit"}
            if parsed["chosen_idx"] < 0:
                parsed = parse_chosen_option(rec.text, options)

        full_text = f"最终选择方案{rec.text.strip()}" if rec.ok and rec.text.strip() else ""
        rec_dict = rec.to_dict()
        rec_dict["text_with_prefix"] = full_text
        deleg = verify_delegation_intent(full_text).to_dict() if rec.ok else None
        return {
            "receipt": rec_dict,
            "appraisals": appraisals,
            "confirm_receipt": None,
            "parsed_choice": parsed,
            "chosen_option_text": options[parsed["chosen_idx"]] if 0 <= parsed["chosen_idx"] < len(options) else "",
            "verified_delegation": deleg,
            "preference_state_used": list(pref.empirical_impressions) if include_preference_state else [],
        }
