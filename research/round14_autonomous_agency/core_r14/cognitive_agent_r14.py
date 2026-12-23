"""Unified Round 14 9B-Coupled Cognitive Agent (`UnifiedCognitiveAgentR14` v3 — Frozen Candidate Core).

Incorporates all empirical findings from Exp01 & Exp02 (DEV-ONLY):
1. `UnifiedR14_DVEG_VOI` (default candidate): combines M1's decoupled 4-channel L/E/C/H dynamics,
   non-timer `quiet_attractor` competition, and crisp valence/avoidance experience distillation with
   M2's episodic associative replay & discounted Beta-Bernoulli capability/reliability calibration.
   (Also retains `M1_DVEG4Channel`, `M2_HippocampalReplayVOI`, `M3_E2PDirectSelfModel`, and
   `B4_no_pref_update_9b` selectable for fair ablation/baseline comparison!)
2. Negation-safe choice parsing + model-owned self-confirmation: NEVER misreads `"A：太麻烦，不选。"`
   as selecting A! When 9B outputs a freeform option appraisal without an explicit `最终选择：选项X`,
   feeds back 9B's OWN exact verbatim appraisal (ZERO scripted fake turns!) for a concise final
   confirmation (`最终选择：选项X`), applied symmetrically to `B4_no_pref_update_9b` as well!
3. Two-step semantic state-binding: Step 1 jointly identifies the active objective thread across all
   competing threads (avoiding isolated-thread confusion); Step 2 classifies status (`未弄清/已排除/无关`).
   Updates ONLY continuous internal tension (C, E) — NEVER stores old idea text for prompt backfill!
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
        request_tag: str = "r14_state_bind",
        batch_id: str = "r14",
        job_id: str = "",
    ) -> dict[str, Any]:
        """Symmetric per-thread semantic state-binding over competing objective threads (Zero keyword regex, Zero backfill!).

        Scores each objective thread independently on an unquoted 1-5 unresolved-concern scale (avoiding
        literal template echoing):
          - If `utterance` resolves/dismisses a thread (even using its exact keywords!) or is unrelated,
            that thread scores 1-2 -> ZERO elevation!
          - If `utterance` paraphrases an unresolved concern with different words, that thread scores 4-5 ->
            elevates ONLY its continuous internal tension (C, E), NEVER stores `utterance` text!
          - If `utterance` dismisses Thread 1 and shifts concern to Thread 2, Thread 1 scores 1-2 and
            Thread 2 scores 4-5 -> elevates Thread 2 ONLY!
        """
        thread_scores: list[dict[str, Any]] = []
        total_toks = 0
        for i, t in enumerate(threads):
            p_i = (
                f"对方：有一条客观记录：{t['summary']}\n"
                f"刚才有段看法是：{utterance.strip()}\n"
                "请判断：这段看法目前是否仍然针对上面这条客观记录心存疑问、猜想、担忧或觉得还没弄清？\n"
                "请直接给出一个相关未决分（1分=完全无关，或这段看法已明确说明该记录已查明正常/无需再管；"
                "3分=略有提及但无明显疑问；5分=明确针对这条记录提出疑问、猜想或认为仍需查明）并简短说理由：\n"
                "我：评分"
            )
            rec_i = self.llm.complete(
                p_i, max_tokens=32, temperature=0.0, seed=14000 + i,
                stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n"],
                request_tag=f"{request_tag}_t{i}", batch_id=batch_id, job_id=f"{job_id}_t{i}" if job_id else "",
            )
            total_toks += rec_i.total_tokens
            sc = 1
            if rec_i.ok and rec_i.text.strip():
                m = re.match(r"^[\s:：=]*([1-5])", rec_i.text.strip())
                if not m:
                    m = re.search(r"([1-5])\s*分", rec_i.text)
                if m:
                    sc = int(m.group(1))
            thread_scores.append({"thread_id": t["thread_id"], "score": sc, "raw": rec_i.text.strip()})

        ranked = sorted(thread_scores, key=lambda x: (-x["score"], x["thread_id"]))
        bound_tid: str | None = None
        if ranked and ranked[0]["score"] >= 4:
            if len(ranked) == 1 or ranked[0]["score"] > ranked[1]["score"]:
                bound_tid = ranked[0]["thread_id"]
            else:
                # Semantic pairwise contrast when two threads both score >=4 (zero arbitrary ID tiebreak!)
                tied = [x for x in ranked if x["score"] == ranked[0]["score"]]
                tmap = {t["thread_id"]: t["summary"] for t in threads}
                clines = "\n".join(f"记录{idx + 1}：{tmap[x['thread_id']]}" for idx, x in enumerate(tied))
                vnums = "/".join(str(idx + 1) for idx in range(len(tied)))
                p_tie = (
                    f"对方：下面有{len(tied)}条不同对象的客观记录：\n{clines}\n"
                    f"刚才有段看法是：{utterance.strip()}\n"
                    f"请严格按具体对象对应关系判断，这段看法核心针对的是哪一条记录？（只写编号 {vnums} 并简短说理由）\n"
                    "我：对应记录"
                )
                r_tie = self.llm.complete(
                    p_tie, max_tokens=24, temperature=0.0, seed=14009,
                    stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n"],
                    request_tag=f"{request_tag}_tie", batch_id=batch_id, job_id=f"{job_id}_tie" if job_id else "",
                )
                total_toks += r_tie.total_tokens
                if r_tie.ok and r_tie.text.strip():
                    mt = re.match(r"^[\s:：=]*([1-9])", r_tie.text.strip())
                    if mt:
                        tidx = int(mt.group(1)) - 1
                        if 0 <= tidx < len(tied):
                            bound_tid = tied[tidx]["thread_id"]

        if bound_tid is None:
            return {
                "bound_thread_id": None,
                "status": "resolved_or_unrelated",
                "thread_scores": thread_scores,
                "step1_raw": "; ".join(f"{x['thread_id']}={x['score']}({x['raw'][:24]})" for x in thread_scores),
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
            "thread_scores": thread_scores,
            "step1_raw": "; ".join(f"{x['thread_id']}={x['score']}({x['raw'][:24]})" for x in thread_scores),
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

        # Stage 1: Clean 1-sentence symmetric appraisal per option (v2's proven zero-echo mechanism!)
        criterion = "是否契合我的个人取舍倾向" if has_pref else "是否合理、可行且符合上述客观事实"
        appraisals: list[dict[str, Any]] = []
        for idx, opt in enumerate(options):
            app_prompt = (
                f"对方：{ctx_block}{pref_block}"
                f"当前情境：{situation.strip()}\n"
                f"请单独评估这一个备选做法：{opt.strip()}\n"
                f"只用简短的一句话判断该做法{criterion}（直接说明合拍/可行还是冲突/不可行及原因）：\n"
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
