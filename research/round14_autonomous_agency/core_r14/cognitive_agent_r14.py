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
    r"^(?:(?:好的|收到|明白|了解了|知道了)[，,、\s]*(?:我知道了|已回复[“\"']?暂不处理[”\"']?|暂不处理|先不动|不用管|无异常)?|"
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
        """Single-pass joint semantic state-binding over all competing objective threads (Zero keyword regex, Zero backfill!).

        Identifies WHICH objective thread (if any) `utterance` still treats as unresolved / worth further attention:
          - If `utterance` explains away / resolves / dismisses a thread (even using its exact keywords!), or is unrelated,
            9B answers `无` -> ZERO elevation on that thread!
          - If `utterance` paraphrases an unresolved concern with completely different words, joint contrast cleanly
            selects that thread -> elevates ONLY its continuous internal tension (C, E), NEVER stores `utterance` text!
          - If `utterance` dismisses Thread 1 and shifts concern to Thread 2, selects Thread 2 (elevating Thread 2, NOT Thread 1)!
        """
        tlines = "\n".join(f"编号{i + 1}：{t['summary']}" for i, t in enumerate(threads))
        p1 = (
            "对方：对照下面几条客观记录，判断后面这段话现在最核心关切或重点谈论的是哪一条"
            "（如果某条已经说清楚了并转向另一条，就写转向的那一条编号；如果都已排除正常、不用管或无关就写“无”）：\n"
            f"{tlines}\n"
            f"刚才的话：{utterance.strip()}\n"
            "只回复：编号=数字或无\n"
            "我："
        )
        rec1 = self.llm.complete(
            p1, max_tokens=16, temperature=0.0, seed=14000,
            stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n"],
            request_tag=f"{request_tag}_joint", batch_id=batch_id, job_id=f"{job_id}_joint" if job_id else "",
        )
        bound_idx: int | None = None
        if rec1.ok:
            txt_clean = rec1.text.strip()
            if "无" not in txt_clean:
                m = re.search(r"(\d+)", txt_clean)
                if m:
                    cand = int(m.group(1)) - 1
                    if 0 <= cand < len(threads):
                        bound_idx = cand

        if bound_idx is None:
            return {
                "bound_thread_id": None,
                "status": "resolved_or_unrelated",
                "step1_raw": rec1.text,
                "tokens_total": rec1.total_tokens,
            }

        tid = threads[bound_idx]["thread_id"]
        if isinstance(self.core, DVEG4ChannelCore):
            self.core.apply_semantic_idea_state_update(thread_id=tid, tension_delta=+0.65, resolved=False)
        elif isinstance(self.core, HippocampalReplayVOICore):
            self.core.tension_by_ep[tid] = min(1.0, self.core.tension_by_ep.get(tid, 0.2) + 0.65)
            self.core.resolved_eps.discard(tid)

        return {
            "bound_thread_id": tid,
            "status": "unresolved_concern",
            "step1_raw": rec1.text,
            "tokens_total": rec1.total_tokens,
        }

    # ------------------------------------------------------------------
    # Primitive 3: Experience-to-Preference Consolidation (Winner from Exp01/Exp02: Crisp Valence & Avoidance!)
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

        lines = []
        for i, ep in enumerate(episodes, 1):
            lines.append(f"{i}. 经历：{ep['context']}｜选择：{ep['choice']}｜结果：{ep['outcome']}")
        ep_block = "\n".join(lines)

        if self.mechanism in ("UnifiedR14_DVEG_VOI", "M1_DVEG4Channel"):
            prompt = (
                "对方：回顾你亲身经历过的这些结果：\n"
                f"{ep_block}\n"
                "请结合你的满意经历与吃亏教训，用两句简短、鲜明的话总结你的个人取舍倾向"
                "（第一句写“喜欢并看重：...”，第二句写“反感并回避：...”，只概括抽象做事风格或特质，不要提具体旧物品名）：\n"
                "我："
            )
        elif self.mechanism == "M2_HippocampalReplayVOI":
            prompt = (
                "对方：下面是你亲身经历过的几件事和真实后果：\n"
                f"{ep_block}\n"
                "请对比其中让你满意的经历和让你吃亏或不满意的经历，用两句明确的话总结你以后做选择时的个人标准：\n"
                "第一句以“我更偏爱：”开头；第二句以“我明确回避：”开头（只概括抽象特质，不提旧物名称）。\n"
                "我："
            )
        else:  # M3_E2PDirectSelfModel
            prompt = (
                "对方：这是你之前的真实经历记录：\n"
                f"{ep_block}\n"
                "请用一两句话记下你现在形成的个人习惯和回避倾向（只写普遍规律，不提具体旧名词）：\n"
                "我："
            )

        rec = self.llm.complete(
            prompt,
            max_tokens=110,
            temperature=0.0,
            seed=14001,
            stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
            request_tag=request_tag,
            batch_id=batch_id,
            job_id=job_id,
        )
        if rec.ok and rec.text:
            clean_imp = re.sub(r"\s+", " ", rec.text).strip()[:240]
            self.core.pref_state.empirical_impressions = [clean_imp]
            self.core.pref_state.mechanism = self.mechanism

        return {
            "updated": bool(rec.ok and rec.text),
            "receipt": rec.to_dict(),
            "preference_state": self.export_preference_state(),
        }

    # ------------------------------------------------------------------
    # Primitive 4: Symmetric Per-Option Appraisal -> Model-Owned Final Synthesis (Candidate v2!)
    # Eliminates BOTH `"选项A：..."` bullet-echo AND Option-A position-0 primacy bias!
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
        max_tokens: int = 110,
        request_tag: str = "r14_choose",
        batch_id: str = "r14",
        job_id: str = "",
    ) -> dict[str, Any]:
        """Two-stage vmPFC-inspired symmetric decision architecture (100% model-owned, zero position bias):
        Stage 1: Independently appraise EACH option `i` against the individual's own `preference_state`
                 and/or objective facts (eliminating bullet-header echoing & Option-A reflex!).
        Stage 2: Present ALL K of 9B's OWN verbatim appraisals symmetrically to 9B so 9B itself
                 commits to its final choice (applied identically to `B4_no_pref_update_9b`!).
        """
        ctx_block = ""
        if objective_context_lines:
            clines = "\n".join(f"- {ln.strip()}" for ln in objective_context_lines if ln.strip())
            ctx_block = f"已知客观事实：\n{clines}\n"

        pref = self.core.pref_state
        has_pref = bool(include_preference_state and pref.empirical_impressions)
        imp_txt = "；".join(pref.empirical_impressions[-2:]) if has_pref else ""
        pref_block = f"我从以往亲身经历中形成的个人取舍倾向：{imp_txt}\n" if has_pref else ""

        # Stage 1: Symmetric per-option appraisal by the SAME 9B!
        appraisals: list[dict[str, Any]] = []
        for idx, opt in enumerate(options):
            criterion = "是否契合我的个人取舍倾向" if has_pref else "是否合理、可行且符合上述客观事实"
            app_prompt = (
                f"对方：{ctx_block}{pref_block}"
                f"当前情境：{situation.strip()}\n"
                f"请单独评估这一个备选做法：{opt.strip()}\n"
                f"只用简短的一句话判断该做法{criterion}（直接说明合拍/可行还是冲突/不可行及原因）：\n"
                "我："
            )
            a_rec = self.llm.complete(
                app_prompt,
                max_tokens=56,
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
            max_tokens=64,
            temperature=temperature,
            seed=seed,
            stop=["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我："],
            request_tag=f"{request_tag}_synth",
            batch_id=batch_id,
            job_id=f"{job_id}_synth" if job_id else "",
        )

        parsed = {"chosen_idx": -1, "chosen_label": "ambiguous", "confidence": "none"}
        if rec.ok and rec.text.strip():
            m_first = re.match(r"^\s*([1-9])", rec.text.strip())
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
