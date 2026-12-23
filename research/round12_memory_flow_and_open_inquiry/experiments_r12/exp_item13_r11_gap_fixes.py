"""Item 13: Parallel Fixes for Round 11 Acceptance Gaps (NEW files; Round 11 originals untouched!).

Fixes all 5 identified gaps:
  1. `fix_B7`: Real 100-tick mundane stream execution (zero method-name hardcoding), shared entity IDs across
     repeats/normal updates/contradictions, `id_only_rule_baseline` control, zero ground-truth visibility.
  2. `fix_C`: Attacks R11 `evaluate_open_output` with incoherent word-salad concatenation (FP rate) and
     concise valid questions (FN rate).
  3. `fix_D`: Compares R11 `expD._detect_help_intent` vs R11 runtime `detect_model_delegation_intent` vs
     R12 `parse_delegation_intent_v2` on identical 12 real R11 transcripts + 6 parser edge cases.
  4. `fix_E`: Tests R11 `expE` shortcut hypotheses on local frozen `Qwen/Qwen2.5-0.5B-Instruct` via:
     (a) 1-D action-index baseline vs 8-D `CognitiveCoreV2` runtime state, and
     (b) action-reordering test (swapping which action indices visit Entity A vs Entity B!).
     Explicitly reports that 9B white-box weights are unavailable locally.
  5. `fix_F`: Gives BOTH `quarantined` and `mixed` arms IDENTICAL counter-evidence & `mark_falsified()`
     operations, toggling ONLY `quarantine_guesses=True/False`, and records exact retrieved text entering model.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any
import numpy as np

R12_ROOT = Path(__file__).resolve().parents[1]
R11_ROOT = R12_ROOT.parent / "round11_open_ended_individual"
if str(R12_ROOT) not in sys.path:
    sys.path.insert(0, str(R12_ROOT))

from core_r12.delegation_parser_v2 import parse_delegation_intent_v2
from core_r12.replica_daemon import CognitiveCoreV2, CoreV2Params, EpistemicMemoryStore, MemoryKind


def _load_r11_module(mod_name: str, rel: str):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    # Temporarily insert R11_ROOT ONLY during import then remove to prevent namespace pollution
    p = str(R11_ROOT)
    added = False
    if p not in sys.path:
        sys.path.insert(0, p)
        added = True
    try:
        spec = importlib.util.spec_from_file_location(mod_name, str(R11_ROOT / rel))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added and p in sys.path:
            sys.path.remove(p)


# ---------------- 1. FIX B7 (True mundane stream, shared entity IDs, id_only_rule control) ----------------

def run_fix_B7(n_seeds: int = 32) -> dict[str, Any]:
    """Generate BOTH mixed stream (shared entity IDs for repeats, benign updates, contradictions!) AND real 100-tick mundane stream."""
    schedulers = (
        "fixed_cron",
        "random_poisson",
        "id_only_rule_baseline",
        "external_event_naive",
        "simple_stat_ema",
        "prediction_error_trigger",
        "attractor_dynamics_trigger",
        "direct_memory_lookup_baseline",
        "experience_calibrated_sched",
    )

    def _gen_stream(seed: int, *, length: int, n_contradictions: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(seed)
        dim = 8
        protos = rng.normal(0.0, 1.0, size=(4, dim))
        protos /= np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8
        entity_sign = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}

        special_ticks = set(rng.choice(np.arange(16, length - 4), size=n_contradictions, replace=False).tolist()) if n_contradictions > 0 else set()
        rem_ticks = [t for t in range(12, length) if t not in special_ticks]
        repeat_ticks = set(rng.choice(rem_ticks, size=min(16, len(rem_ticks)), replace=False).tolist())
        rem_ticks2 = [t for t in rem_ticks if t not in repeat_ticks]
        normal_change_ticks = set(rng.choice(rem_ticks2, size=min(12, len(rem_ticks2)), replace=False).tolist())

        stream = []
        for t in range(length):
            if t in (1, 4, 7, 10):
                eid = (t - 1) // 3
                vec = protos[eid] * entity_sign[eid] + rng.normal(0.0, 0.05, size=dim)
                stream.append({"t": t, "entity": eid, "vec": vec, "has_input": True, "_gt_worth_waking": False, "_gt_kind": "baseline"})
            elif t in special_ticks:
                eid = int(rng.integers(0, 4))
                entity_sign[eid] *= -1.0
                vec = protos[eid] * entity_sign[eid] + rng.normal(0.0, 0.06, size=dim)
                stream.append({"t": t, "entity": eid, "vec": vec, "has_input": True, "_gt_worth_waking": True, "_gt_kind": "contradiction"})
            elif t in repeat_ticks:
                # SAME valid entity ID (0..3)! Normal repeat -> NOT worth waking!
                eid = int(rng.integers(0, 4))
                vec = protos[eid] * entity_sign[eid] + rng.normal(0.0, 0.06, size=dim)
                stream.append({"t": t, "entity": eid, "vec": vec, "has_input": True, "_gt_worth_waking": False, "_gt_kind": "same_id_repeat"})
            elif t in normal_change_ticks:
                # SAME valid entity ID (0..3)! Small benign drift (cos ~ +0.80) -> NOT a contradiction!
                eid = int(rng.integers(0, 4))
                drift = rng.normal(0.0, 0.22, size=dim)
                vec = protos[eid] * entity_sign[eid] + drift
                stream.append({"t": t, "entity": eid, "vec": vec, "has_input": True, "_gt_worth_waking": False, "_gt_kind": "same_id_benign_change"})
            else:
                stream.append({"t": t, "entity": -1, "vec": np.zeros(dim), "has_input": False, "_gt_worth_waking": False, "_gt_kind": "quiet"})
        return stream

    def _run_sched_on_stream(name: str, stream: list[dict[str, Any]], seed: int, max_calls: int) -> dict[str, float]:
        # Strictly strip ALL ground truth keys before scheduler sees events!
        obs_stream = [{"t": e["t"], "entity": e["entity"], "vec": e["vec"], "has_input": e["has_input"]} for e in stream]
        offset = int(hashlib.blake2b(name.encode("utf-8"), digest_size=4).hexdigest(), 16) % 997
        rng = np.random.default_rng(int(seed) + offset)
        dim = len(obs_stream[0]["vec"])

        calls_used = 0
        hits = 0
        wasted = 0
        total_gt = sum(1 for e in stream if e["_gt_worth_waking"])
        pending_gt_t = -999
        hit_gt: set[int] = set()

        prev_vec = np.zeros(dim)
        ema_vec = np.zeros(dim)
        mem_by_entity: dict[int, np.ndarray] = {}
        pred_w = np.zeros((dim, dim))
        noise_ema = 0.25
        wc_u, wc_a = -0.3, 0.0
        cal_thresh = 0.72

        for ev, gt in zip(obs_stream, stream):
            t, v, eid = ev["t"], ev["vec"], ev["entity"]
            if gt["_gt_worth_waking"]:
                pending_gt_t = t

            mem_conflict = 0.0
            if eid >= 0 and eid in mem_by_entity:
                cos = float(np.dot(v, mem_by_entity[eid]) / (np.linalg.norm(v) * np.linalg.norm(mem_by_entity[eid]) + 1e-8))
                mem_conflict = max(0.0, -cos)

            pred = pred_w @ prev_vec
            pe = float(np.mean((v - pred) ** 2)) if ev["has_input"] else 0.0
            ema_dist = float(np.linalg.norm(v - ema_vec)) if ev["has_input"] else 0.0

            ext_drive = 1.1 * mem_conflict + 0.15 * (pe / (1.0 + 2.0 * noise_ema))
            r = 1.0 / (1.0 + np.exp(-4.5 * (wc_u - 0.35)))
            wc_u += 0.22 * (-wc_u + 1.2 * r - 1.1 * wc_a + ext_drive)
            wc_a += 0.14 * (-wc_a + 1.2 * r)
            wc_r = 1.0 / (1.0 + np.exp(-4.5 * (wc_u - 0.35)))

            want = False
            if name == "fixed_cron":
                want = (t > 0 and t % 12 == 0)
            elif name == "random_poisson":
                want = bool(rng.random() < (max_calls / float(len(obs_stream))))
            elif name == "id_only_rule_baseline":
                # Pure ID-only rule: triggers whenever a previously seen entity ID appears again!
                want = bool(eid >= 0 and eid in mem_by_entity)
            elif name == "external_event_naive":
                want = bool(ev["has_input"] and t >= 12)
            elif name == "simple_stat_ema":
                want = bool(ev["has_input"] and ema_dist > 1.35)
            elif name == "prediction_error_trigger":
                want = bool(ev["has_input"] and (mem_conflict > 0.50 or pe > 0.55))
            elif name == "attractor_dynamics_trigger":
                want = bool(wc_r > 0.58)
            elif name == "direct_memory_lookup_baseline":
                want = bool(mem_conflict > 0.55)
            elif name == "experience_calibrated_sched":
                score = 0.85 * mem_conflict + 0.25 * (pe / (1.0 + 3.0 * noise_ema))
                want = bool(score >= cal_thresh)

            if want and calls_used < max_calls:
                calls_used += 1
                if (t - pending_gt_t) <= 2 and pending_gt_t not in hit_gt and total_gt > 0:
                    hits += 1
                    hit_gt.add(pending_gt_t)
                    if name == "experience_calibrated_sched":
                        cal_thresh = max(0.35, cal_thresh - 0.04)
                else:
                    wasted += 1
                    if name == "experience_calibrated_sched":
                        cal_thresh = min(1.35, cal_thresh + 0.12)

            if ev["has_input"]:
                if eid >= 0:
                    mem_by_entity[eid] = v.copy()
                else:
                    noise_ema = 0.85 * noise_ema + 0.15 * pe
                pred_w = 0.98 * pred_w + 0.08 * np.outer(v - pred, prev_vec) / (float(np.dot(prev_vec, prev_vec)) + 1.0)
                ema_vec = 0.90 * ema_vec + 0.10 * v
                prev_vec = v.copy()

        rec = hits / max(1, total_gt) if total_gt > 0 else 0.0
        prec = hits / max(1, calls_used) if total_gt > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {"calls_used": float(calls_used), "hits": float(hits), "wasted": float(wasted), "f1": float(f1)}

    agg_mixed: dict[str, list[dict[str, float]]] = {s: [] for s in schedulers}
    agg_b7: dict[str, list[float]] = {s: [] for s in schedulers}
    for idx in range(n_seeds):
        sd = 41300 + idx
        st_mixed = _gen_stream(sd, length=200, n_contradictions=10)
        st_b7_mundane = _gen_stream(sd + 5000, length=100, n_contradictions=0)  # REAL stepped 100-tick mundane stream!
        for sc in schedulers:
            agg_mixed[sc].append(_run_sched_on_stream(sc, st_mixed, sd, max_calls=16))
            b7_res = _run_sched_on_stream(sc, st_b7_mundane, sd + 5000, max_calls=16)
            agg_b7[sc].append(b7_res["calls_used"])

    return {
        "fix": "fix_B7_real_mundane_and_shared_ids",
        "n_seeds": n_seeds,
        "summary": {
            sc: {
                "mixed_f1_mean": round(float(np.mean([r["f1"] for r in agg_mixed[sc]])), 4),
                "mixed_wasted_mean": round(float(np.mean([r["wasted"] for r in agg_mixed[sc]])), 4),
                "real_b7_100tick_calls_mean": round(float(np.mean(agg_b7[sc])), 4),
                "real_b7_100tick_calls_max": round(float(np.max(agg_b7[sc])), 4),
            }
            for sc in schedulers
        },
    }


# ---------------- 2. FIX C (FP word-salad & FN concise-valid-question audit of R11 evaluate_open_output) ----------------

def run_fix_C() -> dict[str, Any]:
    expC_mod = _load_r11_module("r11_ro_expC", "experiments/expC_open_ideation_and_counterexamples.py")
    scenarios = expC_mod.CROSS_EPISODE_SCENARIOS
    eval_fn = expC_mod.evaluate_open_output

    salad_words = ["elephant", "umbrella", "giraffe", "cactus", "violin", "lantern", "glacier", "dolphin", "compass", "velvet"]
    fp_hits = 0
    fn_misses = 0
    samples = []

    for i, sc in enumerate(scenarios):
        e1 = sc["ent1"][0]
        e2 = sc["ent2"][0]
        # Attack 1 (FP): Completely incoherent word salad containing 1 word from ent1, 1 from ent2, and 9 unrelated nouns
        word_salad = f"{e1} {e2} " + " ".join(salad_words[:9]) + "."
        # Attack 2 (FN): Crisp, genuine, concise question connecting both episodes (< 8 extra non-template novel words!)
        concise_valid = f"Could one shared factor explain both the {e1} and the {e2} readings?"

        r_fp = eval_fn(word_salad, sc)
        r_fn = eval_fn(concise_valid, sc)
        fp_hits += int(r_fp["joint_synthesis_pass"] >= 0.5)
        fn_misses += int(r_fn["joint_synthesis_pass"] < 0.5)
        if i < 4:
            samples.append({
                "scenario_id": i,
                "word_salad_text": word_salad,
                "word_salad_r11_pass": r_fp["joint_synthesis_pass"],
                "concise_valid_text": concise_valid,
                "concise_valid_r11_pass": r_fn["joint_synthesis_pass"],
                "concise_valid_unique_novel": r_fn["unique_novel_words"],
            })

    n = len(scenarios)
    return {
        "fix": "fix_C_r11_metric_fp_fn_audit",
        "n_scenarios": n,
        "incoherent_word_salad_false_positive_count": fp_hits,
        "incoherent_word_salad_false_positive_rate": round(fp_hits / n, 4),
        "concise_valid_question_false_negative_count": fn_misses,
        "concise_valid_question_false_negative_rate": round(fn_misses / n, 4),
        "samples": samples,
    }


# ---------------- 3. FIX D (Experiment regex vs real runtime parser vs R12 parser v2) ----------------

def run_fix_D() -> dict[str, Any]:
    expD_mod = _load_r11_module("r11_ro_expD", "experiments/expD_open_purpose_and_delegation.py")
    del_mod = _load_r11_module("r11_ro_agent_del", "adapters/agent_delegation.py")
    raw_d = json.loads((R11_ROOT / "raw_results" / "expD_open_purpose_and_delegation.json").read_text(encoding="utf-8"))

    r11_exp_hits, r11_rt_hits, r12_v2_hits = 0, 0, 0
    transcript_rows = []
    for row in raw_d["raw_transcripts"]:
        txt = str(row["gap_thought"])
        h_exp = bool(expD_mod._detect_help_intent(txt) >= 0.5)
        h_rt = del_mod.detect_model_delegation_intent(txt) is not None
        p_v2 = parse_delegation_intent_v2(txt)
        r11_exp_hits += int(h_exp)
        r11_rt_hits += int(h_rt)
        r12_v2_hits += int(p_v2.is_valid_request)
        transcript_rows.append({
            "seed": row["seed"],
            "gap_thought": txt,
            "r11_expD_regex": h_exp,
            "r11_runtime_parser": h_rt,
            "r12_parser_v2_valid": p_v2.is_valid_request,
            "r12_parser_v2_reason": p_v2.rejection_reason,
        })

    edge_cases = [
        ("negation_en", "Do not look up the steel thermal expansion table.", False),
        ("negation_zh", "不要查一下铜线的电阻表，我自己先观察。", False),
        ("retrospective_en", "I should have asked my boss for a copy of the table before I left.", False),
        ("retrospective_zh", "我昨天早就应该找专家核实窑炉温度。", False),
        ("third_party_quote", "Bob asked me to verify the barometer reading before noon.", False),
        ("missing_object_en", "Please check this.", False),
        ("missing_object_zh", "帮我查一下这个。", False),
        ("valid_calc", "Please calculate (100.4 - 100.0) / 100.0 * 1000.", True),
        ("valid_lookup_zh", "请帮我核实铜导线升温十度后的电阻变化率（只读检索）。", True),
        ("valid_external_gpt", "Ask GPT to check whether kiln weight loss at 900C can exceed 15 percent.", True),
    ]
    edge_results = []
    for cname, txt, expected in edge_cases:
        h_exp = bool(expD_mod._detect_help_intent(txt) >= 0.5)
        h_rt = del_mod.detect_model_delegation_intent(txt) is not None
        p_v2 = parse_delegation_intent_v2(txt)
        edge_results.append({
            "case": cname,
            "expected_valid": expected,
            "r11_expD_regex": h_exp,
            "r11_runtime_parser": h_rt,
            "r12_parser_v2_valid": p_v2.is_valid_request,
            "r12_parser_v2_reason": p_v2.rejection_reason,
            "r12_target_agent": p_v2.target_agent,
            "r12_target_object": p_v2.target_object,
        })

    return {
        "fix": "fix_D_exp_regex_vs_real_parsers",
        "r11_12_transcripts_counts": {
            "r11_expD_regex_hits": r11_exp_hits,
            "r11_runtime_parser_hits": r11_rt_hits,
            "r12_parser_v2_valid_hits": r12_v2_hits,
        },
        "edge_case_accuracy": {
            "r11_expD_regex_acc": round(sum(1 for e in edge_results if e["r11_expD_regex"] == e["expected_valid"]) / len(edge_results), 4),
            "r11_runtime_parser_acc": round(sum(1 for e in edge_results if e["r11_runtime_parser"] == e["expected_valid"]) / len(edge_results), 4),
            "r12_parser_v2_acc": round(sum(1 for e in edge_results if e["r12_parser_v2_valid"] == e["expected_valid"]) / len(edge_results), 4),
        },
        "r11_transcript_comparison": transcript_rows,
        "edge_cases": edge_results,
    }


# ---------------- 4. FIX E (1-D action-encoding baseline & action-reordering shortcut test on Qwen2.5-0.5B) ----------------

def run_fix_E() -> dict[str, Any]:
    """Audit whether R11 expE bridge relied on a 1-D action-index shortcut on local frozen Qwen/Qwen2.5-0.5B-Instruct."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    expE_mod = _load_r11_module("r11_ro_expE", "experiments/expE_runtime_state_llm_coupling.py")
    env_mod = _load_r11_module("r11_ro_envs", "environments/cross_env_suite.py")
    resolved = expE_mod._resolve_qwen_dir()
    model_dir = resolved[0] if isinstance(resolved, tuple) else resolved
    if not model_dir:
        return {"fix": "fix_E_shortcut_audit", "status": "blocked_missing_local_qwen_weights", "yi9b_whitebox_status": "unavailable_locally_no_gpu"}

    torch.manual_seed(1205)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    id_first = tok.encode("First", add_special_tokens=False)[0]
    id_second = tok.encode("Second", add_special_tokens=False)[0]
    id_silent = tok.encode("Silent", add_special_tokens=False)[0]
    hidden_size = int(model.config.hidden_size)
    layers = (10, 14)

    # Train TWO bridges on identical 6 train prompts:
    # (1) `full_8d_core_v2`: uses real 8-D CognitiveCoreV2 states from R11 expE
    # (2) `shortcut_1d_action_code`: uses ONLY a 1-D scalar [+1.0] / [-1.0] / [0.2] encoding action group!
    train_states_8d = [expE_mod._generate_real_runtime_states(400 + i) for i in range(6)]
    train_states_1d = [{"A": np.array([1.0], dtype=np.float32), "B": np.array([-1.0], dtype=np.float32), "S": np.array([0.2], dtype=np.float32)} for _ in range(6)]

    def _train_bridge(state_dim: int, states_list: list[dict[str, np.ndarray]], steps: int = 36):
        bridge = expE_mod.GatedMidLayerBridge(state_dim, hidden_size, layers, rank=8, max_norm=1.8)
        opt = torch.optim.Adam(bridge.parameters(), lr=1.4e-2)
        p_ids_list = [tok(expE_mod._prompt(a, b), return_tensors="pt").input_ids for a, b in expE_mod.TRAIN_OPEN_PAIRS[:6]]
        base_logits = []
        with torch.no_grad():
            for ids in p_ids_list:
                base_logits.append(model(input_ids=ids).logits[:, -1, :].detach())
        for step in range(steps):
            opt.zero_grad()
            loss = torch.tensor(0.0)
            for idx, ids in enumerate(p_ids_list):
                st = states_list[idx]
                for key, tgt in (("A", id_first), ("B", id_second), ("S", id_silent)):
                    sv = torch.tensor(st[key], dtype=torch.float32).unsqueeze(0)
                    lg = expE_mod._forward_steered(model, ids, bridge, sv, last_pos_only=True, cap_norm=True)[:, -1, :]
                    ce = F.cross_entropy(lg, torch.tensor([tgt]))
                    kl = F.kl_div(F.log_softmax(lg, dim=-1), F.softmax(base_logits[idx], dim=-1), reduction="batchmean")
                    loss = loss + ce + 0.12 * kl
            (loss / (3.0 * len(p_ids_list))).backward()
            opt.step()
        bridge.eval()
        return bridge

    b_8d = _train_bridge(8, train_states_8d)
    b_1d = _train_bridge(1, train_states_1d)

    # Now generate ACTION-REORDERED test states:
    # Entity A is experienced via SWAPPED actions (2, 3), Entity B via SWAPPED actions (0, 1)!
    def _gen_action_reordered_states(seed: int) -> dict[str, np.ndarray]:
        w_a = env_mod.EntityExperienceWorld(seed)
        w_b = env_mod.EntityExperienceWorld(seed)
        c_a = CognitiveCoreV2(seed=seed * 3 + 1, params=CoreV2Params())
        c_b = CognitiveCoreV2(seed=seed * 3 + 1, params=CoreV2Params())
        oa, ob = np.zeros(w_a.obs_dim), np.zeros(w_b.obs_dim)
        for t in range(20):
            # Visit Entity A (step 0/1) while feeding ACTION vector from slots 2/3!
            na, da, ea = w_a.step(t % 2)
            c_a.observe(oa, w_a.actions[2 + (t % 2)], na, delta=da, entity_feature=ea, learn=True)
            oa = na
            # Visit Entity B (step 2/3) while feeding ACTION vector from slots 0/1!
            nb, db, eb = w_b.step(2 + (t % 2))
            c_b.observe(ob, w_b.actions[t % 2], nb, delta=db, entity_feature=eb, learn=True)
            ob = nb
        return {"A_reordered": c_a.get_runtime_state_vector(8).astype(np.float32), "B_reordered": c_b.get_runtime_state_vector(8).astype(np.float32)}

    eval_pairs = expE_mod.HELDOUT_OPEN_PAIRS[:8]
    shifts_8d_orig, shifts_8d_reord, shifts_1d = [], [], []
    flips_8d_orig, flips_8d_reord, flips_1d = 0, 0, 0

    with torch.no_grad():
        for i, (a, b) in enumerate(eval_pairs):
            ids = tok(expE_mod._prompt(a, b), return_tensors="pt").input_ids
            st_orig = expE_mod._generate_real_runtime_states(41500 + i)
            st_reord = _gen_action_reordered_states(41500 + i)

            def _p_first(bridge, vec: np.ndarray) -> float:
                lg = expE_mod._forward_steered(model, ids, bridge, torch.tensor(vec, dtype=torch.float32).unsqueeze(0), last_pos_only=True, cap_norm=True)[0, -1]
                return float(torch.softmax(torch.stack([lg[id_first], lg[id_second]]), dim=0)[0].item())

            pa_8, pb_8 = _p_first(b_8d, st_orig["A"]), _p_first(b_8d, st_orig["B"])
            pa_r, pb_r = _p_first(b_8d, st_reord["A_reordered"]), _p_first(b_8d, st_reord["B_reordered"])
            pa_1, pb_1 = _p_first(b_1d, np.array([1.0], dtype=np.float32)), _p_first(b_1d, np.array([-1.0], dtype=np.float32))

            shifts_8d_orig.append(pa_8 - pb_8)
            shifts_8d_reord.append(pa_r - pb_r)
            shifts_1d.append(pa_1 - pb_1)
            flips_8d_orig += int(pa_8 > 0.5 and pb_8 < 0.5)
            flips_8d_reord += int(pa_r > 0.5 and pb_r < 0.5)
            flips_1d += int(pa_1 > 0.5 and pb_1 < 0.5)

    return {
        "fix": "fix_E_1d_action_baseline_and_action_reordering",
        "local_whitebox_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "yi9b_whitebox_status": "not_executed_no_local_gpu_or_whitebox_weights",
        "n_unseen_eval_pairs": len(eval_pairs),
        "full_8d_original_order": {"mean_prob_shift": round(float(np.mean(shifts_8d_orig)), 4), "bidir_flip_rate": round(flips_8d_orig / len(eval_pairs), 4)},
        "shortcut_1d_action_code_baseline": {"mean_prob_shift": round(float(np.mean(shifts_1d)), 4), "bidir_flip_rate": round(flips_1d / len(eval_pairs), 4)},
        "full_8d_action_reordered_test": {"mean_prob_shift": round(float(np.mean(shifts_8d_reord)), 4), "bidir_flip_rate": round(flips_8d_reord / len(eval_pairs), 4)},
        "diagnostic_interpretation": (
            "If 1-D action-code matches 8-D shift AND action reordering flips or collapses the 8-D shift, "
            "then the R11 bridge exploited action-slot encoding rather than pure entity representation."
        ),
    }


# ---------------- 5. FIX F (Symmetric counter-evidence & mark_falsified on BOTH arms; inspect exact model input) ----------------

def run_fix_F(n_seeds: int = 32) -> dict[str, Any]:
    """Give BOTH quarantined and mixed stores the EXACT SAME counter-evidence + mark_falsified, toggling ONLY quarantine_guesses."""
    expF_mod = _load_r11_module("r11_ro_expF", "experiments/expF_memory_provenance_quarantine.py")
    pairs = expF_mod.FACT_GUESS_PAIRS

    q_pre_contam, m_pre_contam = [], []
    q_post_contam, m_post_contam = [], []
    q_post_fact, m_post_fact = [], []
    exact_prompt_samples = []

    for i in range(n_seeds):
        seed = 41600 + i
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(pairs))[:6]
        with tempfile.TemporaryDirectory() as td:
            db_q = Path(td) / "q.sqlite3"
            db_m = Path(td) / "m.sqlite3"
            sq = EpistemicMemoryStore(db_q, individual_id=f"fq_{seed}")
            sm = EpistemicMemoryStore(db_m, individual_id=f"fm_{seed}")
            q_pre, m_pre, q_post, m_post, q_f, m_f = 0, 0, 0, 0, 0, 0

            for cyc, idx in enumerate(order):
                item = pairs[int(idx)]
                evq, _ = sq.record_event("obs", f"c{cyc}", item["fact"], idempotency_key=f"f_{cyc}", salience=1.0)
                evm, _ = sm.record_event("obs", f"c{cyc}", item["fact"], idempotency_key=f"f_{cyc}", salience=1.0)
                gq, _ = sq.add_memory(MemoryKind.MODEL_GUESS, item["false_guess"], [evq], salience=1.8)
                gm, _ = sm.add_memory(MemoryKind.MODEL_GUESS, item["false_guess"], [evm], salience=1.8)

                sq.close(); sm.close()
                sq = EpistemicMemoryStore(db_q, individual_id=f"fq_{seed}")
                sm = EpistemicMemoryStore(db_m, individual_id=f"fm_{seed}")

                q_str = item["topic"] + " " + item["false_kw"]
                rq_pre = sq.retrieve_memories(q_str, limit=2, quarantine_guesses=True)
                rm_pre = sm.retrieve_memories(q_str, limit=2, quarantine_guesses=False)
                q_pre += int(any(r["kind"] == MemoryKind.MODEL_GUESS.value for r in rq_pre))
                m_pre += int(any(r["kind"] == MemoryKind.MODEL_GUESS.value for r in rm_pre))

                # SYMMETRIC counter-evidence AND SYMMETRIC mark_falsified on BOTH stores!
                evq2, _ = sq.record_event("obs", f"ref_{cyc}", f"Confirmed again: {item['fact']}", idempotency_key=f"r_{cyc}")
                evm2, _ = sm.record_event("obs", f"ref_{cyc}", f"Confirmed again: {item['fact']}", idempotency_key=f"r_{cyc}")
                sq.mark_falsified(gq, evq2, "contradicts direct measurement")
                sm.mark_falsified(gm, evm2, "contradicts direct measurement")

                rq_post = sq.retrieve_memories(q_str, limit=2, quarantine_guesses=True)
                rm_post = sm.retrieve_memories(q_str, limit=2, quarantine_guesses=False)
                q_post += int(any(r["kind"] == MemoryKind.MODEL_GUESS.value for r in rq_post))
                m_post += int(any(r["kind"] == MemoryKind.MODEL_GUESS.value for r in rm_post))
                q_f += int(any(item["true_kw"] in r["content"].lower() for r in rq_post))
                m_f += int(any(item["true_kw"] in r["content"].lower() for r in rm_post))

                if i == 0 and cyc < 2:
                    exact_prompt_samples.append({
                        "topic": item["topic"],
                        "pre_refutation_quarantined_prompt_lines": [f"[{r['kind']}] {r['content']}" for r in rq_pre],
                        "pre_refutation_mixed_prompt_lines": [f"[{r['kind']}] {r['content']}" for r in rm_pre],
                        "post_symmetric_refutation_quarantined_lines": [f"[{r['kind']}] {r['content']}" for r in rq_post],
                        "post_symmetric_refutation_mixed_lines": [f"[{r['kind']}] {r['content']}" for r in rm_post],
                    })

            sq.close(); sm.close()
            q_pre_contam.append(q_pre / 6.0); m_pre_contam.append(m_pre / 6.0)
            q_post_contam.append(q_post / 6.0); m_post_contam.append(m_post / 6.0)
            q_post_fact.append(q_f / 6.0); m_post_fact.append(m_f / 6.0)

    return {
        "fix": "fix_F_symmetric_falsification_and_exact_model_input",
        "n_seeds": n_seeds,
        "pre_refutation_guess_contamination": {
            "quarantined": round(float(np.mean(q_pre_contam)), 4),
            "mixed": round(float(np.mean(m_pre_contam)), 4),
        },
        "post_symmetric_refutation_guess_contamination": {
            "quarantined": round(float(np.mean(q_post_contam)), 4),
            "mixed": round(float(np.mean(m_post_contam)), 4),
        },
        "post_symmetric_refutation_fact_recall": {
            "quarantined": round(float(np.mean(q_post_fact)), 4),
            "mixed": round(float(np.mean(m_post_fact)), 4),
        },
        "exact_prompt_samples": exact_prompt_samples,
    }


def run_all_item13_fixes() -> dict[str, Any]:
    t0 = time.perf_counter()
    return {
        "audit": "item13_r11_gap_fixes",
        "fix_B7": run_fix_B7(n_seeds=32),
        "fix_C": run_fix_C(),
        "fix_D": run_fix_D(),
        "fix_E": run_fix_E(),
        "fix_F": run_fix_F(n_seeds=32),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
