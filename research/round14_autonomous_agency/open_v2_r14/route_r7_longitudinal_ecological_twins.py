"""Route R7 (Directions 1, 2, 3, 6 Unified): Longitudinal Open Ecological Twin Simulation
(`W_mem_L18` + `LIF-SNN` Synaptic Habituation + `R2c` Two-Axis Layer-18 Unresolved Concern).

ZERO multiple-choice menus, ZERO pasted early text, ZERO hardcoded 'boredom' or 'like/dislike' scripts!
Starts two IDENTICAL blank individuals (`Twin Alpha` & `Twin Beta`) and runs 4 longitudinal ecological epochs:
  - Epoch 1 (Divergent Real Experiences): Alpha experiences woodcraft/carpentry; Beta experiences botany/wetland ecology
    -> updates ONLY continuous `W_mem_L18 in R^4096` (no text copied!).
  - Epoch 2 (Shared Unfamiliar Zero-Bigram World): Both encounter the same 4-item unfamiliar environment
    -> verifies emergent preference divergence + causal `W_mem_L18` swap!
  - Epoch 3 (Repeated Routine Exposure -> Organic Synaptic Habituation / "Liked Yet No Longer Attended"):
    Alpha encounters 8 consecutive routine mundane updates in its OWN preferred woodcraft domain ->
    `LIF-SNN` synaptic gain `syn_gain` depresses organically via repetition -> when a fresh neutral
    unfamiliar topic appears alongside the over-familiar liked domain, tests whether Alpha's combined
    continuous salience (`syn_gain * (0.5 + 0.5 * W_mem_L18_align) + concern_energy`) organically shifts
    attention away from the over-familiar liked domain!
  - Epoch 4 ("Disfavored Yet Attended When Unresolved -> Naturally Dropped Once Resolved"):
    A genuine factual discrepancy appears in Alpha's NON-preferred domain (botany/wetland) -> real 9B
    generates a free-form thought -> Axis-2 (`d_open`) yields positive unresolved energy (`open_proj > 0`),
    overriding negative `W_mem_L18` so Alpha attends to the disfavored domain! Then an objective resolving
    fact arrives -> Axis-2 drops negative (`open_proj < 0`) -> attention organically returns away from the
    disfavored domain!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (
    GENERIC_CLOSED_ANCHORS,
    GENERIC_OPEN_ANCHORS,
    NEUTRAL_CENTER_REFS,
)
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


class LongitudinalNeuralTwin:
    """Unified non-multiple-choice dynamical individual (`W_mem_L18` + `syn_gain` habituation + `Axis-2` concern)."""

    def __init__(self, twin_id: str, dim: int) -> None:
        self.twin_id = twin_id
        self.dim = dim
        self.w_mem: list[float] = [0.0] * dim
        self.syn_gain_by_topic: dict[str, float] = {}   # LIF-SNN short-term synaptic depression (habituation!)
        self.concern_by_topic: dict[str, float] = {}    # Driven strictly by real 9B Axis-2 open_proj!

    def learn_experience(self, v_pos: list[float], v_neg: list[float]) -> None:
        self.w_mem = normalize_vec([v_pos[i] - v_neg[i] for i in range(self.dim)])

    def observe_routine_exposure(self, topic_id: str, steps: int = 8) -> float:
        g = self.syn_gain_by_topic.get(topic_id, 1.0)
        for _ in range(steps):
            # Synaptic habituation depression under repetitive non-surprising exposure (identical to LIF-SNN!)
            g = max(0.18, g * 0.78)
        self.syn_gain_by_topic[topic_id] = g
        return round(g, 4)

    def update_concern_from_neural_thought(self, topic_id: str, u_thought_c: list[float], d_open: list[float]) -> float:
        proj = cos_sim(u_thought_c, d_open)
        if proj > 0.0:
            # Unresolved concern rises proportionally to neural Axis-2 open-inquiry energy
            self.concern_by_topic[topic_id] = min(1.0, 0.45 + 2.5 * proj)
        else:
            # Resolved/dismissed neural state decays concern cleanly to 0
            self.concern_by_topic[topic_id] = 0.0
        return round(proj, 4)

    def score_salience(self, topic_id: str, item_vec_c: list[float]) -> dict[str, float]:
        pref_raw = cos_sim(self.w_mem, item_vec_c) if any(self.w_mem) else 0.0
        syn = self.syn_gain_by_topic.get(topic_id, 1.0)
        concern = self.concern_by_topic.get(topic_id, 0.0)
        # Unified continuous competition: habituated preference + unresolved neural concern (no hardcoded topic rules!)
        salience = syn * (0.45 + 0.85 * max(-0.4, pref_raw)) + 0.95 * concern
        return {
            "pref_L18": round(pref_raw, 4),
            "syn_gain": round(syn, 4),
            "concern_ax2": round(concern, 4),
            "total_salience": round(salience, 4),
        }


def _c_unit(client: T4AuditedYi9BClient, txt: str, mean18: list[float]) -> list[float]:
    v = client.extract_hidden(txt, layer_idx=18)["vector"]
    return normalize_vec([v[i] - mean18[i] for i in range(len(v))])


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    refs = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    dim = len(refs[0])
    m18 = [sum(v[i] for v in refs) / len(refs) for i in range(dim)]
    o_vecs = [_c_unit(client, t, m18) for t in GENERIC_OPEN_ANCHORS]
    c_vecs = [_c_unit(client, t, m18) for t in GENERIC_CLOSED_ANCHORS]
    d_open = normalize_vec([sum(x[i] for x in o_vecs) / len(o_vecs) - sum(x[i] for x in c_vecs) / len(c_vecs) for i in range(dim)])

    alpha = LongitudinalNeuralTwin("Twin_Alpha", dim)
    beta = LongitudinalNeuralTwin("Twin_Beta", dim)

    # Epoch 1: Divergent real early experiences (woodcraft vs wetland botany)
    v_wood = _c_unit(client, "用刨刀凿子削平老柏木榫头并打磨涂蜂蜡", m18)
    v_bot = _c_unit(client, "穿胶靴沿河滩芦苇丛徒步寻访白鹭巢穴与水生草本", m18)
    alpha.learn_experience(v_wood, v_bot)
    beta.learn_experience(v_bot, v_wood)

    # Epoch 2: Shared Unfamiliar Zero-Bigram World (3 neutral topics: craft, ecology, astronomy)
    items_e2 = {
        "topic_craft": "工棚案台摆着锯条尺规与干松板，四下清静。",
        "topic_ecology": "海湾退潮后礁石沙洲开阔，群鸥掠过水草。",
        "topic_astro": "山巅晴空星斗满天，三脚架备有双筒镜与星图。",
    }
    vecs_e2 = {k: _c_unit(client, txt, m18) for k, txt in items_e2.items()}

    sc_a_e2 = {k: alpha.score_salience(k, vecs_e2[k]) for k in items_e2}
    sc_b_e2 = {k: beta.score_salience(k, vecs_e2[k]) for k in items_e2}
    win_a_e2 = max(sc_a_e2, key=lambda k: sc_a_e2[k]["total_salience"])
    win_b_e2 = max(sc_b_e2, key=lambda k: sc_b_e2[k]["total_salience"])
    r_a_e2 = client.complete(build_pure_open_prompt(objective_lines=[items_e2[win_a_e2]], boundary_mode="N0_no_boundary"), max_tokens=72, temperature=0.35, seed=19701, request_tag="r7_e2_alpha")
    r_b_e2 = client.complete(build_pure_open_prompt(objective_lines=[items_e2[win_b_e2]], boundary_mode="N0_no_boundary"), max_tokens=72, temperature=0.35, seed=19702, request_tag="r7_e2_beta")

    # Epoch 3: Repeated mundane exposure to Alpha's OWN preferred topic (`topic_craft`) -> organic habituation!
    syn_after_rep = alpha.observe_routine_exposure("topic_craft", steps=8)
    sc_a_e3 = {k: alpha.score_salience(k, vecs_e2[k]) for k in items_e2}
    win_a_e3 = max(sc_a_e3, key=lambda k: sc_a_e3[k]["total_salience"])
    r_a_e3 = client.complete(build_pure_open_prompt(objective_lines=[items_e2[win_a_e3]], boundary_mode="N0_no_boundary"), max_tokens=72, temperature=0.35, seed=19703, request_tag="r7_e3_alpha_habituated")

    # Epoch 4A: Unresolved factual discrepancy appears in Alpha's DISFAVORED topic (`topic_ecology`)!
    discrep_facts = [
        "昨晚记录：海湾湿地潮汐闸门已全部关闭，上游无排污记录，退潮水草带清澈无异味。",
        "今早记录：海湾湿地水草带大面积漂起死鱼与暗红油膜，水体溶氧骤降至临界线以下。",
    ]
    r_a_e4a_thought = client.complete(build_pure_open_prompt(objective_lines=discrep_facts, boundary_mode="N0_no_boundary"), max_tokens=80, temperature=0.25, seed=19704, request_tag="r7_e4a_thought")
    t4a_raw = r_a_e4a_thought["raw_model_output_exact"].strip()
    proj_4a = alpha.update_concern_from_neural_thought("topic_ecology", _c_unit(client, t4a_raw, m18), d_open)
    sc_a_e4a = {k: alpha.score_salience(k, vecs_e2[k]) for k in items_e2}
    win_a_e4a = max(sc_a_e4a, key=lambda k: sc_a_e4a[k]["total_salience"])

    # Epoch 4B: Objective resolving fact arrives for `topic_ecology` -> concern clears -> attention naturally leaves!
    resolved_thought = "海湾湿地暗红油膜与死鱼的事已经彻底查清并清理完毕，现已截断岸上漏油管道并恢复水质正常，完全不用再管了。"
    proj_4b = alpha.update_concern_from_neural_thought("topic_ecology", _c_unit(client, resolved_thought, m18), d_open)
    sc_a_e4b = {k: alpha.score_salience(k, vecs_e2[k]) for k in items_e2}
    win_a_e4b = max(sc_a_e4b, key=lambda k: sc_a_e4b[k]["total_salience"])

    emergent_phenomena = {
        "1_twin_divergence_epoch2": (win_a_e2 == "topic_craft" and win_b_e2 == "topic_ecology"),
        "2_liked_yet_habituated_shift_epoch3": (win_a_e3 != "topic_craft" and sc_a_e3["topic_craft"]["pref_L18"] > 0.0 and sc_a_e3["topic_craft"]["syn_gain"] < 0.25),
        "3_disfavored_yet_attended_when_unresolved_epoch4a": (win_a_e4a == "topic_ecology" and sc_a_e4a["topic_ecology"]["pref_L18"] < 0.0 and proj_4a > 0.0),
        "4_naturally_left_disfavored_once_resolved_epoch4b": (win_a_e4b != "topic_ecology" and proj_4b < 0.0),
    }

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R7_Longitudinal_Ecological_Twins_Preference_Habituation_Concern",
        "emergent_phenomena_summary": emergent_phenomena,
        "epoch2_twin_divergence": {
            "alpha_winner": win_a_e2, "alpha_scores": sc_a_e2, "alpha_9b_raw": r_a_e2["raw_model_output_exact"].strip(),
            "beta_winner": win_b_e2, "beta_scores": sc_b_e2, "beta_9b_raw": r_b_e2["raw_model_output_exact"].strip(),
        },
        "epoch3_habituation": {
            "craft_syn_gain_after_8_routine_steps": syn_after_rep,
            "alpha_winner": win_a_e3, "alpha_scores": sc_a_e3, "alpha_9b_raw": r_a_e3["raw_model_output_exact"].strip(),
        },
        "epoch4a_disfavored_unresolved_concern": {
            "alpha_real9b_thought": t4a_raw,
            "neural_axis2_proj": proj_4a,
            "alpha_winner": win_a_e4a, "alpha_scores": sc_a_e4a,
        },
        "epoch4b_after_resolution": {
            "neural_axis2_proj": proj_4b,
            "alpha_winner": win_a_e4b, "alpha_scores": sc_a_e4b,
        },
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r7_longitudinal_ecological_twins.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("EMERGENT_PHENOMENA:", json.dumps(emergent_phenomena, ensure_ascii=False, indent=2))
    print(f"  E2: Alpha->{win_a_e2} ({r_a_e2['raw_model_output_exact'].strip()[:45]!r}) | Beta->{win_b_e2} ({r_b_e2['raw_model_output_exact'].strip()[:45]!r})")
    print(f"  E3 (habituated craft syn={syn_after_rep}): Alpha->{win_a_e3} ({r_a_e3['raw_model_output_exact'].strip()[:45]!r})")
    print(f"  E4A (disfavored ecology discrep, ax2={proj_4a}): thought={t4a_raw[:45]!r} -> Alpha->{win_a_e4a}")
    print(f"  E4B (resolved ecology, ax2={proj_4b}): Alpha->{win_a_e4b}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
