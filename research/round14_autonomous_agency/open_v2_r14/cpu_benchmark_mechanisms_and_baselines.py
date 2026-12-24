"""Windows CPU Multi-Seed Quantitative Benchmark of Decontaminated Mechanisms vs Simple Baselines (`open_v2_r14`).

Runs strictly on local Windows CPU (0 GPU contention!) while Colab T4 executes Routes R1..R6:
  1. Direction 6 (64 unseen randomized multi-regime seeds × 100 steps = 6,400 steps):
     Compares `PredictiveCodingRNNCore` vs `LeakyIntegrateFireSNNCore` vs `StatelessDiffRule` vs `FixedTimer`
     on routine habituation, learnable trend sensitivity, zero-input quiet decay, irreducible noise
     suppression, and sudden regime-shift detection!
  2. Direction 2 Problem-3 Falsification Comparison (3 worlds × 9 interventions):
     Quantitatively compares `LegacyCtxShortcut_70_30` (the quarantined `open_exp_02` defect!) vs
     `PureUtteranceHopfieldCore` (0% `ctx_vec`) vs `PureUtteranceHebbianGraph` (0% `ctx_vec`) on
     Control #7 (delete thought), Control #8 (`"昨晚图书馆的书是谁拿走的？"`), and Control #9 (replace environment)!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import (
    LeakyIntegrateFireSNNCore,
    ObjectiveEpisode,
    PredictiveCodingRNNCore,
    PureUtteranceHebbianGraph,
    PureUtteranceHopfieldCore,
)
from open_world_r14.open_mechanisms import ModernHopfieldAttractorCore, OpenEpisode


def bench_direction6_64seeds() -> dict[str, Any]:
    n_seeds = 64
    phases = ("routine_constant", "learnable_converging", "quiet_zero_input", "irreducible_noise", "regime_shift_then_stable")
    agg = {
        m: {p: 0 for p in phases}
        for m in ("PredictiveCodingRNN", "LeakyIntegrateFireSNN", "StatelessDiffRule", "FixedTimer")
    }
    shift_detected_seeds = {m: 0 for m in agg}

    for sd in range(20000, 20000 + n_seeds):
        rng = random.Random(sd)
        base_v = rng.uniform(8.0, 14.0)
        target_v = base_v + rng.uniform(10.0, 18.0)
        shift_v = base_v + rng.uniform(32.0, 48.0)

        stream: list[tuple[int, str, float | None]] = []
        for t in range(1, 21):
            stream.append((t, "routine_constant", base_v))
        v = base_v
        for t in range(21, 41):
            v = v + 0.30 * (target_v - v)
            stream.append((t, "learnable_converging", v))
        for t in range(41, 61):
            stream.append((t, "quiet_zero_input", None))
        for t in range(61, 81):
            stream.append((t, "irreducible_noise", rng.uniform(0.5, base_v + 38.0)))
        for t in range(81, 101):
            stream.append((t, "regime_shift_then_stable", shift_v))

        rnn = PredictiveCodingRNNCore()
        snn = LeakyIntegrateFireSNNCore()
        prev_x: float | None = None
        got_shift = {m: False for m in agg}

        for t, ph, x in stream:
            r = rnn.step_obs(x)
            s = snn.step_obs(x)
            r_trig = (r["drive"] >= 0.09)
            s_trig = bool(s["spike"])
            d_trig = (x is not None and prev_x is not None and abs(x - prev_x) > 2.0)
            if x is not None:
                prev_x = x
            tm_trig = (t % 10 == 0)

            for m, flg in (("PredictiveCodingRNN", r_trig), ("LeakyIntegrateFireSNN", s_trig), ("StatelessDiffRule", d_trig), ("FixedTimer", tm_trig)):
                if flg:
                    agg[m][ph] += 1
                    if ph == "regime_shift_then_stable" and t <= 84:
                        got_shift[m] = True
        for m, ok in got_shift.items():
            if ok:
                shift_detected_seeds[m] += 1

    # Compute mean triggers per 20-step phase + selectivity ratio = learnable / (noise + 1)
    summary: dict[str, Any] = {}
    for m, pmap in agg.items():
        means = {p: round(pmap[p] / n_seeds, 3) for p in phases}
        selectivity = round((means["learnable_converging"] + 0.01) / (means["irreducible_noise"] + 0.5), 3)
        summary[m] = {
            "mean_triggers_per_20step_phase": means,
            "regime_shift_detected_within_4steps": f"{shift_detected_seeds[m]}/{n_seeds}",
            "learnable_over_noise_selectivity": selectivity,
        }
    return {"n_seeds": n_seeds, "steps_per_seed": 100, "models": summary}


def bench_direction2_problem3_falsification() -> dict[str, Any]:
    worlds = [
        (["灯塔雾号压缩机昨夜切断电源并排空储气罐。", "今早灯塔雾号压缩机储气罐压力表升至六帕并短鸣。"], "灯塔雾号压缩机断电排空后为什么压力还会升到六帕？"),
        (["北翼育苗温室两台燃油暖风机昨夜全功率耗掉十二升柴油。", "今早北翼育苗温室内比室外还冷两度且排烟口结霜。"], "育苗温室烧了一晚柴油为什么里面比室外还冷？"),
        (["南溪人行悬索桥封闭七天监控确认无人无车通行。", "今早南溪人行悬索桥东岸锚碇螺栓位移三毫米且有新鲜铁屑。"], "悬索桥封闭七天没人走为什么锚碇螺栓会位移并出现铁屑？"),
    ]
    distractors = ["门岗上午更换了新的访客登记本。", "花园边修剪了冬青绿篱。"]
    unrel_thought = "昨晚图书馆的书是谁拿走的？"

    counts = {
        m: {"retain_hit": 0, "library_book_false_hit": 0, "delete_false_hit": 0}
        for m in ("Legacy_CtxShortcut_70_30", "M_PureUtteranceHopfield", "M_PureUtteranceHebbianGraph")
    }
    for facts, utt in worlds:
        # 1. Legacy 70% ctx_vec shortcut (reproduces Problem 3: 3/3 false recall!)
        leg = ModernHopfieldAttractorCore(beta=9.0, steps=4)
        init_o = [OpenEpisode(f"t{i}", i + 1, "t", x) for i, x in enumerate(facts)]
        for ep in init_o + [OpenEpisode(f"d{i}", 10 + i, "d", x) for i, x in enumerate(distractors)]:
            leg.ingest(ep)
        leg.bind_open_engagement_latent(engaged=True, context_episodes=init_o, utterance_text=utt)
        if any(e.ep_id.startswith("t") for e in leg.quiet_attractor_recall(top_k=2)["recalled"]):
            counts["Legacy_CtxShortcut_70_30"]["retain_hit"] += 1
        leg.bind_open_engagement_latent(engaged=True, context_episodes=init_o, utterance_text=unrel_thought)
        if any(e.ep_id.startswith("t") for e in leg.quiet_attractor_recall(top_k=2)["recalled"]):
            counts["Legacy_CtxShortcut_70_30"]["library_book_false_hit"] += 1
        leg.bind_open_engagement_latent(engaged=False, context_episodes=[])
        if any(e.ep_id.startswith("t") for e in leg.quiet_attractor_recall(top_k=2)["recalled"]):
            counts["Legacy_CtxShortcut_70_30"]["delete_false_hit"] += 1

        # 2 & 3. Decontaminated Pure-Thought Hopfield & Hebbian (0% ctx_vec!)
        for mname, cls in (("M_PureUtteranceHopfield", PureUtteranceHopfieldCore), ("M_PureUtteranceHebbianGraph", PureUtteranceHebbianGraph)):
            core = cls()
            for ep in [ObjectiveEpisode(f"t{i}", i + 1, "t", x) for i, x in enumerate(facts)] + [ObjectiveEpisode(f"d{i}", 10 + i, "d", x) for i, x in enumerate(distractors)]:
                core.ingest(ep)
            store = core.store_thought_vector_only if isinstance(core, PureUtteranceHopfieldCore) else core.store_thought_cue_only
            store(utt, active=True)
            if any(e.ep_id.startswith("t") for e in core.recall_quiet(top_k=2)["recalled"]):
                counts[mname]["retain_hit"] += 1
            store(unrel_thought, active=True)
            if any(e.ep_id.startswith("t") for e in core.recall_quiet(top_k=2)["recalled"]):
                counts[mname]["library_book_false_hit"] += 1
            store("", active=False)
            if any(e.ep_id.startswith("t") for e in core.recall_quiet(top_k=2)["recalled"]):
                counts[mname]["delete_false_hit"] += 1

    return {"n_worlds": len(worlds), "comparison": counts}


def main() -> int:
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": "local_windows_cpu",
        "direction6_64seed_dynamics_benchmark": bench_direction6_64seeds(),
        "direction2_problem3_falsification_benchmark": bench_direction2_problem3_falsification(),
    }
    p = R14_ROOT / "raw_results_r14" / "open_v2_cpu_mechanism_benchmarks.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", p)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
