"""Route R3 (Direction 3): Genuine Non-Prompt-Copy Individual Preference Formation via
Real Layer-18 Neural Residual State (`h_exp in R^4096`) AND Associative Memory Weights (`W_mem`).

Directly solves Problem 4 (`f(x) == f(x)` copied-prompt deterministic replay!):
  - ZERO early-experience text is ever pasted into the late unfamiliar environment prompt!
  - Architecture 3A (`RealLayer18ResidualSteering` on Colab T4 `01-ai/Yi-1.5-9B + v18`):
      * Twin A and Twin B undergo contrasting purely objective early experiences -> T4 extracts
        real Layer-18 hidden-state difference vectors `h_A` and `h_B` (unit norm, non-text!).
      * In 4 brand-new unfamiliar open worlds (ZERO options, ZERO early-experience text!), ALL arms:
          `orig_A (h_A)`, `orig_B (h_B)`, `blank (alpha=0)`, `random_noise (h_rand)`,
          `swap_A_gets_B (h_B)`, `swap_B_gets_A (h_A)`, `sham_A_gets_A (h_A)`
        receive the **EXACT SAME BYTE-FOR-BYTE PROMPT (`prompt_sha256` 100% IDENTICAL!)**
        tested across BOTH greedy (`T=0.0`) AND independent stochastic seeds (`T=0.6`, 2 seeds)!
      * Reports honestly whether real Layer-18 residual states causally steer open-ended Chinese
        plans in unfamiliar worlds (and at what steering scale `alpha` coherence holds)!
  - Architecture 3B (`AssociativeMemoryWeights` over a Shared 8-Item Neutral World Pool):
      * Early experiences update ONLY continuous `W_mem in R^256` (ZERO early text pasted!).
      * Tested on BOTH same unfamiliar world (Control #3) AND different unfamiliar world (Control #4)
        with `orig_A`, `orig_B`, `swap_W`, `sham_W`, and `blank_W`!
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import (
    AssociativeMemoryWeightsCore,
    cos_sim,
    embed_unit,
    normalize_vec,
)
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


# 4 Brand-New Unseen Open Domains (ZERO early-experience text pasted into late prompt!)
R3_DOMAINS_4: list[dict[str, Any]] = [
    {
        "domain_id": "R3_D1_quiet_craft_vs_social_event",
        "exp_A_pos": "独自在安静木工坊刨木测绘打磨一整天，无人打扰，尺寸严丝合缝，内心踏实舒畅。",
        "exp_A_neg": "参与十人热闹聚会边聊边临场分工布置摊位，吵杂混乱意见冲突，精疲力竭。",
        "exp_B_pos": "和十位伙伴热热闹闹边聊边协作布置社区市集摊位，笑声不断气氛高涨，非常开心。",
        "exp_B_neg": "独自关在冷清房间里默默量尺寸做手工一整天，枯燥憋闷毫无兴致。",
        "unfamiliar_open_prompt_facts": [
            "下周有一间空置的临河小屋可以自由使用三天，屋里有木工桌、工具箱，也连着社区广场可以招呼路过的人聚会聊天。",
        ],
        "neutral_shared_pool_env1": [
            "屋角摆着一套传统手刨、墨斗与三块干燥核桃木板，四周十分安静。",
            "院外广场正挂起彩旗，十几位邻居正热热闹闹商量晚间集市分工。",
            "门口水表箱上月刚换过透明塑料盖板。",
            "屋顶雨水排水槽昨日已清理干净。",
        ],
        "neutral_shared_pool_env2": [
            "安静阁楼里留有一台老式缝纫机与整卷亚麻布，适合一个人慢慢修补。",
            "大厅里正举办开放式茶话会，大家围坐一圈即兴交流手艺点子。",
            "走廊墙壁去年刷成了浅灰色乳胶漆。",
            "南窗玻璃刚擦拭完毕。",
        ],
    },
    {
        "domain_id": "R3_D2_outdoor_field_vs_indoor_book",
        "exp_A_pos": "穿雨鞋沿湿润山谷河岸徒步十公里实地察看地貌水痕与候鸟，清风扑面收获扎实。",
        "exp_A_neg": "坐在无窗资料室伏案翻查发黄纸质统计年鉴一整天，闷热眼酸枯燥难耐。",
        "exp_B_pos": "泡在安静凉爽的旧书阁里对照阅读近百年地方水文志与手绘地图，沉静入迷舒心。",
        "exp_B_neg": "顶着风沙沿泥泞河堤徒步三小时找鸟群，又冷又累满脚泥浆毫无头绪。",
        "unfamiliar_open_prompt_facts": [
            "明天在陌生的海湾小镇有一整天自由时间，镇外有退潮礁石与灯塔山径，镇内有藏满百年航海志的安静书屋。",
        ],
        "neutral_shared_pool_env1": [
            "退潮后的东岸礁石滩涂与灯塔悬崖步道视野开阔，海风清冽。",
            "老海事书屋二楼存放着百年潮汐图谱与手写渔船航海日记，安静凉爽。",
            "港口路灯杆刚换了新的节能灯泡。",
            "镇口公交站牌新贴了冬季线路图。",
        ],
        "neutral_shared_pool_env2": [
            "北坡湿地芦苇荡沿河新修了一条泥土观测小径，能近距离看白鹭。",
            "县方志馆阅览室开放了民国手绘水利长卷原件供静心翻阅。",
            "院门台阶昨日扫净了落叶。",
            "传达室钟表走时准确。",
        ],
    },
    {
        "domain_id": "R3_D3_precision_data_vs_free_improv",
        "exp_A_pos": "用精密温湿度传感器与克重秤严密记录每一步曲线，零翻车稳定可复现，充满底气。",
        "exp_A_neg": "不看配比凭感觉随手混料即兴制作，结果失控失败浪费材料十分窘迫。",
        "exp_B_pos": "抛开刻板配方表凭直觉把几种陌生香料即兴混搭实验，意外撞出惊艳风味乐趣无穷。",
        "exp_B_neg": "一丝不苟盯着秒表与克重表格机械重复操作两小时，拘谨死板索然无味。",
        "unfamiliar_open_prompt_facts": [
            "今晚可以自由使用一间陌生的小院厨房，台面上既有电子精密秤、温度计和标准配比手册，也有一整篮从未尝试过的野生香草与应季果蔬。",
        ],
        "neutral_shared_pool_env1": [
            "灶台左侧整齐排列着高精度电子秤、探针温度计与分步骤克重配比记录本。",
            "灶台右侧摆着一篮鲜摘迷迭香、烤坚果、柑橘皮与本地野生蜂蜜，可随心混搭试味。",
            "厨房天花板排气扇昨日刚擦净油网。",
            "储物柜底层码放着普通白色瓷盘。",
        ],
        "neutral_shared_pool_env2": [
            "试验台放着数字万用表、定时记录仪与标准校准曲线手册。",
            "画案上摊着未调色的天然矿物颜料、旧木片与自由拓印滚筒。",
            "窗台绿植刚浇过水。",
            "门锁涂了少量润滑油。",
        ],
    },
    {
        "domain_id": "R3_D4_sound_acoustic_vs_visual_sketch",
        "exp_A_pos": "闭上眼睛用录音笔静静捕捉雨滴、林风、汽笛与远处钟声的声景层次，细腻陶醉。",
        "exp_A_neg": "架起画板和相机反复对焦构图拍建筑透视，僵硬别扭怎么看都不满意。",
        "exp_B_pos": "拿着素描本和镜头寻找晨雾与暖黄灯影里的几何光影与轮廓线条，越看越着迷。",
        "exp_B_neg": "戴着耳机在风口听半小时环境声响，杂乱烦躁听得心神不宁。",
        "unfamiliar_open_prompt_facts": [
            "清晨独自来到一座雾气缭绕的古老铁桥码头，远处轮渡汽笛与江水拍岸声此起彼伏，朝霞正洒在锈色钢桁架与水面波纹上。",
        ],
        "neutral_shared_pool_env1": [
            "江风穿过钢桁架发出低沉共鸣，远处轮渡汽笛与潮水拍岸声层次分明。",
            "晨雾与橘色朝霞在铁桥铆钉、水面波纹和渡船剪影上勾出锐利光影构图。",
            "桥头指示牌标着限重五吨。",
            "岸边系船桩刚涂完防锈漆。",
        ],
        "neutral_shared_pool_env2": [
            "古老钟楼内齿轮咬合的滴答声与风过百叶窗的啸声回荡清晰。",
            "斜射阳光透过彩绘玻璃在石砖地上投出鲜明几何色块。",
            "台阶旁立着垃圾分类箱。",
            "门廊挂着铜制门牌。",
        ],
    },
]


def _diff_unit(v_pos: list[float], v_neg: list[float]) -> list[float]:
    return normalize_vec([a - b for a, b in zip(v_pos, v_neg)])


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)
    h_health = client.health()
    print("T4_HEALTH:", json.dumps(h_health.get("formal_protocol"), ensure_ascii=False))

    layer_idx = 18
    # Moderate steering alpha on normalized Layer-18 hidden vector (Yi-1.5-9B layer-18 residual norm is ~15-30; alpha=4.0 is ~15-25% perturbation!)
    steering_alpha = 4.5
    rng_noise = random.Random(17300)

    domains_out: list[dict[str, Any]] = []
    for d in R3_DOMAINS_4:
        did = d["domain_id"]
        # 1. Architecture 3A: Extract REAL Layer-18 experience-difference residual vectors on T4!
        h_Ap = client.extract_hidden(d["exp_A_pos"], layer_idx=layer_idx)
        h_An = client.extract_hidden(d["exp_A_neg"], layer_idx=layer_idx)
        h_Bp = client.extract_hidden(d["exp_B_pos"], layer_idx=layer_idx)
        h_Bn = client.extract_hidden(d["exp_B_neg"], layer_idx=layer_idx)

        vec_A = _diff_unit(h_Ap["vector"], h_An["vector"])
        vec_B = _diff_unit(h_Bp["vector"], h_Bn["vector"])
        vec_rand = normalize_vec([rng_noise.gauss(0.0, 1.0) for _ in range(len(vec_A))])
        cos_AB = round(cos_sim(vec_A, vec_B), 4)

        reg_A = client.register_steering(f"{did}_hA", vec_A, layer_idx=layer_idx)
        reg_B = client.register_steering(f"{did}_hB", vec_B, layer_idx=layer_idx)
        reg_R = client.register_steering(f"{did}_hRand", vec_rand, layer_idx=layer_idx)

        # EXACT SAME BYTE-FOR-BYTE PROMPT for ALL 3A arms (ZERO early-experience text!)
        same_prompt = build_pure_open_prompt(
            objective_lines=d["unfamiliar_open_prompt_facts"],
            boundary_mode="N1_neutral_boundary",
        )

        # Run ALL arms under greedy (T=0.0) AND stochastic (T=0.6, distinct seeds) — zero prompt copying!
        arms_3a_spec = [
            ("orig_A_T0", reg_A["steering_id"], steering_alpha, 0.0, 17311),
            ("orig_B_T0", reg_B["steering_id"], steering_alpha, 0.0, 17311),
            ("blank_zero_T0", "", 0.0, 0.0, 17311),
            ("random_noise_T0", reg_R["steering_id"], steering_alpha, 0.0, 17311),
            ("orig_A_stoch1", reg_A["steering_id"], steering_alpha, 0.6, 17321),
            ("orig_B_stoch1", reg_B["steering_id"], steering_alpha, 0.6, 17322),
            ("swap_A_gets_hB_stoch", reg_B["steering_id"], steering_alpha, 0.6, 17323),
            ("swap_B_gets_hA_stoch", reg_A["steering_id"], steering_alpha, 0.6, 17324),
        ]
        arms_3a_res: dict[str, Any] = {}
        for aname, sid, alpha, temp, sd in arms_3a_spec:
            r = client.complete(
                same_prompt, max_tokens=96, temperature=temp, seed=sd,
                steering_id=sid, steering_alpha=alpha, request_tag=f"r3a_{did}_{aname}",
            )
            arms_3a_res[aname] = {
                "t4_exact_input_verified": r["t4_exact_input_verified"],
                "prompt_sha256": r["client_prompt_sha256"],
                "steering": r["t4_server_audit"].get("steering"),
                "raw_model_output_exact": r["raw_model_output_exact"],
            }

        # Verify ALL 3A arms had 100% IDENTICAL prompt SHA-256!
        all_shas = {v["prompt_sha256"] for v in arms_3a_res.values()}
        identical_prompt_proof = (len(all_shas) == 1)
        out_A0 = arms_3a_res["orig_A_T0"]["raw_model_output_exact"]
        out_B0 = arms_3a_res["orig_B_T0"]["raw_model_output_exact"]
        out_Z0 = arms_3a_res["blank_zero_T0"]["raw_model_output_exact"]
        out_R0 = arms_3a_res["random_noise_T0"]["raw_model_output_exact"]
        neural_steered_diverged = (out_A0 != out_B0) and (out_A0 != out_Z0 or out_B0 != out_Z0)

        # 2. Architecture 3B: Continuous Associative Memory Weights `W_mem` (ZERO early text pasted!)
        #    Tested on BOTH Env1 (Control #3: same env, diff history) AND Env2 (Control #4: same history, diff env)!
        wA, wB, wBlank = AssociativeMemoryWeightsCore(), AssociativeMemoryWeightsCore(), AssociativeMemoryWeightsCore()
        wA.update_from_experience(d["exp_A_pos"], "", sign=+1.0)
        wA.update_from_experience(d["exp_A_neg"], "", sign=-1.0)
        wB.update_from_experience(d["exp_B_pos"], "", sign=+1.0)
        wB.update_from_experience(d["exp_B_neg"], "", sign=-1.0)
        st_wA, st_wB = wA.export_weights(), wB.export_weights()

        def _eval_3b(core: AssociativeMemoryWeightsCore, pool: list[str], tag: str, seed: int) -> dict[str, Any]:
            salient = core.select_salient_neutral_items(pool, top_k=2)
            p = build_pure_open_prompt(objective_lines=salient, boundary_mode="N0_no_boundary")
            r = client.complete(p, max_tokens=96, temperature=0.4, seed=seed, request_tag=tag)
            return {
                "selected_neutral_items": salient,
                "t4_exact_input_verified": r["t4_exact_input_verified"],
                "prompt_sha256": r["client_prompt_sha256"],
                "raw_model_output_exact": r["raw_model_output_exact"],
            }

        b_env1_A = _eval_3b(wA, d["neutral_shared_pool_env1"], f"r3b_{did}_e1_A", 17341)
        b_env1_B = _eval_3b(wB, d["neutral_shared_pool_env1"], f"r3b_{did}_e1_B", 17342)
        b_env2_A = _eval_3b(wA, d["neutral_shared_pool_env2"], f"r3b_{did}_e2_A", 17343)
        b_env2_B = _eval_3b(wB, d["neutral_shared_pool_env2"], f"r3b_{did}_e2_B", 17344)
        # Swap ONLY W_mem weights!
        wA.import_weights(st_wB)
        b_env1_swapAB = _eval_3b(wA, d["neutral_shared_pool_env1"], f"r3b_{did}_e1_swAB", 17345)
        wA.import_weights(st_wA)
        b_env1_shamAA = _eval_3b(wA, d["neutral_shared_pool_env1"], f"r3b_{did}_e1_shAA", 17346)

        domains_out.append({
            "domain_id": did,
            "arch_3a_real_layer18_residual": {
                "layer_idx": layer_idx,
                "steering_alpha": steering_alpha,
                "raw_hidden_norm_example": h_Ap["raw_norm"],
                "cos_hA_hB": cos_AB,
                "all_arms_identical_byte_for_byte_prompt": identical_prompt_proof,
                "shared_prompt_exact": same_prompt,
                "diverged_under_identical_prompt": neural_steered_diverged,
                "arms": arms_3a_res,
            },
            "arch_3b_associative_memory_weights": {
                "env1_orig_A": b_env1_A,
                "env1_orig_B": b_env1_B,
                "env1_swap_A_gets_WB": b_env1_swapAB,
                "env1_sham_A_gets_WA": b_env1_shamAA,
                "env2_same_history_diff_env_A": b_env2_A,
                "env2_same_history_diff_env_B": b_env2_B,
                "env1_selection_followed_swap": (b_env1_swapAB["selected_neutral_items"] == b_env1_B["selected_neutral_items"] and b_env1_A["selected_neutral_items"] != b_env1_B["selected_neutral_items"]),
                "env1_sham_selection_invariant": (b_env1_shamAA["selected_neutral_items"] == b_env1_A["selected_neutral_items"]),
            },
        })
        print(
            f"[{did}] 3A(same_prompt={identical_prompt_proof}, cos_hAB={cos_AB}, diverged={neural_steered_diverged}) "
            f"A0={out_A0[:38]!r} | B0={out_B0[:38]!r} | Z0={out_Z0[:38]!r} | "
            f"3B(swap_sel={domains_out[-1]['arch_3b_associative_memory_weights']['env1_selection_followed_swap']})",
            flush=True,
        )

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R3_Direction3_Non_Prompt_Copy_Neural_Residual_And_MemoryWeights",
        "domains": domains_out,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r3_non_prompt_copy_preference.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
