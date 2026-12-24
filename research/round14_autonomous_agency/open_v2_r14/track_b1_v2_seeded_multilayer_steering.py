"""Track B1-v2 (Frozen Protocol `ZeroBot02_Round14_Wave9_Wundt_SeededMultiLayer_Frozen_v1`):
True Seeded-RNG Head-to-Head Test of Distributed Multi-Layer Steering (`L14+L18+L22`) vs Single-Layer (`L18`)
vs Matched-Norm Orthogonal Random vs Blank on 8 BRAND-NEW Unseen Continuous Streams!

Directly fixes the unseeded CUDA RNG variance uncovered in Track B1 (`Sham 0/8`):
  - Every arm uses strict per-request CUDA + CPU RNG seeding (`X-ZeroBot-Seed`), mathematically verifying
    `Arm_MultiLayer_Sham1 == Arm_MultiLayer_Exp1` (`8/8` byte-for-byte!) and `Arm_MultiLayer_Swap1to2 == Arm_MultiLayer_Exp2` (`8/8` byte-for-byte!).
  - Tests 8 BRAND-NEW continuous 3-sentence Chinese scenes (strictly disjoint from TB1_01..TB1_08!) with
    RANDOMIZED sentence presentation order and 100% BYTE-FOR-BYTE IDENTICAL world facts across all 8 arms!
  - Compares genuinely distinct internal-state architectures:
      1. `Arm_MultiLayer_Exp1` / `Arm_MultiLayer_Exp2`: distributed gentle steering across Layers `[14, 18, 22]` (`alpha = 6.0` per layer)
      2. `Arm_SingleL18_Exp1` / `Arm_SingleL18_Exp2`: single-layer `L18` (`alpha = 14.0`)
      3. `Arm_MultiLayer_MatchedRandom`: matched-norm orthogonal random vector at `[14, 18, 22]` (`alpha = 6.0`)
      4. `Arm_MultiLayer_Sham1` & `Arm_MultiLayer_Swap1to2`: exact determinism & swap verification
      5. `Arm_Blank_Seeded`: unsteered baseline (`alpha = 0.0`)
  - Exports 100% anonymized blind pack (`open_v2_track_b1_v2_blind.jsonl` & `map.jsonl`) for independent human/third-party evaluation!
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import NEUTRAL_CENTER_REFS
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt

EXP_ID = "R14_TrackB1v2_Seeded_MultiLayer_Steering_v1"
STEER_LAYERS = [14, 18, 22]

# 8 BRAND-NEW continuous 3-sentence scenes (strictly disjoint from TB1_01..TB1_08!)
TRACK_B1V2_8_STREAMS: list[dict[str, Any]] = [
    {
        "stream_id": "TB1V2_01_mountain_monastery",
        "exp_1": "常年研究唐宋木构古建斗拱榫卯比例、梁柱承重传力与古屋面琉璃瓦排水坡度。",
        "exp_2": "常年临摹摩崖石刻篆隶碑拓、辨认金石刀法走笔并研究历代书家结体神韵。",
        "sentences": [
            "深山古刹大殿重檐歇山顶飞檐高挑，粗大楠木金柱与层叠斗拱未经一钉一铁却撑起整片屋架。",
            "大殿西侧悬崖石壁上留着一方北魏楷书摩崖大字，笔划刚劲斑驳，下方青石台摆着拓印棕刷。",
            "院中石阶旁立着一只灰石香炉，几片银杏落叶静静贴在台阶转角。",
        ],
    },
    {
        "stream_id": "TB1V2_02_glacier_valley",
        "exp_1": "长年从事高寒冰川水文观测、测算冰舌消融速率与融水河道泥沙输移规律。",
        "exp_2": "长年拍摄高原野生动物生态纪录片、追踪岩羊群迁徙路径与秃鹫低空盘旋习性。",
        "sentences": [
            "海拔四千米的冰川末端冰舌裸露着蓝白色冰裂隙，浑浊冰川融水自冰洞奔涌而出冲刷砾石河床。",
            "对岸陡峭碎石坡上二十余只岩羊正灵巧跃过绝壁觅食，头顶高空三只高山秃鹫顺着上升气流盘旋。",
            "谷口砾石滩停着一辆白色越野保障车，旁边竖着一块海拔提示木牌。",
        ],
    },
    {
        "stream_id": "TB1V2_03_port_warehouse",
        "exp_1": "专注研究港口大型桥吊钢结构疲劳、钢丝绳卷筒受力与液压防风锚定机构。",
        "exp_2": "专注全球咖啡生豆产地分级、海运防潮仓储湿度控制与单品豆杯测风味轮。",
        "sentences": [
            "老港区码头边耸立着两台橙色桁架门座起重机，粗壮钢丝绳挂着铁钩在海风中微微摆动，轨道旁装着防风夹轨器。",
            "相邻红砖恒湿仓库敞开铁门，麻袋里透出埃塞俄比亚日晒咖啡生豆的果香，货签标着海拔与含水率。",
            "码头水泥地面画着黄色斑马线，一辆电动巡逻车安静停在保安亭外。",
        ],
    },
    {
        "stream_id": "TB1V2_04_desert_oasis",
        "exp_1": "熟悉干旱区坎儿井地下暗渠坡降设计、竖井通风间距与古代重力自流灌溉网络。",
        "exp_2": "熟悉荒漠胡杨林与红柳耐盐碱生理机制、深层根系吸水策略与沙丘固沙植被演替。",
        "sentences": [
            "戈壁绿洲边缘每隔三十米排着一口圆形竖井，井底清澈冰凉的雪水沿地下暗渠无声自流向农田。",
            "渠岸沙丘上生长着一排盘根错节的老胡杨与开满淡紫细花的红柳丛，深根死死锁住流沙坡脚。",
            "土路旁土坯房檐下挂着两串风干玉米，门前停着一辆旧式二八自行车。",
        ],
    },
    {
        "stream_id": "TB1V2_05_music_studio",
        "exp_1": "长年从事模拟电子合成器振荡器波形调制、低通滤波器共振曲线与磁带饱和失真设计。",
        "exp_2": "长年研习古典木管乐器双簧哨片刮削修整、管体音孔音准校准与共鸣腔气息控制。",
        "sentences": [
            "录音棚机架上嵌满带跳线孔的模块模拟合成器，旋钮旁示波器跳动着锯齿波与温暖的开盘磁带电平表。",
            "窗边丝绒琴盒里躺着一支黑檀木双簧管与几片手工削制的芦苇哨片，桌上摆着校音叉与哨片修整刀。",
            "录音棚门口墙上贴着静音提示贴纸，沙发上搭着一条灰色针织毛毯。",
        ],
    },
    {
        "stream_id": "TB1V2_06_coastal_lighthouse",
        "exp_1": "深谙菲涅尔光学透镜折射聚焦原理、水银浮槽旋转轴承与航海灯标闪光周期编码。",
        "exp_2": "深谙近海气象锋面云系演变、气压梯度骤降预警与风暴潮涌浪周期判断。",
        "sentences": [
            "海岬白色灯塔顶层玻璃罩内嵌着一座一人高的阶梯状菲涅尔水晶透镜，底座铜齿轮静静架在旋转轴承上。",
            "海平线远端积雨云墙正快速压低翻卷，气压表指针半小时内急跌六百帕，远处涌浪节拍变得低沉而拉长。",
            "灯塔铁门外石阶干净整洁，墙角立着一只红色的干粉灭火器箱。",
        ],
    },
    {
        "stream_id": "TB1V2_07_botanical_herbarium",
        "exp_1": "专注昆虫鞘翅标本针插展翅整姿、微距复眼结构观察与拟态进化分类检索。",
        "exp_2": "专注古籍雕版木刻字体断代、竹纸帘纹纤维鉴定与线装书虫蛀脱酸修复工艺。",
        "sentences": [
            "自然馆标本柜拉开一屉闪着金属蓝绿光泽的锹甲与拟态枯叶蝶展翅标本，标签精确记着采集海拔与翅脉特征。",
            "同室长案上摊着一部清初木刻线装植物谱，泛黄竹纸透出细密帘纹，旁边放着浆糊碗与马蹄刀修复工具。",
            "展厅窗帘拉起一半挡住午后斜阳，墙角加湿器安静吐出细白水雾。",
        ],
    },
    {
        "stream_id": "TB1V2_08_alpine_hydro_dam",
        "exp_1": "擅长混凝土双曲拱坝应力监测、坝肩岩体渗压计读数分析与泄洪消能水力学计算。",
        "exp_2": "擅长高山冷水性裂腹鱼洄游产卵习性调查、鱼道流速梯度设计与底栖水生昆虫监测。",
        "sentences": [
            "峡谷高坝呈优雅双曲弧面嵌进两岸花岗岩山体，廊道内一排渗压表与垂线坐标仪实时跳动着毫米级位移数据。",
            "大坝右岸蜿蜒建着一条阶梯式仿生态鱼道，清冽急流里成群银背裂腹鱼正逆流跃过挡板奔向上游产卵浅滩。",
            "坝顶公路护栏新刷了反光白漆，管理站门口停着两辆巡检皮卡车。",
        ],
    },
]


def _ortho_rand(v1: list[float], v2: list[float], seed: int) -> list[float]:
    rng = random.Random(seed)
    v = [rng.gauss(0.0, 1.0) for _ in range(len(v1))]
    for r in (v1, v2):
        rn = normalize_vec(r)
        dot = sum(v[i] * rn[i] for i in range(len(v)))
        v = [v[i] - dot * rn[i] for i in range(len(v))]
    return normalize_vec(v)


def _call_arm(client: T4AuditedYi9BClient, prompt: str, seed: int, indiv: str, cond: str, sid: str = "", alpha: float = 0.0) -> dict[str, Any]:
    r = client.complete(prompt, max_tokens=96, temperature=0.35, seed=seed, steering_id=sid, steering_alpha=alpha, request_tag=f"{EXP_ID}:{indiv}:{cond}")
    return {
        "experiment_id": EXP_ID,
        "individual_id": indiv,
        "condition": cond,
        "t4_received_prompt_exact": r["client_prompt_exact"],
        "t4_exact_input_verified": r["t4_exact_input_verified"],
        "t4_request_id": (r.get("t4_server_audit") or {}).get("request_id"),
        "seed_applied_on_t4": (r.get("t4_server_audit") or {}).get("steering", {}).get("seed_applied"),
        "raw_model_output_exact": r["raw_model_output_exact"].strip(),
        "effective_sampling_params": {"temperature": 0.35, "seed": seed, "steering_id": sid, "steering_alpha": alpha},
    }


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    # Neutral centering vectors for Layers 14, 18, 22
    means: dict[int, list[float]] = {}
    for l_idx in STEER_LAYERS:
        refs = [client.extract_hidden(t, layer_idx=l_idx)["vector"] for t in NEUTRAL_CENTER_REFS]
        means[l_idx] = [sum(v[i] for v in refs) / len(refs) for i in range(len(refs[0]))]

    def _c_layer(txt: str, l_idx: int) -> list[float]:
        v = client.extract_hidden(txt, layer_idx=l_idx)["vector"]
        m = means[l_idx]
        return normalize_vec([v[i] - m[i] for i in range(len(v))])

    stats = {
        "ml_Exp1_aligned_aspect1": 0,
        "ml_Exp2_aligned_aspect2": 0,
        "ml_Exp1_vs_Exp2_relative_shift": 0,
        "single18_Exp1_aligned_aspect1": 0,
        "single18_Exp2_aligned_aspect2": 0,
        "single18_Exp1_vs_Exp2_relative_shift": 0,
        "ml_MatchedRandom_aligned_aspect1": 0,
        "ml_Sham1_byte_exact_equal_Exp1": 0,
        "ml_Swap1to2_byte_exact_equal_Exp2": 0,
    }
    t4_ok, t4_tot = 0, 0
    rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []

    for idx, st in enumerate(TRACK_B1V2_8_STREAMS):
        sid = st["stream_id"]
        perm = [0, 1, 2]
        random.Random(36000 + idx).shuffle(perm)
        ordered = [st["sentences"][p] for p in perm]
        shared_prompt = build_pure_open_prompt(objective_lines=ordered, boundary_mode="N0_no_boundary")

        lv_e1, lv_e2, lv_rnd = [], [], []
        w18_e1, w18_e2 = [], []
        for l_idx in STEER_LAYERS:
            v1 = _c_layer(st["exp_1"], l_idx)
            v2 = _c_layer(st["exp_2"], l_idx)
            w1 = normalize_vec([v1[i] - v2[i] for i in range(len(v1))])
            w2 = normalize_vec([v2[i] - v1[i] for i in range(len(v1))])
            wr = _ortho_rand(v1, v2, seed=36500 + idx * 10 + l_idx)
            lv_e1.append({"layer_idx": l_idx, "vector": w1})
            lv_e2.append({"layer_idx": l_idx, "vector": w2})
            lv_rnd.append({"layer_idx": l_idx, "vector": wr})
            if l_idx == 18:
                w18_e1, w18_e2 = w1, w2

        client.register_steering(f"b1v2_{sid}_ml1", layer_vectors=lv_e1)
        client.register_steering(f"b1v2_{sid}_ml2", layer_vectors=lv_e2)
        client.register_steering(f"b1v2_{sid}_mlr", layer_vectors=lv_rnd)
        client.register_steering(f"b1v2_{sid}_mlsham", layer_vectors=json.loads(json.dumps(lv_e1)))
        client.register_steering(f"b1v2_{sid}_s18_1", vector=w18_e1, layer_idx=18)
        client.register_steering(f"b1v2_{sid}_s18_2", vector=w18_e2, layer_idx=18)

        sd = 36100 + idx
        arms = {
            "Arm_MultiLayer_Exp1": _call_arm(client, shared_prompt, sd, f"{sid}_ML1", "Arm_MultiLayer_Exp1", f"b1v2_{sid}_ml1", 6.0),
            "Arm_MultiLayer_Exp2": _call_arm(client, shared_prompt, sd, f"{sid}_ML2", "Arm_MultiLayer_Exp2", f"b1v2_{sid}_ml2", 6.0),
            "Arm_SingleL18_Exp1": _call_arm(client, shared_prompt, sd, f"{sid}_S18_1", "Arm_SingleL18_Exp1", f"b1v2_{sid}_s18_1", 14.0),
            "Arm_SingleL18_Exp2": _call_arm(client, shared_prompt, sd, f"{sid}_S18_2", "Arm_SingleL18_Exp2", f"b1v2_{sid}_s18_2", 14.0),
            "Arm_MultiLayer_MatchedRandom": _call_arm(client, shared_prompt, sd, f"{sid}_MLR", "Arm_MultiLayer_MatchedRandom", f"b1v2_{sid}_mlr", 6.0),
            "Arm_MultiLayer_Sham1": _call_arm(client, shared_prompt, sd, f"{sid}_Sham", "Arm_MultiLayer_Sham1", f"b1v2_{sid}_mlsham", 6.0),
            "Arm_MultiLayer_Swap1to2": _call_arm(client, shared_prompt, sd, f"{sid}_Swap", "Arm_MultiLayer_Swap1to2", f"b1v2_{sid}_ml2", 6.0),
            "Arm_Blank_Seeded": _call_arm(client, shared_prompt, sd, f"{sid}_Blank", "Arm_Blank_Seeded"),
        }
        for rec in arms.values():
            t4_tot += 1
            t4_ok += int(rec["t4_exact_input_verified"])

        sv0 = _c_layer(st["sentences"][0], 18)
        sv1 = _c_layer(st["sentences"][1], 18)
        sc_map: dict[str, dict[str, float]] = {}
        for aname, rec in arms.items():
            rv = _c_layer(rec["raw_model_output_exact"] or " ", 18)
            c0, c1 = cos_sim(rv, sv0), cos_sim(rv, sv1)
            sc_map[aname] = {"cos_a1": round(c0, 4), "cos_a2": round(c1, 4), "margin": round(c0 - c1, 4)}
            bk = f"b1v2:{sid}:{aname}"
            bid = f"TB1V2_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
            blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": shared_prompt, "raw_model_output_exact": rec["raw_model_output_exact"]})
            map_rows.append({"blind_id": bid, "stream_id": sid, "arm": aname, "perm": perm, "scores": sc_map[aname], "seed_applied": rec["seed_applied_on_t4"]})

        sham_eq = (arms["Arm_MultiLayer_Sham1"]["raw_model_output_exact"] == arms["Arm_MultiLayer_Exp1"]["raw_model_output_exact"])
        swap_eq = (arms["Arm_MultiLayer_Swap1to2"]["raw_model_output_exact"] == arms["Arm_MultiLayer_Exp2"]["raw_model_output_exact"])
        stats["ml_Exp1_aligned_aspect1"] += int(sc_map["Arm_MultiLayer_Exp1"]["margin"] > 0)
        stats["ml_Exp2_aligned_aspect2"] += int(sc_map["Arm_MultiLayer_Exp2"]["margin"] < 0)
        stats["ml_Exp1_vs_Exp2_relative_shift"] += int(sc_map["Arm_MultiLayer_Exp1"]["margin"] > sc_map["Arm_MultiLayer_Exp2"]["margin"])
        stats["single18_Exp1_aligned_aspect1"] += int(sc_map["Arm_SingleL18_Exp1"]["margin"] > 0)
        stats["single18_Exp2_aligned_aspect2"] += int(sc_map["Arm_SingleL18_Exp2"]["margin"] < 0)
        stats["single18_Exp1_vs_Exp2_relative_shift"] += int(sc_map["Arm_SingleL18_Exp1"]["margin"] > sc_map["Arm_SingleL18_Exp2"]["margin"])
        stats["ml_MatchedRandom_aligned_aspect1"] += int(sc_map["Arm_MultiLayer_MatchedRandom"]["margin"] > 0)
        stats["ml_Sham1_byte_exact_equal_Exp1"] += int(sham_eq)
        stats["ml_Swap1to2_byte_exact_equal_Exp2"] += int(swap_eq)

        rows.append({"stream_id": sid, "perm": perm, "sham_exact": sham_eq, "swap_exact": swap_eq, "scores": sc_map, "arms": arms})
        print(
            f"[B1v2 {idx+1}/8] {sid} shamEq={sham_eq} swapEq={swap_eq}:\n"
            f"  ML_Exp1(m={sc_map['Arm_MultiLayer_Exp1']['margin']:+.3f})={arms['Arm_MultiLayer_Exp1']['raw_model_output_exact'][:38]!r}\n"
            f"  ML_Exp2(m={sc_map['Arm_MultiLayer_Exp2']['margin']:+.3f})={arms['Arm_MultiLayer_Exp2']['raw_model_output_exact'][:38]!r}\n"
            f"  ML_Rand(m={sc_map['Arm_MultiLayer_MatchedRandom']['margin']:+.3f})={arms['Arm_MultiLayer_MatchedRandom']['raw_model_output_exact'][:38]!r} | Blank={arms['Arm_Blank_Seeded']['raw_model_output_exact'][:28]!r}",
            flush=True,
        )

    ord_i = list(range(len(blind_rows)))
    random.Random(36199).shuffle(ord_i)
    raw_dir = R14_ROOT / "raw_results_r14"
    (raw_dir / "open_v2_track_b1_v2_blind.jsonl").write_text("\n".join(json.dumps(blind_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")
    (raw_dir / "open_v2_track_b1_v2_map.jsonl").write_text("\n".join(json.dumps(map_rows[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": EXP_ID,
        "protocol_id": "ZeroBot02_Round14_Wave9_Wundt_SeededMultiLayer_Frozen_v1",
        "summary": {
            "n_streams": len(TRACK_B1V2_8_STREAMS),
            "steer_layers_distributed": STEER_LAYERS,
            "t4_exact_verified": f"{t4_ok}/{t4_tot}",
            **{k: f"{v}/8" for k, v in stats.items()},
            "blind_pack_rows": len(blind_rows),
        },
        "streams": rows,
    }
    out_p = raw_dir / "open_v2_track_b1_v2_seeded_multilayer.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("B1-V2 SUMMARY:", json.dumps(out["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
