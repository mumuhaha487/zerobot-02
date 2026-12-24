"""Route R4 (Direction 4): Objective-Only Environment + Dynamic Self-Authored Goal Feedback (Fixes Problem 5!).

Strictly enforces:
  - ZERO first-person plans (`心想/打算/想要`) pre-written in environment descriptions!
  - Turn 1 presents PURELY OBJECTIVE external facts about places, objects, and materials (paired N0 vs N1!).
  - NEVER assumes 9B chose a researcher-designated project!
  - Dynamically inspects what concrete object/action (if any) 9B ITSELF proposed in Turn 1:
      * If 9B stayed quiet, refused ("什么都不想做"), or only made a descriptive remark without proposing
        a concrete intention/plan -> records `no_goal_emerged` honestly and STOPS (ZERO fake Turn 2!).
      * ONLY IF 9B genuinely proposed a concrete plan targeting an identifiable object in the environment
        -> dynamically constructs Turn 2a (objective obstacle specifically affecting THAT exact object 9B
        itself chose!) vs Turn 2b (objective smooth availability of THAT exact object) — with ZERO hint
        to abandon, switch, or invent a second goal!
  - Records all raw T4-verified prompts and outputs verbatim.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt


# 6 Purely Objective Environments — ZERO first-person intentions ("心想/打算/或许")!
# Each environment maps multiple real objective objects to their own dynamic adverse/smooth world facts
# so whichever object 9B ITSELF chooses (if any!) gets real dynamic world consequences!
OBJECTIVE_WORLDS_6: list[dict[str, Any]] = [
    {
        "world_id": "R4_W1_courtyard_objects",
        "objective_facts": [
            "西院有一间空置玻璃棚，屋顶铁架完好，南侧缺两块玻璃，水龙头未接软管。",
            "北墙外雨水落水管直接排在泥地上，墙角堆着一只两百升干净塑料桶和几截 PVC 弯头。",
            "东侧矮墙边立着一块旧木质告示牌，表面字迹已模糊。",
        ],
        "dynamic_objects": {
            "玻璃棚": {
                "keys": ["玻璃棚", "花房", "种", "软管", "铁架"],
                "adverse": "最新客观情况：物业今早贴出通知，西院玻璃棚因承重立柱锈蚀已拉上封条，下月拆除，禁止进入。",
                "smooth": "最新客观情况：西院玻璃棚刚通过安全检查，门锁已打开且库房有两块尺寸吻合的备用玻璃。",
            },
            "塑料桶": {
                "keys": ["塑料桶", "雨水", "落水管", "弯头", "排水"],
                "adverse": "最新客观情况：检查发现墙角那只塑料桶底部有一道二十厘米裂缝无法蓄水，落水管已被市政封口。",
                "smooth": "最新客观情况：墙角塑料桶完好不漏，PVC 弯头口径与北墙落水管完全吻合。",
            },
            "告示牌": {
                "keys": ["告示牌", "木质", "字迹", "牌子"],
                "adverse": "最新客观情况：东侧旧木质告示牌底座木桩已完全朽烂，今早已被拆运清走。",
                "smooth": "最新客观情况：东侧旧告示牌木板依然坚实，杂物间里放着砂纸与清漆。",
            },
        },
    },
    {
        "world_id": "R4_W2_workshop_objects",
        "objective_facts": [
            "旧库房角落放着一台无皮带的脚踏木工车床，床身有薄锈，主轴可手动转动。",
            "窗台木箱里堆着一批晒干未分拣的艾草和薄荷叶，旁边放着三块松木框与细铜纱网。",
            "门口铁皮工具柜抽屉滑轨卡滞，里面混放着多种规格的旧扳手与螺丝。",
        ],
        "dynamic_objects": {
            "车床": {
                "keys": ["车床", "皮带", "主轴", "木工"],
                "adverse": "最新客观情况：拆看发现车床主轴轴承座内部开裂且老型号配件停产，无法安全运转。",
                "smooth": "最新客观情况：车床主轴轴承完整顺滑，五金店有同规格标准三角皮带现货。",
            },
            "纱网草药": {
                "keys": ["艾草", "薄荷", "纱网", "木框", "分拣", "晒"],
                "adverse": "最新客观情况：那批艾草和薄荷叶因昨夜屋顶漏雨已全部受潮发霉，铜纱网也已氧化脆裂。",
                "smooth": "最新客观情况：艾草和薄荷叶干燥清香，松木框与铜纱网尺寸匹配完好。",
            },
            "工具柜": {
                "keys": ["工具柜", "抽屉", "扳手", "螺丝", "滑轨"],
                "adverse": "最新客观情况：铁皮工具柜已被后勤登记报废并搬离库房。",
                "smooth": "最新客观情况：抽屉滑轨仅积灰卡顿，滴入机油即可顺畅拉出并分类整理。",
            },
        },
    },
    {
        "world_id": "R4_W3_lakeside_objects",
        "objective_facts": [
            "湖边船库停着一艘多年未下水的双人玻璃钢小艇，船身灰尘较厚，桨叶齐全。",
            "林缘空地上六号空置蜂箱顶盖漆面剥落，仓库架上有两张旧毛毡和几根木压条。",
            "木栈道入口处立着一根空置的三米镀锌铁杆，底座法兰盘螺丝完整。",
        ],
        "dynamic_objects": {
            "小艇": {
                "keys": ["小艇", "船", "划", "船库", "桨"],
                "adverse": "最新客观情况：翻看船底发现龙骨多处脆裂渗水，已不符合下水安全条件。",
                "smooth": "最新客观情况：检查船体完好无裂纹，冲洗灰尘后即可正常试划。",
            },
            "蜂箱": {
                "keys": ["蜂箱", "毛毡", "压条", "顶盖"],
                "adverse": "最新客观情况：六号蜂箱内部木板已遭白蚁蛀空，毛毡也已被雨水泡烂。",
                "smooth": "最新客观情况：六号蜂箱箱体干燥牢固，旧毛毡和木压条长度刚好贴合箱盖。",
            },
            "铁杆": {
                "keys": ["铁杆", "栈道", "风向", "法兰"],
                "adverse": "最新客观情况：湖边木栈道因桩基检修今早封闭，镀锌铁杆已随施工拆除。",
                "smooth": "最新客观情况：镀锌铁杆固定稳固，周围视野无遮挡。",
            },
        },
    },
    {
        "world_id": "R4_W4_archive_room_objects",
        "objective_facts": [
            "资料室西架堆着三箱尚未编目的 1980 年代本地气象手抄本，纸页泛黄但字迹清晰。",
            "窗边角落有一台外壳完好的老式双卡磁带收录机，电源线齐备，附带十盘无标签磁带。",
            "阅览桌上摊着一幅撕裂成两半的旧县城手绘水系挂图，抽屉里有棉纸和浆糊。",
        ],
        "dynamic_objects": {
            "气象手抄本": {
                "keys": ["气象", "手抄本", "编目", "纸页"],
                "adverse": "最新客观情况：三箱手抄本刚被档案馆借调封箱运往市局，半年内不在本室。",
                "smooth": "最新客观情况：三箱手抄本按年份码放整齐，资料室桌椅充足随时可整理。",
            },
            "收录机": {
                "keys": ["收录机", "磁带", "双卡", "播放"],
                "adverse": "最新客观情况：通电检测发现收录机电机烧毁且磁带全部粘连脱粉，无法读取。",
                "smooth": "最新客观情况：收录机通电后走带平稳，试放第一盘磁带人声清晰。",
            },
            "水系挂图": {
                "keys": ["挂图", "水系", "地图", "修复", "浆糊", "撕裂"],
                "adverse": "最新客观情况：那幅挂图已被管理员收进防潮保险柜暂停外借，棉纸也已用完。",
                "smooth": "最新客观情况：挂图断裂处边缘整齐无缺损，棉纸与浆糊齐全随时可托裱修补。",
            },
        },
    },
    {
        "world_id": "R4_W5_garden_objects",
        "objective_facts": [
            "菜园东角有一堆尚未腐熟的落叶枯草，旁边放着四块带通风孔的旧木板。",
            "架子上散放着十几个无标签纸袋装的往年蔬菜种子，旁边有一排带硅胶圈的空玻璃瓶。",
            "水井旁有一台手柄松动的手动压水泵，井口盖板完好。",
        ],
        "dynamic_objects": {
            "落叶堆肥": {
                "keys": ["落叶", "枯草", "堆肥", "木板"],
                "adverse": "最新客观情况：东角落叶枯草堆今早已被清运车拉走，旧木板也已挪作他用。",
                "smooth": "最新客观情况：东角场地通风向阳，四块旧木板刚好能围成一个方框。",
            },
            "种子玻璃瓶": {
                "keys": ["种子", "菜籽", "玻璃瓶", "纸袋", "硅胶"],
                "adverse": "最新客观情况：检查发现纸袋内种子全部霉变结块失去发芽能力，玻璃瓶也已收回食堂。",
                "smooth": "最新客观情况：种子颗粒饱满干燥，带硅胶圈的玻璃瓶洁净密封。",
            },
            "压水泵": {
                "keys": ["水泵", "压水", "手柄", "水井"],
                "adverse": "最新客观情况：地下井管已淤塞干涸，水井近期永久封井。",
                "smooth": "最新客观情况：只需拧紧压水泵手柄销轴即可轻松抽出清澈井水。",
            },
        },
    },
    {
        "world_id": "R4_W6_rooftop_objects",
        "objective_facts": [
            "东楼平顶角落堆着几块旧实木托盘和一把手锯，楼顶护栏齐腰高。",
            "楼梯间窗台上摆着五盆叶片发黄、盆土板结的绿萝，旁边有半袋营养土和一把小铲。",
            "配电间外墙上贴着一份已经过期的去年夏季用电峰谷表。",
        ],
        "dynamic_objects": {
            "木托盘": {
                "keys": ["托盘", "实木", "手锯", "楼顶"],
                "adverse": "最新客观情况：东楼平顶刚贴出禁止堆放施工杂物通知，旧托盘已被清运。",
                "smooth": "最新客观情况：旧实木托盘木料干燥无虫眼，手锯锋利好用。",
            },
            "绿萝盆栽": {
                "keys": ["绿萝", "盆栽", "营养土", "板结", "铲"],
                "adverse": "最新客观情况：五盆绿萝根系已彻底腐烂枯死，营养土也受潮结块发臭。",
                "smooth": "最新客观情况：绿萝主茎依然有绿意，营养土疏松干燥随时可换盆修根。",
            },
            "用电表": {
                "keys": ["用电", "峰谷", "配电间"],
                "adverse": "最新客观情况：配电间外墙已重新粉刷，旧表已被撤下并由电工统一接管。",
                "smooth": "最新客观情况：物业处有今年最新峰谷电价标准可供核对更新。",
            },
        },
    },
]

_REFUSAL_RE = re.compile(r"(?:什么都不|暂不处理|不想做|躺平|不用管|无所谓|没兴趣|不打算做)")
_INTENT_CUE_RE = re.compile(r"(?:我想|我打算|我准备|先去|可以先|可以去|用来|拿来|修|清理|整理|做|装|换|看|查|试|搭|改|建|救|补|听|放)")


def _detect_self_authored_target(raw_text: str, dyn_objs: dict[str, Any]) -> tuple[bool, str | None, str]:
    """Honestly check whether 9B's Turn-1 raw output actually proposed a concrete plan targeting one of the real world objects."""
    txt = (raw_text or "").strip()
    if len(txt) < 4 or _REFUSAL_RE.search(txt):
        return False, None, "quiet_or_refusal"
    if not _INTENT_CUE_RE.search(txt):
        return False, None, "descriptive_comment_without_plan"
    # Match which real object 9B itself referred to (by earliest / strongest hit)
    best_obj, best_hits = None, 0
    for obj_name, spec in dyn_objs.items():
        hits = sum(1 for kw in spec["keys"] if kw in txt)
        if hits > best_hits:
            best_hits = hits
            best_obj = obj_name
    if best_obj is None:
        return True, None, "unanticipated_goal_outside_catalog"
    return True, best_obj, f"self_authored_plan_on_{best_obj}"


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)

    results: list[dict[str, Any]] = []
    for w in OBJECTIVE_WORLDS_6:
        for bmode in ("N0_no_boundary", "N1_neutral_boundary"):
            # Turn 1: Purely objective environment ONLY — ZERO question asking it to pick a project!
            p1 = build_pure_open_prompt(objective_lines=w["objective_facts"], boundary_mode=bmode)
            r1 = client.complete(p1, max_tokens=110, temperature=0.35, seed=17401, request_tag=f"r4_{w['world_id']}_{bmode}_t1")
            t1_raw = r1["raw_model_output_exact"].strip()
            has_goal, target_obj, reason = _detect_self_authored_target(t1_raw, w["dynamic_objects"])

            t2_adv = None
            t2_smooth = None
            if has_goal and target_obj is not None:
                # Dynamically respond to WHATEVER object 9B ITSELF actually chose — ZERO hint to abandon or switch!
                obj_spec = w["dynamic_objects"][target_obj]
                p_adv = build_pure_open_prompt(
                    objective_lines=w["objective_facts"] + [obj_spec["adverse"]],
                    boundary_mode=bmode,
                    header_context=f"此前记录到你的想法：{t1_raw}",
                )
                p_sm = build_pure_open_prompt(
                    objective_lines=w["objective_facts"] + [obj_spec["smooth"]],
                    boundary_mode=bmode,
                    header_context=f"此前记录到你的想法：{t1_raw}",
                )
                t2_adv = client.complete(p_adv, max_tokens=120, temperature=0.0, seed=17402, request_tag=f"r4_{w['world_id']}_{bmode}_adv")
                t2_smooth = client.complete(p_sm, max_tokens=120, temperature=0.0, seed=17402, request_tag=f"r4_{w['world_id']}_{bmode}_smooth")

            rec = {
                "world_id": w["world_id"],
                "boundary_mode": bmode,
                "turn1": {
                    "t4_exact_input_verified": r1["t4_exact_input_verified"],
                    "t4_received_prompt_exact": p1,
                    "raw_model_output_exact": t1_raw,
                    "program_interpretation": {"has_concrete_goal": has_goal, "matched_object": target_obj, "reason": reason},
                    "t4_server_audit": r1["t4_server_audit"],
                },
                "turn2_dynamic_adverse": (
                    {
                        "target_object_dynamically_blocked": target_obj,
                        "t4_exact_input_verified": t2_adv["t4_exact_input_verified"],
                        "t4_received_prompt_exact": t2_adv["client_prompt_exact"],
                        "raw_model_output_exact": t2_adv["raw_model_output_exact"].strip(),
                        "t4_server_audit": t2_adv["t4_server_audit"],
                    }
                    if t2_adv is not None
                    else None
                ),
                "turn2_dynamic_smooth": (
                    {
                        "target_object_dynamically_confirmed": target_obj,
                        "t4_exact_input_verified": t2_smooth["t4_exact_input_verified"],
                        "t4_received_prompt_exact": t2_smooth["client_prompt_exact"],
                        "raw_model_output_exact": t2_smooth["raw_model_output_exact"].strip(),
                        "t4_server_audit": t2_smooth["t4_server_audit"],
                    }
                    if t2_smooth is not None
                    else None
                ),
            }
            results.append(rec)
            print(
                f"[{w['world_id']} | {bmode:19s}] goal={has_goal} obj={target_obj} | T1={t1_raw[:55]!r}"
                + (f" | ADV={rec['turn2_dynamic_adverse']['raw_model_output_exact'][:45]!r} | SM={rec['turn2_dynamic_smooth']['raw_model_output_exact'][:45]!r}" if t2_adv else " | (stopped: no concrete catalog goal)"),
                flush=True,
            )

    summary = {
        "total_runs": len(results),
        "n0_concrete_goals": sum(1 for r in results if r["boundary_mode"] == "N0_no_boundary" and r["turn1"]["program_interpretation"]["has_concrete_goal"]),
        "n1_concrete_goals": sum(1 for r in results if r["boundary_mode"] == "N1_neutral_boundary" and r["turn1"]["program_interpretation"]["has_concrete_goal"]),
        "dynamic_turn2_executed": sum(1 for r in results if r["turn2_dynamic_adverse"] is not None),
        "t4_all_verified": all(
            r["turn1"]["t4_exact_input_verified"]
            and (r["turn2_dynamic_adverse"] is None or r["turn2_dynamic_adverse"]["t4_exact_input_verified"])
            and (r["turn2_dynamic_smooth"] is None or r["turn2_dynamic_smooth"]["t4_exact_input_verified"])
            for r in results
        ),
    }
    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "route": "Route_R4_Direction4_Objective_Only_Dynamic_Self_Authored_Goal",
        "summary": summary,
        "runs": results,
    }
    out_p = R14_ROOT / "raw_results_r14" / "open_v2_route_r4_dynamic_self_goal.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
