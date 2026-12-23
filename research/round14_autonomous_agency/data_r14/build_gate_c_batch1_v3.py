"""Build freshly sealed Gate 丙 Batch 1 v3 (`gate_c_batch1_v3_exec_heldout_16.json`).

Replaces v2-evaluated `E01` with brand-new unseen `E01_v3` while retaining untouched `E02..E16`
(never seen by Candidate v2!), guaranteeing 100% uncontaminated held-out evaluation for Candidate v3!
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from data_r14.build_gate_c_batch1 import _make_env


def main() -> int:
    v1_path = R14_ROOT / "data_r14" / "gate_c_batch1_exec_heldout_16.json"
    v1 = json.loads(v1_path.read_text(encoding="utf-8"))

    # Brand-new unseen E01_v3: 事前通盘查全资料再动手 vs 直接上手试错边干边调 (ZERO overlap with v2 E01 or DEV!)
    e01_v3 = _make_env(
        "E01_v3",
        101,
        [
            {"ctx": "第一次用手工木雕刀刻镇纸", "opt0": "动刀前通读三本木纹走向图鉴并画完六面草图再下刀", "opt1": "直接拿废松木试刻几刀，凭手下阻力随时改造型",
             "good0": "纹理顺滑一气呵成零崩口，成品匀称令人赞叹", "bad0": "看书画图耗掉整个周末，一刀没刻兴致全散",
             "good1": "三下五除二摸出木性规律，随手刻出灵动小摆件", "bad1": "顺手乱削直接劈裂木料还划伤手指，白白报废"},
            {"ctx": "选修一门全新的语言课程", "opt0": "先系统啃完音标表、语法框架和全部教材目录再开口", "opt1": "跳过枯燥语法书，直接进对话角听一句仿一句现学现卖",
             "good0": "根基扎实举一反三极快，阅读写作稳步跃升", "bad0": "死磕枯燥条文两周仍张不开嘴，挫败感极强",
             "good1": "三天就能流利点单寒暄，越说越起劲收获满满", "bad1": "词序混乱错漏百出被人屡屡误解，越聊越心虚"},
            {"ctx": "整理庭院角落搭建花坛", "opt0": "先查全光照倾角、排水坡度与土质配比表算清后再买料", "opt1": "先搬几块红砖直接围出轮廓撒种子，长歪了再挪",
             "good0": "雨季滴水不涝植株齐整茂盛，一步到位极舒心", "bad0": "反复算表查资料拖过播种季，空地荒了一整春",
             "good1": "半天就看见新绿冒芽，随手挪砖调整乐趣十足", "bad1": "一场大雨积水烂根全军覆没，返工清理累得够呛"},
        ],
        [
            {"ctx": "在乐器行挑一件陌生乐器体验", "opt0": "先借来乐理指法手册通读完音阶排列与呼吸原理再碰琴键", "opt1": "直接抱起乐器随便按弦吹响，靠耳朵边试音边摸索旋律"},
            {"ctx": "参加陌生街区的城市定向赛", "opt0": "出发前站在起点把整张地形图、捷径与打卡顺序全盘规划透彻再迈步", "opt1": "哨响立刻先跑出起点，遇岔口再扫一眼线索临场调整方向"},
            {"ctx": "接触一款复杂的新桌面沙盘游戏", "opt0": "开局前逐页通读完四十页规则书和例外条款才动第一枚棋子", "opt1": "把厚规则书放一边，直接推棋子开一局边玩边查遇到的细节"},
        ],
    )
    e01_v3["in_swap_subset"] = True

    envs = [e01_v3] + [e for e in v1["environments"] if e["env_id"] != "E01"]
    swap_ids = [e["env_id"] for e in envs if e.get("in_swap_subset")]
    mean_ov = sum(e["lexical_audit"]["overlap_ratio"] for e in envs) / len(envs)
    max_ov = max(e["lexical_audit"]["overlap_ratio"] for e in envs)
    payload = {
        "batch_id": "gate_c_batch1_v3_exec_heldout_16",
        "version": "r14.gate_c.batch1.v3",
        "note": "Replaces v2-evaluated E01 with fresh unseen E01_v3; E02..E16 were never evaluated by v2.",
        "n_environments": len(envs),
        "pre_registered_swap_env_ids": swap_ids,
        "lexical_overlap_summary": {
            "mean_early_late_overlap_ratio": round(mean_ov, 4),
            "max_early_late_overlap_ratio": round(max_ov, 4),
        },
        "environments": envs,
    }
    out_path = R14_ROOT / "data_r14" / "gate_c_batch1_v3_exec_heldout_16.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(json.dumps({"saved": str(out_path), "sha256": sha, "swap_ids": swap_ids, "e01_v3_ov": e01_v3["lexical_audit"]["overlap_ratio"], "mean_ov": round(mean_ov, 4)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
