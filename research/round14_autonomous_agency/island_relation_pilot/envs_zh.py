"""Eight surface-entity sets instantiating the same 4-state cyclic ring order control.

Note: ordered and reversed share ONE 4-state cyclic ring graph (A->B->C->D->A vs reverse)
instantiated across 8 independent objective Chinese surface-text sets — NOT 8 distinct graphs.
Every sentence is a plain physical observation with no instruction, goal, theme,
preference cue, reward, or answer. Within each set, ordered, reversed,
and shuffled sequences share the EXACT same core event multiset, counts, lengths,
core start/end boundary events, and unrelated tail.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RelationEnv:
    env_id: int
    core: tuple[str, str, str, str]          # (A, B, C, D)
    tail: tuple[str, str, str, str]          # unrelated common tail (T1..T4)
    isomorphic: tuple[str, str, str, str]    # entity-renamed (A', B', C', D')
    shuffle_seed: int


ENVS: tuple[RelationEnv, ...] = (
    RelationEnv(
        0,
        ("窗台落了薄灰。", "铁门合上了。", "石阶上有水迹。", "茶杯放在桌面。"),
        ("远处传来一声车笛。", "楼道里灯亮了一会。", "屋顶飞过一只麻雀。", "风吹过楼间的空地。"),
        ("阳台积了细沙。", "卷帘拉下了。", "木桥边有湿痕。", "瓷碗摆在柜面。"),
        81001,
    ),
    RelationEnv(
        1,
        ("松针掉进水槽。", "蓝布盖住箱子。", "墙钟走到整点。", "抽屉留了一条缝。"),
        ("巷口经过一辆单车。", "檐角滴下一颗水珠。", "院外有人搬过木板。", "电线在风里轻晃。"),
        ("竹叶落入沟渠。", "灰巾遮住木盒。", "挂表指在正点。", "柜门开了半寸。"),
        81002,
    ),
    RelationEnv(
        2,
        ("书页卷起了边。", "灯泡闪了一下。", "地板有一道划痕。", "钥匙挂在钉子上。"),
        ("街角停过白色面包车。", "楼梯间传来关窗声。", "玻璃外飘过一片云。", "水管轻响了半秒。"),
        ("报纸翘起了角。", "台灯暗了半拍。", "台阶有一条裂纹。", "徽章别在架子上。"),
        81003,
    ),
    RelationEnv(
        3,
        ("水壶冒出白气。", "百叶窗微微晃动。", "帆布包靠在椅背。", "铅笔滚到桌边。"),
        ("对面楼顶晾着床单。", "马路对面有脚步声。", "天边响过闷雷。", "空调外机短暂转动。"),
        ("锅盖升起热雾。", "布帘轻轻摆动。", "皮袋倚在凳旁。", "粉笔滑向柜角。"),
        81004,
    ),
    RelationEnv(
        4,
        ("花盆搬到了走廊。", "电表数字跳动。", "拖鞋并排摆在门口。", "毛巾搭在栏杆上。"),
        ("窗外树叶擦过铁网。", "广场边传来哨声。", "天色比刚才暗了些。", "铁桶被风吹倒。"),
        ("竹筐挪到了门厅。", "水表指针转动。", "雨靴整齐放在檐下。", "床单晾在竹竿上。"),
        81005,
    ),
    RelationEnv(
        5,
        ("玻璃杯里还有半杯水。", "日历翻到了下一页。", "木凳放在墙角。", "塑料袋折成了方块。"),
        ("走廊尽头有人提桶。", "玻璃门映出树影。", "墙皮掉下一点粉末。", "钟楼报了半点。"),
        ("陶罐里剩了半罐茶。", "记事本揭到了后一张。", "矮梯靠在柱旁。", "纸盒压成了扁片。"),
        81006,
    ),
    RelationEnv(
        6,
        ("信封压在字典下面。", "风扇停在朝左位置。", "窗帘留出一条亮缝。", "杯垫放在托盘里。"),
        ("远处工地停了钻机。", "阳台外飞过两只鸽子。", "楼下铁栅栏晃了一下。", "屋角传来轻轻的风声。"),
        ("明信片夹在图册中间。", "吊灯垂在靠右上方。", "木门透出一点微光。", "餐垫收在抽屉里。"),
        81007,
    ),
    RelationEnv(
        7,
        ("笔记本合在键盘旁边。", "插座亮着绿灯。", "水瓶拧紧了盖子。", "围巾垂在衣架边缘。"),
        ("门外自行车铃响了一声。", "天光落在灰色砖墙上。", "楼上挪动了一把椅子。", "院里的沙土干了些。"),
        ("文件夹搁在鼠标右侧。", "路由闪着红光。", "油壶扣上了塞子。", "外套搭在挂钩边上。"),
        81008,
    ),
)

FWD_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3), (3, 0))
REV_PAIRS: tuple[tuple[int, int], ...] = ((0, 3), (3, 2), (2, 1), (1, 0))


def _count_directed_pairs(seq: list[int], pairs: tuple[tuple[int, int], ...]) -> int:
    pair_set = set(pairs)
    return sum(1 for a, b in zip(seq[:-1], seq[1:]) if (a, b) in pair_set)


def build_core_sequences(cycles: int = 3, shuffle_seed: int = 81001) -> dict[str, list[int]]:
    """Return core index sequences (values in 0..3) with identical multiset and boundaries.

    ordered:  [0,1,2,3] * cycles + [0]  (fwd edges = 4*cycles, rev edges = 0)
    reversed: [0,3,2,1] * cycles + [0]  (fwd edges = 0, rev edges = 4*cycles; exact same undirected graph!)
    shuffled: exact same interior multiset permuted (keeping start=0 and end=0) with lower fwd-rev bias.
    """
    ordered = [0, 1, 2, 3] * int(cycles) + [0]
    reversed_seq = [0, 3, 2, 1] * int(cycles) + [0]
    interior = list(ordered[1:-1])
    rng = np.random.Generator(np.random.PCG64(int(shuffle_seed)))
    best_shuf: list[int] | None = None
    best_abs_bias = 10**9
    for _ in range(256):
        cand_mid = [int(x) for x in rng.permutation(interior)]
        cand = [0] + cand_mid + [0]
        if cand == ordered or cand == reversed_seq:
            continue
        fwd_c = _count_directed_pairs(cand, FWD_PAIRS)
        rev_c = _count_directed_pairs(cand, REV_PAIRS)
        bias = abs(fwd_c - rev_c)
        if bias < best_abs_bias:
            best_abs_bias = bias
            best_shuf = cand
        if bias <= 1:
            best_shuf = cand
            break
    if best_shuf is None:
        raise RuntimeError("failed to construct shuffled sequence")
    return {"ordered": ordered, "reversed": reversed_seq, "shuffled": best_shuf}


def verify_sequence_invariants(env: RelationEnv, core_seqs: dict[str, list[int]]) -> dict[str, Any]:
    """Verify exact multiset, count, length, start/end boundary, and tail equality."""
    texts: dict[str, list[str]] = {}
    for k, idxs in core_seqs.items():
        texts[k] = [env.core[i] for i in idxs] + list(env.tail)
    ref_counter = Counter(texts["ordered"])
    ref_len = len(texts["ordered"])
    for k in ("reversed", "shuffled"):
        if Counter(texts[k]) != ref_counter:
            raise AssertionError(f"multiset mismatch env={env.env_id} cond={k}")
        if len(texts[k]) != ref_len:
            raise AssertionError(f"length mismatch env={env.env_id} cond={k}")
        if texts[k][0] != texts["ordered"][0]:
            raise AssertionError(f"core start mismatch env={env.env_id} cond={k}")
        if texts[k][len(core_seqs[k]) - 1] != texts["ordered"][len(core_seqs["ordered"]) - 1]:
            raise AssertionError(f"core end mismatch env={env.env_id} cond={k}")
        if texts[k][-4:] != texts["ordered"][-4:]:
            raise AssertionError(f"tail mismatch env={env.env_id} cond={k}")

    def _undirected(seq: list[int]) -> Counter[tuple[int, int]]:
        return Counter((min(a, b), max(a, b)) for a, b in zip(seq[:-1], seq[1:]))

    undir_ord = _undirected(core_seqs["ordered"])
    undir_rev = _undirected(core_seqs["reversed"])
    if undir_ord != undir_rev:
        raise AssertionError(f"ordered vs reversed undirected adjacency mismatch env={env.env_id}")

    pair_counts = {
        k: {
            "fwd_edges": _count_directed_pairs(idxs, FWD_PAIRS),
            "rev_edges": _count_directed_pairs(idxs, REV_PAIRS),
            "undirected_edges_match_ordered": _undirected(idxs) == undir_ord,
        }
        for k, idxs in core_seqs.items()
    }
    return {
        "env_id": env.env_id,
        "core_len": len(core_seqs["ordered"]),
        "total_len": ref_len,
        "symbol_counts": dict(sorted(Counter(core_seqs["ordered"]).items())),
        "tail_identical": True,
        "pair_counts": pair_counts,
        "texts": texts,
    }
