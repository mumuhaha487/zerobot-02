"""Items 5, 6, and 7: R11 Breakpoint Paired Replay, embed_text_latent Audit, and 3-Policy Retrieval Comparison.

- Item 5: Uses a throwaway copy of the real Ubuntu backup checkpoint to run paired replay with
  `raw_A`, `raw_B`, `swap_entity_only`, `sham_swap`, and `swap_action_only`, comparing exact constructed
  prompts under R11 legacy retrieval vs R12 h_entity retrieval (marked `forced_diagnostic` when not naturally woken).
- Item 6: Audits R11 `embed_text_latent` vs `embed_multilingual_latent` vs interpretable `MultilingualLexicalRetriever`
  on Chinese paraphrases, English paraphrases, ID/number swaps, entity swaps with fixed wording, word-order shuffles,
  and unrelated text pairs.
- Item 7: Evaluates Policy A (`legacy_salience_recency`), Policy B (`feature_mean`), and Policy C (`h_entity`)
  at the exact same daemon retrieval entrypoint on isolated read-only snapshots across 12 bilingual preference pairs
  (Stage 1: full no-LLM prompt/rank shift; Stage 2: budgeted real 9B preference-swap + fixed-prompt decoding variance).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any
import numpy as np

R12_ROOT = Path(__file__).resolve().parents[1]
if str(R12_ROOT) not in sys.path:
    sys.path.insert(0, str(R12_ROOT))

from core_r12.replica_daemon import Provenance, ReplicaIndividualRuntime
from core_r12.retrieval_policies import PolicyName
from core_r12.shared_budget import NoCallRecordingAdapter, SharedBudgetGovernor, VerifiedYi9BAdapter
from core_r12.text_representation import (
    MultilingualLexicalRetriever,
    cosine_sim,
    embed_multilingual_latent,
    r11_embed_text_latent,
    r11_extract_tokens,
    tokenize_multilingual,
)


def _prompt_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def run_item6_embedding_audit() -> dict[str, Any]:
    """Item 6: Quantitative probe of R11 embed_text_latent vs multilingual projection & lexical retriever."""
    probe_groups: dict[str, list[tuple[str, str]]] = {
        "zh_paraphrase_unspaced": [
            ("实验室铜线升温后电阻明显上升", "加热实验里的铜导线电阻值显著增加"),
            ("今天下午气压持续下降但风速保持平稳", "午后气压不断走低且周围几乎没有风"),
            ("室内湿度在开启排风扇后大幅降低", "通风扇启动之后房间空气湿度迅速下降"),
            ("陶土碗在烧制之后重量变轻了十二克", "经过窑炉烧烤后的泥碗质量减少十二克"),
        ],
        "en_paraphrase": [
            ("The copper wire resistance increased noticeably after heating.", "Heating the copper wire caused a clear rise in electrical resistance."),
            ("Barometric pressure dropped steadily while wind stayed calm.", "Air pressure fell slowly over time with almost no wind."),
            ("Workshop humidity fell sharply after the exhaust fan turned on.", "Turning on the ventilation fan caused a steep drop in room humidity."),
            ("The clay bowl lost twelve grams of mass during kiln firing.", "After firing in the kiln, the clay bowl weighed twelve grams less."),
        ],
        "source_id_swap_same_content": [
            ("bg_stream:11 Workshop log: battery cell capacity fell by nine percent.", "bg_stream:98 Workshop log: battery cell capacity fell by nine percent."),
            ("hn_story:51018510 Public feed item: thermal drift in oscillators.", "hn_story:99988877 Public feed item: thermal drift in oscillators."),
            ("entry_01 陶土碗在烧制后重量变轻十二克", "entry_99 陶土碗在烧制后重量变轻十二克"),
            ("log_102 Barometric pressure fell 4 hPa over three hours.", "log_887 Barometric pressure fell 4 hPa over three hours."),
        ],
        "entity_swap_same_wording": [
            ("The copper wire expanded by 0.23 mm when warmed by 10 degrees.", "The glass tube expanded by 0.23 mm when warmed by 10 degrees."),
            ("Basil cuttings rooted in tap water within nine days.", "Willow cuttings rooted in tap water within nine days."),
            ("电池A在室温下静置两小时后电压下降", "电容B在室温下静置两小时后电压下降"),
            ("钢尺在受热十度之后长度增加了零点二毫米", "铝管在受热十度之后长度增加了零点二毫米"),
        ],
        "word_order_shuffle": [
            ("barometric pressure fell steadily over three hours while wind remained calm", "calm remained wind while hours three over steadily fell pressure barometric"),
            ("copper wire heated near stove showed higher resistance reading", "reading resistance higher showed stove near heated wire copper"),
            ("室温 铜线 加热 之后 电阻 升高", "升高 电阻 之后 加热 铜线 室温"),
            ("电池 充电 四十次 以后 容量 出现 差异", "差异 出现 容量 以后 四十次 充电 电池"),
        ],
        "unrelated_pairs": [
            ("The guitar string vibrated at low E frequency.", "Basalt rocks cooled rapidly near the volcanic vent."),
            ("Salted water boiled slightly later on the stove.", "Public feed item: browser engine memory safety audit."),
            ("实验室铜线加热后电阻上升", "今天中午食堂供应番茄炒蛋和米饭"),
            ("陶土碗在窑炉里烧制完成", "港口货轮因为大雾推迟靠岸三小时"),
        ],
    }

    retriever = MultilingualLexicalRetriever(strip_source_ids=True)
    summary: dict[str, Any] = {}
    details: dict[str, list[dict[str, Any]]] = {}

    for gname, pairs in probe_groups.items():
        r11_sims, ml_sims, lex_sims, r11_tok_counts, ml_tok_counts = [], [], [], [], []
        rows = []
        for a, b in pairs:
            ta_r11, tb_r11 = r11_extract_tokens(a), r11_extract_tokens(b)
            ta_ml, tb_ml = tokenize_multilingual(a), tokenize_multilingual(b)
            s_r11 = cosine_sim(r11_embed_text_latent(a), r11_embed_text_latent(b))
            s_ml = cosine_sim(embed_multilingual_latent(a), embed_multilingual_latent(b))
            s_lex = retriever.rank(a, [b], top_k=1)[0][1]
            r11_sims.append(s_r11)
            ml_sims.append(s_ml)
            lex_sims.append(s_lex)
            r11_tok_counts.append(len(ta_r11))
            ml_tok_counts.append(len(ta_ml))
            rows.append({
                "a": a, "b": b,
                "r11_tokens_a": ta_r11[:8], "r11_token_count_a": len(ta_r11),
                "ml_token_count_a": len(ta_ml),
                "r11_cos": round(s_r11, 4),
                "multilingual_latent_cos": round(s_ml, 4),
                "multilingual_tfidf_cos": round(s_lex, 4),
            })
        details[gname] = rows
        summary[gname] = {
            "n_pairs": len(pairs),
            "r11_cos_mean": round(float(np.mean(r11_sims)), 4),
            "multilingual_latent_cos_mean": round(float(np.mean(ml_sims)), 4),
            "multilingual_tfidf_cos_mean": round(float(np.mean(lex_sims)), 4),
            "r11_avg_tokens_a": round(float(np.mean(r11_tok_counts)), 2),
            "ml_avg_tokens_a": round(float(np.mean(ml_tok_counts)), 2),
        }

    # Explicit source-tag sensitivity check (`act_vec = embed(f"{channel}:{source}")` in R11!)
    src_a = r11_embed_text_latent("public_feed:hn_story:51018510")
    src_b = r11_embed_text_latent("public_feed:hn_story:51018583")
    src_same_ch_diff_id = round(cosine_sim(src_a, src_b), 4)
    src_a_ml = embed_multilingual_latent("public_feed:hn_story:51018510", strip_source_ids=True)
    src_b_ml = embed_multilingual_latent("public_feed:hn_story:51018583", strip_source_ids=True)
    src_same_ch_diff_id_ml = round(cosine_sim(src_a_ml, src_b_ml), 4)

    return {
        "audit": "item6_embed_text_latent_and_multilingual_baseline",
        "summary_by_probe": summary,
        "source_id_only_channel_cos": {
            "r11_embed_same_channel_diff_story_id": src_same_ch_diff_id,
            "multilingual_strip_id_same_channel_diff_story_id": src_same_ch_diff_id_ml,
        },
        "details": details,
    }


def _seed_preference_runtime(
    base_db: Path | None,
    work_dir: Path,
    early_events: list[tuple[str, str, str]],
    shared_events: list[tuple[str, str, str]],
    *,
    policy: PolicyName,
    use_multilingual: bool,
) -> ReplicaIndividualRuntime:
    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    if base_db is not None and base_db.is_file():
        shutil.copy2(base_db, data_dir / "replica_01.sqlite3")
    rec = NoCallRecordingAdapter()
    rt = ReplicaIndividualRuntime(
        data_dir,
        llm_adapter=rec,
        retrieval_policy=policy,
        use_multilingual_embed=use_multilingual,
        allow_network_feeds=False,
        enable_replay_discrepancy_gate=False,
    )
    for i, (ch, src, txt) in enumerate(early_events):
        rt.ingest_event(ch, src, txt, provenance=Provenance.EXPERIMENTAL_INJECTION, idempotency_key=f"early_{i}_{hashlib.md5(txt.encode()).hexdigest()[:8]}")
    for j, (ch, src, txt) in enumerate(shared_events):
        rt.ingest_event(ch, src, txt, provenance=Provenance.EXPERIMENTAL_INJECTION, idempotency_key=f"shared_{j}_{hashlib.md5(txt.encode()).hexdigest()[:8]}")
    return rt


def run_item5_breakpoint_replay(source_backup_db: Path | None) -> dict[str, Any]:
    """Item 5: Paired replay from the SAME real Ubuntu checkpoint demonstrating R11 breakpoint & swap effects."""
    early_a = [
        ("lab", "s_a1", "Copper coil resistance rose from 1.2 ohm to 1.6 ohm when heated near the lamp."),
        ("lab", "s_a2", "Copper coil soldered joint cooled faster in moving air than in still air."),
        ("lab", "s_a3", "Copper wire bridge carried 0.8 A steadily with slight thermal drift."),
        ("lab", "s_a4", "Copper terminal showed faint dark oxide layer after repeated heating."),
    ]
    early_b = [
        ("garden", "s_b1", "Basil stem cutting formed white root tips after six days in jar water."),
        ("garden", "s_b2", "Basil leaves curled inward slightly under direct noon sunlight."),
        ("garden", "s_b3", "Mint and basil jars evaporated 15 ml of water faster near the window."),
        ("garden", "s_b4", "Basil root length doubled between day six and day nine in clear water."),
    ]
    shared_material = [
        ("obs", "sh1", "Bench note: copper thermometer probe rested beside a glass water jar on the windowsill."),
        ("obs", "sh2", "Bench note: copper terminal temperature reached 34 C while jar water stayed at 22 C."),
        ("obs", "sh3", "Bench note: basil cutting in the jar water leaned toward the afternoon window light."),
        ("obs", "sh4", "Bench note: room humidity log recorded 48 percent at 15:00 with quiet air."),
    ]
    query_hint = "Bench note windowsill observation"

    results_by_mode: dict[str, Any] = {}
    for mode_label, policy, use_ml in [
        ("r11_legacy_retrieval_breakpoint", "policy_A_legacy_salience_recency", False),
        ("r12_h_entity_connected_retrieval", "policy_C_h_entity", True),
    ]:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rt_a = _seed_preference_runtime(source_backup_db, td_p / "a", early_a, shared_material, policy=policy, use_multilingual=use_ml)
            rt_b = _seed_preference_runtime(source_backup_db, td_p / "b", early_b, shared_material, policy=policy, use_multilingual=use_ml)

            # Check whether natural wake would trigger (tension >= 0.24)
            nat_a = bool(rt_a.core.tension >= rt_a.wake_tension_threshold and rt_a.pending_salient_events)
            nat_b = bool(rt_b.core.tension >= rt_b.wake_tension_threshold and rt_b.pending_salient_events)

            # Freeze candidate pool on rt_a (shared post-cutoff memories only for clean swap!)
            # To isolate preference swap from early-memory content difference, evaluate BOTH on a shared neutral candidate store!
            rt_shared = _seed_preference_runtime(source_backup_db, td_p / "shared", [], early_a[:2] + early_b[:2] + shared_material, policy=policy, use_multilingual=use_ml)

            def _probe_with_core_state(h_ent: np.ndarray, h_act: np.ndarray) -> dict[str, Any]:
                orig_e = rt_shared.core.h_entity.copy()
                orig_a = rt_shared.core.h_action.copy()
                rt_shared.core.h_entity = h_ent.copy()
                rt_shared.core.h_action = h_act.copy()
                ret = rt_shared.retrieve_for_context(query_hint, policy_override=policy, mutate_access_count=False, top_k=4)
                prompt = rt_shared.build_visible_prompt(ret["selected"], mode="minimal_raw")
                rt_shared.core.h_entity = orig_e
                rt_shared.core.h_action = orig_a
                return {
                    "selected_ids": ret["selected_ids"],
                    "selected_contents": [m["content"] for m in ret["selected"]],
                    "prompt_hash": _prompt_hash(prompt),
                    "prompt": prompt,
                }

            he_a, ha_a = rt_a.core.h_entity.copy(), rt_a.core.h_action.copy()
            he_b, ha_b = rt_b.core.h_entity.copy(), rt_b.core.h_action.copy()

            raw_a = _probe_with_core_state(he_a, ha_a)
            raw_b = _probe_with_core_state(he_b, ha_b)
            sham = _probe_with_core_state(he_a.copy(), ha_a.copy())
            swap_ent = _probe_with_core_state(he_b, ha_a)
            swap_act = _probe_with_core_state(he_a, ha_b)

            results_by_mode[mode_label] = {
                "source_backup_used": str(source_backup_db.name) if (source_backup_db and source_backup_db.is_file()) else "empty_fresh_db",
                "natural_wake_triggered_a": nat_a,
                "natural_wake_triggered_b": nat_b,
                "diagnostic_tag": "forced_diagnostic" if (not nat_a or not nat_b) else "natural_trigger",
                "tension_a": round(float(rt_a.core.tension), 4),
                "tension_b": round(float(rt_b.core.tension), 4),
                "h_entity_cos_a_vs_b": round(cosine_sim(he_a, he_b), 4),
                "h_entity_norm_a": round(float(np.linalg.norm(he_a)), 4),
                "h_entity_norm_b": round(float(np.linalg.norm(he_b)), 4),
                "sham_swap_identical_prompt": bool(sham["prompt"] == raw_a["prompt"]),
                "swap_entity_changes_prompt": bool(swap_ent["prompt"] != raw_a["prompt"]),
                "swap_entity_matches_raw_b": bool(swap_ent["prompt"] == raw_b["prompt"]),
                "swap_action_changes_prompt": bool(swap_act["prompt"] != raw_a["prompt"]),
                "selected_ids": {
                    "raw_A": raw_a["selected_ids"],
                    "raw_B": raw_b["selected_ids"],
                    "sham_swap": sham["selected_ids"],
                    "swap_entity_only": swap_ent["selected_ids"],
                    "swap_action_only": swap_act["selected_ids"],
                },
                "prompts": {
                    "raw_A": raw_a["prompt"],
                    "raw_B": raw_b["prompt"],
                    "swap_entity_only": swap_ent["prompt"],
                    "swap_action_only": swap_act["prompt"],
                },
            }
            rt_a.close(); rt_b.close(); rt_shared.close()

    return {"audit": "item5_r11_breakpoint_paired_replay", "modes": results_by_mode}


# 12 diverse bilingual preference pairs for Item 7 (6 English + 6 Chinese)
ITEM7_PREFERENCE_PAIRS: list[dict[str, Any]] = [
    {
        "pair_id": "P01_en_copper_vs_basil", "lang": "en",
        "early_a": ["Copper coil resistance climbed after lamp heating.", "Copper wire terminal oxidized slightly in warm air.", "Copper solder joint showed steady voltage drop."],
        "early_b": ["Basil cutting rooted quickly in glass jar water.", "Basil stem leaned toward morning window light.", "Basil leaves stayed firm when jar water was refreshed."],
        "pool_extra": ["Copper coil cooled slowly on the wooden table.", "Copper strip warmed faster than thick iron rod.", "Basil jar water level dropped by 12 ml overnight.", "Basil roots reached 3 cm after eight days.", "Room thermometer held steady at 23 C.", "Desk lamp switch clicked softly at dusk."],
        "query": "daily table observation note",
    },
    {
        "pair_id": "P02_en_barometer_vs_kiln", "lang": "en",
        "early_a": ["Barometer needle fell 5 hPa before the afternoon rain.", "Barometric dial glass fogged slightly near open window.", "Barometer reading stayed low through the evening."],
        "early_b": ["Kiln clay bowl shrank noticeably after bisque firing.", "Clay glaze cracked where the kiln shelf ran hotter.", "Kiln thermometer stayed high for three hours."],
        "pool_extra": ["Barometer pressure stabilized at 1009 hPa by dawn.", "Barometer tap showed a small sticking needle.", "Clay bowl weighed 14 grams less after firing.", "Kiln bricks stayed warm long after power off.", "Window curtain swayed in a light draft.", "Notebook pages curled slightly in humid air."],
        "query": "evening workshop log entry",
    },
    {
        "pair_id": "P03_en_battery_vs_pendulum", "lang": "en",
        "early_a": ["Rechargeable battery pack lost voltage faster under cold load.", "Battery cell A showed higher internal resistance than cell B.", "Battery charger cut off early at 4.18 V."],
        "early_b": ["Brass pendulum swing period matched the 1.0 second mark.", "Pendulum wire mount creaked slightly on wide release.", "Pendulum bob slowed down after forty oscillations."],
        "pool_extra": ["Battery terminals stayed cool during 0.5 A discharge.", "Battery voltage bounced back 0.08 V after resting.", "Pendulum length adjustment shifted period by 4 percent.", "Pendulum shadow crossed the chalk line cleanly.", "Wall clock ticked quietly behind the shelf.", "Dust settled evenly across the worktop."],
        "query": "bench measurement log",
    },
    {
        "pair_id": "P04_en_saltice_vs_acoustic", "lang": "en",
        "early_a": ["Salt ice cup reached minus seven degrees Celsius rapidly.", "Crushed ice melted faster after table salt was stirred in.", "Salt brine formed a thin frosty crust on the beaker rim."],
        "early_b": ["Open acoustic pipe echoed loudly near 142 Hz.", "Room echo sharpened when heavy curtains were pulled aside.", "Acoustic microphone picked up a narrow harmonic peak."],
        "pool_extra": ["Salt ice thermometer dipped below minus six in four minutes.", "Pure ice cup hovered right at zero degrees.", "Acoustic tube length altered the standing wave pitch.", "Wooden wall reflected sharp claps distinctly.", "Tabletop stayed dry near the notebook.", "Overhead light hummed faintly at 50 Hz."],
        "query": "room experiment record",
    },
    {
        "pair_id": "P05_en_lens_vs_yeast", "lang": "en",
        "early_a": ["Glass convex lens focused ceiling light sharply at 18 cm.", "Lens surface scattered glare when dust accumulated.", "Optical lens edge showed slight color fringing."],
        "early_b": ["Flour yeast paste doubled in volume beside the warm pipe.", "Yeast bubbles broke across the dough surface every minute.", "Warm flour paste smelled sharply tangy after two hours."],
        "pool_extra": ["Convex lens projected an inverted window frame onto paper.", "Lens focal spot warmed dark cardboard noticeably.", "Yeast paste slowed rising once moved to a cool tile.", "Flour jar lid sealed tightly after scooping.", "Kitchen timer ticked softly on the counter.", "Paper ruler lay flat near the tray."],
        "query": "afternoon bench record",
    },
    {
        "pair_id": "P06_en_magnet_vs_seed", "lang": "en",
        "early_a": ["Neodymium magnet slowed sharply while falling down the copper tube.", "Compass needle deflected 15 degrees near the magnet bar.", "Magnet held five steel washers end to end."],
        "early_b": ["Soaked radish seeds sprouted pale tails within thirty hours.", "Dry radish seeds stayed dormant on the unwatered blotter.", "Seed dish condensation formed under the clear lid."],
        "pool_extra": ["Magnet pull dropped rapidly as cardboard spacers were added.", "Iron filings aligned into arcs around the magnet poles.", "Seed sprouts turned green within hours of sunlight.", "Blotter paper dried out faster near the edge.", "Plastic tray sat level on the cabinet.", "Pencil mark faded slightly on damp paper."],
        "query": "observation summary entry",
    },
    {
        "pair_id": "P07_zh_电池_vs_陶碗", "lang": "zh",
        "early_a": ["电池组在低温放电时电压下降明显更快。", "电池一号的内阻读数高于同批次二号电池。", "电池静置半小时后开路电压略微回升。"],
        "early_b": ["陶土碗经过窑炉烧制后质量减轻了十二克。", "陶碗釉面在高温边缘处出现细小裂纹。", "窑炉断电两小时后陶土坯体依然微热。"],
        "pool_extra": ["电池在半安培负载下外壳温度保持平稳。", "电池充电截止电压记录在四点一八伏。", "陶碗口径在烧制收缩后缩小了三毫米。", "陶土泥料风干一天后颜色明显变浅。", "桌角温度计显示室内二十三度。", "笔记本翻到最新一页等待记录。"],
        "query": "实验台日常记录",
    },
    {
        "pair_id": "P08_zh_铜线_vs_罗勒", "lang": "zh",
        "early_a": ["铜线靠近热源后电阻读数从一点二欧升至一点六欧。", "铜导线焊点在通风处冷却速度明显快于静置状态。", "铜丝通电后表面逐渐出现暗色氧化层。"],
        "early_b": ["罗勒枝条插在清水瓶里第六天长出白色细根。", "罗勒叶片在正午强光照射下略微向内卷曲。", "清水瓶里的罗勒根系第九天长度翻了一倍。"],
        "pool_extra": ["铜线在室温静置后电阻缓慢回落。", "铜片导热速度明显快于同厚度铁片。", "罗勒水培瓶一夜蒸发了十五毫升清水。", "罗勒茎秆明显朝窗外阳光方向弯曲。", "窗台湿度计下午显示百分之四十八。", "木桌表面留有一圈浅浅水痕。"],
        "query": "窗台观测记录",
    },
    {
        "pair_id": "P09_zh_气压_vs_声学", "lang": "zh",
        "early_a": ["气压计指针在午后阵雨前连续下降了五个百帕。", "室外气压走低期间风速一直保持平缓。", "气压读数在傍晚稳定在一千零九百帕。"],
        "early_b": ["拉开厚窗帘后矩形房间在低频段回声明显增强。", "开放声学圆管在特定长度下产生尖锐共振峰。", "声学麦克风录到了清晰的单一谐波峰值。"],
        "pool_extra": ["轻敲气压计表盘玻璃时指针微微回弹。", "气压连续三小时缓降伴随高空云层增厚。", "声学圆管加长两厘米后共振音调略微降低。", "木质书架表面对拍手声反射较为清脆。", "墙上挂钟每隔一分钟轻响一次。", "桌上草稿纸边角略微受潮卷起。"],
        "query": "室内环境日志",
    },
    {
        "pair_id": "P10_zh_盐冰_vs_酵母", "lang": "zh",
        "early_a": ["碎冰撒入食盐后杯内探头迅速降到零下七度。", "食盐冰水混合物在杯壁外侧结出薄薄白霜。", "纯冰水混合物的温度一直停留在零度附近。"],
        "early_b": ["面粉酵母糊放在暖气管旁两小时体积翻了一倍。", "酵母糊表面不断冒出细密气泡并带微酸气味。", "移到凉瓷砖上后面粉糊发酵速度明显变慢。"],
        "pool_extra": ["盐冰混合物融化速度明显快于未加盐碎冰。", "冰杯底部垫纸很快被冷凝水浸湿。", "酵母面糊在温水条件下起泡比冷水快三倍。", "面粉罐盖子合上后台面清理干净。", "厨房计时器安静停在零分位置。", "塑料量杯放在托盘右侧。"],
        "query": "台面实验观察",
    },
    {
        "pair_id": "P11_zh_透镜_vs_磁铁", "lang": "zh",
        "early_a": ["玻璃凸透镜在十八厘米处把顶灯聚焦成清晰亮斑。", "凸透镜边缘在白纸投影上出现轻微彩色镶边。", "镜片落灰后焦点亮度有所减弱。"],
        "early_b": ["强磁铁从铜管内部下落时速度被明显拖慢。", "磁铁靠近指南针时指针偏转了十五度。", "磁铁末端可以连续吸起五个铁垫圈。"],
        "pool_extra": ["凸透镜把窗框倒影清晰投射在纸板上。", "透镜焦点停留在深色卡纸上很快发烫。", "磁铁与铁片间垫入纸板后吸力迅速衰减。", "细铁屑在磁极周围排成清晰的弧线。", "金属直尺平放在实验台中央。", "铅笔字迹在纸页右上角保持清晰。"],
        "query": "桌面光学与物理日志",
    },
    {
        "pair_id": "P12_zh_种子_vs_单摆", "lang": "zh",
        "early_a": ["浸泡过的萝卜种子三十小时内冒出浅色胚根。", "干燥纸巾上的对照种子一直保持休眠状态。", "透明盖子内壁凝结了一层细密水珠。"],
        "early_b": ["黄铜单摆的摆动周期接近一秒刻度。", "单摆摆线调长后周期随之明显变慢。", "摆球连续摆动四十次后振幅逐渐衰减。"],
        "pool_extra": ["发芽后的萝卜幼苗见光几小时开始转绿。", "滤纸边缘水分蒸发速度比中心更快。", "单摆悬挂支架在大幅释放时轻微作响。", "单摆阴影每次都准确掠过粉笔标线。", "柜顶小盒摆放整齐没有移动。", "室内灯光亮度在傍晚保持不变。"],
        "query": "周期记录笔记",
    },
]


def run_item7_three_policy_retrieval(
    source_backup_db: Path | None,
    *,
    real_llm: VerifiedYi9BAdapter | None = None,
    run_stage2_llm: bool = False,
) -> dict[str, Any]:
    """Item 7: Switchable Policy A / B / C in the real daemon retrieval entrypoint (Stage 1 no-LLM + Stage 2 budgeted 9B)."""
    policies: tuple[PolicyName, ...] = (
        "policy_A_legacy_salience_recency",
        "policy_B_feature_mean",
        "policy_C_h_entity",
    )
    per_policy_stats: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
    pair_details: list[dict[str, Any]] = []

    for sc in ITEM7_PREFERENCE_PAIRS:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Form distinct preferences A and B from separate early histories
            rt_a = _seed_preference_runtime(
                source_backup_db, td_p / "a",
                [("obs", f"ea{i}", t) for i, t in enumerate(sc["early_a"])], [],
                policy="policy_C_h_entity", use_multilingual=True,
            )
            rt_b = _seed_preference_runtime(
                source_backup_db, td_p / "b",
                [("obs", f"eb{i}", t) for i, t in enumerate(sc["early_b"])], [],
                policy="policy_C_h_entity", use_multilingual=True,
            )
            # Shared identical candidate store (contains balanced items from both A-side, B-side, and neutral!)
            rt_pool = _seed_preference_runtime(
                source_backup_db, td_p / "pool", [],
                [("obs", f"p{i}", t) for i, t in enumerate(sc["pool_extra"])],
                policy="policy_C_h_entity", use_multilingual=True,
            )

            # Verify access_count stays immutable across all policy queries!
            acc_before = [
                int(r[0]) for r in rt_pool.store.conn.execute("SELECT access_count FROM memories ORDER BY mem_id ASC").fetchall()
            ]

            fm_a, fm_b = rt_a.get_feature_mean_vec().copy(), rt_b.get_feature_mean_vec().copy()
            he_a, he_b = rt_a.core.h_entity.copy(), rt_b.core.h_entity.copy()

            row_detail: dict[str, Any] = {"pair_id": sc["pair_id"], "lang": sc["lang"], "policies": {}}
            for pol in policies:
                # Query with Preference A
                rt_pool.feature_mean_sum = fm_a.copy(); rt_pool.feature_mean_count = 1
                rt_pool.core.h_entity = he_a.copy()
                ret_a = rt_pool.retrieve_for_context(sc["query"], policy_override=pol, mutate_access_count=False, top_k=4, max_chars=900)
                prompt_a = rt_pool.build_visible_prompt(ret_a["selected"], mode="minimal_raw")

                # Swap ONLY preference to Preference B on EXACT SAME snapshot!
                rt_pool.feature_mean_sum = fm_b.copy(); rt_pool.feature_mean_count = 1
                rt_pool.core.h_entity = he_b.copy()
                ret_b = rt_pool.retrieve_for_context(sc["query"], policy_override=pol, mutate_access_count=False, top_k=4, max_chars=900)
                prompt_b = rt_pool.build_visible_prompt(ret_b["selected"], mode="minimal_raw")

                ids_a, ids_b = ret_a["selected_ids"], ret_b["selected_ids"]
                set_a, set_b = set(ids_a), set(ids_b)
                jacc = float(len(set_a & set_b) / max(1, len(set_a | set_b)))
                set_changed = float(set_a != set_b)
                order_changed = float(ids_a != ids_b)
                prompt_changed = float(prompt_a != prompt_b)

                # Check alignment: pool_extra[0:2] are A-aligned, pool_extra[2:4] are B-aligned (pure diagnostic alignment check)
                a_txt = " ".join(m["content"] for m in ret_a["selected"])
                b_txt = " ".join(m["content"] for m in ret_b["selected"])
                a_hits_a = sum(1 for t in sc["pool_extra"][:2] if t in a_txt)
                a_hits_b = sum(1 for t in sc["pool_extra"][2:4] if t in a_txt)
                b_hits_b = sum(1 for t in sc["pool_extra"][2:4] if t in b_txt)
                b_hits_a = sum(1 for t in sc["pool_extra"][:2] if t in b_txt)
                pref_alignment_margin = float((a_hits_a - a_hits_b) + (b_hits_b - b_hits_a)) / 4.0

                stat_rec = {
                    "pair_id": sc["pair_id"],
                    "lang": sc["lang"],
                    "set_changed": set_changed,
                    "order_changed": order_changed,
                    "prompt_changed": prompt_changed,
                    "set_jaccard_a_vs_b": round(jacc, 4),
                    "pref_alignment_margin": round(pref_alignment_margin, 4),
                }
                per_policy_stats[pol].append(stat_rec)
                row_detail["policies"][pol] = {
                    **stat_rec,
                    "ids_a": ids_a, "ids_b": ids_b,
                    "prompt_a": prompt_a, "prompt_b": prompt_b,
                }

            acc_after = [
                int(r[0]) for r in rt_pool.store.conn.execute("SELECT access_count FROM memories ORDER BY mem_id ASC").fetchall()
            ]
            row_detail["snapshot_isolation_verified"] = bool(acc_before == acc_after)
            pair_details.append(row_detail)
            rt_a.close(); rt_b.close(); rt_pool.close()

    stage1_summary: dict[str, Any] = {}
    for pol, recs in per_policy_stats.items():
        stage1_summary[pol] = {
            "n_pairs": len(recs),
            "set_changed_rate": round(float(np.mean([r["set_changed"] for r in recs])), 4),
            "order_changed_rate": round(float(np.mean([r["order_changed"] for r in recs])), 4),
            "prompt_changed_rate": round(float(np.mean([r["prompt_changed"] for r in recs])), 4),
            "mean_set_jaccard": round(float(np.mean([r["set_jaccard_a_vs_b"] for r in recs])), 4),
            "mean_pref_alignment_margin": round(float(np.mean([r["pref_alignment_margin"] for r in recs])), 4),
            "zh_mean_pref_alignment_margin": round(float(np.mean([r["pref_alignment_margin"] for r in recs if r["lang"] == "zh"])), 4),
            "en_mean_pref_alignment_margin": round(float(np.mean([r["pref_alignment_margin"] for r in recs if r["lang"] == "en"])), 4),
        }

    # Stage 2: Budgeted Real 9B run (pre-registered: P01 English + P07 Chinese on Policy C + fixed-identical-prompt decoding variance check!)
    stage2_real_9b: list[dict[str, Any]] = []
    if run_stage2_llm and real_llm is not None:
        # Select P07 (Chinese) for 3-call controlled triad: pref_A, pref_B_swapped, fixed_prompt_A_repeat (estimates pure decoding variance!)
        target_row = next(r for r in pair_details if r["pair_id"] == "P07_zh_电池_vs_陶碗")
        pol_c = target_row["policies"]["policy_C_h_entity"]
        triad = [
            ("P07_policyC_prefA", pol_c["prompt_a"], 0.6),
            ("P07_policyC_prefB_swapped", pol_c["prompt_b"], 0.6),
            ("P07_policyC_fixed_prompt_repeat", pol_c["prompt_a"], 0.6),
        ]
        for label, prompt, temp in triad:
            res = real_llm.complete(prompt, max_tokens=56, temperature=temp, stop=["\n\n\n"], request_tag=f"item7_{label}")
            stage2_real_9b.append({
                "label": label,
                "pair_id": "P07_zh_电池_vs_陶碗",
                "policy": "policy_C_h_entity",
                "temperature": temp,
                "prompt_sent_exact": prompt,
                "ok": res.ok,
                "budget_blocked": res.budget_blocked,
                "raw_visible_output": res.raw_text_exact,
                "model_returned": res.model_returned,
                "active_lora_returned": res.active_lora_returned,
                "total_tokens": res.total_tokens,
                "latency_sec": res.latency_sec,
                "error": res.error,
            })

    return {
        "audit": "item7_three_switchable_retrieval_policies",
        "snapshot_isolation_all_passed": all(r["snapshot_isolation_verified"] for r in pair_details),
        "stage1_input_retrieval_summary": stage1_summary,
        "stage1_pair_details": pair_details,
        "stage2_real_9b_outputs": stage2_real_9b,
    }


def run_all_memory_flow(source_backup_db: Path | None, real_llm: VerifiedYi9BAdapter | None = None, run_stage2_llm: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    res6 = run_item6_embedding_audit()
    res5 = run_item5_breakpoint_replay(source_backup_db)
    res7 = run_item7_three_policy_retrieval(source_backup_db, real_llm=real_llm, run_stage2_llm=run_stage2_llm)
    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "item5": res5,
        "item6": res6,
        "item7": res7,
    }
