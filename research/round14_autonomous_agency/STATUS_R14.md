# ZeroBot-02 第十四轮（Round 14）阶段状态与交接报告 — 当前状态：**未完成（待独立审核 + 门乙/门丁闭环）**

- **更新时间（UTC）**：`2026-12-23T18:50Z`
- **工作分支**：`round13-experience-choice`
- **冻结候选代码提交 SHA（Candidate v3 算法冻结基准）**：`136787fd77fe94ea501ffd4befe6f57cf8b7f187`
- **被测真实模型与适配器**：`01-ai/Yi-1.5-9B`（NF4 4-bit + `active_lora=v18`，`adapter_slot=soul`，原始 `/v1/completions`）
- **总体判定**：**未完成**（不发出完成标记；严格遵守甲/乙/丙/丁同版本全过且独立审核通过方才收工的唯一口径）

---

## 一、四道唯一验收门现状（全部基于同一冻结版本 `136787f`）

| 验收门 | 验收要求概要 | 冻结版 Candidate v3 (`136787f`) 实测结果 | 达标状态 |
|---|---|---|---|
| **门甲**（自然个体 L1→L2→L3） | Ubuntu 常驻实例冻结后自然产出新猜想 → 经无关事件与竞争项 → 零提醒/零回填重访并做真实有限资源取舍 | Live `ZeroBot-Individual-01-R14`（`18705`, `v3`, 存活 3.63h / 645 ticks / 96 真实中文事件）于冻结后（`tick > 310`）自然跑通 `tick 342 -> 355 -> 366`：`tick 342` 无提示提出技嘉过热跨案例病因猜想 → `tick 355` 无关上海气象进入 → `tick 366` 静默期非定时 `dveg4_internal_competition` 唤醒，`leak_audit.clean=true`、`unique_ngram_overlap=0.0`，主动花费唯一查询配额调取技嘉归档并放弃上海气象（完整回执见 `raw_results_r14/gate_a_live_post_v3_chain.json`）。<br>**缺口/风险**：① 该事件在门乙 7-fork 追责中未通过；② Ubuntu 宿主机 `/dev/sda2` 在 `16:52 UTC` 进入内核 `emergency_ro` 应急只读导致 `18705` 暂停写盘，需宿主机磁盘恢复后继续。 | **部分成立（未过门乙追责、未审核）** |
| **门乙**（7 同源分叉因果追溯） | 门甲事件 + 2 条陌生情境 × 7 同源分叉 × 3 采样计划 + 阳性回填对照；正向 4 分叉各 `>=2/3`、负向 3 分叉各 `<=1/3`、零泄露且阳性对照 100% 被捕 | **未过线 (`0/3`)**。<br>1. 全新 3 情境（`exp_04_gate_b_v3_seven_forks_real9b.json`）：`GBV3_E1_bridge_vibration` 正向 4/4 全达标（`retain=3, paraphrase=2, noop=2, restore=3`），负向 2/3 达标（`unrelated=1, same_kw_diff=1`，`remove_unique_effect=2` 差 1 样本），泄露审计 100% 干净且阳性对照 3/3 全部捕获；`E2/E3` 因短代词（“这数据/这说明什么”）在竞争对象到达后跨时段脱锚导致未过线。<br>2. 门甲现场锚定版（`exp_04_gate_b_v3_with_live_gate_a.json`）：`0/3` 未过线，阳性泄露对照 3/3 全部捕获。 | **未通过 (`0/3`)** |
| **门丙**（跨未见中文对象偏好迁移） | 2 批互不重叠 16 环境（执行端 Batch 1 + 审核端保密 Batch 2），每批盲配 `>=12/16` 且比最佳简单基线高 `>=2`，8 组交换 `>=6/8`、假交换 `<=2/8` | **Batch 1 全门槛一次通过！**（`gate_c_batch1_v3_results.json`，输入 SHA-256 `0603ea7380c06a8742f8b11ac5904511ad3549e416d3333f8b40c53c6eaa742c`）：<br>- 候选模型（`UnifiedR14_DVEG_VOI`）：**`14 / 16`（87.5%）**<br>- 4 个同资源基线：`B3_lexical_bigram_overlap = 11/16`，`B1_recency_only = 10/16`，`B2_frequency_feature_mean = 9/16`，`B4_no_pref_update_9b = 0/16`<br>- 相对最佳基线领先：**`+3`**（门槛 `>= +2`）<br>- 仅交换偏好状态：**`7 / 8`（87.5%）**（门槛 `>= 6/8`；在 7 组初始有差异的环境中 `7/7 = 100%` 跟随翻转）<br>- 同体假交换：**`0 / 8`（0.0%）**（门槛 `<= 2/8`）<br>**缺口**：Batch 2 须由独立审核端保密构造并在同版本上盲测。 | **Batch 1 达标；Batch 2 待独立审核端盲测** |
| **门丁**（更高层自主决定 3 路线） | 3 路线均须有区分力实测；至少 1 条在 2 陌生情境重复成立，且至少 1 条与门甲同一自然个体 | `exp_05_gate_d_three_routes_real9b.json`：<br>- **路线 丁-①（能力边界→真实本地只读代理回执→2×2 质量×权威验收）**：**`2 / 2` 未见情境全部 4/4 通过（`8/8` 正交臂 + `2/2` 真实 `GroundedLocalReadOnlyAgentR14` 算术/检索回执）！**<br>- **路线 丁-②（独立立场与证据修正，零 `should_flip`）**：**`1 / 2` 情境 4/4 通过（`D2_C2_commute_route`）**，`D2_C1_roof_material` 拒绝无依据反驳但未在强证据下翻口（负结果保留）。<br>- **路线 丁-③（真实后果放弃→衍生新目的 + 反事实对照）**：`0 / 2` 完整转移（`D3_C1` 在不良后果下放弃 P1 但未转入 P2，负结果保留）。<br>**缺口**：尚缺与门甲同一自然个体的串联实证与独立审核。 | **隔离路线 丁-① `2/2` 过线；缺门甲同体串联与审核** |

---

## 二、反 `if-else` 与五项历史故障根因核查结果

1. **基线复现与反例锁定**：`audit_baseline/run_r13_causal_audit.py` 完整复现了 R13 全部 5 项历史问题及 2 项反事实证伪（详见 `audit_baseline/r13_causal_audit_report.json` 与 `audit_baseline/FALSIFICATION_HYPOTHESES_R14.md`）。
2. **13/13 反 `if-else` 单元测试通过（`0.091s`）**：覆盖预约 4 路交叉验证（撤销/否定/他人转述/条件句/同义改写）、委派 4 路交叉验证、按关注面核验的本地只读代理（拒收无关班车表）、连续无断崖平滑 IDF、4 通道解耦动力学、非定时 `quiet_attractor`、持久化冷却与预算拦截不误消费预约、否定安全选项解析与泄露审计器。
3. **版本演进与历史失败全公开（严禁删改旧失败）**：
   - Candidate v1（`1829277`）：因单次提示复读 `"选项A：..."` 失败，已完整归档于 `raw_results_r14/archive_cand_v1_1829277/`。
   - Candidate v2（`838b49a`）：引入对称逐项评估解决复读，但暴露检索二槽串味、单句截断丢弃回避倾向、早期无在线更新与 `pref_state_B` 记录错位，已完整归档于 `raw_results_r14/archive_cand_v2_838b49a/`。
   - Candidate v3（`136787f`）：修复上述根因并在全新未见 `gate_c_batch1_v3`（替换已见 `E01`）与全新未见 `exp_04_gate_b_v3` 上执行全量正式测试。

---

## 三、门乙失败的真实科学发现（供下一版 Candidate v4 定向攻关）

1. **短代词跨时段脱锚（`GBV3_E2/E3`）**：当 9B 在 `t=2` 仅看目标线索时自然说出 `"这说明什么？"` / `"这明显是有人往里面灌水了。"`，若把语义绑定推迟到 `t=10`（竞争线索已进入后）再让模型猜 `"这"` 指代哪条记录，属于时间因果错位；绑定必须在 L1 刚产生、尚未进入后续无关事件前的当下上下文里完成状态增量，并严格只保留连续标量状态 `C/E`（零文本回填）。
2. **预训练紧迫性先验压倒零回填检索（`GBV3_E1` `remove_unique_effect=2/3`）**：即使检索上下文只保留投影仪、完全不提老石桥，9B 仅凭选项文字（“桥梁高频竖向震动” vs “投影仪发暗”）的预训练风险先验仍以 2/3 选择老石桥。门乙设计中，两个竞争归档在无内部状态偏置时的先验紧迫度必须真正势均力敌，才能无混杂地测量 L1 状态分叉的净因果效应。

---

## 四、当前阻塞项与续跑入口

1. **独立审核端待办**：所有 5 套脱敏盲审包（`pack_01..05_blind.jsonl` 与逐条可对账 `*_map.jsonl`）及 `CANDIDATE_V3_FROZEN_SPEC.json`、`CANDIDATE_V3_PENDING_AUDIT.json` 已发布至 `D:\project\ZeroBot-R14-交接\执行公开\`，可立即复核 Candidate v3（`136787f`）并在秘密 Batch 2 上直接执行：
   ```bash
   python research/round14_autonomous_agency/eval_r14/run_blind_preference_eval.py --input <AUDITOR_SECRET_BATCH2_JSON> --mechanism UnifiedR14_DVEG_VOI --output-prefix <OUT_PREFIX>
   ```
2. **宿主机运维待办**：Ubuntu 宿主机 `/dev/sda2` 于 `2026-12-23T16:52Z` 进入 `emergency_ro` 应急只读，需排查磁盘/`fsck` 并重启后恢复 `zerobot-individual-01-r14.service`（此前 3.63 小时完整记录已安全备份回本地 Windows）。
3. **本地 Windows + Colab T4/L4 续跑入口**：本轮最后阶段已完全切换至本地 Windows 调度 + Colab T4 纯算力执行（已通过 `colab stop -s zerobot-r14-t4` 释放会话，当前活跃会话 0），所有结果已落盘至本地 Windows 仓库并同步 GitHub `origin/round13-experience-choice`。下一轮（Candidate v4）可直接基于门乙两点根因做版本升级、重新封存未见测试集并在门甲自然个体上串联门丁路线。
