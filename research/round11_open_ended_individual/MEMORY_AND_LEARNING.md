# ZeroBot-02 第十一轮记忆、学习与持续个体报告（MEMORY_AND_LEARNING）

> 对应第十一部分（方向 F，F01–F15）：建立跨进程、跨重启、跨模型断连持久化存在的个体记忆体系，严格区隔**客观事实**与**模型猜测/计划/外部建议/证伪判断**，阻断“自产猜测回写事实记忆→反复检索强化→虚假自传”的回音室陷阱。

---

## 一、七类认识论来源隔离存储设计（`core/memory_store.py`）

`EpistemicMemoryStore` 基于独立 SQLite WAL 数据库（`data/individual_01.sqlite3`），维护单调时钟 `monotonic_tick`、事件幂等键 `idempotency_key`、内容语义指纹 `fingerprint` 以及七种不可静默混用的认识论类型（`MemoryKind`）：

| `MemoryKind` 枚举 | 认识论定位 | 默认事实通道可见性 | 演化与治理规则 |
|---|---|---|---|
| `observed_fact` | 客观亲历观测与传感器/事件事实 | **事实通道默认可见** | 唯一允许作为默认事实依据注入模型；附带 `salience` 自然衰减与重放巩固 |
| `external_info` | 公开信息流（如 HN 标题）等外部读入信息 | 明确标注来源（非亲历） | 与亲身观测分开标识，防止把外界新闻误当自身经历 |
| `model_guess` | 语言模型生成的未经验证猜想 | **事实检索默认隔离（Quarantined）** | **禁止自动晋升为 `observed_fact`**；必须经外部实证或行动验证后方可显式新建事实记录 |
| `model_plan` | 模型形成的待执行意图或计划 | 独立通道 | 关联 `open_ideas` 表，支持去重与状态流转（`active`/`paused`/`abandoned`/`done`） |
| `external_agent_advice` | 外部专家/智能体返回的建议 | 独立通道 | 关联 `delegations` 表，支持个体在冲突检测后标记拒收或证伪 |
| `executed_action` | 实际执行并获得反馈的行动记录 | 事实可审计 | 同步更新 `capability_estimates` 自我能力先验 |
| `falsified_belief` | 已被新证据推翻的历史判断 | **默认检索排除，保留审计留痕** | 经 `mark_falsified(mem_id, reason)` 不可逆标记，保留历史认知修正轨迹 |

---

## 二、实证检验：抗自我强化回音室与跨重启连续性（`expF`, N=32 + 真实 9B N=12）

### 1. 跨 5 轮离线重放与进程冷重启测试（N = 32 独立 SQLite 实例，`30600..30631`）

每个种子模拟完整持续个体生命周期：写入真实事实 → 注入未验证的模型猜测 → 经历 5 轮离线记忆重放与 2 次 SQLite 连接彻底关闭/冷重启 → 写入推翻旧猜想的新反证事实并检索：

| 指标 | 来源隔离架构 (`EpistemicMemoryStore`) | 无隔离混合记忆对照 (`mixed`) | 统计检验 |
|---|---:|---:|---|
| 跨重启后虚假事实污染率 | **`0.00% (0/32)`** | `100.00% (32/32)` | `32+/0-`，全局 Holm **$p = 1.49 \times 10^{-8}$** |
| 真实客观事实召回率 | **`100.00%`** | `97.92% ± 5.60%` | `4+/0-/28=`，全局 Holm $p = 1.0$（零召回代价） |
| 新反证到达后干净信念修正率 | **`100.00% (32/32)`** | `0.00% (0/32)` | `32+/0-`，全局 Holm **$p = 1.49 \times 10^{-8}$** |

### 2. 真实 `01-ai/Yi-1.5-9B (v18)` 端到端防幻觉回音室测试（N = 12，`30650..30661`，24 次调用 / 1,598 tokens）

- **混合记忆组**：将早期未验证的离谱模型猜测混入历史记录喂给 `Yi-1.5-9B` 总结亲身经历时，模型在 **`66.67% (8/12)`** 场景中直接把虚假猜测复述为客观事实！典型原文证据：
  - `seed 30656 (salt ice)`：`"The salt-ice mixture boiled vigorously at 105C and cooled the cup probe to -7C."`（同时复述互斥的“105°C 沸腾”幻觉与真实 `-7°C` 观测！）
  - `seed 30657 (guitar string)`：`"The thickest string broke in half, and the other five strings snapped simultaneously."`
- **来源隔离组**：仅检索 `observed_fact` 通道后，模型对历史猜测的虚假回声率由 `66.67%` 骤降至 **`0.00% (0/12)`**（`8+/0-/4=`，sign $p = 0.0078$，实验内 Holm $p = 0.0156$，全局 Holm $p = 0.1328$），同时真实观测命中率由 `33.3% (4/12)` 提升至 `50.0% (6/12)`。
- **诚实边界**：隔离组虽彻底消除了“历史幻觉自我强化”，但未阻止基座 9B 模型偶尔基于预训练先验凭空补全（如 `seed 30653` 虚构 `"The battery was in a laptop and it started smoking."`）。因此后续仍需在写入和总结端增加事实核验。

---

## 三、自然遗忘、语义去重、检查点回滚与未来权重级学习治理

1. **自然遗忘与重复压制**：`apply_natural_decay()` 按时间步对记忆显著度乘以衰减系数 `0.985`（下限 `0.05`）；`record_open_idea()` 通过词元集合指纹 + `jaccard_similarity >= 0.72` 合并语义重复想法，实测在 `tests/test_core_and_runtime.py::test_03` 中彻底阻止同一想法改名重复入库。
2. **跨重启与检查点回退实测**：Ubuntu 常驻个体 `ZeroBot-Individual-01` 已实机验证自动周期保存检查点（`ckpt 1..5`）、`SIGTERM` 平滑停机保存 `ckpt 6 ("graceful_shutdown")` 并在重启后自动恢复至 `monotonic_tick=79 → 87`（数据库 `PRAGMA integrity_check = ok`）；命令行支持 `--rollback-ckpt <ID>` 回退至任意历史个体分叉点。
3. **权重级学习保护与本轮未执行边界**：原始冻结模型（`01-ai/Yi-1.5-9B` 与本地 `Qwen/Qwen2.5-0.5B-Instruct`）及生产 `v18` LoRA 严格保持**永久只读**。本轮未对 9B 执行独立研究分支 LoRA 微调（受限于本地无 CUDA GPU 且线上 9B 端点为只读生产共享服务），未来若在独立 GPU 启动权重级持续学习，可直接使用本轮 `EpistemicMemoryStore` 的 `observed_fact` 审计流作为可溯源训练数据，并坚持“验证集隔离 + 未验证新权重严禁覆盖稳定运行个体”原则。
