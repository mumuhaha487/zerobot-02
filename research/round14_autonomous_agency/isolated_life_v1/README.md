# isolated_life_v1（已停用，仅保留历史记录）

> **禁止启动本目录的旧个体。** `start_island_dev.cmd` 现在只打印策略阻断并以退出码 `2` 结束；`cli.py` 的 `dev` / `dev-cuda` 后端也已停用。
>
> ZeroBot-02 活动入口只允许使用 **`01-ai/Yi-1.5-9B` Base 修订 `80d5471b1eae28beae33e06eadbd4b48e74d4ce1` + NF4 双量化 + 经核验的 `v18` LoRA + 外部可信 SHA-256 清单**。  
> 严禁使用 `Qwen2.5-0.5B`、其他小模型、Chat 模型或未核验裸底座运行任何个体、记忆、兴趣、自主性或工程探索。  
> 完整硬约束见 [../MODEL_POLICY_YI9B_ONLY.md](../MODEL_POLICY_YI9B_ONLY.md)，0.5B 历史记录与继承关系审计见 [../AUDIT_05B_AND_INHERITANCE_R14.md](../AUDIT_05B_AND_INHERITANCE_R14.md)。

## 当前有效的方向

- 9B 正式底座、v18 适配器与可信清单要求：[../MODEL_POLICY_YI9B_ONLY.md](../MODEL_POLICY_YI9B_ONLY.md)
- 只读公开互联网环境与正式 9B 入口：[../island_internet/README.md](../island_internet/README.md)
- 研究总说明：[../README.md](../README.md)

## 历史说明（只读，不得照此启动）

本目录早期用于在 CPU 上用 `Qwen2.5-0.5B-Instruct` 做本机离线开发个体实验，旧文档曾说明双击 `start_island_dev.cmd`、默认 4 次唤醒预算、`/补给`、`/恢复` 等交互方式；这些开发入口现已全部废止，旧代码和说明仅保留用于复核历史存档。

本目录过去产生的任何 `0.5B` 正面或负面结论、路线取舍和默认参数，均标记为**存疑，不得作为当前研究依据**。旧存档位于仓库外独立目录，只读保留，不得继承到 9B 个体。

正式的 `Yi-1.5-9B Base NF4 + v18` 是唯一有效底座；其入口、资产核验与存档规则以上述当前有效文档为准。
