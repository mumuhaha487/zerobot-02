# 原记录的判读说明

保留原始 JSON，字段错误和结论变更不改写进采集结果。见[技术复核](../REVIEW.md)及 [r3 对照](../r3/diagnostics/)。

- `r1_evidence_status.json`：`real_9b_loaded=false` 为写死字段；没有找到加载证据，远端未核实。回执对照数为条件上限。
- `r1_quiet_revisit_abstract.json`：按静默标签过滤后相邻不等于相邻调用。抽象模型的时序不是常驻轨迹。
- `r1_alternative_opportunity.json`：`reoffered_in_prompt_ids` 仅核对本次材料是否出现在本次输入，不判断此前送达。按时间的结果在 r3 的 `snapshot_accounting.per_call`。
- `r1_action_channel_offline.json`：解析器来自 Wave 15；常驻入口对照见 r3。模拟收件和预算是设定。
- `r1_snn_cpu_audit.json`：改动输入的对照和 r3 改动输出的对照不同。外部探针没有实测到任何模型激活数据，不应报告为零效果。
- `r2_original_step_tick.json`：场景 2 的 `pair only differs in thought vector` 有误，实际同时改变向量、投影和能量。场景 6 的 `first_token_enters_step1_feedback` 是程序常量，不表示首个词的内容进入回调。两项初判均撤回。
