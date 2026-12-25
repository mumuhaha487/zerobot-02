# 既有链路限制审计（自由版对照）

本表仅列出经源码核对的现有程序限制，区分**认知/研究者人工限制**与**机器/安全限制**，并记录新独立目录 `island_free_life/` 是否解除、替代方式及剩余风险。旧路径一律只读未改。

| 源码位置 | 现有触发条件 / 数值 | 对个体的影响 | `island_free_life/` 处理 |
| --- | --- | --- | --- |
| `isolated_life_v1/engine.py` | `MAX_EVENT_TOKENS=256`、`DEFAULT_MAX_NEW_TOKENS=24`、`DEFAULT_INITIAL_BUDGET=4` | 超长事件被拒；每次最多生成 24 词元即强截；仅有 4 次唤醒额度，耗尽禁调 | **全部解除**：无事件 256 截断、无生成词元硬截（直达原生 EOS）、无思考次数预算 |
| `isolated_life_v1/cli.py`、`run_timed_dev.py` | `MAX_ALLOWED_NEW_TOKENS=256`、`DEFAULT_INTERACTIVE_PACE_MS=250`、`--budget` | 交互和定时入口禁止超过 256 词元；默认 4 次预算；步进节流用于控资源 | **解除认知上限**；保留纯机器时间上限（`--max-wall-sec`）与显式暂停/停止标志 |
| `isolated_life_v1/backends.py` | `temperature=0.8`、`top_p=0.9`、`repetition_penalty=1.05`（经协议）；每次从 `zero_inputs_embeds` 或单 BOS 重开无旧 KV | 人工采样削弱原生分布；无连续上下文 KV，跨步断链 | 主模式改用 **低干预 `native_eos_only`**（`temp=1.0, top_p=1.0, rep_pen=1.0`，仅原生 EOS）；旧采样仅作隔离对照 |
| `snn_reentry/config/frozen_protocol_v2.json` | `first_max_new_tokens=64`、`unrelated_max_new_tokens=48`、`reentry_max_new_tokens=64`、`max_silence_steps=512`、`event_min_spikes=1` | 强制截断生成；仅依赖 SNN 达标才能唤醒 | 新入口不套用 48/64 上限；保留脉冲触发的同时开放非脉冲进入机会，并允许不调用/直止 |
| `snn_reentry/reentry/model_entry.py` | `fresh_cache=True` 强制每调清空缓存；`for step in range(max_new_tokens)` | 每次调用丢失先前自身上下文；到固定步数必断 | 新入口在会话内持续保留 `past_key_values` 及完整 `active_context_token_ids`，跨进程恢复按原词元重建 |
| `daemon_r14/r14_natural_daemon.py` | `total_hourly_calls=12`、`total_hourly_tokens=2400`、`reserve_original_calls=2/400`、`min_llm_cooldown_ticks`、`max_tokens=128/96`、`temperature=0.25`、`top_p=0.92`、`repetition_penalty=1.06`、`top_k=4`、`episode_ids[-2:]`、`LIMIT 20`、角色模板 `"对方：...我："`、二/三选一菜单、`timeout_sec=45.0` | 按小时限流和冷却压制主动机会；固定模板与菜单限定答案形态；切片记忆仅看最近几条 | **全部解除**：无小时思考配额、无冷却、无 `top_k/[-2:]` 锚点裁切、无角色/“我”/“对方”提示、无菜单 |
| `infra_r14/serve_base_batched_r14.py` | `EFFECTIVE_STOP_SEQUENCES`、`mt_bucket` 封顶 `256`、`DEFAULT_NO_REPEAT_NGRAM_SIZE`、`min_new_tokens` | 推理服务层强加停止字符串、重复禁令与 256 词元桶上限 | **完全绕开旧 HTTP 服务**，本地直接调用 HF 模型前向，无停止字符串、无 n-gram 禁令、无 `min_new_tokens` |
| `island_scene_trace/run_scene_trace.py` | `MAX_NEW_TOKENS_GEN=48`、`NATURAL_BUDGET_CAP=8`、`perceive_text(..., max_tokens=256)`、`use_cache=False`、旧采样参数 | 截断生成、限 8 次调用、超 256 词元感知静默丢尾、每段重启上下文 | 新入口分块完整感知不丢尾，连续上下文，直达 EOS |
| `island_trace_transfer/run_trace_transfer.py` | `MAX_NEW_TOKENS_SELF=32`、`MAX_NEW_TOKENS_NOVEL=32`、`fresh call` | 如温室 `first_Y` 在第 32 词元处被腰斩于句中 | 同上；并保留隔离锚点重建对照以观察解除 32 截断后的原生延续 |
| `island_material_space/`（旧 v1 及修订 v2） | `MAX_WINDOWS=12`、`MAX_NEW_TOKENS=96`、`call_budget=12`、`material=16`、`GRID_SIZE=6`、`MAX_OBJECTS=12`、6 形状/6 材质、整段必须纯 JSON（v1 感知限 256，v2 升至 1024） | 6×6 固定菜单及 JSON 外形诱导编码续写；木杆 `tick0` 在 96 词元被腰斩；正文不能先自然表达再行动 | 替换为无格子/无品类上限的开放 UTF-8 文本媒介与本地可读收件箱；独立封闭尾帧通道不扫正文 |
| `core_r14/yi9b_client_r14.py` | `stop_sequences`、`stale_after_sec=120.0`、依赖旧服务回执 | 停止串截断与旧服务依赖 | 新入口直连模型前向，不使用旧 HTTP 客户端 |

## 新入口保留的机器与安全边界（均非认知评分）

| 保留边界 | 性质 | 实害/严重风险 | 较轻替代与实测披露 |
| --- | --- | --- | --- |
| `--max-wall-sec` 机器时长上限（默认 ≤ 授权免费时长 7200 秒） | 机器资源 | 防止无终止符号循环耗尽授权计算资源 | 到时显式记录 `finish_reason=machine_wall_limit` 并保存完整断点可续，不计作自主 EOS |
| 模型原生上下文长度 `max_position_embeddings`（动态读 `config.json`） | 架构物理上限 | 超过位置编码范围导致位置错误或 OOM | **禁止静默丢尾**：滚动前移时先将旧前缀原文及词元完整归档至 `context_archive`，保留全部新输入并明确标记 `lossless=false`；单条输入自身超限时直接停记 `context_input_exceeds_model_max` |
| 单机隔离 SQLite/JSONL 媒介与本地可读收件箱（单条上限 1 MiB 安全保护） | 安全隔离 | 防止生成内容执行宿主命令/SQL/路径/外网/发真消息或写爆磁盘 | 绝不从正文/代码块/引用/假设/截断提取操作；仅在独立封闭尾帧且原生 EOS 结束时校验提交，不改变私下表达自由 |
| 单写者文件锁、原子事务、`idempotency_key` 去重与暂停/停止标志 | 数据完整 | 防并发写坏库、崩溃重复执行、无法人工暂停 | `pause`/`stop` 均按词元边界安全落盘，显式标为用户/机器暂停，可原样跨进程恢复 |
| 显式标注 `is_formal=false` 与 `channel_reachable_by_open_base_9b` | 诚实边界 | 防把无 v18 底座冒充正式个体，或把未训底座无格式输出冒充“无兴趣” | 工程夹具（`origin=fixture_test_write`）与被试自主提交（`origin=subject_submitted`）严格分开 |
