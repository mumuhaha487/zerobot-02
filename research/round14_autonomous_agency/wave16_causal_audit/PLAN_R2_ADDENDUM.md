# Wave16 r2 追加约定（原 `step_tick` 隔离复核）

- 运行号：`wave16_r2_20261225T0128Z`；关联 r1 运行 `wave16_causal_audit_20261225T0115Z`。
- 只追加，不覆盖 r1 计划/数据/报告；r1 的抽象 L18 条件上界保留并明确不是原 `step_tick` 执行。
- 输入版本：原 `open_v2_r14/r14_open_v2_natural_daemon.py`（`round14.open_v2_neural_l18_daemon.v3`）、原 `open_world_r14/open_mechanisms.py` 的 `PredictiveSurprisalCore`、原 `decontaminated_mechanisms.py` 的 `PureUtteranceHopfieldCore` 与解析器；只读导入，不改旧文件。
- 隔离：临时新目录/新 SQLite；空 inbox 起始；完全禁用 RSS/气象/真实客户端；假 T4 捕获端只接收虚拟无行动响应（`t4_exact_input_verified` 仅表示假通道，严标非 9B、非真实模型）；模拟时间每 tick +12s；无联网、无外部工具、无 GPU。
- 固定两条人工客观材料，均只入库一次后停料；不人工设定 wake；保留原 `step_tick` 分支优先级（`predictive_surprisal_residual` 高于 `l18_two_axis_neural_quiet_recall`）与原判定公式。

## 冻结对照与分母

1. **自然入库+高残差**：固定材料对 A（原残差约 0.78，自然触发 wake），tick1 入库一次，tick1–80 每 tick 记录 residual/theta/trigger/冷却/outcome/surfaced id/实际传给假客户端的 prompt hash 与材料包含关系；完整分母 80 tick。记录原 `step_tick` 调度重发周期、是否相同材料重复进入 prompt。
2. **低残差自然入库 + 人工旧想法向量配对**：固定材料对 B（残差约 0.42，不触发 wake）；两副本同一 tick1 自然入库后状态相同；只在二者上人工预置相同 `_l18_d_open`/`last_llm_tick=-20`，A 设旧想法向量、B 清空；tick2–80 成对运行，记录调用/prompt/状态。明确标注“低残差自然入库 + 人工状态”。
3. **同前态只改冷却配对**：高残差材料对 A 入库 tick1 后，两副本相同；A 保留自然 `last_llm_tick=1`，B 仅改为 `-20`；tick2–20 运行，记录 cooldown 过滤与调用差异；明确标注人工冷却状态。
4. **原加载逻辑重启**：对场景 1 的临时 DB 关闭对象后重新实例化 `OpenV2NaturalDaemon`（原 `_init_schema` 重载 events 到 surprisal/hopfield）；核对事件数、内存旧想法/能量/习惯化/冷却重置，tick81–100 运行；记录是否仅凭重启产生第三次静默调用。
5. **原写回路径回执配对**：用注入的无副作用解析结果与假 workbench（不创建可执行文本/真实工具），仅改假工作台回执内容（Real/No/Irrelevant/Failed）；高残差材料 A 同初态，tick1 原件 `step_tick` 原分支写回 `program_executed_result_json`；tick2–30 比较下一次真实传给假客户端的 prompt、可观察状态、长期小时预算表与单次资源/workbench 生命周期。原解析器文本误判直接引用 r1 独立结果。
6. **SNN 首 token 分离**：CPU 夹具实际采样首 token，分开场景预填 step0 与首个自生 token 反馈 step1；比较 scene-only/normal/cut/scrambled 的 SNN 摘要与 trace；首段直接结束（空自生数据）单列；非真实模型。

## 停止与边界

- 只做离线/CPU；不调任何阈值或公式；不改活体/原库/旧代码/测试/Git；无真实模型调用。
- 若原程序因缺依赖/无法安全隔离无法运行，明确记录缺口并止该项。
- 公开记录只含合成材料、哈希、id、计数、结构字段；不含私聊、凭据、会话 id、绝对私有路径。
