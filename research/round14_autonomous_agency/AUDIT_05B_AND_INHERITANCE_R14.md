# 全项目 0.5B 使用清点、存疑结论与互联网继承依赖矩阵

> **硬约束前提**：见 [MODEL_POLICY_YI9B_ONLY.md](MODEL_POLICY_YI9B_ONLY.md)。自本清点起，项目全局唯一允许语言底座为 `01-ai/Yi-1.5-9B` Base（修订 `80d5471b1eae28beae33e06eadbd4b48e74d4ce1`）。所有历史 `Qwen2.5-0.5B` 记录仅作只读审计留存，**一律不得作为能力依据**；一切直接或间接依赖 `0.5B` 的正面及负面结论、路线淘汰与参数取舍均标记为**存疑 / 停作依据**。

## 一、仓库内严格命中 0.5B（`Qwen2.5-0.5B` / `qwen25_05b` / `dev_qwen` / `qwen_cuda`）的文件范围
（已排除十六进制哈希偶然包含 `05b` 子串导致的误报；已核实 `island_free_life` 首批与修订版、`island_material_space` 的 Yi 存档不含任何 Qwen 标识。）

| 分区 | 文件数 | 代表性内容 | 当前处置 |
| --- | --- | --- | --- |
| `round10_autonomous_cognition` | 18 | `expD1`、`expD2`、`expG2` 及其结果/报告 | 冻结历史只读；相关结论标**存疑**；与当前互联网主线无直接运行依赖，不重跑 |
| `round11_open_ended_individual` | 16 | `expE_runtime_state_llm_coupling.py` 及其结果/报告 | 冻结历史只读；相关结论标**存疑**；不重跑 |
| `round12_memory_flow_and_open_inquiry` | 7 | `exp_item13_r11_gap_fixes.py` 及其结果/报告 | 冻结历史只读；相关结论标**存疑**；不重跑 |
| 根目录与早期指令 | 2 | `README.md`、`research/directives/round2_bridge.md` | 历史文档只读 |
| `round14_autonomous_agency/isolated_life_v1` | 7 | `backends.py`、`cli.py`、`run_timed_dev.py`、`start_island_dev.cmd` 等 | **已工程封堵**：加载前直接抛 `DisallowedBackboneError` / `exit 2`，拒绝启动或回退 `0.5B` |
| `round14_autonomous_agency/island_feedback_probe` | 6 | `run_probe.py`、`rerun_r4_from_r2.py`、`DIAGNOSTIC.md`、`LOCAL_TIMING.md` 等 | 历史审计保留；其派生结论（如回流无方向差、余波影响时机）标**存疑** |
| `round14_autonomous_agency/island_relation_pilot` | 4 | `run_relation_pilot.py`、`run_r3_causal_swap.py` 等 | 历史审计保留；未接生成闭环（0 次 LLM 生成）；其编码表征结论标**存疑** |
| `round14_autonomous_agency/island_current_probe` | 3 | `run_current_probe.py`、`PLAN_FROZEN.md`、`README.md` | 历史审计保留；其“单拍突触电流无延续”结论标**存疑** |
| `round14_autonomous_agency/island_internet` | 5 | `model_bridge.py`、`start_island_internet.cmd`、`README.md`、`LIMITS_AUDIT.md`、`tests/test_internet.py` | **已改为仅允许 Yi-1.5-9B Base**，彻底移除 `QwenCudaFreeBackend` 执行路径 |
| 新政策与守卫 | 2 | `MODEL_POLICY_YI9B_ONLY.md`、`yi9b_guard.py` | 全局禁令与加载前校验单点真相 |

> 注：早期 `r4`、`r5`、`r6`、`r8` 另包含其他规模 Qwen 实验记录（非 `0.5B`），亦非本轮互联网依赖，本表仅精确统计 `0.5B` 并提醒后续不得混作 `Yi-1.5-9B` 证据。

## 二、私有运行层 0.5B 记录分类与去重口径
本机私有运行目录中可确认的 `0.5B` 批次已按运行号、哈希与 WAL 备份去重（完整私有路径与哈希保留在私有审计记录中，不进入 Git）：

1. **可确认真实调用的独立 0.5B 运行**：
   - CPU 联调与验收批次（`isolated_life_v1`）：5 次独立有调用运行（每次 2–3 次生成调用，共 11 次调用）。
   - CUDA 短探测：1 次（163 步、1 次调用）。
   - CUDA 两小时中断场：1 次（在线备份留至第 116 步、1 次调用；主库文件为 4,096 B 空壳，与另 1 个空夹具库同哈希）。
   - CUDA 两小时恢复场：1 次（2,880 步、31 次调用；目录内 19+ 份 `timing` 中间备份与 `final` 审计备份均属该同一运行，已去重，不重复计数）。
   - 离线 CPU 探针生成批：`feedback_probe` 初批 8 段独立短生成（8/8 非空）+ 18 条 `t+7` 错位下游行；纠错批复用原 8 段，仅重测 18 条 `t` 当刻下游行；`current_probe` 16 段独立短生成（16/16 非空）+ 32 条自由续写（1 条 EOS、31 条截长上限）。
   - 互联网开发联调批：1 次完整跑通运行，含 4 次网页感知（2,042 token），**仅 1 次独立生成 `gen_seq=0`**，被 30 秒机器墙钟切成 **3 段续写**（842 → 1,676 → 2,515 token，0 次原生 EOS 完成）。
2. **已加载但零调用 / 失败中断**：
   - `isolated_life_v1` 禁噪声/菜单检查 3 次（0 调用）。
   - 互联网首次失败运行 1 次（因接口名 `tokenize_raw` 缺失于感知前退出，0 调用、0 生成）。
3. **无 LLM 生成（仅编码或因果诊断）**：
   - `relation_pilot` 初批与因果交换批（`llm_generation_wired=false`，0 次 LLM 生成）。
4. **替身 / 仅配置 / 单元测试**：
   - `isolated_life_v1`、`island_feedback_probe`、`island_internet` 内单元测试均为内存替身或负例校验，未加载 `0.5B` 权重。
5. **不确定项**：
   - `round10`、`round11`、`round12` 的历史 `0.5B` 原始运行未逐条重算 token 级分段；中断场第 116 步之后的未落盘状态不可恢复。

## 三、继承链路 → 互联网依赖 → 重验编号 / 不重跑理由

| 继承对象（代码/参数/被淘汰路线） | 原始来源 | 互联网是否依赖 | 是否涉及 0.5B 结论 | 处置与理由 |
| --- | --- | --- | --- | --- |
| `feedback_proto.py` 中心化键与差值快权重 `CenteredDeltaState`（`step_decay=0.999`、`delta_eta=0.2`、`mean_lr=0.2`） | `island_feedback_probe`（含 `0.5B` 历史） | **直接依赖**（经 `scene_memory.py` → `free_engine.py`） | 是（参数在 `0.5B` 时期定型） | 标**存疑**；**重验 `WEB-YI-01`**：纯 `Yi-1.5-9B` Base 跑通真实感知、调制与跨进程续接，不继承 `0.5B` 记忆 |
| `island_internet` 原先 `cap_max_ctx=2048` 截断上限 | 本机 8 GB 显卡 `0.5B` 联调 | **直接依赖** | 是 | **已废除**：纯 `Yi-1.5-9B` Base 使用原生 `4096` 上下文，不再借用 `0.5B` 显卡上限 |
| `activity_modulated_opportunity_v1` 机会门（`p_cap=0.65/0.08`） | `island_free_life`（Yi 时期设计，被 `island_internet` 复用） | **直接依赖** | 否（Yi 时期规则），但曾在 `0.5B` 联调 | **重验 `WEB-YI-02`**：在纯 `Yi-1.5-9B` Base 上复核网页感知后沉默、机会开启、安静期非脉冲机会 |
| 续写段增量记录 `\|resumed_from_<N>` 与 `derived_notes` 幂等 | `island_internet` 联调发现 | **直接依赖** | 工程缺陷（非模型能力结论） | **已修复并单测验证**；**重验 `WEB-YI-03`**：在纯 `Yi-1.5-9B` Base 与隔离诊断导入中核对 |
| 网页快照/回访/检索回退/私语与显式请求彻底分离 | `island_internet` | **直接依赖** | 曾仅在 `0.5B` 联调 | **重验 `WEB-YI-04`**：纯 `Yi-1.5-9B` Base 重放可复原纯公开网页原件 + 新公开网页，核对私语不外发、回执不伪造送达 |
| “`0.5B` 上单拍突触电流无旧想法延续，故放弃电流读出” | `island_current_probe` | 间接（影响了后续选型） | **是** | 结论标**存疑 / 停作否定依据**；本轮仅限互联网复验，不重启独立电流实验，后续如需研究必须用 `Yi-1.5-9B` 重做 |
| “`0.5B` 两小时运行仅短时余波影响时机、回流几乎无差” | `island_feedback_probe` / `isolated_life_v1` | 间接 | **是** | 结论标**存疑 / 停作否定依据**；与互联网无直接运行阻塞，不重跑旧两小时 |
| `relation_pilot`（固定 4 态环、无 LLM 生成） | `island_relation_pilot` | 无 | 是（特征提取用 `0.5B`） | 结论标**存疑**；互联网不依赖，不重跑 |
| `round10/11/12` 历史 `0.5B` 实验 | 早期轮次 | 无 | **是** | 全部冻结只读并标**存疑**，不重跑 |
| 纯 `Yi-1.5-9B` Base 锚点与连续 KV（`island_free_life` 首批/修订） | `island_free_life` | 仅复用底层引擎 | **否**（纯 Yi，0 Qwen） | 已核实无 `0.5B` 混入，不重复跑旧锚点 |
