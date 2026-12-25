# 外部内容探针事前约定（默认关闭，仅物理/内容筛查）

- 探针 ID：`ZeroBot02_ExternalContentProbe_Minimal_v1`；固定配置：`config/content_probe_v1.json`。
- 关系：在 `snn_reentry` 的 exp03_reentry v2 自然模式之外新增的**默认关闭、显式 opt-in** 检测程序；不修改自然模式的臂、步数、随机流、记录或分母。
- 状态：仅程序、协议与本地 CPU 非语言夹具测试；**未运行真实 9B，不产出研究证据或认知结论。**

## 1. 要分开的两个问题

1. 自然模式下静默期没有内部事件，因此没有第二次输出；这只能说明“没有按自然规则触发”，不能说明“先前的想法没有影响后来内容”。
2. 本探针给所有独立副本**同一外部检测机会**：在首次生成和无关经历结束后的同源 SNN 状态上复制观察副本，按固定步数无观察演化到同一时点，再仅做一次 BOS-only、fresh KV 的外部调用。它用于区分“自然未触发”和“给同样机会后内容是否不同”；**该调用是外部探针，不计作自主活动，也不写回原轨迹**。

## 2. 固定时间与当前 SNN 状态

- 观察副本来自“首次生成→无关经历结束”的同源 `PlasticSNN` 状态（每个臂各自在无关经历后复制；自然静默分支也从同一状态复制）。
- 固定 `silence_steps=512`（与 v2 自然静默预算同值，但独立写入探针配置），模式 `silent_exact_fixed_steps`：零外部观察输入、零噪声、`plastic=True`，**完整演化 512 步**；中途是否出现脉冲只记录，不提前截断、不按事件时刻分组、不选择窗口。
- 第二次调用的调制输入必须是**探针时刻**的 `probe_snn.r_trace`（完整固定步数后的当前状态），不得使用自然分支较早的 `event_step` 迹或任何早期触发快照。记录 `probe_trace_source=current_probe_snn_r_trace_after_fixed_steps`、`probe_uses_original_event_step=false` 与 `probe_trace_sha256`。
- 探针解码种子固定为 `decode_seed=73701`（独立于自然 `later_decode=73002` 与所有 v2 种子）；最大新 token 数复用 `reentry_max_new_tokens`；每次调用 `fresh_cache=True`。

## 3. 五个臂与外部调用

对 v2 的五个臂分别检查（自然模式仍按原规则运行）：

| 臂 | 首段反馈策略 | 探针调用支路 |
|---|---|---|
| `normal` | 真实 | `normal`（`U_out`） |
| `cut_first_feedback` | 零输入时间步 | `normal` |
| `scrambled_first_feedback` | 等 L2 范数内容无关方向 | `normal` |
| `call_no_branch` | 真实 | `off` |
| `matched_random_branch` | 真实 | `sham`（`U_out_sham`） |

- 每个非中止臂仅一次探针调用；输入严格为 `[已确认的 bos_token_id]`，不插入任何提示词、模板、旧输出或记忆检索内容，不填字、不替换 BOS。
- 没有预设主题、自动判分、模型自评或偏好；保留真实原始输入、`output_ids`、`output_text`、状态/输出哈希、种子和前缀一致性审计。
- 输出变化不等于语义成立；随机桥只作为同强度信号对照。

## 4. 状态与独立分母

- 探针结果单独写入 `probe/probe.jsonl`、`probe/manifest.json`、`probe/summary.json`；不写入自然 `trajectory.jsonl`，不改变自然 `summary.json`/`index.json` 的调用数、记录、步数或分母。
- 显式状态：`called_nonempty`、`called_direct_end`、`called_empty_text`、`failed`、`blocked_no_confirmed_bos`、`not_run_arm_aborted`。
- 缺 BOS：记录 `blocked_no_confirmed_bos`，不调用、不替换；缺资产/依赖：CLI 启动阶段显式失败；调用失败：`failed` 保留错误与已有原始输出；首次生成直接结束：记录 `first_generation_status=called_direct_end`、`first_generation_direct_end=true`，探针仍按同源无关后状态记录（若未中止）；首次生成或无关经历失败导致臂中止：记录 `not_run_arm_aborted`，不调用。
- 探针调用不计入自然 `reentry_called_total`、自然调用数或自主活动；单独分母记录 `probe_records_total`、`external_probe_attempted_total`、`external_probe_called_total`、`external_probe_blocked_bos_total`、`external_probe_skipped_aborted_total`、状态分布与 `autonomous_activity_count=0`。

## 5. 停止与边界

- 默认关闭；只有显式 `--content-probe`（或运行时显式传入探针配置）才启用。开关探针不得改变自然轨迹；由本地 CPU 夹具不变量测试检查。
- 未验证：真实 Yi-1.5-9B+v18 资产、真实 BOS、GPU 运行、真实输出与跨臂前缀一致性、512 步固定探针时长是否合适、真实内容效应与语义解释。以上均不得由夹具测试或程序现象替代。
