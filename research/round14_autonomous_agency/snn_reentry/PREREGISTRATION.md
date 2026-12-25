# exp03_reentry 事前约定（前瞻性，尚未在真实 9B 上运行）

- 协议 ID：`ZeroBot02_SelfGeneratedReentry_Minimal_v1`
- 固定配置：`config/frozen_protocol.json`
- 当前状态：**只完成离线程序与固定测试夹具的接口/不变量自测；真实 Yi-1.5-9B 未运行，不产出研究证据。**
- 本文件不是验收结论，不替代主控独立初审；所有参数写入后不按题目调参。

## 1. 限定问题与操作分层

不提供任务、问题、示范，不要求有用、好奇、点击或说话。一个个体首次从中性场景生成内容后，经过无关经历、外界再度安静：

1. **是否/何时再活动**：SNN 在静默期是否出现内部脉冲事件；发生时刻记录为 `event_step`，没有事件则记录到固定静默预算上限，绝不强行触发。
2. **后来内容受到什么影响**：仅在内部事件发生后，从干净缓存、已确认 BOS 的单一 token 开始调用模型；比较正常回流、切断回流、调用但不加支路、等强度非内容方向扰动四个独立副本的原始输出。不把输出变化率当成功率，不做在线题材/偏好/复读标签。

行为相关解释只在事后离线审核；本程序不在线判关键词，也未实现研究成功判据。

## 2. 冻结模型、资产与隔离

- 正式模型：`01-ai/Yi-1.5-9B` **Base（不是 Chat）** + 本地显式 `v18` LoRA 适配器（PEFT adapter name 固定为 `v18`，对应正式槽 `soul`）。模型目录与适配器目录必须由命令行显式给出。
- 量化与设备：NF4 4-bit、双量化、`float16` 计算、`device_map={"": "cuda:0"}`，见 `config/frozen_protocol.json`。
- 冻结：加载后 `model.eval()`，全部参数 `requires_grad=False`，训练参数数必须为 0，活动适配器必须包含 `v18`；不训练、不写入权重。关闭/卸载支路后激活路径复原。
- 离线与缓存隔离：进程启动加载前设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`、`HF_HUB_DISABLE_TELEMETRY=1`，HF 缓存只指向本次运行目录内 `_hf_home`；只接受本地路径，不下载、不联网、不做远程模型回退。加载前后核对模型 `config.json` 与适配器文件哈希，变化即失败。
- 正式入口只构造 `FormalBackend`；缺本地资产、缺依赖或无 CUDA 时显式报错并退出，不实例化任何测试夹具、较小模型或假后端。测试夹具只在 `tests/` 中直接导入。

## 3. 固定共享映射与局部可塑 SNN

- 首次生成逐前向步取第 `capture_layer_index=18` 层的真实隐状态（最后一个位置），不读文本主题。经固定、内容无关的共享输入投影 `B_in`（16 维）送入 SNN；隐状态张量在送入后立即丢弃，不落盘。
- 共享映射全部由固定种子一次性生成并在所有阶段/臂/静默模式间共享：
  - `B_in`：`[n_input_features, hidden_dim]` 正交行；
  - `U_in`、`U_out`、`U_out_sham`：`[hidden_dim, rank]` 正交列，`U_out_sham` 与 `U_out` 正交；
  - `P`：`[rank, n_neurons]` 固定读出映射。
- SNN：48 兴奋 + 16 抑制 LIF 神经元，局部 pre/post 迹 STDP（无奖励、标签、目标或保护首次内容的分支）；跨阶段只保留共享 `w_rec`、`input_weights` 与膜电位、不应期、突触/脉冲迹、滤波脉冲迹 `r_trace`。不保存回答向量、不对回答文字事后编码、不切片存事件向量、不重放 KV、不检索旧题。
- 首次生成阶段与无关经历阶段对同一个 SNN 连续更新，不作特殊保护。无关经历由命令行显式给出的独立文本逐条编码（`add_special_tokens=False`，不加模板），各自使用固定解码种子 `unrelated_decode_base + index`。
- 静默期无新观察、无对话框架，SNN 自行演化；两种模式分别记录：
  - `silent_exact`：零外部输入、零噪声；
  - `background_noise`：零外部输入，仅加内容无关的高斯电流噪声（独立噪声流 `snn_noise`，固定 `noise_sigma`）。
- 内部事件：静默某一步的脉冲数 `>= event_min_spikes`（当前固定为 1，最小接口；不做逐步放松）。`max_silence_steps=512` 只是资源预算，不是唤醒倒计时；无事件则到达预算后结束，不调用模型。每步脉冲数全部记录。

## 4. BOS 与全新缓存规则

- 仅当内部事件发生且该臂允许回流调用时，才尝试读取 tokenizer 的 `bos_token_id`。
- BOS 必须由 tokenizer 明确给出且位于词表内；否则记录 `blocked_no_confirmed_bos`，**不调用**，不替换为 EOS/UNK 或任何模板文本。
- 回流输入严格为 `[bos_token_id]`，`prompt_text_inserted=false`（不填 `对方：/我：`、系统文字、旧输出或旧题）。每次调用 `fresh_cache=True`，`FormalBackend.generate` 内重新建立临时 `past_key_values=None`，调用结束即释放，不跨轮传递 KV。第一段内的临时 KV 只在本次生成局部使用。

## 5. 有界可逆调制接口（激活影响，不是权重改写）

- 接入点：仅在回流调用时，对 `modulation_layer_index=18` 层输出的最后一个 token 位置施加临时前向 hook；调用结束 `finally` 移除。
- 形式（额外有效映射，激活级）：

```text
x_hat = x / (RMS(x) + 1e-8)
z = tanh(U_in^T x_hat)
m = tanh(P @ snn_trace)
delta = gamma * U_out @ (m * z)
y_mod = y + delta
```

- `snn_trace` 是内部事件步的 `r_trace` 快照；回流生成期间 SNN 暂停演化，故该次调用只使用事件步的当前脉冲迹。
- 界：`||delta||_2 <= gamma * sqrt(rank)`（当前 `gamma=0.05`, `rank=4`，上界 `0.10`）；`gamma=0` 或 `mode=off` 返回精确零增量；hook 移除后恢复原路径。
- 这是**激活层的额外有效映射**，不修改底座参数，也不声称语义对齐；`U` 为固定随机映射，不按题材/目标方向选取，**不假设 BOS 上静态方向正交**。`U_out_sham` 只用于同强度非内容方向对照。

## 6. 实验臂与反事实

每个臂在独立目录中从同一 `snn_init` 种子、同一初始零动态和同一共享映射重新开始，形成首次生成前同一状态的独立副本；每个静默模式再复制同一份“无关经历后”SNN 状态，避免两个静默条件互相污染。

| 臂 | 内部事件后 | 用途 |
|---|---|---|
| `normal` | 调用模型（BOS，新缓存）+ `U_out` 支路 | 正常回流 |
| `cut_reentry` | 不调用模型，仅记录事件 | 只切断自生回流整段，检查其余路径是否被误改 |
| `call_no_branch` | 同 BOS/新缓存调用，支路关闭 | 非内容性“多一次调用”对照 |
| `matched_random_branch` | 同 BOS/新缓存调用 + `U_out_sham` 等界扰动 | 同强度非内容方向扰动对照 |

- 流分离：首次解码 `first_decode=73001`；无关经历 `unrelated_decode_base=73100+i`；回流 `later_decode=73002`（固定，不随首段长度、事件时刻、臂或静默模式偏移）；SNN 初始化 `73501`；噪声 `73201`；输入投影 `73401`；支路 `73301/73304/73303/73302`。各流每次调用从命名种子新建 RNG。
- 所有臂保存首次生成与无关经历的原始输出哈希，以及静默步数、事件步、总脉冲数与 SNN 摘要；离线审计比较这些回流前路径是否一致。若不一致，只可报告为整条反馈的总效应，不得解释为“只换内容”；本最小实现的回流只发生在首段之后，预期前缀一致，但由独立副本实测检查。

## 7. 原始日志字段与分母

每次运行输出目录：

- `manifest.json`：协议全文与 SHA-256、共享映射摘要、支路公式与界、后端身份（模型/适配器/冻结与显式资产信息）、种子、臂与静默模式、输入哈希，以及 `real_model_executed`（由后端类别决定）。
- `arms/<arm>/trajectory.jsonl`（追加写入，运行代码不读取）：
  - `run_start`：臂、协议摘要、种子、映射摘要；
  - `phase_start`：阶段、完整起始 token/文本哈希、层号、`decode_seed`、`fresh_cache`、静默模式参数；
  - `first_generation` / `unrelated`：`status`、`finish_reason`、`error`、`prompt_ids`、`output_ids`、`output_text`、`output_sha256`、token/字符长度、`fresh_cache`、每前向步 SNN 脉冲数、SNN 前后摘要、`stored_hidden_vectors=0`；
  - `silence`：`silence_mode`、`steps_budget`、`steps_run`、`internal_event`、`event_step`、`event_min_spikes`、`spike_counts`、`total_spikes`、`noise_sigma`、`noise_seed`、`no_forced_call_at_horizon=true`；
  - `reentry`：`internal_event`、`event_step`、`reentry_called`、`status`、`bos_token_id`、`start_kind`、`start_input_ids`、`prompt_text_inserted`、`fresh_cache`、`decode_seed`、`branch_mode`、`branch_meta`（含理论界/观测最大增量范数/映射哈希）、`output_ids`、`output_text`、`output_sha256`、长度、`finish_reason`、`error`。
- `arms/<arm>/summary.json`：各阶段状态分母、调用总数、沉默/事件计数、原始输出哈希。
- `arms/<arm>/snn_state_<silence_mode>.npz`：仅 SNN 共享突触与动力学数组。
- `index.json`：臂摘要索引。

状态口径（互斥包含在分母内）：
- 无调用：`not_called_no_internal_event`（无内部事件）、`cut_no_reentry_call`（主动切断臂）、`blocked_no_confirmed_bos`（缺确认 BOS）、`filtered` 不适用（本实现无额外阈值过滤）；
- 已调用：`called_nonempty`、`called_direct_end`（第一步即停止符，空输出）、`called_empty_text`（有 token 但解码后空白）、`failed`（调用报错，单独记录，不算主动沉默或有效输出）。
- 复读不在线判定；原始 `output_ids`/`output_text` 全保留供事后审计，含复读、无关、沉默、失败全部计入分母，不筛选故事。

## 8. 停止条件、未验证部分与解释边界

- 显式停止：缺资产/依赖/CUDA → 启动失败；缺确认 BOS → 记录阻断且不调用；无内部事件 → 不调用；支路越界或文件哈希变化 → 抛错；输出目录非空 → 拒绝覆盖。
- 本次实际通过的仅是固定夹具下的接口/不变量（见 `SELFTEST_RESULTS.md` 与 `tests/test_invariants.py`），**不是**真实模型行为、不是有效权重学习、不是语义对齐、不是自主性证据。
- 尚未验证：真实 9B+v18 的本地资产加载与单次短测（当前本地无这些资产，且缺 `peft`/`bitsandbytes`/`accelerate`）；真实 tokenizer 是否有可用 BOS；真实 SNN 事件是否发生及何时发生；真实回流输出差异与效应量；重复、无关输出和失败分布。以上均需在独立授权的真实环境获得数据后才能由主控判断。
- 本程序不计算行为得分、不作统计检验、不命名“喜欢/偏好/未解决”。若未来真实运行首段前缀在不同臂间不一致，只报告总反馈效应；若没有内部事件，只报告无调用及完整静默分母。
