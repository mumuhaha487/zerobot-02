# Wave16 r3 报告：门控接线反证、快照逐项对账、原夹具首 token 脱钩与审核器内容篡改

- 运行号：`wave16_r3_20261225T014119Z`；协议封存 `r3/PLAN_R3.md`；基线 `round13-experience-choice` @ `c8a34cb913e96682395449d8b083cf9d9f0527a4`。
- 只新建 `r3/`；r1/r2 任何文件、旧源码、旧测试、原库、原个体与 Git 均未修改；未联网、未占卡、未调真实工具/真实模型；临时库与临时输出均在系统临时目录并在运行后删除，daemon 连接均在 `finally` 关闭。
- 源版本核对：原 daemon `SOFTWARE_VERSION = round14.open_v2_neural_l18_daemon.v3`；只读快照 `meta_v2.software_version` 同版本，快照大小/各表计数与私有摘要一致（备份时间 2026-12-25T01:16:14Z，1,187,840 字节，meta 4 / events 419 / decisions 4450 / budget 182）。核对通过后才做快照对账；未假设跨脚本切换为同一版本。
- 运行耗时：`run_r3_controls.py` **0.727s**，`run_r3_snn.py` **0.094s**；`python -B -m unittest discover -s tests -v` **2 项通过**（约 1.3s，独立临时输出，不覆盖任何采集文件）。
- 证据路径：`r3/diagnostics/r3_controls.json`、`r3/diagnostics/r3_snn.json`；脚本 `r3/run_r3_controls.py`、`r3/run_r3_snn.py`；测试 `r3/tests/test_r3.py`。公开文件不含内部任务号、私有路径、凭据、会话 ID、原文或个体 ID 绑定。

## 一、低残差原 `step_tick` 门控/连线检查（人工状态，非自然状态或个体能力）

固定合成低残差材料两条仅 tick1 入库一次；tick1 后自然状态相同，tick2 前人工设置门控，运行原 `step_tick` 一拍。完整分母：每组 1 拍；假 T4 虚拟无行动、非 9B。结果：

| 组别 | 条件（其余固定） | tick2 调用 | trigger_source / hopfield_mode |
|---|---|---|---|
| 只变向量 | `open_proj=+0.707107`、`energy=1.0`；向量=材料1 | 是（1/1） | `l18_two_axis_neural_quiet_recall` / `l18_two_axis_neural_recalled` |
| 只变向量 | 同上；向量=正交方向 | 否（0/1） | `none` / `l18_below_habituated_basin` |
| 只变向量 | 同上；向量=反向材料1 | 否（0/1） | `none` / `l18_below_habituated_basin` |
| 只变投影 | 向量=材料1、`energy=1.0`；投影=+0.707107 | 是（1/1） | `l18_two_axis_neural_quiet_recall` / recalled |
| 只变投影 | 同上；投影=-0.707107 | 否（0/1） | `none` / `l18_no_open_thought` |
| 只变投影 | 同上；投影=0.0 | 否（0/1） | `none` / `l18_no_open_thought` |
| 只变能量 | 向量=材料1、投影=+0.707107；能量=1.0 | 是（1/1） | `l18_two_axis_neural_quiet_recall` / recalled |
| 只变能量 | 同上；能量=0.34（低于门 0.35） | 否（0/1） | `none` / `l18_no_open_thought` |
| 同向量同候选仅换锚点 | 锚点=原方向，按 cos 重算投影=+0.707107 | 是（1/1） | `l18_two_axis_neural_quiet_recall` / recalled |
| 同向量同候选仅换锚点 | 锚点=反向，重算投影=-0.707107 | 否（0/1） | `none` / `l18_no_open_thought` |
| 同向量同候选仅换锚点 | 锚点=正交，重算投影=0.0 | 否（0/1） | `none` / `l18_no_open_thought` |

- 调用时实际传给假 T4 的 prompt 均含两条材料（`[True, True]`）；未调用时为空。固定向量/候选不变仅反转锚点方向即可改变通过与否，说明结果对锚点/投影连线敏感，不是单纯“记忆本身”决定。
- **最近 24 条边界**：原 `step_tick`/`_l18_quiet_recall` 使用 `hopfield.episodes[-24:]`，静态严格上界：N>24 时最早 N-24 条任何向量/投影/能量/冷却下都不能进入 L18 候选池。条件对照（原 `_l18_quiet_recall` + 合成方向嵌入，24/25 条，目标最早事件 `ev_1`，同目标向量）：
  - 24 条：`recent_slice_len=24`，目标在切片内，`l18_two_axis_neural_recalled`，recalled `[ev_1]`（1/1），max_cos 1.0。
  - 25 条：`recent_slice_len=24`，目标不在切片内，`l18_below_entity_basin`，recalled `[]`（0/1），max_cos 0.0。
- **高残差固定历史、无自生回答，仍有重复材料输入（80 tick）**：固定高残差对 tick1 入库一次；假 T4 每次返回空字符串（`ok=True`、`raw_model_output_exact=""`、虚拟无行动、非 9B）。结果：调用 tick `[1,9,19,29,39,49,59,69,79]`，9/80；全部触发 `predictive_surprisal_residual`（18 行）/`none` 62；outcome：`model_empty_output` 9、`filtered_cooldown_or_dedicated_budget` 9、`quiet_below_surprisal_theta` 62。**9/9 次实际传给假接收端的 prompt 均含相同两条材料、prompt 哈希完全相同**；9 条 budget 行 ok=9；记录的空输出 9/9。最终 thought_active false、energy 0.0、last_llm_tick 79。即完全无自生反馈时原调度仍按高残差周期重播同一材料，重播不需要生成内容，也不能归为 L18 旧想法第三次静默召回。

## 二、只读快照逐项对账（去身份；`r3_controls.json` → `snapshot_accounting`）

- 采集程序在本机只读核对了快照大小、表计数及版本，记录 `source_verified=true`。第三方只复算了脱敏数据，没有读取私库或对原文、来源和备份时点进行认证。
- **完整分母**：decisions **4450** = 安静行 **4140** + 过滤行 **128** + 实际调用尝试 **182**。实际调用尝试 182 = 已验证 open **168** + 失败 `llm_request_failed` **14**；未核验 open 0。budget 行 **182** = ok **168** + failed **14**；安静行 verified 非零 0；过滤行 verified 非零 0。过滤行 surfaced **329 实例 / 132 唯一事件**均未实际发送。最长连续安静行 **1150**，安静行/过滤行均不是实际调用。
- **实际调用 surfaced 事件分类**（总 surfaced 实例 474；按上次实际调用尝试 vs 上次成功核验调用两套参照）：

| 类别 | 以“上次实际调用（含失败）”为参照 | 以“上次成功核验调用”为参照 |
|---|---:|---:|
| 同拍新料 | 77 | 77 |
| 间隔新增 | 52 | 53 |
| 旧事件首次提供 | 20 | 19 |
| 此前确实送过 | 287 | 287 |
| 失败未核回执 | 38 | 38 |
| 合计 | 474 | 474 |

  两套参照差 1 个实例：失败调用虽更新“最近调用”状态，但不算已验证送达；该事件落在失败调用与上次成功调用之间，因此以失败尝试为参照记旧事件首次提供，以成功调用为参照记间隔新增。这明确分开上次成功调用与失败调用。
- **L18 安静召回行**：触发源 `l18_two_axis_neural_quiet_recall` 共 **12** 行（均 open、verified=1），涉及 surfaced **19 实例**：同拍新料 **1**、间隔新增 **3**、旧事件首次提供 **6**、此前确实送过 **9**、失败未核回执 0。即 12 行本次 prompt 都含 surfaced 材料，但其中只有 9/19 此前真送达过，10/19 是首次送达（旧事件首次 6 + 间隔新增 3 + 同拍新料 1）；**不能写成 12 次“重复给过”**。无相邻安静行被算作连续调用。
- **失败调用单列**：14 行（tick 972、1208、4282、4312、4330、4342、4372、4382、4394、4402、4422、4434、4442、4452），surfaced 38 实例；其中 4 实例在该失败调用前已真送达过；失败涉及的 23 个唯一事件中，5 个在档案其他时刻进入过已验证送达，18 个从未验证送达。失败一律归失败未核回执，不加入已送达集合。另有 **13** 个实际调用行其上一次实际调用为失败；因此以尝试/成功为参照的差别必须保留。
- **缺失计数全部 0**：未知事件引用 0、缺失事件 tick 0、已验证 prompt 缺失或 hash 不一致 0、已验证 surfaced 原文不在对应 prompt 0、prompt hash 不一致 0。逐调用匿名明细（tick、前次参照、事件序号、事件 tick、类别）在 JSON `per_call`；未输出任何原文/路径。
- **18706 解析器核对（r1 固定 14 标记，只读导入 18706 所用 `parse_explicit_protocol_call`，未执行任何动作）**：
  - 18706 判定允许调用 **6/14**：M01_calc、M02_archive、M05_code_fence、M07_revoked、M11_two_lines_then_marker、M12_prose_then_marker。
  - 与 r1 `parse_protocol_orig` 同判 **13/14**，唯一差异 M03_standalone_delegate（r1 判调用，18706 拒绝：工具白名单只含 `archive|calc|delegate`，未含 `delegate_external`）。
  - 与 r1 分离通道同判 **11/14**，差异 M03（18706 拒）、M05_code_fence（18706 接受）、M11_two_lines_then_marker（18706 接受）。
  - 18706 仍接受代码围栏内标记、多行前置文本后的标记，也未区分 M07 撤销文本；不能把“换了 18706 解析函数”视为已解决文本误判。两者均拒绝引用、普通正文、过去时、否定、条件、未知工具、空文本。

## 三、原 SNN 夹具实际首 token 脱钩与审核器内容篡改（CPU 非语言夹具，非 9B）

1. **实际首 token 配对**：同一原 `FixtureBackend`、固定输入 `neutral scene`（输入 ID 长度 13、ID 摘要相同）、固定步数 4、同温度/top-p 参数；仅采样 seed 不同得到不同首 token：
   - seed 73001：output_ids `[123,39,75,122]`，首 token **123**。
   - seed 1：output_ids `[76,115,15,121]`，首 token **76**。
   - 两者 step1 回调类型均为 `generated_token_feedback`，step1 hidden 逐元素完全相同（SHA-256 同为 `c9381b127b38…`，输入 L2 同为 2.243601289769555），冻结 SNN 场景后摘要同为 `bc99bfad112b…`、step1 后摘要同为 `828aa01eab13…`、step1 trace L2 同为 0、spikes 同为 0。
   - **结论**：该夹具首采样 token 的值不进入 step1 hidden/SNN 状态（FixtureBackend `_hidden` 只看输入与步数）。r2 中“首 token 进入 step1”的手写 True 不能作为内容反馈证据；r1/r2 观察到的 normal/cut/scrambled 摘要差异来自步数/输入处理差异，不是首 token 内容。非 9B，外推真实语言模型不成立。
2. **审核器篡改（同一原夹具最小运行副本，带原 probe 前缀记录）**：
   - 原样基线：`invariants_ok=true`，错误 0，probe 存在且 `probe_invariants_ok=true`。
   - 仅改 `first_generation` 的 `output_text` 与 `output_ids`（不改 prompt、长度保持、旧 `output_sha256`/旧摘要保留）：`invariants_ok=true`，错误 0，**未检出**（`changed_output_detected_as_invariant_error=false`）；说明原审核器不重算输出内容摘要，只要 prompt/旧摘要一致即可通过。
   - 阳性对照：仅把 `output_sha256` 改错、输出内容不动：`invariants_ok=false`，错误 1 条 `probe: normal: probe prefix first output hash mismatch`；摘要不一致可被原审核器检出。
3. **真实后端静态核对**：只读检查 `reentry/model_entry.py` 显示：`step_ids = torch.tensor([[int(next_token)]]...)`（行 387）、`generated.append(int(next_token))`（行 421）、scene/generated 类型标记（行 406）、`on_step(captured.pop("hidden"), step, input_kind)`（行 408）。真实后端代码路径会把上一采样 token 作为下一步输入；**未执行**本地 CPU 微型语言模型（未识别/未获提供本地微型模型资产，未下载、未调参），因此该项标未测，FixtureBackend 不等于真实模型。

## 四、对研究问题的直接回答与反例

- 在低残差人工门控条件下，**决定是否再参与的不只是记忆向量**：向量、投影、能量、锚点方向任一改变即可改变原 `step_tick` 同一拍通过/不通过；同一输入向量与候选下仅反转锚点并重算投影即可使调用变为不调用（11 个条件：向量 3、投影 3、能量 2、锚点 3，4 个调用、7 个未调用。部分条件共用相同基准，均非自然状态，不宣称个体能力）。
- **同内容历史下仅换门控确实可改变实验结果**（硬件/软件连线层面已证）；因此不能用“有旧想法/有旧记忆”直接推出自主再关注，也不能把人工门控结果当自然个体偏好。
- **材料重新送出可完全由调度/残差造成**：高残差固定历史在模拟回答均为空时仍 9/80 周期重播同一对材料，且假接收端每次确实收到相同两条材料；每次仍有环境文字输入，不能当作无提醒重访。
- **历史 12 条 L18 安静召回不是 12 次重复给过**：19 个 surfaced 实例中只有 9 个此前确实送达，10 个是首次送达；安静行 4140 与过滤行 128 不是调用；失败 14 次另计且不混入已验证送达。
- **解析器反例**：18706 所用解析器仍接受代码围栏 M05、多行 M11 与 M07 撤销标记，且拒绝 M03 的 `delegate_external`；与 r1 解析器不一致。
- **审核器反例**：原审核器检不出同长度 `output_text`/`output_ids` 篡改（旧摘要保留时 0 错误），只能检出摘要/前缀不一致；不能只凭 `invariants_ok=true` 证明输出未被改动。
- **夹具反例**：不同首 token 的 step1 hidden 与 SNN 摘要完全相同，FixtureBackend 首步反馈与 token 内容脱钩；r2 的 `first_token_enters_step1_feedback=true` 是手写声明，已由本实验证伪为内容证据（结构上 step1 回调存在，但不依赖 token 值）。

## 五、失败/未测与缺口

- 真实后端 CPU 微型模型未测：无已提供/已识别本地微型语言模型资产，不下载、不调参；仅留静态代码行证据。无真实 9B/GPU 运行。
- 门控配对、24/25 边界、高残差空反馈均为临时库/假 T4/合成夹具的隔离连线检查；人工状态已标，不是自然个体经历或自主目的证据；边界测试使用自定义方向嵌入仅验证原 `[-24:]` 切片与 `_l18_quiet_recall` 行为，不证明真实语义向量分布。
- 快照只有已备份只读数据；原库/活体未触碰；本地采集程序只核对备份摘要中的大小、版本和计数，未对原个体做任何写操作。Colab 未查询（本批无授权新增）；未生成新盲包。
- 所有原始失败/未测保留在 JSON 与上表；未覆盖 `diagnostics/` 以外采集文件，r1/r2 封存不动。交还写入权。
