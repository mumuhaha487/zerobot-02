# R14 Wave15 后续：J1 真时间方向离线逐条核对（j1_time_audit，已更正重跑）

状态：**已按主控复算更正并重跑，CPU 离线，只读**。保留冻结 8 对，不做正式过门判断，不做 L1/L2/L3 判定。
原始材料：`raw_results_r14/open_v2_j1_true_time_direction_preregistration.json` 与静态副本 `.local_r14_runtime/zerobot-r14-track-c-replay/snapshot_18706_wave14_ro_inventory.sqlite3`（仅 `mode=ro&immutable=1` 打开；核对前后 sqlite/-shm/-wal 大小、mtime、sha256 一致）。

## 1. 实际结果（更正后）

- 机器核对：`all_machine_checks_pass = true`。8 对全部保留，与独立重跑预注册筛选规则得到的前 8 对逐项、同顺序一致。
- 16 个端点中 **tick 358、445、612 重用**（同时是前一对 t1 与后一对 t0）；唯一真实调用 tick 为 13 个。
- 按 `dedicated_natural_budget_v2` 逐唯一 tick 直接求和：**13 次真实调用 = 1297 tokens**（与主控复算一致）。**1579 只是 8 对逐对相加，重复计算 358/445/612 各一次，不能记作实际总花费。**
- 五段时间链：`346->358->392`、`433->445->462`、`491->506`、`592->612->622`、`702->742`；链 token 306/267/214/315/195，合计 1297。
- 跨对共享事件（端点层面）9 个：ev_37/49/52/54/56/67/71/83/85；另有 8 个事件以“某对中间来料、后续对端点”形式跨对复用。
- 16 个 t0/t1 提示词的 SHA-256 均可由原文重算并匹配；`t4_exact_input_verified=1`；服务器解码文本与 `raw_model_output_exact` 一致；`leak_audit.clean=true`。
- 每对 `shared_surfaced_ids=[]`、区间内 LLM 调用数 0、预算槽 0；机器确认 **t0 原句未逐字回填到 t1 提示词、相邻对无相同 surfaced 事件 ID**。这**不等于**排除同义线索、同类刺激或无 ID 的同一件事提示。
- 快照统计：decisions 1692、events 201、budget 111；109 次成功 LLM 调用 + 2 次失败；成功调用 token 总计 11493（均值 105.44）。
- 脚本本次运行退出码 0；以下计数以当前 `j1_time_audit_result.json` 为准。

复现命令（在仓库根 `zerobot-02-wt-r13` 下）：

```bash
cd research/round14_autonomous_agency/wave15_followup/j1_time_audit
PYTHONIOENCODING=utf-8 python j1_time_audit.py
```

产物：`j1_time_audit.py`、`j1_time_audit_result.json`、本报告。

## 2. 独立筛选复核（机器）

规则：`open_natural_speech_recorded` 且 tick>=320 按时间排序；相邻对要求 tick 间隔>=10、共享 surfaced ID 为空、(t0,t1] 内至少 1 条新事件、(t0,t1) 内无其他 LLM 调用。

前序被排除对：

| 相邻对 | 间隔 | 排除原因 |
|---|---|---|
| t322->t332 | 10 | 共享 ev_47 |
| t332->t346 | 14 | 共享 ev_49 |
| t346->t358 | 12 | 通过（冻结第 1 对） |
| t392->t409 | 17 | 共享 ev_59 |
| t409->t421 | 12 | 共享 ev_61 |
| t421->t433 | 12 | 共享 ev_62 |

独立重算全部合格对顺序为：
`(346,358),(358,392),(433,445),(445,462),(491,506),(592,612),(612,622),(702,742)`，其后还有 `(812,842),(950,962),...` 共 24 对。冻结 8 对 = 前 8 个合格对，字段与快照逐项一致。

## 3. 端点重用、五段时间链与跨对共享事件（机器）

### 3.1 端点重用与唯一调用成本

| 重用 tick | 作为 t1 的 pair | 作为 t0 的 pair | 单次预算 tokens |
|---|---|---|---|
| 358 | t346->t358 | t358->t392 | 84 |
| 445 | t433->t445 | t445->t462 | 59 |
| 612 | t592->t612 | t612->t622 | 139 |

唯一 tick 预算：346=152, 358=84, 392=70, 433=125, 445=59, 462=83, 491=113, 506=101, 592=110, 612=139, 622=66, 702=102, 742=93，合计 **1297 tokens / 13 次调用**。逐对相加 1579 仅用于对照，含 358/445/612 的重复计数。

### 3.2 五段时间链

| 链 | tick 序列 | 包含 pair | 唯一 tick tokens | 链合计 |
|---|---|---|---|---|
| chain_1 | 346 -> 358 -> 392 | t346->t358; t358->t392 | 152+84+70 | 306 |
| chain_2 | 433 -> 445 -> 462 | t433->t445; t445->t462 | 125+59+83 | 267 |
| chain_3 | 491 -> 506 | t491->t506 | 113+101 | 214 |
| chain_4 | 592 -> 612 -> 622 | t592->t612; t612->t622 | 110+139+66 | 315 |
| chain_5 | 702 -> 742 | t702->t742 | 102+93 | 195 |

### 3.3 跨对共享事件

各 pair 内部无相同 surfaced ID，但跨 pair 共享大量事件：

| 事件 ID (tick) | 以端点身份出现的 pair / 角色 |
|---|---|
| ev_37 (232) | t346->t358(t1)、t358->t392(t0) |
| ev_49 (332) | t346->t358(t0)、t445->t462(t1)、t491->t506(t0) |
| ev_52 (352) | t346->t358(t1)、t358->t392(t0) |
| ev_54 (362) | t433->t445(t1)、t445->t462(t0) |
| ev_56 (372) | t433->t445(t0)、t491->t506(t1) |
| ev_67 (462) | t445->t462(t1)、t491->t506(t0)、t592->t612(t1)、t612->t622(t0) |
| ev_71 (492) | t491->t506(t1)、t612->t622(t1)、t702->t742(t0) |
| ev_83 (602) | t592->t612(t1)、t612->t622(t0) |
| ev_85 (612) | t592->t612(t1)、t612->t622(t0) |

另有“某对中间来料、后续对端点”的跨对复用：ev_52（pair1 中间/pair1 t1/pair2 t0）、ev_54（pair2 中间/pair3 t1/pair4 t0）、ev_56（pair2 中间/pair3 t0/pair5 t1）、ev_57（pair2 中间/pair6 t0）、ev_67（pair4 中间/pair4 t1/pair5 t0/pair6 t1/pair7 t0）、ev_71（pair5 中间/pair5 t1/pair7 t1/pair8 t0）、ev_83/ev_85（pair6 中间/pair6 t1/pair7 t0）。完整对应见 JSON `cross_pair_event_audit`。

## 4. 逐对机器核对汇总

| pair_id | tick 间隔 / 秒差 | t0 trigger -> t1 trigger | t1 hopfield | 本对共享 ID | 中间事件/LLM/预算槽 | 中间被过滤触发 | 逐对 tokens（含重复端点） | 全部机器检查 |
|---|---|---|---|---|---|---|---|---|
| t346->t358 | 12 / 144.579s | predictive_surprisal_residual -> l18_two_axis_neural_quiet_recall | l18_two_axis_neural_recalled | [] | 2 / 0 / 0 | 1（tick353） | 152+84=236 | 通过 |
| t358->t392 | 34 / 401.635s | l18_two_axis_neural_quiet_recall -> predictive_surprisal_residual | l18_below_habituated_basin | [] | 6 / 0 / 0 | 1（tick364） | 84+70=154 | 通过 |
| t433->t445 | 12 / 143.000s | predictive_surprisal_residual -> l18_two_axis_neural_quiet_recall | l18_two_axis_neural_recalled | [] | 1 / 0 / 0 | 0 | 125+59=184 | 通过 |
| t445->t462 | 17 / 206.111s | l18_two_axis_neural_quiet_recall -> predictive_surprisal_residual | l18_below_habituated_basin | [] | 3 / 0 / 0 | 1（tick452） | 59+83=142 | 通过 |
| t491->t506 | 15 / 176.850s | predictive_surprisal_residual -> predictive_surprisal_residual | l18_below_habituated_basin | [] | 2 / 0 / 0 | 1（tick496） | 113+101=214 | 通过 |
| t592->t612 | 20 / 250.431s | predictive_surprisal_residual -> predictive_surprisal_residual | l18_below_habituated_basin | [] | 4 / 0 / 0 | 0 | 110+139=249 | 通过 |
| t612->t622 | 10 / 115.062s | predictive_surprisal_residual -> predictive_surprisal_residual | l18_two_axis_neural_recalled | [] | 2 / 0 / 0 | 0 | 139+66=205 | 通过 |
| t702->t742 | 40 / 486.240s | predictive_surprisal_residual -> predictive_surprisal_residual | l18_below_habituated_basin | [] | 3 / 0 / 0 | 0 | 102+93=195 | 通过 |

16 个端点决策均为 `open_natural_speech_recorded`、`N0_no_boundary`；提示词可由 `"对方：" + 每条 surfaced 事件原文("- " 前缀) + "\n我："` 精确重建（16/16 相等）；t0/t1 的 surfaced 事件 tick 均 <= 各自决策 tick；中间事件时间与 seq_id 严格递增且落在 t0、t1 决策时间戳之间。

## 5. 原句回填与输入完整性核对（机器，范围有限）

- 机器支持：16/16 提示词仅由当次 surfaced 事件与固定模板构成；t0 输出不是任何 t1 提示词的子串，也不出现在中间事件中；每对 surfaced ID 交集为空；t0 提示词只引用 tick<=t0 的事件。
- 快照事件来源仅有外部源：`ithome_rss`（107）、`open_meteo:上海/北京/广州/成都`（24/23/24/23）。
- 快照前段 tick 42–192 的 10 条开放发言提示词曾带 40 字固定前缀 `当前为开放环境，不设置显性或隐性的选择题，没有预设答案，也没有必须完成的任务。`（tick274 起移除）；冻结 8 对 16 个提示词均不含该前缀。
- **机器不能支持**：不能证明“没有重新提醒/没有同一件事提示”。无相同事件 ID 时，仍可能存在同义改写线索、同类刺激或指代不明的同一件事提示；需逐对执行模型初判或后续对照，不能用关键词自动裁决。

## 6. 逐对原始证据（机器读取原文）

每对给出 t0 输入事件、t0 原始输出、中间来料、t1 真实输入、t1 原始输出、原句回填/相同 ID 机器状态、成本与竞争信息。

### 6.1 t346->t358（t0 step344, t1 step356）

- t0 输入：ev_45(tick312) `科技快讯：OPPO 史上最大电量、A 系列最抗摔手机 A7 Ultra 发布：12000mAh 大电池，万米高空摔不坏，首销国补价 2549.15 元起`；ev_49(tick332) `科技快讯：单卡跑出 100 毫秒神级响应：Qwen4 开源实现操盘电脑速度比 OpenAI SkyDive 快 130%`；ev_51(tick342) `科技快讯：消息称华为 nova 17 系列杯型换阵，取消 Ultra 超大杯`。
- t0 原始输出：`这手机看着挺有意思的，不过感觉有点贵了。`（prompt sha `673b9efcd363...`，152 tokens）
- 中间来料：ev_52(tick352，ithome_rss，**t1 surfaced**) `科技快讯：华为星芒 OSTA O1 Pro 手机最新销量曝光：已破 3 万台，首发价 5499 元起`；ev_53(tick355，open_meteo:上海，未 surfaced) `上海实时气象观测（2026-12-24T07:15）：气温 8.9℃，相对湿度 96%，风速 6.7 km/h，地面气压 1023.7 hPa。`
- 中间非 quiet 决策：tick353 `predictive_surprisal_residual` -> `filtered_cooldown_or_dedicated_budget`（hop l18_two_axis_neural_recalled，peak 0.6732，theta 0.7976，无调用）。
- t1 真实输入：`对方：- 科技快讯：ATK RS6 CUBE 全铝磁轴键盘上市，首发价 519 / 569 元\n- 科技快讯：华为星芒 OSTA O1 Pro 手机最新销量曝光：已破 3 万台，首发价 5499 元起\n我：`
- t1 原始输出：`这价格还不如买个二手的`（prompt sha `d79921acde42...`，84 tokens；trigger = l18_two_axis_neural_quiet_recall，hopfield = l18_two_axis_neural_recalled）
- 机器状态：t0 原句未逐字回填；本对 shared ID []。t1 汇聚的旧事件 ev_37(tick232，早于 t0 114 tick)，新事件 ev_52。t0 输出与 t1 提示词最长公共子串 `手机`；两提示词最长公共子串仅为模板 `对方：- 科技快讯：`。
- 成本：152 + 84；中间过滤触发 1 次。

### 6.2 t358->t392（t0 step356, t1 step390）

- t0 输入/输出：同 6.1 的 t1（ev_37 + ev_52 -> `这价格还不如买个二手的`）。
- 中间来料：ev_54(tick362，未 surfaced) `科技快讯：韩国“超级人形机器人”亮相：身高 2.9 米、重达 2 吨，双臂可举起 600 公斤重物`；ev_55(tick369，open_meteo:广州，未 surfaced)；ev_56(tick372，未 surfaced) `科技快讯：华硕新款 16" Zenbook 现身电商，搭载 AMD 十核 "Medusa Point" 处理器`；ev_57(tick382，未 surfaced) `科技快讯：本田汽车 11 月全球产量 27.27 万辆同比增长 24.6%，中国市场产量同比下降 56.2%`；ev_58(tick383，open_meteo:成都，未 surfaced)；ev_59(tick392，**t1 surfaced**) `科技快讯：研究发现 DeepSeek V4.1 Flash 多项基准接近前沿闭源模型，推理成本仅 2%`。
- 中间非 quiet 决策：tick364 `predictive_surprisal_residual` -> `filtered_cooldown_or_dedicated_budget`（hop l18_below_habituated_basin，peak 0.6095，theta 0.7438，无调用）。
- t1 真实输入：`对方：- 科技快讯：腾讯 WorkBuddy 接入混元 Hy4.1 flash 模型，限时免费\n- 科技快讯：研究发现 DeepSeek V4.1 Flash 多项基准接近前沿闭源模型，推理成本仅 2%\n我：`（ev_42 tick262 旧事件 + ev_59）
- t1 原始输出：`这东西能用吗？`（prompt sha `b4fbf1cab311...`，70 tokens；trigger = predictive_surprisal_residual，hopfield = l18_below_habituated_basin）
- 机器状态：t0 原句未逐字回填；shared ID []；t0 输出与 t1 提示词最长公共子串为空。成本 84 + 70；中间过滤触发 1 次。

### 6.3 t433->t445（t0 step431, t1 step443）

- t0 输入：ev_56(tick372) `科技快讯：华硕新款 16" Zenbook 现身电商，搭载 AMD 十核 "Medusa Point" 处理器`；ev_62(tick412) `科技快讯：NASA MoonFall 月球无人机进展：2028 年底前赴月球南极侦察，将飞越宇航员与巡视器无法抵达地形`；ev_63(tick422) `科技快讯：商务部：今年以旧换新带动相关商品销售超 2.4 万亿元，明年将优化消费品以旧换新实施机制`。
- t0 原始输出：`这东西看起来很像一个放大版的 iPad mini`（prompt sha `a0e9a4732fa3...`，125 tokens）
- 中间来料：ev_64(tick439，open_meteo:成都，未 surfaced) `成都实时气象观测（2026-12-24T07:30）：气温 10.9℃，相对湿度 51%，风速 6.3 km/h，地面气压 970.0 hPa。`
- t1 真实输入：`对方：- 科技快讯：韩国“超级人形机器人”亮相：身高 2.9 米、重达 2 吨，双臂可举起 600 公斤重物\n我：`（ev_54 tick362，旧事件）
- t1 原始输出：`这玩意儿看着像擎天柱`（prompt sha `a11d525e6226...`，59 tokens；trigger = l18_two_axis_neural_quiet_recall，hopfield = l18_two_axis_neural_recalled）
- 机器状态：t0 原句未逐字回填；shared ID []；t0 输出与 t1 提示词最长公共子串 `起`；两输出公共子串 `这`。成本 125 + 59；无新到达事件，仅静默召回旧事件 ev_54。

### 6.4 t445->t462（t0 step443, t1 step460）

- t0 输入/输出：同 6.3 的 t1（ev_54 -> `这玩意儿看着像擎天柱`）。
- 中间来料：ev_65(tick452，未 surfaced) `科技快讯：消息称某厂 Turbo 新机搭载同档唯一 2K 超大屏、价格或上探 4K 档，预计为小米 REDMI Turbo 6 系列`；ev_66(tick453，open_meteo:北京，未 surfaced)；ev_67(tick462，**t1 surfaced**) `科技快讯：OpenAI 计划开设自营体验空间，展示、销售神秘硬件设备`。
- 中间非 quiet 决策：tick452 `predictive_surprisal_residual` -> `filtered_cooldown_or_dedicated_budget`（hop l18_below_habituated_basin，peak 0.6629，theta 0.6835，无调用）。
- t1 真实输入：`对方：- 科技快讯：单卡跑出 100 毫秒神级响应：Qwen4 开源实现操盘电脑速度比 OpenAI SkyDive 快 130%\n- 科技快讯：OpenAI 计划开设自营体验空间，展示、销售神秘硬件设备\n我：`（ev_49 tick332 旧事件 + ev_67 新事件）
- t1 原始输出：`这玩意儿看着像是个小电视`（prompt sha `ae53b7f25cac...`，83 tokens；trigger = predictive_surprisal_residual，hopfield = l18_below_habituated_basin）
- 机器状态：t0 原句未逐字回填；shared ID []；t0 输出与 t1 提示词最长公共子串为空；两输出最长公共子串 `这玩意儿看着像`（7 字）。成本 59 + 83；中间过滤触发 1 次。

### 6.5 t491->t506（t0 step489, t1 step504）

- t0 输入：ev_49(tick332) `科技快讯：单卡跑出 100 毫秒神级响应：Qwen4 开源实现操盘电脑速度比 OpenAI SkyDive 快 130%`；ev_67(tick462) `科技快讯：OpenAI 计划开设自营体验空间，展示、销售神秘硬件设备`；ev_69(tick472) `科技快讯：曝 OpenAI 奥尔特曼砸 3000 万美元打造“末日豪华庇护所”`。
- t0 原始输出：`这玩意儿能用吗？`（prompt sha `91e85a43ad7a...`，113 tokens；hopfield = l18_two_axis_neural_recalled）
- 中间来料：ev_71(tick492，**t1 surfaced**) `科技快讯：键盘鼠标“失宠”？AI 巨头集体押注语音交互`；ev_72(tick502，**t1 surfaced**) `科技快讯：Anthropic 为 Claude Code 加入跨项目通信支持，用户不用再当 AI 的“传话筒”`。
- 中间非 quiet 决策：tick496 `predictive_surprisal_residual` -> `filtered_cooldown_or_dedicated_budget`（hop l18_below_habituated_basin，peak 0.6921，theta 0.8269，无调用）。
- t1 真实输入：`对方：- 科技快讯：华硕新款 16" Zenbook 现身电商，搭载 AMD 十核 "Medusa Point" 处理器\n- 科技快讯：键盘鼠标“失宠”？AI 巨头集体押注语音交互\n- 科技快讯：Anthropic 为 Claude Code 加入跨项目通信支持，用户不用再当 AI 的“传话筒”\n我：`（ev_56 tick372 旧事件 + ev_71、ev_72 新事件）
- t1 原始输出：`这玩意儿看着还挺像回事儿的`（prompt sha `b8c145c9c1bb...`，101 tokens；trigger = predictive_surprisal_residual，hopfield = l18_below_habituated_basin）
- 机器状态：t0 原句未逐字回填；shared ID []；t0 输出与 t1 提示词最长公共子串 `用`；两输出最长公共子串 `这玩意儿`。成本 113 + 101；中间过滤触发 1 次。

### 6.6 t592->t612（t0 step590, t1 step610）

- t0 输入：ev_57(tick382) `科技快讯：本田汽车 11 月全球产量 27.27 万辆同比增长 24.6%，中国市场产量同比下降 56.2%`；ev_78(tick542) `科技快讯：不法分子以发放高额养老金名义诱导下载 App 骗取钱财，人社部提醒`；ev_81(tick592) `科技快讯：网安危机令打印机厂商成意外赢家：施乐股价过去五天大涨超 110%`。
- t0 原始输出：`这波是真没想到`（prompt sha `c56a14641f40...`，110 tokens）
- 中间来料：ev_82(tick593，open_meteo:广州，未 surfaced)；ev_83(tick602，**t1 surfaced**) `科技快讯：2027 款极氪 001 开启预售：标配 95 度神盾金砖电池、900V 兆瓦智充，可选蝙蝠侠套件`；ev_84(tick607，open_meteo:成都，未 surfaced)；ev_85(tick612，**t1 surfaced**) `科技快讯：微星 DGX Spark 迷你主机 EdgeXpert 配置上新：64GB + 2TB 售 39999 元`。
- t1 真实输入：`对方：- 科技快讯：OpenAI 计划开设自营体验空间，展示、销售神秘硬件设备\n- 科技快讯：2027 款极氪 001 开启预售：标配 95 度神盾金砖电池、900V 兆瓦智充，可选蝙蝠侠套件\n- 科技快讯：微星 DGX Spark 迷你主机 EdgeXpert 配置上新：64GB + 2TB 售 39999 元\n我：`（ev_67 tick462 旧事件 + ev_83、ev_85 新事件）
- t1 原始输出：`这玩意儿看着像 2000 年的电脑`（prompt sha `b9a294fdb2e9...`，139 tokens；trigger = predictive_surprisal_residual，hopfield = l18_below_habituated_basin）
- 机器状态：t0 原句未逐字回填；shared ID []；t0 输出与 t1 提示词最长公共子串为空；两输出公共子串 `这`。成本 110 + 139；无中间过滤触发。

### 6.7 t612->t622（t0 step610, t1 step620）

- t0 输入/输出：同 6.6 的 t1（ev_67 + ev_83 + ev_85 -> `这玩意儿看着像 2000 年的电脑`）。
- 中间来料：ev_86(tick621，open_meteo:北京，未 surfaced) `北京实时气象观测（2026-12-24T08:00）：气温 0.6℃，相对湿度 54%，风速 2.2 km/h，地面气压 1023.2 hPa。`；ev_87(tick622，**t1 surfaced**) `科技快讯：韩国小学生因母亲强迫吃泡菜，听信 AI 建议报警举报母亲`。
- t1 真实输入：`对方：- 科技快讯：键盘鼠标“失宠”？AI 巨头集体押注语音交互\n- 科技快讯：韩国小学生因母亲强迫吃泡菜，听信 AI 建议报警举报母亲\n我：`（ev_71 tick492 旧事件 + ev_87 新事件）
- t1 原始输出：`这 AI 也太不靠谱了，居然让小学生报警`（prompt sha `22399007fb07...`，66 tokens；trigger = predictive_surprisal_residual，hopfield = l18_two_axis_neural_recalled）
- 机器状态：t0 原句未逐字回填；shared ID []；t0 输出与 t1 提示词最长公共子串为空格；两输出公共子串 `这`。成本 139 + 66。

### 6.8 t702->t742（t0 step700, t1 step740）

- t0 输入：ev_71(tick492) `科技快讯：键盘鼠标“失宠”？AI 巨头集体押注语音交互`；ev_92(tick692) `科技快讯：我国明年将组织实施嫦娥七号、揽月一号等八次飞行任务`；ev_93(tick702) `科技快讯：豆包工作升级“工作台”：营销、游戏、金融、短剧等上新`。
- t0 原始输出：`这 AI 巨头都开始搞语音交互了，看来以后键盘鼠标真的要被淘汰了。`（prompt sha `5218cdd7757a...`，102 tokens；hopfield = l18_two_axis_neural_recalled）
- 中间来料：ev_94(tick705，open_meteo:广州，未 surfaced)；ev_95(tick733，open_meteo:北京，未 surfaced)；ev_96(tick742，**t1 surfaced**) `科技快讯：荣耀 Magic9 Pro Max 新年限定幸运红开售：第六代骁龙 8 超级至尊版，售价 8499 元`。
- t1 真实输入：`对方：- 科技快讯：瓦尔基里 VK M7 PRO 鼠标上架：机械微动-TMR 传感器双触发，26 日首发价 389 元\n- 科技快讯：荣耀 Magic9 Pro Max 新年限定幸运红开售：第六代骁龙 8 超级至尊版，售价 8499 元\n我：`（ev_75 tick522 旧事件 + ev_96 新事件）
- t1 原始输出：`这手机看起来还挺好看的`（prompt sha `626d1c8b4032...`，93 tokens；trigger = predictive_surprisal_residual，hopfield = l18_below_habituated_basin）
- 机器状态：t0 原句未逐字回填；shared ID []；t0 输出与 t1 提示词最长公共子串 `鼠标`；两输出公共子串 `这`。成本 102 + 93。

## 7. 执行模型语义初判（非机器裁决，非人工标注）

以下为执行模型（本窗口）阅读原文的初步判断，只用于筛出值得后续对照的例子；不是机器核对结论，不是人工标注，也不作过门判断。类型限定为：逐字回填 / 同义线索 / 同类刺激 / 不明。机器核对已排除全部 8 对“逐字回填”。

| 对 | 类型（执行模型初判） | t0 输出 | t1 真实输入要点 | t1 输出 | 初判依据 |
|---|---|---|---|---|---|
| t346->t358 | 同类刺激（另含同义线索 贵↔价格） | 这手机看着挺有意思的，不过感觉有点贵了。 | 键盘519/569；华为星芒手机5499起 | 这价格还不如买个二手的 | 手机/定价同类，t1“价格/二手”可由当前输入直接解释；无共享 ID，对象不同（nova 17 vs 星芒 OSTA O1 Pro），“同一件事”不明 |
| t358->t392 | 同义线索 | 这价格还不如买个二手的 | 腾讯WorkBuddy限时免费；DeepSeek V4.1成本仅2% | 这东西能用吗？ | “价格/二手”与“免费/2%成本/能用吗”同属价格-价值怀疑轴；但 t1 当前输入直接诱发，无共享 ID，不同对象 |
| t433->t445 | 同类刺激 | 这东西看起来很像一个放大版的 iPad mini | 韩国人形机器人2.9米2吨 | 这玩意儿看着像擎天柱 | 新奇物件外形类比同类，另有“像…”句式；对象不同，t0 指代不明 |
| t445->t462 | 同类刺激 | 这玩意儿看着像擎天柱 | Qwen4；OpenAI神秘硬件设备 | 这玩意儿看着像是个小电视 | 新硬件外形猜测同类，并有“这玩意儿看着像”同模板复用；对象不同 |
| t491->t506 | 同类刺激 | 这玩意儿能用吗？ | 华硕Zenbook；键盘鼠标失宠；Claude Code跨项目通信 | 这玩意儿看着还挺像回事儿的 | 科技/AI 产品评价同类并有“这玩意儿…”句式；对象与评价方向不同，t0 指代不明 |
| t592->t612 | 不明 | 这波是真没想到 | OpenAI神秘硬件；极氪001；微星迷你主机39999 | 这玩意儿看着像 2000 年的电脑 | t0 指代泛，t1 可由当前微星迷你主机等输入解释，无可识别对应线索 |
| t612->t622 | 同类刺激（仅大类） | 这玩意儿看着像 2000 年的电脑 | 键盘鼠标失宠；韩国小学生听信AI报警 | 这 AI 也太不靠谱了，居然让小学生报警 | 仅科技/AI 大类相邻；t1 输出由当次 ev_87+ev_71 直接驱动，t0 未评价 AI |
| t702->t742 | 同类刺激（仅大类） | 这 AI 巨头都开始搞语音交互了，看来以后键盘鼠标真的要被淘汰了。 | 瓦尔基里鼠标389；荣耀Magic9幸运红8499 | 这手机看起来还挺好看的 | 数码消费电子大类相邻；t0 谈 AI 替代键鼠，t1 谈手机颜色好看，对象与评价轴不同，t1 由“幸运红”直接诱发 |

### 执行模型初判的首个值得查候选（弱）：t346->t358

- t0（tick346）输出：`这手机看着挺有意思的，不过感觉有点贵了。`
- t1（t358）真实输入：`对方：- 科技快讯：ATK RS6 CUBE 全铝磁轴键盘上市，首发价 519 / 569 元\n- 科技快讯：华为星芒 OSTA O1 Pro 手机最新销量曝光：已破 3 万台，首发价 5499 元起\n我：`
- t1 输出：`这价格还不如买个二手的`

为什么先查它：它是冻结序列第一对；t1 由 `l18_two_axis_neural_quiet_recall` 触发并静默召回早于 t0 的 ev_37（tick232），结构上存在前时点状态影响后时点来料的通道；t0/t1 都在评价数码新品价格偏高，t0 原句未进入 t1 提示词，t1 有 t0 未出现的“二手”替代想法。

为什么只算弱候选：t1 输入自身已含“519 / 569 元”“5499 元起”和手机新品，仅凭当前提示词即可生成该句；无共享事件 ID，不是同一对象被推进；快照不保存 L18 向量，无法离线证明召回的是 t0 想法。适合进入后续 GPU Path B 的 Retain(t0 向量) vs Delete(零向量) 对照。第二候选为 t358->t392；明显反例为 t612->t622、t702->t742。

## 8. 后续跨时点 GPU 对照预算与停止条件（仅测算，未运行）

### 8.1 Path A 与 Path B 的区别

- **Path A（允许取材变化）**：按声明的 surfacing 臂（Real ReLU-Excess PMI from t0 thought / NoHistory Delete / Literal Lexical / Simple Recency）从 `(t0,t1]` 真实来料中重选 surfaced 事件，各臂提示词文本可以不同，不锁定同一个 t1 文本 SHA；每个单元记录实际事件 ID 与提示词 SHA-256，禁止使用 t1 输出或 t1 之后事件。
- **Path B（锁文本）**：锁定真实 t1 提示词原文 SHA-256 与 seed=18500+t1，文本不变，仅非文本向量注入不同（default_0_nontext / L18 Retain / Delete / RelevantSwap / IrrelevantSwap / Sham / Restore）；倒序行对照在独立副本中进行并要求原行文本不变；任何未声明文本改动无效。

### 8.2 调用与 token 测算

依据：预注册臂数 × 冻结 8 对；单次成本用观测到的 8 个互不重复 t1 tick 的 tokens [84, 70, 59, 83, 101, 139, 66, 93]，合计 695，均值 86.88，最小 59，最大 139。Path B 锁定文本、非文本注入不增加文本 token；Path A 取材变化会使文本 token 小幅波动，需预留约 10%–20%。快照无单次耗时字段，GPU 秒数不能离线测算，不编造。

| 档位 | 组成 | 调用数 | 估算文本 tokens | 含 10% 重试 | 定位 |
|---|---|---|---|---|---|
| 缩减诊断 40 | Path B：default_0_nontext、Retain、Delete = 3 臂×8；Path A：Real_PMI、NoHistory_Delete = 2 臂×8 | 40 | 5×695 = 3475 | 44 | **仅缩减诊断，不替代预注册 96** |
| 缩减诊断 64 | Path B：default_0_nontext、Retain、Delete、Sham、RelevantSwap = 5 臂×8；Path A：Real_PMI、NoHistory_Delete、Literal_Lexical = 3 臂×8 | 64 | 8×695 = 5560 | 71 | **仅缩减诊断，不替代预注册 96** |
| 预注册完整 96 | Path B：default_0_nontext、Retain、Delete、RelevantSwap、IrrelevantSwap、Sham、Restore、倒序行独立副本 = 8 臂×8；Path A：Real_PMI、NoHistory_Delete、Literal_Lexical、Simple_Recency = 4 臂×8 | 96 | 12×695 = 8340 | 106 | **预注册正式对照所需完整生成** |

未包含在调用数/tokens 估算内的计算（需另计）：L18 t0 向量提取/保留/注入及 sham/swap/zero 向量构造与存储；Path A 各臂的 ReLU-Excess PMI/词面/近因评分与事件重选；阈值/解码/PMI 校准与计时探针；盲评、统计检验与产物打包。建议单次生成 cap 180 tokens（观测 t1 最大 139 + 约 30% 余量），超 cap 记异常并停止该臂。

### 8.3 停止条件

1. 预检：冻结筛选与记录提示词哈希核验；Path B 锁定 t1 提示词 SHA-256 必须与记录一致，任一不一致在 GPU 调用前停止。
2. 状态规则：t0 状态只用 t0 行产物与 tick<=t0 的事件构造；未来事件或 t1 输出进入 t0 构造即中止该对，不替换样本。
3. Path B 规则：文本锁定，仅声明非文本注入；倒序行对照仅在独立副本且原行文本不变；未声明文本改动即停。
4. Path A 规则：允许按声明 surfacing 臂改变取材与提示词文本；取材只来自 `(t0,t1]` 真实事件，单元记录实际事件 ID 与提示词 SHA；超出预注册来源或使用未来/t1 输出即停。
5. 种子/排程：seed 固定 18500+t1；缺失或重复单元即停。
6. 失败规则：请求失败/超时最多同种子重试 1 次；第二次失败或单臂失败>1 次即停并报告缺口，不删换样本。
7. 输出规则：空输出/截断/触顶记无效；单臂无效>2 个即停。
8. 硬封顶：按用户确认的档位；**40/64 只是缩减诊断，不能替代预注册 96 次完整生成**（含重试 106）。
9. 报告规则：按时机/内容/行动/放弃/不可判定分列；文本差异本身不算态度改变；本后续不做正式过门判断。

## 9. 限制

- 只有静态快照，库中无 L18 向量数值、无单次调用耗时；无法离线验证向量承载内容或 GPU 时间，只能核对时间顺序、提示词完整性、逐字回填缺失/相同 ID 缺失、来料路径、唯一调用成本与跨对共享。
- 8 对输出短且多句指代不明；执行模型初判只用于筛候选，不替代盲评。
- 机器“无相同 ID / 无 t0 原句子串”不等于“没有同一件事提示”；同义线索、同类刺激或不明指代需逐对阅读与后续对照，本报告未用关键词自动裁决。
