# Items 5–8：经历流向、中文与编码审计、三策略检索与开口触发记录（MEMORY_FLOW_AND_WAKE_AUDIT）

> 数据来源：`raw_results_r12/items_5_6_7_memory_flow.json`、`raw_results_r12/items_5_7_clean_checkpoint_control.json`、`raw_results_r12/item8_wake_triggers.json`、`raw_results_r12/ubuntu_live_field_snapshot.json`。全部结论仅陈述可核对实测事实，不作总评。

---

## 一、Item 5：第十一轮断点重现与单组件偏好交换（含实机备份 vs 无遥测洁净对照）

从真实 Ubuntu 在线备份（`replica_01_source_backup.sqlite3`，截止 `seq_id=92`，含 30 条重复宿主机遥测 `"Host status at..."`）与无遥测洁净库（`source_backup_db=None`）分别运行成对回放（两侧相同后续事件，比较 `raw_A`、`raw_B`、`sham_swap`、`swap_entity_only`、`swap_action_only`）。由于自然张力均低于 `0.24`（`0.123..0.133`），均以不发请求的 `NoCallRecordingAdapter` 记录本来会构造的完整提示，标注为 **`forced_diagnostic`**，全部未触发样本保留。

| 检查点来源 | 检索模式 | 自然触发 (A/B) | `cos(h_entity_A, B)` | 假交换完全一致 | **仅换 `h_entity` 改变提示** | 仅换 `h_entity` 等于 `raw_B` | 仅换 `h_action` 改变提示 | 实际入选记忆特征 |
|---|---|---|---|---:|---|---|---|---|
| **真实 Ubuntu 备份（92 条，含 30 条遥测）** | `r11_legacy_retrieval` | `False / False` | `0.9764` | `True` | **`False`** | `True` | `False` | 全部 5 组固定 `[75, 78, 77, 76]` |
| **真实 Ubuntu 备份（92 条，含 30 条遥测）** | `r12_h_entity_connected` | `False / False` | `0.9733` | `True` | **`False`** | `True` | `False` | 全部 5 组被 3 条 `"Host status"` 遥测吸住 `[78, 70, 58, 57]` |
| **无遥测洁净对照 (`None`)** | `r11_legacy_retrieval` | `False / False` | `0.8744` | `True` | **`False`** | `True` | `False` | `h_entity` 未接入检索 |
| **无遥测洁净对照 (`None`)** | `r12_h_entity_connected` | `False / False` | `0.8144` | `True` | **`True`** | **`True`** | **`False`** | 实体偏好直接翻转提示，动作偏好交换零影响 |

**机制定位**：
1. 在洁净库中，直接证实了第十一轮断点（旧检索忽略 `h_entity` -> `False`）以及接入 `h_entity` 后仅交换实体偏好即可精确翻转提示且动作偏好零干扰（`True / False`）。
2. 在真实 Ubuntu 92 事件备份库中，额外暴露了**遥测吸引子劫持（Telemetry Attractor Capture）**：30 条重复 `"Host status at..."` 遥测使 `h_entity` 在仅追加 4 条新经历后仍有 `cos(A, B) = 0.9733`，结果 `Policy C` 把 3 条宿主机遥测拉进提示并淹没了新经历偏好差异。该机制与线上 Ubuntu 副本真实 Trace 1/2 中 `Yi-1.5-9B` 续写伪造 `"Host status"` 遥测行完全吻合。

---

## 二、Item 6：`embed_text_latent` 编码审计与轻量可解释多语种基线

对比第十一轮 `r11_embed_text_latent`（`dim=12`）、多语种字符+双字哈希投影 `embed_multilingual_latent`（`dim=12`）与零碰撞可解释 `MultilingualLexicalRetriever`（中英 TF-IDF 余弦，去除来源编号）：

| 诊断探针组（每组 4 对） | R11 平均 token 数 | 多语种平均 token 数 | R11 余弦均值 | 多语种 `dim=12` 余弦均值 | 多语种 TF-IDF 余弦均值 | 实测结论 |
|---|---:|---:|---:|---:|---:|---|
| `zh_paraphrase_unspaced`（无空格中文改述） | **`1.00`** | `29.25` | **`0.0000`** | `0.1848` | **`0.1730`** | **R11 把整句中文当成 1 个 token，余弦恒为 0**；多语种分词恢复正向重合 |
| `en_paraphrase`（英文改述） | `9.25` | `7.75` | `0.6347` | `0.5011` | `0.3272` | 英文按空格切分有效，但 `dim=12` 存在哈希冲突 |
| `source_id_swap_same_content`（同文换编号） | `8.50` | `12.00` | `0.8481` | **`1.0000`** | **`1.0000`** | R11 受编号扰动（纯 `public_feed:hn_story:<id>` 仅 `0.6667`）；剥离编号后为 `1.0` |
| `entity_swap_same_wording`（换实体不换措辞） | `5.75` | `20.25` | `0.2121` | `0.9172` | `0.7874` | 词袋表征主要由共享措辞决定，**无法单独区分同句式换实体** |
| `word_order_shuffle`（词序打乱） | `8.25` | `14.75` | `1.0000` | `1.0000` | `1.0000` | 三者均严格词序无关 |
| `unrelated_pairs`（无关文本） | `4.25` | `14.00` | `0.1443` | `-0.1090` | **`0.0000`** | `dim=12` 随机哈希在无关对上产生最高 `+0.577` 假正碰撞；TF-IDF 严格 `0.0000` |

---

## 三、Item 7：真实守护检索入口三策略切换（甲/乙/丙）

在 `ReplicaIndividualRuntime.retrieve_for_context(..., mutate_access_count=False)` 上固定同一候选池（250 条，隔离猜测）、同一可见条数（4 条）、同一字数上限（900 字符）、同一时间戳/衰减/访问次数及确定性并列规则 `(score DESC, ts DESC, mem_id DESC)`。全部 12 组双语偏好对（6 英 + 6 中）均验证 **`snapshot_isolation_all_passed = True`**（先查一组零修改 `access_count`）。

### 第一段：无推理全量配对（输入检索与最终提示变化）

| 检查点环境 | 策略 | 记忆集合变化率 | 排序变化率 | 最终提示变化率 | 集合 Jaccard | 偏好对齐边际（全部 / 英 / 中） |
|---|---|---:|---:|---:|---:|---|
| **真实 Ubuntu 备份（含 30 条遥测）** | 甲 `legacy_salience_recency` | `0.00%` | `0.00%` | `0.00%` | `1.0000` | `0.0000 / 0.0000 / 0.0000` |
| **真实 Ubuntu 备份（含 30 条遥测）** | 乙 `feature_mean` | `0.00%` | `0.00%` | **`0.00%`** | `1.0000` | `0.0000 / 0.0000 / 0.0000` |
| **真实 Ubuntu 备份（含 30 条遥测）** | 丙 `h_entity` | `0.00%` | `0.00%` | **`0.00%`** | `1.0000` | `0.0000 / 0.0000 / 0.0000` |
| **无遥测洁净对照 (`None`)** | 甲 `legacy_salience_recency` | `0.00%` | `0.00%` | `0.00%` | `1.0000` | `0.0000 / 0.0000 / 0.0000` |
| **无遥测洁净对照 (`None`)** | **乙 `feature_mean`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | `0.4444` | **`+0.2708`** (`+0.5417 / 0.0000`) |
| **无遥测洁净对照 (`None`)** | **丙 `h_entity`** | `91.67%` | **`100.00%`** | **`100.00%`** | `0.5000` | **`+0.2917`** (`+0.5417 / +0.0417`) |

- **丙 vs 乙结论**：在洁净对照中，丙（`h_entity`）与乙（简单 `feature_mean`）均达到 `100%` 提示翻转，英文偏好对齐完全打平（`+0.5417 vs +0.5417`），中文因 `dim=12` 哈希碰撞两者均接近零（`+0.0417 vs 0.0000`）。**丙未显著超越简单基线乙，按协议保留乙的完整结果。**

### 第二段：真实 9B 输出与解码波动（按预算状态诚实记录）

- 本小时窗口内为严格遵守共享总上限（`<= 12 次/小时`, 预留原个体 2 次），Ubuntu 实机副本在 `Policy C` 下产生的 **3 次自然触发真实 9B 输出**（见 `BLIND_REVIEW_PACK.md` 中 `BR-005`/`BR-008` 及实机 Trace 3）已完整保留；本地对 `P07_zh_电池_vs_陶碗` 的三连配对（含固定最终输入重放）因首轮 `task-833` 发现共享预算需扣减 Ubuntu 实机新增调用而被中途终止（已保守计入共享预算 3 次），未重跑该三连配对，标为 `budget_deferred_within_hourly_cap` 待下一小时窗口执行。

---

## 四、Item 8：何时开口——六类流对照与等预算触发基准（触发有效性 vs 内容价值分离）

### 1. 六类受控流（每类 24 周期，不调用 LLM 仅测触发）

| 流类型 | `r11_tension_gate_only` 触发数 (`max_tension`) | `r12_replay_discrepancy_gate` 触发数 (`trigger_source`) | 新差异记录对数 |
|---|---:|---:|---:|
| `1_no_new_input`（无新输入） | `0` (`0.0000`) | `0` | `0` |
| `2_normal_repetition`（正常重复） | `0` (`0.0199`) | `0` | `0` |
| `3_substantive_change`（实质数值变化） | `0` (`0.0671`) | **`2`** (`internal_state_only_trigger`, `pair 2:3` 首次发现于 `tick 16`, `num_diff=0.861`) | `1`（无LLM诊断下未标记消费） |
| `4_telemetry_only`（仅有遥测） | `0` (`0.0206`) | `0` | `0` |
| `5_replay_only`（预置差异记忆+零新输入纯重放） | `0` (`0.1152`) | **`5`** (`internal_state_only_trigger`, `pair 1:2` `tick 4`, `anchor=0.818, num_diff=0.449`) | `1` |
| `6_true_no_change`（真正无变化） | `0` (`0.0200`) | `0` | `0` |

### 2. 等预算触发基准（N = 24 条 120 步流，每流 5 次真实数值差异，上限 `max_calls = 8`）

| 触发机制 | 平均调用 | 平均命中 (/5) | 平均浪费 | Recall | Precision | **F1** | 重复消费次数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`periodic_check`（定时检查）** | `7.00` | `1.25` | `5.75` | `0.2500` | `0.1786` | **`0.2083`** | `0.0` |
| `r12_replay_discrepancy_gate`（重放差异门） | `8.00` | `1.08` | `6.92` | `0.2167` | `0.1354` | `0.1667` | `0.0` |
| `simple_memory_compare`（即时简单比对） | `8.00` | `0.79` | `7.21` | `0.1583` | `0.0990` | `0.1218` | `0.0` |
| `r11_tension_gate`（旧张力门 `>=0.24`） | `0.00` | `0.00` | `0.00` | `0.0000` | `0.0000` | `0.0000` | `0.0` |

**失败根因（不事后调参掩盖）**：
1. 在 120 步混合流中，不同实体共享句式 `"Observation: <entity> measured <val> <unit> at bench."` 使跨实体词汇重合度越过 `0.55`，导致 `r12_replay_discrepancy_gate`（`F1=0.1667`）与 `simple_memory_compare`（`F1=0.1218`）产生大量跨实体误报，**触发效率低于简单 `periodic_check`（`0.2083`）**。
2. 在实机 Ubuntu 副本中，两条无关新闻因共享 `"Public feed item:"` 前缀产生 `0.32–0.40` 重合度，同样触发了 `replay_discrepancy_gate`；且即便成功触发，输入端因被遥测占满而产出日志续写（详见 `BLIND_REVIEW_PACK.md`），证实**“触发机制发生”与“语言内容有价值”必须严格分开评估**。
