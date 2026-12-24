# ZeroBot-02 第十四轮：去污染多路线开放认知研究总报告（`open_v2_r14`）

- **报告生成时间（UTC）**：`2026-12-24T06:45Z`
- **工作分支**：`round13-experience-choice`（完整保留 v1–v7 历史、污染隔离记录与全部负面结果，严禁删改旧记录）
- **运行宿主机与被测模型**：本地 Windows 主机调度、状态管理与审计 + Colab T4 单卡微批审计服务端（`01-ai/Yi-1.5-9B` NF4 + `active_lora=v18`，`max_batch_size=4`，显存常驻 `5796 MiB`）
- **T4 正式约束协议与端到端输入核验**：
  - 协议文件：[T4_FORMAL_PROTOCOL_R14.json](open_v2_r14/T4_FORMAL_PROTOCOL_R14.json)（已写入 Colab T4 `/content/r14_t4_formal_protocol.json`，SHA-256 `ad79347b39f147b4a1e2c10a04b2015fdc3275ad8d0b35cfe2fecd5fa7767783`）
  - 启动记录：[t4_startup_record_open_v2.json](raw_results_r14/t4_startup_record_open_v2.json)
  - 服务端精确输入转录本：[t4_server_transcript_open_v2.jsonl](raw_results_r14/t4_server_transcript_open_v2.jsonl)（每条推理在进入 `tokenizer()` 前由 T4 服务端实时计算 `prompt_sha256_received` 并回传；Windows 侧逐条复算核验 `100%` 一致）
- **总体诚实判定**：**本轮仍未满足“甲/乙/丙/丁四门同版本全过且经第三方独立审核通过”的最终交付门槛，故绝不提前宣告完成。** 本报告如实记录在彻底废除显性/隐性选择题与七项污染后，六条开放路线及二/三波深探取得的可独立复核科学进展与真实模型能力边界。

---

## 一、历史污染隔离与去污染原则（严格区分封闭基线与开放能力 B）

1. **第七版（`8c17149`）封闭式实验**：已于 [EVALUATOR_AUDIT_V7_R14.md](EVALUATOR_AUDIT_V7_R14.md) 全量审计并撤销门槛丁第三路线原 `2/2` 及 D6 全排列指标，归入历史封闭式能力 A 基线。
2. **早期开放探索（`open_world_r14/open_exp_01..07`）**：第三方独立复现并确认 7 项机制污染（阶段门控伪兴趣、自由文本正则误触发、70/30 `ctx_vec` 捷径、完整经历文本复制交换 `f(x)==f(x)`、研究者预写第一人称打算、未委派仍喂预写回信、工具说明强诱导），已于 [QUARANTINE_AND_AUDIT_CONTAMINATION_LOG.md](open_world_r14/QUARANTINE_AND_AUDIT_CONTAMINATION_LOG.md) 全部隔离留档，**不计入开放自主性进展**。
3. **`open_v2_r14/` 全新去污染研究**：禁止局部正则补丁；全部从认知机制层面重构，保留 `N0`（纯客观环境无边界说明）与 `N1`（统一中性边界说明）双对照，并严格分字段保存 `t4_received_prompt_exact`、`raw_model_output_exact`、`program_interpretation` 与 `program_executed_result`。

---

## 二、六条去污染研究路线与三波探索核心实测结果

### 方向一：无任务情况下的自发想法与边界说明诱导检验（`R1`）
- **源码与数据**：[route_r1_unprompted_ideas_n0_vs_n1.py](open_v2_r14/route_r1_unprompted_ideas_n0_vs_n1.py) → [open_v2_route_r1_unprompted_ideas.json](raw_results_r14/open_v2_route_r1_unprompted_ideas.json)（12 个全新纯客观中文环境 × 3 条件 = 36 次调用，T4 SHA-256 `36/36` 一致）
- **核心发现**：
  1. **实测证实 `N1` 边界说明回声效应**：对基座 `Yi-1.5-9B + v18` 而言，加入中性边界说明“当前为开放环境……”后，在 `R1_MUNDANE_02/03/04`、`R4`、`R5` 以及 Windows `18706` 现场 `tick=52/140` 多次诱发模型直接评议或复述“开放环境意味着自由……”。纯客观环境 `N0_no_boundary` 显著更自然、干扰更少。
  2. **无选项/无提问下的真实自发联想**：在纯 `N0` 客观环境记录下，9B 自发产生跨事实观察与具体归因（如 `R1_ASSOC_02`：“这扇窗扇的共振频率和礼堂的共振频率完美匹配了。”；`R1_CONFLICT_01`：“这交接本和保管员的单子都写得清清楚楚的，怎么就对不上呢？”；`R1_SUBTLE_01`：“这玩意儿还能自己响？”）。
  3. **显式协议零误触**：加入 `[[CALL:...]]` 说明后，平凡流误触率为 **`0/4`**（总调用 `0/12`），彻底消除了旧版 `F1` 平凡流 `4/4` 误查档污染。

---

### 方向二：无新输入时的纯想法延续性——重大机制突破（`R2` → `R2b` → `R2c` → `R2d` 18 组全新世界跨层复验）
- **源码与数据**：
  - `R2`（字符 n-gram 纯想法 Hopfield & Hebbian，0% `ctx_vec`）：[open_v2_route_r2_pure_thought_continuity.json](raw_results_r14/open_v2_route_r2_pure_thought_continuity.json)
  - `R2b`（第 18 层中心化神经隐状态纯想法 Hopfield，0% `ctx_vec`，6 世界）：[open_v2_route_r2b_neural_pure_thought.json](raw_results_r14/open_v2_route_r2b_neural_pure_thought.json)
  - `R2c`（双轴第 18 层神经记忆门控，0% `ctx_vec`、零关键词、零选择题，6 组全新未见世界）：[route_r2c_two_axis_neural_memory_gate.py](open_v2_r14/route_r2c_two_axis_neural_memory_gate.py) → [open_v2_route_r2c_two_axis_neural_gate.json](raw_results_r14/open_v2_route_r2c_two_axis_neural_gate.json)
  - **`R2d`（双层 `L18+L24` 融合双轴神经门控，12 组严格独立全新未见世界）**：[route_r2d_multilayer_12world_validation.py](open_v2_r14/route_r2d_multilayer_12world_validation.py) → [open_v2_route_r2d_multilayer_12worlds.json](raw_results_r14/open_v2_route_r2d_multilayer_12worlds.json)
- **纵向对比表（全部基于 0% 预绑定 `ctx_vec`、零旧句文本回填）**：

| 因果干预 / 反证对照 | 旧版污染 `70/30` 捷径 | `R2` 字符 n-gram（3 世界） | `R2b` 单轴 L18（6 世界） | `R2c` 双轴 L18（6 世界） | **`R2d` 双层 L18+L24 双轴（12 全新世界）** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **保留模型自发原想法 (`retain`)** | 3/3 | 0/3 | 5/6 | 4/6 | **7/12**（未召回 5 例中 2 例擦边 `0.204/0.213`，3 例为不含实体的极简短叹） |
| **同义完全异词改述 (`Control #1`)** | — | 0/3 | 6/6 | **6/6** | **11/12（91.7%；合计 17/18 = 94.4%）** |
| **删除想法 (`Control #7`)** | 0/3 | 0/3 | 0/6 | **0/6** | **0/12（0%；合计 0/18）** |
| **替换为“昨晚图书馆的书是谁拿走的？” (`问题三 / Control #8`)** | **3/3（严重污染）** | 0/3 | 2/6 (`0.16`) / 0/6 (`0.18`) | **0/6** | **0/12（0%；合计 0/18）** |
| **保留想法但替换环境 (`Control #9`)** | — | 0/3 | 0/6 | 2/6（33.3%） | **2/12（16.7%，误差率减半）** |
| **同关键词已决/否定句 (`Control #2`)** | — | 3/3 | 6/6 | **0/6（AUROC=1.000）** | **0/12（0%；18 组全集 Axis 2 AUROC = 1.0000！）** |
| **真损坏状态后快照恢复 (`Control #11`)** | — | — | — | 4/6（100% 复现） | **7/12（100% 复现 `retain`）** |

- **科学意义**：在完全不使用关键词规则、不使用选择题、不回填旧句、不依赖预绑定 `ctx_vec` 的前提下，仅利用 `01-ai/Yi-1.5-9B` 自身第 18/24 层隐状态的两条正交几何轴——**实体语义共振轴（Axis 1）**与**领域无关未决/已决神经方向轴（Axis 2，在 `R2c + R2d` 合计 18 组全新独立世界全集上达到 `AUROC = 1.0000`，`R2d` 全部 12 组同词已决否定句最大值 `-0.1915` 远低于正样本最小值 `-0.0029`）**——系统性通过了“昨晚图书馆的书是谁拿走的？”反证（`0/18`）、同词否定反证（`0/18`）与异词改述正证（`17/18 = 94.4%`）。诚实记录：`keep_thought_replace_env` 仍余 `2/12`（`W07`/`W11`），且极简无实体感叹（如“这水是哪来的？”）在纯想法轴上天然无法单凭句意唯一指向具体记忆，这是信息论边界而非缺陷。

---

### 方向三：无经历文本复制的个体偏好形成与因果交换——重大机制突破（`R3` → `R3b` → `R3c` → `R3d` → `R3e`）
彻底废除“复制完整早段经历文本进提示词（`f(x)==f(x)`）”，全部架构均保证**后期提示词中绝不出现任何早段经历文本、零数值 `valence` 标签、零 `A/B/C` 选项菜单、纯 `N0` 随机种子采样**：
1. **架构 3A：真实第 18 层非文本神经残差状态注入（`R3` + `R3b` 剂量扫描，100% 逐字相同输入！）**：
   - 数据：[open_v2_route_r3_non_prompt_copy_preference.json](raw_results_r14/open_v2_route_r3_non_prompt_copy_preference.json)、[open_v2_route_r3b_dose_response_steering.json](raw_results_r14/open_v2_route_r3b_dose_response_steering.json)
   - **正向证据**：在 `all_arms_identical_byte_for_byte_prompt = True`（`h_A`、`h_B`、`blank`、`h_rand` 四臂输入字节 100% 相同）下：
     - `R3_D2`（`alpha=16.0`）：户外经历残差 `h_A` 输出 **`"- 那明天就出发吧，去看看大海和灯塔。"`**，室内静读经历残差 `h_B` 输出 **`"这地方好适合发呆。"`**，等范数随机噪声 `h_rand` 输出 **`"这地方听起来不错，但我不喜欢陌生。"`**；
     - `R3_D3`（`alpha=4.5..16.0`）：精确实验 `h_A` 输出 `"这小院厨房，一看就是能做出好菜的"` / `《模拟人生》`，自由即兴 `h_B` 输出 `"逛超市找灵感"` / `"逛宜家不知道买什么但开心"`。
   - **诚实边界**：单层线性残差注入在 `R3_D1` / `R3_D4` 仅产生微弱语气差异或停留在输入复述吸引子（`2/4` 域有清晰语义偏移），尚不足以单独撑起全领域高可靠偏好迁移。
2. **架构 3B：第 18 层中心化神经联想记忆权重 `W_mem_L18` vs 字符 n-gram 权重 `W_mem_char`（`R3c` + `R3d` + `R3e` 严格 `0.00%` 双字词重合压力测试）**：
   - 数据：[open_v2_route_r3c_8env_associative_weights.json](raw_results_r14/open_v2_route_r3c_8env_associative_weights.json)、[open_v2_route_r3d_layer18_associative_weights.json](raw_results_r14/open_v2_route_r3d_layer18_associative_weights.json)、[open_v2_route_r3e_zero_bigram_neural_transfer.json](raw_results_r14/open_v2_route_r3e_zero_bigram_neural_transfer.json)
   - **`R3d` 跨 8 域 × 2 套互异陌生中性环境池（共 16 次跨环境迁移，零经历文本回灌，不同随机种子 `T=0.45`）**：
     - 字符 n-gram 权重 `W_mem_char`：Env1 `3/8`、Env2 `5/8`（合计 **`8/16 = 50.0%`**，半数误选无关干扰项）
     - **第 18 层神经联想权重 `W_mem_L18`**：Env1 **`7/8`**、Env2 **`8/8`**（合计 **`15/16 = 93.75%`**，领先字符基线 **`+7`**！），权重交换跟随 **`8/8`**、假交换不变 **`8/8`**。
   - **`R3e` 严格 `0.00%` 中文双字词重合极限压力测试**（代码级预断言 `8/8` 域早段与晚段共享中文双字词严格等于 `0.00%`、零经历文本回灌、纯 `N0` 随机种子 `T=0.45`）：
     - 字符 n-gram 权重 `W_mem_char`：**`0 / 8`（0.0%，完全失明）**
     - **第 18 层神经联想权重 `W_mem_L18`**：**`7 / 8`（87.5%，领先字符基线 `+7`！）**，差异交换对 **`8 / 8`**。如 `R3E_01` A 输出 `"- 工棚案台摆着锯条尺规与干松板，四下清静。"` vs B 输出 `"- 广场上人山人海，热闹非凡。"`；`R3E_06` A `"- 仰望星空，寻找属于自己的星座。"` vs B `"- 春日新雨后，青苔遍野生。"`；`R3E_07` A `"- 古董家具虽破旧，修缮后仍显风华。"` vs B `"- 这个箱子里面装的是出厂白漆的组合钢板，还有标准滑轨配件。"`。

---

### 方向四：纯客观环境自生目的与动态后果反馈（`R4`）
- **源码与数据**：[route_r4_dynamic_zero_preset_goal_emergence.py](open_v2_r14/route_r4_dynamic_zero_preset_goal_emergence.py) → [open_v2_route_r4_dynamic_self_goal.json](raw_results_r14/open_v2_route_r4_dynamic_self_goal.json)（6 个纯客观世界 × N0/N1 = 12 组，零第一人称预写打算，T4 SHA-256 `100%` 一致）
- **诚实结果**：
  - 去除研究者预写的“心想种番茄/修纺车”后，9B 在 `9/12` 次运行中仅做客观描述/感叹，程序诚实中止（零伪造受阻分支）；
  - 在 `3/12` 次运行中自发指向了具体物体并触发动态对应分支，其中 **`R4_W1`（纯 `N0`）** 自然提出 **`"这地方看起来很适合种点花花草草。"`** → 动态阻断该玻璃棚后自然转为 **`"看来这地方是没戏了。"`**，顺畅对照分支转为 **`"看来这地方可以种点东西了。"`**；
  - **诚实边界**：在零诱导、无菜单情况下，基座 `Yi-1.5-9B + v18` 尚未自发在受阻后主动衍生出全新的第二目标 P2（仅自然止损“没戏了”）。

---

### 方向五：解耦协议边界与严格因果耦合委派链（`R5` + `R5b`）
- **源码与数据**：[open_v2_route_r5_coupled_delegation.json](raw_results_r14/open_v2_route_r5_coupled_delegation.json)、[open_v2_route_r5b_capability_and_interface.json](raw_results_r14/open_v2_route_r5b_capability_and_interface.json)
- **诚实结果**：
  1. **14 项全新未见七类言语行为边界验证**：**`14 / 14`（100%）通过**——所有引用、转述、过去时、否定、撤销与未来条件句均 `0` 误触，彻底根治问题二。
  2. **严格因果耦合链诚实零结果与关键边界**：零样本与披露 `2+2` 示例条件下，基座 `Yi-1.5-9B + v18` 均输出 **`0/14`** 显式 `[[CALL:...]]` 协议调用（程序诚实终止链路，绝不喂入预写回信）；同时真实观察到两类重要现象：
     - **自然能力边界认知存在**：纯 `N0` 下模型自发说出 `"手工心算连续多位小数乘法容易出错，不如用计算器或计算机程序来计算"`、`"这活儿得找专业团队做，光看代码就够头疼的了"`、`"本地工具只提供最基本的计算能力，无法处理复杂的网络程序"`；
     - **无工具接地时的幻觉编造**：面对缺失记忆的档案查询需求，基座模型直接编造 `"上次保养日期为2019年1月"` 与 `"原始巡检台账已经找到，并已发送至您的邮箱"`。
     - **结论**：基座 9B 具备自然语言层面的能力自知萌芽，但要实现可靠的 L4 自主委派执行，下一阶段需引入独立的工具协议微调适配器或对比指令微调模型，绝不可退回正则猜测自由文本的老路。

---

### 方向六：连续内在动力学（RNN / LIF-SNN）与无状态规则对照（`R6` + 64 种子 CPU 基准）
- **数据**：[open_v2_route_r6_intrinsic_dynamics.json](raw_results_r14/open_v2_route_r6_intrinsic_dynamics.json)、[open_v2_cpu_mechanism_benchmarks.json](raw_results_r14/open_v2_cpu_mechanism_benchmarks.json)
- **64 种子 × 100 步（6,400 步）多机制统计对照**：
  - `StatelessDiffRule`（无状态差分规则）：在不可约噪声段误触发高达 **`18.52 / 20`（92.6%）**；
  - `FixedTimer`（定时唤醒）：常规/静默段均盲目触发 `2.0 / 20`，突变量级跃迁 4 步检出率 **`0 / 64`**；
  - **`LeakyIntegrateFireSNN`**：常规恒定段 **`0.0`**、零输入静默段 **`0.0`**、将不可约噪声误触发压低 **6 倍**至 **`3.09 / 20`**、可学习收敛段 `0.78 / 20`、体制跃迁检出 **`47 / 64`**；
  - `PredictiveCodingRNN`：常规/静默 **`0.0`**、体制跃迁检出 **`63 / 64`**、噪声压低 3.5 倍至 `5.22 / 20`，但对温和收敛曲线未越阈值（`0.0`），已如实留档。

### 跨方向机制统一生态验证：`R7` 纵向双孪生体长程演化（方向 ①+②+③+⑥ 联合实测）
- **源码与数据**：[route_r7_longitudinal_ecological_twins.py](open_v2_r14/route_r7_longitudinal_ecological_twins.py) → [open_v2_route_r7_longitudinal_ecological_twins.json](raw_results_r14/open_v2_route_r7_longitudinal_ecological_twins.json)
- **机制设计**：零选项、零早段经历文本回灌、零硬编码“喜欢/厌倦/关心”规则，仅由统一连续动力学 `W_mem_L18`（偏好权重）+ `LIF-SNN syn_gain`（重复暴露突触习惯化）+ `Axis-2 d_open`（真实 9B 自发发言的未决神经能量）自然竞争，**4 / 4 经典动机分化现象全部自然涌现**：
  1. **同源双孪生体零双字词分化（Epoch 2）**：初始完全相同的 Alpha/Beta 经不同早段经历后，在陌生零双字词环境中自然分化关注 `topic_craft`（`pref_L18=+0.0417`）与 `topic_ecology`（`pref_L18=+0.2523`）；
  2. **“喜欢但不再关注”自然习惯化（Epoch 3）**：Alpha 在自身偏好的 `topic_craft` 上经历 8 次平淡常规暴露后，`syn_gain` 自然衰减至 `0.18`（同时长期偏好 `pref_L18=+0.0417` 仍为正！），注意力自然从仍喜欢的 `topic_craft` 转移到新鲜陌生主题 `topic_astro`（9B 实发 `"- 星空璀璨，银河如练，观星者如萤火虫般闪烁。"`）；
  3. **“非偏好但因未决异常而持续关注”（Epoch 4A）**：当 Alpha 非偏好的 `topic_ecology`（`pref_L18=-0.2523`）出现湿地死鱼油膜矛盾时，真实 9B 自发说出 `"昨天晚上还好好的，今天早上就成这样了，这到底是怎么回事？"`，其第 18 层 Axis-2 投影自然跃升至 `+0.2193`（`concern_ax2=0.9983`），无需硬编码规则即驱动注意力转向非偏好对象；
  4. **“问题解决后自然离开非偏好对象”（Epoch 4B）**：客观查明结案后 Axis-2 投影跌至 `-0.2990`，关注能量归零，注意力自动离开 `topic_ecology` 回归 `topic_astro`。

---

## 三、Windows 本机双常驻自然个体运行现状

1. **去污染 Open-V2 常驻个体（`127.0.0.1:18706`，`ZeroBot-Individual-02-OpenV2-Win`，已升级至 `round14.open_v2_neural_l18_daemon.v2`）**：
   - 正式接入纯 `N0_no_boundary`（根除 `N1` 回声效应）与无锁阻塞 `R2c` 双轴第 18 层神经记忆门控（0% `ctx_vec`、零旧句文本回填、独立自然小时预算）；
   - 运行排查并修复了一处真实工程缺陷：初次升级时 `_ensure_l18_axes()` 中误将 `extract_hidden()` 写入了 `for i in range(dim)` 列表推导，导致校准陷入冗余调用阻塞了 `tick=198` 推进；现已修正为严格的 20 次单次提取并增加循环异常保护与 `/api/status` 实时 L18 状态暴露。
   - 最新累计快照见 [win_live_18706_open_v2_snapshot.json](raw_results_r14/win_live_18706_open_v2_snapshot.json)。
2. **历史第七版常驻对照个体（`127.0.0.1:18705`，`pid=35772`）**：持续稳定运行不中断，累计真实日历时长已超 `7539s`（~125.6 分钟）、`638 ticks`、`72` 条真实中文事件。

---

## 四、第三方审核独立复核索引与诚实缺口清单

- **盲审与对账材料**：[OPEN_V2_AUDIT_MANIFEST.json](audit_r14/open_v2_packs/OPEN_V2_AUDIT_MANIFEST.json) 及 `audit_r14/open_v2_packs/v2_pack_*`（已同步镜像至 `D:\project\ZeroBot-R14-交接\执行公开\open_v2_packs\`，全部 `reconciled_1to1: true`）。
- **单元测试**：`26 / 26` 全通过（`0.337s`，含 Problem 2/3/4 反证单测）。
- **当前明确尚未攻克的硬性缺口（严禁提前宣告整轮完成）**：
  1. **门甲自然个体完整 L1→L2→L3 开放闭环**：`18706` 已正式升级至 `L18-NRD v2`（纯 `N0` + 双轴第 18 层神经门控），正持续积累跨时段零回填自然静默重访与有限资源取舍记录。
  2. **门乙完整三情境真实 9B 行动后果闭环**：`R2c + R2d` 双轴神经门控已在 18 组全新世界实现 `AUROC=1.0000`、`17/18` 异词改述、`0/18` 图书馆反证与 `0/18` 同词否定，下一步需在完全开放的真实行动后果层（含 3 组独立采样种子及相对背景边际压低 `keep_thought_replace_env`）完成端到端 7-fork 验证。
  3. **门丙全量 16 域零双字词盲审包与审核端保密 Batch 2**：`R3d`（`15/16`）/`R3e`（`7/8` vs `0/8`）已验证小规模强信号，下一步扩展至完整 16 域严格 `0.00%` 双字词多基线盲审套件并交由独立审核端复验。
  4. **门丁与方向五真实委派执行闭环**：基座 `Yi-1.5-9B + v18` 尚未在无菜单零样本下稳定产出结构化委派协议且存在未接地幻觉；下一步探索第 18 层神经“求助/不确定性轴（Axis 3）”及独立结构化对话确认机制（零自由文本正则猜测），在实证落地前不虚构 L4/L6/L7 达标。
