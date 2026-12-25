# exp03_reentry 事前约定 v2 增补：首段自生反馈的可识别性

- 适用版本：`reentry-interface-v2` / `ZeroBot02_SelfGeneratedReentry_Minimal_v2`
- 关系：v1 `PREREGISTRATION.md` 与 `config/frozen_protocol.json` 保留为历史；本增补只修正 v1 无法识别的对照语义与 SNN 突触符号 bug。除新增 `seeds.first_feedback_scramble=73601` 与臂列表外，模型、生成、SNN、支路数值参数与 v1 完全一致（由测试断言）。
- 状态：仅完成 CPU 接口/不变量自测；未运行真实 9B，不产出研究结论。

## 1. 操作定义

- **共同场景输入**：首段生成 `step 0` 前向只处理给定的中性场景 token；其隐状态是场景 prefill 表征，不是刚采样的 token。所有臂均真实注入此步。
- **首段自生反馈**：首段中 `step >= 1` 的前向输入是此前已采样的自生 token，其隐状态经共享固定映射进入 SNN。这是本修订唯一操纵对象。
- **长度截断与首步 EOS**：首步即 EOS 时无自生反馈步；输出 `M` 个 token 且因达到 `first_max_new_tokens` 截断时，第 `M` 个 token 未进入下一前向，反馈步计 `M-1`，不声称末 token 已被采集。日志显式记录 `scene_steps`、`self_steps`、`token_feedback_alignment`、`last_generated_token_entered_next_forward`。
- **时间步**：`cut_first_feedback` 对每个首段自生反馈步仍执行一次零外部输入的 `snn.step`，只移除反馈输入，不减少时间步；共同场景步、后续无关经历、静默步数、噪声种子、事件规则与后续解码机会保持相同。
- **后来发言**：所有 v2 臂内部事件后均允许按同一规则（确认 BOS、全新缓存、固定 `later_decode=73002`）调用模型；绝不因切断首段反馈而禁止后续调用。只有无内部事件或未确认 BOS 时记录未调用。
- **首段失败/空输出**：失败臂保留在完整分母，`aborted=true`，不生成静默/回流记录，审计不视为异常；首步直接结束或空输出时 `self_steps=0`，所有首段反馈臂的 SNN 首段状态必须相同。

## 2. v2 固定臂与唯一差异

| 臂 | 首段 `step>=1` 馈入 SNN | 事件后调用 | 回流支路 |
|---|---|---|---|
| `normal` | 真实映射输入 | 允许 | `U_out` 正常 |
| `cut_first_feedback` | 零输入时间步（切断自生反馈） | 允许（同规则） | `U_out` 正常 |
| `scrambled_first_feedback` | 等 L2 范数、内容无关随机方向（固定种子 `first_feedback_scramble + step`） | 允许 | `U_out` 正常 |
| `call_no_branch` | 真实映射输入 | 允许 | 关闭 |
| `matched_random_branch` | 真实映射输入 | 允许 | `U_out_sham`（与 `U_out` 正交、同界） |

- 各臂独立从同一 `snn_init`、同一零动态、同一共享映射运行；静默的两种模式从同一“无关经历后”SNN 状态复制。
- 首段与无关经历的生成、环境、干扰、噪声与解码流分离；回流种子固定，不随首段长度/事件时刻/臂变化。
- `scrambled_first_feedback` 只匹配真实输入的 L2 范数并记录实际 `input_l2_real/input_l2_applied/cosine_to_real_input/snn_spikes` 与状态摘要；若尖峰/残余与 normal 不同，则未排除一般兴奋性，只能报告首段反馈总效应，不称内容特异或语义对齐。

## 3. 审计只比较应相同项

- **必须相同（跨完整臂）**：首段生成输出（状态/token/文本/结束原因）与无关经历输出；审计 `prefix_identical_across_arms` 只看这两项。若不同，提示按总反馈效应处理，不能解释为只换内容。
- **允许不同（作为结果报告）**：不同首段反馈臂在无关经历后的 SNN 摘要、静默内部事件时刻/有无、回流输出与状态；审计不将差异记为不变量错误。
- **契约不变量**：步 0 必须为 `scene_prefill`，后续为 `generated_token_feedback`；截断/EOS 步数对齐；首段输入强度记录与实际策略一致；内部事件后除未确认 BOS 外必须调用；BOS 起始为单 token 且新缓存；失败/空输出/无事件状态完整保留。

## 4. 停止条件与未主张

- 缺资产/依赖/输入空/输出目录非空：显式失败；无事件：不调用；无确认 BOS：阻断不替换；支路越界或资产哈希变化：报错；首段完成但场景步数不足 1：报错。
- 严格零输入零噪声静默仍可能无事件且首拍后只衰减；本修订不调阈值、不加定时或噪声、不制造“复燃”，这是保留的退化基线。
- 本增补不批准新动力学、不追求晚发脉冲、不验证主观体验/自主性/语义对齐；真实 9B 运行、真实 BOS、真实 GPU 前缀一致性与真实回流效应均为未验证项。
