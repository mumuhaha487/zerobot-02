# 客观事件先后关系隔离小试验（CPU 离线）

> **历史只读**：本目录基于 `Qwen2.5-0.5B` 的诊断结果已停用，运行入口已阻断；其结论存疑，不得作为活动个体、选型或参数依据。唯一允许的活动底座见 [../MODEL_POLICY_YI9B_ONLY.md](../MODEL_POLICY_YI9B_ONLY.md)。

交换由不同顺序学到的连接后，带稳态调节的网络在 512 对轨迹中有 49 对出现脉冲差异，**第一段连续放电没有一对不同**。下一步需检验学到的联系能否进入语言模型，见[首次放电的电流读出](../island_current_probe/README.md)。

## 归档复核

在[这批记录](evidence_r3/r3_summary.json)中，每组 64 条噪声流均被另外 7 组复用，共 8 组中文材料。每条轨迹长 256 步，每步 64 个神经元。头五个分支使用共同快状态，第六个全程禁学习分支使用它自己的状态。

| 只换一项，比较同一条噪声流 | 原配置 | 带稳态调节的配置 |
| --- | ---: | ---: |
| 换成倒序连接，任意时刻脉冲不同 | 0/512 | 49/512 |
| 换成倒序连接，首次放电时间不同 | 0/512 | 0/512 |
| 只换兴奋性偏移，任意时刻脉冲不同 | 0/512 | 261/512 |
| 只换兴奋性偏移，首次放电时间不同 | 0/512 | 15/512 |

两套配置还同时改变了学习率和连接缩放，不能将配置间的差别单独归给兴奋性。原配置换连接时 328 对同拍触发，184 对都没触发。稳态配置全部触发。对照逐流的相邻步方向分数，稳态配置正序连接比倒序高 27 对、低 18 对、相等 467 对。

**事后追加的读出检查**：从首次放电起，直到遇到空拍或观测结束，比较起点和每拍的放电单元。两配置首段均无差异。若只取第一段至少连续两拍的活动、略去起点那拍再比较，稳态配置正序侧有 504/512 条具备这样的片段，但交换连接后只有 8/512 条读到不同的时间或内容。原配置相应为 8/512 条有片段、0/512 条有差异。这个过滤条件仅用于检查方案，未写入个体。

在本目录运行 `python -B -m unittest discover -s tests -v`，可用[归档测试](tests/test_recorded_spikes.py)逐项核对 6,144 条记录的首次放电、总数、相邻活动步和交换结果，无需下载模型。方向分数还需原始感知响应；仅凭脉冲位阵列无法独立重建该分数。

本目录为独立小原型，仅借用局部时序可塑性（Bi & Poo 1998）、稳态约束（Turrigiano 2008；SORN doi:10.3389/neuro.10.023.2009）与无输入活动对比（doi:10.1126/science.1195870）的思路，不复现原论文任务，也不由论文替本系统作证。

- 未接通 LLM 后续生成回环（本试验仅测冻结 Qwen2.5-0.5B 第 18 层编码 → 局部 SNN 可塑性 → 静默演化与事后只读读出，避免混入外部关联矩阵扰动）。
- 同一环境各条件共享初始 SNN 种子与共享噪声流，**不是独立个体**；不修改旧代码、旧测试或任何常驻个体。
- 无提示词、无标签、无奖惩、无兴趣打分、无菜单/排名、无事件重放。

## 一、冻结设计与文件（r2 与 r3 严格分开）

- [envs_zh.py](envs_zh.py)：8 组独立表面实体中文句集，**共享同一套四状态环形图结构**（正序 vs 倒序，并非 8 种不同图结构）。同一组内 `ordered`、`reversed`、`shuffled` 严格核对多重集、次数、长度、核心首末边界与无关末段一致；`ordered` 与 `reversed` 拥有完全相同的无向相邻边（仅时间箭头相反，`4*cycles` 条有向边）。
- [relation_proto.py](relation_proto.py)：冻结两套配置——`raw_v2_stdp`（复用既有 `a_plus=a_minus=0.0005`）与 `sorn_homeostatic_stdp`（`a_plus=a_minus=0.005` + 保号行和突触缩放 + 局部阈值稳态 `ip_eta=0.002`、`target_rate=0.05`）；`spontaneous_transition_bias` 显式区分 `obs_plastic`；`eval_surface_markov_and_recency` 对已见/未见改名文本和近因基线做**实际运行评估**，不再手填 `0.0`。
- [run_relation_pilot.py](run_relation_pilot.py)：原 r2 入口（现默认 `--obs-plastic` 为 `False`，传入 `--obs-plastic` 才复现 r2 的观察期可塑行为）。**r2 已知口径纠错**：原 r2 的 `spontaneous_transition_bias` 固定 `plastic=True`，导致 `no_learning` 仅在经历阶段关闭学习、观察期仍更新了阈值与权重；r2 总数/均值相等也不保证逐步逐神经元相同；改名句在原第 18 层普遍高余弦只是观察到的共线性现象，不能据此单独断定为迁移失败的唯一根因。r2 原始输出已独立封存，不重跑不覆盖。
- [run_r3_causal_swap.py](run_r3_causal_swap.py) 与 [PLAN_R3_FROZEN.md](PLAN_R3_FROZEN.md)：**r3 因果拆分诊断**（观察期全部 6 条分支强制 `plastic=False` 且冻结 `theta`，仅在共同快状态下切换 `W_ord` / `W_rev` / `W_0` 与 `theta_ord` / `theta_rev` 及全程禁学习对照），输出压缩位阵列以核对逐步逐神经元差异。此诊断改变了观察期规则，不等同自然演化路径。

## 二、复算与单测命令

```powershell
# 单元测试（含多重集/边界/无向图核对、实测基线、冻结观察无突变、防覆盖及目录清洁检查）
python -B -u -X utf8 tests/test_relation_pilot.py -v

# 运行 r3 因果拆分整批（观察期禁学习，需传入全新输出目录）
python -B -u -X utf8 run_r3_causal_swap.py `
  --out-dir <全新r3输出目录> `
  --threads 3 `
  --cycles 3 `
  --gap-steps 4 `
  --post-tail-silence 128 `
  --n-streams 64 `
  --obs-steps 256
```

## 三、输出文件

- r3：`r3_summary.json`、`r3_env_branch_rows.jsonl`、`r3_per_stream_rows.jsonl`、`spike_bit_arrays.npz`（`np.packbits`，`allow_pickle=False`）。
- r2（已封存不重跑）：`pilot_summary.json`、`env_condition_rows.jsonl`。

## 四、边界说明

- 本试验仅为小开发模型（CPU、`Qwen2.5-0.5B-Instruct`）的局部机制诊断，不等同正式 `Yi-1.5-9B` 或自主偏好证据。
- 权重方向性读出仅由研究者事后计算，绝不反馈给个体；结论留待独立审核。
