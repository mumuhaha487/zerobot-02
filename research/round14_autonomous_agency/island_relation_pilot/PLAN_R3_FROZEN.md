# 第三版因果拆分冻结计划（观察期禁学习）

本文件在运行任何新批次之前冻结，不根据输出修改参数或判据。

## 一、目的与规则边界

- 回答唯一问题：在经历相同的 4 条无关末段和 128 步零噪声静默之后，**固定完全相同的快状态与兴奋性阈值 `theta`，仅把经历“正序”学到的连接 `W_ord` 换成“倒序”学到的连接 `W_rev` 或初始连接 `W_0`，是否足以引起后续无输入活动差异？**
- 规则变更声明：本次观察期（`256` 步、`64` 条共享噪声流）**全部分支关闭权重学习与 `theta` 更新**（`obs_plastic=False`）。这改变了原本持续可塑的自然演化路径，仅作因果拆分诊断，不直接等同旧版自然轨迹，也不把旧版重跑或覆盖。

## 二、分叉来源、分支与种子

- 材料与结构：复用已曝光的 8 组客观中文句子集（注：正序与倒序共享同一套四状态环形结构，并非 8 种不同图结构）。
- 参数与种子：沿用原 `PlasticSNN` 初始化种子 `73501`、`cycles=3`、`gap_steps=4`、`post_tail_silence=128`、`noise_sigma=0.12`、两套冻结配置（`raw_v2_stdp` 与 `sorn_homeostatic_stdp`）；观察期噪声流固定 `130000..130063`（`64` 条 × `256` 步）。同一环境各分支共享种子，**不是独立个体**。
- 分叉点：以 `ordered` 分支走完 4 条无关末段与 128 步零噪声静默后的快状态（`v_mem`、`refractory`、`last_spikes`、`pre_trace`、`post_trace`、`r_trace`）作为共同基准快状态 `fast_ref`。
- 6 条冻结分支（观察期均 `plastic=False`、均冻结 `theta`）：
  1. `keep_ord_W_ord_theta`：`fast_ref` + `W_ord` + `theta_ord`
  2. `swap_rev_W_ord_theta`：`fast_ref` + `W_rev` + `theta_ord`（仅换连接 `W`）
  3. `swap_init_W_ord_theta`：`fast_ref` + `W_0` + `theta_ord`（仅换初始连接）
  4. `keep_ord_W_rev_theta`：`fast_ref` + `W_ord` + `theta_rev`（仅换阈值 `theta`）
  5. `keep_rev_W_rev_theta`：`fast_ref` + `W_rev` + `theta_rev`（共同快状态下的倒序 `W` 与 `theta`）
  6. `always_no_learning`：经历期与观察期全程 `plastic=False`（`W=W_0`、`theta=0`）

## 三、冻结判据与归档

- 逐时刻逐神经元精确比对（压缩位阵列 `np.packbits`，`allow_pickle=False`）：统计 `64` 条流中有多少流出现任意 `(step, neuron)` 位差异、最早分叉步数、总脉冲差异。
- 首次放电时间比对：分开统计双触发、仅 A 触发、仅 B 触发、双未触发的完整分母；不得丢弃无放电样本。
- 方向读出跟随：用共同基准 `r_core_init`（中心化单位向量）计算每条流的滞后-1 方向偏差，检查 `keep_ord_W_ord_theta` 对比 `swap_rev_W_ord_theta` 与 `swap_init_W_ord_theta` 的差值与跨环境符号一致性。
- 另对原转移表在改名未见文本上和近因基线上做**实际运行**评估，不使用手填 `0.0`。
- 不把分数、标签、条件名或选择规则传回模型；不新增阈值搜索、训练或新样本。
