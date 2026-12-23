# ZeroBot-02 第十一轮研究协议与反自欺宪法（RESEARCH_PROTOCOL）

## 一、起始基线与阶段性提交规范

- **GitHub 仓库**：`https://github.com/mumuhaha487/zerobot-02`
- **核实起始提交（`main` HEAD）**：`8f487acdb0fa13114e13a94c6c1959c0ff58aca7`（经 `git ls-remote` 核实第十轮最终提交后无新增提交）
- **本轮专用独立分支**：`round11/open-ended-individual`（绝不重写历史、绝不强制推送、绝不修改 R1–R10 档案及生产目录 `/workspace/zerobot-02`）
- **六阶段独立 Git 提交审计链**：
  1. `protocol`: 冻结本协议、`RESEARCH_MAP.md`、`HYPOTHESES.md`、`ROUND10_CORRECTIONS.md`、`TASK_PROGRESS.md`
  2. `core-and-runtime`: 冻结统一认知核心 `core/cognitive_core_v2.py`、来源隔离记忆 `core/memory_store.py`、简单替代基线 `baselines/` 与持久化运行时 `runtime/` + `adapters/` + `deployment/`
  3. `deploy-ubuntu`: 独立部署并启动 Ubuntu 常驻个体 `ZeroBot-Individual-01`（独立目录 `/home/mumuemhaha/zerobot-individual-01`，独立端口 `18701`，独立 SQLite，零触碰 `/workspace/zerobot-02` 与 `zerobot-life.service`）
  4. `heldout-envs`: 在核心代码冻结后独立构建测试环境 `environments/`、正式实验脚本 `experiments/` 与单元测试 `tests/` 并提交锁定
  5. `results`: 执行全部留出种子测试、反向简单替代研究、真实模型（`01-ai/Yi-1.5-9B` + `Qwen2.5-0.5B-Instruct`）实验与 Ubuntu 15 项故障注入验证，保存原始数据 `raw_results/` 与 `RESULTS.json`
  6. `final-reports`: 汇总真实墙钟纵向运行观察报告、完整机制归因、失败分析与审核索引

---

## 二、种子隔离、样本量与主统计口径（实验前锁定）

- **严格种子隔离**：
  - 开发调试种子：`400..499`（仅用于单元测试与代码联通性验证）
  - 第十一轮正式留出种子：`30000..30999`（由 `core/stats.py` 机械强制拒绝 `9100..9999`、`19500..19999`、`20000..20999` 等历史已用区间）
    - `expA_core_v2_cross_env`：N=32 独立跨环境连续生命周期（`30100..30131`）
    - `expB_wake_timing_schedulers`：N=32 独立时间流世界（`30200..30231`）
    - `expC_open_ideation_and_counterexamples`：N=16 独立开放场景（`30300..30315`，真实在线 `01-ai/Yi-1.5-9B` + 8 类反例基线 + 反向极简替代体）
    - `expD_open_purpose_and_delegation`：N=12 独立多步能力受限开放场景（`30400..30411`，真实在线 `01-ai/Yi-1.5-9B` 分离委派意图与执行 + 冲突外部建议核查）
    - `expE_runtime_state_llm_coupling`：N=16 零重叠未见开放提示（`30500..30515`，本地冻结 `Qwen/Qwen2.5-0.5B-Instruct`，接入**真实 `CognitiveCoreV2` 运行期连续状态** + KL 正则化中层残差审计）
    - `expF_memory_provenance_quarantine`：N=32 独立多重启生命周期（`30600..30631`）+ 真实 `01-ai/Yi-1.5-9B` 幻觉回音室对照（N=12，`30650..30661`）
- **主要统计判据（不可事后更改）**：
  - 独立样本单位严格为独立世界/场景种子（同一条确定性轨迹绝不重复计样本）；
  - 每项配对比较报告均值差、5,000 次自助法 95% 置信区间、方向票数（`+/-/=`）、双侧精确符号检验 $p$、实验内 Holm-Bonferroni $p$ 与**全局 Holm-Bonferroni $p$（本轮主显著性门槛：全局 Holm $p < 0.05$ 且方向一致率明确超过简单基线）**；
  - 任何被更简单基线追平或超越的指标，一律按第十四部分规定降级或判定未证明复杂机制增益。

---

## 三、真实模型透明度与零混淆声明

1. **9B 在线模型（`01-ai/Yi-1.5-9B`）**：通过项目已有只读推理端点（`POST /v1/completions`，当前线上运行 `01-ai/Yi-1.5-9B` NF4 4-bit + `active_lora: v18`，`adapter_slot: soul`）进行真实调用。本轮**绝不**修改或重载线上 LoRA，**绝不**写入生产数据库 `soul.db`，并在每份实验结果中明确标注真实模型名、`active_lora`、温度、最大词元与延迟。
2. **0.5B 白盒本地模型（`Qwen/Qwen2.5-0.5B-Instruct`）**：仅用于需要接触 Transformer 中间层张量与梯度的非文本耦合实验（方向 E），绝不将其结果外推为 9B 能力。
3. **禁止外部强模型代拟原始目标**：核心个体自身的想法、关注与求助意图必须由被研究自托管模型产生；外部 Agent/强模型仅作离线只读工具或被委派执行者，且所有来源字段机械落盘。

---

## 四、盲测边界诚实标注

本轮测试环境脚本由同一执行研究员在核心代码冻结提交后独立构造，因此诚实标记为**“核心冻结后开发者可见留出测试（Post-Core-Freeze Held-Out Tests）”**，不冒充第三方未知盲测；同时所有核心类经 AST 静态测试强制确认零环境导入与零环境专属分支，且全部测试环境含真实公开客观文本语料，禁止针对留出环境回调核心参数。
