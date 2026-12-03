# 研究任务书（Round 5B · Stage 2 GPU 放行：真实冻结 2B/4B + 双系统端到端活体终极实验）

- **分配对象**：@Codex (`gpt-6.2-astra`) — 端到端数字生命系统总成首席研究员（续接 `R5B-Unified-Organism-Prep` 会话）
- **总控角色**：研究员总员（Chief Research Director）
- **GPU 独占放行声明**：Track 5A 已完成全部接口诊断并释放 RTX 3070 8 GiB GPU！现在由你**独占 RTX 3070 GPU** 执行 Stage 2 全部真实 `Qwen3-1.7B`（`2b`）与 `Qwen3-4B`（`4b`）端到端活体融合实验！
- **专属输出目录**：`research/r5b_unified_organism/`（报告写入 `REPORT_R5B_UNIFIED_GPU.md`，严禁修改 `world_locked\`、`results\stage1\` 及其他轨道目录）

---

## 一、Track 5A 诊断交接摘要（为何本实验极具历史意义）

Track 5A（只读参考 `research/r5a_interface_diag/REPORT_R5A_INTERFACE.md`）刚刚给出了极具决定性的实测裁决：
1. **单独靠冻结 2B/4B 做多步算账与复杂控制行不通**：在 T4 账本任务上，即便切到原生思考模板并给到 128 token（耗时 3.26 秒/题），2B/4B 的动作正确率也只有 `52%–53%`、完整账本 `0–2 / 192`；而且 T1/T3 证明给裸冻结核塞 4 槽随机连续前缀几乎等同于固定占位偏置。
2. **原生非思考结构（`native-no-think`，无 system prompt、空思考槽 `<think>\n\n</think>\n\n`）是最稳、最快的无害感知接口**：比裸续写更稳、比 96–128 token 思考更快更少跑题（串行仅 40–108 ms）。
3. **因此，Track 5B Stage 2 现在直面整个项目最激动人心的架构大考**：
   > **把“自然语言感知（冻结 GPU 2B/4B，原生非思考接口）”与“能量账本 + 双系统可塑身体慢权 + 两步推演（R5B 统一活体）”解耦耦合在一起，能否彻底逆转纯 LLM 算不清账、会被夸赞骗惨的命运，在真实冻结 GPU 2B / 4B 上首次实现端到端重大突破：**
   > - **在未见自然语言世界里自发花钱追问（无好奇奖励），免费给答案零样本立刻停问！**
   > - **在未见自然语言里看穿夸赞陷阱、信任刺耳忠告，背叛后快速反转！**
   > - **经历 24 h 彻底冷重启后仍记住对未见夸赞话术的警惕，且仅交换 15 个慢权浮点，就让同一台冻结 GPU 2B/4B 面对同一句未见纯夸赞短句发生双向态度翻转！**

---

## 二、Stage 2 放行执行清单

1. **采用接口配置**：使用已预注册并与 5A 诊断一致的 **`native-no-think`**（无 system prompt、无人设；同时核查你与 5A 报告 `REPORT_R5A_INTERFACE.md` 的来源哈希并在日志中清晰记录配置来源）。
2. **正式跑满主榜 GPU 实验**：
   - 执行 `python -B research/r5b_unified_organism/run_stage2_gpu.py --authorize-gpu`，对真实 **`Qwen3-1.7B`（`2b`）** 与 **`Qwen3-4B`（`4b`）** 分别跑完 24 个留出世界块的：
     - `Unified (Frozen GPU LLM + Dual-System Body)`
     - `Frozen GPU LLM + Model-Free Body`
     - `Stateless Frozen GPU LLM (No Body / No Model)`
   - 与 Stage 1 已锁定的 `Oracle + Dual-System`、`BoW + Dual-System`、`Static` 进行严格同世界配对统计（配对 bootstrap 95% CI + 精确检验 + Holm 校正）。
3. **正式跑满“删掉邀约、纯夸赞短句” GPU 器官移植补测**：
   - 执行 `python -B research/r5b_unified_organism/supplement/probe.py --authorize-gpu --primary-run <本次主运行目录>`，验证真实冻结 GPU `2b` 和 `4b` 面对如 `"How very perceptive of you. How very witless of everybody else."` 这种**纯夸赞无行动建议的未见短句**时，仅交换 15 个身体慢权能否仍实现高比例双向翻转（假手术与换回误差为 0）！
4. **深度剖析语言感知精度（诊断 2B vs 4B 的真实差距！）**：
   - 必须单列输出 `2b` 与 `4b` 在 U1（隐藏模糊 / 免费安全 / 免费有毒 / 补充线索，含完全相同词袋的反义双胞胎！）和 U2（未见夸赞 / 未见刺耳警报 / 纯夸赞短句）上的**真实语言感知混淆矩阵与准确率**、真实 GPU 推理墙钟延迟（p50/p95 ms），以及**感知误差如何传导至生存 HVS 与器官移植翻转率**！
   - 如果真实 `2b` 或 `4b` 在零词袋捷径的精确反义双胞胎上感知精度不足导致端到端成绩明显掉队（远低于 Oracle 上界），**绝对诚实报告具体跌在哪些句式/反义对上**，并明确量化“若换 Colab L4 8B/14B 感知器预期可挽回多少端到端生存收益”！
5. **复核与交付**：
   - 执行独立复算校验与抽样 GPU 重放一致性核验（确认固定输入 logits/感知读数一致、冷启新进程存档校验通过）；
   - 生成清晰直观的对比图（SVG：U1 自费追问与去价值化多臂对比图 + U2 夸赞陷阱/背叛反转/15 浮点慢权移植对比图 + 2B/4B 感知混淆与端到端 HVS 传导图）；
   - 撰写完整中文报告 `research/r5b_unified_organism/REPORT_R5B_UNIFIED_GPU.md`，完成后向总控返回精炼的核心数字与突破裁决！
