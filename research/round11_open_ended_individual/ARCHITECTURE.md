# ZeroBot-02 第十一轮系统架构设计（ARCHITECTURE）

## 一、设计原则（彻底告别“一题一算法”与“从未跑通的拼装系统”）

第十一轮的核心工程与科学决策是：**实验验证与线上常驻运行共享同一套核心模块**——统一认知核心 [core/cognitive_core_v2.py](core/cognitive_core_v2.py) 与来源隔离持久化记忆 [core/memory_store.py](core/memory_store.py) 既接受跨异构环境与简单基线的严格统计考验（Exp A/E/F），又直接驱动 Ubuntu 服务器上的真实常驻个体 `ZeroBot-Individual-01`（`runtime/individual_daemon.py`）。

```mermaid
flowchart TD
    Feeds["现实经历输入源 (系统遥测 / 公开无引导信息流 / 外部事件)"] --> Ingest["R01 幂等事件接收器 (SQLite WAL)"]
    Ingest --> Mem["R05-R06 来源隔离记忆库 (OBSERVED_FACT / EXTERNAL_INFO / MODEL_GUESS 隔离区 / FALSIFIED_BELIEF)"]
    Ingest --> Core["R04 统一冻结认知核心 CognitiveCoreV2 (h_entity 与 h_action 解耦 + 异方差去噪 + 2层非线性前瞻)"]
    Core --> Gate{"R07 经验校准唤醒门控 + R14 预算/休眠 + R15 复读熔断"}
    Gate -- "低于张力 / 预算耗尽 / 冷却" --> Silent["自然沉默与离线重放衰减 (0 模型调用)"]
    Gate -- "真实张力 + 待处理显著事件" --> LLM["R08 真实自托管模型适配器 (01-ai/Yi-1.5-9B 只读 /v1/completions)"]
    LLM -- "离线/断连 (R17)" --> Degrade["诚实降级: 仅推进内部时间线与核心状态, 严禁伪造台词"]
    LLM -- "真实输出" --> Parse{"R09-R12 语义去重想法 & 原始委派意图解析"}
    Parse --> Guess["写入 MODEL_GUESS 隔离区 + open_ideas (保留 source_event_ids)"]
    Parse -- "模型自主表述求助意图" --> Hub["R11-R13 只读工具与外部 Agent 适配接口 (意图与执行严格分离)"]
    Hub --> Advice["返回写入 AGENT_ADVICE 供后续检验/质疑"]
    Core --> Ckpt["R18-R22 完整 JSON 检查点保存与回退"]
    Mem --> Obs["R20 只读观察服务 (独立端口 18701: /health, /api/status, /api/events, /api/ideas, /api/milestones)"]
```

---

## 二、核心模块与边界划分

| 层级 | 源码路径 | 核心职责 | 明确区分的确定性工程逻辑 vs 认知/学习逻辑 |
|---|---|---|---|
| **统一认知核心** | `core/cognitive_core_v2.py` | 12 维跨环境共享潜空间、`h_entity` 与 `h_action` 显式分离、异方差偶然方差 vs 结构漂移判别、双头 2 层 MLP 预测集成、3 步内部前瞻、自然衰退与离线重放 | **学习/动力学**：权重 `w1/w2/v`、偏好 `h_entity/h_action`、残差方差 `noise_stats` 与 `tension` 全部由在线经历更新；**工程封装**：JSON 序列化与维度折叠投影。AST 审计保证零环境专属分支。 |
| **来源隔离记忆** | `core/memory_store.py` | SQLite WAL 持久存储、幂等事件表、7 类严格来源分区、语义指纹去重开放想法表、委派意图原始审计表、能力 Beta 后验表、完整检查点表 | **确定性工程**：ACID 事务、WAL、幂等键去重、7 类隔离边界（防止 `MODEL_GUESS` 混入 `OBSERVED_FACT`）；**动态演化**：衰减与访问冷却权重。 |
| **模型推理适配** | `adapters/llm_adapter.py` | `Yi9BCompletionsAdapter` 对接真实在线 `01-ai/Yi-1.5-9B` 只读 `/v1/completions`；`NullOfflineAdapter` 离线诚实降级 | **确定性工程**：限频、熔断、超时、Token/延迟计量；**模型生成**：100% 由真实自托管模型产生，严禁离线伪造文本。 |
| **工具与委派层** | `adapters/agent_delegation.py` | 统一只读工具接口（安全计算器、公网只读检索、Pi 沙盒探针、外部专家意图落盘） | 仅从模型原始输出检测求助线索，不改写原始意图；高副作用操作默认关闭。 |
| **常驻守护与观察** | `runtime/individual_daemon.py` | 单实例文件锁、单调时间线、日常无引导信息流、预算休眠、循环检测、检查点回退、墙钟里程碑与只读观察 HTTP (`18701`) | 明确界定：时钟/心跳/锁/日志/HTTP 属工程基础设施，不等同于自主思维。 |

---

## 三、显式披露的 7 项必要人工先验（`CoreV2Params`）

1. **固定 12 维跨环境共享潜空间折叠**（允许同一实例跨越任意维度环境而无需重初始化）。
2. **双头 2 层非线性预测集成**（通过两头分歧估计可约认识论不确定性）。
3. **异方差偶然方差折扣与定向漂移判据**（用滑动均值残差平方与中心方差比值分辨白噪声与结构突变）。
4. **独立标量结果预测头**（在零奖励世界中严格维持 `0.0` 休眠）。
5. **实体特征慢偏好 `h_entity`（权重 `0.72`）高于动作槽位习惯 `h_action`（权重 `0.12`）**。
6. **短期实体习惯化疲劳 `h_fatigue`**（避免停滞于单一点）。
7. **2–3 步内部前瞻折扣 `gamma=0.58` 与空转自然遗忘衰减**。
