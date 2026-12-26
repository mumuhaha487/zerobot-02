# island_free_life

面向开放连续个体的自由版运行入口（当前源码为 **schema v2 修订版**；首批真机实测与盲审记录保留在 [OBSERVATIONS.md](OBSERVATIONS.md) 与 `run_free13_9b.py`，不得将后续修订追溯认作首批结果）。

> 诚实披露：
> - **活动入口硬约束**：`cli.py start/resume` 只接受正式 `01-ai/Yi-1.5-9B` Base 修订 `80d5471b1eae28beae33e06eadbd4b48e74d4ce1` + NF4 双量化 + 经核验 `v18` LoRA + 外部可信 SHA-256 清单（`is_formal=true`）；裸底座、Qwen2.5-0.5B 与其他模型在加载前阻断。历史首批开发运行（`run_free13_9b.py` / `run_free13r4_9b.py`）仍保留为 `is_formal=false` 只读历史记录，不得称其为正式个体。
> - **私下文字绝不授权行动，也不自动公开**：模型自然文本不再经尾帧解析执行，即便写出“假设示例＋合法尾帧”也一律保持 `private_only`。唯一可写入开放媒介与本地隔离收件箱的入口是独立带外授权端口 `AuthorizedSubmissionPort`（需显式 `AuthGrant` 与令牌）。当前正式个体也没有可靠的独立授权信号，`subject_authorized_channel_reachable=false`。
> - **决定权与外部调度份额披露**：`entry_policy=activity_modulated_opportunity_v1` 只是由研究者写定的内容无关物理调度规则（依据当前脉冲、阈下膜电位均值、关联记忆读出与原生残差之比及独立门控随机流 `gate_rng`），**不代表**个体主观喜恶或奖励。它使每条事件后可真实保持 `perceived_no_call`，也让安静期能出现由先前状态驱动的非脉冲机会（无固定步数/定时器/单词触发/调用率奖励）。
> - 历史限制审计见 [LIMITS_AUDIT.md](LIMITS_AUDIT.md)；首批真机复核见 [OBSERVATIONS.md](OBSERVATIONS.md)（其中首批安静间隔实际为前两次无调用、第三次第一步放电）。

## 本次修订要点（schema v2）
1. **可靠逐条持久化队列与超窗单事件滚动分块**：新增 `external_events` 表，incoming 文件入库提交成功后才移入 `_staged/`；逐分块持久化 `consumed_tokens`、累加器与待用调制，全部词元喂入后才标 `consumed`；暂停/重开不漏不重。单条事件超过 `model_max_ctx` 时不再停呼，改为按真实窗口滚动分块，旧前缀完整归档至 `context_archive`（`lossless=0`）并保留全部新输入尾部。
2. **第 18 层调制精确重放与真实跨进程续接**：新增 `modulation_events` 表保存每次真实非零调制的绝对位置、`v_read`、`nbar`、层号与生效幅度；`_rebuild_kv_exact()` 重建 KV 时按原相对位置逐一重放，修复仅按 token 重算导致的 logits 漂移（若因滚动越窗则显式标 `evicted_by_rollover=1` 并记入 `context_archive`）。`start`/`resume` 默认开启第 18 层调制（`--disable-layer18-mod` 仅作消融），且 `--max-wall-sec` 默认无人工短限。
3. **非强制机会门**：去掉旧版默认“spike 或无条件解码”，改为内容无关的 `activity_modulated_opportunity_v1` 机会门，允许 `perceived_no_call`、`quiet_no_call` 与非脉冲机会。
4. **私语与授权行动彻底隔离 + 后果回流**：`free_engine.py` 彻底移除正文尾帧自动执行；`parse_independent_submission_channel` 仅作非授权语法诊断（恒返回 `authorized=false`）。所有经 `AuthorizedSubmissionPort` 发生的创建/修改/移除/无操作/拒绝/本地收件结果写入 `world_deltas`，再以 `label=world_consequence` 一次性回流 `external_events` 进入后续客观观察。`status` 与默认进度输出不泄露私语和事件原文。

## 文件说明
- `open_world.py`：开放 UTF-8 作品媒介、修订历史、本地隔离收件箱、`AuthorizedSubmissionPort`、`world_deltas` 与非授权语法诊断器。
- `free_engine.py`：schema v2 持续 KV、分块精确调制重放、滚动归档、可靠队列、非强制机会门、真实演化三路 PCG64 随机流（解码/噪声/门控）与安全暂停/恢复。
- `cli.py`：纯文本控制入口（`start` / `status` / `pause` / `stop` / `resume` / `inject-event` / `fixture`）。
- `run_free13_9b.py`：首批（schema v1）历史实测脚本，保留未改。
- `run_free13r4_9b.py`：复用既有免费 T4 对两段机器计时中止锚点的逐词元核验续接诊断及新版独立跨进程短程验收脚本。
- `tests/_free_stub_worker.py` 与 `tests/test_free_life.py`：仅限测试目录的 CPU 小型假模型、真实跨 OS 进程续接与队列防丢测试。

## 可直接运行命令
1. CPU 单元测试（含真实跨 OS 进程带非零调制暂停/续接、3 事件队列防丢、超窗单事件滚动与免责尾帧不执行）：
```bash
python -B -X utf8 -m unittest discover -s research/round14_autonomous_agency/island_free_life/tests -v
```
2. 独立授权端口与后果回流工程夹具（标 `fixture_test_write`）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py fixture --home <FRESH_DIR>
```
3. 启动、查看、投递事件、暂停、恢复与停止（仅正式 `Yi-1.5-9B Base + NF4 + v18`；默认开启第 18 层调制，无人工短限）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py start --home <FRESH_DIR> --model-dir <MODEL_DIR> --adapter-dir <V18_DIR> --trusted-manifest <EXTERNAL_MANIFEST_JSON> --device cuda:0
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py status --home <RUN_DIR>
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py inject-event --home <RUN_DIR> --text "<客观中文事件>"
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py pause --home <RUN_DIR>
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py resume --home <RUN_DIR> --model-dir <MODEL_DIR> --adapter-dir <V18_DIR> --trusted-manifest <EXTERNAL_MANIFEST_JSON> --device cuda:0
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py stop --home <RUN_DIR>
```
4. 仅作隔离诊断（锚点核验续接与新版真实跨进程验收，分三步独立进程执行）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/run_free13r4_9b.py anchors --model-dir <MODEL_DIR> --prior-anchors-dir <PRIOR_ANCHORS_DIR> --out-dir <FRESH_ANCHORS_DIR> --device cuda:0
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/run_free13r4_9b.py proc1 --model-dir <MODEL_DIR> --out-dir <FRESH_R4_OPEN_DIR> --device cuda:0
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/run_free13r4_9b.py proc2 --model-dir <MODEL_DIR> --out-dir <FRESH_R4_OPEN_DIR> --device cuda:0
```

## 当前剩余限制
- 正式 `Yi-1.5-9B Base + v18` 仍无可靠独立授权信号（`subject_authorized_channel_reachable=false`），私语一律不执行、不外发。
- 发生 `context_window_rollover` 后，早期历史与被逐出的早期调制无法再参与活跃 KV，已显式记为有损（`lossless=0`、`evicted_by_rollover=1`）。
- 机会门由研究者物理规则调度，非个体自愿决定；请勿将调用率当作奖励或胜负。
- 跨 GPU BF16/FP16 重建调制 KV 的数值误差需以实卡对账为准，一旦不能逐词元等价即停止该项续接。
