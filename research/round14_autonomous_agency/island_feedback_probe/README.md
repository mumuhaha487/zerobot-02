# 静默记忆与弱回流隔离探针（CPU 离线）

> **历史只读**：本目录基于 `Qwen2.5-0.5B` 的诊断结果已停用，运行入口已阻断；其结论存疑，不得作为活动个体、选型或参数依据。唯一允许的活动底座见 [../MODEL_POLICY_YI9B_ONLY.md](../MODEL_POLICY_YI9B_ONLY.md)。

本目录为独立隔离诊断脚本，不修改 `isolated_life_v1`、旧测试或任何常驻个体。所有路径均通过命令行参数传入，禁止写死本机路径、运行号或外部服务；运行强制 `CUDA_VISIBLE_DEVICES=""`、`local_files_only=True`、`trust_remote_code=False`、最多 3 个 CPU 线程。

## 一、冻结参数（未根据输出调参）

- 协议与种子：复用 `snn_reentry/config/frozen_protocol_v2.json`（`PlasticSNN` 初始化 `73501`，背景噪声流 `73201`，`noise_sigma=0.12`，捕获/调制层 `18`）。
- 唯一改动原理（相对旧版 `isolated_life_v1` schema v2）：
  1. 对 SNN 活动键与查询做跨神经元均值中心化（`a_c = a_raw - mean(a_raw)`），仅限 L2 上界 `1.0`（零保持零，不放大微弱信号，也不把第一段减成零）。
  2. 关联矩阵改用带先验均值残差的在线差值写回（`delta_eta=0.2`，`mean_lr=0.2`；首段先验均值为 0 以保留首段信息，后续段减去先验均值并减去预测 `M^T a`）。
  3. 静默步可选把 `v = M^T s` 经原固定正交投影 `bn_input`（不做 RMS 归一化）弱回流回 `PlasticSNN.step(u=...)`，幅度为 `feedback_gain * tanh(||v|| / (nbar + 1e-8))`（`feedback_gain=0.5`，严格上界 `<= 0.5`，小信号线性趋零）。
- 静默衰减：`0.999` / 步；假方向对照 `M_sham = Q @ M`（随机正交矩阵 `seed=73701`，精确保持 Frobenius 范数和全部奇异值，破坏神经元—隐层对应关系）。
- 第 1 步旧存档四支噪声种子：`110000..110255`（同一存档，非 256 个独立个体）；第 2/3 步快状态匹配噪声种子：`120000..120063`（每组 `512` 步上限，保留未触发）；自主生成样本数：`8` 段（解码种子 `73002..73009`，零文字输入，`max_new_tokens=24`）。

## 二、复算与单测命令

```powershell
# 单元测试（含公开目录清洁检查）
python -B -u -X utf8 tests/test_feedback_proto.py -v

# 运行完整 CPU 离线探针（需显式传入两个只读旧备份数据库与新输出目录）
python -B -u -X utf8 run_probe.py `
  --db-step16 <只读第16步备份.sqlite3> `
  --db-step116 <只读第116步备份.sqlite3> `
  --out-dir <新输出目录> `
  --threads 3 `
  --part1-seeds 256 `
  --part2-seeds 64 `
  --n-episodes 8 `
  --max-new-tokens 24 `
  --feedback-gain 0.5
```

可选 `--model-path <本地完整Qwen2.5-0.5B-Instruct目录>` 覆盖默认离线缓存扫描。

## 三、输出文件说明（写入 `--out-dir`）

- `part1_checkpoint_audit.json`：第 16 步重建、16→116 精确回放、四支噪声配对时机对比与单段秩-1 读出反例。
- `episodes.jsonl`：8 段同起点零文字真实自主输出与写回统计（含原文、token、脉冲数、范数）。
- `downstream_real_cpu.jsonl`：从真实放电步触发的下游 CPU 生成记录（含完整分母、未触发保留、干预幅度与原文）。
- `blind_text_pack.jsonl` / `blind_key_isolated.json`：随机编号的匿名文本包与隔离条件表，用于盲评时避免曝光条件。
- `geometry_arrays.npz`（`allow_pickle=False`）：键与隐状态余弦矩阵及向量。
- `probe_summary.json`：全批参数、竞争与奇异值谱、零噪声自锁稳定性、静默时机特异性对照及单独标注的定点强制首步 logits 测量。

## 四、纠错说明（读取错位修复）

- 旧版初跑中，`_evolve_matched_silence` 在首个放电事件后继续在同一 `snn` 与 `m_work` 上演化了 7 步再返回 `snn_at_event` / `m_at_event`，因此旧版的 18 条下游生成与定点首步 logits 测量实际读取的是 **`t+7`（延迟 7 步）状态**；首次放电时刻本身不受影响。
- 现已修复为在首事件当刻 `t` 立刻复制快照，后续 7 步在独立副本上执行，并为 `run_probe.py` 与 `rerun_r4_from_r2.py` 增加防覆盖保护（拒绝写入已有结果）。
- 若只需在不重跑 8 段生成、256/64 批次的前提下补测受影响的 18 条首事件当刻下游与定点 logits 探针，可运行：

```powershell
python -B -u -X utf8 rerun_r4_from_r2.py `
  --r2-dir <只读旧探针输出目录> `
  --out-dir <全新补测输出目录> `
  --threads 3
```

## 五、在途只读前瞻计时旁路与匿名洗牌说明

- [sidecar_timing_watch.py](sidecar_timing_watch.py) 仅以 SQLite URI `?mode=ro` 在线备份与日志尾读观测在途开发个体，不做模型推理、不用 GPU、不写入或锁定原运行目录；以 `budget_ledger` 预扣步号对应的 UTC 作为真实调用开始界限（`events.utc` 仅为生成结束回执），严格区分 `prospective_prior`、`same_second_ambiguous`、`after_prededuct_before_event_end`、`ledger_missing_ambiguous`、`retrospective_reconstruction`、`retrospective_late`、`missed_intermediate_events` 与 `censored_at_run_end`，并拒绝跨运行号、非同配置及快照步与事件步不齐的预测。

```powershell
python -B -u -X utf8 sidecar_timing_watch.py `
  --live-dir <在途存档目录> `
  --out-dir <全新旁路输出目录> `
  --seed-earlier <可选较早已封备份> `
  --seed-later <可选较晚已封备份> `
  --expected-run-id <运行号> `
  --expected-config-sha256 <可选配置指纹> `
  --target-pid <在途PythonPID> `
  --poll-seconds 2.0 --max-seconds 7500
```

- `run_probe.py` 中原固定匿名洗牌种子已改为 `secrets.randbelow(2**31)`（随机种子仅写入隔离条件表 `blind_key_isolated.json`，不影响任何实验数学或历史归档）。
- 匿名核实汇总见 [DIAGNOSTIC.md](DIAGNOSTIC.md)。

## 六、边界与局限

- 本探针仅作开发模型（CPU、`Qwen2.5-0.5B-Instruct`）的机制证伪诊断，不等同正式 `Yi-1.5-9B` 个体或独立审核。
- 固定查询首步 logits 测量已在结果中单独标明为强制测量，不能作为自主触发或语义保持证据。
