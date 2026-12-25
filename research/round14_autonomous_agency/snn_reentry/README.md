# snn_reentry

本目录整合了 `exp03_reentry` v2 的公开源码、两版配置、必要测试与既有事前约定，并新增**默认关闭的外部内容探针**。原隔离试验未被修改；未复制旧日志、旧测试输出或临时文件，因此旧文档中提到的 `SELFTEST_RESULTS.md` / `SELFTEST_OUTPUT.txt` 不在本目录。

## 目录

- `reentry/`：v2 自然模式源码（`protocol.py`、`model_entry.py`、`runtime.py`、`snn.py`、`branch.py`、`mapping.py`、`sampling.py`、`audit.py`、`cli.py`）及新增 `probe.py`。
- `config/frozen_protocol.json`、`config/frozen_protocol_v2.json`：v1/v2 冻结协议；默认仍为 v2。
- `config/content_probe_v1.json`：外部探针冻结配置（默认关闭；固定 512 步；独立解码种子 73701）。
- `PREREGISTRATION.md`、`PREREGISTRATION_V2_ADDENDUM.md`：既有事前约定（历史文件，保持原样）。
- `PREREGISTRATION_CONTENT_PROBE.md`：新增外部探针事前约定。
- `tests/test_invariants.py`：保留的 v2 自然模式接口/不变量测试（仅移除未复制旧文件的哈希要求）。
- `tests/test_content_probe.py`：新增探针不变量测试。

## 自然模式（默认，行为保持 v2）

真实入口只构造 `FormalBackend`，显式给出本地模型/适配器目录，不联网、不下载、不回退夹具或小模型；缺资产/依赖/CUDA 显式失败。默认五臂为 `normal`、`cut_first_feedback`、`scrambled_first_feedback`、`call_no_branch`、`matched_random_branch`，默认两种静默模式为 `silent_exact`、`background_noise`。

```text
python -B -m reentry.cli --help
python -B -m reentry.cli \
  --model-path <本地 Yi-1.5-9B Base 目录> \
  --adapter-path <本地 v18 适配器目录> \
  --start-text-file <中性场景文本文件> \
  --unrelated-text-file <无关经历文本文件> \
  --out-dir <新输出目录>
python -B -m reentry.audit --run-dir <输出目录>
```

未传 `--content-probe` 时不产生 `probe/`，自然 `trajectory.jsonl`、`summary.json`、`manifest.json`、`index.json` 与分母保持 v2 语义。

## 外部内容探针（默认关闭，显式 opt-in）

```text
python -B -m reentry.cli --content-probe ...（其余参数同上）
```

- 仅当显式传入 `--content-probe`（或运行时显式传 `probe_config`）才启用；默认关闭。
- 对每个非中止臂，在“首次生成→无关经历结束”的同源 SNN 状态上复制观察副本，按 `content_probe_v1.json` 固定的 `silence_steps=512` 做零输入、零噪声、`plastic=True` 的完整演化；中途脉冲只记录，不提前截断、不按事件时刻分组选时。
- 随后在副本上仅做一次 BOS-only、fresh KV 外部调用；调制输入使用**探针时刻**的 `r_trace`（`probe_trace_source=current_probe_snn_r_trace_after_fixed_steps`），不使用自然分支较早的 `event_step` 迹。调用种子固定为 `73701`，与自然种子分离。
- 五臂按各自自然首段反馈策略运行，探针调用支路分别为 `normal`/`normal`/`normal`/`off`/`sham`。
- 结果只写入 `probe/probe.jsonl`、`probe/manifest.json`、`probe/summary.json`，不写入自然轨迹，不写回 SNN，不改变自然随机流、步数、调用或分母。探针调用标记 `external_probe=true`、`autonomous_activity=false`、`counts_as_natural_reentry=false`，并单独统计分母。
- 缺 BOS → `blocked_no_confirmed_bos`（不调用、不替换）；缺资产/依赖 → 启动失败；调用失败 → `failed`；首次生成直接结束 → 记录 `first_generation_status=called_direct_end` 与 `first_generation_direct_end=true`；臂中止 → `not_run_arm_aborted`。
- 探针不添加预设主题、提示词、记忆检索、自动判分或模型自评；输出变化不等于语义成立，随机桥只作同强度信号对照。
- 有效干预测量：`branch.py` 除保留加法前的 `max_observed_delta_norm` 外，在原始 dtype 下比较修改前后的最后位置，记录 `max_effective_delta_norm`、`effective_changed_calls`、`effective_changed_values_total` 与 `first_call`（首次/BOS 步是否真正改变），并区分 `intervention_status`：`off`、`not_executed`、`theoretical_zero`、`nonzero_but_rounded_to_zero`、`effective_change`；新小数不做四舍五入。长静默后的极小 `r_trace` 经 fp16/bf16 转换或与激活相加时可能完全消失，因此“hook active / 加法前非零”不等于已传递。夹具或失败调用无实测 hook 统计时标为 `unmeasured`，不按零影响计。`probe/summary.json` 的 `effective_intervention` 把 `off` 与 `not_executed`（含 active 但 0 次 hook）作为明确的非测量独立分类，与 `unmeasured`、缺 BOS 阻断、中止跳过分开计数；它们不进入实测变化/未变化、实测首步或实测最大值分母或数值（无实测时 `measured_max_effective_delta_norm` 为 null），完整计数与分母不删。该改动只做测量，不改变 gamma、rank、等待步数或任何冻结协议。

## 测试

```text
python -B -m unittest discover -s tests -v
```

测试只使用本地 CPU 非语言夹具（`FixtureBackend`/`TinyFixtureLM`），不是研究模拟、不是真实 9B 证据。未验证项：真实 Yi-1.5-9B Base + v18 资产加载、真实 BOS、GPU 运行、真实前缀一致性、真实探针输出及 512 步固定时长是否合适；本目录不产生正式研究结论。
