# island_scene_trace

隔离机制诊断工具：在本地已下载并核验指纹的 `01-ai/Yi-1.5-9B`（Base，非 Chat，固定提交 `80d5471b1eae28beae33e06eadbd4b48e74d4ce1`）上，使用 NF4 双量化、`float16` 计算、`local_files_only=True`、`trust_remote_code=False` 验证中心化活动键 + 先验均值残差 + 差值快权重写入的跨干扰延续效应。

> 说明：本工具仅用于无正式适配器底座的隔离机制试验，全部输出标记 `is_formal=false`，不替代正式个体或正式验收结论。

## 文件说明
- `PLAN_FROZEN.md`：冻结参数、双轨设计、对照定义、固定种子、事前读出与放弃线（含 `r2.1` 无键平均对照修订记录）。
- `envs_zh.py`：8 个互不重复的纯客观中文日常环境及 1 条独立自然开发轨迹的 6 条客观事件。
- `scene_memory.py`：复用 `snn_reentry` 与 `island_feedback_probe/feedback_proto.py` 的核心函数，提供频谱统计、等幅对照缩放与分布/词元倾向度量。
- `run_scene_trace.py`：离线 CUDA 执行入口（无下载、无模型回退），逐环境增量落盘并生成 `secrets.randbelow` 随机洗牌匿名盲包与隔离映射。
- `tests/test_scene_trace.py`：纯 CPU 单元测试（环境去重、先验均值、零信号不放大、频谱、协议复用与公开源码卫生检查）。

## 运行方式
单元测试（CPU，无需权重）：
```bash
python -B -m unittest discover -s research/round14_autonomous_agency/island_scene_trace/tests -v
```

离线 GPU 实测（需预先备齐本地 `01-ai/Yi-1.5-9B` 完整 safetensors 权重目录，输出目录须为空或不存在）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_scene_trace/run_scene_trace.py \
  --model-dir <MODEL_DIR> \
  --out-dir <FRESH_OUT_DIR> \
  --device cuda:0
```

主要输出：`run_manifest.json`、`natural_life_trace.jsonl`、`natural_life_summary.json`、`env_metrics.jsonl`、`free_continuations.jsonl`、`step0_distributions.jsonl`、`scene_0..7.json`、`scene_0..7_logps.npz`、`blind_scene_pack.jsonl`、`blind_scene_key_isolated.json`（应单独隔离保管）与 `scene_trace_summary.json`。
