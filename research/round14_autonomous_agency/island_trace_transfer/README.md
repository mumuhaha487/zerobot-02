# island_trace_transfer

隔离诊断工具：复用本地已缓存 `01-ai/Yi-1.5-9B`（Base，非 Chat，固定提交 `80d5471b1eae28beae33e06eadbd4b48e74d4ce1`）及既有 `snn_reentry` / `island_feedback_probe` / `island_scene_trace` 组件（只读复用，不修改已发布代码），检验同一客观场景 `X` 下两段真实自由续写 `Y` / `Y'` 经过 4 条无关事实 `U` 与静默期后，是否在离线同键交叉读出以及全新无关观察 `N` 的单步层 18 融合中留下可区分痕迹。

> 全部输出显式标记 `is_formal=false`，不替代正式个体或自然惦记证据。

## 文件
- `PLAN_FROZEN.md`：冻结方案、参数、分母（8 场景）、6 支表达对照、中止线与双配盲包契约。
- `envs_11_zh.py`：8 个全新互不重复的纯客观中文日常场景（`X`, `4×U`, `N`）。
- `trace_analysis.py`：离线同键交叉读出、残差对齐指标与 `Y`/`Y'` 双配随机匿名包构造。
- `run_trace_transfer.py`：离线 CUDA 执行入口（无下载、无回退、无 `BOS` 孤立调用）。
- `tests/test_trace_transfer.py`：CPU 单元测试与程序级冒烟测试。

## 命令
CPU 测试：
```bash
python -B -m unittest discover -s research/round14_autonomous_agency/island_trace_transfer/tests -v
```

离线 GPU 运行（需预先备齐本地 `01-ai/Yi-1.5-9B` safetensors 目录，输出目录须为空或不存在）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_trace_transfer/run_trace_transfer.py \
  --model-dir <MODEL_DIR> \
  --out-dir <FRESH_OUT_DIR> \
  --device cuda:0
```
