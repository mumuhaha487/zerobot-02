# Wave17 r2

- 运行号：`wave17_feedback_r2_20261225T023000Z`；基线 `e8c0061fbcd560909cafa85b2f83fd2db4accb46`。
- 计划：`PLAN_R2_FROZEN.md`；报告：`REPORT_R2.md`。
- 原始记录：`diagnostics/r2_feedback.json`（含 g0 原始 logits/trace 数组）；测试：`tests/test_r2.py`。
- 复算：`python -B run_r2_feedback.py --out <系统临时目录/新路径>`（勿覆盖采集文件）；测试：`python -B -m unittest discover -s tests -v`。
- 模型：同 r1 的冻结随机因果 Transformer + 原 SNN/投影/调制（float32 CPU，非 9B/无语义线路诊断）；公开文件不含内部任务号、私有路径、凭据、原文或会话。
