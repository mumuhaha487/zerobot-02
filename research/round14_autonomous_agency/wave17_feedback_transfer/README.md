# Wave 17：自生序列的短时回流

先读[两批复核与判定](REVIEW.md)。冻结的小型随机模型在短时外部测量中出现概率变化；零输入 512 步后，所有调制在实际加法中失效。两批都没有使用正式 9B。

- 首批：[方案](PLAN_FROZEN.md)、[更正报告](REPORT_WAVE17.md)、[逐条记录](diagnostics/wave17_feedback.json)。
- 补证：[方案](r2/PLAN_R2_FROZEN.md)、[成对分布与时机](r2/REPORT_R2.md)、[原始记录](r2/diagnostics/r2_feedback.json)、[校验入口](r2/README.md)。

## 首批复算

- 运行号：`wave17_feedback_20261225T022057Z`；基线 `e8c0061fbcd560909cafa85b2f83fd2db4accb46`。
- 采集脚本的默认输出指向归档文件。独立复算须用 `--out` 指定新路径，测试只读归档。
- 复算：`python -B run_wave17.py --out <系统临时目录/新路径>`；测试：`python -B -m unittest discover -s tests -v`。
- 模型：本地 torch 冻结随机因果 Transformer（无语义线路诊断，非 9B）；无网络/GPU/真实工具；公开数据仅运行号与相对路径，不含内部任务号、私有路径、原文或凭据。
- 注意：原始 JSON 的 `wall_seconds` 字段受脚本 `t0` 复用影响为 perf_counter 绝对值；脚本已修正，实际耗时约 4 秒（UTC 落盘 02:24:35–02:24:39Z），未改写原始采集文件。
