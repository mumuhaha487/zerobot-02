# Wave16 r3

运行号：`wave16_r3_20261225T014119Z`。仅新增本目录；r1/r2 封存不动。

- 协议：`PLAN_R3.md`
- 报告：`REPORT_R3.md`
- 复现：`python -B run_r3_controls.py --out <临时输出>`（快照对账需显式 `--snapshot <已封存只读快照>`；无路径参数则标 not_tested）、`python -B run_r3_snn.py --out <临时输出>`
- 测试：`python -B -m unittest discover -s tests -v`（2 项，独立临时输出）
- 原始记录：`diagnostics/r3_controls.json`、`diagnostics/r3_snn.json`
- 边界：无网络/GPU/真实模型/真实工具；假 T4 虚拟无行动非 9B；合成材料与人工状态已标；公开文件不含任务号、私有路径、凭据、会话或原始文本。
