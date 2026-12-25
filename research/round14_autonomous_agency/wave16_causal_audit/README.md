# Wave 16：再次收到材料，是谁的决定？

[技术复核与结论更正](REVIEW.md)为本批判读入口。研究分支基线 `c8a34cb`。两条环境材料只入库一次，原调度在 80 拍内给模拟接收端发了 9 次相同输入。该实验能解释请求怎样发生，没有在正式 9B 上测试它会怎样回答。

| 批次 | 方案与证据 |
| --- | --- |
| r1 历史与 CPU 筛查 | [计划](PLAN_FROZEN.md)、[初报](REPORT.md)、[历史记录](diagnostics/r1_alternative_opportunity.json)、[SNN](diagnostics/r1_snn_cpu_audit.json) |
| r2 原程序隔离运行 | [追加约定](PLAN_R2_ADDENDUM.md)、[初报](REPORT_R2.md)、[逐拍与回执记录](diagnostics/r2_original_step_tick.json) |
| r3 单因素与重播核对 | [补证约定](r3/PLAN_R3.md)、[结果](r3/REPORT_R3.md)、[调度与历史](r3/diagnostics/r3_controls.json)、[反馈与审核器](r3/diagnostics/r3_snn.json) |

## 复核方式

- 从 [原始诊断目录](diagnostics/) 开始。对照 [r2 执行代码](run_r2_original.py) 与[原调度](../open_v2_r14/r14_open_v2_natural_daemon.py)。原报告和机器标签保留初判；所有归因以复核更正为准。
- 在本目录运行 `python -B -m unittest discover -s tests -v` 和 `python -B -m unittest discover -s r3/tests -v` 检查冻结版本的行为。部分测试复现当时的错误，包括审计器漏报，测试通过只表示能复现该版本。
- 历史采集脚本保存当时的默认输出路径和运行号。复算时务必使用 `--out` 指向不同的新路径，不覆盖原记录。涉及私有快照及本机服务的采集不属于离线复算，目录中没有私库、权重或运行凭据。
