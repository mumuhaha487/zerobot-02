# 安静之后，哪种经历能影响下一次活动？

[复核与反例](REVIEW.md) | [可直接采用的研究成果](LITERATURE.md)

两条经历在少数探测中改变了放电时间。同拍触发的 167 对，后续分数完全相同。另有 5 对异拍、20 对均未触发。

离线 Windows CPU 非语义机制诊断：检验冻结随机小模型（`ToyCausalLM`）两段自由采样跨过 32 个相同无关输入与 512 步零输入静默演化后，局部阈值偏移 `θ` 与局部预测循环权重 `W` 在隔离快变量条件下是否特异地影响后续新放电群与冻结层读出，并与更低存储的非脉冲基线及研究者侧历史方向一致性对照。

- [PLAN_FROZEN.md](PLAN_FROZEN.md)：运行前冻结的设计、公式、参数、种子、分母与放弃线
- [REPORT_WAVE18.md](REPORT_WAVE18.md)：完整结果、失败样本和复算方式
- [run_wave18.py](run_wave18.py)：原运行脚本，默认输出路径为归档目录，另做实验须以 `--out-dir` 指向新位置
- [tests/test_wave18.py](tests/test_wave18.py)：单元测试与归档复算
- `data/`：`wave18_summary.json`、`wave18_scenes.jsonl`、`wave18_trials.npz`（`allow_pickle=False`）

本目录仅为机制反证，不代表真实个体或自然发生，正式四门仍为 0/4。
