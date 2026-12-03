# R5A 接口诊断

[中文研究报告](REPORT_R5A_INTERFACE.md) · [复核结果](results/verification.json) · [同世界配对比较](results/paired_scale.json)

从仓库根目录使用 PowerShell：

```powershell
# 从头运行两档模型，旧结果留在同目录的 results_before_* 中
python -B research/r5a_interface_diag/run_r5a.py --fresh

# 中断后继续，复用已完成的特征和试次
python -B research/r5a_interface_diag/run_r5a.py

# 只用 CPU 从已存结果核分、生成报告和图表
python -B research/r5a_interface_diag/run_r5a.py --verify-only

# 只校验交付文件的 SHA-256，不重写文件
python -B research/r5a_interface_diag/verify_manifest.py
```

运行环境为 Windows x64、已安装 CUDA 驱动的 RTX 3070 Laptop、固定 b6800 运行库和 GGUF、Python 3.12。软件包版本在复核 JSON 的 `environment` 中；生成图表的检查使用 Edge。专用 DLL 与源码一并交付，重建需要 MinGW-w64 g++。GPU 实验一次只运行一个入口进程。

| 路径 | 内容 |
|---|---|
| `results/{2b,4b}/t2.json` | 五个主接口与两个桥接对照、正反判定分数、分族和训练折外结果 |
| `results/{2b,4b}/t4.json` | 同文裸问、四档原生预算、逐题动作、四字段账本和真实延迟 |
| `results/{2b,4b}/{T1,T3}_body.json` | 六个身体接口的效用、应翻正确、误翻、训练选参与逐条证据 |
| `results/{2b,4b}/zero_serial.json` | T2/T4 全部留出题的单请求原生零思考对照 |
| `results/caller_batch_timing.json` | 同步 API 调用方看到的整批墙钟和吞吐 |
| `results/ledger_diagnostic.json` | 账本格式放宽、数字出现与条件算对率的事后诊断 |
| `history/2b_t4_zero_before_alignment.json` | 对齐 R4B 原问尾前的先导记录，单列，不进入主表 |

普通断点恢复适用于相同代码和模型。更换后端、分组、读出、模板或预算时使用 `--fresh`。本轮使用的训练数据、留出题和模型均从 R4 目录只读载入。
