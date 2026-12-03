# Stage 2 冷醒与固定输入复核

在仓库根目录运行。GPU 主榜须已完成，且 GPU 已交还控制者：

```powershell
$base = "research/r5b_unified_organism"
python -B "$base/stage2_replay/audit.py" --authorize-gpu --cuda-device 0 --run "$base/results/stage2_gpu/20261203T065948516835Z" --profile-5a "$base/stage2_handoff/native_5a.json"
```

程序先核对主榜、锁定代码、接口配置、5A 的证据文件。每个 GPU 子进程另会核对实际 GGUF、桥接代码和原生 shim 的哈希。若父进程用空的 `CUDA_VISIBLE_DEVICES` 屏蔽了 GPU，`--cuda-device 0` 只给新子进程开放物理 0 号卡。

**冷醒。** 对每个模型另起一个 Python 解释器。三种实验臂、24 个区块、A/B 两个阶段共 288 个存档。每个存档只携带 `slow/T/R`，按记录的种子创建新身体，确认睡眠与唤醒相隔 86,400 个模拟秒。按锁定测试集的第 2 号访问重建同一对话语，合法动作是 0、1，剩余步数参数为 2。每条话语清空模型 KV，每个存档新建感知和动作缓存；同一进程内复用已载入的只读权重。两个有身体的臂经过五路感知，stateless 直接由冻结模型选动作。模型不接收主榜分数。程序按主榜保存的原方向逐项比较 576 个分数，输出概率、两边的分数、差值和输入哈希。

**固定输入。** 每个模型另起两个独立的 Python 解释器，用同一锁定接口处理五条未出现在语料中的句子。程序在原生前向输出和五个候选取值之间采集完整词表。每次记录实际计算的 token 序列哈希、完整小端 float32 向量的 SHA-256、全词表首选 token、A 至 E 的五个分数以及独热感知向量。即使首选相同，也逐词计算两次结果的最大绝对差。

**证据。** 默认目录为 `stage2_replay/runs/<UTC时间>/`，也可用 `--out` 指定该工具目录内的新目录。六个子进程串行使用 GPU。目录下保留 `report.json` 和每个子进程的原生日志；传输用的临时存档、完整浮点数组和编译缓存会自动清理。报告的 `models.<别名>.backend_logs` 核实 GPU 型号、实际权重文件、全部层、CUDA 模型/KV/计算缓冲，以及上下文配置。主榜原生库每次载入覆盖同一日志，`main_last_load` 对应该模型最后一次载入。退出码 0 且报告状态为 `exact` 表示全部逐项相等、后端日志检查通过；`differences` 保留逐项差异，`failed` 记录中止原因。

**CPU 验证。** 以下命令使用现有单块模拟主榜，验证六个新进程、12 个存档及差异检测：

```powershell
$base = "research/r5b_unified_organism"
python -B "$base/stage2_replay/audit.py" --smoke --run "$base/results/stage2_cpu_smoke/20261203T062934961775Z"
python -B -m unittest discover -s "$base/stage2_replay" -p test_replay.py -v
```
