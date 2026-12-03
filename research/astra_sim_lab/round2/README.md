# Round 2A 本地实验库

[中文主报告](REPORT_R2_SIM.md) · [事前判分口径](protocol.md) · [一键复跑记录](results/replays/20261203-112809-623109/manifest.json)

```powershell
cd research/astra_sim_lab/round2
python run_r2.py              # 独立目录内重跑 GPU、觅食、跨日移植、工具性检验
python run_r2.py --cpu-only   # 无 NVIDIA GPU 时只重跑行为实验
python run_r2.py --check      # 在本轮快照上核对原始记录与报告终点
```

实测环境：Windows、Python 3.12.10、NumPy、MinGW-w64 C++17 编译器、NVIDIA RTX 3070 Laptop（驱动 616.92）。运行不需要模型、网络或 PyTorch。完整流程各阶段串行，数值库线程上限为 1。报告引用的原始快照在 `results/`；独立复跑在 `results/replays/<时间戳>/results/`。在本目录直接运行下列子脚本会写本目录的 `results/`，要保留快照请用总入口。

|实验|运行入口|主数据与审计|
|---|---|---|
|A1 事件驱动内核|[a1_run.py](a1_run.py)；[核实现与计时口径](a1_notes.md)|[a1.json](results/a1.json)，各工况逐 tick `a1_*.npz`、[延迟复核](results/a1_audit.json)|
|A2 冻结皮层觅食|[a2_run.py](a2_run.py)、[机制说明](a2_notes.md)、[独立统计](score_a2.py)|[576 项原始记录](results/a2_metrics.json)、[按块判分及区间](results/a2_inference.json)|
|A3 冷重启与 2³ 移植|[a3_run.py](a3_run.py)、[跨日睡眠与盲识别协议](a3_protocol.md)|[三臂汇总](results/a3.json)、[32 块与逐个体探针](results/a3_blocks)、[身份抽样审计](results/a3_audit.json)|
|D4 门控材料世界|[物理规律与身体](d4_model.py)、[开发和留出流程](d4_run.py)|[开发时锁定的候选](results/d4_lock.json)、[四臂统计](results/d4.json)、[原始动作和地图分子](results/d4_held_trace.npz)|

`a2_metrics.json` 的 `hvs_num / hvs_den` 是每种子舒适窗比例，`hit_num / hit_den` 是反转后稳态命中率。`a1.json` 的 `event` 为设备时延，`wall` 为主机同步时延。`d4_held_trace.npz` 按干预臂保存 `[种子块, 探针机会, 4个原子操作]` 的实际动作；完整序列频率与仅第一步的启动率可分别复算。
