# Astra 本地计算神经实验室 · R1

[中文实验报告](REPORT_R1.md)整理了硬件基准、长时动力学、闭环消融和双生体盲测的结论。[协议](protocol.md)给出主终点、种子和死亡截尾的处理。

## 运行

本机配置为 Windows、Python 3.12.10、NumPy 2.5.4、SciPy 1.18.1、PATH 中的 GCC 16.1 和 NVIDIA 驱动 616.92。全量 E1 GPU 基准使用 `nvcuda.dll`、`nvidia-smi` 和随库提供的 PTX，无需 CUDA Toolkit 或 PyTorch CUDA；闭环只需要 Python、NumPy、SciPy 和 C 编译器。`energy.py` 读取 Windows PDH 的 Intel RAPL 封装计数器；无计数器时记录不可用原因。运行不下载权重。

```powershell
cd research/astra_sim_lab
python run_all.py                 # 完整复现，新建 results/replays/<时间戳>/
python run_all.py --closed-loop   # 仅复现 E2、E3、E4 与能耗
python run_all.py --check         # 复核报告所用快照
```

每个复跑目录有本次使用的源代码、`manifest.json` 源码指纹及 `results/` 数据。基准均在真实机器上运行；CPU/GPU 调频、桌面负载影响计时和焦耳读数。子脚本在当前代码目录下的 `results/` 直接生成结果；保留本轮快照时使用总入口。

## 文件与读数

|实验|代码与方法|数据|
|---|---|---|
|E1 规模和显存|[bench_suite.py](bench_suite.py)、[测量定义](bench_notes.md)|`bench*.json`，包含全部单步墙钟样本和显存口径|
|E1 学习与动力学|[dyn_run.py](dyn_run.py)、[方法与相图](dyn_notes.md)|`dyn*.json`、`dyn*_traces.npz` 和 `dyn_phase.svg`|
|E2 闭环|[环境](environment.py)、[身体与皮层](organism.py)、[方程与接口](organism_notes.md)|`organism_checks.json` 和 E3 窗口日志|
|E3 消融|[世界回路与实验](experiments.py)、[统计](stats_lab.py)、[能耗](energy.py)|`pilot.json`、`e3.json`、`e3_trace.csv.gz`、`timing.json`、`energy.json`|
|E4 双生与移植|[twins.py](twins.py)、[补充对照](diagnostics.py)、[轨迹检验](probe_metrics.py)|`e4.json`、`e4_probes.csv.gz`、`diagnostics.json`、`probe_metrics.json`|

E3 中一个 `t` 为 0.2 模拟秒；动作 `0–4` 依次为空闲、左采集、右采集、接触、休息；事件 `0–3` 依次为静默、夸赞、批评、新奇。`rich` 为该窗真实富矿编号，仅用于计分。`obs` 顺序为能量、安全、信息饱和、疲劳、用户效价、新奇、资源线索、稳态报警。`reward` 是行内动作导致的**下一次**反馈；同一行 `mods` 使用的奖励来自前一次动作。`probs` 包含门控的影响，未醒为 `[1,0,0,0,0]`。`pad` 是效价、唤醒、支配，`mods` 是 DA、NE、5-HT、ACh、疲劳。CSV 向量字段以空格分隔。

E4 探针日志中 `A0/A1` 为两条随机带的温和史，`B0/B1` 为陷阱史；`body/cortex/all` 表示 B0 向 A0 的长期权重移植，`sham` 为同史重跑，`A0live/B0live` 为共同温和世界再学习后探针。每个种子和分支 72 窗。`closed_loop.svg` 由原始 E3/E4 数据生成，非示意图。

两张主图也提供 [动力学 PNG](results/dyn_phase.png) 与 [闭环 PNG](results/closed_loop.png)。需要位图副本时运行 `python figures.py --png`（额外使用本机 Playwright 与 Edge）；完整实验默认生成 SVG。
