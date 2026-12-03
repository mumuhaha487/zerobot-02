# R7 本地复现

从本目录运行。保留仓库中 R5B 的锁定语料、身体、GGUF 和 R6A 的发布文件。CPU 闭环、预测与评分使用 Python 标准库；SVG 视觉检查另用本机 Edge 或 Chromium、Playwright 和 Pillow。命令都只在本目录落盘。

## 重放已采集读数

```powershell
python -B audit_inputs.py before
python -B epfc.py predict --model 8b
python -B epfc.py predict --model 4b --anchors four_b/anchors_4b.json
python -B epfc.py score --model 8b
python -B epfc.py score --model 4b
python -B four_b/verify_ref.py
python -B test_epfc.py
python -B replay.py control --model 8b
python -B replay.py control --model 4b
python -B replay.py run --model 8b
python -B replay.py run --model 4b
python -B replay.py compare
python -B tests_replay.py
python -B figure.py --qa
python -B audit_inputs.py after
python -B report_epfc.py
```

`predict` 只用文本哈希、原始分数和三个占位符，写出每个文本的门控、具体类来源、最终类别；`score` 检查盲表哈希后才关联真值和配对 ID。B/Hybrid 的五维 one-hot 是向身体传输离散赢家的编码，不是概率。世界与随机数由 R5B 锁定。

4B 的无身体臂使用 R5B 已保存的 24 块原始结果；8B 的无身体臂由原始直接动作分数复跑。每个新有身体臂的 `primary.json` 和 `pure_praise.json` 分别保留主闭环与删句手术；`trials.jsonl.gz` 按动作保留输入、概率、抽样和能量。文件位于 `body/<模型>/<读法>/<实验臂>/`。

## 重新采集 4B 锚

提供的 [anchors_4b.json](four_b/anchors_4b.json) 可直接使用。要复测三个值，在以上 `predict` 前执行：

```powershell
python -B four_b/collect_anchors.py
```

该脚本在 Windows 用本地 `g++` 构建 CPU 适配器，读取项目已有的 Qwen3-4B Q4_K_M 与匹配版本的 llama.cpp。只装载白名单 CPU 模块，设置零 GPU 层并关闭 KQV 和算子卸载。只对三个锚分别前向并做一次重复，权重哈希、模块、token、原始 logits 及时长随锚保存。复测会更新时长和元数据哈希，因此应重新运行后续盲表收据与评分步骤。
