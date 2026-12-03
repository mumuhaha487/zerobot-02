# 8B-1：感知训练与盲评复现

## 数据与训练

本目录的本地脚本以相对路径定位 R5B。进入本目录，运行：

```powershell
python -B prepare.py
python -B preflight.py
```

`input_audit.json` 记录 R5B 主锁、原子语料 SHA-256、五项零重叠审计和各份输入的哈希。`fit_input/train.jsonl` 每行只有原子话语和 `0..4` 的匿名读数。原始 480 行每类 96 条；360 行参与梯度更新，120 行用于选轮。每一类按 12 个主句式留出编号 1、5、9，正反两句随主句式成组，社交话语的次级邀请子句可以跨折。程序选出验证正确数最高的一轮，平分时比较交叉熵。真实留出集不参与该过程。

使用 Colab T4 或 L4、PyTorch、`transformers==4.57.6`、`accelerate` 和 `safetensors`。训练时仅上传 `train.py`、`runtime.py`、`train_lock.json`、`fit_input/`；`local_only/` 留在本地。远端工作目录执行：

```bash
python -B -u train.py --input fit_input --out fit_output
```

主干是固定修订 `1cfa9a7208912126459214e8b04321603b3df60c` 的 `Qwen/Qwen3-4B`，FP16。末 12 个解码层的 `q_proj`、`v_proj` 各加 Rank-8、alpha=16 的 LoRA。适配矩阵以 FP32 更新，主干和原始词表输出头冻结。R5B 的五个感知选项和原生空思考提示完全复用。训练只对这五个候选字母做交叉熵。学习率 0.00018、批量 12，最多 5 轮；达到折内饱和或不再改善时提前停止。第 0 轮为未训练基线，也参与选轮。

## 两阶段盲测

`fit_output/fit_seal.json` 生成并结束训练进程后，再上传 `blind.py`、`neutral.json`、`blind_input/`，执行：

```bash
python -B -u blind.py --fit fit_output --input blind_input --out blind_output
```

- `readings.jsonl`：LoRA 开启，1,752 个实际五选一前向。包括 480 条身体发育用原子话语、1,248 条留出主榜、24 条留出短评价。
- `base_readings.jsonl`：同一硬件、同一 FP16 主干、同一批次和同一提示，关闭 LoRA 后的 1,752 个读数。
- `actions.jsonl`：LoRA 开启后，锁定的无身体 LM 对 1,740 个直接动作问题作答。输出是原始候选 logits，这些问题只出现在权重封存后的独立进程。
- `ppl.json`：16 段预置中性短文按中、英文分组；每篇按自身前文预测第二个及后续 token，组内按 token 数加权计算 PPL。依次测原始主干、开启适配器、关闭适配器，记录各篇全词表 logits 哈希。
- `blind_seal.json`：各张表 SHA-256、吞吐批次延迟、24 条独立单请求延迟、GPU 显存峰值。单请求计时包含 GPU 前向与五个候选分数回传，不含模型加载和文本分词。

本地取回 `fit_output/`、`blind_output/` 后执行：

```powershell
python -B score.py --fit fit_output --blind blind_output --out scored
```

`scored/trials.jsonl` 按文本 SHA 排序，每行含真实读数、开关两次的预测、原 logits 和双胞胎配对 ID；`scored/scores.json` 提供各题型正确率、整对率、按 12 个付费线索主句式分解的计数，以及显存、延迟和中性 PPL。主榜自由告知的 768 条是同块场景与线索的组合；付费线索整对率只统计 96 对独立的原子线索。24 条短评价是 12 个句式各一个夸赞和一个尖锐版本；身体的 24 块短句手术只用其中 12 条夸赞，每句对应两块。
