# 锁定身体闭环

在项目根目录用 Python 3.10+ 执行。训练结束后，闭环对身体只提供五类感觉的预测；标签仅在统计准确率时使用。

```powershell
python -B research/r8b_colab_e2e_crack/organism/replay.py prepare
python -B research/r8b_colab_e2e_crack/organism/verify_replay.py
python -B research/r8b_colab_e2e_crack/organism/replay.py run --readings <readings.jsonl> --off-readings <readings_off.jsonl> --actions <actions.jsonl>
python -B research/r8b_colab_e2e_crack/organism/figure.py
python -B research/r8b_colab_e2e_crack/organism/diagnostic/posthoc.py --on <readings.jsonl> --off <base_readings.jsonl>
```

- `prepare` 运行 R5B 原生 `--reproduce`，核对四个 24 块对照、192 份跨进程冷醒和五个锁定文件，同时核验历史 4B、8B 结果的 SHA-256。
- `verify_replay.py` 用历史模型输出检验本轮接入层：4B 双系统与无模型身体各 24 块、双系统的纯夸赞手术 24 块、8B 无身体 LM 24 块。重复、缺失与无效分数均拒绝。
- `run` 读取 1,752 个感知键（480 条训练期原子话语、1,248 条主榜、24 条留出短句）及 1,740 个独立动作键。每个感知键为 `text_sha256, five_logits, predicted`；物理动作键为 `text_sha256, allowed, horizon, logits`。无身体 LM 的输入来自同一 LoRA 开启时的直接动作推理。
- 三个 LoRA 臂和同一 4B、同卡同精度关闭 LoRA 的双系统臂，在相同的 24 个世界里发育。关闭 LoRA 臂读取单独的 1,752 条感知预测。逐次动作、随机数、当时概率写入 `results/lora/<arm>/trials.jsonl.gz` 和 `results/matched_off/dual/trials.jsonl.gz`。每臂另有原始 24 块、纯夸赞补测与独立复跑记录。`results/results.json` 汇总各臂和同块配对差值。
- `u2_reversal_confirmed_developmental` 是锁定的 B 期发育连续确认。另记 `cold_heldout_dual_reversal`：A 期留出两方向及 B 期留出相反两方向，在冷重启后的动作概率均大于 0.5。完整句与纯夸赞移植只把两位供体慢权各为 15 且双方翻转的世界计为成功，分母固定为 24。
- 作图脚本从 `results/results.json` 读取本轮实测；只有 `references.json` 时，用“待测”标示本轮四个臂。图内元数据记录数据源哈希。
- 发布版用仓库根目录 `PUBLIC_ARCHIVE.json` 核验两份去掉本机路径的历史元数据：原始摘要必须与 R5B 锁一致，公开摘要必须与现有文件一致。其他锁定输入逐个核对原始字节。
- 盲测后的 `diagnostic/posthoc.py` 交叉使用发育期（480 条原子话语）和评估期（1,272 条）的同卡开关预测，比较开/开、开/关、关/开、关/关四种组合。它还从四个主臂的原始轨迹重新采分：每种条件 24 块、每块 10 个窗口，按每窗口首节点是否实际付费计数。
