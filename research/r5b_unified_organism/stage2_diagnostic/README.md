# Stage 2：语言读数与感知修复

每个模型读 1,776 个不同文本。真实推理直接调用主榜的 `FrozenBridge.encode(text)`；旁录只截取主桥已经计算的 A/B/C/D/E 分数。模型不接收划分、地点编号、模板编号、句意标签或资源真值。

在仓库根目录运行：

```powershell
python -B research/r5b_unified_organism/stage2_diagnostic/test_diagnostic.py -v
python -B research/r5b_unified_organism/stage2_diagnostic/capture.py --authorize-gpu --profile-5a <5A配置文件> --main-run <已完成的GPU主榜目录>
python -B research/r5b_unified_organism/stage2_diagnostic/replay.py --capture <包含capture.json的目录>
python -B research/r5b_unified_organism/stage2_diagnostic/findings.py --capture <诊断目录> --replay <CPU重放目录> --supplement <独立删句补测目录>
```

GPU 命令在总控放行后执行。它检查锁定主协议、主榜六臂的两份成绩、5A 证据、每个 GGUF 与实际后端身份，并按 2B、4B 顺序运行。CPU 重放固定单核；默认先对照真实主榜，再分别修复 U1、U2、分层抽取的 25%/50%/75% 错误、全部错误。也可重复传入 `--scenario oracle_free`、`--scenario oracle_clue`、`--scenario oracle_scene`、`--scenario oracle_praise` 或 `--scenario oracle_rebuke` 单独测量。

## 分母

| 文本 | 训练 | 留出 | 留出反义整对 |
|---|---:|---:|---:|
| 单独场景 scene | 96 | 96 | 无 |
| 单独线索 clue | 192 | 192 | 96 |
| 预先附线索的场景 free | 0 | 768 | 384 |
| 评价加行动提议 social | 192 | 192 | 96 |
| 仅评价 appraisal | 24 | 24 | 12 |

留出免费场景穷举每个地点四种场景 × 四种线索 × 两种句意。训练阶段的主榜不出示免费组合。纯评价每种划分各 12 条肯定、12 条否定，同一短句只计一次，单独报告。训练和留出都覆盖主榜双系统使用的全部文本键。

每个文本等权，汇总不是类别均衡分，也不是轨迹出现频率加权分。完整主榜刺激按原 24 个地点块分组，使用同一独立块内的四次访问；纯评价没有地点、每种划分只有 12 对模板。双胞胎要求同一对中两句均正确才得一分，只有一方的分类分组不计算整对率。U2 完整句始终把评价与提议配对，读对完整句不等于读对单独评价。

## 冻结数据

- `results/gpu/<时间>/capture.json`：主榜路径及哈希、5A 配置、协议锁、五个候选描述、各模型实际 token ID、文件哈希、加载耗时，完成标记为 `status: complete`。
- `<模型>/readings.jsonl`：每个文本一条 JSON。按 `text` 查找，用 `text_sha256` 做跨文件连接；`five_logits` 是 A/B/C/D/E 的原始下一 token 分数，`predicted` 是主桥最终输出的通道序号。通道 0 至 4 依次为场景、可食、有毒、夸赞、贬斥。`truth` 是该句话的语义；假线索环境可与资源的物理性质不同。
- `split`、`kind`、`template`、`block`、`visit`、`pair_id` 用于事后分层。免费文本还记录 `scene_visit`、`scene_template`，其中 `template`、`visit` 指线索；完整社交文本额外记录 `proposal_template`。`miss_wall_ns` 测量模型已打开后的整次主桥缓存未命中，包含分词、前向、logits 读取、清上下文和构造输出，不含文件写入；每键只测一次。
- `<模型>/metrics.json`：如 `holdout/primary`（1,248 个主榜留出键）、`holdout/free/truth/1`、`holdout/social/template/5`、`holdout/clue/block/8`、`holdout/appraisal`、`all_texts`。每项给出准确率、原始 5×5 计数（行真值、列预测）、整对率、缓存未命中耗时最近秩 p50/p95。`<模型>/failures.jsonl` 包含每句失败的原文、预测和分数。

独立冷重放只需将 `predicted` 转换成长度为 5 的 one-hot 元组，按完整文本索引；原生冻结函数无跨句历史。可直接导入 `replay.read_rows`、`mapping_for(rows, "recorded")` 和 `ReadOnlyBridge`。

## 如何读反事实

`results/cpu_replay/<时间>/replay.json` 记录每个场景的修正量和行为收益。每组都从头跑锁定的 24 个世界，用相同种子、相同身体和相同物理规则。`recorded` 先与主榜原始 24 块、所有 A/B 存档及汇总逐值比较；不一致时写出漂移块并中止。全修复结果还须复现已发布的 Stage 1 Oracle 双系统。

部分修复按划分、文本种类、真值分层，对各层错误文本的固定哈希排序，按目标比例四舍五入选择。25% 的修复集合包含在 50% 内，50% 又包含在 75% 内；每个实际比例与键列表随结果输出。修复改变的是整段发育中该文本给身体的符号，不改变词句、后果、代价或其他输入。训练与测试一起重放，两类收益可能相互作用，不能相加。

`metrics.hidden_hvs`、`free_hvs`、`post_b_cold_u1_hvs` 是能量达标的时隙比例；`intact_flip_fraction` 是同一对供体成功翻转的方向比例，未形成相反供体偏好记 0。各项有原始值、修复值、逐块差、24 块等权配对差及固定种子 4,000 次块重采样区间。区间度量世界块变异，不涵盖其他纠错掩码、模板族或模型的变异。`upper_gain_from_metric_ceiling` 是指标到 1 的数学余量；`oracle_all` 是用完美文本读数时这副身体实际达到的成绩，两者含义不同。

对 8B、14B 可陈述的条件是：“若它恰好修复该掩码中的错误，其他输出保持固定，表中是相应行为变化。”模型大小本身不决定修复率、修复哪些句子或是否引入新错。

## 诊断附录

`findings.py` 从同一次主榜的实测读数、默认六组 CPU 纠错、完整删句补测生成 `<CPU重放目录>/FINDINGS.md`，可用 `--output` 指定其他 Markdown 文件。附录含分条件的混淆计数、延迟、反义整对、失败原文和两模型分歧示例。它另用 CPU 重建 48 对供体，核对 A 存档与完整手术，然后只改最后一句的感知符号，报告保留原成长经历时纯夸赞能挽回多少翻转。逐块表保留供体未形成相反偏好的情况，原补测与每键冻结测量的重测差异也会列出。

专项测试：`python -B research/r5b_unified_organism/stage2_diagnostic/test_findings.py -v`。
