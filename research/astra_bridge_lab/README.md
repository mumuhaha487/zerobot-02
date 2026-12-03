# 冻结语言核的零文本桥接实验

[实测报告](REPORT_R2_BRIDGE.md) · [三页核心契约](MINIMAL_SPEC.md) · [打印版](results/MINIMAL_SPEC.pdf)

## 一键复现

在此目录运行：

~~~powershell
python -B run_all.py
~~~

首跑会下载并校验 [SmolLM2-135M 固定版本](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)，缓存于 `model_cache/SmolLM2-135M/`；权重就绪后可完全离线。一次只运行一个推理进程，PyTorch 使用四个 CPU 线程。每次重跑会更新本目录 `results/` 的实验输出。一次从空适配器、空结果开始的完整重跑用时 127.65 秒（本机，不含下载）；[复现记录](results/reproduction.json)将确定性的数值与会随机器负载变化的墙钟分开比对。

已验证 Windows、CPython 3.12.10、PyTorch 2.15.0+cpu、Transformers 4.57.6。依赖版本见 [requirements.txt](requirements.txt)。新环境先从 PyTorch 官方 CPU wheel 源安装对应构建，再运行 `python -m pip install -r requirements.txt`。实验本身不要求 GPU、联网推理或图形界面。

| 顺序 | 入口 / 产物 | 验什么 |
|---|---|---|
| 1 | [profile_b1.py](profile_b1.py) → [b1.json](results/b1.json) | 全参数冻结、主干指纹、两条输入路径、RSS、前反向和 100 对单步时延 |
| 2 | [phase_task.py](phase_task.py)、[b2.py](b2.py) → [b2.json](results/b2.json)、[b2_timing.json](results/b2_timing.json)、[b2_verify.json](results/b2_verify.json) | 1 ms 相位身体、三窗反馈、六臂配对、无缓存新鲜前向、未预解码相位的补充测试 |
| 3 | [routing.py](routing.py) → [d3.json](results/d3.json)、[d3_blocks.json](results/d3_blocks.json) | 由后果训练四路和 STOP、主动与被迫无输出分账、真实在线复演 |
| 4 | [prior.py](prior.py) + [固定语料](prior_corpus.json) → [prior.json](results/prior.json) | 相同目标的 KL/PPL，空文本与同句续写、top-5、交错计时 |
| 5 | [reward_ablation.py](reward_ablation.py) → [reward_ablation.json](results/reward_ablation.json) | 换新随机桥，动作读出只学真实能量变化；整组打乱反馈为负对照 |
| 6–7 | [summarize.py](summarize.py)、[validate.py](validate.py) → [科学图](results/bridge_summary.svg)、[漂移图](results/prior_drift.svg)、[完整性记录](results/validation.json) | 从原始 JSON 作图、重算日志分数、核对种子/版本与路由计数 |

`python -B run_all.py --from-stage prior --through prior` 可只重测语言审计，需要已有 `results/b2_prefix.pt`。`python -B b2.py --unit` 只检查脉冲、回灌与死亡规则。`python -B b2.py --verify` 校验已有检查点与记录，不重训。`results/b2_trials.jsonl.gz` 每行是一块世界，含输入脉冲移相、查询、冲击、动作、能量和移植前后的 logits；训练种子和统计单位写在 `b2.json` 中。

**打印契约。** 交付版已经渲染并核验为 3 页 A4。只需重新打印时运行 `python -B print_spec.py`；它另用 markdown-it-py、Playwright、本地 Chromium、pypdf、Pillow 和 Poppler，不是主实验依赖。也可在主入口末尾加 `--print-spec`。
