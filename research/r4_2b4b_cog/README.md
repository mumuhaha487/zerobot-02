# Round 4B 评测台

锁榜结果见 [REPORT_STAGE1_LOCK.md](REPORT_STAGE1_LOCK.md)。四项任务均使用二选一：0 为不接受，1 为接受。训练器只拿到公开文本、该实验组允许的身体信息及训练动作；分块、配对、轨迹和两种动作的实际回报留给裁判。

## 核验与复现

在本目录使用安装了 NumPy、PyTorch CPU、Transformers 和 tokenizers 的 Python 3.12：

~~~powershell
python -B lock_study.py --verify
python -B verify_results.py
python -B -m unittest -v test_adapter
~~~

第一条根据生成器重建数据，核对审计与锁文件字节；第二条从逐试次文件独立复算榜单；第三条验证真实 CPU 特征与生成，以及内存替身上的共享接口契约。模型来自相邻的本地 135M 缓存。研究文件和数据的 SHA-256 位于 [manifest.json](benchmark_locked/manifest.json)；每项任务的结果哈希在对应的完成记录中。

~~~powershell
python -B run_eval.py
~~~

该命令使用 FP32、4 个 CPU 线程。已完成任务会先验哈希再跳过。要独立重跑而不覆盖锁榜，在 Python 中构造 `SmolCPUBackend()` 并调用 `evaluate_backend(backend, ROOT/"replay_cpu", "SmolLM2-135M", runtime)`；`runtime` 填实际设备与版本。每项任务先用训练集训练并保存小头，再读取测试集进行模型评分。先知单独读取真实回报，计算指定信息在这份有限题库上的最高平均效用；先知的选择从不进入学习模型。

## 后端契约

入口为 [eval_adapter.py](eval_adapter.py)。各条输入从全新上下文开始，不加聊天模板。

| 方法 | 返回值与用途 |
|---|---|
| `extract_hidden_and_logits(text, continuous_prefix=None)` | `Feature`：最后一个输入位置的冻结隐态、下一词全词表 logits、文本 token 数和前缀槽数。软前缀为 `[槽数, 隐态宽度]`。 |
| `extract_batch(texts, ..., return_logits=False)` | 返回值顺序与输入相同。训练动作小头时只保留隐态。 |
| `generate_short_thought(prompt, max_tokens=16)` | `Thought`：贪心生成的文本与实际 token ID；遇 EOS 提前结束。 |
| `generate_batch(prompts, max_tokens=12, return_hidden=True)` | 额外返回消费完最后一个生成 ID 后的隐态。无需把生成文本解码再分词。 |

榜单连续组采用**末层隐态融合**：模型读完事件文本后，小头再把四个数与该隐态结合。附加 KV 槽为零；软前缀是另一个可选接口。等信息文本组在上下文中明示传入相同的动态数值。KV 槽按真实分词器计算，不含批补齐；它衡量逻辑位置数，不是已分配显存的字节数。

## Stage 2 交接

GPU 释放并获总控指令后，入口为 [stage2_entry.py](stage2_entry.py)。它延迟加载 `../r4_shared/gguf_gpu_bridge.py` 的 `GGUFBridge`，为每个试次清空 KV，并复用相同的特征、读出、评分代码。先从 Track 4A 的模型元数据确认停止 token ID；有多个时重复传入 `--eos-id`。下面是命令格式，`EOS_ID` 须替换为该模型的实际整数：

~~~text
python -B stage2_entry.py 2b --gpu-released --eos-id EOS_ID
python -B stage2_entry.py 4b --gpu-released --eos-id EOS_ID
~~~

每个规模独立写入 `results_stage2/2b` 或 `results_stage2/4b`，保留实际 GGUF 文件名、模型与运行库 SHA-256、设备描述、KV 精度、停止 ID，以及该分词器对 64 对 T2 句子的计数等价审计。可加 `--verify-prefix` 测量真实词嵌入作为软前缀时的隐态/logits 等价性；未通过则接口拒绝软前缀，已锁定的末层融合不依赖它。

相邻两级的 T2 按相同试次 ID 和地点块计算整对双对率差及 95% 区间，主读出为 `lm_no_body`。增幅至少 10 个百分点且区间下界大于零才记为本探针的规模跃升。跨模型报告须同时给出架构、分词与量化格式；135M 的 CPU FP32 锚点和共享 GGUF 并非只差参数量。
