# Track 4B GPU 接口

`gguf_gpu_bridge.py` 使用同目录的 `r4_llama.dll` 调用 llama.cpp b6800 的 Windows CUDA 12.4 后端。模型别名 `2b` 和 `4b` 对应 `manifest.json` 中的 Qwen3-1.7B 和 Qwen3-4B Q4_K_M。输入不自动添加 BOS 或聊天模板。

```powershell
python -B research/r4_shared/verify_bridge.py
```

```python
import sys
import numpy as np
sys.path.insert(0, r'research/r4_shared')
from gguf_gpu_bridge import GGUFBridge

with GGUFBridge('2b', ctx=512, kv='f16') as b:
    # E1 through E4 plus the query slot, drawn here for illustration.
    x = np.random.default_rng(7).normal(0, 0.02, (5, b.dim)).astype('float32')
    out = b.generate(embd=x, n=2, return_hidden=True)
    ids, h = out['tokens'], out['hidden']
    # Compare two verbalizations conditioned on the same continuous prefix.
    lp_a = b.score(b.tokenize(' yes'), embd=x)['logprob']
    lp_b = b.score(b.tokenize(' no'), embd=x)['logprob']
    # Append continuous inputs to a text history without dropping its KV cache.
    b.reset()
    b.forward(text='Where is the light?')
    logits, hidden = b.forward(embd=x, return_hidden=True)
```

| 方法 | 数据与状态 |
|---|---|
| `tokenize(text, add_special=False)` / `detokenize(ids)` | 文本与 token ID 转换；`add_special` 交给模型 tokenizer；普通文本中的控制符字符串按普通文本解析。 |
| `token_embeddings(ids)` | 用固定版本 ggml 反量化 GGUF `token_embd.weight` 指定的行；返回 CPU `float32[n,dim]`。 |
| `forward(tokens=.../embd=.../text=...)` | 向当前 KV 序列追加输入，返回最后位置的完整 next-token logits；`return_hidden=True` 同时返回最后位置、LM head 前的最终归一化隐态。 |
| `reset()` | 将序列清空，下次从位置 0 开始。 |
| `hidden(...)` | 新建序列并返回输入最后位置的隐态。 |
| `generate(..., n=..., temperature=0, seed=0)` | 新建序列，返回恰好 `n` 个 ID（含 EOS），`temperature=0` 为贪心，否则按温度采样。`return_hidden=True` 还返回预测第 `n` 个 ID 时的 logits 与隐态，第 `n` 个 ID 本身尚未写入 KV。 |
| `score(targets, ...)` | 新建序列，返回各目标 ID 的条件自然对数概率 `logprobs`、总和 `logprob` 及 `ppl=exp(-mean(logprobs))`。 |

`ctx` 限制一次序列的总位置数，输入超过 `batch` 时自动分批。默认 `batch=512`、`ubatch=128`、一条序列、两条 CPU 线程、Flash Attention、`n_gpu_layers=99`、KV 类型 `f16`（也可选 `q8_0`）。可传入 `log_path=...` 保存 allocator 日志；默认输出至 stderr。一个进程同时持有一个实例，调用结束后用 `with` 或 `close()` 释放模型。

`ttft_ms` 从清理会话前计到首个 ID 可用，包含 GPU 同步、全词表 logits 回读和选 token；`tpot_ms` 是后续相邻 ID 的墙钟间隔，长度 `n-1`。`wall_ms` 还包含生成文本的 detokenize。传入 `text=` 时首 token 延迟包含分词。

本机五槽验收中，同一批次形状下 `token` 与 `embd` 的全词表 logits 最大绝对差均为 0；把一次五槽前向改成 `3+2` 两次前向后，1.7B 和 4B 的最大绝对差分别为 1.1304 和 0.7499。Track 4B 比较输入通道时应固定为一次五槽，或让两组采用完全相同的切分。

重建原生封装需要 MinGW-w64 `g++`，在本目录运行 `python -B -c "from gguf_gpu_bridge import build_native; build_native()"`。日常运行只需要本地交付的 DLL、模型和安装了 NumPy 的 64 位 Python。
