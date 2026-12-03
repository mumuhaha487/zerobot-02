# 研究任务书（Round 4A · 2B 与 4B 实机显存、GPU 推理与 100K/8M 同卡并发压测）

- **分配对象**：@Codex (`gpt-6.2-astra`) — 硬件系统与异构共跑首席研究员
- **总控角色**：研究员总员（Chief Research Director）
- **专属输出目录**：
  - 共享模型与推理工具目录：`research/r4_shared/`（本阶段仅由你写入；下一阶段 Track 4B 将只读复用你验证好的 2B/4B 模型与 GPU 接口！）
  - 本轨道报告与实验代码：`research/r4_2b4b_hw/`（严禁修改 `astra_sim_lab\`、`astra_bridge_lab\`、`r4_2b4b_cog\`）
- **硬件独占声明**：本阶段你**独占 RTX 3070 Laptop 8 GiB GPU**（另一并行轨道仅用轻量 CPU 构造评测集，不触碰 GPU）。
- **核心产出**：
  1. `research/r4_2b4b_hw/REPORT_R4A_HW.md`
  2. 可被 Track 4B 直接导入/调用的干净 Python 推理封装：`research/r4_shared/gguf_gpu_bridge.py`（支持 2B / 4B GPU Q4 加载、文本前向、**连续向量前缀 `batch.embd` 注入（若后端原生支持）或明确报告 API 能力边界**、末层隐态提取与 logits 读取！）

---

## 一、研究背景与核心问题

前三轮研究已经证明：
- 本机（Windows 11，i7-11800H，32 GB RAM，RTX 3070 Laptop 8 GiB，驱动 616.92）上，**Gemma 2 9B Q4_K_M** 全层 + 512 KV 需 `5,656.40 MiB`，超出了本机 Windows 实测空闲显存（`5,064–5,404 MiB`），无法无卸载共卡。
- 而 **135M（SmolLM2-135M）** 虽能跑通零文本控制与软实时共跑，但在未见自然语言否定/词序反转探针上仅 `52.08%`（接近随机），在夜营压力世界未能兑现理论身体收益。

用户现提出极其关键的现实选型问题：**“可以看看 4B 或者 2B 能不能行？”**
你的任务是用**100% 真实的字节账、真实 RTX 3070 GPU 跑分、真实与 100K/8M 双迹分片 PTX SNN 同卡共跑压测**，回答 **2B 与 4B 在 8 GB 消费级笔记本上到底能不能行、能跑到多快、还剩多少显存、同卡共跑 1 ms 脉冲身体会卡成什么样！**

---

## 二、Round 4A 四项硬核实测任务

### 任务 R4A-1：主流开源 2B / 4B 模型 GGUF 精确字节与 KV 显存账本
1. 选择公开免授权（无需 HF Token）、代表当前开源主流水平的 **2B 级** 与 **4B 级** GGUF（Q4_K_M）真实工件：
   - **2B 级主力**：优先 **`Qwen/Qwen3-1.7B`（或 `Qwen/Qwen2.5-1.5B` / `Qwen/Qwen2.5-3B` / `Gemma-2-2B` 的公开 Q4_K_M GGUF，明确记录精确仓库、commit hash、文件名与 SHA-256；优先选 `Qwen3-1.7B` 或 `bartowski/Qwen_Qwen3-1.7B-GGUF` 与 `Qwen3-4B` 同系列便于 2B→4B 公平对比！如 Qwen3 GGUF 不可达则选 `Qwen2.5-1.5B` + `Qwen2.5-3B` 或 `Gemma-2-2B` + `Qwen3-4B`，选能真实下载且社区最标准的 Base 或 Instruct Q4_K_M，**最好同家族、且明确标清是 Base 还是 Instruct！**）**。
   - **4B 级主力**：优先同家族 **`Qwen3-4B` Q4_K_M GGUF**（约 2.5–2.7 GB；或 `Gemma-3-4B` / `Qwen2.5-3B` 等真实 3B–4B 工件）。
2. 先探测本机是否已安装 `llama-cli` / `llama-server` / `ollama` / `llama-cpp-python` / CUDA toolkit；若无现成 CUDA 推理后端，则从官方 GitHub Releases 下载精简的 **Windows CUDA 预编译 `llama.cpp` 运行时**（解压至 `research/r4_shared/llama_cuda/`，不污染全局环境！优先匹配驱动 616.92 支持的 CUDA 12.x 预编译包，并验证 `llama.dll` / `llama-server.exe` / `llama-cli.exe` 真实在 RTX 3070 上启用 CUDA 卸载！）。
3. **精确字节审计**：解析所选 2B 与 4B 真实 GGUF 文件全部张量，精确计算在 `ctx = 512 / 1024 / 2048 / 4096`、FP16 KV 与 Q8_0 KV、全层上 GPU（`-ngl 99`）时，叠加 **100K/8M 双迹分片 GPU SNN（256 MiB）** 与推理图缓冲后的总显存占用，对照本机实测空闲显存给出 **8 GB / 12 GB / 16 GB** 三档可行性表！

### 任务 R4A-2：暴露真实 GPU 推理与零文本连续前缀接口（供 4A 压测与 4B 认知缩放共用）
在 `research/r4_shared/gguf_gpu_bridge.py` 实现并严格自检以下能力（通过 `ctypes` 直连 `llama.dll` 或干净封装，**真实跑在 RTX 3070 GPU 上**）：
1. **标准文本前向与解码**：支持传入任意文本，输出真实 next-token logits、指定 token 序列的对数概率/PPL、末层隐态向量（`llama_get_embeddings`）以及贪心/采样解码，并记录真实 TTFT 与 TPOT！
2. **零文本连续前缀注入（`llama_batch.embd`）硬验收**：
   - 验证 `llama.cpp` C API 的 `batch.embd` 能否直接向冻结 GPU Q4 的 2B / 4B 模型输入连续浮点嵌入 `[E1, E2, E3, E4, q★]`（零文本、零聊天模板！），**必须先用真实词元从 GGUF 词嵌入表取出的 embedding 做等价门验收**：对比 `batch.token` 路径与 `batch.embd` 路径的全词表 logits 最大绝对误差，证明零文本连续前缀通道在 GPU Q4 2B/4B 上真实可用（若 `llama.cpp` 某项 API 对 Q4 嵌入矩阵查找或 `batch.embd` 有特殊限制，查清真实原因并实测可用绕法或如实记录限制）！
3. 提供一键自检脚本 `python -B research/r4_shared/verify_bridge.py`，确保 Track 4B 下一阶段可直接零摩擦复用！

### 任务 R4A-3：单跑速度验收（50 ms TPOT 与 200 ms TTFT 门槛过不过？）
在 RTX 3070 Laptop 8 GiB 上分别实测 **2B Q4_K_M** 与 **4B Q4_K_M**（预热后，交错多轮，记录真实墙钟与显存峰值）：
- 场景 1（短认知窗：`ctx=512`，5 槽身体前缀 / ~25 槽自然语言输入，解码 1 / 4 / 16 token）：测 **TTFT p50/p95/p99**、**TPOT p50/p95/p99**、吞吐 tok/s、峰值显存（NVML 实测）！
- 场景 2（中上下文：`ctx=2048`，~512 槽对话历史 + 身体前缀，解码 16 token）：测 TTFT/TPOT 退化与显存余量！
- **正面判定原帖核心时序指标**：2B 与 4B 在 8 GB 笔记本上，是否真正跨过了 **TPOT p95 ≤ 50 ms** 与 **单窗 TTFT p95 ≤ 200 ms** 的门槛？

### 任务 R4A-4：终极同卡压测 — 100K/8M 双迹分片 GPU-SNN × 2B / 4B GPU-LLM 共享同一张 RTX 3070 8 GiB！
Round 3B 跑的是 `GPU-SNN + CPU-135M`；本轮直接拉满难度，测试**“100K/8M GPU-SNN（只读调用 `research/astra_sim_lab/round2/a1_kernels.ptx`）与 2B Q4 GPU-LLM、以及与 4B Q4 GPU-LLM 共享同一张 RTX 3070 8 GiB 显卡”**的真实并发表现！
- 同样执行 **10,000 ticks（5.3 Hz 与 24.2 Hz 含 100 步 25% 同步爆发）× 每 200 ms 触发一次真实 GPU LLM 前向/2-token 解码 + M4 电流写回 GPU SNN 接收细胞**（双进程或双 CUDA 流，严格记录独立独跑 vs 同卡并发交错对照！）：
  1. **SNN 1 ms 延迟劣化实测**：独跑 vs 与 2B 同卡并发 vs 与 4B 同卡并发的 **GPU p50/p95/p99/max（ms）**、**GPU >1 ms 比例**、**绝对 1 ms 墙钟错期率**！
  2. **LLM 200 ms 认知窗实测**：与 100K/8M SNN 同卡争抢 GPU 算力与显存带宽时，2B 与 4B 的 **TTFT/TPOT 劣化**、**按时提交率（accepted / requests）**、**陈旧动作提交数（必须 = 0）**！
  3. **真实剩余显存与安全水位**：记录同卡稳态峰值显存（NVML）与剩余安全余量（对照 ≥ 512 MiB 门槛）！
  4. **工程补救对照（若同卡 GPU 抢占严重）**：如果发现 4B GPU 解码内核长占 SM 导致 GPU-SNN 尾延迟飙升，对比**“2B/4B 全 GPU + 轻量连续身体/小规模 CPU-SNN”** vs **“100K/8M GPU-SNN + 2B/4B GPU”** 的真实权衡数据！

---

## 三、交付纪律

1. 所有实验代码与复跑校验保存在 `research/r4_2b4b_hw/`，一键可复现（`python -B run_r4a.py`），并执行独立复跑校验结果一致性。
2. `r4_shared\gguf_gpu_bridge.py` 与已下载校验的模型（含 manifest.json 记录路径、型号、SHA-256、隐藏维度、词表大小）必须清晰交付给总控，以便下一阶段立即移交给 Track 4B 跑认知缩放实验。
3. 撰写简明硬核中文报告 `research/r4_2b4b_hw/REPORT_R4A_HW.md`（配实测显存与同卡并发尾延迟 SVG 图），并在完成时向总控返回清晰的 2B vs 4B 硬件 Go/No-Go 摘要。
