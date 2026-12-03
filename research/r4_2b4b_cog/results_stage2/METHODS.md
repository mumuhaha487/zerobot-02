# Stage 2 运行与复核

正式锚点是 Stage 1 已锁定的 135M CPU 结果。另用同一份本地权重实际重跑 135M GPU，专门衡量换推理后端造成的差异。2B 对应 Qwen3-1.7B，4B 对应 Qwen3-4B，两款共享模型均为后训练 Q4_K_M 版本。本轮不加 BOS、聊天模板或系统消息。

## 数据与切分

- 从上级目录的 `benchmark_locked/` 读取 T1–T4；`results_stage1/` 是只读参照。原标准化、48 宽读出、100 个训练步、动作阈值和主榜评分均复用。每个主任务先存训练好的头，再读取该任务的留出行进行模型评分。
- 共享自检的原始输出在 `bridge_gate/verification.json`。每次正式打开模型还用同一条 57-token 句子交叉核对 token 输入、嵌入输入及重复前向的全词表 logits 与末层隐态。
- `s2_gpu.WholeBridge` 直接使用共享 DLL 的 `r4_forward`。`ctx=batch=ubatch=256`、KV FP16；预填充不拆句，每个后续 token 单独解码。不同文本表示本身会带来不同长度，但不改变切分策略。M1 的四个身体槽和所有文本嵌入拼为同一个矩阵。
- llama.cpp 的 LLVM OpenMP 与 CPU PyTorch 的 Intel OpenMP 在 Windows 单进程中冲突。`s2_rpc.py` 用独立子进程持有 GPU 和 KV；拟合进程接收真实隐态。计时包含同步和进程间传输。每个 GPU 作业退出时先关闭模型，再启动下一个。

## 主要与探索比较

- T1/T3 新增 M1。四个槽各有固定偏置和斜率，身体值经 `2x-1` 编码，八个方向彼此正交，尺度来自普通词嵌入。两个候选种子在训练世界内做两折整块验证，以 BA、效用、候选顺序依次破同分。选定基保存后，用全部训练行拟合小头。所有隐态与前缀哈希按试次保存。
- T4 主榜与 Stage 1 一致：零生成对贪心最多 12 token，两个读出位置共用同一个等权训练的头。另训一个共享头，只为探索比较使用：锁定提示或简短 `Check:`，分别在 0、12、32 token 处读出。相同提示的三个位置来自同一条实际轨迹；遇结束 ID 提前停止。探索头的零生成不是主榜零生成。
- `forced/` 是附加诊断：看到 1.7B 主榜后、看到 4B 主榜前固定问题。对同一事件分别询问接受和拒绝是否更好；比较两个问题的 ` Yes`/` No` logit 之差，不训练头、不生成。该实验同时改变了问题和读出方式，单列观察这两者合起来的影响。
- 统计按地点/世界整块配对重采样 10,000 次。两侧随机化检验按块交换两种方法；非零块数不超过 14 时穷举，否则使用 10,000 次带加一校正的 Monte Carlo。T2 门槛以锁定主榜为准；探索比较的 p 值不作多重校正，不据此改主榜。T3 的“粗粒度碰撞”只取四个读数经 0.50 二值化后编码相同、最优动作却相反的 54 对。

## 核验与文件

从评测台根目录执行：

~~~powershell
python -B lock_study.py --verify
python -B s2_analysis.py --preview
python -B s2_release.py --verify
~~~

第一条重放数据锁；第二条只读复算已完成的数值分片；第三条核验整套交付的 SHA-256，包括报告、图、逐试次数据和输入来源。`analysis.json` 是统计汇总，`verification.json` 是数值验收记录，`manifest.json` 是最终交付清单。

`2b/`、`4b/` 下的 `T*_test_trials.json` 和 `T*_train_trials.json` 为主榜，`extras/` 为新增臂，`forced/` 为无头诊断。`gpu_replay.json` 保存主榜所有留出行的真实 GPU 重放；`extras/full_gpu_replay.json` 则独立重推全部新增臂留出行，逐一核对隐态哈希、生成 ID、文本及槽数。`timings.json` 区分首次运行、载入与重放。`anchor135_gpu/` 保存原权重转换记录、GPU 原头/重训头比较及实测墙钟。

独立重做实验时，在新的评测台副本中保留只读输入，重新输出对应阶段，不覆盖已经发布的计时与逐试次记录。`s2_gpu.py 模型 primary|extras|replay`、`s2_forced.py 模型`、`s2_recheck.py 模型`、`s2_anchor.py run` 均为不同的独占 GPU 作业，需串行运行。正式评分、图表和交付清单分别由 `s2_analysis.py`、`s2_report.py`、`s2_release.py` 生成。
