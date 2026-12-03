# ZeroBot：SNN × LLM 混合数字生命实验

同一句夸赞，经历不同的两个身体会做出相反的选择吗？在冻结的 Qwen3-4B 实验里，让两个身体交换各自从经历中学到的 **15 个数**，24 对中有 **17 对**互换了接受与拒绝的倾向；把数换回去，选择概率也回到原值。这是本项目研究“自己的看法”的方式：固定说话内容和语言模型，观察经历究竟改变了哪一步行动。

[七轮总报告](research/FINAL_BREAKTHROUGH_REPORT.md) · [三页系统契约](research/astra_bridge_lab/MINIMAL_SPEC.md) · [4B 移植实验与对照](research/r5b_unified_organism/REPORT_R5B_UNIFIED_GPU.md)

## 五个研究问题

项目把约 700 万字的研究材料压缩成五个可检验的问题。每项结论都尽量连到报告、原始统计或可以重跑的脚本。

这里的“身体”是一段程序：它感受线索、付出能量、执行动作，并把后果写进少量长期参数（**慢权**）。“冻结”指语言模型的原有权重不变。实验既用过脉冲神经网络（SNN），也用连续数值描述同一个身体，比较哪一种值得采用。

| 问题 | 怎样检验 |
| --- | --- |
| 身体能做什么，必须用脉冲吗？ | 给脉冲体、连续率体和小控制器相同的信息与记忆预算，比较动作和存活。 |
| 不写文字提示，身体如何影响模型？ | 用连续向量代替身体描述，或接入模型中间层；与精确描述同一状态的文字、无身体和错配身体比较。 |
| 只靠“活下去”，能学会什么？ | 让行动真实消耗模拟能量，收益可以迟到；观察何时值得花钱买线索。 |
| 经历能否留下自己的偏好？ | 固定输入、清空短期记忆，只换慢权；检查偏好是否随供体迁移，换回后是否恢复。 |
| 模型越大越好吗，8 GB 显卡够吗？ | 分开测显存、按时返回、任务得分；相同任务和词元预算下比较不同尺度。 |

## 六项实测

**怎么看分数：** HVS 是所有计划观察时段里，个体既活着、能量又达到该任务稳态标准的比例。死亡后的时段仍计入分母。下文的“块”是独立测试世界或配对单位；同一世界里再多动作也只算一块。

| 发现 | 支持它的实验 |
| --- | --- |
| **1. 8 GB 笔记本能同时运行身体与模型。** | 本地 RTX 3070 Laptop 上，10 万神经元、800 万突触的双迹分片内核，两个负载下独跑的 GPU p99 为 **0.429 / 0.431 ms**。再和量化 Qwen3-1.7B 或 4B 同卡，最少分别剩 **3,677 / 2,328 MiB**。共享 GPU 时身体错过 1 ms 墙钟截止的比例为 **7.21% 至 11.65%**。[内核原始数据](research/astra_sim_lab/round2/results/a1.json) · [同卡实测](research/r4_2b4b_hw/REPORT_R4A_HW.md) |
| **2. 记住习惯与预判后果是两种本领。** | 在合成世界，收益迟到 1 秒，长资格迹（给刚做过的动作留记号）比每个世界最强的退化对照高 **0.1088 HVS**。跨过 24 小时模拟时间并冷启动后，仍保留 **97.36% 至 99.05%** 的组间偏好差。终点变坏时，加上后果推演，走旧路的首步概率从 **51.85% 降至 3.39%**；把真、假阻断也算入完整判据，则为 **10/32** 块通过。[延迟与冷启](research/astra_sim_lab/round2/REPORT_R2_SIM.md) · [重估与消融统计](research/astra_sim_lab/round3/results/summary.json) |
| **3. 只给生存后果，也能测到四种自主行为。** | 四个各自训练的合成任务，每项 32 个留出块，主实验用连续率身体。**分化**：17/32 个相同环境出现两派；**改口**：拒绝延迟有害的甜信号 90.3%，听从有用警报 83.0%；**试探**：线索隐藏时 94.8% 首选付费，答案首次免费时降到 3.1%；**通信**：保留双方学出的符号约定，比打乱消息高 50.8 个 HVS 百分点。[四项报告](research/r4c_emergent_agency/REPORT_R4C_EMERGENCE.md) · [配对统计](research/r4c_emergent_agency/results/statistics.json) |
| **4. 连续身体信号可以直接接进冻结模型。** | Colab T4 上，M2 将信号送入 Qwen3-1.7B / 4B 的中间层，新增 **0 个 KV 缓存槽**。中性身体下，40 段中英文、669 个预测位置的全词表分数逐值相同（KL 和困惑度变化均为 0）。1.7B 在 T1 达 **0.6300 HVS**，比固定前缀高 0.0228；4B 没有重复这项 T1 收益。[桥接报告](research/r6b_colab_diffbridge/REPORT_R6B_DIFF_BRIDGE.md) · [1.7B 各组分数](research/r6b_colab_diffbridge/results/tables.md) |
| **5. 15 个身体慢权可以搬运一项语言偏好。** | 在同一条纯夸赞文本和同一冻结感知模型下，只交换慢权。本地 4B **17/24** 对双向翻转，假手术与换回误差为 0。用 T4 采集的 8B 读数做 EPFC Hybrid 校准和本地重放，纯夸赞 **22/24**，完整句 **14/24**，没有达到两种文本均至少 20/24 的联合标准。[4B 实验](research/r5b_unified_organism/REPORT_R5B_UNIFIED_GPU.md) · [8B 校准重放](research/r6a_colab_8b14b/epfc_fix/REPORT_R7_EPFC.md) |
| **6. 扩大语言模型解决不了每一种决策。** | 135M 的两位记忆任务，小读出头与完整模型都得 **0.997 HVS**。8B 在三个思考预算下，四栏物理账本最好仅 **7/192** 全对。EPFC Hybrid 把 8B 的“未说明”场景识别恢复到 **88/96**，但在收到“未说明”的 223 个隐藏首节点里只付费 **6 次**。工程上把能量账本与后果推演交给可核对的模块，下一步优先测轻量感知适配器。[135M 对照](research/astra_bridge_lab/MINIMAL_SPEC.md) · [8B 账本](research/r6a_colab_8b14b/cognitive/8b_summary.json) · [EPFC 评估](research/r6a_colab_8b14b/epfc_fix/REPORT_R7_EPFC.md) |

![在合成任务中，对比信息隐藏、免费和无用时是否花能量试探](research/r4c_emergent_agency/figures/e3.svg)

同样问“值不值得买线索”，合成感知与真实语言读数给出了不同答案。下图并列显示校准后的场景识别、付费线索读数与实际行动。

![R7 各校准方案的场景识别、付费线索、首问率差和隐藏 HVS](research/r6a_colab_8b14b/epfc_fix/EPFC_COMPARISON.svg)

## 四条证据纪律

1. **看动作和后果。** 模型说“我不信”不算拒绝。记录它是否接近、是否付费、能量如何变化；用同体假交换和换回操作检查因果方向。这里的“身份”指冷启后可辨认的行为偏好。
2. **换成便宜的替代者再比。** 固定输入、持久位数和动作机会。连续率身体在延迟学习、跨日偏好和重估上能追平或略超 SNN；身体有用与脉冲必需是两个不同的结论。
3. **按独立世界判分。** 固定开发种子和判据后再看留出块；按块配对，保留完整分母、置信区间和未过门的结果。R7 复用了 R6A 世界，是事后机制检验，不增加独立样本。
4. **说清跑的是什么。** 合成线索读对、真实语言模型读对、闭环采取正确行动分开计分；容量估算、设备执行时间和程序墙钟也分开报告。R1 的 9B 是字节核算；R6A 的 8B 实跑于 T4，L4 未获分配，14B 未跑。

## 8 GB 怎么选

先以 **Qwen3-1.7B Q4_K_M** 作为同卡软实时起点（脚本别名 `2b`），保留 4B 做同任务对照。在这张 RTX 3070 Laptop 上，缓存 512 槽历史、只追加 5 个身体槽时，两轮较慢的首词 p95 分别是 **13.4 / 25.5 ms**。若每个窗口都重读历史，4B 的首词 p95 升至 **221 ms**，超过 200 ms 窗口。只有任务收益值得增加的延迟与显存时才切换 4B。

若身体每一步**必须**在墙钟 1 ms 内完成，就把它移出共享 GPU 的截止路径，并重新测当地硬件上的尾延迟。用 200 ms 的语言窗只接收最新快照；语言反馈赶上窗口，不等于每个身体步都按时。[缓存窗口记录](research/r4_2b4b_hw/results/cache_window.json) · [显存与错期报告](research/r4_2b4b_hw/REPORT_R4A_HW.md)

## 七轮导航

| 轮次 | 要查的问题 | 报告 |
| --- | --- | --- |
| R1 | 如何检验身体有用？9B 的字节预算是多少？ | [理论与判据](research/astra_theory_arch/REPORT_R1.md) · [理论交叉分析](research/sol_theory_arch/REPORT_R1.md) · [模拟基线](research/astra_sim_lab/REPORT_R1.md) |
| R2 | 如何跑亚毫秒内核、记住延迟收益，并接上真实 135M？ | [R2A 模拟与硬件](research/astra_sim_lab/round2/REPORT_R2_SIM.md) · [R2B 冻结桥](research/astra_bridge_lab/REPORT_R2_BRIDGE.md) |
| R3 | 拆掉习惯或推演，各自会失去什么？身体与 135M 能否并发？ | [R3A 双系统](research/astra_sim_lab/round3/REPORT_R3_UNIFIED.md) · [R3B 语义与并发](research/astra_bridge_lab/round3/REPORT_R3_SEMANTIC_COEXEC.md) |
| R4 | 8 GB 共跑、2B/4B 缩放与合成自主行为各得到什么？ | [R4A 硬件](research/r4_2b4b_hw/REPORT_R4A_HW.md) · [R4B 认知](research/r4_2b4b_cog/REPORT_R4B_SCALING.md) · [R4C 行为](research/r4c_emergent_agency/REPORT_R4C_EMERGENCE.md) |
| R5 | 瓶颈在语言接口还是身体？真实输入能否搬运偏好？ | [R5A 接口诊断](research/r5a_interface_diag/REPORT_R5A_INTERFACE.md) · [R5B 端到端](research/r5b_unified_organism/REPORT_R5B_UNIFIED_GPU.md) |
| R6 | 8B 的表现如何？中间层接线能否保留原语言分布？ | [R6A 8B 缩放](research/r6a_colab_8b14b/REPORT_R6A_L4_BREAKTHROUGH.md) · [R6B 可微桥](research/r6b_colab_diffbridge/REPORT_R6B_DIFF_BRIDGE.md) |
| R7 | 修复“未说明”类别后，身体愿意付费问吗？ | [EPFC 机制消融](research/r6a_colab_8b14b/epfc_fix/REPORT_R7_EPFC.md) · [重放步骤](research/r6a_colab_8b14b/epfc_fix/REPRODUCE.md) |

## 复现与校验

以下 PowerShell 命令均从仓库根目录开始。只看结论或核验已有文件不需要下载模型。

**最快核验（Python 3.11+）：** 运行 `python -B verify_archive.py`。它检查 86 份[脱敏文件的 SHA-256](PUBLIC_ARCHIVE.json)、R4C 的 19 项原始文件，以及 R6A 的全部 81 项交付物（74 项原样，7 项去除了机器或云会话标识）。历史清单保留实验当时的哈希；R7 的 `audit_inputs.py before` 要求整套原始字节，不适用于公开副本。权重、运行库和传输包见[大文件排除清单](EXCLUDED_FILES.md)。

**1. 核验现有 R4C 档案，不重跑。** [清单](research/r4c_emergent_agency/MANIFEST.json)列出 9 个源码或协议文件和 10 个产物的 SHA-256；[两次逐字节复跑回执](research/r4c_emergent_agency/REPRODUCED.json)记录了该清单的指纹。

```powershell
$dir = 'research/r4c_emergent_agency'
$manifest = Get-Content -Raw -Encoding UTF8 "$dir/MANIFEST.json" | ConvertFrom-Json
$receipt = Get-Content -Raw -Encoding UTF8 "$dir/REPRODUCED.json" | ConvertFrom-Json
if ((Get-FileHash "$dir/MANIFEST.json" -Algorithm SHA256).Hash -ne $receipt.manifest_sha256) { throw 'MANIFEST.json' }
foreach ($group in @($manifest.source, $manifest.artifacts)) {
    foreach ($entry in $group.PSObject.Properties) {
        if ((Get-FileHash (Join-Path $dir $entry.Name) -Algorithm SHA256).Hash -ne $entry.Value) { throw $entry.Name }
    }
}
'R4C: 19 files OK'
```

**2. 用 CPU 重新做四项合成实验。** 在独立工作副本操作：运行会重写该实验的报告、图、统计和清单。归档环境为 Python 3.12.10、NumPy 2.5.4、单 CPU 线程。下面的入口连续运行两遍，比较两遍输出；要与历史版本比对，另保留原始回执。

```powershell
python -m pip install numpy==2.5.4
python -B research/r4c_emergent_agency/verify_two.py
```

**3. 核验真实语言模型。** CPU 路线见 [135M 环境与运行说明](research/astra_bridge_lab/README.md)。先从 PyTorch 官方 CPU 软件源安装与[锁定依赖](research/astra_bridge_lab/requirements.txt)匹配的 CPU 构建，再安装剩余依赖，执行 `python -B research/astra_bridge_lab/run_all.py`。首次运行从 Hugging Face 下载固定版本；[下载器](research/astra_bridge_lab/model_io.py)核对全部文件的大小，权重用 SHA-256，小型配置和分词文件用 Git blob SHA-1。

要复现 1.7B/4B 的本地 GPU 接口，使用 Windows x64、兼容 CUDA 12.4 的驱动、64 位 Python 3.12 和 PATH 中可调用的 MinGW-w64 `g++`。[准备脚本](research/r4_shared/prepare_artifacts.py)从 ModelScope 下载两份 GGUF，从 GitHub 下载 llama.cpp b6800 的运行库压缩包和头文件：前两类核验字节数与 SHA-256，头文件核对固定提交的 Git blob。新克隆需联网准备这些文件，再编译本项目的桥接 DLL。最后的验收脚本还要求设备名含 `3070` 且全层卸载；其他 NVIDIA 显卡可以查看分项读数，但不会通过这一型号门槛。

```powershell
python -m pip install requests numpy
python -B research/r4_shared/prepare_artifacts.py
Push-Location research/r4_shared
python -B -c "from gguf_gpu_bridge import build_native; build_native()"
python -B verify_bridge.py
Pop-Location
```

已有 GGUF 时，可直接按[模型清单](research/r4_shared/manifest.json)核对字节数和 SHA-256。清单的 `url` 指向固定版本，`path` 是下载后相对于 `research/r4_shared` 的位置：

```powershell
$dir = 'research/r4_shared'
$models = (Get-Content -Raw -Encoding UTF8 "$dir/manifest.json" | ConvertFrom-Json).models
foreach ($m in @($models.'2b', $models.'4b')) {
    $path = Join-Path $dir $m.path
    if ((Get-Item $path -ErrorAction Stop).Length -ne $m.size_bytes -or (Get-FileHash $path -Algorithm SHA256).Hash -ne $m.sha256) { throw $m.filename }
    "$($m.filename): SHA-256 OK"
}
```

**4. 离线检查 R7 校准规则。** 以下四个单元测试只用 Python 标准库和固定输入，分别检查偏置抵消、“未说明”门控、并列与非法输入、三个锚的均值。

```powershell
Push-Location research/r6a_colab_8b14b/epfc_fix
python -B -m unittest test_epfc.Rules.test_relative_centering test_epfc.Rules.test_gate_protection_and_hybrid test_epfc.Rules.test_ties_and_invalid test_epfc.Rules.test_exact_three_means
Pop-Location
```

若要从头生成云端读数，R6A 和 R6B 使用仓库外的 `colab` 命令行工具。需要自行安装支持会话创建、执行、上传、下载与停止的版本，登录自己的 Colab 账号，确认 GPU 配额和计算费用，并能从云端访问 Python 软件源与 Hugging Face。R6B 从公共固定版本下载模型，不需要 Hugging Face 令牌。[R6B 完整流程](research/r6b_colab_diffbridge/REPRODUCE.md)的“纯本地复算”会校验每份桥权重；仓库不分发这些 `.pt` 或训练归档，需先完成训练并取回产物，才能通过这一步。已有结果可直接查看[1.7B](research/r6b_colab_diffbridge/results/tables.md) 和 [4B](research/r6b_colab_diffbridge/results/4b/tables.md) 计分表。

[GPU 桥接口说明](research/r4_shared/BRIDGE.md) · [R7 已采集读数重放与 4B 锚点重测](research/r6a_colab_8b14b/epfc_fix/REPRODUCE.md)
