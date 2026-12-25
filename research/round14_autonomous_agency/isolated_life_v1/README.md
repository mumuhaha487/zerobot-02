# ZeroBot 本机个体

双击运行的是本机缓存的 **Qwen2.5-0.5B-Instruct**。可以输入周围发生的事，也可以让它自己运行。它可能沉默，也可能说出无关的片段。原始输入和输出保存在本机，程序不会把这些记录重新当成提示词。

正式的 **Yi-1.5-9B Base NF4 + v18** 使用单独的模型入口和存档，需要授权 GPU、离线模型资产和可信清单。该入口尚未在正式设备上跑通。

## 一、双击启动与常用命令（Windows）

双击 [start_island_dev.cmd](start_island_dev.cmd) 即可启动本机离线开发个体：

- 脚本纯 ASCII、相对路径，调用 `python -B -u -X utf8`；失败会停留显示退出码。
- 默认存档位于仓库外独立目录：开发档 `%LOCALAPPDATA%\ZeroBot02\isolated_life_v1_dev`；正式档 `%LOCALAPPDATA%\ZeroBot02\isolated_life_v1_formal`。
- 每份存档只能由一个进程写入。启动时先加锁检查存档、后端和运行配置，加载后再核对模型指纹。版本不兼容时会拒绝续接。
- 交互默认每步节流 `250ms`（仅限资源，不改变放电触发逻辑）。非法或超长输入不会让程序退出。

控制台交互（仅 `/` 开头是命令，事件原文和模型输出绝不当作命令）：

- 直接输入中文并回车：作为外部环境事件感知一次（不强制回复，不扣唤醒预算；零外部输入时仍允许自然放电发言）
- `/状态`：查看总状态与最近真实发言 | `/发言`：单看最近真实发言（不被耗尽记录淹没）
- `/预算`：查看预算 | `/补给 N`：显式增加预算（新建个体默认 **4 次**唤醒额度，耗尽后不会因重启自动增加）
- `/恢复`（或 `/resume`）：中断或失败停呼后，由你手动确认解除停呼（保留已扣费和原始未完成/失败记录，绝不自动重放）
- `/静默` / `/噪声`：开关背景噪声（跨重启持久保存）
- `/帮助`：显示帮助 | `/退出`：保存并退出

输出末尾出现 Unicode 替换字符时，屏幕会提示“末尾可能截断”，数据库里的原话保持不变。

## 二、本机依赖与缓存规则

- **离线开发依赖**：Python 3.10+，已安装 `numpy`、`torch`（CPU 可用）、`transformers`（严格离线 `local_files_only=True`、`trust_remote_code=False`）。双击启动器若提示找不到 `python`，请先安装 Python 并勾选加入 PATH。
- **开发模型缓存位置规则**：程序自动扫描 `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/` 下的子目录，按名称排序仅选用**同时包含 `config.json`、分词器文件和非空权重文件（`*.safetensors` / `*.bin`）的完整快照**，自动跳过不完整目录；亦可用 `--model-path <目录>` 显式指定。

## 三、非交互、本机 CUDA 开发与正式入口

- **CPU 开发默认不变**（`--backend dev`，身份 `dev_qwen25_05b`，存档 `%LOCALAPPDATA%\ZeroBot02\isolated_life_v1_dev`）。
- **本机 CUDA 开发入口**（`--backend dev-cuda`，身份 `dev_qwen25_05b_cuda`，独立存档 `%LOCALAPPDATA%\ZeroBot02\isolated_life_v1_dev_cuda`）：严格要求 `torch.cuda.is_available()` 且全部参数驻留目标 GPU，**拒绝回退至 CPU**；记录参数设备/精度、模型指纹、推理显存与首步干预证据。不可与正式 `Yi-1.5-9B NF4 + v18` 或 CPU 开发档混用。

```powershell
# 本机 RTX 3070 定时离线观察：必须选用装有 CUDA 版 PyTorch 的 Python 解释器与全新未使用目录。
# 默认唤醒预算为 4 次，耗尽后不会自动补给或触发新推理，其余时长仅继续静默演化并记录阻止次数（并非全程在生成）。
<CUDA版Python解释器> -B -u -X utf8 run_timed_dev.py --backend dev-cuda --cuda-device cuda:0 --cuda-dtype bfloat16 --home <全新CUDA存档目录> --duration-seconds 7200 --pace-ms 250 --report-every-seconds 60

# 查看 CUDA 开发档状态（不加载模型，校验后端身份）
<CUDA版Python解释器> -B -u -X utf8 cli.py --backend dev-cuda --status --home <全新CUDA存档目录>

# 在本目录查看默认个体。补给前先关闭持有存档的控制台，或在该控制台输入 /补给 2。
python -B -u -X utf8 cli.py --status
python -B -u -X utf8 cli.py --refill 2

# 在独立目录新建一个体，送入一条环境事件，运行后保存退出
$homeDir = Join-Path $env:LOCALAPPDATA 'ZeroBot02\example'
python -B -u -X utf8 cli.py --new --home $homeDir --budget 3 --event "桌上的水杯是空的。" --event-id ev-1 --steps 800
python -B -u -X utf8 cli.py --home $homeDir --status

# 显式正式入口（待 T4 与外部可信清单齐备；缺底座/适配器/清单或指纹不符直接阻断）
python -B -u -X utf8 cli.py --backend formal --model-path "Yi-1.5-9B目录" --adapter-path "v18目录" --trusted-manifest "可信清单.json"
```

可信清单 JSON 须含 `manifest_kind="zerobot02_formal_asset_manifest_v1"`、`expected_base_name_or_path`、`expected_base_model_type`、`expected_hidden_size`、`expected_num_hidden_layers`、`expected_vocab_size`、`base_files_sha256`（须覆盖 `config.json`、分词器及全部权重分片）和 `adapter_files_sha256`（须覆盖 `adapter_config.json` 及全部适配器权重）；且 `adapter_config.json` 内 `base_model_name_or_path` 须与期望底座一致。`--status` 与 `--refill` 也强制核对 `--backend` 身份，防止误操作另一身份存档。

- `--steps` 不得为负数，`--max-new-tokens` 限于 `1..256`，`--budget` 不得为负数，`--threads` 限于 `1..4`；既有存档若修改了配置参数，将在加载模型权重前直接拒绝。

## 四、核心机制（schema v2）

借用[外积快权记忆](https://proceedings.mlr.press/v139/schlag21a.html)和[隐层干预](https://proceedings.mlr.press/v235/ghandeharioun24a.html)的思路。背景噪声在空存档上也能触发生成；有记忆时，模型生成第一步可以受到此前经历的影响。更换任意方向也可能改变输出，尚不能从这点判断它在意哪件事。

- **预算预扣与故障隔离**：真实放电触发唤醒后，**在调用模型前**原子提交预扣预算、演化后快照、随机态及 `in_flight_incomplete` 标记；调用成功才原子写入真实结果与记忆更新，失败或 Ctrl+C 中断不污染 `SNN`/`M`、不自动重试、重启保留扣额与未完成记录并主动提示恢复。交互模式输入 `/恢复`（或 `/resume`），或重启加 `--clear-halt`，即可手动解除停呼。
- **关联快权记忆与首步原生尺度干预**：
  - 每段外部事件（单次无模板 forward）与每次自生成非终止片段（含首末词元，不含零输入启动占位）一视同仁：逐词元真实隐状态进入 `PlasticSNN`，同时在线聚合段内均值 `hbar` 与有界活动键 `a`（脉冲迹 + 正的阈下膜电位，零信号保持零），每段等权写入一次有界 `64×d` 矩阵 `M`。
  - 更新采用带冷启动去偏的按段写入，静默期 `M` 与质量均按 `0.999` 真实衰减（`nbar` 仅随写入段追踪原生隐状态范数，绝不抵消静默衰减或把微小信号放大）。
  - 唤醒仍仅在真实放电时触发；读 `v = M^T s`，仅在首步（无确认 BOS 时用单位置全零 `inputs_embeds`）执行 `h0' = (1 - α) h0 + α ||h0|| v / (||v|| + ε)`，`α = 0.5 tanh(||v|| / (nbar + ε))`，零历史/零迹时原样不改；随后立即撤除钩子。

## 五、测试

```powershell
python -B tests/test_isolated_life.py -v
```
