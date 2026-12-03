# Round 8B 复核与复现

从本目录执行命令。离线复核使用归档结果，不启动 Colab；复现训练才需要 GPU。旧轮次目录只读，Python 命令使用 `-B`。

## 离线复核

1. 用原脚本重建 R5B 世界与 Stage 1 参考结果。审计默认只检查字节：

   ```powershell
   python -B ../r5b_unified_organism/world_locked/audit.py
   python -B organism/replay.py prepare
   python -B organism/verify_replay.py
   ```

2. 在本地接回感知标签、运行四臂身体复跑。第三臂无身体 LM 用独立动作 logits；关闭 LoRA 的 FP16 双系统用同卡独立预测。

   ```powershell
   python -B perception/score.py --fit perception/fit_output --blind perception/blind_output
   python -B organism/replay.py run --readings perception/blind_output/readings.jsonl --actions perception/blind_output/actions.jsonl --off-readings perception/blind_output/base_readings.jsonl
   python -B organism/figure.py
   python -B organism/diagnostic/posthoc.py --on perception/blind_output/readings.jsonl --off perception/blind_output/base_readings.jsonl
   ```

3. 重算两规模 HVS、双向误翻、54 对连续难题和身体交换，重建 SVG：

   ```powershell
   python -B bridge/score_bridge.py bridge/results17
   python -B bridge/score_bridge.py bridge/results4
   python -B bridge/figures_bridge.py bridge/results17 bridge/results4
   python -B bridge/check_figure.py
   python -B ops/verify_public.py
   ```

公开版使用 `ops/verify_public.py` 核对脱敏文件的 SHA-256、四份下载回执、释放时间和 20,736 条锁定盲预测。原始下载包、权重和逐条 CLI 输出不随仓库提供。完整原档的持有者可在原始副本运行 `ops/verify_delivery.py`，重算下载包及成员哈希。

## 从头训练

在无上次结果、回执及状态标记的干净研究副本执行。保留旧轮次锁定文件和本目录内的脚本、协议、原始输入与摘要；不要在已有证据目录原地重训。需要已登录的 Colab CLI、公开 Hugging Face 下载权限和 T4 配额。云端模型版本、PyTorch 和 CUDA 实际版本随输出归档记录。

```powershell
python -B perception/prepare.py
python -B bridge/pack_bridge.py
python -B ops/perception_pack.py fit
colab sessions
python -B ops/session.py new --gpu T4
python -B ops/session.py exec --timeout 100 -f ops/setup_remote.py
python -B ops/control.py upload bridge/remote.zip bridge-input.zip
python -B ops/control.py start bridge17
python -B ops/control.py upload transfer/fit-input.zip fit-input.zip
python -B ops/control.py start fit
python -B ops/finish.py
```

创建命令使用唯一授权的会话名 `round8b-run`。如已有同名会话，应先辨明归属；只有 T4 无配额才改申请同名 L4。训练和盲测以文件白名单上传；LoRA 训练权重校验取回后才上传感知盲测包。原始 R4 盲测答案与 R5B 评分答案都保留在本地。GPU 上四项作业使用同一把互斥锁；4B M2 的算法和超参数在 1.7B 盲测之前已定。

`finish.py` 会下载已完成的归档、校验后解压；最后一份下载通过后立即停止该会话并调用 `colab sessions`，不会等待本地评分。若中途异常，检查 `ops/status_remote.py` 和对应的 `.state.json`；用 `python -B ops/control.py collect <作业名>` 取回已封存的成功或失败归档，再用 `python -B ops/finish.py release` 释放。作业名为 `bridge17`、`fit`、`blind`、`bridge4`。

模型配方与逐试次文件结构见 [感知复现](perception/REPRODUCE.md)、[身体闭环](organism/README.md)、[桥接协议](bridge/PROTOCOL.md)。
