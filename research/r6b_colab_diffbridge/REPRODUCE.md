# 复现清单

以下命令从本目录执行。Colab CLI 须已登录，Python 3.12+ 与 NumPy 用于本地计分。训练无需 Hugging Face 令牌；全程只操作名为 `round6b-run` 的会话。如果已有同名运行，不要重复创建或覆盖。

## 准备

```powershell
python -B scripts/prepare.py
python -B scripts/test_score.py
python -B scripts/transfer.py pack
colab new -s round6b-run --gpu T4
colab exec -s round6b-run --timeout 900 -f scripts/remote_setup.py
colab exec -s round6b-run --timeout 180 -f scripts/remote_probe.py
```

`prepare.py` 对照 R4 manifest 校验源文件；上传包采用白名单，仅训练文件含标签。云端的 torch 由 Colab 镜像提供，模型固定到本次实验的提交；精确环境保存在各模型的 `environment.json`。本机有 torch 和 transformers 4.57.6 时，还可运行 `python -B -m unittest discover -s scripts -p "test_*.py"`。

## 顺序运行两个模型

```powershell
colab upload -s round6b-run transfer/inputs.zip /content/r6b-inputs.zip
colab exec -s round6b-run --timeout 900 -f scripts/remote_launch.py
colab upload -s round6b-run scripts/remote_job.py /content/r6b-generic-job.py
colab upload -s round6b-run scripts/scale_job.py /content/r6b-scale-job.py
colab exec -s round6b-run --timeout 90 -f scripts/launch_scale.py
colab exec -s round6b-run --timeout 90 -f scripts/remote_status.py
```

末行可重复执行。4B 先下载权重，等 1.7B 审计与归档均完成才启动训练。每个模型先按训练世界做两折验证，再在全部训练世界训练 30 份轻量权重；生成模型锁后才允许预测和审计。一旦两份状态均为 `success: true`，立即收回：

```powershell
python -B scripts/collect.py
```

该脚本执行两次 `colab download -s round6b-run`，校验归档、逐文件 SHA-256 及训练锁并解压，随后立即运行 `colab stop -s round6b-run` 和 `colab sessions`。确认释放的时间和归档摘要写入 `results/release_receipt.json`。如实验中断，先取回现有日志与阶段产物，然后用同样两条停机与确认命令释放会话。

## 纯本地复算

下列步骤可合并为一条命令：`python -B scripts/postprocess.py`。

```powershell
python -B scripts/score.py --results results
python -B scripts/score.py --results results/4b
python -B scripts/swap_diagnostic.py --results results
python -B scripts/swap_diagnostic.py --results results/4b
python -B scripts/figures.py --results results --out figures
python -B scripts/figures.py --results results/4b --out figures/4b
python -B scripts/report_tables.py --results results
python -B scripts/report_tables.py --results results/4b
python -B scripts/publish.py
```

安装了 Python Playwright、Pillow 和 Microsoft Edge 的 Windows 主机还可运行 `python -B scripts/verify_figures.py --expect 8`，按浏览器实际渲染检查八张 SVG 的标签边界、点线可见性和数据来源，输出在 `figures/qa/`。

每个模型的 `weights/` 保存桥和读出，`predictions/` 保存动作、分数和实测额外槽位，`logs/` 保存两折曲线、训练配置和梯度证据，`timing/` 保存 GPU 同步计时样本，`language_audit.json` 保存逐目标词 KL / NLL、9 点意愿扫描和续写。权重不含 Qwen 主干；按协议中的主干版本加载。
