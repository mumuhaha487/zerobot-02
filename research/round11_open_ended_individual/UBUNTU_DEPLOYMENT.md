# ZeroBot-Individual-01 Ubuntu 独立部署与运维手册（UBUNTU_DEPLOYMENT）

## 一、生产零干扰隔离设计

为严格保护现有生产系统（`/workspace/zerobot-02`、`zerobot-life.service`、端口 `18600/18650`、`soul.db` 及 `v18` LoRA 存档），第十一轮常驻研究个体采用完全隔离的用户态独立部署：

| 配置项 | 既有生产系统（严禁触碰） | 本轮独立研究个体 **`ZeroBot-Individual-01`** |
|---|---|---|
| 部署路径 | `/workspace/zerobot-02` | `~/zerobot-individual-01` |
| Python 环境 | `/workspace/zerobot-02/.venv` | `~/zerobot-individual-01/.venv`（独立 `uv` Python 3.12 + `numpy` + `scipy`） |
| 数据库 | `/workspace/zerobot-02/data/.../soul.db` | `~/zerobot-individual-01/data/individual_01.sqlite3`（SQLite WAL） |
| 服务名称 | `zerobot-life.service`（系统级） | `zerobot-individual-01.service`（用户级 `systemd --user`） |
| 观察端口 | `18600`（公网网页） | **`18701`**（只读研究观察接口，受防火墙保护默认仅内网/本机可见，零私聊、零公网暴露） |
| 推理访问方式 | 读写对话 + 训练调度 | **严格只读**调用已有授权 `01-ai/Yi-1.5-9B` `/v1/completions`（每小时严格限额 `<= 12` 次调用 / `<= 2,400` tokens，绝不重载 LoRA、绝不写生产库） |
| 密钥安全 | `/workspace/zerobot-02/.env` | 本机提取仅 3 项推理配置至 `chmod 600 .env.runtime`，**零凭据写入代码、日志或 GitHub** |

---

## 二、常用查看、停止、恢复与检查点回退命令（在 Ubuntu 上执行）

```bash
# 1. 查看服务运行状态与内存/CPU 占用
systemctl --user status zerobot-individual-01.service --no-pager

# 2. 查看只读实时状态、最近经历、自主想法、委派记录与真实墙钟里程碑
curl -sS http://127.0.0.1:18701/api/status | python3 -m json.tool
curl -sS http://127.0.0.1:18701/api/events | python3 -m json.tool
curl -sS http://127.0.0.1:18701/api/ideas | python3 -m json.tool
curl -sS http://127.0.0.1:18701/api/delegations | python3 -m json.tool
curl -sS http://127.0.0.1:18701/api/checkpoints | python3 -m json.tool
curl -sS http://127.0.0.1:18701/api/milestones | python3 -m json.tool

# 3. 浏览器打开只读观察页（通过 SSH 本地端口转发，不额外开放防火墙）
# ssh -L 18701:127.0.0.1:18701 <UBUNTU_USER>@<UBUNTU_HOST>
# 然后访问 http://127.0.0.1:18701/

# 4. 查看结构化 JSONL 真实运行日志
tail -n 30 ~/zerobot-individual-01/data/runtime_events.jsonl

# 5. 平滑停止 / 重启服务（自动触发 graceful_shutdown 检查点保存）
systemctl --user stop zerobot-individual-01.service
systemctl --user start zerobot-individual-01.service
systemctl --user restart zerobot-individual-01.service

# 6. 回退至指定历史检查点（先停止服务，再回退，最后重启）
systemctl --user stop zerobot-individual-01.service
cd ~/zerobot-individual-01 && .venv/bin/python -B runtime/individual_daemon.py \
  --data-dir ~/zerobot-individual-01/data --rollback-ckpt <CKPT_ID>
systemctl --user start zerobot-individual-01.service
```

---

## 三、Windows 端一键增量部署命令

```powershell
python -B research\round11_open_ended_individual\deployment\deploy_ubuntu.py
```

脚本仅同步白名单代码目录（`core/`、`adapters/`、`runtime/`、`baselines/`、`deployment/`），采用 `.tmp` 原子重命名上传，完整保留服务器端 SQLite 运行数据、日志与检查点。
