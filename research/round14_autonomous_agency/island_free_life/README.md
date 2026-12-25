# island_free_life

面向开放连续个体的自由版运行入口：解除研究者人工词元上限（`24/32/48/96/110/256/1024`）、按思考次数扣费、固定冷却、停止字符串与旧采样截断；保留真实持续上下文（`past_key_values`）、演化后的随机流状态、SNN/关联记忆同上下文回传、无固定品类的开放 UTF-8 媒介与严格锚定的独立提交通道。

> 诚实披露：
> - 全部开发运行均为 `is_formal=false`（无正式 v18 适配器）。
> - 私下文字流**绝不**自动公开；`public_inbox` 仅限本机隔离可读收件箱，绝不外发。
> - 开放版输入中**不含**提交通道格式提示；未经过相应训练的裸底座模型（`Yi-1.5-9B Base`）通常无法自发产出控制尾帧，实际可达性以实测字段 `channel_reachable_by_open_base_9b` 为准，绝不冒领。
> - 现有链路限制完整排查见 [LIMITS_AUDIT.md](LIMITS_AUDIT.md)。

## 文件说明
- `LIMITS_AUDIT.md`：现有控制台、服务、daemon 与旧路径限制审计及保留边界说明。
- `open_world.py`：无格子/无品类上限的 UTF-8 开放作品媒介、修订历史、本机隔离收件箱与独立封闭尾帧通道解析器（不扫正文、代码块、引用、假设、撤回或截断）。
- `free_engine.py`：分块无截断连续 KV 前向、原生 `native_eos_only` 与隔离 `legacy_sampling_control`、真实演化 PCG64 随机流持久化、诚实有损滚动上下文归档（`context_archive`）、非脉冲/脉冲/安静不调用入口、原子暂停/停止/跨进程恢复。
- `cli.py`：纯文本控制入口（`start` / `status` / `pause` / `stop` / `resume` / `inject-event` / `fixture`）。
- `run_free13_9b.py`：离线 `01-ai/Yi-1.5-9B` Base NF4 实测脚本（从公开材料与种子重建温室与木杆起点、4 个全新无任务中文环境开放连续运行、隔离旧采样对照、隔离无目标格式可达性检查与匿名盲包导出）。
- `tests/test_free_life.py`：CPU 小型 PyTorch 连续分块等价、暂停中段跨进程恢复等价、超长滚动归档不丢新输入尾部、无思考配额与非脉冲入口、开放媒介与独立尾帧拒收/幂等及源码卫生测试。

## 常用命令
1. CPU 单元测试：
```bash
python -B -X utf8 -m unittest discover -s research/round14_autonomous_agency/island_free_life/tests -v
```
2. 开放媒介与独立通道工程夹具（明确标 `fixture_test_write`）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py fixture --home <FRESH_DIR>
```
3. 启停与状态控制（独立纯文本 CLI）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py start --home <FRESH_DIR> --model-dir <MODEL_DIR> --device cuda:0 --max-wall-sec 3600
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py status --home <RUN_DIR>
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py inject-event --home <RUN_DIR> --text "<客观中文事件>"
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py pause --home <RUN_DIR>
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py resume --home <RUN_DIR> --model-dir <MODEL_DIR> --device cuda:0 --max-wall-sec 3600
python -B -u -X utf8 research/round14_autonomous_agency/island_free_life/cli.py stop --home <RUN_DIR>
```
