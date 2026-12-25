# island_material_space

持久有限材料空间隔离切片：带独立中性物理遮挡带演化、原子 SQLite 持久化与崩溃重启不重复扣费保护、以及 RFC 7396 受限 JSON 差异校验数据端口。

> 重要披露：**这一版没有公开表达机会**（自然文字输出默认私有，不自动展示给外界）。同时将当前可见物态渲染为紧凑 JSON 结构本身带有界面形状诱导，详见 `PLAN_FROZEN.md`。全部输出显式标记 `is_formal=false`。

## 文件说明
- `PLAN_FROZEN.md`：冻结参数、物理规则、三栏分离验证方案、成本与界面形状披露。
- `world.py`：`MaterialWorldStore`（SQLite 原子锁/事务/预扣账本/快照备份）与严格 RFC 7396 差异校验器。
- `perception.py`：开放路径纯客观感知渲染（无“我”、任务、选项、示例、旧文本/KV/回执）与隔离阳性格式检查渲染。
- `fixture_demo.py`：无模型确定性环境验证套件（不混入模型评估）。
- `run_material_9b.py`：离线复用 `01-ai/Yi-1.5-9B` Base NF4 的双栏执行入口（隔离 `positive_instructed` 与 `open_9b`，若有首个合法自生改动则自动分叉三支短对照）。
- `cli.py`：单命令纯文本 CLI 入口。
- `tests/test_material_space.py`：CPU 单元测试与源码卫生检查。

## 常用命令
1. 运行 CPU 单元测试：
```bash
python -B -m unittest discover -s research/round14_autonomous_agency/island_material_space/tests -v
```
2. 运行无模型确定性夹具演示（全新目录）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_material_space/cli.py fixture --home <FRESH_FIXTURE_DIR>
```
3. 只读查看任意隔离存档状态（不加载模型）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_material_space/cli.py status --home <ARCHIVE_DIR>
```
4. 离线运行真实 9B 双栏批次（需本地 `01-ai/Yi-1.5-9B` safetensors 目录）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_material_space/cli.py run-9b-batch \
  --model-dir <MODEL_DIR> \
  --out-dir <FRESH_OUT_DIR> \
  --device cuda:0
```
