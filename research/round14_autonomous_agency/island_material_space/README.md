# island_material_space

在这个独立场地中，物件和剩余材料会保留到下一步。遮挡带移动时，物件可能暂时看不见。个体可以提交物件变化，也可以不做任何改动。场地只接收完整、有效且确实改变物件的 JSON 数据。

**第一次运行中，9B 没有改动物件。** 复核 [原始版本](https://github.com/mumuhaha487/zerobot-02/tree/3ad7742917e51e72a1270abfc8c78610677b69f9/research/round14_autonomous_agency/island_material_space) 的私有存档发现，12 次开放生成和 4 次独立格式检查，去掉开头空白后，首字符都不是接口所需的 `{`。其中 8 次开放生成和 4 次格式检查达到长度上限。即使继续写完这 12 段，保留现有开头也无法整段接收。这个结果不能区分不愿参与和不会操作。

## 修订后的工程复核

本机 CPU 测试 11 项通过。以下是另用新副本进行的主控自查，操作由测试替身预设。

- 替身创建圆片后，三份副本都剩 14 份材料和 11 次调用机会。下一步分别看见圆片、看不见圆片、看见等成本的布片。三份副本改名复制后均被主线续接入口拒绝。
- 连续运行 13 步，与运行 3 步后换进程再运行 10 步，逐步记录和扣费账本一致（忽略时间和自增行号），最终脉冲网络和关联记忆数组逐项相同。保留实际后果的对照副本也复现了这条轨迹。第 13 步因额度耗尽未调用。
- 使用 Yi 的分词器，保留两个初始物件，在第 0、1 列空格补入七个黏土圆片。第 8 刻九件物件可见。旧感知上限 256 会遗漏最后 19 个词元；新路径在 CPU 替身上，感知与生成两次前向收到的 275 个词元逐项相同。

> 重要披露：**这一版没有公开表达机会**（自然文字输出默认私有，不自动展示给外界；默认进度也不打印私语）。将当前可见物态渲染为紧凑 JSON 结构本身带有界面形状诱导，详见 [PLAN_FROZEN.md](PLAN_FROZEN.md)。全部输出显式标记 `is_formal=false`。

## 实测版（v1）与修订版（v2）的区别

首次 9B 实测记录见 [FIRST_RUN.md](FIRST_RUN.md) 与 [first_run.json](first_run.json)（原样保留，不得将以下修订追溯认作该批实测结果；本次修订**未**重新执行 GPU 或真实 9B 测试）：

1. **跨进程恢复、事务防重扣与锁归属（`world.py` / `cli.py`）**
   - 实测版（v1）：仅支持新建与只读查看；`pre_deduct_call` 未拦截在途/停呼/错刻/错序调用；无主 `close()` 可能误删写锁；静态保存了未实际推进的初始随机态。
   - 修订版（v2）：升至 `schema_version=2`，新增 `resume-open` 显式跨进程恢复，严格校验后端类型、正式/开发标记、去瞬时遥测后的规范化身份与权重摘要、不可变配置/种子摘要、协议与共享投影摘要、账本余额、中断/停呼标志、`ticks` 进度和解码序号；拒绝重置或续写旧版 v1、错档、锁定档与中断/停呼档。数据库内部持久保存 `lineage_role`、`parent_run_id`、`branch_id` 与 `branch_origin`，不依赖目录名或路径；`status`、`open_for_resume` 与 `resume-open` 拒绝接纳任何对照分支（含未干预的 `real_consequence`）、缺少分档标记的旧 v2 档以及包含 `interventions` 的档案。非真实 Yi 后端的 `run_id` 按实际 `backend_kind` 命名且严禁标为 `is_formal=true`。`pre_deduct_call` 与 `commit_tick_step` 在事务内强制校验状态边界，写锁绑定随机令牌防止无主 `close()` 误删。如实记录 `rng_policy=per_step_derived_seed_no_evolved_stream`（按步派生种子，未声称持久化了演化后的 RNG 流）。
2. **生成上下文逐词元回传与完整感知校验（`run_material_9b.py`）**
   - 实测版（v1）：调用 `backend.perceive_text(raw_out)` 将刚生成文字重新分词朗读，非原生成上下文隐层；感知固定 `max_tokens=256`，多物件全可见时（如 9 件 275 词元）会静默截断末尾而生成仍读全篇；默认进度打印截断私语。
   - 修订版（v2）：新增本地 `generate_hooked_with_writeback`，在同一生成上下文的层 18 挂钩直接回传每个非终止词元（含首词元与长度截断时的末词元），不重复写前缀，不回传终止词元；异常中断不污染已保存的 SNN 与关联记忆。将 `max_perception_tokens=1024` 与 `require_exact_prefix_match=true` 写入不可变配置摘要，逐刻校验 SNN 实际感知的 `token_ids`、喂入个数和生成前缀完全一致，超限或截短立即以 `perception_failed_halted` 停记且不污染记忆或当未行动。默认 stdout 进度省略私语原文。**注意：新写回与长感知路径目前仅经 CPU 小型假模型检验，`writeback_real_gpu_verified=false`，仍待真机 9B 复核。**
3. **事后感知前精确分叉对照（`world.py` / `run_material_9b.py`）**
   - 实测版（v1）：从感知前快照重造事后，丢失一次感知、写回、扣费和解码序号，且换用了独立随机种子。
   - 修订版（v2）：在首次合法改动提交后、尚未感知新结果前保存 `cut_after_first_mut_tick<t>.sqlite3` 与 `first_mutation_cut.json`（含 SHA-256）。分叉副本先由 `stamp_counterfactual_branch` 写入独立 `run_id`、`parent_run_id`、`lineage_role`、`branch_id` 与 `branch_origin`，再经内部 `open_counterfactual_branch_for_run` 运行，绝不改变 `real_consequence` 的动力学、历史、种子或扣账，且三支副本无论复制/改名到何处均无法再混回主线。`cost_only_revoked` 与 `same_cost_unrelated` 仅通过独立 `interventions` 表修改外界物态。等成本无关变化严格校验不覆盖已有键、不碰撞、不同对象、不等价且成本精确一致，无法构造时如实记 `available=false`。恢复后不再二次切首动作；无真实合法改动绝不造样本。

## 文件说明
- `PLAN_FROZEN.md`：原冻结参数、物理规则、三栏分离验证方案与界面形状披露（只读保留）。
- `FIRST_RUN.md` / `first_run.json`：首次 9B 实测脱敏记录（只读保留）。
- `world.py`：`MaterialWorldStore`（schema v2、持令牌写锁、事务防重扣、显式恢复校验、独立 `interventions` 表）、严格 RFC 7396 差异校验器与等成本无关外界构造器。
- `perception.py`：开放路径纯客观感知渲染与隔离阳性格式检查渲染。
- `fixture_demo.py`：无模型确定性环境验证套件（不混入模型评估）。
- `run_material_9b.py`：离线复用 `01-ai/Yi-1.5-9B` Base NF4 的双栏执行、同上下文回传、跨进程恢复与三支隔离对照入口。
- `cli.py`：纯文本 CLI 入口（不含测试注入或假模型参数）。
- `tests/_stub_worker.py`：仅限测试目录使用的 CPU 小型 PyTorch 假模型及子进程驱动（非 9B，未接入 CLI）。
- `tests/test_material_space.py`：CPU 单测、假模型回传测试、跨进程恢复等价测试、拒接矩阵与源码卫生检查。

## 复核命令
1. 运行完整 CPU 单元测试（含小型假模型回传与跨进程恢复/对照一致性验证）：
```bash
python -B -X utf8 -m unittest discover -s research/round14_autonomous_agency/island_material_space/tests -v
```
2. 运行无模型确定性夹具验证（全新目录）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_material_space/cli.py fixture --home <FRESH_FIXTURE_DIR>
```
3. 只读查看既有隔离存档（兼容 v1/v2，不加载模型、不加锁；v1 显示 `resumable=false`）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_material_space/cli.py status --home <ARCHIVE_DIR>
```
4. 离线运行新 9B 双栏批次（新建目录，拒绝覆盖；须本地 `01-ai/Yi-1.5-9B` safetensors）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_material_space/cli.py run-9b-batch \
  --model-dir <MODEL_DIR> \
  --out-dir <FRESH_OUT_DIR> \
  --device cuda:0
```
5. 跨进程显式恢复既有 v2 正常边界开放个体（拒接 v1/错档/锁定/中断/停呼档）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_material_space/cli.py resume-open \
  --home <EXISTING_V2_OPEN_DIR> \
  --model-dir <MODEL_DIR> \
  --device cuda:0 \
  --add-windows 1
```

## 当前剩余限制
- 尚未在真实 `Yi-1.5-9B` GPU 上复核 `generate_hooked_with_writeback` 的新写回路径与 `resume-open`；CPU 假模型仅验证控制流、挂钩回调、账本与跨进程一致性，不代表 9B 行为。
- 本版仍无公开表达通道；JSON 物态排版仍带界面形状诱导。
- `rng_policy=per_step_derived_seed_no_evolved_stream`，未保存演化后的随机流状态。
- 无外部可信正式适配器（v18），全部开发运行均为 `is_formal=false`。
