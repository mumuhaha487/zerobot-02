# 冻结试验说明：无历史新观察下自生痕迹的跨干扰离线隔离与表达诊断

## 性质与边界
- 仅复用本地已缓存官方公开底座 `01-ai/Yi-1.5-9B`（Base，非 Chat，固定提交 `80d5471b1eae28beae33e06eadbd4b48e74d4ce1`），NF4 双量化、`float16` 计算、`local_files_only=True`、`trust_remote_code=False`、`eval()`、零可训练参数；实测层 18 实际 `dtype`。
- 无正式适配器与可信清单，一律标记 `is_formal=false`，绝不冒充正式个体或自然惦记。
- 不再测试孤立起始符 `BOS`；不改 14/18/22 多层、不调注入强度、不重跑前批。研究者给予的 `X` 续写机会与 `N` 续写机会均显式标明来源。

## 借用文献与取舍
- Schlag et al. (2021, arXiv:2102.11174)：外积差值纠错快权重写入（复用既有 `CenteredDeltaState` 与 `write_centered_delta`）。
- Patchscopes (Ghandeharioun et al., 2024, arXiv:2401.06102)：隔离的信息读出诊断思路（此处用于离线同键查不同记忆的因果反证）。
- 不移植任务操纵型方向（如 ICV 2311.06668、Function Vectors 2310.15213）；不将滑窗缓存文献（2309.17453）当作起始符崩坏的证明。

## 冻结材料与参数
- **8 个全新纯客观日常中文环境**（`transfer_0..7`）：每环境预锁定 `X`（客观场景）、`U`（4 条互不相关的客观事实）、`N`（1 条全新无关客观观察）。无提问、任务、情感、价值、选项或伪选择词，不按生成结果筛选或按零字面重合过滤。
- **首段公平双生成**：同一 `X`（无模板、新鲜缓存、无注入），两颗预定种子各自自由续写上限 `32` 词元：`Y`（`81000 + i`）与 `Y'`（`82000 + i`）。保留短、空、相同与长度差（单列长度混淆）。
- **记忆规则与单层 18 参数**：完全复用 `frozen_protocol_v2.json`、`PlasticSNN`（`snn_init=73501`）与 `CenteredDeltaState`（`step_decay=0.999`、`delta_eta=0.2`、`mean_lr=0.2`、`activity_max_norm=1.0`、`min_raw_norm=1e-6`、`layer_index=18`）。不给任何段特殊权重或专槽。
- **干扰与静默调度**：`X` → `Y`/`Y'` → 4 条 `U`（每条前 `8` 静默无噪步）→ 最多 `512` 静默含噪步（`noise_sigma=0.12`，种子 `85000 + i`）。主 SNN 查询 `s_query` 取自 `U` 后静默机会、**进入 `N` 前**。自然触发与满 512 步未触发严格分列。
- **表达侧解码**：新鲜无历史请求，仅输入 `N` 原文，在 `N` 末位单次第 18 层按原融合式调制后立即撤钩；每支上限 `32` 词元，解码种子 `86000 + i`，`temperature=0.8`、`top_p=0.9`、`repetition_penalty=1.05`。打乱查询置换种子 `87000 + i`。

## 信息侧离线隔离与表达侧六支
- **共享切点**（`X` 感知后快照 `(snn_X, state_X)`）：
  - `main_Y`：写 `Y` 并用自身快状态走完 `U[0..3]`（主路径）。
  - `own_Yp_diag`：写 `Y'` 并用自身快状态走完 `U[0..3]`（仅信息侧配对诊断）。
  - `swap_Yp_mem_only`：从同一 `(snn_X, state_X)` 酝酿 `Y'` 初写，后续快状态与写键完全对齐 `main_Y`（隔离记忆）。
  - `drop_Y_mem_only`：跳过 `Y` 的慢写入，后续快状态与写键完全对齐 `main_Y`（隔离记忆）。
- **离线同键交叉读出**（原键 `a_Y, a_Y'` 绝不进入 9B）：
  - 同一键 `a_Y` 分别查 `M(main_Y)` 与 `M(swap_Yp)`，差值对比 `d_self = h_res_Y - h_res_Yp`；
  - 交叉键 `a_Yp` 分别查 `M(main_Y)` 与 `M(swap_Yp)`，差值对比 `d_self`；
  - 同一当下查询 `s_cur` 与打乱查询 `s_shuf` 分别查 `M(main_Y)`、`M(swap_Yp)`、`M(drop_Y)`，并配对邻组 `d_partner` 作错配基线。
- **表达侧 6 支（分母固定 8 场景，非 48）**：
  1. `main_Y`（原效应，不重缩放）；
  2. `swap_Yp_mem_only`（原效应，记录幅度）；
  3. `drop_Y_mem_only`（原效应，记录幅度）；
  4. `shuffled_query_same_M`（注入前与钩子内均按 `main_Y` 实际 `effective_delta_norm` 等强配平，近零绝不放大）；
  5. `keyfree_mean_same_M`（`main_Y` 实际写入各段更新前 `h_res` 的等权均值，不取 `mean(M)`；同上等强配平）；
  6. `zero_injection`（同 `N`、同解码种子、无钩子注入）。

## 中止线、偏差与双配盲包
- 若某场景 `||M_main - M_swap||_F <= 1e-9` 且 `||M_main - M_drop||_F <= 1e-9`，或 `||v_main|| <= 1e-6`，则跳过该场景 6 支后文生成并显式保留在 8 场景分母中。
- 匿名包（`blind_pair_pack_11r2.jsonl`）按同一后文分别搭配 `Y` 与 `Y'` 生成两份（每份独立 `secrets` 随机 ID，全局洗牌，8×6×2 = 96 行），仅含 `blind_id, scene_X, first_segment, unrelated_U, novel_obs_N, followup_text`，绝不含条件、状态或映射；隔离映射单独私有存放。
- 本批仅定位链路断点（写入留痕 / 离线键可读 / 当下查询对齐 / 新观察首词分布 / 自由续写语义），不以单批阴性否定整体路线。新材料用完后不再充作未来留出集。
