# island_internet

面向持续生活体验的**只读公开互联网环境**与**本地隔离观察台**。

> **全局底座与正式入口硬约束**：ZeroBot-02 活动入口仅允许 `formal_yi9b`（`01-ai/Yi-1.5-9B` Base 修订 `80d5471b1eae28beae33e06eadbd4b48e74d4ce1` + **NF4 双量化** + 经核验 **`v18` LoRA** + 外部可信 SHA-256 清单，`is_formal=true`）。**已废止裸底座替代入口，禁止启动或回退至 `yi9b_base`、`Qwen2.5-0.5B`、其他小模型或 Chat 模型**。详见 [../MODEL_POLICY_YI9B_ONLY.md](../MODEL_POLICY_YI9B_ONLY.md) 与 [LIMITS_AUDIT.md](LIMITS_AUDIT.md)。

## 公开源范围
已接入 4 个公开只读 RSS/网页源（不登录、无 Cookie、无 POST、不执行 JS、遵守 `robots.txt`）：
- 中国新闻网滚动新闻：`https://www.chinanews.com.cn/rss/scroll-news.xml`
- 机核网 GCORES：`https://www.gcores.com/rss`
- 唐霜博客文章：`https://www.tangshuang.net/feed`
- 唐霜博客评论：`https://www.tangshuang.net/comments/feed`

已记录但当前不重试的源：`zh.wikipedia.org`、`V2EX`（前期探测超时，不围攻、不绕限制）。

## 数据分层与停止原因诚实记录
- `web_snapshots`：不可变原始网页/RSS 快照（SHA-256、robots 判定、`Content-Signal`、链接、分页、评论与回访差分）。
- `experience_events`：每次真实阅读/偶遇/翻页/回访/检索经历（仅实际感知成功且 `tokens>0` 才置 `consumed_by_subject=1`；随机偶遇保留全量未选候选）。
- `model_outputs`：个体私下原文（`visibility=private_only`），续写段仅记增量切片并标 `|resumed_from_<N>`。`context_scope_json` 分列 `all_perceived_exp_ids`、`effective_active_ctx_exp_ids` 与 `evicted_exp_ids`，并区分 `eos_token_id_verified` 与 `stop_cause`：缺乏词元级 EOS 证据的裸 `stop` 一律标为 **`stop_unverified`（停止原因未核）**，绝不冒充原生结束符。
- `explicit_requests` / `assistant_receipts` / `diagnostic_inbox`：独立带外自然语言请求通道与回执；人工测试回执单独落在 `team_diagnostic_isolated`（`not_consumed_by_9b=1`），含 `derived_notes` 在内全部幂等只落一次。
- `works` / `work_revisions`：独立作品草稿、版本历史与可追溯撤销。

## 门禁与常用命令
1. 离线安全、Yi-9B+NF4+v18 硬门禁、缺证拦截与隔离单元测试（`no_model_engineering_test`）：
```bash
python -B -X utf8 -m unittest discover -s research/round14_autonomous_agency/island_internet/tests -v
```
2. 启动本地只读观察台（仅监听 `127.0.0.1:18722`；新增 `GET /api/health` 实时健康告警及 `/api/outputs` 诚实停止原因展示）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_internet/cli.py serve --home <DATA_DIR> --host 127.0.0.1 --port 18722
```
3. 暂停 / 恢复 / 停止 / 查看状态（启动绝不自动清空用户暂停/停止信号）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_internet/cli.py status --home <DATA_DIR>
python -B -u -X utf8 research/round14_autonomous_agency/island_internet/cli.py pause --home <DATA_DIR>
python -B -u -X utf8 research/round14_autonomous_agency/island_internet/cli.py resume --home <DATA_DIR>
python -B -u -X utf8 research/round14_autonomous_agency/island_internet/cli.py stop --home <DATA_DIR>
```
4. 正式 `Yi-1.5-9B + NF4 + v18` 入口（默认 `--backend formal_yi9b`，加载前强制执行 `run_startup_preflight_gate`，缺任一资产直接阻断；**当前主机尚无已核验 `v18` 权重与可信清单，尚未实机跑通**）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_internet/cli.py run-live --home <FRESH_FORMAL_DIR> --backend formal_yi9b --model-path <YI9B_BASE_DIR> --adapter-path <V18_ADAPTER_DIR> --trusted-manifest <EXTERNAL_MANIFEST_JSON> --device cuda:0
python -B -u -X utf8 research/round14_autonomous_agency/island_internet/run_web14_yi9b.py phase1 --backend formal_yi9b --model-dir <YI9B_BASE_DIR> --adapter-dir <V18_ADAPTER_DIR> --trusted-manifest <EXTERNAL_MANIFEST_JSON> --payload-dir <PURE_PUBLIC_WEB_DIR> --out-dir <FRESH_OUT_DIR>
```
5. 临时预发布门禁检查（基于磁盘真实数据库、源码扫描与资产核验；任何单点关键缺陷均非零退出且不写入输出目录。`--target-mode research_closeout` 允许零正例研究结案，但永不替代实机 `release`）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_internet/cli.py pre-publish --home <DATA_DIR> --out <TEMP_STAGE_DIR> --target-mode release --model-path <YI9B_BASE_DIR> --adapter-path <V18_ADAPTER_DIR> --trusted-manifest <EXTERNAL_MANIFEST_JSON>
```
6. 导入隔离人工核对回执（全链路含 `derived_notes` 幂等只落一次，不进入模型）：
```bash
python -B -u -X utf8 research/round14_autonomous_agency/island_internet/cli.py import-relay --home <DATA_DIR> --receipt <RECEIPT_JSON>
```
