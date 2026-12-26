# island_internet 限制与边界审计

本目录搭建的是**只读公开互联网环境**与**本地隔离观察台**。依据全局底座与正式入口硬约束（见 [../MODEL_POLICY_YI9B_ONLY.md](../MODEL_POLICY_YI9B_ONLY.md)），活动入口**仅允许 `formal_yi9b`（`01-ai/Yi-1.5-9B` Base 修订 `80d5471b1eae28beae33e06eadbd4b48e74d4ce1` + NF4 双量化 + 经核验 `v18` LoRA + 外部可信 SHA-256 清单）**；裸底座与小模型替代入口均已废止。

| 边界 | 当前实现位置 | 触发条件 | 实际影响 | 替代与诚实披露 |
| --- | --- | --- | --- | --- |
| 正式 Yi-9B + NF4 + v18 硬门禁 | `../yi9b_guard.py`、`model_bridge.py`、`release_gate_r6.py`、`cli.py`、`run_web14_yi9b.py` | 非 Yi、Qwen/0.5B、Chat、裸底座 `yi9b_base`、缺失修订/分词器/假分片、缺失 NF4 双量化、缺失 `v18` 或自证清单 | 加载 `torch` 与任何权重前或加载后实测对象校验直接抛 `DisallowedBackboneError` 阻断 | 无自动回退；历史 `0.5B` 与裸底座运行仅作只读审计保留，不作当前依据 |
| 缺证闭锁预检门禁 | `release_gate_r6.py:evaluate_release_manifest`、`verify_release_from_runtime_paths`、`stage_pre_publish_bundle` | 缺任一必填段/字段、双缺/空种子、缺 NF4、隐藏停词/静默左裁剪、虚假 `consumed_by_subject`、活跃需求连续失败或无原因报错 | `cli.py pre-publish` 返回退出码 `3` 且不向暂存目录写入任何发布包 | `target_mode=research_closeout` 允许零正例诚实结案，但明确标 `real_machine_release_allowed=False` |
| 停止原因诚实分级 | `release_gate_r6.py:classify_stop_cause`、`server.py:/api/outputs`、`../isolated_life_v1/cli.py` | 缺少词元级 EOS 证据的裸 `stop`、长度截断、停止词命中、预览截断 | 裸 `stop` 一律标为 `stop_unverified`（停止原因未核）；绝不冒充原生结束符 | 原文保留不篡改，仅在展示层标注原因与预览截断 |
| 禁止隐藏停词与静默左裁剪 | `release_gate_r6.py:scan_active_code_for_hidden_guards`、`model_bridge.py` | 活动代码出现额外字符串停止词表或 `input_ids[:, -...]` 裁剪 | 启动预检与 `pre-publish` 均阻断 | 仅允许原生 EOS 词元 ID；超长输入走显式滚动分块并记录已滑出范围 |
| 只读公网白名单与 SSRF 防护 | `web_fetcher.py:validate_public_url`、`PublicWebFetcher.fetch` | 非 HTTPS、非 443、带凭据 URL、IP 字面量、非公网解析地址、越界重定向、超 2 MiB、非文本/XML | 拒绝请求 | 仅允许已核实 4 个公开源域名；`zh.wikipedia.org` 与 `V2EX` 前期超时，不围攻、不绕限制 |
| 无账号/无脚本/遵守 robots.txt | `web_fetcher.py:_get_robots`、`parse_html_page` | 路径被 `robots.txt` 禁止，或页面依赖 JS 渲染 | 拒绝抓取；仅解析静态 HTML，不执行 JS、不带 Cookie/登录态 | 日志中记录 `Content-Signal`；反转载水印字样原样保留，不做绕过 |
| 搜索边界 | `runtime.py:search_public`、`internet_store.py:search_offline_cache` | 站内公开 HTML 搜索不可用、超时或被拒 | 自动退回本地历史快照检索 | 显式标注 `search_mode=offline_cache_fallback`，绝不冒充实时全网检索 |
| 私下文字与助手隔离 | `runtime.py:_record_and_optionally_perceive`、`internet_store.py:submit_explicit_request` | 模型自然生成任何文本 | 一律保持 `visibility=private_only`，**不会**扫描或自动转交给助手 | 仅独立带外 `submit_explicit_request` 接收显式自然语言请求 |
| 控制信号与技术暂停恢复 | `cli.py`、`run_web14_yi9b.py`、`runtime.py:resume_pending_generation` | 存在 `pause_requested=1` 或 `stop_requested=1` | 启动绝不清空控制信号且零推理阻断；技术暂停恢复不重抽机会门、不插新页 | 仅用户显式恢复才解除暂停 |
| 观察台安全与健康告警 | `server.py:create_server`、`GET /api/health` | 非回环绑定、非法 Host、缺失 CSRF 令牌，或数据库存在未解释/连续失败 | 拒绝启动或返回 HTTP 403；`/api/health` 直接从真实 SQLite 计算告警 | 仅监听 `127.0.0.1`，所有网页与模型文字用 `textContent` 渲染并附 CSP |
| 版权与公开仓库边界 | 私有运行目录分离 | 保存原文快照或私下输出 | 仅落盘私有运行目录 | Git 源码不含完整抓取语料、私有路径、任务号或凭据 |

## 尚未实现/未验证项
- 本机当前缺乏已核验 `v18` LoRA 权重、外部可信 SHA-256 清单与本地 `Yi-1.5-9B` Base 分片，因此 `FormalYi9BInternetAdapter` 目前仅完成接口接线与离线负例/夹具验证，**尚未在真实 9B+NF4+v18 权重上完成实机跑通**。
- 未接入免登录之外的任何互动写入（如发评论、点赞、发帖、联系站长）。
- 历史远程服务端清洗源码未同期归档，仅确认本地代码具备等价剥离逻辑，历史线上实际部署源码仍标记待核。
- 若未出现模型经独立带外通道发出的真实请求，必须如实报告“0 次真实自主委派”。
