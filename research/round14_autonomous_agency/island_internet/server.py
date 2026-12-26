"""Loopback-only (127.0.0.1) Chinese observer UI and control server for island_internet.

Security:
- Strictly binds to 127.0.0.1 (refuses non-loopback hosts).
- Validates Host header and per-process CSRF token on every mutating POST route.
- Zero external CDN assets, zero cookies/auth leaks, renders all untrusted web/model text via textContent.
- Manual browsing lane is strictly isolated from subject memory.
"""
from __future__ import annotations

import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
from typing import Any
import urllib.parse

from internet_store import IdempotencyConflictError, RevisionConflictError
from release_gate_r6 import STOP_CAUSE_LABELS_ZH, classify_stop_cause, compute_health_from_home
from runtime import INDEPENDENT_REQUEST_CHANNEL_SPEC, MISSING_HOP_BASE9B_NOTE, IslandInternetRuntime

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})


def _render_index_html(csrf_token: str) -> str:
    esc_tok = html.escape(csrf_token, quote=True)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>岛与公开互联网｜本地观察台（非正式开发）</title>
<style>
  :root {{
    --bg: #f6f7f9; --card: #ffffff; --line: #dde2e8; --text: #1c2430;
    --muted: #5a6575; --accent: #1d5b79; --warn: #9b4b12; --ok: #1f6b45;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); }}
  header {{ background: var(--card); border-bottom: 1px solid var(--line); padding: 14px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }}
  .title {{ font-size: 17px; font-weight: 600; }}
  .badge {{ font-size: 12px; padding: 3px 8px; border-radius: 999px; background: #eef3f7; color: var(--accent); border: 1px solid #c9dce6; }}
  .badge.warn {{ background: #fdf1e6; color: var(--warn); border-color: #f0cfa9; }}
  .badge.ok {{ background: #e8f5ee; color: var(--ok); border-color: #b7ddc7; }}
  button {{ border: 1px solid var(--line); background: var(--card); padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 13px; }}
  button:hover {{ background: #f0f4f8; }}
  button.primary {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  nav {{ display: flex; gap: 6px; padding: 10px 20px 0; flex-wrap: wrap; }}
  nav button.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  main {{ padding: 16px 20px 40px; max-width: 1180px; margin: 0 auto; }}
  .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; margin-bottom: 12px; }}
  .row {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  .muted {{ color: var(--muted); font-size: 12px; }}
  pre {{ white-space: pre-wrap; word-break: break-word; background: #f3f5f8; padding: 10px; border-radius: 6px; font-size: 13px; margin: 8px 0 0; }}
  input, textarea {{ border: 1px solid var(--line); border-radius: 6px; padding: 7px 9px; font-size: 13px; width: 100%; }}
  .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }}
  .kpi {{ font-size: 22px; font-weight: 600; }}
  .tab {{ display: none; }}
  .tab.active {{ display: block; }}
</style>
</head>
<body>
<header>
  <div class="row">
    <span class="title">岛与公开互联网｜本地观察台</span>
    <span id="statusBadge" class="badge">加载中</span>
    <span id="healthBadge" class="badge">健康核查中</span>
    <span id="formalBadge" class="badge warn">正式路径待资产</span>
  </div>
  <div class="row">
    <button onclick="ctl('pause')">暂停</button>
    <button onclick="ctl('resume')">恢复暂停</button>
    <button onclick="ctl('stop')">停止</button>
    <button onclick="ctl('clear-stop')">解除停止</button>
    <button class="primary" onclick="refreshAll()">刷新</button>
  </div>
</header>
<nav>
  <button class="active" data-tab="overview" onclick="showTab('overview', this)">总览</button>
  <button data-tab="experiences" onclick="showTab('experiences', this)">经历流</button>
  <button data-tab="outputs" onclick="showTab('outputs', this)">私下输出</button>
  <button data-tab="requests" onclick="showTab('requests', this)">请求与回执</button>
  <button data-tab="search" onclick="showTab('search', this)">检索与追溯</button>
  <button data-tab="works" onclick="showTab('works', this)">独立作品</button>
  <button data-tab="manual" onclick="showTab('manual', this)">手动隔离浏览</button>
</nav>
<main>
  <div id="notice" class="muted" style="margin-bottom:8px;"></div>
  <section id="tab-overview" class="tab active">
    <div class="card">
      <div class="grid2" id="kpiGrid"></div>
      <p class="muted" id="channelSpec" style="margin-top:10px;"></p>
    </div>
    <div class="card"><strong>公开数据源状态</strong><div id="sourcesList" style="margin-top:8px;"></div></div>
  </section>
  <section id="tab-experiences" class="tab"><div id="expList"></div></section>
  <section id="tab-outputs" class="tab">
    <div class="card muted">此处仅展示个体生成的私下原文（visibility=private_only），程序绝不扫描或自动转交给助手。</div>
    <div id="outList"></div>
  </section>
  <section id="tab-requests" class="tab">
    <div class="card muted">显式带外请求队列与助手回执。人工通路测试单独标在隔离诊断收件箱（not_consumed_by_9b=1），不进入个体记忆或打分。</div>
    <div id="reqList"></div>
  </section>
  <section id="tab-search" class="tab">
    <div class="card">
      <div class="row">
        <input id="searchQ" placeholder="输入关键词（检索历史本地快照，明确标为离线缓存回退）" style="flex:1;" />
        <button class="primary" onclick="runSearch()">离线快照检索</button>
      </div>
      <div id="searchRes" style="margin-top:10px;"></div>
    </div>
    <div class="card"><strong>派生记录（严格区分出处）</strong><div id="notesList" style="margin-top:8px;"></div></div>
  </section>
  <section id="tab-works" class="tab">
    <div class="card">
      <strong>新建独立草稿（操作员泳道）</strong>
      <div style="margin-top:8px; display:flex; flex-direction:column; gap:6px;">
        <input id="workTitle" placeholder="标题" />
        <textarea id="workBody" rows="3" placeholder="内容"></textarea>
        <div><button class="primary" onclick="createWork()">保存新草稿</button></div>
      </div>
    </div>
    <div id="worksList"></div>
  </section>
  <section id="tab-manual" class="tab">
    <div class="card">
      <strong>独立手动只读浏览（不进入个体记忆）</strong>
      <div class="row" style="margin-top:8px;">
        <input id="manualUrl" placeholder="仅限允许的公开 HTTPS 网址，如 https://www.tangshuang.net/9557" style="flex:1;" />
        <button class="primary" onclick="manualBrowse()">只读打开</button>
      </div>
      <div id="manualOut" style="margin-top:10px;"></div>
    </div>
  </section>
</main>
<script>
const CSRF = "{esc_tok}";
function el(tag, cls, txt) {{
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (txt !== undefined && txt !== null) n.textContent = String(txt);
  return n;
}}
function clear(node) {{ while (node.firstChild) node.removeChild(node.firstChild); }}
function showTab(name, btn) {{
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}}
async function postJson(path, body) {{
  const r = await fetch(path, {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json', 'X-Island-Token': CSRF }},
    body: JSON.stringify(body || {{}})
  }});
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || ('HTTP ' + r.status));
  return data;
}}
async function ctl(action) {{
  try {{
    const d = await postJson('/api/control/' + action, {{}});
    document.getElementById('notice').textContent = '已执行操作：' + action + '，当前状态：' + d.status;
    await refreshAll();
  }} catch (e) {{
    document.getElementById('notice').textContent = '操作失败：' + e.message;
  }}
}}
async function runSearch() {{
  const q = document.getElementById('searchQ').value.trim();
  const r = await fetch('/api/search?q=' + encodeURIComponent(q));
  const d = await r.json();
  const box = document.getElementById('searchRes');
  clear(box);
  box.appendChild(el('div', 'muted', '检索模式：' + d.search_mode + '，命中 ' + d.hits.length + ' 条'));
  d.hits.forEach(h => {{
    const c = el('div', 'card');
    c.appendChild(el('strong', '', h.title));
    c.appendChild(el('div', 'muted', h.final_url + ' | ' + h.fetched_utc));
    c.appendChild(el('pre', '', h.excerpt));
    box.appendChild(c);
  }});
}}
async function createWork() {{
  const title = document.getElementById('workTitle').value.trim();
  const body = document.getElementById('workBody').value;
  if (!title) return;
  try {{
    await postJson('/api/works/create', {{ title, body }});
    document.getElementById('workTitle').value = '';
    document.getElementById('workBody').value = '';
    await refreshAll();
  }} catch (e) {{
    document.getElementById('notice').textContent = '保存失败：' + e.message;
  }}
}}
async function undoWork(workId, targetRev) {{
  await postJson('/api/works/undo', {{ work_id: workId, target_rev: targetRev }});
  await refreshAll();
}}
async function manualBrowse() {{
  const url = document.getElementById('manualUrl').value.trim();
  const box = document.getElementById('manualOut');
  clear(box);
  try {{
    const d = await postJson('/api/manual/browse', {{ url }});
    box.appendChild(el('strong', '', d.title + '（泳道：' + d.lane + '，变化：' + d.change_status + '）'));
    box.appendChild(el('div', 'muted', d.diff_summary));
    box.appendChild(el('pre', '', d.viewport.visible_text));
  }} catch (e) {{
    box.appendChild(el('div', 'badge warn', '拒绝或失败：' + e.message));
  }}
}}
async function refreshAll() {{
  const d = await (await fetch('/api/overview')).json();
  const h = await (await fetch('/api/health')).json();
  document.getElementById('statusBadge').textContent = '状态：' + (d.state.status || 'unknown');
  const hb = document.getElementById('healthBadge');
  const prog = h.inference_progress_status || 'unknown';
  const hasPending = Boolean(h.in_flight_incomplete || h.pending_dispatch_only || d.state.status === 'paused_with_pending_work');
  const healthLabel = h.alarm ? ('告警:' + (h.reasons || []).join(',')) : (h.technical_pause_deferred ? ('暂缓验收:' + prog) : (hasPending ? ('待办未完:' + prog) : '无告警'));
  hb.textContent = '台在线:' + (h.observer_ui_online ? '是' : '否') + '｜推理:' + prog + '｜' + healthLabel;
  hb.className = 'badge ' + (h.alarm ? 'warn' : ((h.technical_pause_deferred || hasPending) ? '' : 'ok'));
  document.getElementById('formalBadge').textContent = (d.state.is_formal === '1' ? '正式' : '非正式历史/待核') + '｜' + (d.state.backend_kind || 'none');
  document.getElementById('channelSpec').textContent = '独立请求通道说明：' + d.channel_spec;
  const kpi = document.getElementById('kpiGrid'); clear(kpi);
  const acct = d.accounting || h.accounting || {{}};
  const labels = [
    ['web_snapshots', '原始网页快照', d.counts.web_snapshots ?? 0],
    ['experience_events', '真实经历条数', d.counts.experience_events ?? 0],
    ['complete_text_perceived', '全文已感知', d.counts.complete_text_perceived ?? 0],
    ['partial_fragment_perceived', '片段已感知', d.counts.partial_fragment_perceived ?? 0],
    ['perception_attempts', '感知尝试', acct.perception_attempts ?? 0],
    ['generation_attempts', '生成尝试', acct.generation_attempts ?? 0],
    ['content_produced_gen_seqs', '已产生内容轮次', acct.content_produced_gen_seqs ?? 0],
    ['native_eos_zero_tokens', '自然零词元EOS', acct.native_eos_zero_tokens ?? 0],
    ['paused_zero_token_segments', '暂停零词元分片', acct.paused_zero_token_segments ?? 0],
    ['paused_pending_perception', '待续感知/分段', acct.paused_pending_perception ?? 0],
    ['retracted_partial_preserved', '部分撤回保前缀', acct.retracted_partial_preserved ?? 0],
    ['no_demand_quiet_decisions', '无需求静默', acct.no_demand_quiet_decisions ?? 0],
    ['model_outputs', '私下输出分片', d.counts.model_outputs ?? 0],
    ['explicit_requests', '显式请求', d.counts.explicit_requests ?? 0],
    ['diagnostic_inbox', '隔离诊断收件', d.counts.diagnostic_inbox ?? 0],
    ['works', '独立作品', d.counts.works ?? 0]
  ];
  labels.forEach(([k, lb, val]) => {{
    const w = el('div'); w.appendChild(el('div', 'muted', lb)); w.appendChild(el('div', 'kpi', val)); kpi.appendChild(w);
  }});
  const sl = document.getElementById('sourcesList'); clear(sl);
  d.sources.forEach(s => {{
    const row = el('div', 'muted', s.name + '｜' + s.status + '｜' + s.url + (s.last_error ? '｜错误：' + s.last_error : ''));
    row.style.marginBottom = '4px'; sl.appendChild(row);
  }});
  const exp = await (await fetch('/api/experiences')).json();
  const elBox = document.getElementById('expList'); clear(elBox);
  exp.items.forEach(it => {{
    const c = el('div', 'card');
    const rsMap = {{ complete_text_perceived: '全文已感知', partial_fragment_perceived: '片段已感知', partial_perceived_remainder_retracted: '部分已感知·余段已撤回', pending_continuation: '待续读', fragment_not_perceived: '未感知', retracted: '已撤回' }};
    const rsLabel = rsMap[it.reading_status] || (it.consumed_by_subject ? '已感知(旧)' : '未感知');
    const pStart = (it.presented_start_char !== undefined && it.presented_start_char !== null) ? it.presented_start_char : it.scroll_offset;
    const pEnd = (it.presented_end_char !== undefined && it.presented_end_char !== null && it.presented_end_char > pStart) ? it.presented_end_char : (it.scroll_offset + it.viewport_chars);
    c.appendChild(el('strong', '', '#' + it.exp_id + ' [' + it.lane + ' / ' + it.action_kind + '] ' + it.title));
    c.appendChild(el('div', 'muted', '呈现=' + (it.presented_utc || it.utc) + ' | 抓取=' + (it.snapshot_fetched_utc || '未记') + ' | 取材=' + (it.acquisition_kind || '未标') + ' | 来源=' + (it.presentation_origin || '未标')));
    c.appendChild(el('div', 'muted', it.url + ' | 区间 ' + pStart + '..' + pEnd + '/' + it.total_chars + ' | 状态:' + rsLabel + (it.preserved_consumed_tokens ? ('(保留' + it.preserved_consumed_tokens + 'tok)') : '') + ' | 游标:' + (it.next_cursor_char ?? '无') + ' | 未见:' + (it.unseen_intervals_json || '[]') + ' | 变化:' + it.change_status + (it.search_mode ? ' | 检索:' + it.search_mode : '')));
    if (it.unselected_count > 0) c.appendChild(el('div', 'muted', '本次未选候选数（部分记录）：' + it.unselected_count));
    c.appendChild(el('pre', '', it.visible_text));
    elBox.appendChild(c);
  }});
  const out = await (await fetch('/api/outputs')).json();
  const ol = document.getElementById('outList'); clear(ol);
  out.items.forEach(it => {{
    const c = el('div', 'card');
    c.appendChild(el('strong', '', 'gen#' + it.gen_seq + '｜' + it.decision_source + '｜停止=' + (it.stop_cause_label || it.stop_cause || it.finish_reason) + '(' + it.finish_reason + ')｜' + it.tokens_count + ' tok｜' + it.visibility));
    const sc = it.context_scope || {{}};
    const effIds = (sc.effective_active_ctx_exp_ids || []).join(',') || '无';
    const evIds = (sc.evicted_exp_ids || []).join(',') || '无';
    c.appendChild(el('div', 'muted', it.utc + ' | ' + it.model_kind + ' | 活跃窗口经历:[' + effIds + '] | 已滑出:[' + evIds + ']'));
    const displayTxt = (it.full_decoded_exact !== undefined && it.full_decoded_exact !== null && it.full_decoded_exact !== '') ? it.full_decoded_exact : it.raw_text;
    c.appendChild(el('pre', '', displayTxt));
    if (it.partial_decode_utf8_split_detected) {{
      c.appendChild(el('div', 'muted', '跨字节分片：以上为完整累积解码；本片原始碎片：' + it.raw_text));
    }}
    ol.appendChild(c);
  }});
  const req = await (await fetch('/api/requests')).json();
  const rl = document.getElementById('reqList'); clear(rl);
  const buckets = req.status_buckets || {{}};
  const bucketDefs = [
    ['private_only', '私下未派（保密，不外发、不展示正文）'],
    ['held_or_blocked', '已搁置/阻断（未执行）'],
    ['outcome_unknown', '结果未知（未盲重派）'],
    ['dispatched_or_in_flight', '已派发/在途（待执行或待送达）'],
    ['delivered_to_subject', '已送达个体（已真实消费）'],
    ['team_diagnostic_isolated', '隔离诊断收件（未进入9B）']
  ];
  if (req.missing_hop) {{
    rl.appendChild(el('div', 'muted', '当前缺口：' + req.missing_hop));
  }}
  bucketDefs.forEach(([bk, label]) => {{
    const arr = buckets[bk] || [];
    const sec = el('div', 'card');
    sec.appendChild(el('strong', '', label + '（' + arr.length + '）'));
    arr.forEach(it => {{
      const row = el('div', 'muted', (it.request_id || '') + ' | 状态=' + (it.status || it.target_lane || '') + (it.action_kind ? (' | 动作=' + it.action_kind) : '') + (it.hold_reason ? (' | 原因=' + it.hold_reason) : '') + (it.not_consumed_by_9b !== undefined ? (' | 未入9B=' + it.not_consumed_by_9b) : ''));
      row.style.marginTop = '4px';
      sec.appendChild(row);
    }});
    rl.appendChild(sec);
  }});
  const notes = await (await fetch('/api/notes')).json();
  const nl = document.getElementById('notesList'); clear(nl);
  notes.items.forEach(n => {{
    const c = el('div', 'card');
    c.appendChild(el('strong', '', '[' + n.provenance_kind + '] ' + n.title));
    c.appendChild(el('div', 'muted', n.created_utc + ' | 引用 ' + n.source_table + '#' + n.source_id));
    c.appendChild(el('pre', '', n.body));
    nl.appendChild(c);
  }});
  const wks = await (await fetch('/api/works')).json();
  const wl = document.getElementById('worksList'); clear(wl);
  wks.items.forEach(w => {{
    const c = el('div', 'card');
    c.appendChild(el('strong', '', w.title + ' (r' + w.current_rev + ', ' + w.author_lane + ')'));
    c.appendChild(el('pre', '', w.latest_body));
    if (w.current_rev > 1) {{
      const btn = el('button', '', '撤销回退至 r1');
      btn.style.marginTop = '8px';
      btn.onclick = () => undoWork(w.work_id, 1);
      c.appendChild(btn);
    }}
    wl.appendChild(c);
  }});
}}
refreshAll();
</script>
</body>
</html>"""


def create_server(runtime: IslandInternetRuntime, *, host: str = "127.0.0.1", port: int = 18721) -> tuple[ThreadingHTTPServer, str]:
    """Create a loopback-only HTTP server. Refuses non-loopback host bindings."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"观察台仅允许绑定回环地址（127.0.0.1 / localhost），拒绝：{host}")
    csrf_token = secrets.token_urlsafe(24)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _check_host(self) -> bool:
            hv = (self.headers.get("Host") or "").split(":", 1)[0].strip().lower()
            return hv in LOOPBACK_HOSTS

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            ln = int(self.headers.get("Content-Length") or "0")
            if ln <= 0 or ln > 128 * 1024:
                return {}
            return json.loads(self.rfile.read(ln).decode("utf-8"))

        def do_GET(self) -> None:
            if not self._check_host():
                self._send_json(403, {"error": "forbidden_host"})
                return
            sp = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(sp.query)
            if sp.path == "/":
                page = _render_index_html(csrf_token).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
                return
            if sp.path == "/api/overview":
                ov = runtime.store.overview()
                ov["channel_spec"] = INDEPENDENT_REQUEST_CHANNEL_SPEC
                ov["accounting"] = compute_health_from_home(runtime.home_dir, process_alive=True).get("accounting")
                self._send_json(200, ov)
                return
            if sp.path == "/api/health":
                self._send_json(200, compute_health_from_home(runtime.home_dir, process_alive=True))
                return
            if sp.path == "/api/experiences":
                rows = runtime.store.query_all(
                    "SELECT * FROM experience_events ORDER BY exp_id DESC LIMIT 50"
                )
                items = []
                for d in rows:
                    try:
                        d["unselected_count"] = len(json.loads(d.get("unselected_candidates_json") or "[]"))
                    except Exception:
                        d["unselected_count"] = 0
                    items.append(d)
                self._send_json(200, {"items": items, "reading_summary": runtime.store.summarize_reading_status()})
                return
            if sp.path == "/api/outputs":
                rows = runtime.store.query_all(
                    "SELECT * FROM model_outputs ORDER BY output_id DESC LIMIT 50"
                )
                items = []
                for d in rows:
                    try:
                        sc = json.loads(d.get("context_scope_json") or "{}")
                        if not isinstance(sc, dict):
                            sc = {}
                    except Exception:
                        sc = {}
                    mtok = sc.get("matched_stop_token_id")
                    mtok_i = int(mtok) if (isinstance(mtok, int) and not isinstance(mtok, bool)) else None
                    ssrc = str(sc.get("stop_source") or "").strip() or None
                    fstop = sc.get("forced_stop") if isinstance(sc.get("forced_stop"), bool) else None
                    snap_ids = sc.get("stop_token_ids_snapshot") if isinstance(sc.get("stop_token_ids_snapshot"), list) else []
                    eos_ok = bool(
                        mtok_i is not None
                        and ssrc == "tokenizer_eos_token_id"
                        and fstop is False
                        and mtok_i in snap_ids
                    )
                    matched_str = sc.get("matched_stop_string")
                    cause = classify_stop_cause(
                        str(d.get("finish_reason") or ""),
                        eos_token_id_matched=eos_ok,
                        matched_stop_token_id=mtok_i,
                        stop_source=ssrc,
                        forced_stop=fstop,
                        matched_stop_string=str(matched_str) if matched_str else None,
                    )
                    d["context_scope"] = sc
                    d["stop_cause"] = cause
                    d["stop_cause_label"] = STOP_CAUSE_LABELS_ZH.get(cause, f"未知原因({cause})")
                    d["matched_stop_token_id"] = mtok_i
                    d["stop_source"] = ssrc
                    d["forced_stop"] = fstop
                    d["preview_truncated"] = bool(sc.get("preview_truncated", False))
                    d["is_complete_native"] = bool(cause == "native_eos" and eos_ok and not d["preview_truncated"])
                    d["delta_raw_text"] = d.get("raw_text", "")
                    d["full_decoded_exact"] = sc.get("full_decoded_exact")
                    d["partial_decode_utf8_split_detected"] = bool(sc.get("partial_decode_utf8_split_detected", False))
                    items.append(d)
                self._send_json(200, {"items": items})
                return
            if sp.path == "/api/requests":
                raw_reqs = runtime.store.query_all("SELECT * FROM explicit_requests ORDER BY created_utc DESC LIMIT 100")
                receipts = runtime.store.query_all("SELECT * FROM assistant_receipts ORDER BY created_utc DESC LIMIT 100")
                inbox = runtime.store.query_all("SELECT * FROM diagnostic_inbox ORDER BY inbox_id DESC LIMIT 100")
                rc_by_req = {str(x["request_id"]): x for x in receipts}
                sanitized_reqs: list[dict[str, Any]] = []
                buckets: dict[str, list[dict[str, Any]]] = {
                    "private_only": [],
                    "held_or_blocked": [],
                    "outcome_unknown": [],
                    "dispatched_or_in_flight": [],
                    "delivered_to_subject": [],
                    "team_diagnostic_isolated": [],
                }
                for qr in raw_reqs:
                    st_q = str(qr.get("status") or "")
                    origin_q = str(qr.get("origin") or "")
                    rc_q = rc_by_req.get(str(qr["request_id"]))
                    # Privacy: NEVER expose `private_only_not_dispatched` verbatim prose in dispatch view!
                    is_priv = (st_q == "private_only_not_dispatched")
                    entry = {
                        "request_id": qr["request_id"],
                        "created_utc": qr["created_utc"],
                        "origin": origin_q,
                        "action_kind": qr.get("action_kind") or "assistant_query",
                        "status": st_q,
                        "hold_reason": qr.get("hold_reason") or "",
                        "consumed_by_subject": int(qr.get("consumed_by_subject") or 0),
                        "receipt_id": (rc_q["receipt_id"] if rc_q else None),
                        "not_consumed_by_9b": (int(rc_q["not_consumed_by_9b"]) if rc_q else None),
                        "verbatim_redacted": is_priv,
                        "verbatim_text": None if is_priv else qr.get("verbatim_text"),
                    }
                    sanitized_reqs.append(entry)
                    if origin_q != "subject_explicit_channel":
                        buckets["team_diagnostic_isolated"].append(entry)
                    elif is_priv:
                        buckets["private_only"].append(entry)
                    elif st_q == "outcome_unknown":
                        buckets["outcome_unknown"].append(entry)
                    elif st_q in ("held_ambiguous_not_executed", "held_no_verified_first_hop", "blocked_unauthorized", "retracted", "retracted_after_dispatch", "cancelled", "rejected", "expired", "held_user_control", "failed"):
                        buckets["held_or_blocked"].append(entry)
                    elif int(qr.get("consumed_by_subject") or 0) == 1 and rc_q is not None and int(rc_q.get("not_consumed_by_9b") or 0) == 0:
                        buckets["delivered_to_subject"].append(entry)
                    else:
                        buckets["dispatched_or_in_flight"].append(entry)
                self._send_json(200, {
                    "requests": sanitized_reqs,
                    "receipts": receipts,
                    "inbox": inbox,
                    "status_buckets": buckets,
                    "missing_hop": MISSING_HOP_BASE9B_NOTE,
                })
                return
            if sp.path == "/api/notes":
                rows = runtime.store.query_all("SELECT * FROM derived_notes ORDER BY note_id DESC LIMIT 50")
                self._send_json(200, {"items": rows})
                return
            if sp.path == "/api/works":
                self._send_json(200, {"items": runtime.store.list_works_with_latest(limit=50)})
                return
            if sp.path == "/api/search":
                q = (qs.get("q") or [""])[0]
                hits = runtime.store.search_offline_cache(q, limit=12)
                self._send_json(200, {"search_mode": "offline_cache_fallback", "hits": hits})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if not self._check_host():
                self._send_json(403, {"error": "forbidden_host"})
                return
            if self.headers.get("X-Island-Token") != csrf_token:
                self._send_json(403, {"error": "invalid_csrf_token"})
                return
            sp = urllib.parse.urlsplit(self.path)
            try:
                body = self._read_json()
                if sp.path == "/api/control/pause":
                    runtime.request_pause()
                    self._send_json(200, {"status": runtime.store.get_state("status"), "pause_requested": runtime.store.get_state("pause_requested", "0"), "stop_requested": runtime.store.get_state("stop_requested", "0")})
                    return
                if sp.path == "/api/control/resume":
                    runtime.clear_pause()
                    self._send_json(200, {"status": runtime.store.get_state("status"), "pause_requested": runtime.store.get_state("pause_requested", "0"), "stop_requested": runtime.store.get_state("stop_requested", "0")})
                    return
                if sp.path == "/api/control/stop":
                    runtime.request_stop()
                    self._send_json(200, {"status": runtime.store.get_state("status"), "pause_requested": runtime.store.get_state("pause_requested", "0"), "stop_requested": runtime.store.get_state("stop_requested", "0")})
                    return
                if sp.path == "/api/control/clear-stop":
                    runtime.clear_stop()
                    self._send_json(200, {"status": runtime.store.get_state("status"), "pause_requested": runtime.store.get_state("pause_requested", "0"), "stop_requested": runtime.store.get_state("stop_requested", "0")})
                    return
                if sp.path == "/api/manual/browse":
                    url = str(body.get("url") or "").strip()
                    res = runtime.browse_url(url, lane="manual_browser_isolated", action_kind="manual_open_url")
                    self._send_json(200, res)
                    return
                if sp.path == "/api/works/create":
                    res = runtime.store.create_work(
                        title=str(body.get("title") or "").strip(),
                        body=str(body.get("body") or ""),
                        author_lane="operator",
                        idempotency_key=body.get("idempotency_key"),
                    )
                    self._send_json(200, res)
                    return
                if sp.path == "/api/works/revise":
                    exp_rev = body.get("expected_rev")
                    res = runtime.store.revise_work(
                        work_id=str(body.get("work_id") or ""),
                        title=str(body.get("title") or ""),
                        body=str(body.get("body") or ""),
                        change_note=str(body.get("change_note") or "修订"),
                        expected_rev=(int(exp_rev) if exp_rev is not None else None),
                        idempotency_key=body.get("idempotency_key"),
                    )
                    self._send_json(200, res)
                    return
                if sp.path == "/api/works/undo":
                    exp_rev = body.get("expected_rev")
                    res = runtime.store.undo_work_to_rev(
                        work_id=str(body.get("work_id") or ""),
                        target_rev=int(body.get("target_rev") or 1),
                        expected_rev=(int(exp_rev) if exp_rev is not None else None),
                        idempotency_key=body.get("idempotency_key"),
                    )
                    self._send_json(200, res)
                    return
                self._send_json(404, {"error": "not_found"})
            except IdempotencyConflictError as exc:
                self._send_json(409, {
                    "error": f"{type(exc).__name__}: {exc}",
                    "conflict_kind": exc.conflict_kind,
                    "existing_ref": exc.existing_ref,
                })
            except RevisionConflictError as exc:
                self._send_json(409, {
                    "error": f"{type(exc).__name__}: {exc}",
                    "conflict_kind": exc.conflict_kind,
                    "expected_rev": exc.expected_rev,
                    "actual_rev": exc.actual_rev,
                })
            except Exception as exc:
                self._send_json(400, {"error": f"{type(exc).__name__}: {exc}"})

    srv = ThreadingHTTPServer((host, int(port)), _Handler)
    return srv, csrf_token
