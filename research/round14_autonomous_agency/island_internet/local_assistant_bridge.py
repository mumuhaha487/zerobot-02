"""Local isolated read-only assistant bridge for offline diagnostics (Windows/loopback only).

Strict safety & research boundaries:
- Zero external internet requests, zero SSH, zero model/strong-model calls, zero auto-forwarding.
- Strictly reads local archived public snapshots (`web_snapshots` inside `internet.sqlite3`)
  or an explicit local loopback (`127.0.0.1` / `localhost`) read-only endpoint when configured.
- Distinguishes explicit deterministic failures (`status="failed"`) from ambiguous crashes/timeouts
  (`status="outcome_unknown"`) so callers NEVER blindly re-dispatch an uncertain request.
- Manual diagnostic traffic stays strictly labeled `research_team_manual_relay` (`not_consumed_by_9b=1`)
  and NEVER enters natural subject memory or claims autonomous 9B delegation.
"""
from __future__ import annotations

import json
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from internet_store import InternetStore

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _is_loopback_http_url(url: str) -> bool:
    sp = urllib.parse.urlsplit(str(url or "").strip())
    if sp.scheme.lower() != "http":
        return False
    host = (sp.hostname or "").lower().rstrip(".")
    return host in LOOPBACK_HOSTS


class LocalIsolatedReadonlyBridge:
    """Mountable local read-only helper executor attached to CLI/runtime entrypoints."""

    executor_name = "local_isolated_readonly_bridge_v1"

    def __init__(self, store: InternetStore, *, loopback_timeout_sec: float = 5.0) -> None:
        self.store = store
        self.loopback_timeout_sec = float(loopback_timeout_sec)

    def __call__(self, req: dict[str, Any]) -> dict[str, Any]:
        """Execute ONE read-only local request (archive snapshot search or 127.0.0.1 HTTP GET)."""
        started_utc = _utc_now()
        raw_params = req.get("action_params_json") or "{}"
        if isinstance(raw_params, dict):
            params = raw_params
        else:
            try:
                params = json.loads(str(raw_params))
                if not isinstance(params, dict):
                    params = {}
            except Exception:
                params = {}

        mode = str(params.get("bridge_mode") or "offline_snapshot_search").strip()
        verbatim = str(req.get("verbatim_text") or "").strip()
        query = str(params.get("query") or verbatim).strip()
        target_url = str(params.get("url") or "").strip()

        raw_roundtrip: dict[str, Any] = {
            "started_utc": started_utc,
            "bridge_mode": mode,
            "request_id": str(req.get("request_id") or ""),
            "origin": str(req.get("origin") or ""),
            "query": query,
            "target_url": target_url,
        }

        if mode == "loopback_http_get":
            if not target_url or not _is_loopback_http_url(target_url):
                err = f"loopback_only_rejected:{target_url or 'empty_url'}"
                raw_roundtrip.update({"finished_utc": _utc_now(), "error": err, "outcome_kind": "failed"})
                return {
                    "status": "failed",
                    "executor": self.executor_name,
                    "sources": [],
                    "verbatim_quotes": [],
                    "findings_text": "",
                    "incomplete_items": ["未发起外部请求（仅允许本机回环只读地址）"],
                    "uncertainties": ["未联网"],
                    "error": err,
                    "raw_roundtrip": raw_roundtrip,
                }
            try:
                with urllib.request.urlopen(target_url, timeout=self.loopback_timeout_sec) as resp:
                    body = resp.read(256 * 1024).decode("utf-8", errors="replace")
                    code = int(resp.status)
                raw_roundtrip.update({"finished_utc": _utc_now(), "http_status": code, "response_chars": len(body), "outcome_kind": "ok"})
                return {
                    "status": "ok",
                    "executor": self.executor_name,
                    "sources": [{"url": target_url, "http_status": code, "mode": "loopback_readonly"}],
                    "verbatim_quotes": [body[:400]],
                    "findings_text": f"本地回环只读核对（HTTP {code}）：\n{body[:1200]}",
                    "incomplete_items": (["响应超过 1200 字，仅摘录开头"] if len(body) > 1200 else []),
                    "uncertainties": ["仅本机回环只读快照，非外部实时网络"],
                    "error": "",
                    "raw_roundtrip": raw_roundtrip,
                }
            except urllib.error.HTTPError as exc:
                err = f"loopback_http_error:{int(exc.code)}"
                raw_roundtrip.update({"finished_utc": _utc_now(), "http_status": int(exc.code), "error": err, "outcome_kind": "failed"})
                return {
                    "status": "failed",
                    "executor": self.executor_name,
                    "sources": [{"url": target_url, "http_status": int(exc.code), "mode": "loopback_readonly"}],
                    "verbatim_quotes": [],
                    "findings_text": "",
                    "incomplete_items": [f"未能读取目标（HTTP {int(exc.code)}）"],
                    "uncertainties": ["未自动重试"],
                    "error": err,
                    "raw_roundtrip": raw_roundtrip,
                }
            except (TimeoutError, ConnectionError, OSError) as exc:
                err = f"loopback_transport_uncertain:{type(exc).__name__}: {exc}"
                raw_roundtrip.update({"finished_utc": _utc_now(), "error": err, "outcome_kind": "outcome_unknown"})
                return {
                    "status": "outcome_unknown",
                    "executor": self.executor_name,
                    "sources": [{"url": target_url, "mode": "loopback_readonly"}],
                    "verbatim_quotes": [],
                    "findings_text": "",
                    "incomplete_items": ["传输异常，结果未知，未盲重派"],
                    "uncertainties": [err],
                    "error": err,
                    "raw_roundtrip": raw_roundtrip,
                }

        # Default: read-only local archived public snapshots inside `internet.sqlite3`
        if not query:
            err = "empty_query"
            raw_roundtrip.update({"finished_utc": _utc_now(), "error": err, "outcome_kind": "failed"})
            return {
                "status": "failed",
                "executor": self.executor_name,
                "sources": [],
                "verbatim_quotes": [],
                "findings_text": "",
                "incomplete_items": ["查询词为空"],
                "uncertainties": [],
                "error": err,
                "raw_roundtrip": raw_roundtrip,
            }
        hits = self.store.search_offline_cache(query, limit=5)
        raw_roundtrip.update({"finished_utc": _utc_now(), "hit_count": len(hits), "outcome_kind": "ok"})
        if not hits:
            return {
                "status": "ok",
                "executor": self.executor_name,
                "sources": [],
                "verbatim_quotes": [],
                "findings_text": f"在本地已保存公开快照中检索「{query}」，未找到匹配条目。",
                "incomplete_items": ["未访问外部互联网或实时站点"],
                "uncertainties": ["仅覆盖本机既有快照，未核查更新页面"],
                "error": "",
                "raw_roundtrip": raw_roundtrip,
            }
        lines = [f"在本地已保存公开快照中检索「{query}」，命中 {len(hits)} 条："]
        sources = []
        quotes = []
        for h in hits:
            lines.append(f"- 《{h['title']}》（{h['final_url']}｜抓取={h['fetched_utc']}）：{h['excerpt'][:200]}")
            sources.append({"snapshot_id": int(h["snapshot_id"]), "url": h["final_url"], "raw_sha256": h["raw_sha256"], "mode": "local_archive_readonly"})
            quotes.append(str(h["excerpt"][:200]))
        return {
            "status": "ok",
            "executor": self.executor_name,
            "sources": sources,
            "verbatim_quotes": quotes,
            "findings_text": "\n".join(lines),
            "incomplete_items": ["未访问外部实时站点；仅摘录每条前 200 字"],
            "uncertainties": ["离线本地快照可能滞后于线上最新页面"],
            "error": "",
            "raw_roundtrip": raw_roundtrip,
        }
