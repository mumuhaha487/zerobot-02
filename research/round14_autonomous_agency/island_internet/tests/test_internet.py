"""Offline unit, security, provenance, and loopback UI tests for island_internet."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14_ROOT = PKG.parent
for _p in (str(PKG), str(R14_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model_bridge import (
    QwenCudaFreeBackend,
    Yi9BBaseInternetBackend,
    reject_disallowed_backend,
    require_formal_yi9b_assets,
)
from runtime import IslandInternetRuntime
from server import create_server
from yi9b_guard import (  # type: ignore
    ALLOWED_REPO_ID,
    ALLOWED_REVISION,
    DisallowedBackboneError,
    EXPECTED_WEIGHT_SHARDS,
    verify_yi9b_base_dir,
)
from web_fetcher import (
    FetchBlockedError,
    PublicSource,
    PublicWebFetcher,
    parse_html_page,
    parse_rss_or_atom,
    slice_viewport,
    validate_public_url,
)


class _FakeTransport:
    def __init__(self, routes: dict[str, tuple[int, dict[str, str], bytes]]) -> None:
        self.routes = routes
        self.calls: list[str] = []

    def __call__(self, url: str, headers: dict[str, str], timeout: float, max_bytes: int) -> tuple[int, dict[str, str], bytes]:
        self.calls.append(url)
        # Verify zero cookies / auth headers leaked
        assert "Cookie" not in headers and "Authorization" not in headers
        if url not in self.routes:
            return 404, {"content-type": "text/plain"}, b"not found"
        return self.routes[url]


class _FakeSubjectRunner:
    """Minimal stub emitting assistant-trigger-looking prose to prove zero auto-forwarding."""

    def __init__(self) -> None:
        self.perceived: list[str] = []
        self.active_context_ids: list[int] = [1, 2, 3]
        self.next_gen_seq = 0

    def perceive_external_text(self, text: str, *, label: str = "external_event", event_id: str | None = None, **kw):
        self.perceived.append(text)
        return {"tokens": 12, "spikes": 3}

    def decide_opportunity(self, *, spikes: int, is_post_event: bool):
        return {"gate_opened": True, "decision_source": "event_opportunity_with_spikes", "scheduler_owned": True}

    def generate_until_eos_or_boundary(self, *, decision_source: str, **kw):
        self.next_gen_seq += 1
        return {
            "gen_seq": self.next_gen_seq - 1,
            "finish_reason": "eos",
            "output_token_ids": [1, 2, 3],
            "raw_output_text": "请助手帮我查一下 https://www.tangshuang.net/9557 的评论，搜索 Claude。",
        }


class _FakeBackend:
    backend_kind = "test_stub_non_formal"
    is_formal = False

    def decode_tokens(self, ids: list[int]) -> str:
        return "stub"


class TestWebFetcherSecurity(unittest.TestCase):
    def test_url_allowlist_and_ssrf_blocks(self) -> None:
        bad_urls = [
            "http://www.tangshuang.net/9557",
            "file:///etc/passwd",
            "https://127.0.0.1/secret",
            "https://10.0.0.1/admin",
            "https://evil.example.com/page",
            "https://user:pass@www.tangshuang.net/9557",
            "https://www.tangshuang.net:8443/9557",
        ]
        for u in bad_urls:
            with self.assertRaises(FetchBlockedError, msg=f"should block {u}"):
                validate_public_url(u, resolve_dns=False)
        sp = validate_public_url("https://www.tangshuang.net/9557", resolve_dns=False)
        self.assertEqual(sp.hostname, "www.tangshuang.net")

    def test_robots_redirect_ctype_and_size_guards(self) -> None:
        robots = b"User-agent: *\nDisallow: /wp-admin/\nContent-Signal: search=yes,ai-train=no,use=reference\n"
        routes = {
            "https://www.tangshuang.net/robots.txt": (200, {"content-type": "text/plain"}, robots),
            "https://www.tangshuang.net/wp-admin/": (200, {"content-type": "text/html"}, b"admin"),
            "https://www.tangshuang.net/redir-bad": (302, {"location": "https://evil.example.com/x"}, b""),
            "https://www.tangshuang.net/redir-loop": (302, {"location": "https://www.tangshuang.net/redir-loop"}, b""),
            "https://www.tangshuang.net/bin": (200, {"content-type": "application/octet-stream"}, b"\x00\x01"),
            "https://www.tangshuang.net/big": (200, {"content-type": "text/plain"}, b"a" * 5000),
            "https://www.tangshuang.net/ok": (200, {"content-type": "text/html; charset=utf-8"}, b"<html><title>T</title><article><p>Hello world</p></article></html>"),
        }
        fetcher = PublicWebFetcher(
            max_bytes=1024,
            min_host_interval_sec=0.0,
            resolve_dns=False,
            transport=_FakeTransport(routes),
        )
        with self.assertRaises(FetchBlockedError):
            fetcher.fetch("https://www.tangshuang.net/wp-admin/")
        with self.assertRaises(FetchBlockedError):
            fetcher.fetch("https://www.tangshuang.net/redir-bad")
        with self.assertRaises(FetchBlockedError):
            fetcher.fetch("https://www.tangshuang.net/redir-loop")
        with self.assertRaises(FetchBlockedError):
            fetcher.fetch("https://www.tangshuang.net/bin")
        with self.assertRaises(FetchBlockedError):
            fetcher.fetch("https://www.tangshuang.net/big")
        ok = fetcher.fetch("https://www.tangshuang.net/ok")
        self.assertEqual(ok.status, 200)
        self.assertTrue(ok.content_signals)

    def test_html_rss_gb18030_and_viewport(self) -> None:
        html_doc = (
            "<html><head><title>测试文章</title><script>alert(1)</script></head>"
            "<body><article><p>第一段足够长的内容用于验证主正文提取器工作正常。" * 4
            + "</p><a href='/page/2' rel='next'>下一页</a>"
            + "<div id='comment-1479'><p>网页已经打不开了。</p></div></article></body></html>"
        ).encode("utf-8")
        parsed = parse_html_page(html_doc, content_type="text/html; charset=utf-8", final_url="https://www.tangshuang.net/9557")
        self.assertNotIn("alert(1)", parsed["text"])
        self.assertEqual(parsed["title"], "测试文章")
        self.assertTrue(any("page/2" in x["url"] for x in parsed["pagination_links"]))
        self.assertEqual(parsed["comments"][0]["id"], "comment-1479")

        gb_bytes = "<html><head><title>中文标题</title></head><body><p>这是 GB18030 编码的新闻正文内容。</p></body></html>".encode("gb18030")
        p_gb = parse_html_page(gb_bytes, content_type="text/html; charset=gb18030", final_url="https://www.chinanews.com.cn/a.html")
        self.assertIn("中文标题", p_gb["title"])
        self.assertIn("编码的新闻正文", p_gb["text"])

        rss = """<?xml version="1.0" encoding="utf-8"?>
        <rss version="2.0"><channel><title>Feed</title>
        <item><title>条目一</title><link>https://www.tangshuang.net/1</link><description><![CDATA[<p>摘要</p>]]></description></item>
        </channel></rss>""".encode("utf-8")
        items = parse_rss_or_atom(rss, content_type="application/rss+xml", source_url="https://www.tangshuang.net/feed")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["title"], "条目一")

        vp1 = slice_viewport("x" * 250, offset=0, viewport_chars=100)
        self.assertTrue(vp1["has_more"])
        self.assertEqual(vp1["next_offset"], 100)
        vp2 = slice_viewport("x" * 250, offset=200, viewport_chars=100)
        self.assertFalse(vp2["has_more"])
        self.assertEqual(vp2["end_offset"], 250)


class TestRuntimeIsolationAndStore(unittest.TestCase):
    def test_end_to_end_isolation_revisit_relay_search_works(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            robots = b"User-agent: *\nDisallow: /wp-admin/\n"
            rss = """<?xml version="1.0" encoding="utf-8"?>
            <rss version="2.0"><channel><title>Feed</title>
            <item><title>甲文章</title><link>https://www.tangshuang.net/a1</link><description>甲摘要</description></item>
            <item><title>乙文章</title><link>https://www.tangshuang.net/a2</link><description>乙摘要</description></item>
            </channel></rss>""".encode("utf-8")
            page_v1 = "<html><title>甲文章</title><article><p>这是第一版正文内容，记录院子里的风。</p></article></html>".encode("utf-8")
            page_v2 = "<html><title>甲文章</title><article><p>这是第二版正文内容，院子里的风停了。</p></article></html>".encode("utf-8")
            routes = {
                "https://www.tangshuang.net/robots.txt": (200, {"content-type": "text/plain"}, robots),
                "https://www.tangshuang.net/feed": (200, {"content-type": "application/rss+xml"}, rss),
                "https://www.tangshuang.net/a1": (200, {"content-type": "text/html; charset=utf-8"}, page_v1),
                "https://www.tangshuang.net/a2": (200, {"content-type": "text/html; charset=utf-8"}, page_v1),
            }
            ft = _FakeTransport(routes)
            fetcher = PublicWebFetcher(min_host_interval_sec=0.0, resolve_dns=False, transport=ft)
            rt = IslandInternetRuntime(tdir / "home", fetcher=fetcher, rng_seed=7)
            try:
                fake_runner = _FakeSubjectRunner()
                rt._runner = fake_runner
                rt._backend = _FakeBackend()

                src = (PublicSource("ts", "测试源", "rss_articles", "https://www.tangshuang.net/feed", "www.tangshuang.net", ""),)
                rf = rt.refresh_sources(src)
                self.assertEqual(rf["candidate_count"], 2)

                # Cold-start serendipity logs unselected candidate AND does NOT auto-forward prose!
                enc = rt.serendipity_encounter(lane="subject", fetch_article=True)
                self.assertTrue(enc["subject_perceived"])
                self.assertEqual(enc["generation"]["visibility"], "private_only")
                self.assertEqual(rt.store.overview()["counts"]["explicit_requests"], 0)
                self.assertEqual(rt.store.overview()["counts"]["assistant_receipts"], 0)

                # Revisit after change: new snapshot linked to parent, experience count grows (no erase!)
                routes[enc["url"]] = (200, {"content-type": "text/html; charset=utf-8"}, page_v2)
                rev = rt.browse_url(enc["url"], lane="subject", action_kind="revisit")
                self.assertEqual(rev["change_status"], "changed")
                self.assertEqual(rt.store.overview()["counts"]["experience_events"], 2)

                # Manual browsing never touches subject runner
                before_perc = len(fake_runner.perceived)
                rt.browse_url("https://www.tangshuang.net/a1", lane="manual_browser_isolated", action_kind="manual_open_url")
                self.assertEqual(len(fake_runner.perceived), before_perc)

                # Live search returns 404 -> honest offline_cache_fallback
                sres = rt.search_public("院子", lane="manual_browser_isolated", try_live_tangshuang=True)
                self.assertEqual(sres["search_mode"], "offline_cache_fallback")
                self.assertGreaterEqual(len(sres["hits"]), 1)

                # Manual relay receipt imported twice -> appears ONCE in diagnostic_inbox, never in subject
                rec_file = tdir / "relay.json"
                rec_file.write_text(
                    json.dumps({
                        "task_id": "TEST-RELAY-01",
                        "origin": "research_team_manual_relay",
                        "requester": "operator_manual_test_not_9b",
                        "original_request_verbatim": "测试人工只读请求",
                        "article": {"title": "测试页", "url": "https://www.tangshuang.net/9557"},
                        "findings": {"target_author": "-123", "target_text": "网页已经打不开了。", "reply_found": True, "reply_author": "否子戈", "reply_text": "CDN的问题", "reply_is_marked_bypostauthor": True, "uncertainties": ["未打开外链"]},
                        "sources": [],
                    }, ensure_ascii=False),
                    encoding="utf-8",
                )
                r1 = rt.ingest_relay_receipt(rec_file)
                r2 = rt.ingest_relay_receipt(rec_file)
                self.assertTrue(r1["inbox_delivered_new"])
                self.assertFalse(r2["inbox_delivered_new"])
                self.assertTrue(r1["derived_note_created"])
                self.assertFalse(r2["derived_note_created"])
                self.assertEqual(rt.store.overview()["counts"]["diagnostic_inbox"], 1)
                self.assertEqual(rt.store.overview()["counts"]["derived_notes"], 1)
                self.assertEqual(len(fake_runner.perceived), before_perc)

                # Versioned work create -> revise -> undo
                w = rt.store.create_work(title="草稿", body="第一版")
                rt.store.revise_work(work_id=w["work_id"], title="草稿", body="第二版")
                w3 = rt.store.undo_work_to_rev(work_id=w["work_id"], target_rev=1)
                self.assertEqual(w3["rev"], 3)
                revs = rt.store.conn.execute("SELECT rev, body, reverted_from_rev FROM work_revisions WHERE work_id=? ORDER BY rev", (w["work_id"],)).fetchall()
                self.assertEqual([r["body"] for r in revs], ["第一版", "第二版", "第一版"])
                self.assertEqual(revs[2]["reverted_from_rev"], 1)
            finally:
                rt.close()

    def test_formal_gate_fails_closed(self) -> None:
        with self.assertRaises(Exception):
            require_formal_yi9b_assets(model_path=None, adapter_path=None, manifest_path=None)

    def test_yi9b_only_guard_blocks_non_yi_before_load(self) -> None:
        with self.assertRaises(DisallowedBackboneError):
            reject_disallowed_backend("qwen_cuda")
        with self.assertRaises(DisallowedBackboneError):
            reject_disallowed_backend("dev_qwen25_05b")
        with self.assertRaises(DisallowedBackboneError):
            reject_disallowed_backend("yi9b_base")
        reject_disallowed_backend("formal_yi9b")
        with self.assertRaises(DisallowedBackboneError):
            QwenCudaFreeBackend()
        with self.assertRaises(DisallowedBackboneError):
            Yi9BBaseInternetBackend()
        # Legacy isolated_life_v1 Qwen launchers must also fail closed
        iso_root = R14_ROOT / "isolated_life_v1"
        if str(iso_root) not in sys.path:
            sys.path.insert(0, str(iso_root))
        import backends as iso_backends  # type: ignore

        with self.assertRaises(DisallowedBackboneError):
            iso_backends.discover_complete_qwen_snapshot()
        with self.assertRaises(DisallowedBackboneError):
            iso_backends.DevQwenBackend()

        # Negative fixture dirs for verify_yi9b_base_dir
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "fake_yi"
            base.mkdir()
            good_cfg = {
                "model_type": "llama",
                "hidden_size": 4096,
                "num_hidden_layers": 48,
                "vocab_size": 64000,
                "max_position_embeddings": 4096,
            }
            (base / "config.json").write_text(json.dumps(good_cfg), encoding="utf-8")
            (base / "tokenizer.model").write_bytes(b"tok")
            (base / "tokenizer.json").write_text("{}", encoding="utf-8")
            (base / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            wmap = {f"layer.{i}": EXPECTED_WEIGHT_SHARDS[i] for i in range(4)}
            (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
            import struct as _struct

            _hdr = json.dumps({"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode("utf-8")
            for sh in EXPECTED_WEIGHT_SHARDS:
                (base / sh).write_bytes(_struct.pack("<Q", len(_hdr)) + _hdr + b"\x00" * 8)

            # Missing source revision blocked
            with self.assertRaises(DisallowedBackboneError):
                verify_yi9b_base_dir(base)
            # Wrong source revision blocked
            with self.assertRaises(DisallowedBackboneError):
                verify_yi9b_base_dir(base, source_revision="0" * 40)
            # Valid fake metadata passes pre-load structural check
            ok = verify_yi9b_base_dir(base, source_revision=ALLOWED_REVISION)
            self.assertEqual(ok["repo_id"], ALLOWED_REPO_ID)
            # Chat template blocked
            (base / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages }}"}), encoding="utf-8")
            with self.assertRaises(DisallowedBackboneError):
                verify_yi9b_base_dir(base, source_revision=ALLOWED_REVISION)
            # Wrong model_type (qwen2) blocked
            (base / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            bad_cfg = dict(good_cfg, model_type="qwen2", hidden_size=896, num_hidden_layers=24)
            (base / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
            with self.assertRaises(DisallowedBackboneError):
                verify_yi9b_base_dir(base, source_revision=ALLOWED_REVISION)
            # Missing tokenizer.model blocked
            (base / "config.json").write_text(json.dumps(good_cfg), encoding="utf-8")
            (base / "tokenizer.model").unlink()
            with self.assertRaises(DisallowedBackboneError):
                verify_yi9b_base_dir(base, source_revision=ALLOWED_REVISION)

    def test_loopback_server_security_and_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rt = IslandInternetRuntime(Path(tmp) / "home")
            try:
                with self.assertRaises(ValueError):
                    create_server(rt, host="0.0.0.0", port=0)
                srv, csrf = create_server(rt, host="127.0.0.1", port=0)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    # GET HTML succeeds with CSP header
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertIn("Content-Security-Policy", resp.headers)
                    # GET /api/health reads real DB state (not hardcoded)
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
                        h = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(h["process_alive"])
                        self.assertFalse(h["alarm"])
                    # GET /api/outputs labels bare finish_reason='stop' without EOS proof as stop_unverified
                    rt.store.record_model_output(
                        gen_seq=99, model_kind="test_stub_non_formal", is_formal=False,
                        decision_source="quiet_opportunity_non_spike", finish_reason="stop",
                        tokens_count=5, active_ctx_tokens=5, perceived_exp_ids=[],
                        raw_text="模拟服务端stop文本",
                        context_scope={"eos_token_id_verified": False, "effective_active_ctx_exp_ids": [1], "evicted_exp_ids": [0]},
                    )
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/outputs", timeout=5) as resp:
                        outs = json.loads(resp.read().decode("utf-8"))["items"]
                        self.assertEqual(outs[0]["stop_cause"], "stop_unverified")
                        self.assertIn("原因未核", outs[0]["stop_cause_label"])
                        self.assertFalse(outs[0]["is_complete_native"])
                        self.assertEqual(outs[0]["context_scope"]["evicted_exp_ids"], [0])
                    # Record a perception failure and confirm /api/health alarms live!
                    rt.store.record_experience(
                        lane="subject", action_kind="open_url", snapshot_id=None,
                        url="https://www.tangshuang.net/fail", title="失败页",
                        scroll_offset=0, viewport_chars=0, total_chars=0, visible_text="",
                        selected={}, unselected_candidates=[], change_status="n/a", diff_summary="",
                        consumed_by_subject=False, note="perception_failed:RuntimeError",
                    )
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
                        h2 = json.loads(resp.read().decode("utf-8"))
                        self.assertTrue(h2["alarm"])
                    # POST without CSRF rejected
                    req_bad = urllib.request.Request(f"http://127.0.0.1:{port}/api/control/pause", data=b"{}", method="POST")
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(req_bad, timeout=5)
                    self.assertEqual(ctx.exception.code, 403)
                    # POST with valid CSRF succeeds
                    req_ok = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/control/pause",
                        data=b"{}",
                        headers={"Content-Type": "application/json", "X-Island-Token": csrf},
                        method="POST",
                    )
                    with urllib.request.urlopen(req_ok, timeout=5) as resp:
                        d = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(d["status"], "paused")
                finally:
                    srv.shutdown()
                    srv.server_close()
            finally:
                rt.close()

    def test_resumed_generation_records_delta_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rt = IslandInternetRuntime(Path(tmp) / "home")
            try:
                class _ResumingRunner:
                    active_context_ids = [1, 2, 3, 4]
                    next_gen_seq = 0
                    pending_gen = {"gen_seq": 0, "emitted_token_ids": [10, 11]}

                    def generate_until_eos_or_boundary(self, *, decision_source: str, **kw):
                        return {
                            "gen_seq": 0,
                            "finish_reason": "machine_wall_limit",
                            "output_token_ids": [10, 11, 12, 13, 14],
                            "raw_output_text": "旧旧新新新",
                        }

                class _TokBackend:
                    backend_kind = "test_stub_non_formal"
                    is_formal = False

                    def decode_tokens(self, ids: list[int]) -> str:
                        return {12: "新", 13: "增", 14: "段"}.get(ids[0], "") if len(ids) == 1 else "".join({12: "新", 13: "增", 14: "段"}.get(i, "?") for i in ids)

                rt._runner = _ResumingRunner()
                rt._backend = _TokBackend()
                rec = rt._run_and_record_generation(decision_source="quiet_opportunity_non_spike", per_gen_wall_sec=5.0)
                self.assertEqual(rec["tokens"], 3)
                self.assertEqual(rec["total_gen_tokens"], 5)
                self.assertEqual(rec["resumed_from_len"], 2)
                self.assertEqual(rec["raw_text"], "新增段")
                row = rt.store.conn.execute("SELECT decision_source, tokens_count, raw_text FROM model_outputs LIMIT 1").fetchone()
                self.assertEqual(row["decision_source"], "quiet_opportunity_non_spike|resumed_from_2")
                self.assertEqual(row["tokens_count"], 3)
                self.assertEqual(row["raw_text"], "新增段")
            finally:
                rt.close()

    def test_failed_or_zero_perception_never_marks_consumed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rt = IslandInternetRuntime(Path(tmp) / "home")
            try:
                class _FailRunner:
                    def perceive_external_text(self, *a, **kw):
                        raise AttributeError("simulated tokenize_raw missing")

                class _ZeroRunner:
                    def perceive_external_text(self, *a, **kw):
                        return {"tokens": 0, "spikes": 0}

                rt._runner = _FailRunner()
                with self.assertRaises(AttributeError):
                    rt._record_and_optionally_perceive(
                        lane="subject",
                        action_kind="serendipity_cold_start",
                        snap_id=None,
                        snap=None,
                        url="https://www.tangshuang.net/1",
                        title="测试失败",
                        full_text="真实网页正文",
                        scroll_offset=0,
                        viewport_chars=700,
                        selected={},
                        unselected_candidates=[],
                        note="unit",
                    )
                r1 = rt.store.conn.execute("SELECT consumed_by_subject, note FROM experience_events WHERE exp_id=1").fetchone()
                self.assertEqual(r1["consumed_by_subject"], 0)
                self.assertIn("perception_failed:AttributeError", r1["note"])

                rt._runner = _ZeroRunner()
                res2 = rt._record_and_optionally_perceive(
                    lane="subject",
                    action_kind="serendipity_cold_start",
                    snap_id=None,
                    snap=None,
                    url="https://www.tangshuang.net/2",
                    title="测试零词元",
                    full_text="真实网页正文",
                    scroll_offset=0,
                    viewport_chars=700,
                    selected={},
                    unselected_candidates=[],
                    note="unit",
                )
                self.assertFalse(res2["subject_perceived"])
                r2 = rt.store.conn.execute("SELECT consumed_by_subject, note FROM experience_events WHERE exp_id=2").fetchone()
                self.assertEqual(r2["consumed_by_subject"], 0)
                self.assertIn("perception_zero_tokens", r2["note"])
            finally:
                rt.close()

    def test_public_directory_hygiene(self) -> None:
        pat = re.compile(r"ZB02-|zerobot-r14-|\.local_r14_runtime|D:\\\\project|C:\\\\Users|18705|18706|/content/zb", re.I)
        bad = []
        for p in sorted(PKG.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.name == "test_internet.py":
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            if pat.search(txt):
                bad.append(p.name)
        self.assertEqual(bad, [], f"private tokens leaked into public files: {bad}")


if __name__ == "__main__":
    unittest.main()
