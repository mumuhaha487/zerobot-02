"""Order 53 (r17) Chinese merged-token boundary, batch_plan, formal gate DEFER & deploy bounded re-verify suite.

Strictly offline, no-model engineering verification (`no_model_engineering_test`).
Drives real production entrypoints (`run_web14_yi9b.run_phase`, `cli.main`,
`deploy_control.orchestrate_remote_diagnostic_session`, `release_gate_r6.verify_release_from_runtime_paths`).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14_ROOT = PKG.parent
FREE_ROOT = R14_ROOT / "island_free_life"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(PKG), str(R14_ROOT), str(FREE_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_inet_cli_spec = importlib.util.spec_from_file_location("island_internet_cli_r17", PKG / "cli.py")
assert _inet_cli_spec is not None and _inet_cli_spec.loader is not None
inet_cli = importlib.util.module_from_spec(_inet_cli_spec)
_inet_cli_spec.loader.exec_module(inet_cli)  # type: ignore

import run_web14_yi9b  # type: ignore
from _r12_once_only_dual_proc_worker import _OnceOnlyComputeBackend, _attach as _attach_r12  # type: ignore
from deploy_control import build_deploy_bundle, orchestrate_remote_diagnostic_session  # type: ignore
from free_engine import FreeLifeStore, SAMPLING_NATIVE, _assoc_to_arrays, make_free_config  # type: ignore
from independent_baseline_yi9b_v18 import BASELINE_ID, BASELINE_SHA256  # type: ignore
from internet_store import InternetStore  # type: ignore
from reentry.mapping import build_shared_maps  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
import release_gate_r6  # type: ignore
from release_gate_r6 import compute_health_from_home, verify_release_from_runtime_paths  # type: ignore
from runtime import IslandInternetRuntime  # type: ignore
from scene_memory import CenteredDeltaState  # type: ignore
from test_r16_order52_continuity import _PosAwareMockModel, _seed_nonzero_assoc  # type: ignore
from yi9b_guard import (  # type: ignore
    ALLOWED_REPO_ID,
    ALLOWED_REVISION,
    LOAD_ATTESTATION_SCHEMA_V2,
    compute_invariant_runtime_proof_sha256,
    compute_load_attestation_sha256,
)


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class _MergingChineseBackend(_OnceOnlyComputeBackend):
    """Tokenizer simulating real BPE/SentencePiece multi-char Chinese merges across segment edges."""

    num_layers = 48
    max_ctx = 256

    def __init__(self, cache_dir: Path, hidden_size: int, merge_rules: dict[str, int], *, tail_absorb_prefix: tuple[str, int] | None = None) -> None:
        super().__init__(cache_dir, hidden_size)
        self.model = _PosAwareMockModel(self.layers, hidden_size, self.chunk_log)
        self.merge_rules = dict(merge_rules)
        self.tail_absorb_prefix = tail_absorb_prefix
        self.tokenize_calls: list[str] = []

    def tokenize_raw(self, text: str) -> list[int]:
        self.tokenize_calls.append(text)
        # Simulate tokenizer prefix lookahead returning the merged tail token before the last char.
        if self.tail_absorb_prefix is not None:
            pref_hit, tok_id = self.tail_absorb_prefix
            if text.endswith(pref_hit):
                base = self._encode_greedy(text[: -len(pref_hit)])
                return base + [tok_id]
        return self._encode_greedy(text)

    def _encode_greedy(self, text: str) -> list[int]:
        out: list[int] = []
        i = 0
        keys = sorted(self.merge_rules.keys(), key=len, reverse=True)
        while i < len(text):
            matched = False
            for k in keys:
                if text.startswith(k, i):
                    out.append(int(self.merge_rules[k]))
                    i += len(k)
                    matched = True
                    break
            if not matched:
                out.append(3 + (ord(text[i]) % 25))
                i += 1
        return out

    def cuda_telemetry(self) -> dict:
        return {"allocated_mb": 0.0, "max_allocated_mb": 0.0}

    def create_load_instance_record(self, **kw) -> dict:
        return {
            "load_instance_id": f"stub53_{kw['mode']}_{id(self)}",
            "run_id": kw["run_id"],
            "run_genesis_nonce": kw.get("run_genesis_nonce", ""),
            "loaded_utc": "2026-12-26T00:00:00Z",
            "pid": 1,
            "mode": kw["mode"],
            "model_identity_sha256": kw["model_identity_sha256"],
            "attestation_sha256": "0" * 64,
            "transient_telemetry": {},
        }


def _build_formal_shape_fixture(home: Path, *, seed_gen_seq: int | None = None, zero_tok_mode: str = "pause") -> tuple[str, str, dict, dict, dict]:
    """Build a realistic formal Yi-1.5-9B v2 archive shape (non-stub!) with zero real model weights."""
    (home / "subject").mkdir(parents=True, exist_ok=True)
    proto = load_protocol()
    maps = build_shared_maps(hidden_dim=4096, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    cfg = make_free_config(
        backend_kind="formal_yi15_9b_nf4_v18", sampling_mode=SAMPLING_NATIVE,
        model_max_ctx=256, chunk_size=64, layer_index=18, proto=proto, maps=maps,
        enable_layer18_mod=False, decode_seed=17001, noise_seed=17002, gate_seed=17003,
    )
    mf_sha = "f" * 64
    ident = {
        "backend_kind": "formal_yi15_9b_nf4_v18", "is_formal": True,
        "repo_id": ALLOWED_REPO_ID, "revision": ALLOWED_REVISION,
        "hidden_size": 4096, "num_hidden_layers": 48, "vocab_size": 64000,
        "active_adapters": ["v18"], "is_loaded_in_4bit": True,
        "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "float16", "nf4_verified": True},
        "param_devices": ["cuda:0"], "verified_on_loaded_object": True,
        "manifest_sha256": mf_sha, "base_files_sha256": {}, "adapter_files_sha256": {},
    }
    fs = FreeLifeStore(home / "subject")
    st = fs.init_new(
        run_id="formal_shape_r17_01", backend_kind="formal_yi15_9b_nf4_v18", is_formal=True,
        identity=ident, config=cfg, snn_arrays=PlasticSNN(proto.snn, proto.seeds.snn_init).state_arrays(),
        assoc_arrays=_assoc_to_arrays(CenteredDeltaState.zeros(int(proto.snn.n_neurons), 4096)),
        decode_rng_state=np.random.PCG64(17001).state, noise_rng_state=np.random.PCG64(17002).state, gate_rng_state=np.random.PCG64(17003).state,
    )
    ra = {
        "model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 48, "vocab_size": 64000,
        "active_adapters": ["v18"], "is_loaded_in_4bit": True,
        "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "float16", "nf4_verified": True},
        "param_dtypes": ["torch.bfloat16", "torch.float32", "torch.uint8"],
        "param_devices": ["cuda:0"], "trainable_tensors": 0, "total_param_count": 1107,
        "lora_param_count": 672, "linear4bit_module_count": 672, "named_parameters_inspected": True,
        "model_eval": True, "cuda_available": True, "cuda_device_name": "Tesla T4",
    }
    ra["invariant_runtime_proof_sha256"] = compute_invariant_runtime_proof_sha256(ra)
    lrec = {
        "proof_schema": LOAD_ATTESTATION_SCHEMA_V2, "load_instance_id": "load_r17_01",
        "run_id": st["run_id"], "run_genesis_nonce": st["run_genesis_nonce"],
        "loaded_utc": "2026-12-26T00:00:00Z", "pid": 4242, "mode": "created",
        "repo_id": ALLOWED_REPO_ID, "revision": ALLOWED_REVISION,
        "baseline_id": BASELINE_ID, "baseline_sha256": BASELINE_SHA256,
        "manifest_sha256": mf_sha, "base_files_sha256": {}, "adapter_files_sha256": {},
        "model_identity_sha256": st["identity_sha256"],
        "invariant_runtime_proof_sha256": ra["invariant_runtime_proof_sha256"],
        "runtime_attestation": ra, "transient_telemetry": {"allocated_mb": 5200.0},
    }
    lrec["attestation_sha256"] = compute_load_attestation_sha256(lrec)
    fs.record_load_instance(lrec)
    fs.close()

    ist = InternetStore(home / "internet.sqlite3")
    ist.set_state("backend_kind", "formal_yi15_9b_nf4_v18")
    ist.set_state("is_formal", "1")
    ist.set_state("subject_run_id", st["run_id"])
    ist.bind_run_genesis_nonce(st["run_id"], st["run_genesis_nonce"])
    ist.set_state("model_identity_json", json.dumps(ident))
    ist.set_state("effective_seeds_json", json.dumps({"decode_seed_init": 17001, "noise_seed_init": 17002, "gate_seed_init": 17003}))
    ist.record_load_instance(lrec)
    # First perception paused by machine_wall_limit (0 calls yet).
    eid = ist.record_experience(
        lane="subject", action_kind="program_snapshot_presentation", snapshot_id=None,
        url="https://www.tangshuang.net/r17fp", title="正式形状首感知暂停",
        scroll_offset=0, viewport_chars=12, total_chars=24, visible_text="一二三四五六七八九十甲乙",
        selected={}, unselected_candidates=[], change_status="first_visit", diff_summary="", consumed_by_subject=False,
    )
    qid, _ = ist.enqueue_pending_subject(original_exp_id=eid, action_kind="program_snapshot_presentation", title="正式形状首感知暂停", perception_text="一二三四五六七八九十甲乙")
    with ist._tx():
        ist.conn.execute(
            "UPDATE pending_subject_queue SET status='partial_pending', attempts=1, consumed_tokens=4, total_tokens=12, pause_reason='machine_wall_limit' WHERE queue_id=?",
            (qid,),
        )
    if seed_gen_seq is not None:
        empty_sha = _sha_text("[]")
        if zero_tok_mode == "pause":
            ist.record_model_output(
                gen_seq=seed_gen_seq, model_kind="formal_yi15_9b_nf4_v18", is_formal=True, decision_source="q",
                finish_reason="machine_wall_limit", tokens_count=0, active_ctx_tokens=4, perceived_exp_ids=[], raw_text="",
                context_scope={
                    "prev_ids_len": 0, "total_token_ids_len": 0, "total_token_ids_sha256": empty_sha,
                    "delta_token_ids": [], "matched_stop_token_id": None, "stop_source": "machine_wall_limit",
                    "forced_stop": True, "stop_token_ids_snapshot": [2], "stop_cause": "machine_wall_limit",
                    "run_id": st["run_id"], "run_genesis_nonce": st["run_genesis_nonce"],
                    "load_instance_id": lrec["load_instance_id"], "load_attestation_sha256": lrec["attestation_sha256"],
                    "manifest_sha256": mf_sha, "base_revision": ALLOWED_REVISION, "active_adapter": "v18",
                },
            )
            sc = sqlite3.connect(str(home / "subject" / "free_life.sqlite3"))
            pg = {"gen_seq": seed_gen_seq, "emitted_token_ids": [], "pause_reason": "machine_wall_limit", "forced_stop": True, "matched_stop_token_id": None}
            sc.execute("UPDATE meta SET value_text=? WHERE key='pending_generation_json'", (json.dumps(pg),))
            sc.commit()
            sc.close()
        elif zero_tok_mode == "native_eos":
            ist.record_model_output(
                gen_seq=seed_gen_seq, model_kind="formal_yi15_9b_nf4_v18", is_formal=True, decision_source="q",
                finish_reason="eos", tokens_count=0, active_ctx_tokens=4, perceived_exp_ids=[], raw_text="",
                context_scope={
                    "prev_ids_len": 0, "total_token_ids_len": 0, "total_token_ids_sha256": empty_sha,
                    "delta_token_ids": [], "matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id",
                    "forced_stop": False, "stop_token_ids_snapshot": [2], "stop_cause": "native_eos",
                    "run_id": st["run_id"], "run_genesis_nonce": st["run_genesis_nonce"],
                    "load_instance_id": lrec["load_instance_id"], "load_attestation_sha256": lrec["attestation_sha256"],
                    "manifest_sha256": mf_sha, "base_revision": ALLOWED_REVISION, "active_adapter": "v18",
                },
            )
            sc = sqlite3.connect(str(home / "subject" / "free_life.sqlite3"))
            sc.execute("UPDATE meta SET value_text=? WHERE key='next_gen_seq'", (str(seed_gen_seq + 1),))
            sc.execute(
                "INSERT INTO utterances(gen_seq, started_utc, finished_utc, decision_source, sampling_mode, finish_reason, resumed_from_pause, prefix_len_tokens, output_token_ids_json, raw_output_text, private_text, channel_status, channel_reason, writeback_count, elapsed_sec, hook_json) "
                "VALUES(?, '2026-12-26T00:00:00Z', '2026-12-26T00:00:01Z', 'q', ?, 'eos', 0, 4, '[]', '', '', 'private_only', 'ok', 0, 0.1, ?)",
                (seed_gen_seq, SAMPLING_NATIVE, json.dumps({
                    "matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False,
                    "run_id": st["run_id"], "run_genesis_nonce": st["run_genesis_nonce"],
                    "load_instance_id": lrec["load_instance_id"],
                })),
            )
            sc.commit()
            sc.close()
    ist.close()
    live_mf = {"manifest_sha256": mf_sha, "base_files_sha256": {}, "adapter_files_sha256": {}}
    return st["run_id"], st["run_genesis_nonce"], ident, lrec, live_mf


class TestOrder53CnBoundaryAndGate(unittest.TestCase):
    def test_cn_merged_token_tail_middle_head_empty_and_quantitative_comparison(self) -> None:
        proto = load_protocol()
        hdim = max(64, int(proto.snn.n_input_features))
        # Scenario definitions strictly triggering real empty-token segments at tail, middle, and head!
        scenarios = [
            ("tail_absorb", "标", "甲乙丙丁戊己庚辛收尾", 9, {"收尾": 901}, ("收", 901), True),
            ("middle_merge", "标", "一二世界明天三四五六", 1, {"世界": 902, "明天": 903}, None, True),
            ("head_absorb", "标", "开篇正文内容继续展开", 1, {"\n开篇": 904}, None, False),
        ]
        for sc_name, title, body, seg_chars, rules, tail_abs, expect_coalesce in scenarios:
            with tempfile.TemporaryDirectory(prefix=f"zb53_{sc_name}_") as td:
                td_p = Path(td)

                def _run_branch(mode: str):
                    rt = IslandInternetRuntime(td_p / mode)
                    try:
                        bk = _MergingChineseBackend(td_p / f"bk_{mode}", hdim, rules, tail_absorb_prefix=tail_abs)
                        _attach_r12(rt, bk, chunk_size=16)
                        rt._runner._model_max_ctx = 256
                        _seed_nonzero_assoc(rt)
                        sid = rt.store.record_snapshot(
                            source_id="s", requested_url="https://www.tangshuang.net/cn", final_url="https://www.tangshuang.net/cn",
                            http_status=200, content_type="text/html", raw_sha256=_sha_text(body), raw_bytes_len=len(body.encode("utf-8")),
                            fetched_utc="2026-12-26T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                            title=title, parsed_text=body, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                        )
                        sn = rt.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid,))
                        if mode == "full":
                            p1 = rt._runner.perceive_external_text(f"来源：{title}\n{body}", label="program_snapshot_presentation", event_id="full_1")
                            gate = rt._runner.decide_opportunity(spikes=int(p1["spikes"]), is_post_event=True)
                            seg_cnt = 1
                            align_meta = {}
                        else:
                            res = rt._record_and_optionally_perceive(
                                lane="subject", action_kind="program_snapshot_presentation", snap_id=sid, snap=sn,
                                url=sn["final_url"], title=title, full_text=body, scroll_offset=0, viewport_chars=None,
                                exact_segment_chars=seg_chars, selected={}, unselected_candidates=[], read_mode="full_segmented",
                            )
                            seg_cnt = int(res["segment_count"])
                            align_meta = dict(res.get("token_align_meta") or {})
                            if expect_coalesce:
                                self.assertGreaterEqual(int(align_meta.get("coalesced_empty_segments", 0)), 1, f"{sc_name}/{mode}:{align_meta}")
                            else:
                                self.assertGreaterEqual(int(align_meta.get("merged_boundary_shifts", 0)), 1, f"{sc_name}/{mode}:{align_meta}")
                            if mode == "split_pause_reopen" and seg_cnt > 1:
                                rt.request_pause()
                                rt.close()
                                rt = IslandInternetRuntime(td_p / mode)
                                bk = _MergingChineseBackend(td_p / f"bk_{mode}", hdim, rules, tail_absorb_prefix=tail_abs)
                                _attach_r12(rt, bk, chunk_size=16)
                                rt._runner._model_max_ctx = 256
                                rt.clear_pause()
                            if seg_cnt > 1:
                                qd = rt.drain_pending_subject_queue(per_gen_wall_sec=10.0)
                                self.assertEqual(qd["skipped"], [], f"{sc_name}/{mode}")
                                gate = qd["opportunities"][-1]["gate"]
                            else:
                                gate = res["gate"]
                            # Verify zero skipped_empty and exact text coverage!
                            sk_cnt = rt.store.query_one("SELECT COUNT(*) AS c FROM pending_subject_queue WHERE status='skipped_empty'")["c"]
                            self.assertEqual(int(sk_cnt), 0, f"{sc_name}/{mode}")
                            exps = rt.store.query_all("SELECT visible_text FROM experience_events ORDER BY exp_id ASC")
                            self.assertEqual("".join(e["visible_text"] for e in exps), body, f"{sc_name}/{mode}")
                            # Verify source header appears ONLY on seg 0!
                            q_txts = [q["perception_text"] for q in rt.store.query_all("SELECT perception_text FROM pending_subject_queue WHERE action_kind='reading_continuation_segment' ORDER BY queue_id")]
                            self.assertTrue(all(not qt.startswith("来源：") for qt in q_txts), f"{sc_name}/{mode}")
                        r = rt._runner
                        mods = rt._free_store.conn.execute("SELECT abs_pos, nbar, v_read_blob FROM modulation_events ORDER BY mod_id").fetchall()
                        wb_cnt = int(rt._free_store.conn.execute("SELECT COUNT(*) FROM timeline WHERE event_kind='perception' AND json_extract(detail_json, '$.assoc_wrote')=1").fetchone()[0])
                        out = {
                            "ctx_ids": list(r.active_context_ids),
                            "mods": [(int(m["abs_pos"]), float(m["nbar"]), np.frombuffer(m["v_read_blob"], dtype=np.float64).copy()) for m in mods],
                            "w_rec": r.snn.w_rec.copy(),
                            "m_mat": r.assoc.m_mat.copy(),
                            "h_mu": r.assoc.h_mu.copy(),
                            "nbar": float(r.assoc.nbar),
                            "ep_w": int(r.assoc.episodes_written),
                            "wb_cnt": wb_cnt,
                            "gate": gate,
                            "rng": (r.decode_rng.bit_generator.state, r.noise_rng.bit_generator.state, r.gate_rng.bit_generator.state),
                            "seg_cnt": seg_cnt,
                            "align_meta": align_meta,
                        }
                        h_after = compute_health_from_home(td_p / mode, process_alive=True)
                        self.assertFalse(h_after["alarm"], f"{sc_name}/{mode}: {h_after['reasons']}")
                        return out
                    finally:
                        rt.close()

                b_full = _run_branch("full")
                b_split = _run_branch("split")
                b_reopen = _run_branch("split_pause_reopen")
                self.assertEqual(len(b_full["mods"]), 1, sc_name)
                for lbl, br in (("split", b_split), ("split_pause_reopen", b_reopen)):
                    self.assertEqual(br["ctx_ids"], b_full["ctx_ids"], f"{sc_name}/{lbl}")
                    self.assertEqual(len(br["mods"]), 1, f"{sc_name}/{lbl}")
                    self.assertEqual(br["mods"][0][0], b_full["mods"][0][0], f"{sc_name}/{lbl}")
                    self.assertEqual(br["wb_cnt"], 1, f"{sc_name}/{lbl}")
                    self.assertEqual(br["ep_w"], b_full["ep_w"], f"{sc_name}/{lbl}")
                    self.assertEqual(br["gate"]["spike_activity"], b_full["gate"]["spike_activity"], f"{sc_name}/{lbl}")
                    self.assertEqual(br["gate"]["p_opp"], b_full["gate"]["p_opp"], f"{sc_name}/{lbl}")
                    self.assertEqual(br["gate"]["u_draw"], b_full["gate"]["u_draw"], f"{sc_name}/{lbl}")
                    self.assertEqual(br["rng"], b_full["rng"], f"{sc_name}/{lbl}")
                    # Quantitative numeric diffs (reported honestly, never claiming bitwise float identity!)
                    m_diff = float(np.max(np.abs(br["m_mat"] - b_full["m_mat"])))
                    h_diff = float(np.max(np.abs(br["h_mu"] - b_full["h_mu"])))
                    w_diff = float(np.max(np.abs(br["w_rec"] - b_full["w_rec"])))
                    v_diff = float(np.max(np.abs(br["mods"][0][2] - b_full["mods"][0][2])))
                    n_diff = abs(br["nbar"] - b_full["nbar"])
                    self.assertLess(m_diff, 1e-12, f"{sc_name}/{lbl} m_diff={m_diff}")
                    self.assertLess(h_diff, 1e-12, f"{sc_name}/{lbl} h_diff={h_diff}")
                    self.assertLess(w_diff, 1e-12, f"{sc_name}/{lbl} w_diff={w_diff}")
                    self.assertLess(v_diff, 1e-12, f"{sc_name}/{lbl} v_diff={v_diff}")
                    self.assertLess(n_diff, 1e-12, f"{sc_name}/{lbl} n_diff={n_diff}")
                    print(
                        f"[order53_quant] {sc_name}/{lbl} segs={br['seg_cnt']} align={br['align_meta']} "
                        f"ctx_eq={br['ctx_ids']==b_full['ctx_ids']} mods={len(br['mods'])} wb={br['wb_cnt']} "
                        f"spikes={br['gate']['spike_activity']} p_opp={br['gate']['p_opp']} u={br['gate']['u_draw']} "
                        f"m_max_abs={m_diff:.3e} h_max_abs={h_diff:.3e} w_max_abs={w_diff:.3e} v_max_abs={v_diff:.3e} nbar_abs={n_diff:.3e}"
                    )

        # Cross-window rollover + genuine empty text vs native zero-token EOS vs technical pause separation!
        with tempfile.TemporaryDirectory(prefix="zb53_ro_") as td:
            td_p = Path(td)
            rt_ro = IslandInternetRuntime(td_p / "ro")
            bk_ro = _MergingChineseBackend(td_p / "bk_ro", hdim, {"世界": 902, "收尾": 901}, tail_absorb_prefix=("收", 901))
            bk_ro.model_max_ctx = 20
            bk_ro.max_ctx = 20
            _attach_r12(rt_ro, bk_ro, chunk_size=8)
            rt_ro._runner._model_max_ctx = 20
            try:
                ro_body = "甲乙丙丁世界戊己庚辛壬癸子丑寅卯辰巳午未申酉收尾"
                sid_ro = rt_ro.store.record_snapshot(
                    source_id="s", requested_url="https://www.tangshuang.net/ro53", final_url="https://www.tangshuang.net/ro53",
                    http_status=200, content_type="text/html", raw_sha256=_sha_text(ro_body), raw_bytes_len=len(ro_body.encode("utf-8")),
                    fetched_utc="2026-12-26T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                    title="跨窗", parsed_text=ro_body, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                )
                sn_ro = rt_ro.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid_ro,))
                rt_ro._record_and_optionally_perceive(
                    lane="subject", action_kind="program_snapshot_presentation", snap_id=sid_ro, snap=sn_ro,
                    url=sn_ro["final_url"], title="跨窗", full_text=ro_body, scroll_offset=0, viewport_chars=None,
                    exact_segment_chars=6, selected={}, unselected_candidates=[], read_mode="full_segmented",
                )
                rt_ro.drain_pending_subject_queue(per_gen_wall_sec=10.0)
                self.assertGreater(rt_ro._runner.total_context_rollovers, 0)
                tl_ro = rt_ro._free_store.conn.execute("SELECT detail_json FROM timeline WHERE event_kind='perception' ORDER BY seq DESC LIMIT 1").fetchone()
                self.assertFalse(json.loads(tl_ro["detail_json"])["lossless_in_active_ctx"])
                # Genuine all-empty event stays `skipped_empty` with NO false alarm!
                eid_emp = rt_ro.store.record_experience(
                    lane="subject", action_kind="program_snapshot_presentation", snapshot_id=None,
                    url="", title="全空", scroll_offset=0, viewport_chars=0, total_chars=0,
                    visible_text="", selected={}, unselected_candidates=[], change_status="first_visit", diff_summary="", consumed_by_subject=False,
                )
                rt_ro.store.enqueue_pending_subject(original_exp_id=eid_emp, action_kind="program_snapshot_presentation", title="全空", perception_text="")
                rt_ro.drain_pending_subject_queue(per_gen_wall_sec=10.0)
                self.assertFalse(compute_health_from_home(td_p / "ro", process_alive=True)["alarm"])
            finally:
                rt_ro.close()

        # Defense-in-depth: legacy non-empty zero-token tail row MUST flush acc once, clear orphan state & raise health alarm!
        with tempfile.TemporaryDirectory(prefix="zb53_def_") as td:
            td_p = Path(td)
            rt = IslandInternetRuntime(td_p / "home")
            bk = _MergingChineseBackend(td_p / "bk", hdim, {})
            _attach_r12(rt, bk, chunk_size=16)
            try:
                eid_t = rt.store.record_experience(
                    lane="subject", action_kind="reading_continuation_segment", snapshot_id=None,
                    url="https://www.tangshuang.net/leg", title="旧空尾段", scroll_offset=10, viewport_chars=1, total_chars=11,
                    visible_text="尾", selected={"read_mode": "full_segmented", "is_logical_event_start": False, "is_logical_event_end": True, "precomputed_token_ids": []},
                    unselected_candidates=[], change_status="first_visit", diff_summary="", consumed_by_subject=False, reading_group_id="rg_leg_empty",
                )
                rt.store.enqueue_pending_subject(
                    original_exp_id=eid_t, action_kind="reading_continuation_segment", title="旧空尾段",
                    perception_text="尾", reading_group_id="rg_leg_empty", segment_start_char=10, segment_end_char=11,
                )
                rt._save_group_acc("rg_leg_empty", {
                    "sum_raw_phi": np.ones(int(rt._runner.assoc.m_mat.shape[0]), dtype=np.float64).tolist(),
                    "sum_h": np.ones(int(rt._runner.assoc.m_mat.shape[1]), dtype=np.float64).tolist(),
                    "count": 4, "spikes": 2,
                })
                rt._save_group_mod("rg_leg_empty", {"v_read": np.ones(int(rt._runner.assoc.m_mat.shape[1]), dtype=np.float64).tolist(), "nbar": 1.0})
                qd = rt.drain_pending_subject_queue(per_gen_wall_sec=10.0)
                self.assertTrue(qd["skipped"][0]["nonempty_unclosed_alert"])
                self.assertEqual(rt.store.get_state("group_acc_json:rg_leg_empty", ""), "")
                self.assertEqual(rt.store.get_state("group_mod_json:rg_leg_empty", ""), "")
                h_al = compute_health_from_home(td_p / "home", process_alive=True)
                self.assertTrue(h_al["alarm"])
                self.assertTrue(any("nonempty_zero_token" in x for x in h_al["reasons"]))
                # Verify mid-segment partial retract flushes prefix acc once & leaves zero orphan state!
                rt2 = IslandInternetRuntime(td_p / "ret_home")
                bk2 = _MergingChineseBackend(td_p / "bk2", hdim, {})
                _attach_r12(rt2, bk2, chunk_size=4)
                try:
                    paused = {"done": False}
                    def _pause_once(_ci, _ids):
                        if not paused["done"]:
                            paused["done"] = True
                            rt2.request_pause()
                    bk2.model.on_chunk_cb = _pause_once
                    txt_r = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉"
                    sid_r = rt2.store.record_snapshot(
                        source_id="s", requested_url="https://www.tangshuang.net/ret53", final_url="https://www.tangshuang.net/ret53",
                        http_status=200, content_type="text/html", raw_sha256=_sha_text(txt_r), raw_bytes_len=len(txt_r.encode("utf-8")),
                        fetched_utc="2026-12-26T00:00:00Z", robots_allowed=True, content_signals=[], redirects=[],
                        title="撤尾", parsed_text=txt_r, links=[], pagination=[], comments=[], diff_status="first_visit", diff_summary="",
                    )
                    sn_r = rt2.store.query_one("SELECT * FROM web_snapshots WHERE snapshot_id=?", (sid_r,))
                    ep = rt2._record_and_optionally_perceive(
                        lane="subject", action_kind="program_snapshot_presentation", snap_id=sid_r, snap=sn_r,
                        url=sn_r["final_url"], title="撤尾", full_text=txt_r, scroll_offset=0, viewport_chars=None,
                        exact_segment_chars=10, selected={}, unselected_candidates=[], read_mode="full_segmented",
                    )
                    bk2.model.on_chunk_cb = None
                    self.assertTrue(ep.get("partial_pending"))
                    rr = rt2.retract_reading(ep["reading_group_id"], reason="stop_tail53")
                    self.assertTrue(rr["flushed_prefix_accumulator"])
                    self.assertEqual(rt2.store.get_state(f"group_acc_json:{ep['reading_group_id']}", ""), "")
                    self.assertEqual(rt2.store.get_state(f"group_mod_json:{ep['reading_group_id']}", ""), "")
                    rt2.clear_pause()
                    hr = compute_health_from_home(td_p / "ret_home", process_alive=True)
                    self.assertEqual(hr["retraction_conflicts"], [])
                    self.assertFalse(hr["alarm"])
                finally:
                    rt2.close()
            finally:
                rt.close()

    def test_batch_plan_never_marks_perceived_after_seg0_and_default_no_assistant(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb53_bp_") as td:
            td_p = Path(td)
            payload_dir = td_p / "payload"
            raw_dir = payload_dir / "raw_files"
            raw_dir.mkdir(parents=True)
            out_dir = td_p / "out"
            out_dir.mkdir(parents=True)
            d1 = ("<html><head><title>长篇甲</title></head><body><p>" + ("天地玄黄宇宙洪荒" * 16) + "</p></body></html>").encode("utf-8")
            (raw_dir / "d1.html").write_bytes(d1)
            mf = {
                "historical_rss_raw": [],
                "replay_items": [
                    {"source_id": "s", "url": "https://www.tangshuang.net/b53", "raw_file": "d1.html", "raw_sha256": _sha_bytes(d1), "fetched_utc": "2026-12-26T00:00:00Z", "role": "replay", "action_kind": "revisit"},
                ],
                "fresh_feeds": [],
                "fresh_articles": [],
            }
            (payload_dir / "payload_manifest.json").write_text(json.dumps(mf, ensure_ascii=False), encoding="utf-8")
            proto = load_protocol()
            hdim = max(64, int(proto.snn.n_input_features))

            # Pause right after segment 0 inside `_feed_item_to_subject` -> article MUST stay `queued`, NOT `perceived`!
            orig_feed = run_web14_yi9b._feed_item_to_subject

            def _pause_after_seg0(rt, item, rdir, **kw):
                res = orig_feed(rt, item, rdir, **kw)
                rt.request_pause()
                return res

            args_p1 = argparse.Namespace(
                phase="phase1", backend="formal_yi9b", model_dir="x", adapter_dir="y", trusted_manifest="z",
                source_revision=ALLOWED_REVISION, payload_dir=str(payload_dir), out_dir=str(out_dir),
                device="cuda:0", per_gen_wall_sec=15.0, quiet_steps=0, read_mode="full_segmented",
                viewport_chars=40, assistant_bridge="none", relay_receipt=None, search_query=None,
            )
            with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": {}}), \
                 mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=lambda **_k: _MergingChineseBackend(out_dir / "_hf_cache", hdim, {})), \
                 mock.patch.object(IslandInternetRuntime, "attach_subject", new=lambda s_rt, bk, **_k: _attach_r12(s_rt, bk, chunk_size=16)), \
                 mock.patch.object(run_web14_yi9b, "_feed_item_to_subject", side_effect=_pause_after_seg0):
                self.assertEqual(run_web14_yi9b.run_phase(args_p1), 0)

            s1 = json.loads((out_dir / "summary_phase1.json").read_text(encoding="utf-8"))
            self.assertEqual(s1["assistant_bridge"], "none")
            self.assertEqual(s1["batch_plan"]["items"][0]["state"], "queued")
            self.assertEqual(s1["batch_plan"]["perceived_count"], 0)
            self.assertTrue(s1["finite_batch_ended_with_pending"])
            self.assertNotEqual(s1["overview"]["state"]["status"], "idle")

            # Resume in phase2 -> drains remaining segments -> now truly `perceived`!
            self.assertEqual(inet_cli.main(["resume", "--home", str(out_dir / "home")]), 0)
            args_p2 = argparse.Namespace(**{**vars(args_p1), "phase": "phase2", "quiet_steps": 0})
            with mock.patch.object(run_web14_yi9b, "run_startup_preflight_gate", return_value={"preflight_ok": True, "code_sha256": {}}), \
                 mock.patch.object(run_web14_yi9b, "FormalYi9BInternetAdapter", side_effect=lambda **_k: _MergingChineseBackend(out_dir / "_hf_cache", hdim, {})), \
                 mock.patch.object(IslandInternetRuntime, "attach_subject", new=lambda s_rt, bk, **_k: _attach_r12(s_rt, bk, chunk_size=16)):
                self.assertEqual(run_web14_yi9b.run_phase(args_p2), 0)
            s2 = json.loads((out_dir / "summary_phase2.json").read_text(encoding="utf-8"))
            self.assertEqual(s2["batch_plan"]["items"][0]["state"], "perceived")
            self.assertEqual(s2["batch_plan"]["perceived_count"], 1)
            self.assertFalse(s2["finite_batch_ended_with_pending"])

            # Verify default `--assistant-bridge` is `none` on CLI parser!
            cli_args = inet_cli.build_parser().parse_args(["run-live", "--home", "h", "--model-path", "m", "--adapter-path", "a", "--trusted-manifest", "t"])
            self.assertEqual(cli_args.assistant_bridge, "none")

    def test_formal_production_shape_defer_zero_tok_pause_cost_and_native_eos_separation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb53_fg_") as td:
            td_p = Path(td)
            ext_mf = td_p / "ext_manifest.json"
            ext_mf.write_text("{}", encoding="utf-8")
            m_dir = td_p / "m"
            a_dir = td_p / "a"
            m_dir.mkdir()
            a_dir.mkdir()
            fake_sh = m_dir / "model-00001.safetensors"
            fake_ad = a_dir / "adapter_model.safetensors"
            fake_sh.write_bytes(b"x")
            fake_ad.write_bytes(b"y")

            # Patch ONLY external large-file asset verification so we test REAL gate logic on a formal-shape v2 DB!
            def _run_both(home: Path, live_mf: dict):
                # Emulate large-shard checks passing without allocating 18 GB dummy safetensors files!
                orig_stat = Path.stat

                def _fake_stat(self_p: Path, *args, **kwargs):
                    st_r = orig_stat(self_p, *args, **kwargs)
                    if self_p.name in ("model-00001.safetensors", "adapter_model.safetensors"):
                        import os as _os
                        return _os.stat_result((st_r.st_mode, st_r.st_ino, st_r.st_dev, st_r.st_nlink, st_r.st_uid, st_r.st_gid, 200 * 1024 * 1024, st_r.st_atime, st_r.st_mtime, st_r.st_ctime))
                    return st_r

                import model_bridge  # type: ignore
                with mock.patch.object(release_gate_r6, "verify_manifest_against_independent_baseline", return_value={"ok": True, "issues": []}), \
                     mock.patch.object(release_gate_r6, "verify_assets_against_independent_baseline", return_value={"ok": True, "issues": [], "files": {}}), \
                     mock.patch.object(model_bridge, "require_formal_yi9b_assets", return_value={"manifest_audit": live_mf}), \
                     mock.patch.object(Path, "stat", new=_fake_stat):
                    rel = verify_release_from_runtime_paths(home, target_mode="release", model_path=m_dir, adapter_path=a_dir, trusted_manifest_path=ext_mf, source_revision=ALLOWED_REVISION)
                    clo = verify_release_from_runtime_paths(home, target_mode="research_closeout", model_path=m_dir, adapter_path=a_dir, trusted_manifest_path=ext_mf, source_revision=ALLOWED_REVISION)
                return rel, clo

            # A) 0 calls, first perception paused -> BOTH release and research_closeout DEFER with is_fault=False, NEVER allow!
            h_a = td_p / "ha"
            _r, _n, _id, _lr, lmf = _build_formal_shape_fixture(h_a, seed_gen_seq=None)
            rel_a, clo_a = _run_both(h_a, lmf)
            self.assertEqual(rel_a["verdict"], "DEFER_RELEASE_TECHNICAL_PAUSE")
            self.assertFalse(rel_a["is_fault"])
            self.assertTrue(rel_a["deferred_technical_pause"])
            self.assertFalse(rel_a["release_allowed"])
            self.assertEqual(clo_a["verdict"], "DEFER_RESEARCH_CLOSEOUT_INCOMPLETE")
            self.assertFalse(clo_a["is_fault"])
            self.assertFalse(clo_a["closeout_allowed"])

            # B) 0-token non-EOS pause retains call cost in generation_attempts/paused_zero_token_segments
            #    but does NOT count in real_formal_model_outputs; native_eos_zero_tokens stays 0!
            h_b = td_p / "hb"
            _r, _n, _id, _lr, lmf_b = _build_formal_shape_fixture(h_b, seed_gen_seq=0, zero_tok_mode="pause")
            rel_b, clo_b = _run_both(h_b, lmf_b)
            self.assertEqual(rel_b["denominators"]["generation_attempts"], 1)
            self.assertEqual(rel_b["denominators"]["paused_zero_token_segments"], 1)
            self.assertEqual(rel_b["denominators"]["real_formal_model_outputs"], 0)
            self.assertEqual(rel_b["denominators"]["native_eos_zero_tokens"], 0)
            self.assertEqual(rel_b["health_live"]["accounting"]["paused_zero_token_segments"], 1)
            self.assertEqual(rel_b["verdict"], "DEFER_RELEASE_TECHNICAL_PAUSE")
            self.assertFalse(rel_b["is_fault"])
            self.assertFalse(rel_b["release_allowed"])
            self.assertEqual(clo_b["verdict"], "DEFER_RESEARCH_CLOSEOUT_INCOMPLETE")
            self.assertFalse(clo_b["is_fault"])

            # C) Verified 0-token native EOS counted separately in BOTH denominators & health_live!
            h_c = td_p / "hc"
            _r, _n, _id, _lr, lmf_c = _build_formal_shape_fixture(h_c, seed_gen_seq=0, zero_tok_mode="native_eos")
            rel_c, _clo_c = _run_both(h_c, lmf_c)
            self.assertEqual(rel_c["denominators"]["native_eos_zero_tokens"], 1)
            self.assertEqual(rel_c["denominators"]["paused_zero_token_segments"], 0)
            self.assertEqual(rel_c["health_live"]["accounting"]["native_eos_zero_tokens"], 1)
            self.assertFalse(rel_c["release_allowed"])

            # D) Plain stub even with technical pause MUST still BLOCK release (`is_fault=True`)!
            h_s = td_p / "hs"
            rt_s = IslandInternetRuntime(h_s)
            proto = load_protocol()
            _attach_r12(rt_s, _MergingChineseBackend(td_p / "bks", max(64, int(proto.snn.n_input_features)), {}), chunk_size=8)
            eid_s = rt_s.store.record_experience(
                lane="subject", action_kind="program_snapshot_presentation", snapshot_id=None,
                url="https://www.tangshuang.net/s", title="替身", scroll_offset=0, viewport_chars=5, total_chars=10,
                visible_text="一二三四五", selected={}, unselected_candidates=[], change_status="first_visit", diff_summary="", consumed_by_subject=False,
            )
            qid_s, _ = rt_s.store.enqueue_pending_subject(original_exp_id=eid_s, action_kind="program_snapshot_presentation", title="替身", perception_text="一二三四五")
            with rt_s.store._tx():
                rt_s.store.conn.execute("UPDATE pending_subject_queue SET status='partial_pending', attempts=1, consumed_tokens=2, total_tokens=5, pause_reason='machine_wall_limit' WHERE queue_id=?", (qid_s,))
            rt_s.close()
            rel_s = verify_release_from_runtime_paths(h_s, target_mode="release")
            self.assertEqual(rel_s["verdict"], "BLOCK_RELEASE")
            self.assertTrue(rel_s["is_fault"])
            self.assertFalse(rel_s["release_allowed"])

    def test_cli_preflight_exception_summary_and_deploy_bounded_reverify(self) -> None:
        with tempfile.TemporaryDirectory(prefix="zb53_dp_") as td:
            td_p = Path(td)
            # 1) Direct CLI `deploy-preflight` on missing/corrupt bundle MUST persist `preflight_summary.json`!
            pres_err = td_p / "pf_err"
            rc_err = inet_cli.main(["deploy-preflight", "--bundle", str(td_p / "missing.tar.gz"), "--preserve-dir", str(pres_err)])
            self.assertEqual(rc_err, 2)
            self.assertTrue((pres_err / "preflight_summary.json").is_file())
            ps_err = json.loads((pres_err / "preflight_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(ps_err["ok"])
            self.assertEqual(ps_err["publish_status"], "invalid_or_error")

            tar_ok = td_p / "b.tar.gz"
            mf_ok = td_p / "b.json"
            build_deploy_bundle(out_tar=tar_ok, out_manifest=mf_ok)
            exp = ["r1.json"]
            rcs = [{"object": "r1.json", "bytes": 10, "sha256": "1" * 64}]
            rm_good = {"r1.json": {"bytes": 10, "sha256": "1" * 64}}

            # 2) Initial remote mismatch (e.g. delayed flush) triggers bounded re-verify -> succeeds on attempt 2!
            stat_n = {"n": 0}
            def _delayed_flush(_c):
                stat_n["n"] += 1
                return {} if stat_n["n"] == 1 else rm_good

            r_ok = orchestrate_remote_diagnostic_session(
                bundle_tar=tar_ok, preserve_dir=td_p / "o_delay", session_marker="s53_delay",
                host_key_policy="RejectPolicy", known_hosts_present=True, max_reconnect_attempts=3, max_hold_sec=30.0,
                run_remote_session_fn=lambda: {"diagnostic_ok": True, "expected_objects": exp, "upload_receipts": rcs, "elapsed_sec": 2.0},
                ssh_connector_fn=lambda **_k: "c",
                remote_stat_fn=_delayed_flush,
                stop_vm_fn=lambda: {"stopped": True},
            )
            self.assertTrue(r_ok["real_run_succeeded"])
            self.assertEqual(r_ok["stop_gate_verify_attempts"], 2)
            self.assertEqual(r_ok["shutdown_decision"]["action"], "normal_stop_verified")

            # 3) Persistent mismatch while reconnect stays OK NEVER leaves unhandled `reconnect_and_verify`!
            r_exh = orchestrate_remote_diagnostic_session(
                bundle_tar=tar_ok, preserve_dir=td_p / "o_perm_miss", session_marker="s53_miss",
                host_key_policy="RejectPolicy", known_hosts_present=True, max_reconnect_attempts=2, max_hold_sec=30.0,
                run_remote_session_fn=lambda: {"diagnostic_ok": True, "expected_objects": exp, "upload_receipts": rcs, "elapsed_sec": 2.0},
                ssh_connector_fn=lambda **_k: "c",
                remote_stat_fn=lambda _c: {},
                stop_vm_fn=lambda: {"stopped": True},
            )
            self.assertFalse(r_exh["real_run_succeeded"])
            self.assertEqual(r_exh["stop_gate_verify_attempts"], 2)
            self.assertEqual(r_exh["shutdown_decision"]["action"], "abort_and_reclaim_bounded_no_local_fallback")
            self.assertEqual(r_exh["shutdown_decision"]["reason"], "stop_gate_verify_exhausted_bounded_reclaim")
            self.assertTrue(r_exh["shutdown_decision"]["stop_vm"])
            self.assertFalse(r_exh["shutdown_decision"]["fallback_to_local_relay"])


if __name__ == "__main__":
    unittest.main()
