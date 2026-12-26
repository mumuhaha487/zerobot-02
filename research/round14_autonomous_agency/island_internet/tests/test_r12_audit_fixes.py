"""14 r12 regression suite (no_model_engineering_test; zero real weights, zero external calls).

Covers all four r12 defects individually and in combination:
1. Fake-formal width-32 / self-signed sibling manifest / tiny-shard / missing per-output binding
   rejected by real CLI `pre-publish --target-mode release` with distinct per-item reasons (while
   clean zero-positive engineering fixtures still allow `research_closeout` with `release_allowed=False`).
2. `hook_json` missing `matched_stop_token_id` (plus missing/bad/corrupt keys & forced_stop/abort
   contradictions) caught unconditionally; normal paused in-flight `pending_gen` segment deferred
   (NOT mislabeled orphan) while tampered/true orphans still fail; checked mid-pause & post-resume
   across HTTP and both CLI modes.
3. Mid-generation HTTP `POST /api/control/stop` passes `stopped_by_user`; `clear-stop` before resume
   (for both `pending_gen` and `partial_pending`) shows `awaiting_resume_after_control` (`alarm=False`),
   distinct from `user_control_stopped`, `normal_progressing_slice`, `pending_dispatch`, true hang,
   and `fault_halted`; `scope.run_id` matches `subject_run_id`.
4. Once-only arrival dual-process stop-read & resume-read (page B arrives ONCE while paused, zero
   compute while paused, explicit resume with NO new input serves A then B once with exact `exp_id=[1,2]`,
   skips expired/retracted, keeps manual relay receipt isolated, matches uninterrupted chunks/ranges/RNGs).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14_ROOT = PKG.parent
FREE_ROOT = R14_ROOT / "island_free_life"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(PKG), str(R14_ROOT), str(FREE_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _r12_once_only_dual_proc_worker import _MockLayer, _OnceOnlyComputeBackend, _attach  # type: ignore
from free_engine import FreeLifeRunner, FreeLifeStore, SAMPLING_NATIVE, _assoc_to_arrays, make_free_config  # type: ignore
from internet_store import InternetStore  # type: ignore
from reentry.mapping import build_shared_maps  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from release_gate_r6 import compute_health_from_home, verify_release_from_runtime_paths  # type: ignore
from runtime import IslandInternetRuntime  # type: ignore
from scene_memory import CenteredDeltaState  # type: ignore
from server import create_server  # type: ignore
from yi9b_guard import ALLOWED_REPO_ID, ALLOWED_REVISION, EXPECTED_WEIGHT_SHARDS  # type: ignore


def _sha_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_tiny_safetensors(p: Path, tensor_names: list[str] | None = None) -> None:
    names = tensor_names or ["layer.0.weight"]
    hdr = {n: {"dtype": "F32", "shape": [2], "data_offsets": [i * 8, (i + 1) * 8]} for i, n in enumerate(names)}
    hb = json.dumps(hdr).encode("utf-8")
    p.write_bytes(len(hb).to_bytes(8, "little") + hb + b"\x00" * (8 * len(names)))


def _create_stub_home(home: Path, *, run_id: str = "r12_stub") -> tuple[int, Path]:
    proto = load_protocol()
    hdim = max(64, int(proto.snn.n_input_features))
    maps = build_shared_maps(hidden_dim=hdim, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    cfg = make_free_config(
        backend_kind="test_stub_non_formal", sampling_mode=SAMPLING_NATIVE,
        model_max_ctx=256, chunk_size=64, layer_index=0, proto=proto, maps=maps,
        enable_layer18_mod=False, decode_seed=141201, noise_seed=141202, gate_seed=141203,
    )
    ident = {"backend_kind": "test_stub_non_formal", "is_formal": False, "hidden_size": hdim}
    subj = home / "subject"
    subj.mkdir(parents=True, exist_ok=True)
    fs = FreeLifeStore(subj)
    fst = fs.init_new(
        run_id=run_id, backend_kind="test_stub_non_formal", is_formal=False,
        identity=ident, config=cfg,
        snn_arrays=PlasticSNN(proto.snn, seed=proto.seeds.snn_init).state_arrays(),
        assoc_arrays=_assoc_to_arrays(CenteredDeltaState.zeros(int(proto.snn.n_neurons), hdim)),
        decode_rng_state=np.random.PCG64(141201).state,
        noise_rng_state=np.random.PCG64(141202).state,
        gate_rng_state=np.random.PCG64(141203).state,
    )
    fs.close()
    ist = InternetStore(home / "internet.sqlite3")
    ist.set_state("backend_kind", "test_stub_non_formal")
    ist.set_state("is_formal", "0")
    ist.set_state("subject_run_id", run_id)
    ist.bind_run_genesis_nonce(run_id, str(fst["run_genesis_nonce"]))
    ist.set_state("model_identity_json", json.dumps(ident))
    ist.set_state("effective_seeds_json", json.dumps({"decode_seed_init": 141201, "noise_seed_init": 141202, "gate_seed_init": 141203}))
    eid = ist.record_experience(
        lane="subject", action_kind="open_url", snapshot_id=None,
        url="https://www.tangshuang.net/r12", title="基页",
        scroll_offset=0, viewport_chars=2, total_chars=2, visible_text="你好",
        selected={}, unselected_candidates=[], change_status="new", diff_summary="",
        consumed_by_subject=False, note="base",
    )
    ist.close()
    return eid, subj / "free_life.sqlite3"


def _run_cli_pp(home: Path, stage: Path, mode: str, extra: list[str] | None = None) -> tuple[int, dict]:
    cmd = [sys.executable, "-B", "-X", "utf8", str(PKG / "cli.py"), "pre-publish", "--home", str(home), "--out", str(stage), "--target-mode", mode]
    if extra:
        cmd.extend(extra)
    pr = subprocess.run(cmd, capture_output=True, text=True)
    return pr.returncode, json.loads(pr.stdout)


def _run_once_worker(mode: str, out_dir: Path) -> dict:
    worker = HERE / "_r12_once_only_dual_proc_worker.py"
    pr = subprocess.run([sys.executable, "-B", "-X", "utf8", str(worker), mode, str(out_dir)], capture_output=True, text=True)
    if pr.returncode != 0:
        raise AssertionError(f"worker {mode} failed rc={pr.returncode}\nSTDOUT={pr.stdout}\nSTDERR={pr.stderr}")
    return json.loads(pr.stdout.strip().splitlines()[-1])


class _GenStopModel:
    def __init__(self, layers, hidden_size: int, on_step_cb=None):
        self.layers = layers
        self.hidden_size = hidden_size
        self.on_step_cb = on_step_cb
        self.gen_steps = 0

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        seq = int(input_ids.shape[1])
        prev = 0 if past_key_values is None else int(past_key_values["len"])
        h = torch.ones((1, seq, self.hidden_size), dtype=torch.float32) * 0.25
        self.layers[0](h)
        logits = torch.zeros((1, seq, 32), dtype=torch.float32)
        if seq == 1:
            self.gen_steps += 1
            if self.on_step_cb is not None:
                self.on_step_cb(self.gen_steps)
            if self.gen_steps >= 4:
                logits[0, -1, 2] = 10.0  # EOS on step 4!
            else:
                logits[0, -1, 7] = 10.0
        else:
            logits[0, -1, 7] = 10.0

        class _Out:
            pass

        o = _Out()
        o.past_key_values = {"len": prev + seq}
        o.logits = logits
        return o


class TestR12AuditFixes(unittest.TestCase):
    def test_defect1_fake_formal_fixture_blocked_with_distinct_sub_reasons(self) -> None:
        proto = load_protocol()
        evidence: dict = {}
        with tempfile.TemporaryDirectory() as td:
            r1 = Path(td)
            base = r1 / "base"
            adp = r1 / "adp"
            home = r1 / "home"
            base.mkdir()
            adp.mkdir()
            (base / "config.json").write_text(json.dumps({
                "model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 48,
                "vocab_size": 64000, "max_position_embeddings": 4096,
            }), encoding="utf-8")
            (base / "tokenizer.model").write_bytes(b"fake_tok")
            (base / "tokenizer.json").write_text("{}", encoding="utf-8")
            (base / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            wmap = {f"model.layers.{i}.weight": EXPECTED_WEIGHT_SHARDS[i] for i in range(4)}
            (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
            (base / "source_manifest.json").write_text(json.dumps({"repo_id": ALLOWED_REPO_ID, "revision": ALLOWED_REVISION}), encoding="utf-8")
            for sh in EXPECTED_WEIGHT_SHARDS:
                _write_tiny_safetensors(base / sh)
            (adp / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": ALLOWED_REPO_ID, "peft_type": "LORA"}), encoding="utf-8")
            _write_tiny_safetensors(adp / "adapter_model.safetensors", ["x.lora_A.weight", "x.lora_B.weight"])
            base_shas = {fn: _sha_file(base / fn) for fn in ("config.json", "tokenizer.model", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json", *EXPECTED_WEIGHT_SHARDS)}
            adp_shas = {fn: _sha_file(adp / fn) for fn in ("adapter_config.json", "adapter_model.safetensors")}
            # Place manifest inside home_dir AND omit independent authority_kind!
            home.mkdir()
            mf_path = home / "trusted_manifest.json"
            mf_path.write_text(json.dumps({
                "manifest_kind": "zerobot02_formal_asset_manifest_v1",
                "expected_base_name_or_path": ALLOWED_REPO_ID,
                "expected_base_model_type": "llama",
                "expected_hidden_size": 4096,
                "expected_num_hidden_layers": 48,
                "expected_vocab_size": 64000,
                "revision": ALLOWED_REVISION,
                "adapter_name": "v18",
                "base_files_sha256": base_shas,
                "adapter_files_sha256": adp_shas,
            }), encoding="utf-8")
            mf_sha = _sha_file(mf_path)

            hdim = 32
            maps = build_shared_maps(hidden_dim=hdim, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
            cfg = make_free_config(
                backend_kind="formal_yi15_9b_nf4_v18", sampling_mode=SAMPLING_NATIVE,
                model_max_ctx=256, chunk_size=64, layer_index=0, proto=proto, maps=maps,
                enable_layer18_mod=False, decode_seed=1, noise_seed=2, gate_seed=3,
            )
            ident = {
                "backend_kind": "formal_yi15_9b_nf4_v18", "is_formal": True,
                "repo_id": ALLOWED_REPO_ID, "revision": ALLOWED_REVISION,
                "active_adapters": ["v18"], "verified_on_loaded_object": True,
                "is_loaded_in_4bit": True,
                "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "bfloat16"},
                "manifest_sha256": mf_sha, "base_files_sha256": base_shas, "adapter_files_sha256": adp_shas,
            }
            subj = home / "subject"
            subj.mkdir()
            fs = FreeLifeStore(subj)
            fs.init_new(
                run_id="fake_formal_32", backend_kind="formal_yi15_9b_nf4_v18", is_formal=True,
                identity=ident, config=cfg,
                snn_arrays=PlasticSNN(proto.snn, seed=proto.seeds.snn_init).state_arrays(),
                assoc_arrays=_assoc_to_arrays(CenteredDeltaState.zeros(int(proto.snn.n_neurons), hdim)),
                decode_rng_state=np.random.PCG64(1).state,
                noise_rng_state=np.random.PCG64(2).state,
                gate_rng_state=np.random.PCG64(3).state,
            )
            fs.close()
            ist = InternetStore(home / "internet.sqlite3")
            ist.set_state("backend_kind", "formal_yi15_9b_nf4_v18")
            ist.set_state("is_formal", "1")
            ist.set_state("subject_run_id", "fake_formal_32")
            ist.set_state("model_identity_json", json.dumps(ident))
            ist.set_state("effective_seeds_json", json.dumps({"decode_seed_init": 1, "noise_seed_init": 2, "gate_seed_init": 3}))
            ist.record_model_output(
                gen_seq=0, model_kind="formal_yi15_9b_nf4_v18", is_formal=True,
                decision_source="quiet", finish_reason="eos", tokens_count=1, active_ctx_tokens=1,
                perceived_exp_ids=[], raw_text="伪", context_scope={
                    "prev_ids_len": 0, "total_token_ids_len": 1,
                    "total_token_ids_sha256": _sha_text(json.dumps([64001])),
                    "full_decoded_exact": "伪", "full_decoded_exact_sha256": _sha_text("伪"),
                    "stop_cause": "native_eos", "matched_stop_token_id": 2,
                    "stop_source": "tokenizer_eos_token_id", "forced_stop": False,
                    "stop_token_ids_snapshot": [2], "model_kind": "formal_yi15_9b_nf4_v18", "is_formal": True,
                },
            )
            ist.close()
            sc = sqlite3.connect(str(subj / "free_life.sqlite3"))
            sc.execute("UPDATE meta SET value_text='1' WHERE key='next_gen_seq'")
            sc.execute(
                "INSERT INTO utterances(gen_seq, started_utc, finished_utc, decision_source, sampling_mode, finish_reason, resumed_from_pause, prefix_len_tokens, output_token_ids_json, raw_output_text, private_text, channel_status, channel_reason, writeback_count, elapsed_sec, hook_json) "
                "VALUES(0, '2026-12-25T10:00:00Z', '2026-12-25T10:00:01Z', 'quiet', ?, 'eos', 0, 0, '[64001]', '伪', '伪', 'private_only', 'ok', 1, 0.1, ?)",
                (SAMPLING_NATIVE, json.dumps({"matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False})),
            )
            sc.commit(); sc.close()

            stage = r1 / "stage_rel"
            rc, rep = _run_cli_pp(home, stage, "release", ["--model-path", str(base), "--adapter-path", str(adp), "--trusted-manifest", str(mf_path)])
            self.assertEqual(rc, 3)
            self.assertFalse(stage.exists())
            self.assertFalse(rep["release_allowed"])
            self.assertFalse(rep["real_machine_release_allowed"])
            self.assertEqual(rep["denominators"]["real_formal_model_outputs"], 0)
            issues = "\n".join(rep["integrity_issues"])
            for expected in (
                "manifest_inside_home_dir",
                # r13 contract update (r12 original frozen in audit_r13_14/frozen_r12_backup):
                # self-filled authority_kind replaced by sealed independent baseline & recomputable load attestation.
                "manifest_fails_independent_sealed_baseline",
                "manifest_target_version_not_v18",
                "manifest_expected_slot_not_soul",
                "synthetic_tiny_base_shards",
                "synthetic_tiny_adapter_weights",
                "running_entity_hidden_dim_mismatch:(",
                "formal_identity_dims_missing_or_wrong",
                "formal_compute_dtype_not_float16",
                "missing_or_non_cuda_param_devices",
                "missing_load_instance_attestations",
                "formal_output_missing_or_wrong_load_instance_binding",
                "formal_output_missing_or_wrong_scope_run_id",
                "formal_output_revision_or_adapter_binding_missing",
                "formal_utterance_token_id_out_of_vocab",
            ):
                self.assertIn(expected, issues, f"missing distinct reason: {expected}\nissues={issues}")
            evidence["fake_formal_release"] = {"rc": rc, "verdict": rep["verdict"], "issues": rep["integrity_issues"], "real_machine_checks": rep["real_machine_checks"]}
        _append_r12_out("defect1_fake_formal", evidence)

    def test_defect2_hook_missing_keys_and_valid_inflight_pause_vs_true_orphan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_ev: dict = {}

            # 2a) hook_json variants (missing matched_stop_token_id w/ abort, missing keys, bad types, corrupt JSON)
            hook_cases = [
                ("missing_mtok_with_abort", json.dumps({"stop_source": "abort", "forced_stop": True}), ("hook_eos_missing_keys", "cross_db_hook_eos_mismatch", "hook_eos_contradicts_finish_reason")),
                ("missing_forced_stop", json.dumps({"matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id"}), ("hook_eos_missing_keys",)),
                ("bad_value_types", json.dumps({"matched_stop_token_id": "2", "stop_source": "", "forced_stop": "false"}), ("hook_eos_bad_value",)),
                ("corrupt_json", "{not_json", ("hook_json_corrupt",)),
            ]
            for cname, hjson, exp_tokens in hook_cases:
                h = root / f"hook_{cname}"
                _eid, sdb = _create_stub_home(h, run_id=f"hk_{cname}")
                ist = InternetStore(h / "internet.sqlite3")
                ist.record_model_output(
                    gen_seq=0, model_kind="test_stub_non_formal", is_formal=False, decision_source="q",
                    finish_reason="eos", tokens_count=1, active_ctx_tokens=1, perceived_exp_ids=[], raw_text="好",
                    context_scope={"prev_ids_len": 0, "total_token_ids_len": 1, "total_token_ids_sha256": _sha_text(json.dumps([5])), "full_decoded_exact": "好", "full_decoded_exact_sha256": _sha_text("好"), "stop_cause": "native_eos", "matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False, "stop_token_ids_snapshot": [2], "model_kind": "test_stub_non_formal", "is_formal": False, "run_id": f"hk_{cname}"},
                )
                ist.close()
                sc = sqlite3.connect(str(sdb))
                sc.execute("UPDATE meta SET value_text='1' WHERE key='next_gen_seq'")
                sc.execute(
                    "INSERT INTO utterances(gen_seq, started_utc, finished_utc, decision_source, sampling_mode, finish_reason, resumed_from_pause, prefix_len_tokens, output_token_ids_json, raw_output_text, private_text, channel_status, channel_reason, writeback_count, elapsed_sec, hook_json) "
                    "VALUES(0, '2026-12-25T10:00:00Z', '2026-12-25T10:00:01Z', 'q', ?, 'eos', 0, 0, '[5]', '好', '好', 'private_only', 'ok', 1, 0.1, ?)",
                    (SAMPLING_NATIVE, hjson),
                )
                sc.commit(); sc.close()
                rc_c, rep_c = _run_cli_pp(h, root / f"st_c_{cname}", "research_closeout")
                rc_r, rep_r = _run_cli_pp(h, root / f"st_r_{cname}", "release")
                self.assertEqual(rc_c, 3, cname)
                self.assertEqual(rc_r, 3, cname)
                self.assertFalse(rep_c["closeout_allowed"], cname)
                self.assertFalse(rep_r["release_allowed"], cname)
                joined = "\n".join(rep_c["integrity_issues"])
                for tok in exp_tokens:
                    self.assertIn(tok, joined, f"{cname}: missing {tok} in {joined}")
                out_ev[cname] = {"closeout_rc": rc_c, "release_rc": rc_r, "issues": rep_c["integrity_issues"]}

            # 2b) Valid normal wall-limit in-flight paused segment -> DEFERRED (NOT orphan!), tampered -> TRUE orphan!
            h_inf = root / "inflight_ok"
            _eid, sdb_i = _create_stub_home(h_inf, run_id="inf_ok")
            ist_i = InternetStore(h_inf / "internet.sqlite3")
            ist_i.record_model_output(
                gen_seq=0, model_kind="test_stub_non_formal", is_formal=False, decision_source="q",
                finish_reason="machine_wall_limit", tokens_count=2, active_ctx_tokens=2, perceived_exp_ids=[], raw_text="暂",
                context_scope={"prev_ids_len": 0, "total_token_ids_len": 2, "total_token_ids_sha256": _sha_text(json.dumps([5, 6])), "full_decoded_exact": "暂", "full_decoded_exact_sha256": _sha_text("暂"), "stop_cause": "machine_wall_limit", "matched_stop_token_id": None, "stop_source": "machine_wall_limit", "forced_stop": True, "stop_token_ids_snapshot": [2], "model_kind": "test_stub_non_formal", "is_formal": False, "run_id": "inf_ok"},
            )
            ist_i.close()
            sc_i = sqlite3.connect(str(sdb_i))
            sc_i.execute("UPDATE meta SET value_text='machine_wall_limit' WHERE key='run_state'")
            sc_i.execute("UPDATE meta SET value_text=? WHERE key='pending_generation_json'", (json.dumps({"gen_seq": 0, "emitted_token_ids": [5, 6], "pause_reason": "machine_wall_limit", "matched_stop_token_id": None, "stop_source": "machine_wall_limit", "forced_stop": True}),))
            sc_i.commit(); sc_i.close()

            rc_ic, rep_ic = _run_cli_pp(h_inf, root / "st_ic", "research_closeout")
            rc_ir, rep_ir = _run_cli_pp(h_inf, root / "st_ir", "release")
            # r13 contract update (r12 original frozen in audit_r13_14/frozen_r12_backup):
            # valid in-flight pause is NOT orphan AND MUST defer closeout without writing a success report!
            self.assertEqual(rc_ic, 3, rep_ic["integrity_issues"])
            self.assertEqual(rep_ic["verdict"], "DEFER_RESEARCH_CLOSEOUT_INCOMPLETE")
            self.assertFalse(rep_ic["is_fault"])
            self.assertFalse(rep_ic["closeout_allowed"])
            self.assertFalse(rep_ic["release_allowed"])
            self.assertFalse((root / "st_ic").exists())
            self.assertEqual(rep_ic["in_flight_pending_gen_seqs"], [0])
            self.assertNotIn("orphan_model_output_missing_utterance", "\n".join(rep_ic["integrity_issues"]))
            self.assertEqual(rc_ir, 3)
            self.assertEqual(rep_ir["health_live"]["inference_progress_status"], "normal_progressing_slice")
            self.assertFalse(rep_ir["health_live"]["alarm"])
            out_ev["inflight_ok"] = {"closeout_rc": rc_ic, "release_rc": rc_ir, "in_flight": rep_ic["in_flight_pending_gen_seqs"], "health": rep_ir["health_live"]["inference_progress_status"]}

            # Tampered in-flight (different emitted_token_ids SHA!) -> MUST be caught as true orphan!
            h_bad = root / "inflight_tampered"
            shutil.copytree(h_inf, h_bad)
            sc_b = sqlite3.connect(str(h_bad / "subject" / "free_life.sqlite3"))
            sc_b.execute("UPDATE meta SET value_text=? WHERE key='pending_generation_json'", (json.dumps({"gen_seq": 0, "emitted_token_ids": [5, 99], "pause_reason": "machine_wall_limit", "matched_stop_token_id": None, "stop_source": "machine_wall_limit", "forced_stop": True}),))
            sc_b.commit(); sc_b.close()
            rc_bc, rep_bc = _run_cli_pp(h_bad, root / "st_bc", "research_closeout")
            self.assertEqual(rc_bc, 3)
            self.assertIn("orphan_model_output_missing_utterance:gen_0", rep_bc["integrity_issues"])
            out_ev["inflight_tampered"] = {"closeout_rc": rc_bc, "issues": rep_bc["integrity_issues"]}
        _append_r12_out("defect2_hook_and_inflight", out_ev)

    def test_defect3_http_mid_gen_stop_clear_stop_and_resume_with_scope_run_id(self) -> None:
        proto = load_protocol()
        hdim = max(64, int(proto.snn.n_input_features))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "http_stop"
            home = d / "home"
            rt = IslandInternetRuntime(home, rng_seed=1412333)
            srv, tok = create_server(rt, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                def _post(path: str) -> dict:
                    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=b"{}", headers={"Content-Type": "application/json", "X-Island-Token": tok}, method="POST")
                    return json.loads(urllib.request.urlopen(req, timeout=5).read().decode("utf-8"))

                def _health() -> dict:
                    return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5).read().decode("utf-8"))

                def _stop_on_step2(step: int) -> None:
                    if step == 2:
                        _post("/api/control/stop")

                be = _OnceOnlyComputeBackend(d, hdim)
                be.model = _GenStopModel(be.layers, hdim, on_step_cb=_stop_on_step2)  # type: ignore[assignment]
                _attach(rt, be, chunk_size=16)
                rt._runner.perceive_external_text("seed_text", label="seed", event_id="ev0")  # type: ignore[union-attr]
                gen1 = rt._run_and_record_generation(decision_source="quiet", per_gen_wall_sec=30.0)
                self.assertEqual(gen1["finish_reason"], "stopped_by_user")
                self.assertEqual(gen1["stop_source"], "stopped_by_user")
                # Mid-stop: HTTP health shows user_control_stopped (alarm=False), NOT orphan!
                h_mid = _health()
                self.assertEqual(h_mid["inference_progress_status"], "user_control_stopped")
                self.assertFalse(h_mid["alarm"])
                rc_mid, rep_mid = _run_cli_pp(home, d / "st_mid", "research_closeout")
                # r13 contract update (r12 original frozen in audit_r13_14/frozen_r12_backup):
                # mid-stop defers closeout without writing a success report (NOT orphan, NOT fault).
                self.assertEqual(rc_mid, 3, rep_mid["integrity_issues"])
                self.assertEqual(rep_mid["verdict"], "DEFER_RESEARCH_CLOSEOUT_INCOMPLETE")
                self.assertFalse(rep_mid["is_fault"])
                self.assertFalse((d / "st_mid").exists())
                self.assertEqual(rep_mid["in_flight_pending_gen_seqs"], [0])

                # Clear stop BEFORE resuming -> awaiting_resume_after_control (alarm=False!)
                _post("/api/control/clear-stop")
                h_clr = _health()
                self.assertEqual(h_clr["inference_progress_status"], "awaiting_resume_after_control")
                self.assertFalse(h_clr["alarm"])

                # Resume to EOS -> scope.run_id matches subject_run_id, utterances complete, no in-flight!
                gen2 = rt.resume_pending_generation(per_gen_wall_sec=30.0)
                self.assertEqual(gen2["status"], "resumed_pending_generation")
                self.assertEqual(gen2["generation"]["finish_reason"], "eos")
                rows = rt.store.conn.execute("SELECT context_scope_json FROM model_outputs ORDER BY output_id ASC").fetchall()
                run_ids = [json.loads(r["context_scope_json"])["run_id"] for r in rows]
                self.assertEqual(run_ids, ["r12_once_only_dual_proc", "r12_once_only_dual_proc"])
                rc_fin, rep_fin = _run_cli_pp(home, d / "st_fin", "research_closeout")
                self.assertEqual(rc_fin, 0, rep_fin["integrity_issues"])
                self.assertEqual(rep_fin["in_flight_pending_gen_seqs"], [])

                # Check pending_dispatch & true unexcused hang states
                rt.store.enqueue_pending_subject(original_exp_id=rt.store.record_experience(lane="subject", action_kind="open_url", snapshot_id=None, url="https://www.tangshuang.net/q", title="q", scroll_offset=0, viewport_chars=1, total_chars=1, visible_text="x", selected={}, unselected_candidates=[], change_status="new", diff_summary=""), action_kind="open_url", title="q", perception_text="x")
                h_pd = _health()
                self.assertEqual(h_pd["inference_progress_status"], "pending_dispatch")
                self.assertFalse(h_pd["alarm"])

                # Unexcused partial_pending (no pause_reason, no control flag) MUST alarm!
                rt.store.conn.execute("UPDATE pending_subject_queue SET status='partial_pending', consumed_tokens=1, total_tokens=4, pause_reason=''")
                rt.store.conn.commit()
                h_hang = _health()
                self.assertTrue(h_hang["alarm"])
                self.assertEqual(h_hang["inference_progress_status"], "stalled_after_last_ok")

                _append_r12_out("defect3_http_stop_and_health", {
                    "gen1_finish": gen1["finish_reason"],
                    "health_mid_stop": h_mid["inference_progress_status"],
                    "health_after_clear_stop": h_clr["inference_progress_status"],
                    "mid_in_flight": rep_mid["in_flight_pending_gen_seqs"],
                    "post_resume_in_flight": rep_fin["in_flight_pending_gen_seqs"],
                    "scope_run_ids": run_ids,
                    "health_pending_dispatch": h_pd["inference_progress_status"],
                    "health_unexcused_partial_pending": {"status": h_hang["inference_progress_status"], "alarm": h_hang["alarm"]},
                })
            finally:
                srv.shutdown()
                srv.server_close()
                rt.close()

    def test_defect4_once_only_arrival_dual_process_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            u = _run_once_worker("uninterrupted", root / "unint")
            p1 = _run_once_worker("p1", root / "dp")
            p2 = _run_once_worker("p2", root / "dp")

            self.assertNotEqual(p1["pid"], p2["pid"])
            # P1: A paused at 4/15; B arrived ONCE while paused & stayed queued (zero compute!); relay isolated!
            self.assertEqual(p1["ev_a"]["consumed_tokens_cursor"], 4)
            self.assertTrue(p1["ev_b"]["queued_while_paused"])
            self.assertEqual(p1["health_while_paused"]["inference_progress_status"], "user_control_paused")
            self.assertFalse(p1["health_while_paused"]["alarm"])
            self.assertEqual(p1["snap"]["decision_invocations"], 0)
            self.assertTrue(p1["relay"]["not_consumed_by_9b"])
            # P2: before resume (right after clear_pause), NO false alarm!
            self.assertEqual(p2["health_before_resume"]["inference_progress_status"], "awaiting_resume_after_control")
            self.assertFalse(p2["health_before_resume"]["alarm"])
            # P2: resumed A then served B ONCE with NO new input, exact exp_ids [1, 2], skipped expired & retracted!
            self.assertEqual(p2["qd"]["consumed_exp_ids"], [1, 2])
            self.assertEqual([s["reason"] for s in p2["qd"]["skipped"]], ["stale_expired", "retracted"])
            self.assertEqual(p2["kv_rebuild_chunks"], p1["chunks"])
            self.assertEqual(p1["chunks"] + p2["chunks"], u["chunks"])
            us, ps = u["snap"], p2["snap"]
            self.assertEqual(ps["exp_token_spans"], us["exp_token_spans"])
            self.assertEqual([s["exp_id"] for s in ps["exp_token_spans"]], [1, 2])
            self.assertEqual(ps["w_rec_sha"], us["w_rec_sha"])
            self.assertEqual(ps["m_mat_sha"], us["m_mat_sha"])
            self.assertAlmostEqual(ps["nbar"], us["nbar"], places=12)
            self.assertEqual(ps["decode_rng"], us["decode_rng"])
            self.assertEqual(ps["noise_rng"], us["noise_rng"])
            self.assertEqual(ps["gate_rng"], us["gate_rng"])
            self.assertEqual(ps["decision_invocations"], us["decision_invocations"])
            # Every model_output carries matching scope.run_id (non-empty!)
            for mo in ps["model_outputs"]:
                self.assertEqual(mo["scope_run_id"], "r12_once_only_dual_proc")
            # Manual relay never entered subject experience_events!
            self.assertFalse(any("R12-MANUAL-DIAG" in e["title"] for e in ps["experience_events"] if e["lane"] == "subject"))
            _append_r12_out("defect4_once_only_dual_proc", {
                "p1_pid": p1["pid"], "p2_pid": p2["pid"],
                "p1_chunks": p1["chunks"], "p2_kv_rebuild_chunks": p2["kv_rebuild_chunks"], "p2_resumed_chunks": p2["chunks"],
                "uninterrupted_chunks": u["chunks"],
                "consumed_exp_ids": p2["qd"]["consumed_exp_ids"],
                "skipped": p2["qd"]["skipped"],
                "exp_token_spans": ps["exp_token_spans"],
                "health_while_paused": p1["health_while_paused"]["inference_progress_status"],
                "health_before_resume": p2["health_before_resume"]["inference_progress_status"],
                "scope_run_ids": [m["scope_run_id"] for m in ps["model_outputs"]],
            })


def _append_r12_out(section: str, payload: dict) -> None:
    out_p = os.environ.get("ZB_R12_OUT")
    if not out_p:
        return
    p = Path(out_p)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    data[section] = payload
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
