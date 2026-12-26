"""14 r13 regression suite (no_model_engineering_test; zero real weights, GPU, or network).

Covers all six r13 defects and requested controls:
1. Recomputable load-instance attestation & per-output binding (rejects bare `real_hardware_verified=True`),
   transient VRAM telemetry separated from invariant identity so restart succeeds while preserving prior ownership.
2. Sealed independent baseline (Git blob SHA-1 OID vs LFS content SHA-256 distinguished, gaps exposed,
   self-filled `authority_kind` rejected identically pre-startup and at acceptance).
3. Health progress tracking: advancing multi-slice generation (4 slices, no new input) never triggers
   `stalled_after_last_ok`; queue waiting separated from true no-progress stall; controls for user control,
   true no-progress (3 stuck slices), and first request unserved.
4. Three-way outcome (`incomplete` / `fault` / `complete`) for BOTH `research_closeout` and `release`:
   all four in-flight states defer without writing a success report; perception 4/27 zero-call is NOT fault;
   pause NEVER masks a real fault; finished zero-positive silence closes out cleanly.
5. `hook_json` validation rejects NULL / empty / whitespace / JSON `null` / list / int / string / corrupt JSON
   on BOTH `release` and `research_closeout` and the stop/IO gate; valid normal control passes closeout.
6. Structured queue dedup replaces note `LIKE` residue (retracted + expired + consumed -> 0 active, 2 cancelled,
   0 failed; HTTP == CLI), and user pause/stop blocks project `browse_url`/`search_public`/`refresh_sources`/
   `serendipity_encounter` before AND after restart while keeping manual diagnostics isolated and preserving
   already-arrived in-flight content.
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

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
R14_ROOT = PKG.parent
FREE_ROOT = R14_ROOT / "island_free_life"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(PKG), str(R14_ROOT), str(FREE_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from free_engine import (  # type: ignore
    FreeLifeStore,
    SAMPLING_NATIVE,
    TRANSIENT_ID_KEYS,
    _assoc_to_arrays,
    canonical_identity,
    canonical_sha256,
    make_free_config,
)
from independent_baseline_yi9b_v18 import (  # type: ignore
    BASELINE_GAPS,
    BASELINE_ID,
    BASELINE_SHA256,
    git_blob_oid_file,
    verify_assets_against_independent_baseline,
    verify_manifest_against_independent_baseline,
)
from internet_store import InternetStore  # type: ignore
from model_bridge import require_formal_yi9b_assets  # type: ignore
from reentry.mapping import build_shared_maps  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from release_gate_r6 import (  # type: ignore
    compute_health_from_home,
    evaluate_release_manifest,
    run_startup_preflight_gate,
    verify_release_from_runtime_paths,
)
from runtime import IslandInternetRuntime  # type: ignore
from scene_memory import CenteredDeltaState  # type: ignore
from server import create_server  # type: ignore
from yi9b_guard import (  # type: ignore
    ALLOWED_REPO_ID,
    ALLOWED_REVISION,
    DisallowedBackboneError,
    EXPECTED_WEIGHT_SHARDS,
    compute_invariant_runtime_proof_sha256,
    compute_load_attestation_sha256,
    verify_loaded_runtime_object,
)


def _sha_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _append_r13_out(section: str, payload: dict) -> None:
    out_p = os.environ.get("ZB_R13_OUT")
    if not out_p:
        return
    p = Path(out_p)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    data[section] = payload
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_tiny_safetensors(p: Path, names: list[str] | None = None) -> None:
    ns = names or ["layer.0.weight"]
    hdr = {n: {"dtype": "F32", "shape": [2], "data_offsets": [i * 8, (i + 1) * 8]} for i, n in enumerate(ns)}
    hb = json.dumps(hdr).encode("utf-8")
    p.write_bytes(len(hb).to_bytes(8, "little") + hb + b"\x00" * (8 * len(ns)))


def _create_stub_home(home: Path, *, run_id: str = "r13_stub", is_formal: bool = False, hdim: int | None = None, ident_extra: dict | None = None) -> tuple[int, Path, str]:
    proto = load_protocol()
    hd = hdim if hdim is not None else max(64, int(proto.snn.n_input_features))
    bkind = "formal_yi15_9b_nf4_v18" if is_formal else "test_stub_non_formal"
    maps = build_shared_maps(hidden_dim=hd, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    cfg = make_free_config(
        backend_kind=bkind, sampling_mode=SAMPLING_NATIVE,
        model_max_ctx=256, chunk_size=64, layer_index=0, proto=proto, maps=maps,
        enable_layer18_mod=False, decode_seed=141301, noise_seed=141302, gate_seed=141303,
    )
    ident: dict = {"backend_kind": bkind, "is_formal": is_formal, "hidden_size": hd}
    if ident_extra:
        ident.update(ident_extra)
    subj = home / "subject"
    subj.mkdir(parents=True, exist_ok=True)
    fs = FreeLifeStore(subj)
    st = fs.init_new(
        run_id=run_id, backend_kind=bkind, is_formal=is_formal,
        identity=ident, config=cfg,
        snn_arrays=PlasticSNN(proto.snn, seed=proto.seeds.snn_init).state_arrays(),
        assoc_arrays=_assoc_to_arrays(CenteredDeltaState.zeros(int(proto.snn.n_neurons), hd)),
        decode_rng_state=np.random.PCG64(141301).state,
        noise_rng_state=np.random.PCG64(141302).state,
        gate_rng_state=np.random.PCG64(141303).state,
    )
    id_sha = str(st["identity_sha256"])
    fs.close()
    ist = InternetStore(home / "internet.sqlite3")
    ist.set_state("backend_kind", bkind)
    ist.set_state("is_formal", "1" if is_formal else "0")
    ist.set_state("subject_run_id", run_id)
    ist.bind_run_genesis_nonce(run_id, str(st["run_genesis_nonce"]))
    ist.set_state("model_identity_json", json.dumps(ident))
    ist.set_state("effective_seeds_json", json.dumps({"decode_seed_init": 141301, "noise_seed_init": 141302, "gate_seed_init": 141303}))
    eid = ist.record_experience(
        lane="subject", action_kind="open_url", snapshot_id=None,
        url="https://www.tangshuang.net/r13", title="基页",
        scroll_offset=0, viewport_chars=2, total_chars=2, visible_text="你好",
        selected={}, unselected_candidates=[], change_status="new", diff_summary="",
        consumed_by_subject=False, note="base",
    )
    ist.close()
    return eid, subj / "free_life.sqlite3", id_sha


def _add_eos_row(home: Path, sdb: Path, *, gen_seq: int, hook_sql_val: object, run_id: str, is_formal: bool = False, extra_scope: dict | None = None, tid: int = 5) -> None:
    bkind = "formal_yi15_9b_nf4_v18" if is_formal else "test_stub_non_formal"
    ist = InternetStore(home / "internet.sqlite3")
    scope = {
        "prev_ids_len": 0, "total_token_ids_len": 1,
        "total_token_ids_sha256": _sha_text(json.dumps([tid])),
        "full_decoded_exact": "好", "full_decoded_exact_sha256": _sha_text("好"),
        "stop_cause": "native_eos", "matched_stop_token_id": 2,
        "stop_source": "tokenizer_eos_token_id", "forced_stop": False,
        "stop_token_ids_snapshot": [2], "model_kind": bkind,
        "is_formal": is_formal, "run_id": run_id,
    }
    if extra_scope:
        scope.update(extra_scope)
    ist.record_model_output(
        gen_seq=gen_seq, model_kind=bkind, is_formal=is_formal, decision_source="q",
        finish_reason="eos", tokens_count=1, active_ctx_tokens=1, perceived_exp_ids=[], raw_text="好",
        context_scope=scope,
    )
    ist.close()
    sc = sqlite3.connect(str(sdb))
    try:
        sc.execute("UPDATE meta SET value_text=? WHERE key='next_gen_seq'", (str(gen_seq + 1),))
        sc.execute("UPDATE meta SET value_text=? WHERE key='total_tokens_generated'", (str(gen_seq + 1),))
        sc.execute(
            "INSERT INTO utterances(gen_seq, started_utc, finished_utc, decision_source, sampling_mode, finish_reason, resumed_from_pause, prefix_len_tokens, output_token_ids_json, raw_output_text, private_text, channel_status, channel_reason, writeback_count, elapsed_sec, hook_json) "
            "VALUES(?, '2026-12-25T10:00:00Z', '2026-12-25T10:00:01Z', 'q', ?, 'eos', 0, 0, ?, '好', '好', 'private_only', 'ok', 1, 0.1, ?)",
            (gen_seq, SAMPLING_NATIVE, json.dumps([tid]), hook_sql_val),
        )
        sc.commit()
    finally:
        sc.close()


def _cli_pp(home: Path, stage: Path, mode: str, extra: list[str] | None = None) -> tuple[int, dict]:
    cmd = [sys.executable, "-B", "-X", "utf8", str(PKG / "cli.py"), "pre-publish", "--home", str(home), "--out", str(stage), "--target-mode", mode]
    if extra:
        cmd.extend(extra)
    pr = subprocess.run(cmd, capture_output=True, text=True)
    return pr.returncode, json.loads(pr.stdout)


def _make_contract_load_rec(*, load_id: str, run_id: str, mode: str, id_sha: str, vram_mb: float, overrides: dict | None = None, ra_overrides: dict | None = None) -> dict:
    ra: dict = {
        "model_type": "llama",
        "hidden_size": 4096,
        "num_hidden_layers": 48,
        "vocab_size": 64000,
        "active_adapters": ["v18"],
        "is_loaded_in_4bit": True,
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "float16",
            "nf4_verified": True,
        },
        "param_dtypes": ["torch.float16", "torch.uint8"],
        "param_devices": ["cuda:0"],
        "trainable_tensors": 0,
        "total_param_count": 1000,
        "lora_param_count": 672,
        "linear4bit_module_count": 336,
        "named_parameters_inspected": True,
        "model_eval": True,
        "cuda_available": True,
        "cuda_device_name": "Tesla T4",
    }
    if ra_overrides:
        ra.update(ra_overrides)
    ra["invariant_runtime_proof_sha256"] = compute_invariant_runtime_proof_sha256(ra)
    rec: dict = {
        "proof_schema": "zb02_load_attestation_v2",
        "load_instance_id": load_id,
        "run_id": run_id,
        "run_genesis_nonce": "a" * 32,
        "loaded_utc": "2026-12-25T18:00:00Z",
        "pid": 12345,
        "mode": mode,
        "repo_id": ALLOWED_REPO_ID,
        "revision": ALLOWED_REVISION,
        "baseline_id": BASELINE_ID,
        "baseline_sha256": BASELINE_SHA256,
        "manifest_sha256": "a" * 64,
        "base_files_sha256": {},
        "adapter_files_sha256": {},
        "model_identity_sha256": id_sha,
        "invariant_runtime_proof_sha256": ra["invariant_runtime_proof_sha256"],
        "runtime_attestation": ra,
        "transient_telemetry": {"allocated_mb": vram_mb, "max_allocated_mb": vram_mb + 12.5},
    }
    if overrides:
        rec.update(overrides)
    rec["attestation_sha256"] = compute_load_attestation_sha256(rec)
    return rec


class TestR13AuditFixes(unittest.TestCase):
    def test_r13_defect1_attestation_restart_and_transient_separation(self) -> None:
        ev: dict = {}
        # 1a) Transient VRAM keys stripped from canonical identity; restart succeeds despite VRAM drift
        id1 = {"repo_id": ALLOWED_REPO_ID, "hidden_size": 4096, "cuda_memory_allocated_mb": 5120.1, "load_instance_id": "load_1"}
        id2 = {"repo_id": ALLOWED_REPO_ID, "hidden_size": 4096, "cuda_memory_allocated_mb": 6042.8, "load_instance_id": "load_2"}
        self.assertIn("cuda_memory_allocated_mb", TRANSIENT_ID_KEYS)
        self.assertEqual(canonical_identity(id1), canonical_identity(id2))
        self.assertEqual(canonical_sha256(canonical_identity(id1)), canonical_sha256(canonical_identity(id2)))

        # 1b) model_entry.py does not emit cuda_memory_allocated_mb inside identity()
        me_src = (SNN_ROOT / "reentry" / "model_entry.py").read_text(encoding="utf-8")
        ident_block = me_src.split("def identity(self)", 1)[1].split("def cuda_telemetry(self)", 1)[0]
        self.assertNotIn("cuda_memory_allocated_mb", ident_block)

        # 1c) verify_loaded_runtime_object measures named_parameters / modules / training / torch.cuda
        class _Param:
            def __init__(self, dev: str, dtype: str, grad: bool = False):
                self.device = dev
                self.dtype = dtype
                self.requires_grad = grad

        class _Linear4bit:
            pass

        class _QCfg:
            load_in_4bit = True
            bnb_4bit_quant_type = "nf4"
            bnb_4bit_use_double_quant = True
            bnb_4bit_compute_dtype = "float16"

        class _Cfg:
            model_type = "llama"
            hidden_size = 4096
            num_hidden_layers = 48
            vocab_size = 64000
            quantization_config = _QCfg()

        class _LiveModel:
            config = _Cfg()
            active_adapters = ["v18"]
            peft_config = {"v18": object()}
            disable_adapter = False
            is_loaded_in_4bit = True
            training = False

            def named_parameters(self):
                return [("base.q_proj.weight", _Param("cuda:0", "torch.uint8")), ("base.q_proj.lora_A.v18.weight", _Param("cuda:0", "torch.float16"))]

            def modules(self):
                return [_Linear4bit()]

        class _Tok:
            chat_template = None
            init_kwargs: dict = {}

        class _FakeCuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def get_device_name(_i):
                return "Tesla T4"

        class _FakeTorch:
            cuda = _FakeCuda()

        lc = verify_loaded_runtime_object(model=_LiveModel(), tokenizer=_Tok(), expected_adapter="v18", require_nf4=True, expected_compute_dtype="float16", torch_mod=_FakeTorch())
        self.assertEqual(lc["lora_param_count"], 1)
        self.assertEqual(lc["linear4bit_module_count"], 1)
        self.assertTrue(lc["model_eval"])
        self.assertTrue(lc["cuda_available"])
        self.assertEqual(lc["cuda_device_name"], "Tesla T4")
        self.assertEqual(lc["invariant_runtime_proof_sha256"], compute_invariant_runtime_proof_sha256(lc))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1d) Bare real_hardware_verified=True without load_instances MUST be rejected!
            h_bare = root / "bare_flag"
            formal_ident = {
                "backend_kind": "formal_yi15_9b_nf4_v18", "is_formal": True,
                "repo_id": ALLOWED_REPO_ID, "revision": ALLOWED_REVISION,
                "hidden_size": 4096, "num_hidden_layers": 48, "vocab_size": 64000,
                "active_adapters": ["v18"], "verified_on_loaded_object": True,
                "is_loaded_in_4bit": True, "real_hardware_verified": True,
                "quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "float16"},
                "param_devices": ["cuda:0"],
            }
            _eid, sdb_b, _id_sha = _create_stub_home(h_bare, run_id="bare_run", is_formal=True, hdim=4096, ident_extra=formal_ident)
            rep_bare = verify_release_from_runtime_paths(h_bare, target_mode="release")
            self.assertFalse(rep_bare["real_machine_checks"]["real_gpu_attestation_ok"])
            self.assertIn("unverified_bare_real_hardware_flag_rejected", rep_bare["integrity_issues"])
            self.assertIn("missing_load_instance_attestations", rep_bare["integrity_issues"])
            ev["bare_flag_rejected"] = [x for x in rep_bare["integrity_issues"] if "real_hardware" in x or "load_instance" in x]

            # 1e) Restart contract: load_1 owns output_0, load_2 (different VRAM) owns output_1; open_for_resume succeeds!
            h_rst = root / "restart_ok"
            clean_ident = {k: v for k, v in formal_ident.items() if k != "real_hardware_verified"}
            clean_ident["cuda_memory_allocated_mb"] = 5000.0
            _eid_r, sdb_r, id_sha_r = _create_stub_home(h_rst, run_id="rst_run", is_formal=True, hdim=4096, ident_extra=clean_ident)
            ist_r = InternetStore(h_rst / "internet.sqlite3")
            nonce_rst = ist_r.get_state("subject_run_genesis_nonce")
            l1 = _make_contract_load_rec(load_id="load_1", run_id="rst_run", mode="created", id_sha=id_sha_r, vram_mb=5000.0, overrides={"run_genesis_nonce": nonce_rst})
            l2 = _make_contract_load_rec(load_id="load_2", run_id="rst_run", mode="resumed", id_sha=id_sha_r, vram_mb=5840.5, overrides={"run_genesis_nonce": nonce_rst})
            fs_r = FreeLifeStore(h_rst / "subject")
            proto = load_protocol()
            maps = build_shared_maps(hidden_dim=4096, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
            cfg_r = make_free_config(
                backend_kind="formal_yi15_9b_nf4_v18", sampling_mode=SAMPLING_NATIVE,
                model_max_ctx=256, chunk_size=64, layer_index=0, proto=proto, maps=maps,
                enable_layer18_mod=False, decode_seed=141301, noise_seed=141302, gate_seed=141303,
            )
            ident_vram2 = dict(clean_ident, cuda_memory_allocated_mb=5840.5)
            fs_r.open_for_resume(expected_backend_kind="formal_yi15_9b_nf4_v18", expected_is_formal=True, expected_identity=ident_vram2, expected_config=cfg_r)
            fs_r.record_load_instance(l1)
            fs_r.record_load_instance(l2)
            fs_r.close()
            ist_r.record_load_instance(l1)
            ist_r.record_load_instance(l2)
            ist_r.close()
            _add_eos_row(h_rst, sdb_r, gen_seq=0, hook_sql_val=json.dumps({"matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False}), run_id="rst_run", is_formal=True, extra_scope={"load_instance_id": "load_1", "load_attestation_sha256": l1["attestation_sha256"], "base_revision": ALLOWED_REVISION, "active_adapter": "v18", "run_genesis_nonce": nonce_rst})
            _add_eos_row(h_rst, sdb_r, gen_seq=1, hook_sql_val=json.dumps({"matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False}), run_id="rst_run", is_formal=True, extra_scope={"load_instance_id": "load_2", "load_attestation_sha256": l2["attestation_sha256"], "base_revision": ALLOWED_REVISION, "active_adapter": "v18", "run_genesis_nonce": nonce_rst})
            rep_rst = verify_release_from_runtime_paths(h_rst, target_mode="release")
            self.assertTrue(rep_rst["real_machine_checks"]["real_gpu_attestation_ok"], rep_rst["integrity_issues"])
            self.assertFalse(rep_rst["release_allowed"])  # No real independent baseline files!
            self.assertEqual(rep_rst["denominators"]["real_formal_model_outputs"], 0)
            ev["restart_contract_ok"] = {
                "real_gpu_attestation_ok": rep_rst["real_machine_checks"]["real_gpu_attestation_ok"],
                "release_allowed": rep_rst["release_allowed"],
                "real_formal_model_outputs": rep_rst["denominators"]["real_formal_model_outputs"],
            }

            # 1f) Mutation matrix on attestation / bindings
            bad_cases: dict[str, list[str]] = {}
            for cname, mut_fn in (
                ("tampered_attestation_sha", lambda h: _sql(h / "internet.sqlite3", "UPDATE load_instances SET attestation_sha256='0000' WHERE load_instance_id='load_2'")),
                ("cpu_param_device", lambda h: _rewrite_load(h, "load_2", ra_overrides={"param_devices": ["cpu"]})),
                ("zero_lora_params", lambda h: _rewrite_load(h, "load_2", ra_overrides={"lora_param_count": 0})),
                ("zero_linear4bit", lambda h: _rewrite_load(h, "load_2", ra_overrides={"linear4bit_module_count": 0})),
                ("bfloat16_compute", lambda h: _rewrite_load(h, "load_2", ra_overrides={"quantization": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": "bfloat16"}})),
                ("missing_output_load_binding", lambda h: _sql(h / "internet.sqlite3", "UPDATE model_outputs SET context_scope_json=replace(context_scope_json, 'load_2', 'missing_load') WHERE gen_seq=1")),
                ("missing_load_in_subject_db", lambda h: _sql(h / "subject" / "free_life.sqlite3", "DELETE FROM load_instances WHERE load_instance_id='load_2'")),
            ):
                mh = root / f"mut_{cname}"
                shutil.copytree(h_rst, mh)
                mut_fn(mh)
                mr = verify_release_from_runtime_paths(mh, target_mode="release")
                self.assertFalse(mr["real_machine_checks"]["real_gpu_attestation_ok"], cname)
                bad_cases[cname] = [x for x in mr["integrity_issues"] if "load_instance" in x]
            ev["attestation_mutations"] = bad_cases
        _append_r13_out("defect1_attestation_and_restart", ev)

    def test_r13_defect2_independent_baseline_oid_vs_lfs_and_same_gate(self) -> None:
        # Check git_blob_oid_file formula
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sample = root / "hello.txt"
            sample.write_bytes(b"hello")
            self.assertEqual(git_blob_oid_file(sample), hashlib.sha1(b"blob 5\0hello").hexdigest())

            # Self-filled authority_kind outside home_dir rejected identically pre-startup AND at acceptance!
            base = root / "base"
            adp = root / "adp"
            ext_mf = root / "ext"
            home = root / "home"
            base.mkdir(); adp.mkdir(); ext_mf.mkdir()
            (base / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 48, "vocab_size": 64000, "max_position_embeddings": 4096}), encoding="utf-8")
            (base / "tokenizer.model").write_bytes(b"fake_tok")
            (base / "tokenizer.json").write_text("{}", encoding="utf-8")
            (base / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {f"l.{i}": EXPECTED_WEIGHT_SHARDS[i] for i in range(4)}}), encoding="utf-8")
            (base / "source_manifest.json").write_text(json.dumps({"repo_id": ALLOWED_REPO_ID, "revision": ALLOWED_REVISION}), encoding="utf-8")
            for sh in EXPECTED_WEIGHT_SHARDS:
                _write_tiny_safetensors(base / sh)
            (adp / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": ALLOWED_REPO_ID}), encoding="utf-8")
            _write_tiny_safetensors(adp / "adapter_model.safetensors", ["a.lora_A.weight", "a.lora_B.weight"])
            bsh = {fn: _sha_file(base / fn) for fn in ("config.json", "tokenizer.model", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json", *EXPECTED_WEIGHT_SHARDS)}
            ash = {fn: _sha_file(adp / fn) for fn in ("adapter_config.json", "adapter_model.safetensors")}
            mf = ext_mf / "self_claimed.json"
            mf.write_text(json.dumps({
                "manifest_kind": "zerobot02_formal_asset_manifest_v1",
                "authority_kind": "external_authoritative_registry",
                "target_version": "v18",
                "expected_slot": "soul",
                "revision": ALLOWED_REVISION,
                "expected_base_name_or_path": ALLOWED_REPO_ID,
                "expected_base_model_type": "llama",
                "expected_hidden_size": 4096,
                "expected_num_hidden_layers": 48,
                "expected_vocab_size": 64000,
                "base_files_sha256": bsh,
                "adapter_files_sha256": ash,
            }), encoding="utf-8")
            _create_stub_home(home, run_id="d2_run")

            with self.assertRaises(DisallowedBackboneError):
                run_startup_preflight_gate(backend_name="formal_yi9b", home_dir=home, model_path=base, adapter_path=adp, trusted_manifest_path=mf)
            with self.assertRaises(DisallowedBackboneError):
                require_formal_yi9b_assets(model_path=base, adapter_path=adp, manifest_path=mf)
            rep = verify_release_from_runtime_paths(home, target_mode="release", model_path=base, adapter_path=adp, trusted_manifest_path=mf)
            self.assertFalse(rep["real_machine_checks"]["manifest_independent_authority_ok"])
            self.assertIn("manifest_fails_independent_sealed_baseline", rep["integrity_issues"])
            self.assertIn("manifest_base_lfs_sha256_mismatch:model-00001-of-00004.safetensors", rep["integrity_issues"])
            self.assertIn("manifest_adapter_sha256_mismatch:adapter_model.safetensors", rep["integrity_issues"])
            self.assertTrue(any("tokenizer.json:source_git_oid_only" in g for g in BASELINE_GAPS))
            self.assertTrue(any("adapter_config.json:revision_is_null" in g for g in BASELINE_GAPS))
            self.assertEqual(rep["independent_baseline_check"]["files"]["base/model-00001-of-00004.safetensors"]["hash_kind_checked"], "lfs_content_sha256")
            self.assertEqual(rep["independent_baseline_check"]["files"]["base/config.json"]["hash_kind_checked"], "git_blob_oid_sha1")
            self.assertEqual(rep["independent_baseline_check"]["files"]["adapter/adapter_model.safetensors"]["hash_kind_checked"], "independent_presealed_sha256")
            # Hygiene: sealed baseline module contains no private local paths or URLs
            bl_src = (R14_ROOT / "independent_baseline_yi9b_v18.py").read_text(encoding="utf-8")
            self.assertNotIn("D:/", bl_src)
            self.assertNotIn("C:/Users", bl_src)
            self.assertNotIn("https://", bl_src)
            _append_r13_out("defect2_independent_baseline", {
                "baseline_id": BASELINE_ID,
                "baseline_sha256": BASELINE_SHA256,
                "manifest_independent_authority_ok": rep["real_machine_checks"]["manifest_independent_authority_ok"],
                "sample_issues": rep["integrity_issues"][:10],
                "gaps": list(BASELINE_GAPS),
            })

    def test_r13_defect3_health_progressing_slices_and_controls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ev: dict = {}

            # Control A: Advancing 4-slice generation (no new input) with a queued item waiting -> NO stall, NO alarm!
            h_prog = root / "progressing_4_slices"
            eid_p, sdb_p, _ = _create_stub_home(h_prog, run_id="prog4")
            _add_eos_row(h_prog, sdb_p, gen_seq=0, hook_sql_val=json.dumps({"matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False}), run_id="prog4")
            rt = IslandInternetRuntime(h_prog)
            try:
                class _AdvancingRunner:
                    def __init__(self) -> None:
                        self.pending_gen = {"gen_seq": 1, "emitted_token_ids": [5]}
                        self.active_context_ids = [1] * 10
                        self.context_start_abs_pos = 0
                        self.next_gen_seq = 1
                        self.step = 0

                    def generate_until_eos_or_boundary(self, **kw):
                        self.step += 1
                        ids = list(range(5, 5 + 1 + self.step * 2))
                        self.pending_gen = {"gen_seq": 1, "emitted_token_ids": ids, "pause_reason": "machine_wall_limit"}
                        return {
                            "gen_seq": 1, "finish_reason": "machine_wall_limit",
                            "stop_source": "machine_wall_limit", "forced_stop": True,
                            "matched_stop_token_id": None, "stop_token_ids_snapshot": [2],
                            "output_token_ids": ids, "raw_output_text": "x" * len(ids),
                        }

                class _Tok:
                    backend_kind = "test_stub_non_formal"
                    is_formal = False

                    def decode_tokens(self, ids: list[int]) -> str:
                        return "x" * len(ids)

                rt._runner = _AdvancingRunner()
                rt._backend = _Tok()
                rt.store.enqueue_pending_subject(original_exp_id=eid_p, action_kind="open_url", title="wait", perception_text="w")
                sc_p = sqlite3.connect(str(sdb_p))
                sc_p.execute("UPDATE meta SET value_text=? WHERE key='pending_generation_json'", (json.dumps({"gen_seq": 1, "emitted_token_ids": [5], "pause_reason": "machine_wall_limit", "matched_stop_token_id": None, "stop_source": "machine_wall_limit", "forced_stop": True}),))
                sc_p.commit(); sc_p.close()
                for _ in range(4):
                    pr = rt.resume_pending_generation(drain_queue=False)
                self.assertEqual(pr["pending_gen_pause_count"], 4)
                self.assertEqual(pr["pending_gen_no_progress_count"], 0)
                self.assertTrue(pr["queue_waiting_behind_progressing_gen"])
                self.assertFalse(pr["starvation_alarm"])
                hp = compute_health_from_home(h_prog, process_alive=True)
                self.assertEqual(hp["inference_progress_status"], "normal_progressing_slice")
                self.assertFalse(hp["stalled_after_last_ok"])
                self.assertFalse(hp["alarm"])
                self.assertTrue(hp["queue_waiting_behind_progressing_gen"])
                ev["progressing_4_slices"] = {"pause_count": pr["pending_gen_pause_count"], "no_progress_count": pr["pending_gen_no_progress_count"], "status": hp["inference_progress_status"], "alarm": hp["alarm"], "queue_waiting": hp["queue_waiting_behind_progressing_gen"]}

                # Control B: User control active
                rt.request_pause()
                hc = compute_health_from_home(h_prog, process_alive=True)
                self.assertEqual(hc["inference_progress_status"], "user_control_paused")
                self.assertFalse(hc["alarm"])
                ev["user_control_paused"] = {"status": hc["inference_progress_status"], "alarm": hc["alarm"]}
            finally:
                rt.close()

            # Control C: True no-progress stall (3 slices emitting zero new tokens)
            h_nop = root / "true_no_progress"
            eid_n, sdb_n, _ = _create_stub_home(h_nop, run_id="nop3")
            _add_eos_row(h_nop, sdb_n, gen_seq=0, hook_sql_val=json.dumps({"matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False}), run_id="nop3")
            ist_n = InternetStore(h_nop / "internet.sqlite3")
            ist_n.set_state("pending_gen_pause_count", "3")
            ist_n.set_state("pending_gen_no_progress_count", "3")
            ist_n.enqueue_pending_subject(original_exp_id=eid_n, action_kind="open_url", title="w", perception_text="w")
            ist_n.close()
            sc_n = sqlite3.connect(str(sdb_n))
            sc_n.execute("UPDATE meta SET value_text=? WHERE key='pending_generation_json'", (json.dumps({"gen_seq": 1, "emitted_token_ids": [5], "pause_reason": "machine_wall_limit"}),))
            sc_n.commit(); sc_n.close()
            hn = compute_health_from_home(h_nop, process_alive=True)
            self.assertEqual(hn["inference_progress_status"], "stalled_after_last_ok")
            self.assertTrue(hn["generation_stalled_no_progress"])
            self.assertTrue(hn["alarm"])
            ev["true_no_progress_3"] = {"status": hn["inference_progress_status"], "alarm": hn["alarm"], "reasons": hn["reasons"]}

            # Control D: First request never served (attempted>=1, still queued, zero OK outputs, no pause)
            h_un = root / "first_unserved"
            eid_u, _sdb_u, _ = _create_stub_home(h_un, run_id="un1")
            ist_u = InternetStore(h_un / "internet.sqlite3")
            ist_u.enqueue_pending_subject(original_exp_id=eid_u, action_kind="open_url", title="u", perception_text="u")
            ist_u.conn.execute("UPDATE pending_subject_queue SET attempts=1 WHERE original_exp_id=?", (eid_u,))
            ist_u.conn.commit(); ist_u.close()
            hu = compute_health_from_home(h_un, process_alive=True)
            self.assertTrue(hu["first_request_unserved"])
            self.assertTrue(hu["hung_zero_success"])
            self.assertTrue(hu["alarm"])
            ev["first_request_unserved"] = {"status": hu["inference_progress_status"], "alarm": hu["alarm"], "reasons": hu["reasons"]}
        _append_r13_out("defect3_health_controls", ev)

    def test_r13_defect4_three_way_incomplete_fault_complete_both_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ev: dict = {}

            # Build all 4 in-flight fixtures
            fixtures: dict[str, Path] = {}
            h4a = root / "gen_3_tok"
            _eid, sdb4a, _ = _create_stub_home(h4a, run_id="h4a")
            ist4a = InternetStore(h4a / "internet.sqlite3")
            ist4a.record_model_output(
                gen_seq=0, model_kind="test_stub_non_formal", is_formal=False, decision_source="q",
                finish_reason="machine_wall_limit", tokens_count=3, active_ctx_tokens=3, perceived_exp_ids=[], raw_text="一二三",
                context_scope={"prev_ids_len": 0, "total_token_ids_len": 3, "total_token_ids_sha256": _sha_text(json.dumps([5, 6, 7])), "full_decoded_exact": "一二三", "full_decoded_exact_sha256": _sha_text("一二三"), "stop_cause": "machine_wall_limit", "matched_stop_token_id": None, "stop_source": "machine_wall_limit", "forced_stop": True, "stop_token_ids_snapshot": [2], "model_kind": "test_stub_non_formal", "is_formal": False, "run_id": "h4a"},
            )
            ist4a.close()
            _sql(sdb4a, "UPDATE meta SET value_text='machine_wall_limit' WHERE key='run_state'")
            _sql(sdb4a, "UPDATE meta SET value_text=? WHERE key='pending_generation_json'", (json.dumps({"gen_seq": 0, "emitted_token_ids": [5, 6, 7], "pause_reason": "machine_wall_limit", "matched_stop_token_id": None, "stop_source": "machine_wall_limit", "forced_stop": True}),))
            fixtures["gen_3_tokens_inflight"] = h4a

            h4b = root / "stop_cleared"
            _eid, sdb4b, _ = _create_stub_home(h4b, run_id="h4b")
            _sql(sdb4b, "UPDATE meta SET value_text=? WHERE key='pending_generation_json'", (json.dumps({"gen_seq": 0, "emitted_token_ids": [5], "pause_reason": "stopped_by_user", "matched_stop_token_id": None, "stop_source": "stopped_by_user", "forced_stop": True}),))
            fixtures["stop_just_cleared"] = h4b

            h4c = root / "perc_4_27"
            eid4c, _sdb4c, _ = _create_stub_home(h4c, run_id="h4c")
            ist4c = InternetStore(h4c / "internet.sqlite3")
            qid4c, _ = ist4c.enqueue_pending_subject(original_exp_id=eid4c, action_kind="open_url", title="p", perception_text="x" * 27)
            ist4c.conn.execute("UPDATE pending_subject_queue SET status='partial_pending', consumed_tokens=4, total_tokens=27, pause_reason='paused_by_user' WHERE queue_id=?", (qid4c,))
            ist4c.conn.commit(); ist4c.close()
            fixtures["perception_4_of_27"] = h4c

            h4d = root / "pending_dispatch"
            eid4d, _sdb4d, _ = _create_stub_home(h4d, run_id="h4d")
            ist4d = InternetStore(h4d / "internet.sqlite3")
            ist4d.enqueue_pending_subject(original_exp_id=eid4d, action_kind="open_url", title="p", perception_text="x")
            ist4d.close()
            fixtures["pending_dispatch_only"] = h4d

            for label, hdir in fixtures.items():
                st_c = root / f"st_c_{label}"
                st_r = root / f"st_r_{label}"
                rc_c, rep_c = _cli_pp(hdir, st_c, "research_closeout")
                rc_r, rep_r = _cli_pp(hdir, st_r, "release")
                self.assertEqual(rc_c, 3, label)
                self.assertEqual(rep_c["verdict"], "DEFER_RESEARCH_CLOSEOUT_INCOMPLETE", label)
                self.assertFalse(rep_c["is_fault"], label)
                self.assertFalse(rep_c["closeout_allowed"], label)
                self.assertFalse(rep_c["release_allowed"], label)
                self.assertFalse(st_c.exists(), label)
                self.assertEqual(rc_r, 3, label)
                self.assertFalse(rep_r["release_allowed"], label)
                self.assertFalse(st_r.exists(), label)
                if label == "perception_4_of_27":
                    self.assertFalse(rep_c["health_live"]["hung_zero_success"])
                    self.assertFalse(rep_c["health_live"]["alarm"])
                ev[label] = {
                    "closeout": {"rc": rc_c, "verdict": rep_c["verdict"], "is_fault": rep_c["is_fault"], "stage_exists": st_c.exists()},
                    "release": {"rc": rc_r, "verdict": rep_r["verdict"], "is_fault": rep_r["is_fault"], "stage_exists": st_r.exists()},
                    "health_status": rep_c["health_live"]["inference_progress_status"],
                    "hung_zero_success": rep_c["health_live"]["hung_zero_success"],
                }

            # Pause MUST NOT mask a real fault!
            h_mask = root / "pause_plus_fault"
            shutil.copytree(h4c, h_mask)
            ist_m = InternetStore(h_mask / "internet.sqlite3")
            ist_m.set_state("pause_requested", "1")
            ist_m.record_model_output(gen_seq=0, model_kind="test_stub_non_formal", is_formal=False, decision_source="q", finish_reason="error", tokens_count=0, active_ctx_tokens=0, perceived_exp_ids=[], raw_text="", context_scope={"stop_cause": "error", "matched_stop_token_id": None, "stop_source": "error", "forced_stop": True, "stop_token_ids_snapshot": [2]})
            ist_m.set_state("last_error", "real_oom_error")
            ist_m.close()
            rc_mc, rep_mc = _cli_pp(h_mask, root / "st_mc", "research_closeout")
            rc_mr, rep_mr = _cli_pp(h_mask, root / "st_mr", "release")
            self.assertEqual(rc_mc, 3); self.assertEqual(rep_mc["verdict"], "BLOCK_RESEARCH_CLOSEOUT"); self.assertTrue(rep_mc["is_fault"]); self.assertFalse(rep_mc["deferred_technical_pause"])
            self.assertEqual(rc_mr, 3); self.assertEqual(rep_mr["verdict"], "BLOCK_RELEASE"); self.assertTrue(rep_mr["is_fault"])
            ev["pause_plus_real_fault"] = {"closeout_verdict": rep_mc["verdict"], "release_verdict": rep_mr["verdict"], "is_fault": rep_mc["is_fault"]}

            # Manifest-level release pure pause -> DEFER_RELEASE_TECHNICAL_PAUSE (is_fault=False)
            m_rel_pause = {
                "is_formal": True,
                "identity": {"repo_id": ALLOWED_REPO_ID, "revision": ALLOWED_REVISION, "active_adapter": "v18", "active_adapters": ["v18"], "verified_on_loaded_object": True, "external_trusted_manifest_verified": True, "manifest_matches_runtime": True, "quantization": "nf4", "load_in_4bit": True, "bnb_4bit_use_double_quant": True, "filled_missing_with_defaults": False, "stub_backend": False},
                "limits": {"total_expr_token_cap": None, "per_call_token_cap": None, "hourly_call_cap": None, "cooldown_ticks": 0, "requires_manual_budget_refill": False},
                "io_integrity": {"silent_head_truncation_enabled": False, "hidden_stop_strings_present": False, "unexplained_raw_vs_writeback_loss_count": 0, "length_masked_as_stop_count": 0, "unverified_stop_labeled_eos_count": 0, "false_consumed_without_perception_count": 0},
                "state_integrity": {"declared_seeds": {"decode_seed_init": 1, "noise_seed_init": 2, "gate_seed_init": 3}, "effective_seeds": {"decode_seed_init": 1, "noise_seed_init": 2, "gate_seed_init": 3}, "dropped_state_on_restart": False, "dropped_receipt_count": 0, "fake_success_on_error_count": 0},
                "health": {"process_alive": True, "open_lm_demands": 1, "consecutive_failures": 0, "last_verified_lm_ok_utc": None, "failure_reason_recorded": True, "technical_pause_deferred": True, "in_flight_incomplete": True},
                "evidence": {"complete_denominators": True, "unverified_claims": False, "autonomous_positives": 0, "real_model_calls_count": 1, "simulated_benchmark": False},
            }
            v_rp = evaluate_release_manifest(m_rel_pause, target_mode="release")
            self.assertEqual(v_rp["verdict"], "DEFER_RELEASE_TECHNICAL_PAUSE")
            self.assertFalse(v_rp["is_fault"]); self.assertFalse(v_rp["release_allowed"])

            # Finished silent / zero positives closes out cleanly!
            h_done = root / "done_silent"
            _create_stub_home(h_done, run_id="done0")
            rc_dc, rep_dc = _cli_pp(h_done, root / "st_dc", "research_closeout")
            self.assertEqual(rc_dc, 0)
            self.assertEqual(rep_dc["verdict"], "ALLOW_RESEARCH_CLOSEOUT_NO_POSITIVES")
            self.assertTrue(rep_dc["closeout_allowed"])
            self.assertFalse(rep_dc["release_allowed"])
            ev["finished_zero_positives"] = {"rc": rc_dc, "verdict": rep_dc["verdict"], "stage_exists": (root / "st_dc").exists()}
        _append_r13_out("defect4_three_way_outcomes", ev)

    def test_r13_defect5_hook_json_matrix_both_modes_and_control(self) -> None:
        cases = [
            ("empty_string", "", "hook_json_missing_or_empty"),
            ("whitespace", "   ", "hook_json_missing_or_empty"),
            ("json_null", "null", "hook_json_null"),
            ("json_list", "[]", "hook_json_not_object"),
            ("json_int", "123", "hook_json_not_object"),
            ("json_string", '"str"', "hook_json_not_object"),
            ("corrupt_json", "{bad", "hook_json_corrupt"),
            ("missing_mtok_key", json.dumps({"stop_source": "tokenizer_eos_token_id", "forced_stop": False}), "hook_eos_missing_keys"),
        ]
        ev: dict = {}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Also verify schema NOT NULL constraint rejects SQL NULL on live table, AND a nullable legacy table is rejected by the gate!
            h_null_live = root / "hk_sql_null_live"
            _eid_n, sdb_n, _ = _create_stub_home(h_null_live, run_id="hk_sql_null_live")
            with self.assertRaises(sqlite3.IntegrityError):
                _add_eos_row(h_null_live, sdb_n, gen_seq=0, hook_sql_val=None, run_id="hk_sql_null_live")
            ev["sql_null_live_schema"] = {"rejected_by_not_null": True}

            h_null_leg = root / "hk_sql_null_legacy"
            _eid_l, sdb_l, _ = _create_stub_home(h_null_leg, run_id="hk_sql_null_legacy")
            con_l = sqlite3.connect(str(sdb_l))
            try:
                con_l.execute("DROP TABLE utterances")
                con_l.execute(
                    "CREATE TABLE utterances (gen_seq INTEGER PRIMARY KEY, started_utc TEXT, finished_utc TEXT, decision_source TEXT, sampling_mode TEXT, finish_reason TEXT, resumed_from_pause INTEGER, prefix_len_tokens INTEGER, output_token_ids_json TEXT, raw_output_text TEXT, private_text TEXT, channel_status TEXT, channel_reason TEXT, writeback_count INTEGER, elapsed_sec REAL, hook_json TEXT)"
                )
                con_l.commit()
            finally:
                con_l.close()
            _add_eos_row(h_null_leg, sdb_l, gen_seq=0, hook_sql_val=None, run_id="hk_sql_null_legacy")
            rc_lc, rep_lc = _cli_pp(h_null_leg, root / "sc_null_leg", "research_closeout")
            rc_lr, rep_lr = _cli_pp(h_null_leg, root / "sr_null_leg", "release")
            self.assertEqual(rc_lc, 3); self.assertEqual(rc_lr, 3)
            self.assertTrue(any("hook_json_missing_or_empty" in x for x in rep_lc["integrity_issues"]))
            ev["sql_null_legacy_table"] = {"closeout_rc": rc_lc, "release_rc": rc_lr, "issues": rep_lc["integrity_issues"]}
            for label, hval, exp_issue in cases:
                h = root / f"hk_{label}"
                _eid, sdb, _ = _create_stub_home(h, run_id=f"hk_{label}")
                _add_eos_row(h, sdb, gen_seq=0, hook_sql_val=hval, run_id=f"hk_{label}")
                rc_c, rep_c = _cli_pp(h, root / f"sc_{label}", "research_closeout")
                rc_r, rep_r = _cli_pp(h, root / f"sr_{label}", "release")
                self.assertEqual(rc_c, 3, label)
                self.assertEqual(rc_r, 3, label)
                self.assertFalse((root / f"sc_{label}").exists(), label)
                self.assertFalse((root / f"sr_{label}").exists(), label)
                io_gate_c = [g for g in rep_c["gates"] if g["gate"] == "io_and_stop_cause_integrity"][0]
                io_gate_r = [g for g in rep_r["gates"] if g["gate"] == "io_and_stop_cause_integrity"][0]
                self.assertFalse(io_gate_c["passed"], label)
                self.assertFalse(io_gate_r["passed"], label)
                self.assertTrue(any(exp_issue in x for x in rep_c["integrity_issues"]), f"{label}: {rep_c['integrity_issues']}")
                ev[label] = {"closeout_rc": rc_c, "release_rc": rc_r, "io_gate_passed": io_gate_c["passed"], "issues": rep_c["integrity_issues"]}

            # Valid normal control passes closeout and stop/IO gate
            h_ok = root / "hk_valid"
            _eid_o, sdb_o, _ = _create_stub_home(h_ok, run_id="hk_valid")
            _add_eos_row(h_ok, sdb_o, gen_seq=0, hook_sql_val=json.dumps({"matched_stop_token_id": 2, "stop_source": "tokenizer_eos_token_id", "forced_stop": False}), run_id="hk_valid")
            rc_ok, rep_ok = _cli_pp(h_ok, root / "sc_valid", "research_closeout")
            io_gate_ok = [g for g in rep_ok["gates"] if g["gate"] == "io_and_stop_cause_integrity"][0]
            self.assertEqual(rc_ok, 0, rep_ok["integrity_issues"])
            self.assertTrue(io_gate_ok["passed"])
            ev["valid_normal_control"] = {"closeout_rc": rc_ok, "io_gate_passed": io_gate_ok["passed"]}
        _append_r13_out("defect5_hook_json_matrix", ev)

    def test_r13_defect6_queue_dedup_parity_and_pause_blocks_project_fetches(self) -> None:
        ev: dict = {}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 6a) Retracted + expired + delivered with legacy LIKE notes -> HTTP == CLI, active=0, cancelled=2, failed=0
            h6 = root / "dedup_home"
            eid_del, _sdb6, _ = _create_stub_home(h6, run_id="d6")
            ist = InternetStore(h6 / "internet.sqlite3")
            eid_ret = ist.record_experience(lane="subject", action_kind="open_url", snapshot_id=None, url="https://www.tangshuang.net/r", title="ret", scroll_offset=0, viewport_chars=1, total_chars=1, visible_text="r", selected={}, unselected_candidates=[], change_status="new", diff_summary="", consumed_by_subject=False, note="x|queued_behind_pending_gen:q1|drain_skipped_retracted")
            eid_exp = ist.record_experience(lane="subject", action_kind="open_url", snapshot_id=None, url="https://www.tangshuang.net/e", title="exp", scroll_offset=0, viewport_chars=1, total_chars=1, visible_text="e", selected={}, unselected_candidates=[], change_status="new", diff_summary="", consumed_by_subject=False, note="x|queued_behind_pending_gen:q2|drain_skipped_stale")
            ist.conn.execute("UPDATE experience_events SET consumed_by_subject=1, note='x|queued_behind_pending_gen:q0|drained_after_pending_gen' WHERE exp_id=?", (eid_del,))
            ist.conn.commit()
            q0, _ = ist.enqueue_pending_subject(original_exp_id=eid_del, action_kind="open_url", title="d", perception_text="d")
            q1, _ = ist.enqueue_pending_subject(original_exp_id=eid_ret, action_kind="open_url", title="r", perception_text="r")
            q2, _ = ist.enqueue_pending_subject(original_exp_id=eid_exp, action_kind="open_url", title="e", perception_text="e")
            ist.conn.execute("UPDATE pending_subject_queue SET status='consumed', consumed_tokens=2 WHERE queue_id=?", (q0,))
            ist.conn.execute("UPDATE pending_subject_queue SET status='skipped_retracted', retracted=1 WHERE queue_id=?", (q1,))
            ist.conn.execute("UPDATE pending_subject_queue SET status='skipped_stale' WHERE queue_id=?", (q2,))
            ist.conn.commit(); ist.close()

            rt_srv = IslandInternetRuntime(h6)
            srv, _tok = create_server(rt_srv, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                http_ov = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/overview", timeout=5).read().decode("utf-8"))
                http_hl = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5).read().decode("utf-8"))
                cli_st = json.loads(subprocess.run([sys.executable, "-B", "-X", "utf8", str(PKG / "cli.py"), "status", "--home", str(h6)], capture_output=True, text=True).stdout)
                self.assertEqual(http_ov["counts"]["pending_subject_queue_active"], 0)
                self.assertEqual(cli_st["counts"]["pending_subject_queue_active"], 0)
                self.assertEqual(http_hl["open_demands_count"], 0)
                self.assertEqual(http_hl["queue_summary"]["cancelled"], 2)
                self.assertEqual(http_hl["queue_summary"]["consumed"], 1)
                self.assertEqual(http_hl["queue_summary"]["failed"], 0)
                self.assertEqual(http_hl["queue_summary"], cli_st["queue_summary"])
                self.assertFalse(http_hl["alarm"])
                ev["dedup_parity"] = {"http_active": http_ov["counts"]["pending_subject_queue_active"], "cli_active": cli_st["counts"]["pending_subject_queue_active"], "health_open_demands": http_hl["open_demands_count"], "queue_summary": http_hl["queue_summary"], "alarm": http_hl["alarm"]}

                # Separate skipped_failed row MUST be counted as failure (distinct from cancellations)!
                eid_f = rt_srv.store.record_experience(lane="subject", action_kind="open_url", snapshot_id=None, url="https://www.tangshuang.net/f", title="fail", scroll_offset=0, viewport_chars=1, total_chars=1, visible_text="f", selected={}, unselected_candidates=[], change_status="new", diff_summary="", consumed_by_subject=False, note="perception_failed:RuntimeError")
                qf, _ = rt_srv.store.enqueue_pending_subject(original_exp_id=eid_f, action_kind="open_url", title="f", perception_text="f")
                rt_srv.store.conn.execute("UPDATE pending_subject_queue SET status='skipped_failed', skip_reason='perception_failed:RuntimeError' WHERE queue_id=?", (qf,))
                rt_srv.store.conn.commit()
                hl_f = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5).read().decode("utf-8"))
                self.assertEqual(hl_f["queue_summary"]["failed"], 1)
                self.assertEqual(hl_f["queue_summary"]["cancelled"], 2)
                self.assertTrue(hl_f["alarm"])
                ev["failed_vs_cancelled"] = {"failed": hl_f["queue_summary"]["failed"], "cancelled": hl_f["queue_summary"]["cancelled"], "alarm": hl_f["alarm"]}
            finally:
                srv.shutdown(); srv.server_close(); rt_srv.close()

            # 6b) Pause blocks direct/search/refresh/serendipity before & after restart; manual isolated; in-flight preserved!
            calls = {"subject_or_refresh": 0, "manual": 0}
            active_lane = {"v": "project"}

            class _FakeRes:
                status = 200
                requested_url = "https://www.tangshuang.net/p"
                final_url = "https://www.tangshuang.net/p"
                content_type = "text/html; charset=utf-8"
                raw_bytes = b"<html><title>t</title><body>hello world</body></html>"
                sha256 = _sha_text("hello world")
                fetched_utc = "2026-12-25T10:00:00Z"
                robots_allowed = True
                content_signals: list = []
                redirects: list = []

            class _SpyFetcher:
                allowed_hosts = frozenset({"www.tangshuang.net"})

                def fetch(self, url, check_robots=True):
                    if active_lane["v"] == "manual":
                        calls["manual"] += 1
                    else:
                        calls["subject_or_refresh"] += 1
                    return _FakeRes()

            h_p = root / "pause_fetch_home"
            rt1 = IslandInternetRuntime(h_p, fetcher=_SpyFetcher(), rng_seed=777)
            try:
                rng_before = json.dumps(rt1._rng.bit_generator.state, sort_keys=True)
                rt1.request_pause()
                b1 = rt1.browse_url("https://www.tangshuang.net/p", lane="subject")
                s1 = rt1.search_public("test", lane="subject", try_live_tangshuang=True)
                r1 = rt1.refresh_sources()
                sr1 = rt1.serendipity_encounter(lane="subject")
                self.assertEqual(b1["status"], "blocked_by_user_control")
                self.assertEqual(s1["status"], "blocked_by_user_control")
                self.assertEqual(r1["status"], "blocked_by_user_control")
                self.assertEqual(sr1["status"], "blocked_by_user_control")
                self.assertEqual(calls["subject_or_refresh"], 0)
                self.assertEqual(json.dumps(rt1._rng.bit_generator.state, sort_keys=True), rng_before)

                # Manual isolated browse still works independently and writes zero subject events/queue!
                active_lane["v"] = "manual"
                m1 = rt1.browse_url("https://www.tangshuang.net/p", lane="manual_browser_isolated")
                self.assertEqual(m1["lane"], "manual_browser_isolated")
                self.assertEqual(calls["manual"], 1)
                self.assertEqual(rt1.store.conn.execute("SELECT COUNT(*) FROM experience_events WHERE lane='subject'").fetchone()[0], 0)

                # In-flight already-arrived subject content reaching _record_and_optionally_perceive is queued ONCE (not lost!)
                class _DummyRunner:
                    pending_gen = None
                rt1._runner = _DummyRunner()  # type: ignore[assignment]
                inf = rt1._record_and_optionally_perceive(
                    lane="subject", action_kind="open_url", snap_id=None, snap=None,
                    url="https://www.tangshuang.net/inf", title="在途页", full_text="在途到达内容",
                    scroll_offset=0, viewport_chars=700, selected={}, unselected_candidates=[], note="inflight",
                )
                self.assertTrue(inf["queued_while_paused"])
            finally:
                rt1.close()

            # Restart: pause persists, project requests STILL make 0 fetches, in-flight queue item preserved!
            active_lane["v"] = "project"
            rt2 = IslandInternetRuntime(h_p, fetcher=_SpyFetcher(), rng_seed=777)
            try:
                self.assertEqual(rt2._is_paused_or_stopped(), "pause")
                b2 = rt2.browse_url("https://www.tangshuang.net/p2", lane="subject")
                s2 = rt2.search_public("test2", lane="subject", try_live_tangshuang=True)
                r2 = rt2.refresh_sources()
                self.assertEqual((b2["status"], s2["status"], r2["status"]), ("blocked_by_user_control",) * 3)
                self.assertEqual(calls["subject_or_refresh"], 0)
                q_rows = rt2.store.conn.execute("SELECT original_exp_id, status, pause_reason FROM pending_subject_queue").fetchall()
                self.assertEqual([(int(r["original_exp_id"]), str(r["status"]), str(r["pause_reason"])) for r in q_rows], [(inf["exp_id"], "queued", "arrived_while_pause")])
                ev["pause_fetch_controls"] = {"project_fetches_before_and_after_restart": calls["subject_or_refresh"], "manual_isolated_fetches": calls["manual"], "preserved_inflight_queue": [dict(r) for r in q_rows]}
            finally:
                rt2.close()
        _append_r13_out("defect6_queue_and_pause_fetch", ev)


def _sql(db_path: Path, query: str, params: tuple = ()) -> None:
    con = sqlite3.connect(str(db_path))
    con.execute(query, params)
    con.commit()
    con.close()


def _rewrite_load(home: Path, lid: str, *, ra_overrides: dict) -> None:
    con_i = sqlite3.connect(str(home / "internet.sqlite3"))
    raw = con_i.execute("SELECT attestation_json FROM load_instances WHERE load_instance_id=?", (lid,)).fetchone()[0]
    rec = json.loads(raw)
    rec["runtime_attestation"].update(ra_overrides)
    rec["runtime_attestation"]["invariant_runtime_proof_sha256"] = compute_invariant_runtime_proof_sha256(rec["runtime_attestation"])
    rec["invariant_runtime_proof_sha256"] = rec["runtime_attestation"]["invariant_runtime_proof_sha256"]
    rec["attestation_sha256"] = compute_load_attestation_sha256(rec)
    upd = json.dumps(rec, sort_keys=True, ensure_ascii=False)
    con_i.execute("UPDATE load_instances SET attestation_sha256=?, attestation_json=? WHERE load_instance_id=?", (rec["attestation_sha256"], upd, lid))
    con_i.commit(); con_i.close()
    con_s = sqlite3.connect(str(home / "subject" / "free_life.sqlite3"))
    con_s.execute("UPDATE load_instances SET attestation_sha256=?, attestation_json=? WHERE load_instance_id=?", (rec["attestation_sha256"], upd, lid))
    con_s.commit(); con_s.close()


if __name__ == "__main__":
    unittest.main()
