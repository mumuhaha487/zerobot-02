"""Sealed independent baseline specification for 01-ai/Yi-1.5-9B Base + v18 LoRA.

Derived strictly from the two sanitized intake records sealed prior to r13:
- Base public tree metadata at pinned commit 80d5471b1eae28beae33e06eadbd4b48e74d4ce1
  (source intake digest: b914adeaf09d3ce8e9492335cd238d4c43f4f0a7e70ffd1e4d60592003be2cad).
- Adapter v18 pre-sealed manifest entry & file verification record
  (source intake digest: c34e0c2dac494fd004fba375dd7e30e24492f0a33ea01be9ab5980695cb7e5ae).

Design guarantees:
- Zero local private paths, URLs, domains, credentials, tokens, or internal session markers.
- Explicitly distinguishes Git blob OIDs (SHA-1 over `blob <size>\\0<bytes>`) from LFS content
  SHA-256 hashes (for LFS files, `source_git_oid` hashes the pointer file, NOT raw bytes).
- Explicitly reports unclosed provenance gaps rather than papering over them.
- Identical verification function is used both before startup and at acceptance/pre-publish.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

BASELINE_ID = "yi15_9b_base_80d5471b_plus_v18_soul_v1"
EXPECTED_REPO_ID = "01-ai/Yi-1.5-9B"
EXPECTED_REVISION = "80d5471b1eae28beae33e06eadbd4b48e74d4ce1"
EXPECTED_ADAPTER_VERSION = "v18"
EXPECTED_ADAPTER_SLOT = "soul"
EXPECTED_ADAPTER_TRACK = "exp_9b_clean"
EXPECTED_ADAPTER_PARENT = "v15"
EXPECTED_ARCHIVE_RECORDED_SHA256 = "b586a3e113aa1442cf0ed3773a245ebaa82a62f2e7978c18217e55eb9d2fb326"
SOURCE_BASE_INTAKE_SHA256 = "b914adeaf09d3ce8e9492335cd238d4c43f4f0a7e70ffd1e4d60592003be2cad"
SOURCE_V18_INTAKE_SHA256 = "c34e0c2dac494fd004fba375dd7e30e24492f0a33ea01be9ab5980695cb7e5ae"

# Exact pinned Base tree (9 required files).
# For LFS files (`is_lfs=True`), verify `source_lfs_sha256` against raw file SHA-256;
# do NOT compare raw file bytes against `source_git_oid` (which is the Git LFS pointer OID).
BASE_FILES_BASELINE: dict[str, dict[str, Any]] = {
    "config.json": {
        "size_bytes": 660,
        "is_lfs": False,
        "source_git_oid": "21d826c3acd51d3219dcf9994bfa2ab41e059f46",
        "source_lfs_sha256": None,
        "r9_local_computed_sha256": "d8b2e3bf56d638dc6932c1ba810c9ecf465d30611e0ca7a607e8a527bda720af",
    },
    "model-00001-of-00004.safetensors": {
        "size_bytes": 4932711424,
        "is_lfs": True,
        "source_git_oid": "7b11aa65de2dc60d2a7f365520f1a76683c0766a",
        "source_lfs_sha256": "8142d6e6728358adf47c090e095b410f42e867480a9e350791fa6b55056e057d",
        "r9_local_computed_sha256": None,
    },
    "model-00002-of-00004.safetensors": {
        "size_bytes": 4976802816,
        "is_lfs": True,
        "source_git_oid": "2415d7cffa96ab80a64df85cc07b3aed3bed4c5b",
        "source_lfs_sha256": "b184be136177ee7840212c1b27e5ac7ecb72399e73205b83a60145f3bebb906f",
        "r9_local_computed_sha256": None,
    },
    "model-00003-of-00004.safetensors": {
        "size_bytes": 4968397360,
        "is_lfs": True,
        "source_git_oid": "1c46c1e92757249d0ed548d8ec5a5ca18f8944f8",
        "source_lfs_sha256": "e52d1d178b3a3f49496d65fde9e928743993b9a2d8159bb0ab3f1beff57c5d97",
        "r9_local_computed_sha256": None,
    },
    "model-00004-of-00004.safetensors": {
        "size_bytes": 2780953384,
        "is_lfs": True,
        "source_git_oid": "8fc6f82cad2556f6bda85ba86fae64a9a0f595ef",
        "source_lfs_sha256": "573d3bfc42fff692ad131234a32db15266f33a78b5b7db0a101425628a37c1ec",
        "r9_local_computed_sha256": None,
    },
    "model.safetensors.index.json": {
        "size_bytes": 35838,
        "is_lfs": False,
        "source_git_oid": "e03bed6ac13331175c001f917199fc492a927bf1",
        "source_lfs_sha256": None,
        "r9_local_computed_sha256": "b84d6ebdcbaa08a91d99947222b5ee792a4503f6e4e857c07fb6cf2a3c8a2117",
    },
    "tokenizer.json": {
        "size_bytes": 3602758,
        "is_lfs": False,
        "source_git_oid": "b56e7d04e7cbdd53e2e28da4e2d25a8e1c566161",
        "source_lfs_sha256": None,
        "r9_local_computed_sha256": None,
    },
    "tokenizer.model": {
        "size_bytes": 1033105,
        "is_lfs": True,
        "source_git_oid": "8306c8232dd5cff9e4674594e06981dedd8c1a03",
        "source_lfs_sha256": "386c49cf943d71aa110361135338c50e38beeff0a66593480421f37b319e1a39",
        "r9_local_computed_sha256": None,
    },
    "tokenizer_config.json": {
        "size_bytes": 320,
        "is_lfs": False,
        "source_git_oid": "8c21650a053be75f842c598ad24396a33d755add",
        "source_lfs_sha256": None,
        "r9_local_computed_sha256": "80261d812f5b1bfff14b038e71c4ed36adc14b4e44d8e688817dcd8fed9bb8f3",
    },
}

EXPECTED_BASE_CONFIG_FIELDS: dict[str, Any] = {
    "model_type": "llama",
    "hidden_size": 4096,
    "num_hidden_layers": 48,
    "vocab_size": 64000,
    "max_position_embeddings": 4096,
    "eos_token_id": 2,
    "bos_token_id": 1,
}

ADAPTER_V18_BASELINE: dict[str, dict[str, Any]] = {
    "adapter_config.json": {
        "size_bytes": 1195,
        "presealed_sha256": "6516d5f886acb2aeab34ece66dc07f2590456481d1b485fdf79d53c7f9bca9fc",
        "git_oid": None,
    },
    "adapter_model.safetensors": {
        "size_bytes": 217931936,
        "presealed_sha256": "dc4fbe1af62e6847fb883c13718edc7d53e42017ce60f8f4691301dd0dc0eedd",
        "git_oid": None,
        "tensor_count": 672,
        "lora_pair_count": 336,
        "dtypes": ["F32"],
    },
}

EXPECTED_ADAPTER_V18_CONFIG: dict[str, Any] = {
    "peft_type": "LORA",
    "task_type": "CAUSAL_LM",
    "base_model_name_or_path": "01-ai/Yi-1.5-9B",
    "revision": None,
    "r": 16,
    "lora_alpha": 32,
    "bias": "none",
    "target_modules": ["down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"],
}

BASELINE_GAPS: tuple[str, ...] = (
    "tokenizer.json:source_git_oid_only_no_source_lfs_sha256_or_r9_local_sha256",
    "base_non_lfs_config_and_index:source_git_oid_plus_r9_local_sha256_only_no_source_lfs_sha256",
    "adapter_config.json:revision_is_null_requires_pinned_base_verification_at_load",
    "adapter_v18:no_public_hf_git_oid_relies_on_presealed_manifest_entry_sha256",
    "protocol_vs_model_profiles_mismatch:frozen_protocol_v2_float16_vs_primary_profile_bfloat16_with_fallback",
    "no_local_base_9b_weights_verified_in_offline_windows_env",
)


def baseline_canonical_dict() -> dict[str, Any]:
    return {
        "baseline_id": BASELINE_ID,
        "repo_id": EXPECTED_REPO_ID,
        "revision": EXPECTED_REVISION,
        "adapter_version": EXPECTED_ADAPTER_VERSION,
        "adapter_slot": EXPECTED_ADAPTER_SLOT,
        "adapter_track": EXPECTED_ADAPTER_TRACK,
        "adapter_parent": EXPECTED_ADAPTER_PARENT,
        "archive_recorded_sha256": EXPECTED_ARCHIVE_RECORDED_SHA256,
        "source_base_intake_sha256": SOURCE_BASE_INTAKE_SHA256,
        "source_v18_intake_sha256": SOURCE_V18_INTAKE_SHA256,
        "base_files": BASE_FILES_BASELINE,
        "base_config_fields": EXPECTED_BASE_CONFIG_FIELDS,
        "adapter_v18_files": ADAPTER_V18_BASELINE,
        "adapter_v18_config": EXPECTED_ADAPTER_V18_CONFIG,
    }


BASELINE_SHA256 = hashlib.sha256(
    json.dumps(baseline_canonical_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_oid_file(path: Path) -> str:
    """Compute canonical Git blob SHA-1 object ID (`sha1(b'blob <len>\\0' + bytes)`)."""
    size = path.stat().st_size
    h = hashlib.sha1()
    h.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_against_independent_baseline(manifest_raw: dict[str, Any]) -> dict[str, Any]:
    """Check manifest declarations and hashes against the sealed baseline (NEVER trusts self-filled authority_kind)."""
    issues: list[str] = []
    if not isinstance(manifest_raw, dict):
        return {"ok": False, "baseline_id": BASELINE_ID, "baseline_sha256": BASELINE_SHA256, "issues": ["manifest_not_dict"], "gaps": list(BASELINE_GAPS)}
    if manifest_raw.get("synthetic_fixture") is True:
        issues.append("manifest_marked_synthetic_fixture")
    if str(manifest_raw.get("expected_base_name_or_path") or "") != EXPECTED_REPO_ID:
        issues.append("manifest_base_repo_mismatch")
    if str(manifest_raw.get("revision") or "") != EXPECTED_REVISION:
        issues.append("manifest_revision_mismatch_independent_baseline")
    if str(manifest_raw.get("target_version") or "") != EXPECTED_ADAPTER_VERSION:
        issues.append("manifest_target_version_not_v18")
    if str(manifest_raw.get("expected_slot") or "") != EXPECTED_ADAPTER_SLOT:
        issues.append("manifest_expected_slot_not_soul")
    mf_track = str(manifest_raw.get("expected_track") or manifest_raw.get("model_track") or "").strip()
    if mf_track and mf_track != EXPECTED_ADAPTER_TRACK:
        issues.append(f"manifest_track_mismatch:{mf_track}")
    mf_base_id = str(manifest_raw.get("baseline_id") or "").strip()
    if mf_base_id and mf_base_id != BASELINE_ID:
        issues.append(f"manifest_baseline_id_mismatch:{mf_base_id}")
    mf_base_sha = str(manifest_raw.get("baseline_sha256") or "").strip()
    if mf_base_sha and mf_base_sha.lower() != BASELINE_SHA256:
        issues.append("manifest_baseline_sha256_mismatch")

    bmap = manifest_raw.get("base_files_sha256")
    if not isinstance(bmap, dict):
        issues.append("manifest_missing_base_files_sha256")
    else:
        for fn, spec in sorted(BASE_FILES_BASELINE.items()):
            if fn not in bmap:
                issues.append(f"manifest_missing_base_file:{fn}")
                continue
            got = str(bmap[fn] or "").lower()
            if spec["is_lfs"]:
                if got != str(spec["source_lfs_sha256"]).lower():
                    issues.append(f"manifest_base_lfs_sha256_mismatch:{fn}")
            elif spec["r9_local_computed_sha256"] is not None:
                if got != str(spec["r9_local_computed_sha256"]).lower():
                    issues.append(f"manifest_base_small_sha256_mismatch:{fn}")
            else:
                # tokenizer.json has no source LFS SHA-256 or R9 local SHA-256; disk Git blob OID check is mandatory.
                if len(got) != 64 or any(c not in "0123456789abcdef" for c in got):
                    issues.append(f"manifest_base_sha256_invalid_format:{fn}")

    amap = manifest_raw.get("adapter_files_sha256")
    if not isinstance(amap, dict):
        issues.append("manifest_missing_adapter_files_sha256")
    else:
        if set(amap.keys()) != set(ADAPTER_V18_BASELINE.keys()):
            issues.append(f"manifest_adapter_file_set_mismatch:{sorted(amap.keys())}")
        for fn, spec in sorted(ADAPTER_V18_BASELINE.items()):
            got = str(amap.get(fn) or "").lower()
            if got != str(spec["presealed_sha256"]).lower():
                issues.append(f"manifest_adapter_sha256_mismatch:{fn}")

    return {
        "ok": len(issues) == 0,
        "baseline_id": BASELINE_ID,
        "baseline_sha256": BASELINE_SHA256,
        "issues": issues,
        "gaps": list(BASELINE_GAPS),
    }


def verify_assets_against_independent_baseline(
    model_path: str | Path,
    adapter_path: str | Path,
    *,
    compute_large_hashes: bool = True,
) -> dict[str, Any]:
    """Verify local Base + v18 files directly against the sealed independent baseline.

    Used identically both pre-startup and at acceptance/pre-publish.
    """
    mp = Path(model_path).expanduser().resolve()
    ap = Path(adapter_path).expanduser().resolve()
    issues: list[str] = []
    file_results: dict[str, dict[str, Any]] = {}

    if not mp.is_dir():
        issues.append("base_model_dir_missing")
    else:
        for fn, spec in sorted(BASE_FILES_BASELINE.items()):
            fp = mp / fn
            entry: dict[str, Any] = {
                "group": "base",
                "is_lfs": bool(spec["is_lfs"]),
                "expected_size_bytes": int(spec["size_bytes"]),
                "expected_source_git_oid": spec["source_git_oid"],
                "expected_source_lfs_sha256": spec["source_lfs_sha256"],
                "expected_r9_local_sha256": spec["r9_local_computed_sha256"],
                "hash_kind_checked": "lfs_content_sha256" if spec["is_lfs"] else "git_blob_oid_sha1",
                "ok": False,
            }
            if not fp.is_file():
                issues.append(f"baseline_missing_base_file:{fn}")
                file_results[f"base/{fn}"] = entry
                continue
            actual_sz = int(fp.stat().st_size)
            entry["actual_size_bytes"] = actual_sz
            if actual_sz != int(spec["size_bytes"]):
                issues.append(f"baseline_base_size_mismatch:{fn}:{actual_sz}!={spec['size_bytes']}")
                file_results[f"base/{fn}"] = entry
                continue
            if spec["is_lfs"]:
                if compute_large_hashes or actual_sz <= 10 * 1024 * 1024:
                    got_sha = sha256_file(fp)
                    entry["actual_sha256"] = got_sha
                    if got_sha != str(spec["source_lfs_sha256"]).lower():
                        issues.append(f"baseline_base_lfs_sha256_mismatch:{fn}")
                    else:
                        entry["ok"] = True
                else:
                    entry["ok"] = False
                    entry["hash_skipped_large"] = True
                    issues.append(f"baseline_base_lfs_hash_not_computed:{fn}")
            else:
                got_oid = git_blob_oid_file(fp)
                entry["actual_git_oid"] = got_oid
                oid_ok = (got_oid == str(spec["source_git_oid"]).lower())
                if not oid_ok:
                    issues.append(f"baseline_base_git_oid_mismatch:{fn}")
                local_ref = spec["r9_local_computed_sha256"]
                sha_ok = True
                if local_ref is not None:
                    got_sha = sha256_file(fp)
                    entry["actual_sha256"] = got_sha
                    if got_sha != str(local_ref).lower():
                        sha_ok = False
                        issues.append(f"baseline_base_local_cross_sha256_mismatch:{fn}")
                else:
                    entry["gap_note"] = "source_git_oid_only_no_source_lfs_sha256_or_r9_local_sha256"
                    entry["actual_sha256"] = sha256_file(fp)
                entry["ok"] = (oid_ok and sha_ok)
            file_results[f"base/{fn}"] = entry

        extra_shards = sorted(p.name for p in mp.glob("*.safetensors") if p.name not in BASE_FILES_BASELINE)
        if extra_shards:
            issues.append(f"baseline_unexpected_extra_base_shards:{extra_shards}")

    if not ap.is_dir():
        issues.append("adapter_dir_missing")
    else:
        for fn, spec in sorted(ADAPTER_V18_BASELINE.items()):
            fp = ap / fn
            entry = {
                "group": "adapter_v18",
                "is_lfs": False,
                "expected_size_bytes": int(spec["size_bytes"]),
                "expected_source_git_oid": None,
                "expected_presealed_sha256": spec["presealed_sha256"],
                "hash_kind_checked": "independent_presealed_sha256",
                "ok": False,
            }
            if not fp.is_file():
                issues.append(f"baseline_missing_adapter_file:{fn}")
                file_results[f"adapter/{fn}"] = entry
                continue
            actual_sz = int(fp.stat().st_size)
            entry["actual_size_bytes"] = actual_sz
            if actual_sz != int(spec["size_bytes"]):
                issues.append(f"baseline_adapter_size_mismatch:{fn}:{actual_sz}!={spec['size_bytes']}")
                file_results[f"adapter/{fn}"] = entry
                continue
            got_sha = sha256_file(fp)
            entry["actual_sha256"] = got_sha
            if got_sha != str(spec["presealed_sha256"]).lower():
                issues.append(f"baseline_adapter_sha256_mismatch:{fn}")
            else:
                entry["ok"] = True
            file_results[f"adapter/{fn}"] = entry

        extra_adp_w = sorted(p.name for p in ap.glob("*.safetensors") if p.name not in ADAPTER_V18_BASELINE)
        if extra_adp_w:
            issues.append(f"baseline_unexpected_extra_adapter_weights:{extra_adp_w}")

        acfg_p = ap / "adapter_config.json"
        if acfg_p.is_file():
            try:
                acfg = json.loads(acfg_p.read_text(encoding="utf-8"))
                for k, exp_v in EXPECTED_ADAPTER_V18_CONFIG.items():
                    got_v = acfg.get(k)
                    if k == "target_modules":
                        got_norm = sorted(str(x) for x in (got_v or [])) if isinstance(got_v, list) else got_v
                        if got_norm != exp_v:
                            issues.append(f"baseline_adapter_config_mismatch:{k}")
                    elif got_v != exp_v:
                        issues.append(f"baseline_adapter_config_mismatch:{k}")
            except Exception as exc:
                issues.append(f"baseline_adapter_config_unparseable:{type(exc).__name__}")

    return {
        "ok": len(issues) == 0,
        "baseline_id": BASELINE_ID,
        "baseline_sha256": BASELINE_SHA256,
        "source_base_intake_sha256": SOURCE_BASE_INTAKE_SHA256,
        "source_v18_intake_sha256": SOURCE_V18_INTAKE_SHA256,
        "issues": issues,
        "files": file_results,
        "gaps": list(BASELINE_GAPS),
    }
