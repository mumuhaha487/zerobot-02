"""Global fail-closed backbone guard: ONLY 01-ai/Yi-1.5-9B Base (pinned revision) is allowed.

Zero torch/transformers imports: executes strictly BEFORE any model load so non-Yi,
Qwen/0.5B, Chat variants, wrong revisions, missing tokenizers, or unverified formal
adapters are rejected immediately with an explicit error.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ALLOWED_REPO_ID = "01-ai/Yi-1.5-9B"
ALLOWED_REVISION = "80d5471b1eae28beae33e06eadbd4b48e74d4ce1"
LOAD_ATTESTATION_SCHEMA_LEGACY_V1 = "zb02_load_attestation_v1"
LOAD_ATTESTATION_SCHEMA_V2 = "zb02_load_attestation_v2"
RUN_GENESIS_SCHEMA_V2 = "zb02_run_genesis_v2"
EXPECTED_MODEL_TYPE = "llama"
EXPECTED_HIDDEN_SIZE = 4096
EXPECTED_NUM_LAYERS = 48
EXPECTED_VOCAB_SIZE = 64000
EXPECTED_MAX_CTX = 4096
EXPECTED_WEIGHT_SHARDS = (
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
    "model-00004-of-00004.safetensors",
)
REQUIRED_TOKENIZER_FILES = ("tokenizer.model", "tokenizer.json", "tokenizer_config.json")
FORBIDDEN_NAME_MARKERS = ("qwen", "0.5b", "05b", "chat", "instruct", "tiny", "mini", "phi-", "gemma", "deepseek", "llama-3")


class DisallowedBackboneError(RuntimeError):
    """Raised before loading when a model/config/revision/tokenizer/adapter violates Yi-1.5-9B Base policy."""


def reject_non_yi_choice(name: str, *, context: str = "backbone") -> None:
    low = str(name or "").strip().lower()
    if any(tok in low for tok in FORBIDDEN_NAME_MARKERS):
        raise DisallowedBackboneError(
            f"[POLICY BLOCK:{context}] 禁止使用非 Yi-1.5-9B Base 模型/后端：{name!r}。"
            f"唯一允许底座为 {ALLOWED_REPO_ID} @ {ALLOWED_REVISION}（严禁回退小模型或 Chat）。"
        )


def _validate_safetensors_header(path: Path) -> None:
    """Reject empty, 1-byte, truncated, or corrupt safetensors files before loading."""
    size = path.stat().st_size
    if size < 16:
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] safetensors 分片过小/伪造（{path.name} 仅 {size} 字节，无法构成有效头部）。"
        )
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise DisallowedBackboneError(f"[POLICY BLOCK] safetensors 头部长度读取失败：{path.name}")
        header_len = int.from_bytes(raw_len, "little", signed=False)
        if header_len <= 2 or header_len > 64 * 1024 * 1024 or (8 + header_len) >= size:
            raise DisallowedBackboneError(
                f"[POLICY BLOCK] safetensors 头部越界或数据区为空（{path.name} header_len={header_len}, size={size}）。"
            )
        header_bytes = fh.read(header_len)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except Exception as exc:
        raise DisallowedBackboneError(f"[POLICY BLOCK] safetensors 头部 JSON 损坏（{path.name}）：{exc}") from exc
    if not isinstance(header, dict):
        raise DisallowedBackboneError(f"[POLICY BLOCK] safetensors 头部非字典：{path.name}")
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    if not tensors:
        raise DisallowedBackboneError(f"[POLICY BLOCK] safetensors 不含任何张量条目：{path.name}")
    data_bytes = size - 8 - header_len
    for tname, tmeta in list(tensors.items())[:20]:
        if not isinstance(tmeta, dict) or "data_offsets" not in tmeta:
            raise DisallowedBackboneError(f"[POLICY BLOCK] safetensors 张量元数据缺失（{path.name}:{tname}）。")
        offs = tmeta["data_offsets"]
        if not (isinstance(offs, list) and len(offs) == 2 and 0 <= int(offs[0]) <= int(offs[1]) <= data_bytes):
            raise DisallowedBackboneError(
                f"[POLICY BLOCK] safetensors 张量偏移越界（{path.name}:{tname} offs={offs}, data_bytes={data_bytes}）。"
            )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_yi9b_base_dir(
    model_dir: str | Path,
    *,
    expected_repo_id: str = ALLOWED_REPO_ID,
    expected_revision: str = ALLOWED_REVISION,
    source_revision: str | None = None,
    compute_weight_hashes: bool = False,
) -> dict[str, Any]:
    """Validate local Yi-1.5-9B Base directory strictly BEFORE importing torch/loading weights."""
    if expected_repo_id != ALLOWED_REPO_ID:
        raise DisallowedBackboneError(f"[POLICY BLOCK] 不允许的仓库声明：{expected_repo_id!r} != {ALLOWED_REPO_ID!r}")
    if expected_revision != ALLOWED_REVISION:
        raise DisallowedBackboneError(f"[POLICY BLOCK] 不允许的修订声明：{expected_revision!r} != {ALLOWED_REVISION!r}")
    if not model_dir:
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] 缺少 Yi-1.5-9B Base 目录（唯一允许 {ALLOWED_REPO_ID} @ {ALLOWED_REVISION}），禁止回退小模型。"
        )
    mp = Path(model_dir).expanduser().resolve()
    reject_non_yi_choice(str(mp), context="model_dir")
    if not mp.is_dir():
        raise DisallowedBackboneError(f"[POLICY BLOCK] Yi-1.5-9B Base 目录不存在：{mp}")

    cfg_path = mp / "config.json"
    if not cfg_path.is_file():
        raise DisallowedBackboneError(f"[POLICY BLOCK] 缺少 config.json：{cfg_path}")
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DisallowedBackboneError(f"[POLICY BLOCK] config.json 无法解析：{exc}") from exc

    mtype = str(cfg.get("model_type") or "")
    hsize = int(cfg.get("hidden_size", -1))
    nlayers = int(cfg.get("num_hidden_layers", -1))
    vsize = int(cfg.get("vocab_size", -1))
    mctx = int(cfg.get("max_position_embeddings", -1))
    name_field = str(cfg.get("_name_or_path") or "")
    if name_field:
        reject_non_yi_choice(name_field, context="config._name_or_path")
    if mtype != EXPECTED_MODEL_TYPE or hsize != EXPECTED_HIDDEN_SIZE or nlayers != EXPECTED_NUM_LAYERS:
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] 模型结构与 Yi-1.5-9B Base 不符："
            f"model_type={mtype!r}, hidden_size={hsize}, num_hidden_layers={nlayers}"
        )
    if vsize != EXPECTED_VOCAB_SIZE or mctx != EXPECTED_MAX_CTX:
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] 词表或上下文长度与 Yi-1.5-9B Base 不符："
            f"vocab_size={vsize}, max_position_embeddings={mctx}"
        )

    for tf in REQUIRED_TOKENIZER_FILES:
        tp = mp / tf
        if not tp.is_file() or tp.stat().st_size <= 0:
            raise DisallowedBackboneError(f"[POLICY BLOCK] 缺少或为空的分词器文件：{tf}")
    tok_cfg_path = mp / "tokenizer_config.json"
    try:
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DisallowedBackboneError(f"[POLICY BLOCK] tokenizer_config.json 无法解析：{exc}") from exc
    if tok_cfg.get("chat_template"):
        raise DisallowedBackboneError("[POLICY BLOCK] 检测到 tokenizer_config.json 含 chat_template，疑似 Chat/Instruct 模型，已拒绝。")

    idx_path = mp / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise DisallowedBackboneError("[POLICY BLOCK] 缺少 model.safetensors.index.json，拒绝加载未核验分片。")
    try:
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = idx_data.get("weight_map") or {}
        idx_shards = sorted(set(str(v) for v in wmap.values()))
    except Exception as exc:
        raise DisallowedBackboneError(f"[POLICY BLOCK] model.safetensors.index.json 无法解析：{exc}") from exc
    if tuple(idx_shards) != EXPECTED_WEIGHT_SHARDS:
        raise DisallowedBackboneError(f"[POLICY BLOCK] 权重分片集合不符：{idx_shards}")
    actual_shards = sorted(p.name for p in mp.glob("*.safetensors"))
    if tuple(actual_shards) != EXPECTED_WEIGHT_SHARDS:
        raise DisallowedBackboneError(f"[POLICY BLOCK] 实际 safetensors 文件集合不符：{actual_shards}")
    for sh in EXPECTED_WEIGHT_SHARDS:
        sp = mp / sh
        if sp.stat().st_size <= 0:
            raise DisallowedBackboneError(f"[POLICY BLOCK] 权重分片为空：{sh}")
        _validate_safetensors_header(sp)

    # Collect ALL available revision & repo declarations; NEVER let default arg mask a conflict!
    rev_sources: dict[str, str] = {}
    if source_revision is not None and str(source_revision).strip():
        rev_sources["source_revision_arg"] = str(source_revision).strip()
    meta_file = mp / "source_manifest.json"
    if meta_file.is_file():
        try:
            sm = json.loads(meta_file.read_text(encoding="utf-8"))
            sm_rev = str(sm.get("revision") or sm.get("commit") or "").strip()
            sm_repo = str(sm.get("repo_id") or "").strip()
            if sm_repo and sm_repo != ALLOWED_REPO_ID:
                raise DisallowedBackboneError(f"[POLICY BLOCK] source_manifest repo_id 不符：{sm_repo!r}")
            if sm_rev:
                rev_sources["source_manifest.json"] = sm_rev
        except DisallowedBackboneError:
            raise
        except Exception as exc:
            raise DisallowedBackboneError(f"[POLICY BLOCK] source_manifest.json 无法解析：{exc}") from exc
    if mp.parent.name == "snapshots" and len(mp.name) == 40:
        rev_sources["hf_snapshot_dir"] = mp.name
    if not rev_sources:
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] 缺少来源修订声明（须显式传入 source_revision 或提供 source_manifest.json），期望 {ALLOWED_REVISION}。"
        )
    distinct_revs = sorted(set(rev_sources.values()))
    if len(distinct_revs) > 1:
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] 来源修订存在冲突（禁止用默认修订掩盖冲突）：{rev_sources!r}"
        )
    resolved_rev = distinct_revs[0]
    if resolved_rev != ALLOWED_REVISION:
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] 来源修订不符：{resolved_rev!r} != {ALLOWED_REVISION!r} (sources={rev_sources!r})"
        )

    hashes: dict[str, str] = {
        "config.json": _sha256_file(cfg_path),
        "tokenizer.model": _sha256_file(mp / "tokenizer.model"),
        "tokenizer.json": _sha256_file(mp / "tokenizer.json"),
        "tokenizer_config.json": _sha256_file(tok_cfg_path),
        "model.safetensors.index.json": _sha256_file(idx_path),
    }
    if compute_weight_hashes:
        for sh in EXPECTED_WEIGHT_SHARDS:
            hashes[sh] = _sha256_file(mp / sh)

    return {
        "repo_id": ALLOWED_REPO_ID,
        "revision": resolved_rev,
        "model_type": mtype,
        "hidden_size": hsize,
        "num_hidden_layers": nlayers,
        "vocab_size": vsize,
        "max_position_embeddings": mctx,
        "weight_shards": list(EXPECTED_WEIGHT_SHARDS),
        "files_sha256": hashes,
    }


def require_adapter_for_formal(
    *,
    is_formal: bool,
    adapter_path: str | Path | None,
    trusted_manifest_path: str | Path | None,
    model_path: str | Path | None = None,
) -> None:
    if not is_formal:
        return
    if not adapter_path or not trusted_manifest_path:
        raise DisallowedBackboneError(
            "[POLICY BLOCK] 正式个体（is_formal=true）必须同时提供经核验的 v18 适配器与外部可信清单。"
        )
    ap = Path(adapter_path)
    mp = Path(trusted_manifest_path)
    if not ap.is_dir() or not (ap / "adapter_config.json").is_file():
        raise DisallowedBackboneError(f"[POLICY BLOCK] 正式适配器目录无效或缺失 adapter_config.json：{ap}")
    if not mp.is_file():
        raise DisallowedBackboneError(f"[POLICY BLOCK] 外部可信清单不存在：{mp}")
    # Never allow either candidate directory (adapter OR base model!) to vouch for itself!
    mp_res = mp.resolve()
    ap_res = ap.resolve()
    if mp_res == ap_res or ap_res in mp_res.parents:
        raise DisallowedBackboneError(
            "[POLICY BLOCK] 外部可信清单不能置于待验适配器目录内部（禁止待验目录自证可信）。"
        )
    if model_path:
        bp_res = Path(model_path).resolve()
        if mp_res == bp_res or bp_res in mp_res.parents:
            raise DisallowedBackboneError(
                "[POLICY BLOCK] 外部可信清单不能置于待验底座目录内部（禁止待验底座自证可信）。"
            )


def compute_invariant_runtime_proof_sha256(proof: dict[str, Any]) -> str:
    """Recomputable SHA-256 over invariant live-loaded model/hardware/adapter/quantization facts."""
    keys = (
        "model_type",
        "hidden_size",
        "num_hidden_layers",
        "vocab_size",
        "active_adapters",
        "is_loaded_in_4bit",
        "quantization",
        "param_dtypes",
        "param_devices",
        "trainable_tensors",
        "total_param_count",
        "lora_param_count",
        "linear4bit_module_count",
        "named_parameters_inspected",
        "model_eval",
        "cuda_available",
        "cuda_device_name",
    )
    payload = {k: proof.get(k) for k in keys}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def compute_run_genesis_binding_sha256(
    *,
    run_id: str,
    run_genesis_nonce: str,
    identity_sha256: str,
    created_utc: str,
    schema: str = RUN_GENESIS_SCHEMA_V2,
) -> str:
    """Recomputable SHA-256 anchoring a single run's immutable genesis provenance."""
    rid = str(run_id or "").strip()
    nonce = str(run_genesis_nonce or "").strip()
    id_sha = str(identity_sha256 or "").strip()
    c_utc = str(created_utc or "").strip()
    sch = str(schema or "").strip()
    if sch != RUN_GENESIS_SCHEMA_V2:
        raise ValueError(f"unsupported_run_genesis_schema:{sch!r}")
    if not rid or not nonce or not id_sha or not c_utc:
        raise ValueError("run_genesis_binding_missing_required_fields")
    payload = {
        "schema": sch,
        "run_id": rid,
        "run_genesis_nonce": nonce,
        "identity_sha256": id_sha,
        "created_utc": c_utc,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def verify_run_genesis_chain(
    *,
    run_id: str,
    run_genesis_nonce: str,
    identity_sha256: str,
    created_utc: str,
    expected_binding_sha256: str,
    schema: str = RUN_GENESIS_SCHEMA_V2,
) -> tuple[bool, str]:
    """Verify immutable run-genesis binding without trusting bare editable metadata."""
    try:
        got = compute_run_genesis_binding_sha256(
            run_id=run_id,
            run_genesis_nonce=run_genesis_nonce,
            identity_sha256=identity_sha256,
            created_utc=created_utc,
            schema=schema,
        )
    except ValueError as exc:
        return False, str(exc)
    exp = str(expected_binding_sha256 or "").strip()
    if not exp or got != exp:
        return False, "run_genesis_binding_sha256_mismatch"
    return True, "ok"


def compute_load_attestation_sha256(record: dict[str, Any]) -> str:
    """Recomputable SHA-256 binding a single load instance to its measured invariant proof & baseline.

    - `zb02_load_attestation_v2` (active): REQUIRES non-empty `run_genesis_nonce` and includes it in the digest.
    - `zb02_load_attestation_v1` (legacy read-only): preserves historical v1 digest without `run_genesis_nonce`.
    """
    schema = str(record.get("proof_schema") or "").strip()
    if schema == LOAD_ATTESTATION_SCHEMA_V2:
        nonce = str(record.get("run_genesis_nonce") or "").strip()
        if not nonce:
            raise ValueError("zb02_load_attestation_v2_requires_run_genesis_nonce")
        keys = (
            "proof_schema",
            "load_instance_id",
            "run_id",
            "run_genesis_nonce",
            "loaded_utc",
            "pid",
            "mode",
            "repo_id",
            "revision",
            "baseline_id",
            "baseline_sha256",
            "manifest_sha256",
            "base_files_sha256",
            "adapter_files_sha256",
            "model_identity_sha256",
            "invariant_runtime_proof_sha256",
            "runtime_attestation",
        )
    elif schema == LOAD_ATTESTATION_SCHEMA_LEGACY_V1:
        keys = (
            "proof_schema",
            "load_instance_id",
            "run_id",
            "loaded_utc",
            "pid",
            "mode",
            "repo_id",
            "revision",
            "baseline_id",
            "baseline_sha256",
            "manifest_sha256",
            "base_files_sha256",
            "adapter_files_sha256",
            "model_identity_sha256",
            "invariant_runtime_proof_sha256",
            "runtime_attestation",
        )
    else:
        raise ValueError(f"unsupported_load_attestation_schema:{schema!r}")
    payload = {k: record.get(k) for k in keys}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def verify_loaded_runtime_object(
    *,
    model: Any,
    tokenizer: Any,
    expected_adapter: str | None = "v18",
    require_nf4: bool = True,
    expected_compute_dtype: str | None = None,
    torch_mod: Any = None,
) -> dict[str, Any]:
    """Post-load identity & quantization check on the ACTUAL live model object (never fills defaults!)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        raise DisallowedBackboneError("[POLICY BLOCK] 实际加载对象缺少 .config，无法核验运行身份。")
    mtype = getattr(cfg, "model_type", None)
    hsize = getattr(cfg, "hidden_size", None)
    nlayers = getattr(cfg, "num_hidden_layers", None)
    vsize = getattr(cfg, "vocab_size", None)
    if mtype != EXPECTED_MODEL_TYPE or hsize != EXPECTED_HIDDEN_SIZE or nlayers != EXPECTED_NUM_LAYERS or vsize != EXPECTED_VOCAB_SIZE:
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] 实际加载模型结构不符：model_type={mtype!r}, hidden_size={hsize!r}, "
            f"num_hidden_layers={nlayers!r}, vocab_size={vsize!r}"
        )
    active_adapters = getattr(model, "active_adapters", None)
    if active_adapters is None:
        aa_raw = getattr(model, "active_adapter", None)
        active_adapters = [aa_raw] if aa_raw else []
    else:
        active_adapters = list(active_adapters)
    active_adapters = [str(x) for x in active_adapters]
    if expected_adapter is not None:
        if active_adapters != [str(expected_adapter)]:
            raise DisallowedBackboneError(
                f"[POLICY BLOCK] 实际加载对象必须仅启用单一指定适配器 [{expected_adapter!r}]"
                f"（拒绝缺失或与其他适配器并存：active_adapters={active_adapters!r}）。"
            )
        peft_cfg = getattr(model, "peft_config", None)
        if peft_cfg is not None:
            if not isinstance(peft_cfg, dict) or expected_adapter not in peft_cfg:
                raise DisallowedBackboneError(
                    f"[POLICY BLOCK] 实际加载对象 peft_config 不含指定适配器 {expected_adapter!r}。"
                )
        if getattr(model, "disable_adapter", False) is True:
            raise DisallowedBackboneError("[POLICY BLOCK] 实际加载对象处于 disable_adapter=True 状态，适配器未生效。")
    tok_cfg = getattr(tokenizer, "init_kwargs", None) or {}
    if getattr(tokenizer, "chat_template", None) or tok_cfg.get("chat_template"):
        raise DisallowedBackboneError("[POLICY BLOCK] 实际加载分词器包含 chat_template，已拒绝。")

    # Fail-closed NF4 4-bit double-quant verification (never assumes default when missing!).
    is_loaded_4bit = bool(getattr(model, "is_loaded_in_4bit", False))
    qcfg = getattr(cfg, "quantization_config", None)
    if qcfg is None:
        base_m = getattr(model, "base_model", None)
        base_inner = getattr(base_m, "model", None) if base_m is not None else None
        qcfg = getattr(getattr(base_inner, "config", None), "quantization_config", None) if base_inner is not None else None
        if not is_loaded_4bit and base_inner is not None:
            is_loaded_4bit = bool(getattr(base_inner, "is_loaded_in_4bit", False))

    def _qget(obj: Any, key: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    q_load_in_4bit = _qget(qcfg, "load_in_4bit")
    q_type = str(_qget(qcfg, "bnb_4bit_quant_type") or "").strip().lower()
    q_double = _qget(qcfg, "bnb_4bit_use_double_quant")
    q_compute = str(_qget(qcfg, "bnb_4bit_compute_dtype") or "").strip().lower()
    nf4_verified = bool(
        is_loaded_4bit
        and q_load_in_4bit is True
        and q_type == "nf4"
        and q_double is True
    )
    if require_nf4 and not nf4_verified:
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] 实际加载对象未通过 NF4 双量化 4-bit 核验："
            f"is_loaded_in_4bit={is_loaded_4bit!r}, qcfg.load_in_4bit={q_load_in_4bit!r}, "
            f"bnb_4bit_quant_type={q_type!r}, bnb_4bit_use_double_quant={q_double!r}"
        )
    if expected_compute_dtype is not None:
        exp_cd = str(expected_compute_dtype).strip().lower().replace("torch.", "")
        got_cd = q_compute.replace("torch.", "")
        if not got_cd or got_cd != exp_cd:
            raise DisallowedBackboneError(
                f"[POLICY BLOCK] 实际计算精度与要求不符：got={q_compute!r}, expected={expected_compute_dtype!r}"
            )

    # Check frozen parameters, actual device/dtype, LoRA weights, and 4-bit quantized modules.
    trainable = 0
    total_param_count = 0
    lora_param_count = 0
    dtypes: set[str] = set()
    devices: set[str] = set()
    named_fn = getattr(model, "named_parameters", None)
    named_inspected = False
    if callable(named_fn):
        named_inspected = True
        for pname, p in named_fn():
            total_param_count += 1
            if getattr(p, "requires_grad", False):
                trainable += 1
            if "lora_" in str(pname).lower():
                lora_param_count += 1
            dtypes.add(str(p.dtype))
            devices.add(str(p.device))
    else:
        for p in model.parameters():
            total_param_count += 1
            if getattr(p, "requires_grad", False):
                trainable += 1
            dtypes.add(str(p.dtype))
            devices.add(str(p.device))
    if trainable != 0:
        raise DisallowedBackboneError(f"[POLICY BLOCK] 实际加载模型未完全冻结（trainable_tensors={trainable}）。")

    linear4bit_module_count = 0
    mods_fn = getattr(model, "modules", None)
    if callable(mods_fn):
        for mod in mods_fn():
            mcls = type(mod).__name__.lower()
            if "linear4bit" in mcls or getattr(getattr(mod, "weight", None), "quant_state", None) is not None:
                linear4bit_module_count += 1

    train_attr = getattr(model, "training", None)
    model_eval: bool | None = (not bool(train_attr)) if isinstance(train_attr, bool) else None
    cuda_available = False
    cuda_device_name: str | None = None
    if torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None and callable(getattr(cuda_mod, "is_available", None)):
            cuda_available = bool(cuda_mod.is_available())
            if cuda_available and callable(getattr(cuda_mod, "get_device_name", None)):
                try:
                    cuda_device_name = str(cuda_mod.get_device_name(0))
                except Exception:
                    cuda_device_name = None

    out = {
        "model_type": mtype,
        "hidden_size": int(hsize),
        "num_hidden_layers": int(nlayers),
        "vocab_size": int(vsize),
        "active_adapters": [str(x) for x in active_adapters],
        "is_loaded_in_4bit": is_loaded_4bit,
        "quantization": {
            "load_in_4bit": q_load_in_4bit is True,
            "bnb_4bit_quant_type": q_type or None,
            "bnb_4bit_use_double_quant": q_double is True,
            "bnb_4bit_compute_dtype": q_compute or None,
            "nf4_verified": nf4_verified,
        },
        "param_dtypes": sorted(dtypes),
        "param_devices": sorted(devices),
        "trainable_tensors": trainable,
        "total_param_count": total_param_count,
        "lora_param_count": lora_param_count,
        "linear4bit_module_count": linear4bit_module_count,
        "named_parameters_inspected": named_inspected,
        "model_eval": model_eval,
        "cuda_available": cuda_available,
        "cuda_device_name": cuda_device_name,
    }
    out["invariant_runtime_proof_sha256"] = compute_invariant_runtime_proof_sha256(out)
    return out
