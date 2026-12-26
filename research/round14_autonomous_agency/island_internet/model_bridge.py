"""Model bridge for island_internet: strictly formal Yi-1.5-9B Base + NF4 + verified v18 LoRA.

Policy enforcement:
- Bare Base (`yi9b_base`), Qwen2.5-0.5B, Chat/Instruct, tiny/small models, wrong revisions,
  non-NF4 loads, missing adapters, or missing external trusted manifests FAIL CLOSED before
  importing torch or loading any weights.
- `FormalYi9BInternetAdapter`: wraps `snn_reentry.reentry.model_entry.FormalBackend.from_local_assets`
  with `verify_yi9b_base_dir`, `require_adapter_for_formal`, `verify_formal_trusted_manifest`,
  and post-load `verify_loaded_runtime_object(..., expected_adapter='v18', require_nf4=True)`.
- Refuses hidden string stop sequences and silent input head-truncation.
"""
from __future__ import annotations

from pathlib import Path
import os
import secrets
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
ISO_ROOT = R14_ROOT / "isolated_life_v1"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(R14_ROOT), str(ISO_ROOT), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from independent_baseline_yi9b_v18 import (  # type: ignore
    BASELINE_GAPS,
    BASELINE_ID,
    BASELINE_SHA256,
    verify_assets_against_independent_baseline,
    verify_manifest_against_independent_baseline,
)
from yi9b_guard import (  # type: ignore
    ALLOWED_REPO_ID,
    ALLOWED_REVISION,
    DisallowedBackboneError,
    EXPECTED_MAX_CTX,
    LOAD_ATTESTATION_SCHEMA_V2,
    compute_load_attestation_sha256,
    reject_non_yi_choice,
    require_adapter_for_formal,
    verify_loaded_runtime_object,
    verify_yi9b_base_dir,
)

DEFAULT_LAYER_INDEX = 18


def reject_disallowed_backend(backend_name: str) -> None:
    """Only `formal_yi9b` (Yi-1.5-9B Base + NF4 + verified v18 LoRA) is permitted on active paths."""
    b = str(backend_name or "").strip().lower()
    reject_non_yi_choice(b, context="cli.backend")
    if b != "formal_yi9b":
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] 不允许的后端 {backend_name!r}（已废止裸底座与任何小模型替代）。"
            f"唯一允许入口：'formal_yi9b'（{ALLOWED_REPO_ID} Base @ {ALLOWED_REVISION} + NF4 + 已核验 v18 + 外部可信清单）。"
        )


def QwenCudaFreeBackend(*args: Any, **kwargs: Any) -> Any:  # noqa: N802
    """Removed legacy entrypoint kept strictly as a fail-closed blocker."""
    raise DisallowedBackboneError(
        "[POLICY BLOCK] Qwen2.5-0.5B 后端已永久禁用。ZeroBot-02 唯一允许入口为 "
        f"{ALLOWED_REPO_ID} Base @ {ALLOWED_REVISION} + NF4 + 已核验 v18 LoRA。"
    )


def Yi9BBaseInternetBackend(*args: Any, **kwargs: Any) -> Any:  # noqa: N802
    """Revoked bare-Base entrypoint kept strictly as a fail-closed blocker."""
    raise DisallowedBackboneError(
        "[POLICY BLOCK] 裸 Yi-1.5-9B Base 替代入口已废止。"
        "运行实测必须使用 FormalYi9BInternetAdapter（01-ai/Yi-1.5-9B Base + NF4 双量化 + 已核验 v18 LoRA + 外部可信清单）。"
    )


def require_formal_yi9b_assets(
    *,
    model_path: str | Path | None,
    adapter_path: str | Path | None,
    manifest_path: str | Path | None,
    source_revision: str | None = None,
    expected_base: str = ALLOWED_REPO_ID,
    compute_large_hashes: bool = True,
) -> dict[str, Any]:
    """Fail-closed formal Yi-1.5-9B NF4 + v18 gate verified against sealed independent baseline."""
    import json as _json

    if not model_path or not adapter_path or not manifest_path:
        raise DisallowedBackboneError(
            "[POLICY BLOCK] 正式 Yi-1.5-9B 入口缺少必需资产（需同时提供 --model-path、--adapter-path、--trusted-manifest），"
            "严格阻断，禁止以裸底座或其他模型顶替。"
        )
    base_guard = verify_yi9b_base_dir(
        model_path,
        expected_repo_id=expected_base,
        expected_revision=ALLOWED_REVISION,
        source_revision=source_revision,
        compute_weight_hashes=False,
    )
    require_adapter_for_formal(
        is_formal=True,
        adapter_path=adapter_path,
        trusted_manifest_path=manifest_path,
        model_path=model_path,
    )
    from backends import verify_formal_trusted_manifest  # type: ignore

    mf_audit = verify_formal_trusted_manifest(
        model_path=model_path,
        adapter_path=adapter_path,
        manifest_path=manifest_path,
        expected_base=expected_base,
    )
    mf_raw = _json.loads(Path(manifest_path).expanduser().resolve().read_text(encoding="utf-8"))
    mf_baseline = verify_manifest_against_independent_baseline(mf_raw)
    if not mf_baseline["ok"]:
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] 外部清单未通过独立封存基准校验：{mf_baseline['issues']}"
        )
    disk_baseline = verify_assets_against_independent_baseline(
        model_path,
        adapter_path,
        compute_large_hashes=compute_large_hashes,
    )
    if not disk_baseline["ok"]:
        raise DisallowedBackboneError(
            f"[POLICY BLOCK] 底座或 v18 文件未通过独立封存基准逐文件校验：{disk_baseline['issues']}"
        )
    return {
        "base_guard": base_guard,
        "manifest_audit": mf_audit,
        "manifest_baseline": mf_baseline,
        "disk_baseline": disk_baseline,
    }


class FormalYi9BInternetAdapter:
    """Verified formal Yi-1.5-9B Base + NF4 double quant + v18 adapter for island_internet."""

    backend_kind = "formal_yi15_9b_nf4_v18"
    is_formal = True

    def __init__(
        self,
        *,
        model_path: str | Path,
        adapter_path: str | Path,
        trusted_manifest_path: str | Path,
        out_dir: str | Path,
        proto_path: str | Path | None = None,
        source_revision: str = ALLOWED_REVISION,
        device: str = "cuda:0",
        layer_index: int = DEFAULT_LAYER_INDEX,
    ) -> None:
        from reentry.model_entry import FormalBackend  # type: ignore
        from reentry.protocol import load_protocol  # type: ignore

        dev_str = str(device or "").strip().lower()
        if not dev_str.startswith("cuda"):
            raise DisallowedBackboneError(
                f"[POLICY BLOCK] 正式 Yi-1.5-9B NF4 + v18 需显式 CUDA 设备，拒绝静默回退至 {device!r}。"
            )
        assets = require_formal_yi9b_assets(
            model_path=model_path,
            adapter_path=adapter_path,
            manifest_path=trusted_manifest_path,
            source_revision=source_revision,
        )
        proto = load_protocol(Path(proto_path)) if proto_path is not None else load_protocol()
        if str(proto.model.expected_adapter_name) != "v18":
            raise DisallowedBackboneError(f"[POLICY BLOCK] 协议声明适配器非 v18：{proto.model.expected_adapter_name!r}")
        if not bool(proto.model.load_4bit_nf4) or not bool(proto.model.bnb_4bit_use_double_quant):
            raise DisallowedBackboneError("[POLICY BLOCK] 协议未开启 NF4 双量化 4-bit，拒绝加载。")
        if proto.generation.stop_token_ids:
            # Verify no hidden string stops were smuggled into protocol
            for tid in proto.generation.stop_token_ids:
                if not isinstance(tid, int):
                    raise DisallowedBackboneError(f"[POLICY BLOCK] 协议含非词元停止项：{tid!r}")

        wd = Path(out_dir).resolve()
        wd.mkdir(parents=True, exist_ok=True)
        inner = FormalBackend.from_local_assets(model_path, adapter_path, proto, wd)
        live_check = verify_loaded_runtime_object(
            model=inner.model,
            tokenizer=inner.tokenizer,
            expected_adapter="v18",
            require_nf4=True,
            expected_compute_dtype=str(proto.model.bnb_compute_dtype),
            torch_mod=inner.torch,
        )
        if not live_check["cuda_available"] or not live_check["param_devices"] or not all("cuda" in d.lower() for d in live_check["param_devices"]):
            raise DisallowedBackboneError(
                f"[POLICY BLOCK] 实测参数未全部位于 CUDA：{live_check['param_devices']!r}, cuda_available={live_check['cuda_available']!r}"
            )
        if live_check["lora_param_count"] <= 0 or live_check["linear4bit_module_count"] <= 0 or live_check["model_eval"] is not True:
            raise DisallowedBackboneError(
                f"[POLICY BLOCK] 实测加载对象缺少有效 LoRA/NF4/eval 状态："
                f"lora={live_check['lora_param_count']}, linear4bit={live_check['linear4bit_module_count']}, eval={live_check['model_eval']!r}"
            )
        self._inner = inner
        self.torch = inner.torch
        self.device = inner.device
        self.model = inner.model
        self.layers = inner.layers
        self.layer_index = int(layer_index)
        self.hidden_size = int(live_check["hidden_size"])
        self.num_hidden_layers = int(live_check["num_hidden_layers"])
        self.num_layers = self.num_hidden_layers
        self.tokenizer = inner.tokenizer
        self.stop_token_ids: tuple[int, ...] = tuple(int(x) for x in inner._eos_ids)
        if not self.stop_token_ids:
            raise DisallowedBackboneError("[POLICY BLOCK] 正式分词器缺少已核验原生 EOS token id，拒绝加载。")
        self.native_max_ctx = int(assets["base_guard"]["max_position_embeddings"])
        self.model_max_ctx = min(EXPECTED_MAX_CTX, self.native_max_ctx)

        ident = dict(inner.identity())
        ident.update({
            "backend_kind": self.backend_kind,
            "is_formal": True,
            "repo_id": ALLOWED_REPO_ID,
            "revision": ALLOWED_REVISION,
            "expected_base": ALLOWED_REPO_ID,
            "baseline_id": BASELINE_ID,
            "baseline_sha256": BASELINE_SHA256,
            "baseline_gaps": list(BASELINE_GAPS),
            "verified_on_loaded_object": True,
            "external_trusted_manifest_verified": True,
            "filled_missing_with_defaults": False,
            "manifest_sha256": assets["manifest_audit"]["manifest_sha256"],
            "base_files_sha256": assets["manifest_audit"]["base_files_sha256"],
            "adapter_files_sha256": assets["manifest_audit"]["adapter_files_sha256"],
            "active_adapters": live_check["active_adapters"],
            "is_loaded_in_4bit": live_check["is_loaded_in_4bit"],
            "quantization": live_check["quantization"],
            "param_dtypes": live_check["param_dtypes"],
            "param_devices": live_check["param_devices"],
            "trainable_tensors": live_check["trainable_tensors"],
            "runtime_attestation": live_check,
            "invariant_runtime_proof_sha256": live_check["invariant_runtime_proof_sha256"],
            "layer_index": self.layer_index,
            "native_max_position_embeddings": self.native_max_ctx,
            "configured_max_ctx": self.model_max_ctx,
            "stop_token_ids": list(self.stop_token_ids),
            "string_stop_sequences": [],
            "silent_head_truncation_enabled": False,
        })
        self.identity_dict = ident

    def identity(self) -> dict[str, Any]:
        return dict(self.identity_dict)

    def create_load_instance_record(
        self,
        *,
        run_id: str,
        mode: str,
        model_identity_sha256: str,
        run_genesis_nonce: str = "",
    ) -> dict[str, Any]:
        """Emit a fresh recomputable v2 load-instance record binding run_genesis_nonce (transient VRAM kept separate)."""
        nonce = str(run_genesis_nonce or "").strip()
        if not nonce:
            raise DisallowedBackboneError("[POLICY BLOCK] zb02_load_attestation_v2 缺少必需的 run_genesis_nonce，拒绝签发无源加载证明。")
        rec: dict[str, Any] = {
            "proof_schema": LOAD_ATTESTATION_SCHEMA_V2,
            "load_instance_id": f"load_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{secrets.token_hex(12)}",
            "run_id": str(run_id),
            "run_genesis_nonce": nonce,
            "loaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pid": int(os.getpid()),
            "mode": str(mode),
            "repo_id": ALLOWED_REPO_ID,
            "revision": ALLOWED_REVISION,
            "baseline_id": BASELINE_ID,
            "baseline_sha256": BASELINE_SHA256,
            "manifest_sha256": self.identity_dict["manifest_sha256"],
            "base_files_sha256": self.identity_dict["base_files_sha256"],
            "adapter_files_sha256": self.identity_dict["adapter_files_sha256"],
            "model_identity_sha256": str(model_identity_sha256),
            "invariant_runtime_proof_sha256": self.identity_dict["invariant_runtime_proof_sha256"],
            "runtime_attestation": self.identity_dict["runtime_attestation"],
            "transient_telemetry": self.cuda_telemetry(),
        }
        rec["attestation_sha256"] = compute_load_attestation_sha256(rec)
        return rec

    def encode_text(self, text: str) -> list[int]:
        return [int(x) for x in self._inner.encode_exact_text(text)]

    def tokenize_raw(self, text: str) -> list[int]:
        return [int(x) for x in self._inner.encode_exact_text(text)]

    def decode_tokens(self, token_ids: list[int]) -> str:
        if not token_ids:
            return ""
        return str(self._inner.decode_ids([int(x) for x in token_ids]))

    def cuda_telemetry(self) -> dict[str, float]:
        return {
            "allocated_mb": round(float(self.torch.cuda.memory_allocated(self.device)) / (1024 * 1024), 2),
            "max_allocated_mb": round(float(self.torch.cuda.max_memory_allocated(self.device)) / (1024 * 1024), 2),
        }
