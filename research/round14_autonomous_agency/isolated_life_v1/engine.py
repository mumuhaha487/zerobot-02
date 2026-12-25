"""Continuous isolated life runtime (schema v2) with associative fast-weight memory M."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np

HERE = Path(__file__).resolve().parent
SNN_ROOT = HERE.parent / "snn_reentry"
if str(SNN_ROOT) not in sys.path:
    sys.path.insert(0, str(SNN_ROOT))

from reentry.mapping import build_shared_maps, project_hidden  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore

from store import IslandStore

# Frozen associative-memory & loop constants (no output-driven tuning).
ASSOC_STEP_DECAY = 0.999  # per silent step decay for M and mass
ASSOC_WRITE_LAMBDA = 0.8  # per-episode EMA retention (steady-state write weight 0.2)
ACTIVITY_MAX_NORM = 1.0  # L2 cap on SNN activity key a / query s (never scales small UP)
MAX_EVENT_TOKENS = 256
CHECKPOINT_EVERY = 100
DEFAULT_MAX_NEW_TOKENS = 24
DEFAULT_INITIAL_BUDGET = 4


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_snn_from_arrays(cfg, seed: int, arrays: dict[str, np.ndarray]) -> PlasticSNN:
    snn = PlasticSNN(cfg, seed)
    expected = ("w_rec", "input_weights", "v_mem", "refractory", "last_spikes", "pre_trace", "post_trace", "r_trace")
    for k in expected:
        if k not in arrays:
            raise ValueError(f"SNN 状态缺少数组：{k}")
    snn.w_rec = np.array(arrays["w_rec"], dtype=np.float64, copy=True)
    snn.input_weights = np.array(arrays["input_weights"], dtype=np.float64, copy=True)
    snn.v_mem = np.array(arrays["v_mem"], dtype=np.float64, copy=True)
    snn.refractory = np.array(arrays["refractory"], dtype=np.int64, copy=True)
    snn.last_spikes = np.array(arrays["last_spikes"], dtype=bool, copy=True)
    snn.pre_trace = np.array(arrays["pre_trace"], dtype=np.float64, copy=True)
    snn.post_trace = np.array(arrays["post_trace"], dtype=np.float64, copy=True)
    snn.r_trace = np.array(arrays["r_trace"], dtype=np.float64, copy=True)
    return snn


def bound_activity(vec: np.ndarray, max_norm: float = ACTIVITY_MAX_NORM) -> np.ndarray:
    """L2 upper-bound only: zero stays zero, small signal is NEVER inflated."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    nrm = float(np.linalg.norm(v))
    if nrm <= 1e-12:
        return np.zeros_like(v)
    if nrm > max_norm:
        return v * (max_norm / nrm)
    return v


def snn_activity_snapshot(snn: PlasticSNN) -> np.ndarray:
    """Spike trace + positive sub-threshold membrane potential (no fabricated spikes)."""
    pos_v = np.maximum(0.0, snn.v_mem - float(snn.cfg.v_rest))
    return bound_activity(snn.r_trace + pos_v)


def write_episode_memory(
    m_mat: np.ndarray,
    mass: float,
    nbar: float,
    episodes_written: int,
    a_key: np.ndarray,
    hbar: np.ndarray,
) -> tuple[np.ndarray, float, float, int, bool]:
    """One equal-weight outer-product write per episode with cold-start debias.

    Does NOT undo silent decay: M and mass both decayed by ASSOC_STEP_DECAY during
    silence, while nbar tracks native ||hbar|| scale across written episodes only.
    Zero activity key or zero hbar skips write cleanly.
    """
    a = bound_activity(a_key)
    h = np.asarray(hbar, dtype=np.float64).reshape(-1)
    a_norm = float(np.linalg.norm(a))
    h_norm = float(np.linalg.norm(h))
    if a_norm <= 1e-12 or h_norm <= 1e-12:
        return m_mat, mass, nbar, episodes_written, False

    w_new = 1.0 - ASSOC_WRITE_LAMBDA
    mass_new = ASSOC_WRITE_LAMBDA * float(mass) + w_new
    beta = w_new / mass_new
    m_new = (1.0 - beta) * m_mat + beta * np.outer(a, h)
    nbar_new = h_norm if (episodes_written == 0 or nbar <= 1e-12) else ((1.0 - beta) * float(nbar) + beta * h_norm)
    cap = 4.0 * max(nbar_new, h_norm, 1.0)
    m_fro = float(np.linalg.norm(m_new))
    if m_fro > cap:
        m_new = m_new * (cap / m_fro)
    return m_new, mass_new, nbar_new, int(episodes_written) + 1, True


def read_episode_memory(m_mat: np.ndarray, snn: PlasticSNN) -> tuple[np.ndarray, np.ndarray]:
    """Query associative memory using current SNN activity key s: v = M^T s."""
    s = snn_activity_snapshot(snn)
    if float(np.linalg.norm(s)) <= 1e-12 or float(np.linalg.norm(m_mat)) <= 1e-12:
        return np.zeros(m_mat.shape[1], dtype=np.float64), s
    return m_mat.T @ s, s


class _EpisodeAccumulator:
    """Transient per-episode mean accumulator; discarded right after one write."""

    def __init__(self, n_neurons: int, hidden_size: int) -> None:
        self.sum_phi = np.zeros(n_neurons, dtype=np.float64)
        self.sum_h = np.zeros(hidden_size, dtype=np.float64)
        self.count = 0
        self.spikes = 0

    def add(self, h: np.ndarray, snn: PlasticSNN, spike_count: int) -> None:
        pos_v = np.maximum(0.0, snn.v_mem - float(snn.cfg.v_rest))
        self.sum_phi += snn.r_trace + pos_v
        self.sum_h += np.asarray(h, dtype=np.float64).reshape(-1)
        self.count += 1
        self.spikes += int(spike_count)

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        if self.count == 0:
            return np.zeros_like(self.sum_phi), np.zeros_like(self.sum_h)
        return bound_activity(self.sum_phi / self.count), (self.sum_h / self.count)


def make_runtime_config(proto, *, max_new_tokens: int, max_event_tokens: int = MAX_EVENT_TOKENS) -> dict[str, Any]:
    return {
        "protocol_id": proto.protocol_id,
        "protocol_sha256": proto.config_sha256,
        "capture_layer_index": int(proto.model.capture_layer_index),
        "modulation_layer_index": int(proto.model.modulation_layer_index),
        "max_new_tokens": int(max_new_tokens),
        "max_event_tokens": int(max_event_tokens),
        "memory_kind": "assoc_outer_product_native_single_step_v2",
        "assoc_step_decay": ASSOC_STEP_DECAY,
        "assoc_write_lambda": ASSOC_WRITE_LAMBDA,
        "activity_max_norm": ACTIVITY_MAX_NORM,
        "noise_sigma": float(proto.snn.noise_sigma),
        "event_min_spikes": int(proto.snn.event_min_spikes),
        "snn_init_seed": int(proto.seeds.snn_init),
        "snn_noise_seed": int(proto.seeds.snn_noise),
        "temperature": float(proto.generation.temperature),
        "top_p": float(proto.generation.top_p),
        "repetition_penalty": float(proto.generation.repetition_penalty),
    }


class IslandEngine:
    """Stateful single-individual runner bound to an already-locked IslandStore."""

    def __init__(
        self,
        *,
        store: IslandStore,
        backend: Any,
        proto: Any | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        noise_override: bool | None = None,
        create_new: bool = False,
        initial_budget: int = DEFAULT_INITIAL_BUDGET,
        clear_halt: bool = False,
        on_notice: Callable[[str], None] | None = None,
    ) -> None:
        self.store = store
        self.backend = backend
        self.proto = load_protocol() if proto is None else proto
        self.on_notice = on_notice or (lambda _msg: None)
        self.max_new_tokens = int(max_new_tokens)

        self.identity = backend.identity()
        self.hidden_size = int(self.identity["hidden_size"])
        self.n_neurons = int(self.proto.snn.n_neurons)
        self.config = make_runtime_config(self.proto, max_new_tokens=self.max_new_tokens)
        self.maps = build_shared_maps(
            hidden_dim=self.hidden_size,
            seeds=self.proto.seeds,
            snn=self.proto.snn,
            branch=self.proto.branch,
        )

        if not (0 <= self.proto.model.capture_layer_index < int(self.identity["num_hidden_layers"])):
            raise ValueError(
                f"捕获层索引越界：{self.proto.model.capture_layer_index} / {self.identity['num_hidden_layers']}"
            )
        if not (0 <= self.proto.model.modulation_layer_index < int(self.identity["num_hidden_layers"])):
            raise ValueError(
                f"调制层索引越界：{self.proto.model.modulation_layer_index} / {self.identity['num_hidden_layers']}"
            )

        if create_new or not self.store.exists_file():
            init_snn = PlasticSNN(self.proto.snn, self.proto.seeds.snn_init)
            init_m = np.zeros((self.n_neurons, self.hidden_size), dtype=np.float64)
            init_rng = np.random.Generator(np.random.PCG64(int(self.proto.seeds.snn_noise)))
            init_noise = True if noise_override is None else bool(noise_override)
            loaded = self.store.init_new(
                backend_kind=self.identity["backend_kind"],
                is_formal=bool(self.identity["is_formal"]),
                identity=self.identity,
                config=self.config,
                assoc_rows=self.n_neurons,
                assoc_cols=self.hidden_size,
                snn_arrays=init_snn.state_arrays(),
                assoc_matrix=init_m,
                rng_state=init_rng.bit_generator.state,
                initial_budget=int(initial_budget),
                noise_enabled=init_noise,
            )
        else:
            loaded = self.store.load_and_verify(
                expected_backend_kind=self.identity["backend_kind"],
                expected_identity=self.identity,
                expected_config=self.config,
                expected_assoc_rows=self.n_neurons,
                expected_assoc_cols=self.hidden_size,
            )

        self.run_id: str = loaded["run_id"]
        self.step_count: int = loaded["step_count"]
        self.perception_count: int = loaded["perception_count"]
        self.generation_calls_total: int = loaded["generation_calls_total"]
        self.budget_remaining: int = loaded["budget_remaining"]
        self.budget_spent: int = loaded["budget_spent"]
        self.budget_granted_total: int = loaded["budget_granted_total"]
        self.next_decode_seq: int = loaded["next_decode_seq"]
        self.call_in_flight: bool = bool(loaded["call_in_flight"])
        self.failure_halted: bool = False if clear_halt else bool(loaded["failure_halted"])
        self.noise_enabled: bool = bool(loaded["noise_enabled"]) if noise_override is None else bool(noise_override)
        self.snn = load_snn_from_arrays(self.proto.snn, self.proto.seeds.snn_init, loaded["snn_arrays"])
        self.assoc_matrix: np.ndarray = loaded["assoc_matrix"]
        self.assoc_mass: float = float(loaded["assoc_mass"])
        self.assoc_nbar: float = float(loaded["assoc_nbar"])
        self.assoc_episodes_written: int = int(loaded["assoc_episodes_written"])
        bitgen = np.random.PCG64()
        bitgen.state = loaded["rng_state"]
        self.rng = np.random.Generator(bitgen)

        self._dirty_steps = 0
        self._in_flight_active = False
        self._fatal_error = False
        self._exhausted_notice_sent = False
        self._halted_notice_sent = False

        if clear_halt and (loaded["failure_halted"] or loaded["call_in_flight"]):
            self.call_in_flight = False
            self.failure_halted = False
            self._persist()
        elif noise_override is not None and bool(noise_override) != bool(loaded["noise_enabled"]):
            self._persist()

    def _persist(
        self,
        *,
        seen_event: dict[str, Any] | None = None,
        event_row: dict[str, Any] | None = None,
        update_event_seq: int | None = None,
        ledger_row: dict[str, Any] | None = None,
    ) -> int | None:
        seq = self.store.commit_snapshot(
            step_count=self.step_count,
            perception_count=self.perception_count,
            generation_calls_total=self.generation_calls_total,
            budget_remaining=self.budget_remaining,
            budget_spent=self.budget_spent,
            budget_granted_total=self.budget_granted_total,
            next_decode_seq=self.next_decode_seq,
            failure_halted=self.failure_halted,
            call_in_flight=self.call_in_flight,
            noise_enabled=self.noise_enabled,
            rng_state=self.rng.bit_generator.state,
            snn_arrays=self.snn.state_arrays(),
            assoc_matrix=self.assoc_matrix,
            assoc_mass=self.assoc_mass,
            assoc_nbar=self.assoc_nbar,
            assoc_episodes_written=self.assoc_episodes_written,
            seen_event=seen_event,
            event_row=event_row,
            update_event_seq=update_event_seq,
            ledger_row=ledger_row,
        )
        self._dirty_steps = 0
        return seq

    def checkpoint(self) -> None:
        if self._in_flight_active or self._fatal_error:
            return
        if self._dirty_steps > 0:
            self._persist()

    def close(self) -> None:
        try:
            self.checkpoint()
        finally:
            self.store.close()

    @property
    def was_interrupted_in_flight(self) -> bool:
        return bool(self._in_flight_active)

    def clear_halt_manual(self) -> bool:
        """Manually clear failure/incomplete halt after user confirmation.

        Preserves spent budget and original in_flight_incomplete/failed records;
        never replays or retries any past call.
        """
        if self._in_flight_active:
            raise RuntimeError("当前仍有正在进行的生成调用，拒绝解除停呼。")
        if not (self.failure_halted or self.call_in_flight):
            return False
        self.call_in_flight = False
        self.failure_halted = False
        self._halted_notice_sent = False
        self._persist()
        return True

    def set_noise(self, enabled: bool) -> None:
        self.noise_enabled = bool(enabled)
        self._persist()

    def refill(self, amount: int) -> int:
        if amount <= 0:
            raise ValueError("补给数量必须为正整数。")
        self.budget_remaining += int(amount)
        self.budget_granted_total += int(amount)
        self._exhausted_notice_sent = False
        self._persist(
            ledger_row={
                "delta": int(amount),
                "reason": "user_explicit_refill",
                "balance_after": self.budget_remaining,
            }
        )
        return self.budget_remaining

    def status_brief(self) -> str:
        kind = "正式" if self.identity["is_formal"] else "非正式开发"
        return (
            f"[{kind} | {self.run_id}] 步数={self.step_count} 感知={self.perception_count} "
            f"唤醒={self.generation_calls_total} 预算={self.budget_remaining}/{self.budget_granted_total} "
            f"M范数={float(np.linalg.norm(self.assoc_matrix)):.2f}(段={self.assoc_episodes_written},质量={self.assoc_mass:.3f},尺={self.assoc_nbar:.2f}) "
            f"噪声={'开' if self.noise_enabled else '关'} 停呼={'是' if self.failure_halted else '否'}"
        )

    def ingest_event(self, text: str, event_id: str | None = None) -> dict[str, Any]:
        """Single template-free forward; all tokens enter SNN, ONE equal-weight write into M."""
        if not text or not text.strip():
            raise ValueError("忽略空输入。")
        if event_id is not None and self.store.has_event_id(event_id):
            self.on_notice(f"外部事件已存在（event_id={event_id}），已跳过重复注入。")
            return {"status": "duplicate_skipped", "event_id": event_id}

        snn_work = self.snn.copy()
        acc = _EpisodeAccumulator(self.n_neurons, self.hidden_size)

        def _on_tok(h: np.ndarray, _pos: int) -> None:
            u = project_hidden(h, self.maps)
            res = snn_work.step(u=u, noise=None, plastic=True)
            acc.add(h, snn_work, res.spike_count)

        perc = self.backend.perceive_event(
            text,
            capture_layer_index=int(self.proto.model.capture_layer_index),
            max_tokens=MAX_EVENT_TOKENS,
            on_token_hidden=_on_tok,
        )
        a_key, hbar = acc.finalize()
        m_new, mass_new, nbar_new, ep_new, wrote = write_episode_memory(
            self.assoc_matrix, self.assoc_mass, self.assoc_nbar, self.assoc_episodes_written, a_key, hbar
        )
        self.snn = snn_work
        self.assoc_matrix, self.assoc_mass, self.assoc_nbar, self.assoc_episodes_written = (
            m_new, mass_new, nbar_new, ep_new
        )
        self.perception_count += 1
        seen_rec = (
            {
                "event_id": event_id,
                "text_sha256": _sha256_text(text),
                "token_count": len(perc.input_token_ids),
            }
            if event_id is not None
            else None
        )
        ev = {
            "kind": "external_event",
            "status": "perceived_no_reply",
            "wake_reason": "external_perception_only",
            "input_source": text,
            "input_token_ids": perc.input_token_ids,
            "output_token_ids": [],
            "output_text": "",
            "finish_reason": "perception_only",
            "dtype": perc.dtype,
            "pre_add_norm": 0.0,
            "effective_delta_norm": 0.0,
            "changed_values": 0,
            "writeback_count": acc.count,
            "error": "",
            "budget_before": self.budget_remaining,
            "budget_after": self.budget_remaining,
            "meta": {
                "event_id": event_id,
                "perception_spikes": acc.spikes,
                "episode_wrote_m": wrote,
                "a_key_l2": float(np.linalg.norm(a_key)),
                "hbar_l2": float(np.linalg.norm(hbar)),
                "assoc_matrix_fro": float(np.linalg.norm(self.assoc_matrix)),
                "assoc_mass": self.assoc_mass,
                "assoc_nbar": self.assoc_nbar,
            },
        }
        self._persist(seen_event=seen_rec, event_row=ev)
        self.on_notice(
            f"[外部事件已感知 | 步={self.step_count}] 编码 {len(perc.input_token_ids)} token，脉冲={acc.spikes}，"
            f"写入M={'是' if wrote else '否'}(M={float(np.linalg.norm(self.assoc_matrix)):.2f})，不强制回复，预算未扣={self.budget_remaining}"
        )
        return {
            "status": "perceived_no_reply",
            "token_count": len(perc.input_token_ids),
            "spikes": acc.spikes,
            "wrote_m": wrote,
        }

    def step_once(self) -> dict[str, Any]:
        """Advance one silent evolution step; pre-deduct & persist BEFORE calling the model."""
        self.step_count += 1
        self.assoc_matrix = self.assoc_matrix * ASSOC_STEP_DECAY
        self.assoc_mass = self.assoc_mass * ASSOC_STEP_DECAY
        noise = (
            self.rng.normal(0.0, float(self.proto.snn.noise_sigma), size=self.n_neurons)
            if self.noise_enabled
            else None
        )
        res = self.snn.step(u=None, noise=noise, plastic=True)
        self._dirty_steps += 1

        if not res.event:
            if self._dirty_steps >= CHECKPOINT_EVERY:
                self._persist()
            return {"step": self.step_count, "event": False, "status": "silent"}

        if self.failure_halted:
            if not self._halted_notice_sent:
                self._halted_notice_sent = True
                kind = "上次调用未完成/中断" if self.call_in_flight else "上次调用失败"
                self.on_notice(
                    f"[步={self.step_count}] 已有放电({res.spike_count})，但因{kind}已停呼（不自动重试、不退费）。"
                    "确认后可输入 /恢复（或启动加 --clear-halt）手动继续。"
                )
            self._persist(
                event_row={
                    "kind": "wake_attempt",
                    "status": "not_called_halted_after_failure",
                    "wake_reason": f"snn_spike_count={res.spike_count}",
                    "input_source": "internal_silence",
                    "finish_reason": "not_called",
                    "budget_before": self.budget_remaining,
                    "budget_after": self.budget_remaining,
                }
            )
            return {"step": self.step_count, "event": True, "status": "not_called_halted_after_failure"}

        if self.budget_remaining <= 0:
            if not self._exhausted_notice_sent:
                self._exhausted_notice_sent = True
                self.on_notice(
                    f"[步={self.step_count}] SNN 放电({res.spike_count})，但预算已耗尽（0），已禁止调用。"
                    "可用 /补给 N 或 --refill N 明确补给。"
                )
            self._persist(
                event_row={
                    "kind": "wake_attempt",
                    "status": "not_called_budget_exhausted",
                    "wake_reason": f"snn_spike_count={res.spike_count}",
                    "input_source": "internal_silence",
                    "finish_reason": "not_called",
                    "budget_before": 0,
                    "budget_after": 0,
                }
            )
            return {"step": self.step_count, "event": True, "status": "not_called_budget_exhausted"}

        budget_before = self.budget_remaining
        self.budget_remaining -= 1
        self.budget_spent += 1
        self.generation_calls_total += 1
        decode_seed = int(self.proto.seeds.later_decode) + int(self.next_decode_seq)
        self.next_decode_seq += 1
        budget_after = self.budget_remaining
        self.call_in_flight = True
        self.failure_halted = True

        read_v, read_s = read_episode_memory(self.assoc_matrix, self.snn)
        m_fro_before = float(np.linalg.norm(self.assoc_matrix))
        mass_before = self.assoc_mass
        nbar_before = self.assoc_nbar

        in_flight_seq = self._persist(
            ledger_row={
                "delta": -1,
                "reason": f"wake_call_pre_deduct_step_{self.step_count}",
                "balance_after": budget_after,
            },
            event_row={
                "kind": "wake_call",
                "status": "in_flight_incomplete",
                "wake_reason": f"snn_spike_count={res.spike_count}",
                "input_source": "pending_zero_or_bos",
                "finish_reason": "in_flight",
                "budget_before": budget_before,
                "budget_after": budget_after,
                "meta": {"decode_seed": decode_seed, "v_l2": float(np.linalg.norm(read_v)), "s_l2": float(np.linalg.norm(read_s))},
            },
        )
        self._in_flight_active = True

        snn_work = self.snn.copy()
        acc = _EpisodeAccumulator(self.n_neurons, self.hidden_size)

        def _on_gen_hidden(h: np.ndarray, _idx: int, _tok: int) -> None:
            u = project_hidden(h, self.maps)
            r = snn_work.step(u=u, noise=None, plastic=True)
            acc.add(h, snn_work, r.spike_count)

        try:
            gen = self.backend.generate_wake(
                capture_layer_index=int(self.proto.model.capture_layer_index),
                modulation_layer_index=int(self.proto.model.modulation_layer_index),
                max_new_tokens=self.max_new_tokens,
                decode_seed=decode_seed,
                temperature=float(self.proto.generation.temperature),
                top_p=float(self.proto.generation.top_p),
                repetition_penalty=float(self.proto.generation.repetition_penalty),
                read_v=read_v,
                nbar=nbar_before,
                on_generated_hidden=_on_gen_hidden,
            )
        except Exception as exc:
            self._in_flight_active = False
            self.call_in_flight = False
            self.failure_halted = True
            err_msg = f"{type(exc).__name__}: {exc}"
            self._persist(
                update_event_seq=in_flight_seq,
                event_row={
                    "status": "failed",
                    "input_source": "exception_before_result",
                    "finish_reason": "error",
                    "error": err_msg,
                    "writeback_count": 0,
                    "budget_before": budget_before,
                    "budget_after": budget_after,
                    "meta": {"decode_seed": decode_seed, "partial_discarded": True},
                },
            )
            self.on_notice(f"[步={self.step_count} | 调用异常 | 预算 {budget_before}->{budget_after}] {err_msg}（已停呼，记忆未污染）")
            return {"step": self.step_count, "event": True, "status": "failed", "budget_after": budget_after}

        if gen.status == "failed":
            self._in_flight_active = False
            self.call_in_flight = False
            self.failure_halted = True
            self._persist(
                update_event_seq=in_flight_seq,
                event_row={
                    "status": "failed",
                    "input_source": gen.start_kind,
                    "input_token_ids": gen.start_input_ids,
                    "output_token_ids": gen.output_token_ids,
                    "output_text": gen.output_text,
                    "finish_reason": gen.finish_reason,
                    "dtype": gen.dtype,
                    "pre_add_norm": gen.v_norm,
                    "effective_delta_norm": gen.effective_delta_norm,
                    "changed_values": gen.changed_values,
                    "writeback_count": 0,
                    "error": gen.error,
                    "budget_before": budget_before,
                    "budget_after": budget_after,
                    "meta": {
                        "decode_seed": decode_seed,
                        "partial_writeback_discarded": True,
                        "partial_tokens_seen": acc.count,
                        "alpha": gen.alpha,
                        "h0_norm": gen.h0_norm,
                    },
                },
            )
            self.on_notice(
                f"[步={self.step_count} | 调用失败 | 预算 {budget_before}->{budget_after}] "
                f"原因={gen.error}（已停呼，记忆未污染，已丢弃部分写回 {acc.count}）"
            )
            return {"step": self.step_count, "event": True, "status": "failed", "budget_after": budget_after}

        wrote = False
        a_key = np.zeros(self.n_neurons, dtype=np.float64)
        hbar = np.zeros(self.hidden_size, dtype=np.float64)
        if acc.count > 0:
            a_key, hbar = acc.finalize()
            m_new, mass_new, nbar_new, ep_new, wrote = write_episode_memory(
                self.assoc_matrix, self.assoc_mass, self.assoc_nbar, self.assoc_episodes_written, a_key, hbar
            )
            self.assoc_matrix, self.assoc_mass, self.assoc_nbar, self.assoc_episodes_written = (
                m_new, mass_new, nbar_new, ep_new
            )
        self.snn = snn_work
        self.call_in_flight = False
        self.failure_halted = False
        self._in_flight_active = False

        meta_ev: dict[str, Any] = {
            "decode_seed": decode_seed,
            "mod_hook_calls": gen.mod_hook_calls,
            "h0_norm": gen.h0_norm,
            "v_norm": gen.v_norm,
            "alpha": gen.alpha,
            "s_l2": float(np.linalg.norm(read_s)),
            "m_fro_before": m_fro_before,
            "mass_before": mass_before,
            "nbar_before": nbar_before,
            "episode_wrote_m": wrote,
            "gen_a_key_l2": float(np.linalg.norm(a_key)),
            "gen_hbar_l2": float(np.linalg.norm(hbar)),
            "m_fro_after": float(np.linalg.norm(self.assoc_matrix)),
        }
        if getattr(gen, "cuda_memory_allocated_mb", None) is not None:
            meta_ev["param_device"] = gen.param_device
            meta_ev["param_dtype"] = gen.param_dtype
            meta_ev["cuda_memory_allocated_mb"] = gen.cuda_memory_allocated_mb
            meta_ev["cuda_max_memory_allocated_mb"] = gen.cuda_max_memory_allocated_mb

        self._persist(
            update_event_seq=in_flight_seq,
            event_row={
                "status": gen.status,
                "input_source": gen.start_kind,
                "input_token_ids": gen.start_input_ids,
                "output_token_ids": gen.output_token_ids,
                "output_text": gen.output_text,
                "finish_reason": gen.finish_reason,
                "dtype": gen.dtype,
                "pre_add_norm": gen.v_norm,
                "effective_delta_norm": gen.effective_delta_norm,
                "changed_values": gen.changed_values,
                "writeback_count": gen.writeback_count,
                "error": "",
                "budget_before": budget_before,
                "budget_after": budget_after,
                "meta": meta_ev,
            },
        )

        if gen.status == "called_direct_end":
            self.on_notice(
                f"[步={self.step_count} | 唤醒后直接结束 | 预算 {budget_before}->{budget_after}] "
                f"起点={gen.start_kind} alpha={gen.alpha:.4f} 首步变化={gen.effective_delta_norm:.4f}({gen.dtype}) 写回=0"
            )
        else:
            shown = gen.output_text.replace("\r", "\\r").replace("\n", "\\n")
            trunc_note = "（末尾可能截断）" if gen.output_text.endswith("\ufffd") else ""
            self.on_notice(
                f"[步={self.step_count} | 发言 | 预算 {budget_before}->{budget_after}] "
                f"原话：{shown}{trunc_note}"
                f" [token={len(gen.output_token_ids)}, 写回={gen.writeback_count}, 混合={gen.alpha:.4f}, 首步变化={gen.effective_delta_norm:.4f}]"
            )
        return {
            "step": self.step_count,
            "event": True,
            "status": gen.status,
            "start_kind": gen.start_kind,
            "output_len": len(gen.output_token_ids),
            "writeback_count": gen.writeback_count,
            "alpha": gen.alpha,
            "effective_delta_norm": gen.effective_delta_norm,
            "budget_after": budget_after,
        }
