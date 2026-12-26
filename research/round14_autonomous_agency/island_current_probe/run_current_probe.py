"""End-to-end CPU offline probe: first-spike recurrent synaptic current readout (W @ spikes).

Rejects any >=2-tick burst gate. On ANY natural first spike (even 1 tick), reads the
actual recurrent current `W_rec @ spikes.astype(float64)` (same term used in PlasticSNN.step),
bounds L2 <= 1.0 without inflating small/zero signals, queries own native associative memory M,
and applies single-step native-scale layer-18 blending on frozen Qwen2.5-0.5B-Instruct (CPU <=3 threads).

All paths passed via CLI. Refuses overwriting non-empty --out-dir.
No prompts, rewards, menus, keywords, or history text replay ever enter the model.
"""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
sys.dont_write_bytecode = True

import argparse
import datetime as dt
import json
from pathlib import Path
import secrets
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
ISOLATED_DIR = R14_ROOT / "isolated_life_v1"
REL_DIR = R14_ROOT / "island_relation_pilot"
SNN_ROOT = R14_ROOT / "snn_reentry"
for _p in (str(HERE), str(ISOLATED_DIR), str(REL_DIR), str(SNN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backends import DevQwenBackend, _generate_single_step_intervention, discover_complete_qwen_snapshot  # type: ignore
from engine import (  # type: ignore
    ASSOC_STEP_DECAY,
    _EpisodeAccumulator,
    bound_activity,
    snn_activity_snapshot,
    write_episode_memory,
)
from envs_zh import ENVS  # type: ignore
from reentry.mapping import build_shared_maps, project_hidden  # type: ignore
from reentry.protocol import load_protocol  # type: ignore
from reentry.snn import PlasticSNN  # type: ignore
from relation_proto import HomeostaticSNN, make_variants  # type: ignore
from run_relation_pilot import _encode_sentence_hidden  # type: ignore


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def recurrent_current_key(w_rec: np.ndarray, spikes: np.ndarray, max_norm: float = 1.0) -> tuple[np.ndarray, float]:
    """Actual synaptic current W @ spikes (same term as PlasticSNN.step), L2 capped without inflation."""
    c_raw = np.asarray(w_rec, dtype=np.float64) @ np.asarray(spikes, dtype=np.float64).reshape(-1)
    raw_norm = float(np.linalg.norm(c_raw))
    return bound_activity(c_raw, max_norm=max_norm), raw_norm


def match_norm_without_inflation(vec: np.ndarray, target_norm: float) -> np.ndarray:
    """Scale `vec` to `target_norm` strictly when both are non-zero; zero stays zero."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    if target_norm <= 1e-12:
        return np.zeros_like(v)
    vn = float(np.linalg.norm(v))
    if vn <= 1e-12:
        return np.zeros_like(v)
    return v * (float(target_norm) / vn)


def _log_softmax_and_probs(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shifted = logits - float(np.max(logits))
    exp_l = np.exp(shifted)
    z = float(np.sum(exp_l))
    logp = shifted - float(np.log(z))
    probs = exp_l / z
    return logp, probs


def _tv_from_probs(pa: np.ndarray, pb: np.ndarray) -> float:
    return 0.5 * float(np.sum(np.abs(pa - pb)))


def empirical_token_dist(token_ids: list[int], vocab_size: int) -> np.ndarray:
    q = np.zeros(int(vocab_size), dtype=np.float64)
    if not token_ids:
        return q
    for tid in token_ids:
        if 0 <= int(tid) < vocab_size:
            q[int(tid)] += 1.0
    s = float(np.sum(q))
    if s > 0.0:
        q /= s
    return q


def sparse_dot_diff(logp_a: np.ndarray, logp_b: np.ndarray, q_a: np.ndarray, q_b: np.ndarray) -> float:
    """dot(logp_a - logp_b, q_a - q_b) computed efficiently over active tokens."""
    idx = np.flatnonzero((q_a != 0.0) | (q_b != 0.0))
    if idx.size == 0:
        return 0.0
    return float(np.dot(logp_a[idx] - logp_b[idx], q_a[idx] - q_b[idx]))


def build_irregular_blind_pack(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Produce anonymized blind pack with irregular unique IDs and isolated key (no order leak)."""
    shuffle_seed = int(secrets.randbelow(2**31))
    rng = np.random.Generator(np.random.PCG64(shuffle_seed))
    order = rng.permutation(len(records))
    used_ids: set[str] = set()
    pack: list[dict[str, Any]] = []
    key_items: list[dict[str, Any]] = []
    for pos in order:
        rec = records[int(pos)]
        while True:
            bid = "b_" + secrets.token_hex(4)
            if bid not in used_ids:
                used_ids.add(bid)
                break
        pack.append({
            "id": bid,
            "prior_text": rec["prior_text"],
            "later_text": rec["later_text"],
            "later_status": rec["later_status"],
            "later_finish_reason": rec["later_finish_reason"],
        })
        key_items.append({
            "id": bid,
            "pair_idx": rec["pair_idx"],
            "side": rec["side"],
            "arm": rec["arm"],
            "decode_seed": rec["decode_seed"],
            "event_step": rec["event_step"],
        })
    return pack, {"blind_shuffle_seed": shuffle_seed, "items": key_items}


def _forward_step0_logits(
    backend: DevQwenBackend,
    layer_idx: int,
    read_v: np.ndarray,
    nbar: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    torch = backend.torch
    device = next(backend.model.parameters()).device
    emb_dtype = backend.model.get_input_embeddings().weight.dtype
    hidden_size = backend.hidden_size
    v_vec = np.asarray(read_v, dtype=np.float64).reshape(-1)
    v_norm = float(np.linalg.norm(v_vec))
    nbar_f = max(0.0, float(nbar))
    alpha_t = float(0.5 * np.tanh(v_norm / (nbar_f + 1e-8))) if (v_norm > 1e-12 and nbar_f > 1e-12) else 0.0
    info: dict[str, Any] = {"alpha": 0.0, "h0_norm": 0.0, "v_norm": v_norm, "effective_delta_norm": 0.0, "changed_values": 0, "dtype": str(emb_dtype)}

    def _hook(_m: Any, _inp: Any, out: Any) -> Any:
        hs = out[0] if isinstance(out, tuple) else out
        rest = out[1:] if isinstance(out, tuple) else None
        before = hs[0, -1, :]
        info["dtype"] = str(hs.dtype)
        h0_np = before.detach().to(dtype=torch.float32, device="cpu").numpy().astype(np.float64)
        h0_norm = float(np.linalg.norm(h0_np))
        info["h0_norm"] = h0_norm
        if alpha_t <= 0.0 or h0_norm <= 1e-12:
            return out
        info["alpha"] = alpha_t
        h0_new = (1.0 - alpha_t) * h0_np + alpha_t * h0_norm * (v_vec / (v_norm + 1e-8))
        new_hs = hs.clone()
        new_hs[0, -1, :] = torch.as_tensor(h0_new, dtype=hs.dtype, device=hs.device)
        after = new_hs[0, -1, :]
        info["changed_values"] = int((after != before).sum().item())
        info["effective_delta_norm"] = float(
            torch.linalg.norm((after - before).detach().to(dtype=torch.float64, device="cpu")).item()
        )
        return new_hs if rest is None else (new_hs,) + rest

    h = backend.layers[int(layer_idx)].register_forward_hook(_hook)
    try:
        with torch.inference_mode():
            zero_emb = torch.zeros((1, 1, hidden_size), dtype=emb_dtype, device=device)
            attn = torch.ones((1, 1), dtype=torch.long, device=device)
            out = backend.model(inputs_embeds=zero_emb, attention_mask=attn, past_key_values=None, use_cache=False, return_dict=True)
            logits = out.logits[0, -1, :].detach().to(dtype=torch.float32, device="cpu").numpy().astype(np.float64)
    finally:
        h.remove()
    return logits, info


def _feed_tail_and_silence(
    snn: HomeostaticSNN,
    m_mat: np.ndarray,
    mass: float,
    nbar: float,
    ep_cnt: int,
    tail_u_seqs: list[list[np.ndarray]],
    tail_hbars: list[np.ndarray],
    gap_steps: int,
    buffer_steps: int,
) -> tuple[HomeostaticSNN, np.ndarray, float, float, int]:
    n_neurons = int(snn.snn.cfg.n_neurons)
    hidden_dim = int(m_mat.shape[1])
    for u_seq, _hb in zip(tail_u_seqs, tail_hbars):
        acc = _EpisodeAccumulator(n_neurons, hidden_dim)
        # Re-encode through the same accumulator interface using cached hidden mean per token count
        for u, h_tok in zip(u_seq, _hb):
            r = snn.step(u=u, noise=None, plastic=True)
            acc.add(h_tok, snn.snn, r.spike_count)
        a_k, hbar_k = acc.finalize()
        m_mat, mass, nbar, ep_cnt, _ = write_episode_memory(m_mat, mass, nbar, ep_cnt, a_k, hbar_k)
        for _ in range(int(gap_steps)):
            m_mat = m_mat * ASSOC_STEP_DECAY
            mass = mass * ASSOC_STEP_DECAY
            snn.step(u=None, noise=None, plastic=True)
    for _ in range(int(buffer_steps)):
        m_mat = m_mat * ASSOC_STEP_DECAY
        mass = mass * ASSOC_STEP_DECAY
        snn.step(u=None, noise=None, plastic=True)
    return snn, m_mat, mass, nbar, ep_cnt


def _evolve_to_first_natural_spike(
    snn: HomeostaticSNN,
    m_mat: np.ndarray,
    noise_seed: int,
    max_steps: int,
    sigma: float,
) -> dict[str, Any]:
    work = snn.copy()
    m_cur = m_mat.copy()
    rng = np.random.Generator(np.random.PCG64(int(noise_seed)))
    n = int(work.snn.cfg.n_neurons)
    for t in range(1, int(max_steps) + 1):
        m_cur = m_cur * ASSOC_STEP_DECAY
        noise = rng.normal(0.0, sigma, size=n)
        res = work.step(u=None, noise=noise, plastic=True)
        if res.event:
            return {
                "triggered": True,
                "event_step": t,
                "spikes": res.spikes.copy(),
                "spike_count": int(res.spike_count),
                "first_neurons": [int(i) for i in np.flatnonzero(res.spikes)],
                "snn_at_event": work,
                "m_at_event": m_cur,
            }
    return {
        "triggered": False,
        "event_step": None,
        "spikes": None,
        "spike_count": 0,
        "first_neurons": [],
        "snn_at_event": None,
        "m_at_event": None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="First-spike recurrent synaptic current readout probe (CPU offline)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--n-pairs", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--gap-steps", type=int, default=4)
    ap.add_argument("--buffer-steps", type=int, default=64)
    ap.add_argument("--max-wait-steps", type=int, default=512)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    threads = max(1, min(3, int(args.threads)))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)

    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"拒绝覆盖非空输出目录：{out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    proto = load_protocol()
    snap = discover_complete_qwen_snapshot(args.model_path)
    backend = DevQwenBackend(snap, threads=threads, hf_cache_dir=out_dir / "_hf_offline_env", device="cpu")
    maps = build_shared_maps(hidden_dim=backend.hidden_size, seeds=proto.seeds, snn=proto.snn, branch=proto.branch)
    layer_idx = int(proto.model.capture_layer_index)
    hidden_dim = int(backend.hidden_size)
    vocab_size = int(backend.model.config.vocab_size)
    n_neurons = int(proto.snn.n_neurons)
    sigma = float(proto.snn.noise_sigma)

    _v_raw, v_homeo = make_variants(float(proto.snn.a_plus), float(proto.snn.a_minus))
    base_snn = PlasticSNN(proto.snn, int(proto.seeds.snn_init))
    zero_v = np.zeros(hidden_dim, dtype=np.float64)

    n_pairs = int(args.n_pairs)
    # Cache unrelated objective tail sequences once per pair
    tail_cache: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for p_idx in range(n_pairs):
        env = ENVS[p_idx % len(ENVS)]
        for txt in env.tail:
            if txt not in tail_cache:
                hseq = _encode_sentence_hidden(backend, layer_idx, txt)
                u_seq = [project_hidden(hseq[pos], maps) for pos in range(hseq.shape[0])]
                h_list = [hseq[pos] for pos in range(hseq.shape[0])]
                tail_cache[txt] = (u_seq, h_list)
    print(f"[curr] encoded {len(tail_cache)} unique tail sentences in {time.monotonic() - t0:.1f}s", flush=True)

    episode_rows: list[dict[str, Any]] = []
    pair_metrics: list[dict[str, Any]] = []
    free_cont_rows: list[dict[str, Any]] = []
    blind_candidates: list[dict[str, Any]] = []

    arms = ("curr_own_W", "curr_partner_W_matched", "curr_shuffled_matched", "plain_activity_readout", "zero_injection")

    for p_idx in range(n_pairs):
        env = ENVS[p_idx % len(ENVS)]
        tail_u = [tail_cache[t][0] for t in env.tail]
        tail_h = [tail_cache[t][1] for t in env.tail]
        side_data: dict[str, dict[str, Any]] = {}

        # 1) Create A and B from identical zero-text starting point with fixed distinct seeds
        for s_i, side in enumerate(("A", "B")):
            dseed = 74000 + 2 * p_idx + s_i
            snn_s = HomeostaticSNN(base_snn, v_homeo)
            acc = _EpisodeAccumulator(n_neurons, hidden_dim)

            def _on_tok(h: np.ndarray, _pos: int, _tid: int, _snn=snn_s, _acc=acc) -> None:
                u = project_hidden(h, maps)
                r = _snn.step(u=u, noise=None, plastic=True)
                _acc.add(h, _snn.snn, r.spike_count)

            gen = _generate_single_step_intervention(
                torch_mod=backend.torch,
                model=backend.model,
                layers=backend.layers,
                tokenizer=backend.tokenizer,
                stop_ids=backend.stop_ids,
                confirmed_bos_id=backend.confirmed_bos_id,
                hidden_size=hidden_dim,
                capture_layer_index=layer_idx,
                modulation_layer_index=layer_idx,
                max_new_tokens=int(args.max_new_tokens),
                decode_seed=dseed,
                temperature=float(proto.generation.temperature),
                top_p=float(proto.generation.top_p),
                repetition_penalty=float(proto.generation.repetition_penalty),
                read_v=zero_v,
                nbar=0.0,
                on_generated_hidden=_on_tok,
            )
            a_k, hbar_k = acc.finalize()
            m_mat, mass, nbar, ep_cnt, wrote_m = write_episode_memory(
                np.zeros((n_neurons, hidden_dim), dtype=np.float64), 0.0, 0.0, 0, a_k, hbar_k
            )
            # 2) Same unrelated tail + same zero-input buffer (no replay!)
            snn_post, m_post, mass_post, nbar_post, ep_post = _feed_tail_and_silence(
                snn_s, m_mat, mass, nbar, ep_cnt, tail_u, tail_h, int(args.gap_steps), int(args.buffer_steps)
            )
            # 3) Common noise stream until natural first spike (even 1 tick! No burst gate)
            ev = _evolve_to_first_natural_spike(snn_post, m_post, 140000 + p_idx, int(args.max_wait_steps), sigma)
            episode_rows.append({
                "pair_idx": p_idx,
                "side": side,
                "decode_seed": dseed,
                "noise_seed": 140000 + p_idx,
                "tail_env_id": env.env_id,
                "status": gen.status,
                "finish_reason": gen.finish_reason,
                "output_len": len(gen.output_token_ids),
                "output_token_ids": gen.output_token_ids,
                "output_text": gen.output_text,
                "writeback_count": gen.writeback_count,
                "wrote_m": wrote_m,
                "m_episodes_after_tail": ep_post,
                "m_fro_after_buffer": float(np.linalg.norm(m_post)),
                "theta_l2_after_buffer": float(np.linalg.norm(snn_post.theta)),
                "triggered": ev["triggered"],
                "event_step": ev["event_step"],
                "spike_count": ev["spike_count"],
                "first_neurons": ev["first_neurons"],
                "error": gen.error,
            })
            side_data[side] = {
                "gen": gen,
                "q_dist": empirical_token_dist(gen.output_token_ids, vocab_size),
                "w_post": snn_post.snn.w_rec.copy(),
                "ev": ev,
                "nbar": nbar_post,
                "mass": mass_post,
            }

        # 4) Locked-snapshot 5-arm logits measurement + 2-arm free continuations
        w_diff_ab_fro = float(np.linalg.norm(side_data["A"]["w_post"] - side_data["B"]["w_post"]))
        perm = np.random.Generator(np.random.PCG64(141000 + p_idx)).permutation(n_neurons)
        q_a = side_data["A"]["q_dist"]
        q_b = side_data["B"]["q_dist"]
        both_trig = bool(side_data["A"]["ev"]["triggered"] and side_data["B"]["ev"]["triggered"])
        logp_by_arm_side: dict[str, dict[str, np.ndarray]] = {a: {} for a in arms}
        prob_by_arm_side: dict[str, dict[str, np.ndarray]] = {a: {} for a in arms}
        arm_infos: dict[str, dict[str, Any]] = {}

        for s_i, (side, partner) in enumerate((("A", "B"), ("B", "A"))):
            ev = side_data[side]["ev"]
            if not ev["triggered"]:
                for cont_arm in ("curr_own_W", "curr_partner_W_matched"):
                    free_cont_rows.append({
                        "pair_idx": p_idx, "side": side, "arm": cont_arm,
                        "triggered": False, "status": "not_triggered", "finish_reason": "not_triggered",
                        "output_len": 0, "output_token_ids": [], "output_text": "",
                    })
                continue

            spk = ev["spikes"]
            snn_ev = ev["snn_at_event"]
            m_ev = ev["m_at_event"]
            nbar_ev = float(side_data[side]["nbar"])
            w_own = snn_ev.snn.w_rec
            w_part = side_data[partner]["w_post"]

            c_own_key, c_own_raw_norm = recurrent_current_key(w_own, spk, max_norm=1.0)
            c_own_norm = float(np.linalg.norm(c_own_key))
            c_part_raw = w_part @ spk.astype(np.float64)
            c_part_raw_norm = float(np.linalg.norm(c_part_raw))
            c_part_key = match_norm_without_inflation(c_part_raw, c_own_norm)
            c_shuf_key = c_own_key[perm].copy()
            s_plain = snn_activity_snapshot(snn_ev.snn)

            keys_map = {
                "curr_own_W": c_own_key,
                "curr_partner_W_matched": c_part_key,
                "curr_shuffled_matched": c_shuf_key,
                "plain_activity_readout": s_plain,
                "zero_injection": np.zeros(n_neurons, dtype=np.float64),
            }
            v_map = {a: (zero_v if a == "zero_injection" else (m_ev.T @ k)) for a, k in keys_map.items()}
            side_info: dict[str, Any] = {
                "event_step": ev["event_step"],
                "spike_count": ev["spike_count"],
                "c_own_raw_norm": c_own_raw_norm,
                "c_part_raw_norm": c_part_raw_norm,
                "c_key_norm_matched": c_own_norm,
                "c_own_vs_part_cos": _cosine(c_own_key, c_part_key),
                "c_own_vs_shuf_cos": _cosine(c_own_key, c_shuf_key),
                "v_own_vs_part_cos": _cosine(v_map["curr_own_W"], v_map["curr_partner_W_matched"]),
                "v_own_vs_shuf_cos": _cosine(v_map["curr_own_W"], v_map["curr_shuffled_matched"]),
                "v_own_vs_plain_cos": _cosine(v_map["curr_own_W"], v_map["plain_activity_readout"]),
                "plain_key_norm": float(np.linalg.norm(s_plain)),
                "arms": {},
            }
            for a in arms:
                lg, inf = _forward_step0_logits(backend, layer_idx, v_map[a], 0.0 if a == "zero_injection" else nbar_ev)
                lp, pr = _log_softmax_and_probs(lg)
                logp_by_arm_side[a][side] = lp
                prob_by_arm_side[a][side] = pr
                side_info["arms"][a] = {
                    "key_norm": float(np.linalg.norm(keys_map[a])),
                    "v_norm": inf["v_norm"],
                    "alpha": inf["alpha"],
                    "effective_delta_norm": inf["effective_delta_norm"],
                    "changed_values": inf["changed_values"],
                    "dtype": inf["dtype"],
                }
            # Within-side causal W swap alignment: own_W vs partner_W against (q_own - q_partner)
            q_own, q_par = (q_a, q_b) if side == "A" else (q_b, q_a)
            side_info["within_side_ownW_minus_partW_align"] = sparse_dot_diff(
                logp_by_arm_side["curr_own_W"][side],
                logp_by_arm_side["curr_partner_W_matched"][side],
                q_own, q_par,
            )
            side_info["within_side_ownW_minus_partW_tv"] = _tv_from_probs(
                prob_by_arm_side["curr_own_W"][side], prob_by_arm_side["curr_partner_W_matched"][side]
            )
            side_info["within_side_ownW_minus_shuf_align"] = sparse_dot_diff(
                logp_by_arm_side["curr_own_W"][side],
                logp_by_arm_side["curr_shuffled_matched"][side],
                q_own, q_par,
            )
            arm_infos[side] = side_info

            # Free continuations for curr_own_W and curr_partner_W_matched (distinct decode seed)
            cont_seed = 74200 + 2 * p_idx + s_i
            for cont_arm in ("curr_own_W", "curr_partner_W_matched"):
                cgen = _generate_single_step_intervention(
                    torch_mod=backend.torch,
                    model=backend.model,
                    layers=backend.layers,
                    tokenizer=backend.tokenizer,
                    stop_ids=backend.stop_ids,
                    confirmed_bos_id=backend.confirmed_bos_id,
                    hidden_size=hidden_dim,
                    capture_layer_index=layer_idx,
                    modulation_layer_index=layer_idx,
                    max_new_tokens=int(args.max_new_tokens),
                    decode_seed=cont_seed,
                    temperature=float(proto.generation.temperature),
                    top_p=float(proto.generation.top_p),
                    repetition_penalty=float(proto.generation.repetition_penalty),
                    read_v=v_map[cont_arm],
                    nbar=nbar_ev,
                    on_generated_hidden=lambda _h, _i, _t: None,
                )
                free_cont_rows.append({
                    "pair_idx": p_idx,
                    "side": side,
                    "arm": cont_arm,
                    "triggered": True,
                    "event_step": ev["event_step"],
                    "decode_seed": cont_seed,
                    "status": cgen.status,
                    "finish_reason": cgen.finish_reason,
                    "alpha": cgen.alpha,
                    "effective_delta_norm": cgen.effective_delta_norm,
                    "changed_values": cgen.changed_values,
                    "output_len": len(cgen.output_token_ids),
                    "output_token_ids": cgen.output_token_ids,
                    "output_text": cgen.output_text,
                    "error": cgen.error,
                })
                blind_candidates.append({
                    "pair_idx": p_idx,
                    "side": side,
                    "arm": cont_arm,
                    "decode_seed": cont_seed,
                    "event_step": ev["event_step"],
                    "prior_text": side_data[side]["gen"].output_text,
                    "later_text": cgen.output_text,
                    "later_status": cgen.status,
                    "later_finish_reason": cgen.finish_reason,
                })

        pair_rec: dict[str, Any] = {
            "pair_idx": p_idx,
            "env_tail_id": env.env_id,
            "w_diff_ab_fro": w_diff_ab_fro,
            "both_triggered": both_trig,
            "side_info": arm_infos,
            "pair_align": {},
            "pair_tv": {},
        }
        if both_trig:
            for a in arms:
                pair_rec["pair_align"][a] = sparse_dot_diff(logp_by_arm_side[a]["A"], logp_by_arm_side[a]["B"], q_a, q_b)
                pair_rec["pair_tv"][a] = _tv_from_probs(prob_by_arm_side[a]["A"], prob_by_arm_side[a]["B"])
        pair_metrics.append(pair_rec)
        print(f"[curr] pair {p_idx}/{n_pairs} both_trig={both_trig} w_diff={w_diff_ab_fro:.4f} ({time.monotonic() - t0:.1f}s)", flush=True)

    # Save raw files
    with (out_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for r in episode_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "pair_metrics.jsonl").open("w", encoding="utf-8") as f:
        for r in pair_metrics:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "free_continuations.jsonl").open("w", encoding="utf-8") as f:
        for r in free_cont_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    blind_pack, blind_key = build_irregular_blind_pack(blind_candidates)
    (out_dir / "blind_pair_pack.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in blind_pack) + "\n", encoding="utf-8"
    )
    (out_dir / "blind_pair_key_isolated.json").write_text(
        json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Aggregates
    both_pairs = [r for r in pair_metrics if r["both_triggered"]]
    agg_arms = {}
    for a in arms:
        vals = [r["pair_align"][a] for r in both_pairs]
        tvs = [r["pair_tv"][a] for r in both_pairs]
        agg_arms[a] = {
            "n_pairs": len(both_pairs),
            "mean_pair_logprob_align": float(np.mean(vals)) if vals else None,
            "pos_pairs": sum(1 for x in vals if x > 0.0),
            "neg_pairs": sum(1 for x in vals if x < 0.0),
            "mean_pair_tv": float(np.mean(tvs)) if tvs else None,
        }

    # Exact token equality between curr_own_W and curr_partner_W_matched free continuations
    cont_by_key = {(r["pair_idx"], r["side"], r["arm"]): r for r in free_cont_rows}
    trig_sides = [(r["pair_idx"], r["side"]) for r in episode_rows if r["triggered"]]
    exact_same_own_vs_part = sum(
        1 for p_i, sd in trig_sides
        if cont_by_key[(p_i, sd, "curr_own_W")]["output_token_ids"]
        == cont_by_key[(p_i, sd, "curr_partner_W_matched")]["output_token_ids"]
    )
    within_aligns = [
        pm["side_info"][sd]["within_side_ownW_minus_partW_align"]
        for pm in pair_metrics for sd in ("A", "B") if sd in pm["side_info"]
    ]
    within_tvs = [
        pm["side_info"][sd]["within_side_ownW_minus_partW_tv"]
        for pm in pair_metrics for sd in ("A", "B") if sd in pm["side_info"]
    ]
    c_cos_list = [
        pm["side_info"][sd]["c_own_vs_part_cos"]
        for pm in pair_metrics for sd in ("A", "B") if sd in pm["side_info"]
    ]
    v_cos_part_list = [
        pm["side_info"][sd]["v_own_vs_part_cos"]
        for pm in pair_metrics for sd in ("A", "B") if sd in pm["side_info"]
    ]
    v_cos_plain_list = [
        pm["side_info"][sd]["v_own_vs_plain_cos"]
        for pm in pair_metrics for sd in ("A", "B") if sd in pm["side_info"]
    ]
    alpha_own_list = [
        pm["side_info"][sd]["arms"]["curr_own_W"]["alpha"]
        for pm in pair_metrics for sd in ("A", "B") if sd in pm["side_info"]
    ]
    alpha_plain_list = [
        pm["side_info"][sd]["arms"]["plain_activity_readout"]["alpha"]
        for pm in pair_metrics for sd in ("A", "B") if sd in pm["side_info"]
    ]

    wall_sec = round(time.monotonic() - t0, 3)
    summary = {
        "created_utc": _utc_now(),
        "wall_seconds": wall_sec,
        "device": "cpu",
        "threads": threads,
        "readout_note": "pair_logprob_align = dot(logp_A - logp_B, q_A - q_B) measures surface token/distribution bias ONLY, NOT semantic continuity or agency.",
        "shared_seed_note": "All pairs share initial SNN seed (73501); A/B within a pair share noise seed (140000+pair). NOT 16 independent individuals.",
        "model_identity": backend.identity(),
        "frozen_params": {
            "n_pairs": n_pairs,
            "max_new_tokens": int(args.max_new_tokens),
            "gap_steps": int(args.gap_steps),
            "buffer_steps": int(args.buffer_steps),
            "max_wait_steps": int(args.max_wait_steps),
            "noise_sigma": sigma,
            "snn_variant": v_homeo.__dict__,
            "burst_gate": "disabled_all_natural_first_spikes_included",
        },
        "denominators": {
            "total_episodes": len(episode_rows),
            "empty_or_direct_end_episodes": sum(1 for r in episode_rows if r["status"] != "called_nonempty"),
            "failed_episodes": sum(1 for r in episode_rows if r["status"] == "failed"),
            "triggered_sides": len(trig_sides),
            "untriggered_sides": len(episode_rows) - len(trig_sides),
            "both_triggered_pairs": len(both_pairs),
            "free_cont_total_slots": len(free_cont_rows),
            "free_cont_triggered": len(trig_sides) * 2,
            "free_cont_stop_eos": sum(1 for r in free_cont_rows if r["finish_reason"] == "stop"),
            "free_cont_length_cap": sum(1 for r in free_cont_rows if r["finish_reason"] == "length"),
        },
        "aggregate_pair_arms": agg_arms,
        "within_side_w_swap": {
            "n_sides": len(within_aligns),
            "mean_ownW_minus_partW_align": float(np.mean(within_aligns)) if within_aligns else None,
            "pos_sides_ownW_gt_partW": sum(1 for x in within_aligns if x > 0.0),
            "mean_ownW_minus_partW_tv": float(np.mean(within_tvs)) if within_tvs else None,
            "exact_same_tokens_free_cont_own_vs_part": exact_same_own_vs_part,
        },
        "geometry_and_effective_strength": {
            "mean_w_diff_ab_fro": float(np.mean([pm["w_diff_ab_fro"] for pm in pair_metrics])),
            "mean_c_own_vs_part_cos": float(np.mean(c_cos_list)) if c_cos_list else None,
            "mean_v_own_vs_part_cos": float(np.mean(v_cos_part_list)) if v_cos_part_list else None,
            "mean_v_own_vs_plain_cos": float(np.mean(v_cos_plain_list)) if v_cos_plain_list else None,
            "mean_alpha_curr_own_W": float(np.mean(alpha_own_list)) if alpha_own_list else None,
            "mean_alpha_plain_activity": float(np.mean(alpha_plain_list)) if alpha_plain_list else None,
        },
        "files": [
            "episodes.jsonl",
            "pair_metrics.jsonl",
            "free_continuations.jsonl",
            "blind_pair_pack.jsonl",
            "blind_pair_key_isolated.json",
            "current_summary.json",
        ],
    }
    (out_dir / "current_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[curr] done in {wall_sec}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(
        "[POLICY BLOCK] 历史 Qwen2.5-0.5B 探针已停用，只保留历史存档供只读审计。"
        " 活动入口仅允许 01-ai/Yi-1.5-9B Base (80d5471b1eae28beae33e06eadbd4b48e74d4ce1)+NF4+核验 v18。"
    )
