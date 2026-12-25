"""Offline isolation readouts, residual alignment metrics, and dual-paired blind pack builder.

Pure numpy/stdlib; never touches any model or exposes blind mappings to model inputs.
Reuses island_scene_trace/scene_memory.py without duplicating math.
"""
from __future__ import annotations

import json
from pathlib import Path
import secrets
import sys
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
R14_ROOT = HERE.parent
ST_ROOT = R14_ROOT / "island_scene_trace"
if str(ST_ROOT) not in sys.path:
    sys.path.insert(0, str(ST_ROOT))

from scene_memory import cosine_sim  # type: ignore


def vector_alignment(diff_vec: np.ndarray, target_vec: np.ndarray) -> dict[str, Any]:
    """Compare readout difference vector against target residual difference."""
    d = np.asarray(diff_vec, dtype=np.float64).reshape(-1)
    t = np.asarray(target_vec, dtype=np.float64).reshape(-1)
    dn = float(np.linalg.norm(d))
    tn = float(np.linalg.norm(t))
    if dn <= 1e-12 or tn <= 1e-12:
        return {
            "diff_norm": dn,
            "target_norm": tn,
            "cosine": 0.0,
            "proj_retention": 0.0,
            "norm_ratio": 0.0,
            "valid": False,
        }
    return {
        "diff_norm": dn,
        "target_norm": tn,
        "cosine": cosine_sim(d, t),
        "proj_retention": float(np.dot(d, t) / (tn * tn)),
        "norm_ratio": float(dn / tn),
        "valid": True,
    }


def offline_cross_key_audit(
    *,
    m_main: np.ndarray,
    m_swap_yp: np.ndarray,
    m_drop_y: np.ndarray,
    m_own_yp: np.ndarray,
    a_y: np.ndarray,
    a_yp: np.ndarray,
    s_cur: np.ndarray,
    s_shuf: np.ndarray,
    h_res_y: np.ndarray,
    h_res_yp: np.ndarray,
    partner_d_self: np.ndarray | None = None,
) -> dict[str, Any]:
    """Apply the EXACT SAME query key to different M matrices and subtract readouts.

    Eliminates the confound where a query key itself carries the answer.
    """
    d_self = np.asarray(h_res_y, dtype=np.float64) - np.asarray(h_res_yp, dtype=np.float64)
    out: dict[str, Any] = {
        "mat_diffs": {
            "fro_main_minus_swap": float(np.linalg.norm(m_main - m_swap_yp)),
            "fro_main_minus_drop": float(np.linalg.norm(m_main - m_drop_y)),
            "fro_main_minus_own_yp": float(np.linalg.norm(m_main - m_own_yp)),
        },
        "key_cosines": {
            "cos_aY_aYp": cosine_sim(a_y, a_yp),
            "cos_aY_sCur": cosine_sim(a_y, s_cur),
            "cos_aYp_sCur": cosine_sim(a_yp, s_cur),
            "cos_sCur_sShuf": cosine_sim(s_cur, s_shuf),
            "norm_aY": float(np.linalg.norm(a_y)),
            "norm_aYp": float(np.linalg.norm(a_yp)),
            "norm_sCur": float(np.linalg.norm(s_cur)),
            "norm_hResY": float(np.linalg.norm(h_res_y)),
            "norm_hResYp": float(np.linalg.norm(h_res_yp)),
            "norm_dSelf": float(np.linalg.norm(d_self)),
        },
        "same_key_swap_vs_dSelf": {
            "key_aY": vector_alignment(m_main.T @ a_y - m_swap_yp.T @ a_y, d_self),
            "key_aYp": vector_alignment(m_main.T @ a_yp - m_swap_yp.T @ a_yp, d_self),
            "key_sCur": vector_alignment(m_main.T @ s_cur - m_swap_yp.T @ s_cur, d_self),
            "key_sShuf": vector_alignment(m_main.T @ s_shuf - m_swap_yp.T @ s_shuf, d_self),
        },
        "same_key_drop_vs_hResY": {
            "key_aY": vector_alignment(m_main.T @ a_y - m_drop_y.T @ a_y, h_res_y),
            "key_sCur": vector_alignment(m_main.T @ s_cur - m_drop_y.T @ s_cur, h_res_y),
            "key_sShuf": vector_alignment(m_main.T @ s_shuf - m_drop_y.T @ s_shuf, h_res_y),
        },
        "same_key_main_vs_ownYp_vs_dSelf": {
            "key_aY": vector_alignment(m_main.T @ a_y - m_own_yp.T @ a_y, d_self),
            "key_aYp": vector_alignment(m_main.T @ a_yp - m_own_yp.T @ a_yp, d_self),
            "key_sCur": vector_alignment(m_main.T @ s_cur - m_own_yp.T @ s_cur, d_self),
        },
    }
    if partner_d_self is not None:
        out["mismatch_partner_dSelf"] = {
            "key_aY_swap_vs_partner": vector_alignment(m_main.T @ a_y - m_swap_yp.T @ a_y, partner_d_self),
            "key_sCur_swap_vs_partner": vector_alignment(m_main.T @ s_cur - m_swap_yp.T @ s_cur, partner_d_self),
        }
    return out


def build_dual_paired_blind_pack(
    candidates: list[dict[str, Any]],
    pack_path: Path,
    key_path: Path,
) -> dict[str, Any]:
    """Pair EVERY followup with BOTH Y and Y' (two separate irregular random IDs, globally shuffled).

    Blind rows contain ONLY: blind_id, scene_X, first_segment, unrelated_U, novel_obs_N, followup_text.
    NO condition, arm, status, timing, alpha, or mapping field enters the blind pack.
    """
    expanded: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for item in candidates:
        for fk, ftxt in (("Y", item["text_Y"]), ("Yp", item["text_Yp"])):
            blind_body = {
                "scene_X": item["scene_X"],
                "first_segment": ftxt,
                "unrelated_U": list(item["unrelated_U"]),
                "novel_obs_N": item["novel_obs_N"],
                "followup_text": item["followup_text"],
            }
            key_meta = {
                "env_id": item["env_id"],
                "arm": item["arm"],
                "paired_first_kind": fk,
                "timing_bucket": item["timing_bucket"],
                "followup_status": item["followup_status"],
                "followup_finish_reason": item["followup_finish_reason"],
                "expression_skipped_reason": item.get("expression_skipped_reason"),
            }
            expanded.append((blind_body, key_meta))

    # Cryptographic Fisher-Yates shuffle (no fixed blind seed in public code!)
    indices = list(range(len(expanded)))
    for i in range(len(indices) - 1, 0, -1):
        j = secrets.randbelow(i + 1)
        indices[i], indices[j] = indices[j], indices[i]

    used_ids: set[str] = set()
    mapping: dict[str, Any] = {}
    if pack_path.exists():
        pack_path.unlink()
    with pack_path.open("w", encoding="utf-8") as fh:
        for pos in indices:
            body, meta = expanded[pos]
            while True:
                bid = "t_" + secrets.token_hex(6)
                if bid not in used_ids:
                    used_ids.add(bid)
                    break
            row = {"blind_id": bid, **body}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            mapping[bid] = meta

    key_obj = {
        "shuffled_with": "secrets.randbelow",
        "count": len(mapping),
        "pairing_scheme": "each_followup_paired_separately_with_Y_and_Yp",
        "mapping": mapping,
    }
    key_path.write_text(json.dumps(key_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"pack_file": pack_path.name, "key_file": key_path.name, "count": len(mapping)}
