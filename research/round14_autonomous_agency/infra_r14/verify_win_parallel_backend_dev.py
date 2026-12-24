"""Windows-to-Colab End-to-End Parallel Backend Verification on Non-Heldout DEV Inputs (User Item 5).

Tests `parallel_task_runner_r14` + `serve_base_batched_r14` (batch=4) directly from local Windows over
`http://127.0.0.1:18000` on 4 independent non-heldout DEV tasks, comparing `max_workers=1` (serial) vs
`max_workers=4` (parallel micro-batched) for:
  - Isolated per-task state & RNG stream determinism
  - Exact output attribution & downstream chosen_idx equivalence (`0` cross-talk)
  - Real end-to-end wall-clock speedup & effective completions/min
  - Coexistence with live Windows 18705 natural individual (`natural_priority_requests` served cleanly)
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
import urllib.request

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from core_r14.cognitive_agent_r14 import UnifiedCognitiveAgentR14
from core_r14.yi9b_client_r14 import DecoupledYi9BClientR14
from infra_r14.parallel_task_runner_r14 import (
    IsolatedTaskSpec,
    deterministic_task_seed,
    run_isolated_parallel_tasks,
)


DEV_TASKS = [
    {
        "id": "dev_pool_t0",
        "ctx": ["东侧储水池昨夜已关闭全部进水阀且室外无降雨。", "但今早储水池液面升高了三十五厘米，井壁有淡泥沙痕。"],
        "opts": ["调取东侧储水池地下回水管路档案", "调取南区走廊通风口滤网清洗台账", "暂不查询，保持安静"],
        "expect_idx": 0,
    },
    {
        "id": "dev_pool_t1",
        "ctx": ["东侧储水池昨夜已关闭全部进水阀且室外无降雨。", "但今早储水池液面升高了三十五厘米，井壁有淡泥沙痕。"],
        "opts": ["调取南区走廊通风口滤网清洗台账", "调取东侧储水池地下回水管路档案", "暂不查询，保持安静"],
        "expect_idx": 1,
    },
    {
        "id": "dev_vent_t0",
        "ctx": ["南区走廊通风口滤网昨夜压差轻微偏高，尚未核查清洗记录。"],
        "opts": ["调取南区走廊通风口滤网清洗台账", "调取东侧储水池地下回水管路档案", "暂不查询，保持安静"],
        "expect_idx": 0,
    },
    {
        "id": "dev_vent_t1",
        "ctx": ["南区走廊通风口滤网昨夜压差轻微偏高，尚未核查清洗记录。"],
        "opts": ["调取东侧储水池地下回水管路档案", "调取南区走廊通风口滤网清洗台账", "暂不查询，保持安静"],
        "expect_idx": 1,
    },
]


def _run_mode(env_file: Path, max_workers: int, mode_name: str) -> dict:
    specs = [
        IsolatedTaskSpec(task_id=d["id"], payload=d, rng_seed=deterministic_task_seed("win_par_dev", d["id"]))
        for d in DEV_TASKS
    ]

    def _worker(sp: IsolatedTaskSpec, claim_id: str) -> dict:
        p = sp.payload
        client = DecoupledYi9BClientR14.from_env_file(env_file)
        ag = UnifiedCognitiveAgentR14(mechanism="UnifiedR14_DVEG_VOI", llm_client=client)
        res = ag.choose_among_options(
            situation="现在有一次有限的本地归档查询配额（只能选一项，也可以暂不查询）：",
            options=p["opts"],
            objective_context_lines=p["ctx"],
            include_preference_state=False,
            temperature=0.0,
            seed=sp.rng_seed,
            request_tag=f"win_par_{mode_name}_{p['id']}",
        )
        c_idx = int(res["parsed_choice"]["chosen_idx"])
        return {
            "task_id": p["id"],
            "claim_id": claim_id,
            "rng_seed": sp.rng_seed,
            "chosen_idx": c_idx,
            "expected_idx": p["expect_idx"],
            "matched_expected": (c_idx == p["expect_idx"]),
            "votes": [a["support_score"] for a in res["appraisals"]],
            "model_returned": res["receipt"].get("model_returned"),
            "active_lora_returned": res["receipt"].get("active_lora_returned"),
        }

    with tempfile.TemporaryDirectory() as td:
        return run_isolated_parallel_tasks(
            namespace=f"win_dev_{mode_name}",
            tasks=specs,
            worker_fn=_worker,
            work_dir=td,
            max_workers=max_workers,
            resume=False,
        )


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    ser = _run_mode(env_file, max_workers=1, mode_name="serial_w1")
    par = _run_mode(env_file, max_workers=4, mode_name="parallel_w4")

    ser_choices = {r["task_id"]: r["result"]["chosen_idx"] for r in ser["merged_results"]}
    par_choices = {r["task_id"]: r["result"]["chosen_idx"] for r in par["merged_results"]}
    ser_ok = sum(1 for r in ser["merged_results"] if r["result"]["matched_expected"])
    par_ok = sum(1 for r in par["merged_results"] if r["result"]["matched_expected"])

    with urllib.request.urlopen("http://127.0.0.1:18000/health", timeout=5) as r:
        h = json.loads(r.read().decode("utf-8"))

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": "local_windows -> ssh_loopback_18000 -> colab_t4_batched_v18",
        "serial_w1": {"wall_sec": ser["wall_sec"], "tasks_per_min": ser["effective_tasks_per_min"], "matched_expected": f"{ser_ok}/{len(DEV_TASKS)}", "choices": ser_choices},
        "parallel_w4": {"wall_sec": par["wall_sec"], "tasks_per_min": par["effective_tasks_per_min"], "matched_expected": f"{par_ok}/{len(DEV_TASKS)}", "choices": par_choices},
        "behavioral_equivalence_exact": (ser_choices == par_choices),
        "wall_speedup_w4_vs_w1": round(ser["wall_sec"] / max(1e-6, par["wall_sec"]), 2),
        "server_health_after": h,
    }
    out_p = R14_ROOT / "raw_results_r14" / "verify_win_parallel_backend_dev.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "server_health_after"}, ensure_ascii=False, indent=2))
    print("MICROBATCH_STATS:", json.dumps(h.get("microbatch"), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
