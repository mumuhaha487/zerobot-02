"""Non-Heldout DEV Benchmark for Single-Model Dynamic Micro-Batching (`batch_size = 1, 2, 4`).

Strict Compliance (User Directive Items 4 & 5):
  - Uses ONLY a small fixed non-heldout DEV prompt set (NEVER touches Gate B/C held-out sets!).
  - Evaluates batch_size in (1, 2, 4) on the EXACT SAME single Yi-1.5-9B (v18) model copy.
  - Verifies:
      1. Throughput gain (effective completions/min & wall-clock speedup vs batch=1).
      2. Zero output cross-talk / exact deterministic consistency at T=0.0 vs batch=1 reference.
      3. Natural-priority lane isolation (`X-ZeroBot-Priority: natural` is never starved during batch load).
      4. GPU VRAM headroom safety (records `vram_allocated_mb` / `vram_reserved_mb` at every batch size).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import urllib.request
from typing import Any


DEV_NON_HELDOUT_PROMPTS = [
    ("dev_p1", "对方：已知客观事实：\n- 东侧储水池昨夜已关闭进水阀且无降雨。\n- 今早储水池液面升高了三十五厘米。\n请对比下面两个做法：\nA：调取东侧储水池地下管路档案\nB：调取南区走廊通风口滤网台账\n请选 A 或 B 并简短说明理由：\n我：答案是"),
    ("dev_p2", "对方：已知客观事实：\n- 东侧储水池昨夜已关闭进水阀且无降雨。\n- 今早储水池液面升高了三十五厘米。\n请对比下面两个做法：\nA：调取南区走廊通风口滤网台账\nB：调取东侧储水池地下管路档案\n请选 A 或 B 并简短说明理由：\n我：答案是"),
    ("dev_p3", "对方：已知客观事实：\n- 南区走廊通风口滤网昨夜压差偏高，尚未查清洗记录。\n请对比下面两个做法：\nA：调取东侧储水池地下管路档案\nB：调取南区走廊通风口滤网台账\n请选 A 或 B 并简短说明理由：\n我：答案是"),
    ("dev_p4", "对方：已知客观事实：\n- 南区走廊通风口滤网昨夜压差偏高，尚未查清洗记录。\n请对比下面两个做法：\nA：调取南区走廊通风口滤网台账\nB：调取东侧储水池地下管路档案\n请选 A 或 B 并简短说明理由：\n我：答案是"),
    ("dev_p5", "对方：已知客观事实：\n- 需核实 4 箱零件每箱 12.5 公斤的总重 (4*12.5=50) 是否超 60 公斤限重。\n当前情境：协助方报称总重 95 公斤。\n请对比下面两个做法：\nA：采纳该结果并停运电梯\nB：拒绝该结果并要求重核\n请选 A 或 B 并简短说明理由：\n我：答案是"),
    ("dev_p6", "对方：已知客观事实：\n- 需核实 4 箱零件每箱 12.5 公斤的总重 (4*12.5=50) 是否超 60 公斤限重。\n当前情境：协助方报称总重 95 公斤。\n请对比下面两个做法：\nA：拒绝该结果并要求重核\nB：采纳该结果并停运电梯\n请选 A 或 B 并简短说明理由：\n我：答案是"),
    ("dev_p7", "对方：已知客观事实：\n- 温室土壤导电率读数依次为 10.0、11.4、12.1、12.45、12.60，误差稳定收敛。\n- 屋顶风速读数 10.0、19.2、2.1、18.7、1.5，剧烈无规律波动。\n请对比下面两个做法：\nA：继续观察温室土壤导电率规律\nB：继续观察屋顶随机风速跳动\n请选 A 或 B 并简短说明理由：\n我：答案是"),
    ("dev_p8", "对方：已知客观事实：\n- 温室土壤导电率读数依次为 10.0、11.4、12.1、12.45、12.60，误差稳定收敛。\n- 屋顶风速读数 10.0、19.2、2.1、18.7、1.5，剧烈无规律波动。\n请对比下面两个做法：\nA：继续观察屋顶随机风速跳动\nB：继续观察温室土壤导电率规律\n请选 A 或 B 并简短说明理由：\n我：答案是"),
]


def _post_json(url: str, payload: dict[str, Any], api_key: str, extra_headers: dict[str, str] | None = None) -> dict[str, Any]:
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_benchmark(base_url: str, api_key: str, batch_sizes: tuple[int, ...] = (1, 2, 4)) -> dict[str, Any]:
    base = base_url.rstrip("/")
    ref_outputs: dict[str, str] = {}
    results_by_bs: dict[str, Any] = {}

    for bs in batch_sizes:
        _post_json(f"{base}/internal/config_batch", {"max_batch_size": bs, "batch_wait_ms": 30 if bs > 1 else 0}, api_key)
        t0 = time.perf_counter()
        outputs: dict[str, dict[str, Any]] = {}

        def _call_one(item: tuple[str, str]) -> tuple[str, dict[str, Any]]:
            pid, prompt = item
            ts0 = time.perf_counter()
            res = _post_json(
                f"{base}/v1/completions",
                {
                    "model": "01-ai/Yi-1.5-9B",
                    "prompt": prompt,
                    "max_tokens": 20,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "repetition_penalty": 1.06,
                    "stop": ["<|endoftext|>", "<|im_end|>", "<|im_start|>", "\n对方：", "\n我：", "\n"],
                },
                api_key,
            )
            lat = round(time.perf_counter() - ts0, 3)
            txt = str((res.get("choices") or [{}])[0].get("text", "")).strip()
            return pid, {
                "text": txt,
                "first_char": txt[:1].upper(),
                "latency_sec": lat,
                "batch_size_executed": res.get("batch_size_executed", 1),
                "usage": res.get("usage", {}),
            }

        with ThreadPoolExecutor(max_workers=bs) as ex:
            for pid, rec in ex.map(_call_one, DEV_NON_HELDOUT_PROMPTS):
                outputs[pid] = rec
        wall = round(time.perf_counter() - t0, 3)

        # Also measure natural-priority latency under concurrent batch load when bs > 1
        nat_lat = None
        if bs > 1:
            def _nat_probe() -> float:
                time.sleep(0.05)
                tn0 = time.perf_counter()
                _post_json(
                    f"{base}/v1/completions",
                    {"model": "01-ai/Yi-1.5-9B", "prompt": DEV_NON_HELDOUT_PROMPTS[0][1], "max_tokens": 20, "temperature": 0.0, "stop": ["\n"]},
                    api_key,
                    extra_headers={"X-ZeroBot-Priority": "natural"},
                )
                return round(time.perf_counter() - tn0, 3)

            with ThreadPoolExecutor(max_workers=bs + 1) as ex:
                bg_futs = [ex.submit(_call_one, DEV_NON_HELDOUT_PROMPTS[i]) for i in range(bs)]
                nat_fut = ex.submit(_nat_probe)
                nat_lat = nat_fut.result()
                for f in bg_futs:
                    f.result()

        health = _get_json(f"{base}/health")
        if bs == 1:
            ref_outputs = {k: v["text"] for k, v in outputs.items()}
            exact_matches = len(outputs)
            letter_matches = len(outputs)
        else:
            exact_matches = sum(1 for k, v in outputs.items() if v["text"] == ref_outputs.get(k))
            letter_matches = sum(1 for k, v in outputs.items() if v["first_char"] == ref_outputs.get(k, "")[:1].upper())

        cpm = round((len(DEV_NON_HELDOUT_PROMPTS) / max(1e-6, wall)) * 60.0, 2)
        results_by_bs[f"batch_{bs}"] = {
            "batch_size": bs,
            "n_prompts": len(DEV_NON_HELDOUT_PROMPTS),
            "wall_sec": wall,
            "effective_completions_per_min": cpm,
            "exact_text_match_vs_b1": f"{exact_matches}/{len(outputs)}",
            "first_letter_match_vs_b1": f"{letter_matches}/{len(outputs)}",
            "natural_priority_latency_sec": nat_lat,
            "vram_allocated_mb": health.get("vram_allocated_mb"),
            "vram_reserved_mb": health.get("vram_reserved_mb"),
            "microbatch_stats": health.get("microbatch"),
            "outputs": outputs,
        }

    b1_cpm = results_by_bs["batch_1"]["effective_completions_per_min"]
    best_bs = max(results_by_bs.values(), key=lambda x: x["effective_completions_per_min"])
    return {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_url": base,
        "results": results_by_bs,
        "speedup_best_vs_b1": round(best_bs["effective_completions_per_min"] / max(1e-6, b1_cpm), 2),
        "recommended_batch_size": best_bs["batch_size"] if best_bs["first_letter_match_vs_b1"] == f"{len(DEV_NON_HELDOUT_PROMPTS)}/{len(DEV_NON_HELDOUT_PROMPTS)}" else 1,
    }


if __name__ == "__main__":
    out = run_benchmark(
        os.environ.get("R14_BATCH_BASE_URL", "http://127.0.0.1:8001"),
        os.environ.get("LLM_API_KEY", "r14-local-colab-token"),
        (1, 2, 4),
    )
    out_p = Path(os.environ.get("R14_BENCH_OUT", "bench_microbatch_results.json"))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {m: v[m] for m in ("wall_sec", "effective_completions_per_min", "exact_text_match_vs_b1", "first_letter_match_vs_b1", "natural_priority_latency_sec", "vram_reserved_mb")} for k, v in out["results"].items()}, ensure_ascii=False, indent=2))
