"""Single-command CLI for island_material_space (pure text, Windows & Linux)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fixture_demo import run_fixture_suite  # type: ignore
from world import read_world_status_readonly  # type: ignore


def _default_home(prefix: str) -> Path:
    return Path.cwd() / f"{prefix}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"


def main() -> None:
    parser = argparse.ArgumentParser(description="持久有限材料空间命令行入口（无公开表达通道）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fix = sub.add_parser("fixture", help="在新建隔离库运行无模型确定性环境验证")
    p_fix.add_argument("--home", type=Path, default=None)

    p_stat = sub.add_parser("status", help="只读查看某隔离存档状态（不加载模型）")
    p_stat.add_argument("--home", type=Path, required=True)

    p_9b = sub.add_parser("run-9b-batch", help="离线运行 9B Base 阳性可达性 + 开放连续切片（新建目录，拒绝覆盖）")
    p_9b.add_argument("--model-dir", type=Path, required=True)
    p_9b.add_argument("--out-dir", type=Path, required=True)
    p_9b.add_argument("--device", type=str, default="cuda:0")
    p_9b.add_argument("--max-windows", type=int, default=12)
    p_9b.add_argument("--skip-positive", action="store_true", help="跳过已完成的阳性格式探针，仅补跑开放连续个体")

    p_res = sub.add_parser("resume-open", help="跨进程显式恢复既有 v2 正常边界开放个体（拒接旧版/错档/中断/停呼档）")
    p_res.add_argument("--home", type=Path, required=True)
    p_res.add_argument("--model-dir", type=Path, required=True)
    p_res.add_argument("--device", type=str, default="cuda:0")
    p_res.add_argument("--add-windows", type=int, default=1)
    p_res.add_argument("--run-counterfactuals", action="store_true", help="若已有首动作切点且尚未分叉，执行一次三支隔离对照")

    args = parser.parse_args()
    if args.cmd == "fixture":
        home = args.home or _default_home("material_fixture")
        res = run_fixture_suite(home)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if not res["all_checks_ok"]:
            sys.exit(1)
    elif args.cmd == "status":
        print(json.dumps(read_world_status_readonly(args.home), ensure_ascii=False, indent=2))
    elif args.cmd == "run-9b-batch":
        if int(args.max_windows) <= 0:
            parser.error("--max-windows 必须大于 0")
        from run_material_9b import run_9b_batch  # type: ignore
        run_9b_batch(args.model_dir, args.out_dir, device=args.device, max_windows=args.max_windows, skip_positive=args.skip_positive)
    elif args.cmd == "resume-open":
        if int(args.add_windows) <= 0:
            parser.error("--add-windows 必须大于 0")
        from run_material_9b import resume_open_9b_cli  # type: ignore
        res = resume_open_9b_cli(
            args.home,
            args.model_dir,
            device=args.device,
            add_windows=args.add_windows,
            run_counterfactuals=args.run_counterfactuals,
        )
        print(json.dumps(
            {
                "resumed_from_tick": res["resumed_from_tick"],
                "tick_end": res["tick_end"],
                "windows_run": res["windows_run"],
                "material_remaining_end": res["material_remaining_end"],
                "call_budget_remaining_end": res["call_budget_remaining_end"],
                "next_decode_seq_end": res["next_decode_seq_end"],
                "world_version_end": res["world_version_end"],
                "failure_halted_end": res["failure_halted_end"],
                "call_in_flight_end": res["call_in_flight_end"],
                "writeback_real_gpu_verified": res["writeback_real_gpu_verified"],
                "public_speech_note": res["public_speech_note"],
            },
            ensure_ascii=False,
            indent=2,
        ))


if __name__ == "__main__":
    main()
