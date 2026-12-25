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

    p_9b = sub.add_parser("run-9b-batch", help="离线运行 9B Base 阳性可达性 + 开放连续切片")
    p_9b.add_argument("--model-dir", type=Path, required=True)
    p_9b.add_argument("--out-dir", type=Path, required=True)
    p_9b.add_argument("--device", type=str, default="cuda:0")
    p_9b.add_argument("--max-windows", type=int, default=12)
    p_9b.add_argument("--skip-positive", action="store_true", help="跳过已完成的阳性格式探针，仅补跑开放连续个体")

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
        from run_material_9b import run_9b_batch  # type: ignore
        run_9b_batch(args.model_dir, args.out_dir, device=args.device, max_windows=args.max_windows, skip_positive=args.skip_positive)


if __name__ == "__main__":
    main()
