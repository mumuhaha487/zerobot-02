"""Run the locked experiment stages sequentially using a single four-thread CPU pool."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
STAGES = ["profile_b1", "b2", "routing", "prior", "reward_ablation", "summarize", "validate"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-stage", choices=STAGES, default=STAGES[0])
    parser.add_argument("--through", choices=STAGES, default=STAGES[-1])
    parser.add_argument("--print-spec", action="store_true", help="check the three-page contract using local Chrome/Edge")
    args = parser.parse_args()
    first, last = STAGES.index(args.from_stage), STAGES.index(args.through)
    if first > last:
        parser.error("--through must follow --from-stage")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
               MKL_NUM_THREADS="4", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               TOKENIZERS_PARALLELISM="false")
    (ROOT / "results").mkdir(exist_ok=True)
    todo = STAGES[first:last+1] + (["print_spec"] if args.print_spec else [])
    for stage in todo:
        start = time.perf_counter()
        print(f"Starting {stage}", flush=True)
        subprocess.run([sys.executable, "-B", str(ROOT / (stage + ".py"))], cwd=ROOT, env=env, check=True)
        print(f"Finished {stage}: {time.perf_counter()-start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
