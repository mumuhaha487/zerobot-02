"""Seal the immutable inputs, measured data, GPU diagnostics, figures and report."""
import argparse
from pathlib import Path
from scoring import ROOT, LOCK, RESULTS, TASKS, get, put, sha, verify_lock

STORE=ROOT/"results_stage2"
DEST=STORE/"manifest.json"
SHARED=ROOT.parent/"r4_shared"
HW=ROOT.parent/"r4_2b4b_hw"


def contents():
    digest=verify_lock()
    verify=get(STORE/"verification.json")
    assert verify["passed"] and verify["benchmark_manifest_sha256"]==digest
    assert sha(RESULTS/"verification.json")==verify["stage1_verification_sha256"]
    assert sha(RESULTS/"summary.json")==verify["stage1_summary_sha256"]
    for rel,h in verify["all_experiment_files_sha256"].items():
        assert sha(STORE/rel)==h,rel
    for scale in ("2b","4b"):
        full=get(STORE/scale/"extras"/"full_gpu_replay.json")
        assert full["passed"] and sum(v["arm_endpoints_exact"] for v in full["tasks"].values())==1728
    assert get(STORE/"anchor135_gpu"/"verification.json")["passed"]
    for t in TASKS:
        for rel,h in get(RESULTS/f"{t}_complete.json")["sha256"].items():
            assert sha(RESULTS/rel)==h
    files={p.relative_to(ROOT).as_posix():sha(p) for p in STORE.rglob("*") if p.is_file() and p!=DEST}
    assert len([p for p in files if p.endswith(".svg")])>=2
    for p in [ROOT/"REPORT_R4B_SCALING.md",ROOT/"verify_results.py",*ROOT.glob("s2_*.py")]:
        files[p.relative_to(ROOT).as_posix()]=sha(p)
    old={"benchmark_locked/manifest.json":digest}
    for p in RESULTS.glob("*"):
        if p.is_file():
            old[p.relative_to(ROOT).as_posix()]=sha(p)
    shared=get(SHARED/"manifest.json")
    paths=[SHARED/f for f in ("manifest.json","BRIDGE.md","gguf_gpu_bridge.py","verify_bridge.py","r4_llama.cpp",
                              "r4_llama.dll","llama_cuda/llama.dll","llama_cuda/ggml-base.dll","llama_cuda/ggml-cuda.dll")]
    paths.append(HW/"REPORT_R4A_HW.md")
    for m in shared["models"].values():
        p=SHARED/m["path"]
        assert sha(p)==m["sha256"]
        paths.append(p)
    return dict(version="R4B-stage2-scaling-v1",benchmark_lock_sha256=digest,
                experiment_and_delivery_sha256=dict(sorted(files.items())),
                stage1_files_sha256=old,shared_and_hardware_inputs_from_research_root={
                    p.relative_to(ROOT.parent).as_posix():sha(p) for p in paths})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    data=contents()
    if args.verify or DEST.is_file():
        if data!=get(DEST):
            raise SystemExit("Release checksum mismatch")
    else:
        put(DEST,data)
    print("Verified delivery",len(data["experiment_and_delivery_sha256"]),"files; manifest SHA-256",sha(DEST))
