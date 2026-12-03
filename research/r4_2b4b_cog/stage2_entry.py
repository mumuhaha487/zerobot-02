"""Operator entry point. Requires an explicit GPU release; never called by Stage 1."""
import argparse


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model",choices=["2b","4b"])
    ap.add_argument("--gpu-released",action="store_true")
    ap.add_argument("--eos-id",type=int,action="append",required=True,
                    help="Actual end-of-generation ID from the pinned GGUF; repeat for additional IDs")
    ap.add_argument("--verify-prefix",action="store_true",
                    help="Check mixed embedding/token equivalence; not needed for the registered late-fusion arm")
    args=ap.parse_args()
    if not args.gpu_released:
        ap.error("Wait for explicit Stage 2 authorization and Track 4A GPU release")
    from scoring import LOCK, ROOT, RESULTS, get, put, sha, verify_lock
    from eval_adapter import GGUF_BRIDGE_PATH, load_gguf_backend
    from run_eval import evaluate_backend
    from compare_scale import t2_scale_delta
    from collections import Counter
    digest=verify_lock()
    target=ROOT/"results_stage2"/args.model
    with load_gguf_backend(stage2_authorized=True,model=args.model,eos_token_ids=args.eos_id,
                           verify_prefix=args.verify_prefix) as backend:
        bridge=backend.bridge
        # Shared shim requires CUDA0, but reports its product description.
        if not any(k in bridge.device.lower() for k in ("nvidia","cuda","geforce","quadro")):
            raise RuntimeError("Unexpected Track 4A device description: "+bridge.device)
        shared=GGUF_BRIDGE_PATH.parent
        runtime=dict(model_file=bridge.model_path.name,model_sha256=sha(bridge.model_path),
                     bridge_sha256=sha(GGUF_BRIDGE_PATH),shim_sha256=sha(shared/"r4_llama.dll"),
                     runtime_sha256={n:sha(shared/"llama_cuda"/n) for n in
                                     ("llama.dll","ggml-base.dll","ggml-cuda.dll")},
                     device=bridge.device,dim=bridge.dim,eos_ids=sorted(set(args.eos_id)),
                     context=bridge.ctx,kv="f16",prefix_gate=(
                         list(backend.prefix_gate) if backend.prefix_gate is not None else None))
        pairs={}
        for r in get(LOCK/"T2_test.json"):
            pairs.setdefault(r["pair"],[]).append(Counter(bridge.tokenize(r["text"])))
        put(target/"tokenizer_audit.json",dict(lock=digest,pairs=len(pairs),
            equal_token_id_multisets=sum(a==b for a,b in pairs.values())))
        evaluate_backend(backend,target,bridge.model_path.stem,runtime)
    previous=RESULTS if args.model=="2b" else ROOT/"results_stage2"/"2b"
    if (previous/"T2_test_trials.json").exists():
        put(target/"T2_vs_previous.json",t2_scale_delta(previous,target))


if __name__=="__main__":
    main()
