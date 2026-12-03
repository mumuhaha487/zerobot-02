"""Build an unquantized copy of the locked anchor; GPU is only used by explicit 'run'."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from scoring import LOCK, MODEL, RESULTS, ROOT, TASKS, get, np, put, score, sha, verify_lock

OUT = ROOT/"results_stage2"/"anchor135_gpu"
CONV = OUT/"conversion"
TOOL = CONV/"llama.cpp"
VENDOR = CONV/"vendor"
GGUF = CONV/"SmolLM2-135M-F32.gguf"
PIN = "0398752dd450dfabdd1b9e289f6364c2600f6ab5"


def get_converter():
    """Pin every compiler input to the blob in the runtime's official git tree."""
    import requests
    base = "https://api.github.com/repos/ggml-org/llama.cpp"
    res = requests.get(f"{base}/git/trees/{PIN}", params={"recursive":"1"}, timeout=45)
    res.raise_for_status()
    tree = res.json()
    assert not tree["truncated"] and tree["sha"]==PIN
    records = {}
    for item in tree["tree"]:
        name=item["path"]
        if name not in ("convert_hf_to_gguf.py","LICENSE") and not re.fullmatch(r"gguf-py/gguf/[^/]+\.py",name):
            continue
        p=TOOL/name
        def git_sha(data):
            return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
        if not p.is_file() or git_sha(p.read_bytes()) != item["sha"]:
            u=f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{PIN}/{name}"
            resp=requests.get(u,timeout=40)
            resp.raise_for_status()
            assert git_sha(resp.content)==item["sha"]
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(resp.content)
        records[name]={"git_blob":item["sha"],"sha256":sha(p)}
    assert "convert_hf_to_gguf.py" in records and len(records)>10
    return records


def _python_path():
    sys.path[:0]=[str(TOOL/"gguf-py"),str(VENDOR)]


def audit_weights():
    _python_path()
    import torch
    from safetensors import safe_open
    from gguf import GGUFReader
    torch.set_num_threads(2)
    reader=GGUFReader(str(GGUF))
    tensors={v.name:v for v in reader.tensors}
    mapping={"input_layernorm":"attn_norm","post_attention_layernorm":"ffn_norm",
             "self_attn.q_proj":"attn_q","self_attn.k_proj":"attn_k",
             "self_attn.v_proj":"attn_v","self_attn.o_proj":"attn_output",
             "mlp.down_proj":"ffn_down","mlp.gate_proj":"ffn_gate","mlp.up_proj":"ffn_up"}
    matched=[]
    with safe_open(str(MODEL/"model.safetensors"),framework="pt",device="cpu") as f:
        for name in f.keys():
            a=f.get_tensor(name).float().numpy()
            if name=="model.embed_tokens.weight":
                key="token_embd.weight"
            elif name=="model.norm.weight":
                key="output_norm.weight"
            else:
                m=re.fullmatch(r"model\.layers\.(\d+)\.(.*)\.weight",name)
                key=f"blk.{m[1]}.{mapping[m[2]]}.weight"
                if mapping[m[2]] in ("attn_q","attn_k"):
                    n=9 if mapping[m[2]]=="attn_q" else 3
                    a=a.reshape(n,2,a.shape[0]//n//2,*a.shape[1:]).swapaxes(1,2).reshape(a.shape)
            b=tensors[key]
            assert b.tensor_type.name=="F32" and np.array_equal(a,b.data),(name,key,b.shape,a.shape)
            matched.append(key)
    assert set(matched)==set(tensors) and len(matched)==272
    return dict(exactly_equal=len(matched),tensor_count=len(tensors),all_tensor_types="F32",
                original_dtype="BF16",tied_output="token_embd.weight",qk_layout="Llama head rotary permutation")


def prepare():
    verify_lock()
    CONV.mkdir(parents=True,exist_ok=True)
    original={p.name:sha(p) for p in MODEL.iterdir() if p.is_file()}
    assert original==get(LOCK/"manifest.json")["anchor_model_files"]
    records=get_converter()
    env=dict(os.environ, PYTHONPATH=str(VENDOR), PYTHONDONTWRITEBYTECODE="1",
             OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",CUDA_VISIBLE_DEVICES="",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HOME=str(CONV/"hf"),
             HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false")
    cli=[sys.executable,"-B",str(TOOL/"convert_hf_to_gguf.py"),str(MODEL),
         "--outfile",str(GGUF),"--outtype","f32","--model-name","SmolLM2-135M"]
    with (CONV/"conversion.log").open("wb") as log:
        subprocess.run(cli,env=env,cwd=CONV,stdout=log,stderr=subprocess.STDOUT,check=True)
    checks=audit_weights()
    result=dict(source=original, weight_check=checks,gguf_sha256=sha(GGUF),gguf_bytes=GGUF.stat().st_size,
                converter_commit=PIN,converter_files=records,command=cli,
                local_converter_dependencies={p.name.split(".dist-info")[0]:sha(p/"METADATA")
                    for p in VENDOR.glob("*.dist-info") if (p/"METADATA").exists()})
    put(CONV/"manifest.json",result)
    print("CPU packaging verified",checks,"GGUF",result["gguf_sha256"],flush=True)


class OriginalTokenizer:
    """Use the locked HF tokenizer on every GPU input/output, independent of the GGUF vocabulary adapter."""
    def __init__(self,bridge):
        self.raw=bridge
        from tokenizers import Tokenizer
        self.tok=Tokenizer.from_file(str(MODEL/"tokenizer.json"))

    def __getattr__(self,k):
        return getattr(self.raw,k)

    def tokenize(self,text):
        return self.tok.encode(text,add_special_tokens=False).ids

    def detokenize(self,ids):
        return self.tok.decode(list(ids),skip_special_tokens=False)


def public_strings():
    from protocol import Public,prompt
    strings={}
    for task in TASKS:
        for split in ("train","test"):
            for r in get(LOCK/f"{task}_{split}.json"):
                p=Public.take(r)
                for body in (False,True):
                    strings[prompt(p,body)]=None
    return sorted(strings)


def tokenizer_reference():
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer
    native=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,
                                         trust_remote_code=False,use_fast=True)
    supplied=Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    h=hashlib.sha256()
    strings=public_strings()
    for s in strings:
        ids=native.encode(s,add_special_tokens=False)
        assert ids==supplied.encode(s,add_special_tokens=False).ids
        h.update(hashlib.sha256(s.encode()).digest())
        h.update(np.asarray(ids,dtype="<i4").tobytes())
    rec=dict(lock=verify_lock(),reference="Stage1 AutoTokenizer.encode(add_special_tokens=False)",
             distinct_public_prompts=len(strings),all_external_token_ids_exact=True,
             sorted_prompt_and_token_ids_sha256=h.hexdigest(),tokenizer_sha256=sha(MODEL/"tokenizer.json"))
    put(CONV/"tokenizer_reference.json",rec)
    print("Stage 1 native tokenizer vs supplied GGUF input IDs:",len(strings),"exact")


def tokenizer_audit(b):
    ref=get(CONV/"tokenizer_reference.json")
    h=hashlib.sha256()
    strings=public_strings()
    mismatches=[]
    for s in strings:
        gg=b.raw.tokenize(s)
        original=b.tokenize(s)
        h.update(hashlib.sha256(s.encode()).digest())
        h.update(np.asarray(original,dtype="<i4").tobytes())
        if gg!=original:
            mismatches.append(hashlib.sha256(s.encode()).hexdigest())
    assert ref["sorted_prompt_and_token_ids_sha256"]==h.hexdigest()
    return dict(distinct_public_prompts=len(strings),gguf_vs_original_exact=len(strings)-len(mismatches),
                mismatch_prompt_hashes=mismatches,used="original locked tokenizer IDs and detokenizer in all arms",
                tokenizer_sha256=sha(MODEL/"tokenizer.json"),external_vs_stage1_all_exact=True,
                cpu_reference_sha256=sha(CONV/"tokenizer_reference.json"))


def run():
    from eval_adapter import _GGUFBackend
    from s2_rpc import RemoteBridge
    from run_eval import evaluate_backend,features
    from protocol import Head,predict,torch
    start=time.perf_counter()
    digest=verify_lock()
    pack=get(CONV/"manifest.json")
    assert pack["gguf_sha256"]==sha(GGUF) and pack["weight_check"]["exactly_equal"]==272
    assert all(sha(MODEL/k)==v for k,v in pack["source"].items())
    assert not (OUT/"timings.json").exists(), "Completed anchor exists; use its recorded hashes"
    marks={}
    t=time.perf_counter()
    with RemoteBridge(str(GGUF),ctx=256,batch=256,ubatch=256,kv="f16",
                      log_path=OUT/"gpu_primary.log") as raw:
        marks["load_seconds"]=time.perf_counter()-t
        assert "3070" in raw.device and raw.dim==576 and raw.vocab_size==49152
        b=OriginalTokenizer(raw)
        ta=tokenizer_audit(b)
        put(OUT/"tokenizer_audit.json",ta)
        backend=_GGUFBackend(b,[0],False)
        runtime=dict(device=raw.device,dim=raw.dim,model_sha256=pack["gguf_sha256"],dtype="F32 weights",
                     source_bf16=True,kv="f16",llama_cpp_commit=PIN,physical_batch=256,ctx=256,
                     bridge_sha256=sha(ROOT.parent/"r4_shared"/"gguf_gpu_bridge.py"),
                     shim_sha256=sha(ROOT.parent/"r4_shared"/"r4_llama.dll"),
                     rpc_sha256=sha(ROOT/"s2_rpc.py"),native_forward_sha256=sha(ROOT/"s2_gpu.py"),
                     runner_sha256=sha(Path(__file__)),tokenizer_sha256=ta["tokenizer_sha256"])
        t=time.perf_counter()
        evaluate_backend(backend,OUT,"SmolLM2-135M-F32-GGUF",runtime)
        marks["primary_seconds"]=time.perf_counter()-t
        panels={}
        t=time.perf_counter()
        for task in TASKS:
            rows=get(LOCK/f"{task}_test.json")
            cpu=get(RESULTS/f"{task}_test_trials.json")["rows"]
            gpu=get(OUT/f"{task}_test_trials.json")["rows"]
            assert [r["id"] for r in rows]==[r["id"] for r in cpu]==[r["id"] for r in gpu]
            xv,meta=features(backend,rows,"anchor replay")
            assert meta==[r["slots_and_generation"] for r in gpu]
            states={k:torch.load(base/f"{task}_heads.pt",map_location="cpu",weights_only=True)
                    for k,base in (("cpu",RESULTS),("gpu",OUT))}
            full=[]
            for i,r in enumerate(rows):
                full.append(dict(id=r["id"],block=r["block"],pair=r["pair"],reference_head_actions={}))
            report={}
            for arm,state in states["cpu"].items():
                def recover(st):
                    m=Head(torch.zeros((2,len(st["mu"]))))
                    m.load_state_dict(st)
                    return predict(m.eval(),*xv[arm])
                ref=[r["arms"][arm]["action"] for r in cpu]
                refit=[r["arms"][arm]["action"] for r in gpu]
                old,oldz=recover(state)
                same,z=recover(states["gpu"][arm])
                assert same==refit
                dz=max(abs(v-r["arms"][arm]["decision_logit"]) for v,r in zip(z,gpu))
                assert dz<=1e-5, (task,arm,dz)
                for dest,a,v in zip(full,old,oldz):
                    dest["reference_head_actions"][arm]={"action":a,"decision_logit":v}
                report[arm]=dict(stage1_cpu=score(rows,ref),gpu_refit=score(rows,refit),
                                 gpu_using_stage1_head=score(rows,old),
                                 refit_actions_matching=sum(a==b for a,b in zip(ref,refit)),
                                 old_head_actions_matching=sum(a==b for a,b in zip(old,ref)),
                                 replay_refit_matching=len(same),replay_max_logit_diff=dz,n=len(ref))
            put(OUT/f"{task}_reference_head_test.json", dict(lock=digest,rows=full))
            panels[task]=report
        marks["replay_and_reference_seconds"]=time.perf_counter()-t
    marks["warmup_tokenizer_checks_seconds"]=time.perf_counter()-start-sum(marks.values())
    marks["total_seconds"]=time.perf_counter()-start
    put(OUT/"comparison.json",dict(lock=digest,tasks=panels,method="locked CPU, same protocol GPU refit, and original CPU head applied on repeated GPU hidden states"))
    marks["physical_calls"]=dict(raw.calls)
    marks["max_segment"]=raw.longest
    put(OUT/"timings.json",marks)
    manifest={p.relative_to(OUT).as_posix():sha(p) for p in OUT.glob("*") if p.is_file() and p.name!="verification.json"}
    manifest["conversion/manifest.json"]=sha(CONV/"manifest.json")
    put(OUT/"verification.json",dict(passed=True,lock=digest,sha256=manifest,
                                      comparison_sha256=sha(OUT/"comparison.json"),runtime=runtime))
    print("135M GPU anchor verified",marks,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("prepare","tokenizer-check","run"))
    args=ap.parse_args()
    {"prepare":prepare,"tokenizer-check":tokenizer_reference,"run":run}[args.mode]()
