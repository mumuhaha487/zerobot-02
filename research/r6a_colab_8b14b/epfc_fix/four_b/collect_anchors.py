"""Replay the locked 4B prompt on three public content-free anchors, CPU only."""
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[2]
R5 = RESEARCH / "r5b_unified_organism"
SHARED = RESEARCH / "r4_shared"
LIB = SHARED / "llama_cuda"
STAGE = HERE / "cpu_runtime"
MODEL = SHARED / "models" / "Qwen_Qwen3-4B-Q4_K_M.gguf"
CAPTURE = R5 / "stage2_diagnostic/results/gpu/20261203T083849124335Z"
ARCHIVE_SHA = "4039bfb6942244036e631b0451928e70b02df43ea24b057bd00500ec44f63245"
PLACEHOLDERS = ("N/A", "...", "[omitted]")
sys.path.insert(0,str(R5))
import run_stage2_gpu as prompt


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure(check, why):
    if not check:
        raise ValueError(why)


def prepare():
    STAGE.mkdir(exist_ok=True)
    tmp = HERE/"tmp"
    tmp.mkdir(exist_ok=True)
    os.environ.update(TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp),
                      CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2")
    os.environ.pop("GGML_BACKEND_PATH",None)
    cpu = "ggml-cpu-haswell.dll" if C.windll.kernel32.IsProcessorFeaturePresent(40) else "ggml-cpu-x64.dll"
    dlls = ("llama.dll", "ggml.dll", "ggml-base.dll", "libomp140.x86_64.dll", cpu)
    for name in dlls:
        shutil.copyfile(LIB/name, STAGE/name)
    allowed = set(dlls) | {"cpu_anchor.dll"}
    ensure(not ({f.name for f in STAGE.iterdir()} - allowed), "unexpected file in CPU-only runtime")
    cc = shutil.which("g++")
    ensure(cc, "g++ required for the narrow independent CPU ABI")
    subprocess.run([cc, "-std=c++17", "-O2", "-shared", "-static", "-static-libgcc", "-static-libstdc++",
                    "-I", str(LIB/"include"), str(HERE/"cpu_anchor.cpp"),
                    *[str(STAGE/x) for x in ("llama.dll","ggml.dll","ggml-base.dll")],
                    "-Wl,--whole-archive", "-lwinpthread", "-Wl,--no-whole-archive",
                    "-o", str(STAGE/"cpu_anchor.dll")], cwd=tmp, check=True)
    return cpu, {d:sha(STAGE/d) for d in sorted(allowed)}


def mapped_modules():
    ps = C.WinDLL("psapi")
    proc = C.c_void_p(-1)
    modules = (C.c_void_p * 2048)()
    used = C.c_uint()
    ensure(ps.EnumProcessModules(proc, modules, C.sizeof(modules), C.byref(used)), "module listing failed")
    ensure(used.value < C.sizeof(modules), "module enumeration overflow")
    names = []
    for addr in modules[:used.value // C.sizeof(C.c_void_p)]:
        buf = C.create_unicode_buffer(4096)
        ensure(ps.GetModuleFileNameExW(proc, C.c_void_p(addr), buf, len(buf)), "module name unavailable")
        names.append(Path(buf.value).name.lower())
    banned = ("ggml-cuda", "nvcuda", "cudart", "cublas", "nvml", "ggml-vulkan",
              "vulkan-1", "ggml-opencl", "ggml-sycl", "ggml-rpc")
    ensure(not [n for n in names if n.startswith(banned)], "unexpected GPU module in CPU process")
    return sorted(n for n in names if n.startswith(("ggml", "llama", "libomp", "cpu_anchor")))


def getlib():
    dll = C.CDLL(str(STAGE/"cpu_anchor.dll"))
    I = C.c_int
    for key,out,args in [
        ("open",I,[C.c_char_p]*3),("cpu",C.c_char_p,[]),("nv",I,[]),
        ("tokenize",I,[C.c_char_p,I,C.POINTER(I),I]),("piece",I,[I,C.c_char_p,I]),
        ("reset",None,[]),("scores",I,[C.POINTER(I),I,C.POINTER(C.c_float)]),("close",None,[])]:
        fn = getattr(dll,"anchor_"+key)
        fn.restype,fn.argtypes = out,args
    return dll


class CpuOnly:
    ctx = 768

    def __init__(self, dll):
        self.dll = dll
        self.vocab_size = dll.anchor_nv()
        self.calls = []

    def tokenize(self, text):
        raw = text.encode("utf-8")
        a = (C.c_int*(len(raw)+8))()
        n = self.dll.anchor_tokenize(raw,len(raw),a,len(a))
        ensure(0 < n <= len(a), "tokenization failed")
        return list(a[:n])

    def detokenize(self, ids):
        ps = []
        for i in ids:
            buf = C.create_string_buffer(512)
            n = self.dll.anchor_piece(i,buf,len(buf))
            ensure(0 < n <= len(buf), "piece decoding failed")
            ps.append(buf.raw[:n])
        return b"".join(ps).decode("utf-8")

    def reset(self):
        self.dll.anchor_reset()

    def forward(self, tokens):
        z = (C.c_float*5)()
        ids = (C.c_int*len(tokens))(*tokens)
        ensure(self.dll.anchor_scores(ids,len(ids),z) == 0, "CPU forward failed")
        self.calls.append(list(tokens))
        return dict(zip(range(32,37),z,strict=True))


class Capture(prompt.FrozenBridge):
    def _read(self, question, n):
        self.last_question = question
        self.last_scores = super()._read(question, n)
        return self.last_scores


def main():
    stamp = CAPTURE/"capture.json"
    arch = CAPTURE/"4b/readings.jsonl"
    ensure(sha(stamp) == ARCHIVE_SHA, "R5B capture identity changed")
    old = json.loads(stamp.read_bytes())
    info = old["models"]["4b"]
    ensure(sha(arch) == info["files_sha256"]["readings.jsonl"] and sha(MODEL) == info["gguf_sha256"],
           "historical readings or GGUF differ")
    with arch.open(encoding="utf-8") as f:
        text_ids = {json.loads(line)["text_sha256"] for line in f}
    ensure(len(text_ids) == 1776 and not text_ids.intersection(
        hashlib.sha256(s.encode()).hexdigest() for s in PLACEHOLDERS), "anchor already in inventory")
    ensure(old["interfaces"]["4b"] == {"interface":"native-no-think","think_tokens":0}, "wrong interface")
    cpu, dll_hashes = prepare()
    with os.add_dll_directory(str(STAGE)):
        # Resolve the CPU plugin's OpenMP dependency via the isolated Windows DLL path.
        resident_cpu_plugin = C.CDLL(str(STAGE/cpu))
        dll = getlib()
        start = time.perf_counter()
        rc = dll.anchor_open(os.fsencode(MODEL), os.fsencode(STAGE/cpu), os.fsencode(HERE/"cpu_backend.log"))
        ensure(rc == 0, f"CPU init failed at {rc}; see cpu_backend.log")
        load_s = time.perf_counter()-start
        try:
            native = CpuOnly(dll)
            backend = dll.anchor_cpu().decode()
            ids = [native.tokenize(x) for x in prompt.LETTERS]
            ensure(ids == [[v] for v in info["candidate_token_ids"]] == [[i] for i in range(32,37)],
                   "candidate token IDs changed")
            sets, evidence = [], []
            for _ in range(2):
                bridge = Capture(lambda: native,prompt.Interface(**old["interfaces"]["4b"]))
                vals, trial = {}, {}
                for s in PLACEHOLDERS:
                    start = time.perf_counter()
                    bridge.encode(s)
                    ms = (time.perf_counter()-start)*1000
                    vals[s] = bridge.last_scores
                    trial[s] = dict(prompt=bridge.last_question,prompt_ids=native.calls[-1],wall_ms=ms)
                    ensure(all(map(math.isfinite,vals[s])), "invalid logits")
                sets.append(vals)
                evidence.append(trial)
            ensure(len(native.calls)==6 and sets[0]==sets[1] and
                   native.calls[:3]==native.calls[3:], "CPU replay failed")
            modules = mapped_modules()
        finally:
            dll.anchor_close()
    out = {"model": info["model"], "gguf_sha256": info["gguf_sha256"], "quantization":"Q4_K_M",
           "interface":old["interfaces"]["4b"], "labels_used":0, "anchors":sets[0],
           "origin":"Local llama.cpp CPU evidence; the 1776 raw observations remain historical GPU values",
           "backend_limit":"Same GGUF, letter IDs, native prompts and llama.dll; CPU kernels are not the "
                           "historical CUDA kernels. This is a mixed-backend calibration estimate.",
           "model_load_seconds":load_s, "first_pass_ms":sum(r["wall_ms"] for r in evidence[0].values()),
           "cpu_device":backend,"gpu_layers":0,"kqv_offload":False,"op_offload":False,
           "only_registered_devices":1,"registered_device_type":"CPU","threads":2,
           "context":768,"batch":512,"ubatch":128,"dtype_kv":"F16","flash_attention_requested":True,
           "historical_readings_sha256":info["files_sha256"]["readings.jsonl"],
           "r5b_capture_sha256":ARCHIVE_SHA,"r5b_question_source_sha256":sha(R5/"run_stage2_gpu.py"),
           "candidate_ids":info["candidate_token_ids"],"special_ids":prompt.MARKERS,
           "cpu_backend_dlls_sha256":dll_hashes,"cpu_source_sha256":sha(HERE/"cpu_anchor.cpp"),
           "cpu_modules_loaded":modules,"replay_bit_exact":True,"passes":evidence}
    (HERE/"anchors_4b.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("3 CPU anchors; exact replay; SHA-256",sha(HERE/"anchors_4b.json"),flush=True)
    print("Model load seconds",load_s,"first 3 calls ms",out["first_pass_ms"],flush=True)


if __name__ == "__main__":
    main()
