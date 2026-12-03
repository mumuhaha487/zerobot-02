"""Pin the Stage 1 experiment to one available logical CPU before numerical imports."""

import os
import sys


def limit_cpu():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        proc = kernel.GetCurrentProcess()
        word = ctypes.c_size_t
        get = kernel.GetProcessAffinityMask
        get.argtypes = [wintypes.HANDLE, ctypes.POINTER(word), ctypes.POINTER(word)]
        set_mask = kernel.SetProcessAffinityMask
        set_mask.argtypes = [wintypes.HANDLE, word]
        allowed, system = word(), word()
        if not get(proc, ctypes.byref(allowed), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        mask = allowed.value & -allowed.value
        if not set_mask(proc, mask):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"logical_cpu": mask.bit_length()-1, "numeric_threads": 1}
    cpus = os.sched_getaffinity(0)
    cpu = min(cpus)
    os.sched_setaffinity(0, [cpu])
    return {"logical_cpu": cpu, "numeric_threads": 1}


def check_imports():
    forbidden = {"torch", "cupy", "llama_cpp", "gguf_gpu_bridge", "tensorflow"}
    bad = forbidden & {name.split(".")[0] for name in sys.modules}
    if bad:
        raise RuntimeError(f"Stage 1 imported a forbidden backend: {sorted(bad)}")
