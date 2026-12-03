"""Optional: rebuild the shipped PTX with a local CUDA NVRTC library."""
import argparse
import ctypes as c
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def compile_ptx(library):
    library = Path(library).resolve()
    if os.name == "nt":
        dll_path = os.add_dll_directory(str(library.parent))
        builtins = c.WinDLL(str(next(library.parent.glob("nvrtc-builtins*.dll"))))
    lib = c.CDLL(str(library))
    source = (HERE / "a1_kernels.cu").read_bytes()
    p = c.c_void_p()
    def ok(code):
        if code:
            raise RuntimeError(f"NVRTC {code}")
    ok(lib.nvrtcCreateProgram(c.byref(p), source, b"a1_kernels.cu", 0, None, None))
    opts = [b"--gpu-architecture=compute_86", b"--std=c++14", b"--fmad=false"]
    rc = lib.nvrtcCompileProgram(p, len(opts), (c.c_char_p*len(opts))(*opts))
    size = c.c_size_t()
    ok(lib.nvrtcGetProgramLogSize(p, c.byref(size)))
    buf = c.create_string_buffer(size.value)
    ok(lib.nvrtcGetProgramLog(p, buf))
    if buf.value:
        print(buf.value.decode())
    ok(rc)
    ok(lib.nvrtcGetPTXSize(p, c.byref(size)))
    buf = c.create_string_buffer(size.value)
    ok(lib.nvrtcGetPTX(p, buf))
    (HERE / "a1_kernels.ptx").write_bytes(buf.value)
    ok(lib.nvrtcDestroyProgram(c.byref(p)))
    if os.name == "nt":
        dll_path.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("library", help="Path to nvrtc64*.dll or libnvrtc.so")
    compile_ptx(parser.parse_args().library)
