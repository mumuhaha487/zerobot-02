"""Record exact GGML CUDA buffer sizes in separate b6800 accounting processes."""
import ctypes as C
import os


class AllocationMeter:
    # ggml/src/ggml-backend-impl.h (b6800): first two buffer_type interface
    # entries are get_name and alloc_buffer. Only accounting subprocesses use
    # this forwarding allocator; timing trials use the untouched backend.
    class Interface(C.Structure):
        _fields_ = [("get_name", C.c_void_p), ("alloc_buffer", C.c_void_p)]

    def __init__(self, runtime):
        self.dll_dir = os.add_dll_directory(str(runtime))
        self.cuda = C.CDLL(str(runtime / "ggml-cuda.dll"))
        self.base = C.CDLL(str(runtime / "ggml-base.dll"))
        f = self.cuda.ggml_backend_cuda_buffer_type
        f.argtypes, f.restype = [C.c_int], C.POINTER(self.Interface)
        self.interface = f(0).contents
        p = C.CFUNCTYPE(C.c_void_p, C.c_void_p, C.c_size_t)
        self.old_addr = self.interface.alloc_buffer
        self.original = p(self.old_addr)
        size = self.base.ggml_backend_buffer_get_size
        size.argtypes, size.restype = [C.c_void_p], C.c_size_t
        self.rows = []

        def allocate(t, requested):
            result = self.original(t, requested)
            self.rows.append({"requested": requested, "reported": size(result) if result else None})
            return result

        self.callback = p(allocate)

    def __enter__(self):
        self.interface.alloc_buffer = C.cast(self.callback, C.c_void_p).value
        return self

    def __exit__(self, *args):
        self.interface.alloc_buffer = self.old_addr
        self.dll_dir.close()
