"""Direct CUDA Driver ABI for the read-only R2 Izhikevich / dual-trace PTX."""

import ctypes as ct
import os
from pathlib import Path

import numpy as np

PTX = Path(__file__).resolve().parents[2] / "astra_sim_lab" / "round2" / "a1_kernels.ptx"
N, DEG = 100000, 80
DRIVE = {5: 3.8046875, 24: 8.75390625}
U, SIZE, PTR, F, DEV = ct.c_uint32, ct.c_size_t, ct.c_void_p, ct.c_float, ct.c_uint64
RECEIVERS = 64  # Four consecutive groups of 16. Only these cells receive M4 current.


def topology():
    rng = np.random.default_rng(731)
    group = N // 16
    dst = rng.integers(0, group, size=(N, DEG), dtype=np.uint32)
    region = np.arange(N, dtype=np.uint32)[:, None] // group
    dst[:, :60] += region * group
    dst[:, 60:72] += ((region + 1) % 16) * group
    dst[:, 72:] = rng.integers(0, N, size=(N, 8), dtype=np.uint32)
    dst = dst.ravel()
    ptr = np.arange(N + 1, dtype=np.uint32) * DEG
    rptr = np.zeros(N + 1, np.uint32)
    np.cumsum(np.bincount(dst, minlength=N), out=rptr[1:])
    rev = np.argsort(dst, kind="stable").astype(np.uint32)
    inv = np.empty_like(rev)
    inv[rev] = np.arange(N * DEG, dtype=np.uint32)
    w = rng.uniform(.032, .068, N * DEG).astype("f4").reshape(N, DEG)
    w[4::5] *= -1
    return dict(dst=dst, ptr=ptr, rptr=rptr, rev=rev, inv=inv, w=w.ravel())


class Body:
    def __init__(self, g, rate, steps):
        self.rate = rate
        self.lib = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
        api = {
            "cuInit": [U], "cuDeviceGet": [PTR, U], "cuDeviceGetName": [PTR, ct.c_int, U],
            "cuCtxCreate_v2": [PTR, U, U], "cuCtxDestroy_v2": [PTR],
            "cuModuleLoadData": [PTR, PTR], "cuModuleGetFunction": [PTR, PTR, ct.c_char_p],
            "cuMemAlloc_v2": [PTR, SIZE], "cuMemFree_v2": [DEV],
            "cuMemcpyHtoD_v2": [DEV, PTR, SIZE], "cuMemcpyDtoH_v2": [PTR, DEV, SIZE],
            "cuMemGetInfo_v2": [PTR, PTR],
            "cuLaunchKernel": [PTR,U,U,U,U,U,U,U,PTR,PTR,PTR], "cuEventCreate": [PTR,U],
            "cuEventRecord": [PTR,PTR], "cuEventSynchronize": [PTR],
            "cuEventElapsedTime": [PTR,PTR,PTR], "cuEventDestroy_v2": [PTR],
        }
        for name, sig in api.items():
            f = getattr(self.lib, name)
            f.argtypes, f.restype = sig, ct.c_int
        self.do("cuInit", 0)
        dev, self.ctx, self.mod = U(), PTR(), PTR()
        self.do("cuDeviceGet", ct.byref(dev), 0)
        name = ct.create_string_buffer(128)
        self.do("cuDeviceGetName", name, 128, dev)
        self.name = name.value.decode()
        self.do("cuCtxCreate_v2", ct.byref(self.ctx), 0, dev)
        self.do("cuModuleLoadData", ct.byref(self.mod), PTX.read_bytes())
        self.start, self.end = PTR(), PTR()
        for ev in (self.start, self.end):
            self.do("cuEventCreate", ct.byref(ev), 0)
        self.mem_before = self.memory()
        self.addrs, self.sizes, self.bytes = {}, {}, 0
        def alloc(k, a):
            addr = DEV()
            self.do("cuMemAlloc_v2", ct.byref(addr), a.nbytes)
            self.do("cuMemcpyHtoD_v2", addr, a.ctypes.data, a.nbytes)
            self.addrs[k] = addr
            self.sizes[k] = (a.size, a.dtype)
            self.bytes += a.nbytes
        for k, a in g.items():
            alloc(k, a)
        v = np.random.default_rng(543).uniform(-72, -42, N).astype("f4")
        for k, a in dict(v=v, u=.2*v, scale=np.ones(N,"f4"), rate=np.full(N,rate,"f4")).items():
            alloc(k, a)
        for k in ("current", "trace", "sp", "queue", "counts", "incoming", "e", "epost"):
            length = {"counts": steps+1, "incoming": steps+1, "e": N*DEG*2, "epost": N*DEG*2}.get(k, N)
            alloc(k, np.zeros(length, "f4" if k in ("current","trace") else "u4"))
        self.mem_after = self.memory()
        def p(keys):
            return [self.addrs[k] for k in keys.split()]
        self.t, self.lo, self.hi, self.da = U(), U(), U(), F()
        self.cells = self.kernel("izh_cells", [U(N),self.t,F(DRIVE[rate]),F(rate),
            *p("v u current trace rate scale sp queue counts rptr incoming")])
        self.events = self.kernel("split_events", [self.t,U(DEG),
            *p("ptr dst rptr rev queue counts trace w current e epost")])
        self.gate = self.kernel("split_gate", [self.lo,self.hi,U(DEG),self.t,self.da,
            *p("dst scale e epost inv w")])
        self.ms = F()

    def do(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f"{name}: CUDA Driver status {status}")

    def memory(self):
        free, total = SIZE(), SIZE()
        self.do("cuMemGetInfo_v2", ct.byref(free), ct.byref(total))
        return dict(free=free.value, total=total.value)

    def kernel(self, name, args):
        fn = PTR()
        self.do("cuModuleGetFunction", ct.byref(fn), self.mod, name.encode())
        packed = (PTR * len(args))(*(ct.addressof(v) for v in args))
        def launch(blocks):
            _ = args
            self.do("cuLaunchKernel", fn, blocks,1,1, 128,1,1, 0,None,packed,None)
        return launch

    def tick(self, t):
        self.t.value = t
        self.do("cuEventRecord", self.start, None)
        self.cells((N+127)//128)
        self.events(640)
        if t >= 200:
            shard = t % 200
            lo, hi = N*DEG*shard//200, N*DEG*(shard+1)//200
            self.lo.value, self.hi.value = lo, hi
            self.da.value = (1.,-.7,.35,-1.,.55)[(t//200-1)%5]
            self.gate((hi-lo+127)//128)
        self.do("cuEventRecord", self.end, None)
        self.do("cuEventSynchronize", self.end)
        self.do("cuEventElapsedTime", ct.byref(self.ms), self.start, self.end)
        return self.ms.value

    def read(self, k, size=None):
        length, dtype = self.sizes[k]
        a = np.empty(length if size is None else size, dtype=dtype)
        self.do("cuMemcpyDtoH_v2", a.ctypes.data, self.addrs[k], a.nbytes)
        return a

    def write_current(self, a):
        assert a.shape == (RECEIVERS,) and a.dtype == np.float32
        self.do("cuMemcpyHtoD_v2", self.addrs["current"], a.ctypes.data, a.nbytes)

    def close(self):
        # Destroying the trial's private context releases module, events and all allocations.
        self.do("cuCtxDestroy_v2", self.ctx)


def mix(x):
    x = np.asarray(x, dtype=np.uint32)
    x = (x ^ (x >> 16)) * np.uint32(0x7feb352d)
    x = (x ^ (x >> 15)) * np.uint32(0x846ca68b)
    return x ^ (x >> 16)


def predict_receivers(rate, t, v, u, current):
    """Independent next-cell oracle. Compare actual v/u against the zero-M4 twin."""
    i = np.arange(RECEIVERS, dtype="u4")
    drive = DRIVE[rate] * (.7 + .6*(mix(i+771).astype("f4") * np.float32(2**-32))) + current
    if 198 <= t % 500 <= 202:
        drive += (mix(i ^ mix(np.array([t+73129],dtype="u4"))) < 1073741824) * np.float32(160)
    v = v.copy()
    for _ in range(2):
        v += .5*((.04*v+5)*v+140-u+drive)
    inh = i % 5 == 4
    u = u + np.where(inh,np.float32(.1),np.float32(.02))*(.2*v-u)
    fired = v >= 30
    return np.stack((np.where(fired,np.float32(-65),v), u+np.where(fired,np.where(inh,2,8),0).astype("f4")))
