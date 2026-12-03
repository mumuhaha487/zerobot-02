"""Small CUDA Driver API binding for the R2 kernels; no CUDA Python runtime."""
import ctypes as c
import os
from pathlib import Path

import numpy as np

U, Z, P, F, D = c.c_uint32, c.c_size_t, c.c_void_p, c.c_float, c.c_uint64


class Driver:
    def __init__(self):
        self.lib = c.WinDLL("nvcuda.dll") if os.name == "nt" else c.CDLL("libcuda.so.1")
        sigs = {
            "cuInit":[U], "cuDeviceGet":[P,U], "cuDriverGetVersion":[P],
            "cuDeviceGetName":[P,c.c_int,U], "cuCtxCreate_v2":[P,U,U],
            "cuCtxDestroy_v2":[P], "cuCtxSynchronize":[], "cuModuleLoadData":[P,P],
            "cuModuleGetFunction":[P,P,c.c_char_p], "cuMemGetInfo_v2":[P,P],
            "cuMemAlloc_v2":[P,Z], "cuMemFree_v2":[D],
            "cuMemcpyHtoD_v2":[D,P,Z], "cuMemcpyDtoH_v2":[P,D,Z],
            "cuLaunchKernel":[P,U,U,U,U,U,U,U,P,P,P], "cuEventCreate":[P,U],
            "cuEventRecord":[P,P], "cuEventSynchronize":[P], "cuEventElapsedTime":[P,P,P],
            "cuEventDestroy_v2":[P], "cuGetErrorString":[c.c_int,P],
        }
        for name, sig in sigs.items():
            f = getattr(self.lib, name)
            f.argtypes, f.restype = sig, c.c_int
        self.call("cuInit",0)
        dev, version, self.ctx, mod = U(), U(), P(), P()
        self.call("cuDeviceGet",c.byref(dev),0)
        self.call("cuDriverGetVersion",c.byref(version))
        name = c.create_string_buffer(256)
        self.call("cuDeviceGetName", name, 256, dev)
        self.name, self.version = name.value.decode(), version.value
        self.call("cuCtxCreate_v2",c.byref(self.ctx),0,dev)
        ptx = Path(__file__).with_name("a1_kernels.ptx").read_bytes()
        self.call("cuModuleLoadData",c.byref(mod),ptx)
        self.fns = {}
        for name in ("cells","events","gate","dense","materialize","split_events",
                     "split_gate","split_materialize","izh_cells"):
            fn = P()
            self.call("cuModuleGetFunction",c.byref(fn),mod,name.encode())
            self.fns[name] = fn
        self.start, self.end = P(), P()
        for event in (self.start,self.end):
            self.call("cuEventCreate",c.byref(event),0)

    def call(self, name, *args):
        code = getattr(self.lib,name)(*args)
        if code:
            s = c.c_char_p()
            self.lib.cuGetErrorString(code,c.byref(s))
            raise RuntimeError(f"{name} {code}: {s.value}")

    def launch(self, name, size, args):
        params = (P*len(args))(*(c.addressof(arg) for arg in args))
        fn = self.fns[name]
        fixed = (size+127)//128
        def run(grid=None):
            _ = args
            self.call("cuLaunchKernel",fn,fixed if grid is None else grid,1,1,
                      128,1,1,0,None,params,None)
        return run

    def event_time(self):
        self.call("cuEventSynchronize",self.end)
        ms = F()
        self.call("cuEventElapsedTime",c.byref(ms),self.start,self.end)
        return ms.value

    def memory(self):
        free, total = Z(), Z()
        self.call("cuMemGetInfo_v2",c.byref(free),c.byref(total))
        return {"free":free.value,"total":total.value}

    def close(self):
        for event in (self.start,self.end):
            self.call("cuEventDestroy_v2",event)
        self.call("cuCtxDestroy_v2",self.ctx)


def graph(n, degree, seed=731):
    rng = np.random.default_rng(seed)
    if n%16 == 0 and degree == 80:
        group = n//16
        dst = rng.integers(0,group,size=(n,degree),dtype=np.uint32)
        regions = np.arange(n,dtype=np.uint32)[:,None]//group
        dst[:,:60] += regions*group
        dst[:,60:72] += ((regions+1)%16)*group
        dst[:,72:] = rng.integers(0,n,size=(n,8),dtype=np.uint32)
        dst = dst.ravel()
    else:
        dst = rng.integers(0,n,size=n*degree,dtype=np.uint32)
    ptr = np.arange(n+1,dtype=np.uint32)*degree
    rptr = np.empty(n+1,np.uint32)
    rptr[0] = 0
    np.cumsum(np.bincount(dst,minlength=n),out=rptr[1:])
    rev = np.argsort(dst,kind="stable").astype(np.uint32)
    w = rng.uniform(.032,.068,len(dst)).astype(np.float32).reshape(n,degree)
    w[4::5] *= -1
    return dict(dst=dst,ptr=ptr,rptr=rptr,rev=rev,w=w.ravel())


def burst(t):
    return 198 <= t % 500 <= 202


def threshold(t, rate):
    return int((.25 if burst(t) else rate/1000)*2**32)


def dopamine(t):
    # A known signed step arrives only on the 200-tick boundary.
    return (1.,-.7,.35,-1.,.55)[(t//200-1)%5]


class Network:
    def __init__(self, dr, topology, mode, rate, steps, inspect=False, drive=None):
        self.dr, self.mode, self.rate = dr, mode, rate
        n = self.n = len(topology["ptr"])-1
        edges = self.edges = len(topology["dst"])
        self.degree = edges//n
        state = dict(topology)
        state.update({s:np.zeros(n,np.float32) for s in ("v","current","trace")})
        state.update(rate=np.full(n,rate,np.float32),scale=np.ones(n,np.float32))
        state.update({s:np.zeros(n,np.uint32) for s in ("sp","queue")})
        state.update({s:np.zeros(steps+1,np.uint32) for s in ("counts","incoming")})
        state["e"] = np.zeros((edges,2),np.uint32)
        split = mode.startswith("split_")
        if split:
            state["epost"] = np.zeros_like(state["e"])
            inv = np.empty(edges,np.uint32)
            inv[topology["rev"]] = np.arange(edges,dtype=np.uint32)
            state["inv"] = inv
        if drive is not None:
            state["v"] = np.random.default_rng(543).uniform(-72,-42,n).astype("f4")
            state["u"] = .2*state["v"]
        if inspect:
            state["out"] = np.zeros(edges,np.float32)
        self.meta = {k:(a.shape,a.dtype) for k,a in state.items()}
        self.mem_before = dr.memory()
        self.addrs = {}
        for k,a in state.items():
            addr = D()
            dr.call("cuMemAlloc_v2",c.byref(addr),a.nbytes)
            dr.call("cuMemcpyHtoD_v2",addr,a.ctypes.data,a.nbytes)
            self.addrs[k] = addr
        self.mem_after = dr.memory()
        self.array_bytes = sum(a.nbytes for a in state.values())
        def p(names):
            return [self.addrs[k] for k in names.split()]
        self.t, self.th, self.lo, self.hi, self.da = U(),U(),U(),U(),F()
        d, lazy = U(self.degree), U(mode != "dense")
        self.cells = dr.launch("cells",n,[U(n),self.t,self.th,F(rate),
            *p("v current trace rate scale sp queue counts rptr incoming")])
        if drive is not None:
            self.cells = dr.launch("izh_cells",n,[U(n),self.t,F(drive),F(rate),
                *p("v u current trace rate scale sp queue counts rptr incoming")])
        self.events = dr.launch("events",128*192,[self.t,d,lazy,
            *p("ptr dst rptr rev queue counts sp trace w current e")])
        self.all_e = dr.launch("dense",edges,[U(edges),d,*p("dst sp trace e")])
        self.gate = dr.launch("gate",edges,[self.lo,self.hi,d,self.t,lazy,self.da,*p("dst scale e w")])
        if split:
            self.events = dr.launch("split_events",128*640,[self.t,d,
                *p("ptr dst rptr rev queue counts trace w current e epost")])
            self.gate = dr.launch("split_gate",edges,[self.lo,self.hi,d,self.t,self.da,
                *p("dst scale e epost inv w")])
        if inspect:
            self.mat = dr.launch("materialize",edges,[U(edges),self.t,lazy,*p("e out")])
            if split:
                self.mat = dr.launch("split_materialize",edges,[U(edges),self.t,*p("e epost inv out")])

    def step(self,t):
        self.t.value = t
        self.th.value = threshold(t,self.rate)
        self.cells()
        self.events()
        if self.mode == "dense":
            self.all_e()
        if t >= 200 and (self.mode.endswith("shard") or t%200 == 0):
            if self.mode.endswith("shard"):
                b = t % 200
                lo, hi = self.edges*b//200, self.edges*(b+1)//200
            else:
                lo, hi = 0, self.edges
            if hi>lo:
                self.lo.value, self.hi.value, self.da.value = lo,hi,dopamine(t)
                self.gate((hi-lo+127)//128)

    def read(self,k):
        shape, dtype = self.meta[k]
        a = np.empty(shape,dtype)
        self.dr.call("cuMemcpyDtoH_v2",a.ctypes.data,self.addrs[k],a.nbytes)
        return a

    def write(self,k,a):
        assert (a.shape,a.dtype)==self.meta[k]
        self.dr.call("cuMemcpyHtoD_v2",self.addrs[k],a.ctypes.data,a.nbytes)

    def close(self):
        for addr in self.addrs.values():
            self.dr.call("cuMemFree_v2",addr)
