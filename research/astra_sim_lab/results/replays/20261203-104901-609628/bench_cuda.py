"""Small CUDA Driver API wrapper. Only the NVIDIA driver is required."""
import ctypes as c
import os


U, Z, P, F = c.c_uint32, c.c_size_t, c.c_void_p, c.c_float
D = c.c_uint64


class Driver:
    def __init__(self, ptx):
        self.lib = c.WinDLL("nvcuda.dll") if os.name == "nt" else c.CDLL("libcuda.so.1")
        signatures = {
            "cuInit":[U], "cuDeviceGet":[P, U], "cuDriverGetVersion":[P],
            "cuCtxCreate_v2":[P, U, U], "cuCtxDestroy_v2":[P], "cuCtxSynchronize":[],
            "cuModuleLoadData":[P,P], "cuModuleGetFunction":[P,P,c.c_char_p],
            "cuMemGetInfo_v2":[P,P], "cuMemAlloc_v2":[P,Z], "cuMemFree_v2":[D],
            "cuMemcpyHtoD_v2":[D,P,Z], "cuMemcpyDtoH_v2":[P,D,Z],
            "cuLaunchKernel":[P,U,U,U,U,U,U,U,P,P,P],
            "cuEventCreate":[P,U], "cuEventRecord":[P,P], "cuEventSynchronize":[P],
            "cuEventElapsedTime":[P,P,P], "cuEventDestroy_v2":[P],
            "cuGetErrorString":[c.c_int,P],
        }
        for name, args in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = args, c.c_int
        self.call("cuInit",0)
        dev, self.ctx, self.mod, ver = U(),P(),P(),U()
        self.call("cuDeviceGet",c.byref(dev),0)
        self.call("cuDriverGetVersion",c.byref(ver))
        self.version = ver.value
        self.call("cuCtxCreate_v2",c.byref(self.ctx),0,dev)
        self.call("cuModuleLoadData",c.byref(self.mod),c.cast(c.c_char_p(ptx),P))
        self.functions = {}
        for name in ("neuron","scatter","learn"):
            fn = P()
            self.call("cuModuleGetFunction",c.byref(fn),self.mod,name.encode())
            self.functions[name] = fn
        self.events = []
        for _ in range(2):
            event = P()
            self.call("cuEventCreate",c.byref(event),0)
            self.events.append(event)

    def check(self, code, name):
        if code:
            msg = c.c_char_p()
            self.lib.cuGetErrorString(code,c.byref(msg))
            raise RuntimeError(f"{name}: {code} {msg.value}")

    def call(self, name, *args):
        self.check(getattr(self.lib,name)(*args),name)

    def memory(self):
        free, total = Z(),Z()
        self.call("cuMemGetInfo_v2",c.byref(free),c.byref(total))
        return {"free":free.value,"total":total.value}

    def prepare(self, name, size, args):
        params = (P * len(args))(*(c.addressof(x) for x in args))
        launch = self.lib.cuLaunchKernel
        fn, grid, block = self.functions[name], (size+127)//128, 128
        def run():
            # Keep scalar argument storage alive for the kernel parameter array.
            _ = args
            self.check(launch(fn,grid,1,1,block,1,1,0,None,params,None),name)
        return run

    def record(self, i):
        self.call("cuEventRecord",self.events[i],None)

    def event_ms(self):
        self.call("cuEventSynchronize",self.events[1])
        ms = F()
        self.call("cuEventElapsedTime",c.byref(ms),*self.events)
        return ms.value

    def close(self):
        for e in self.events:
            self.call("cuEventDestroy_v2",e)
        self.call("cuCtxDestroy_v2",self.ctx)


class DeviceNetwork:
    def __init__(self, driver, state, degree, plastic):
        self.dr, self.ptrs = driver, {}
        self.memory_before = driver.memory()
        for key, arr in state.items():
            addr = D()
            if arr.nbytes:
                driver.call("cuMemAlloc_v2",c.byref(addr),arr.nbytes)
                driver.call("cuMemcpyHtoD_v2",addr,arr.ctypes.data,arr.nbytes)
            self.ptrs[key] = addr
        self.sync()
        self.memory_after = driver.memory()
        n = state["v"].size
        def pp(keys):
            return [self.ptrs[k] for k in keys.split()]
        self.steps = [
            driver.prepare("neuron",n,[U(n),*pp("v u drive a d current spike trace"),U(plastic)]),
            driver.prepare("scatter",n,[U(n),*pp("spike ptr dst w current")]),
        ]
        if plastic:
            self.steps.append(driver.prepare("learn",n*degree,[U(n*degree),U(degree),
                                *pp("dst w elig trace spike")]))

    def step(self):
        for tick in self.steps:
            tick()

    def sync(self):
        self.dr.call("cuCtxSynchronize")

    def read(self, key, out):
        self.dr.call("cuMemcpyDtoH_v2",out.ctypes.data,self.ptrs[key],out.nbytes)

    def close(self):
        self.sync()
        for addr in self.ptrs.values():
            if addr.value:
                self.dr.call("cuMemFree_v2",addr)
