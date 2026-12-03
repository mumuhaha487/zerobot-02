"""Dense float64 oracle and exhaustive small-network, tick-by-tick GPU comparisons."""
import math
import numpy as np
from a1_device import Network, graph


def mix_int(x):
    x = (x^(x>>16))*0x7feb352d & 0xffffffff
    x = (x^(x>>15))*0x846ca68b & 0xffffffff
    return x^(x>>16)


def oracle(g, steps, rate, shard):
    n = len(g["ptr"])-1
    dest = g["dst"]
    E = len(dest)
    d = E//n
    src = np.repeat(np.arange(n),d)
    inh = src%5==4
    w = g["w"].astype("f8")
    z = np.zeros(n)
    v,cur,tr,fr = z.copy(),z.copy(),z.copy(),np.full(n,float(rate))
    e = np.zeros(E)
    ew, ww = np.empty((steps,E)), np.empty((steps,E))
    all_sp = np.empty((steps,n),np.uint8)
    for t in range(1,steps+1):
        h = mix_int(t+73129)
        threshold = int((.25 if 198 <= t%500 <= 202 else rate/1000)*2**32)
        drive = np.array([mix_int(i ^ h)<threshold for i in range(n)])
        v = .96*v + np.clip(.0005*cur,-.005,.005) + 1.25*drive
        sp = v>=1.
        v[sp] = 0.
        tr = math.exp(-1/20)*tr + sp
        fr = math.exp(-1/1000)*fr + (1000*(-math.expm1(-1/1000)))*sp
        if t%200==0:
            scale = 1+np.clip(.0001*(rate-fr),-.003,.003)
        active = sp[src]
        cur.fill(0.)
        np.add.at(cur,dest[active],w[active])
        e = math.exp(-1/2000)*e + .002*(tr[src]*sp[dest]-tr[dest]*sp[src])
        if t>=200 and (shard or t%200==0):
            k = slice((t%200)*E//200,((t%200)+1)*E//200) if shard else slice(None)
            da = (1.,-.7,.35,-1.,.55)[(t//200-1)%5]
            s = scale[dest[k]]
            new = w[k]*np.where(inh[k],2-s,s)+.015*da*e[k]
            w[k] = np.where(inh[k],np.clip(new,-.4,-.005),np.clip(new,.005,.4))
        ew[t-1],ww[t-1],all_sp[t-1] = e,w,sp
    return ew,ww,all_sp


def error(a,b):
    x = a.astype(np.float64)-b
    return dict(max_abs=float(np.max(abs(x))),rms=float(np.sqrt(np.mean(x*x))))


def impulse(dr):
    g = dict(ptr=np.arange(3,dtype="u4"),dst=np.array([1,0],"u4"),
             rptr=np.arange(3,dtype="u4"),rev=np.array([1,0],"u4"),w=np.full(2,.05,"f4"))
    net = Network(dr,g,"batch",5,4001,True)
    try:
        net.write("sp",np.array([1,0],"u4"))
        net.write("trace",np.array([1,.5],"f4"))
        counts = np.zeros(4002,"u4")
        counts[1]=1
        net.write("counts",counts)
        net.t.value=1
        net.events()
        net.mat()
        e0 = float(net.read("out")[0])
        for t in range(2,4002):
            net.t.value, net.th.value = t,0
            net.cells()
            net.events()
        net.mat()
        e4 = float(net.read("out")[0])
        ratio, target = e4/e0, math.exp(-2)
        assert net.read("counts").sum() == 1
        return dict(e0=e0,e4s=e4,ratio=ratio,expected=target,relative_error=abs(ratio/target-1))
    finally:
        net.close()


def validate(dr,out):
    n,degree,rate,steps = 40,8,24,1600
    g = graph(n,degree,4021)
    arrays = {}
    metrics = dict(n=n,degree=degree,steps=steps,rate=rate,oracle="dense float64")
    for m in ("batch","shard"):
        er,wr,sr = oracle(g,steps,rate,m=="shard")
        arrays[f"{m}_oracle_e"],arrays[f"{m}_oracle_w"] = er,wr
    arrays["oracle_spikes"] = sr
    modes = ("dense","batch","shard","split_batch","split_shard")
    for m in modes:
        key = "shard" if m.endswith("shard") else "batch"
        e = np.empty((steps,n*degree),"f4")
        w = np.empty_like(e)
        s = np.empty((steps,n),"u1")
        net = Network(dr,g,m,rate,steps,True)
        try:
            for t in range(1,steps+1):
                net.step(t)
                net.mat()
                e[t-1],w[t-1],s[t-1] = net.read("out"),net.read("w"),net.read("sp")
        finally:
            net.close()
        metrics[m] = dict(e=error(e,arrays[f"{key}_oracle_e"]),
                          w=error(w,arrays[f"{key}_oracle_w"]),spike_mismatches=int((s!=sr).sum()))
        arrays[f"{m}_gpu_e"],arrays[f"{m}_gpu_w"] = e,w
    metrics["shard_vs_batch_gpu_weights"] = error(arrays["shard_gpu_w"],arrays["batch_gpu_w"])
    metrics["shard_vs_batch_gpu_weights_tick_1600"] = error(arrays["shard_gpu_w"][-1],arrays["batch_gpu_w"][-1])
    metrics["batch_vs_dense_gpu_weights"] = error(arrays["batch_gpu_w"],arrays["dense_gpu_w"])
    metrics["batch_vs_dense_gpu_eligibility"] = error(arrays["batch_gpu_e"],arrays["dense_gpu_e"])
    metrics["split_vs_standard_shard_gpu_weights"] = error(arrays["shard_gpu_w"],arrays["split_shard_gpu_w"])
    metrics["impulse"] = impulse(dr)
    metrics["pass"] = bool(metrics["impulse"]["relative_error"] <= .01 and all(
        metrics[m]["e"]["max_abs"]<1e-5 and metrics[m]["w"]["max_abs"]<1e-6 and
        metrics[m]["spike_mismatches"]==0 for m in modes))
    np.savez_compressed(out/"a1_small.npz",**arrays)
    return metrics
