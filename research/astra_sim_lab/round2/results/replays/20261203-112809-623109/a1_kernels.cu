// CUDA kernels built into the adjacent PTX using a1_compile.py.
typedef unsigned int u32;
struct Eligibility { float e; u32 last; };

__device__ u32 mix32(u32 x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

__device__ float decayed(Eligibility x, u32 t) {
    return x.e * expf(-float(t - x.last) / 2000.f);
}

extern "C" __global__ void cells(u32 n, u32 t, u32 threshold, float target,
        float *v, float *current, float *trace, float *rate, float *scale,
        u32 *sp, u32 *queue, u32 *counts, const u32 *rptr, u32 *incoming) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    bool live = i < n;
    bool fired = false;
    if (live) {
        // Bounded recurrent current keeps the externally paced benchmark load matched.
        bool pulse = mix32(i ^ mix32(t + 73129u)) < threshold;
        float vi = .96f*v[i] + fminf(.005f,fmaxf(-.005f,.0005f*current[i])) + 1.25f*pulse;
        fired = vi >= 1.f;
        v[i] = fired ? 0.f : vi;
        current[i] = 0.f;
        sp[i] = fired;
        trace[i] = .951229424500714f*trace[i] + fired;
        rate[i] = .999000499833375f*rate[i] + .999500166625f*fired;
        if (t % 200 == 0)
            scale[i] = 1.f + fminf(.003f,fmaxf(-.003f,.0001f*(target-rate[i])));
    }
    u32 mask = __ballot_sync(0xffffffff, fired);
    if (mask) {
        u32 lane = threadIdx.x & 31, base = 0;
        if (!lane) base = atomicAdd(counts+t, __popc(mask));
        base = __shfl_sync(0xffffffff,base,0);
        u32 deg = fired ? rptr[i+1] - rptr[i] : 0;
        for (int d=16; d; d>>=1) deg += __shfl_down_sync(0xffffffff,deg,d);
        if (!lane) atomicAdd(incoming+t,deg);
        if (fired) queue[base + __popc(mask & ((1u << lane)-1u))] = i;
    }
}

// Each active row gets a warp. For simultaneous endpoints, only the forward owner writes.
extern "C" __global__ void events(u32 t, u32 degree, u32 lazy,
        const u32 *ptr, const u32 *dst, const u32 *rptr, const u32 *rev,
        const u32 *queue, const u32 *counts, const u32 *sp, const float *trace,
        const float *w, float *current, Eligibility *e) {
    u32 thread = blockIdx.x * blockDim.x + threadIdx.x, lane = thread & 31;
    u32 count = counts[t], stride = gridDim.x * blockDim.x / 32;
    for (u32 ix = thread >> 5; ix < count; ix += stride) {
        u32 i = queue[ix];
        for (u32 k = ptr[i]+lane, end=ptr[i+1]; k < end; k+=32) {
            u32 j = dst[k];
            atomicAdd(current+j, w[k]);
            if (lazy) {
                float d = (sp[j] ? trace[i] : 0.f) - trace[j];
                e[k] = {decayed(e[k],t) + .002f*d,t};
            }
        }
        if (lazy) for (u32 r = rptr[i]+lane, end=rptr[i+1]; r < end; r+=32) {
            u32 k = rev[r], j = k/degree;
            if (!sp[j]) e[k] = {decayed(e[k],t) + .002f*trace[j],t};
        }
    }
}

extern "C" __global__ void dense(u32 edges, u32 degree, const u32 *dst,
        const u32 *sp, const float *trace, Eligibility *e) {
    u32 k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < edges) {
        u32 i = k/degree, j = dst[k];
        float d = trace[i]*sp[j] - trace[j]*sp[i];
        e[k].e = .9995001249791693f*e[k].e + .002f*d;
    }
}

extern "C" __global__ void gate(u32 begin, u32 end, u32 degree, u32 t, u32 lazy,
        float da, const u32 *dst, const float *scale, const Eligibility *e, float *w) {
    u32 k = begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (k < end) {
        float ek = lazy ? decayed(e[k],t) : e[k].e;
        float s = scale[dst[k]], wk = w[k];
        bool inh = (k/degree)%5 == 4;
        float nw = wk*(inh ? (2.f-s) : s) + .015f*da*ek;
        w[k] = inh ? fminf(-.005f,fmaxf(-.4f,nw)) : fminf(.4f,fmaxf(.005f,nw));
    }
}

extern "C" __global__ void materialize(u32 edges, u32 t, u32 lazy,
        const Eligibility *e, float *out) {
    u32 k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < edges) out[k] = lazy ? decayed(e[k],t) : e[k].e;
}

// Linearity makes pre- and postsynaptic contributions independently decayable.
// Put the second component in reverse-CSR order to coalesce both write paths.
extern "C" __global__ void split_events(u32 t, u32 degree,
        const u32 *ptr, const u32 *dst, const u32 *rptr, const u32 *rev,
        const u32 *queue, const u32 *counts, const float *trace,
        const float *w, float *current, Eligibility *pre_e, Eligibility *post_e) {
    u32 thread = blockIdx.x * blockDim.x + threadIdx.x, lane = thread & 31;
    u32 count = counts[t], stride = gridDim.x * blockDim.x / 32;
    for (u32 ix=thread>>5; ix<count; ix+=stride) {
        u32 i = queue[ix];
        for (u32 k=ptr[i]+lane, end=ptr[i+1]; k<end; k+=32) {
            u32 j = dst[k];
            atomicAdd(current+j,w[k]);
            pre_e[k] = {decayed(pre_e[k],t) - .002f*trace[j],t};
        }
        for (u32 r=rptr[i]+lane, end=rptr[i+1]; r<end; r+=32)
            post_e[r] = {decayed(post_e[r],t) + .002f*trace[rev[r]/degree],t};
    }
}

extern "C" __global__ void split_gate(u32 begin, u32 end, u32 degree, u32 t,
        float da, const u32 *dst, const float *scale, const Eligibility *pre_e,
        const Eligibility *post_e, const u32 *inv, float *w) {
    u32 k = begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (k < end) {
        float ek = decayed(pre_e[k],t) + decayed(post_e[inv[k]],t);
        float s = scale[dst[k]], wk = w[k];
        bool inh = (k/degree)%5 == 4;
        float nw = wk*(inh ? (2.f-s) : s) + .015f*da*ek;
        w[k] = inh ? fminf(-.005f,fmaxf(-.4f,nw)) : fminf(.4f,fmaxf(.005f,nw));
    }
}

extern "C" __global__ void split_materialize(u32 edges, u32 t, const Eligibility *pre_e,
        const Eligibility *post_e, const u32 *inv, float *out) {
    u32 k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < edges) out[k] = decayed(pre_e[k],t) + decayed(post_e[inv[k]],t);
}

extern "C" __global__ void izh_cells(u32 n, u32 t, float base, float target, float *v,
        float *u, float *current, float *trace, float *rate, float *scale,
        u32 *sp, u32 *queue, u32 *counts, const u32 *rptr, u32 *incoming) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    bool fired = false;
    if (i<n) {
        float vi=v[i], ui=u[i];
        float drive = base*(.7f+.6f*(mix32(i+771u)*2.3283064365386963e-10f)) + current[i];
        if (198 <= t%500 && t%500 <= 202 && mix32(i^mix32(t+73129u)) < 1073741824u)
            drive += 160.f;
        current[i]=0.f;
        for (int half=0;half<2;half++) vi += .5f*((.04f*vi+5.f)*vi+140.f-ui+drive);
        bool inh = i%5==4;
        ui += (inh?.1f:.02f)*(.2f*vi-ui);
        fired = vi>=30.f;
        v[i]=fired?-65.f:vi;
        u[i]=ui+(fired?(inh?2.f:8.f):0.f);
        sp[i]=fired;
        trace[i] = .951229424500714f*trace[i] + fired;
        rate[i] = .999000499833375f*rate[i] + .999500166625f*fired;
        if (t%200==0) scale[i]=1.f+fminf(.003f,fmaxf(-.003f,.0001f*(target-rate[i])));
    }
    u32 mask = __ballot_sync(0xffffffff,fired);
    if (mask) {
        u32 lane=threadIdx.x&31, base_q=0;
        if (!lane) base_q=atomicAdd(counts+t,__popc(mask));
        base_q=__shfl_sync(0xffffffff,base_q,0);
        u32 deg = fired ? rptr[i+1]-rptr[i] : 0;
        for (int d=16; d; d>>=1) deg+=__shfl_down_sync(0xffffffff,deg,d);
        if (!lane) atomicAdd(incoming+t,deg);
        if (fired) queue[base_q + __popc(mask&((1u<<lane)-1u))]=i;
    }
}
