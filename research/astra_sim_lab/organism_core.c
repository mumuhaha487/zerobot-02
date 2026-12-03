/* One 200 ms window. Weights and dynamical state belong to the caller. */
#include <stdint.h>
#include <math.h>
#include <string.h>

#define N 48
#define K 7
#define G 8
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static inline float jitter(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return (float)(x >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

API void window(float *s, float *elig, const float *weight,
                const int32_t *target, const int32_t *incoming,
                const int32_t *offset, const float *bias, const float *drive,
                uint32_t *rng, int32_t *counts) {
    float *v = s, *u = s+N, *syn = s+2*N, *trace = s+3*N;
    const float edecay = 0.65924063f; /* exp(-200 / 480) */
    float event_factor = 0.6606155f; /* exp(-199 / 480) */
    int ids[N];
    uint32_t r = *rng;
    memset(counts, 0, 12*sizeof(*counts));
    for (int e=0; e<N*K; ++e) elig[e] *= edecay;
    for (int tick=0; tick<200; ++tick) {
        int nsp = 0;
        for (int i=0; i<N; ++i) {
            const int inhibitory = (i%G)>=6;
            float z = v[i], a = inhibitory ? 0.10f : 0.02f;
            float current = drive[i/G] + bias[i] + syn[i] + 2.8f*jitter(&r);
            /* Izhikevich's two half-steps, one 1 ms recovery update. */
            z += 0.5f*((0.04f*z+5.0f)*z+140.0f-u[i]+current);
            z += 0.5f*((0.04f*z+5.0f)*z+140.0f-u[i]+current);
            if (z>30.0f) z=30.0f;
            u[i] += a*(0.2f*z-u[i]);
            if (z>=30.0f) {
                z=-65.0f; u[i] += inhibitory ? 2.0f : 8.0f;
                ids[nsp++]=i; ++counts[(tick>=100)*6 + i/G];
            }
            v[i]=z;
            syn[i] *= 0.81873075f;
            trace[i] *= 0.95122942f;
        }
        /* Pair updates use strictly earlier spikes. Transmit after all cells
           advance, so reaction time cannot depend on neuron numbering. */
        for (int k=0; k<nsp; ++k) {
            int i=ids[k];
            int inhibitory=(i%G)>=6;
            for (int e=i*K;e<(i+1)*K;++e) {
                int j=target[e];
                syn[j] += inhibitory ? -weight[e] : weight[e];
                if (!inhibitory) elig[e] -= 1.04f*event_factor*trace[j];
            }
            for (int p=offset[i]; p<offset[i+1]; ++p) {
                int e=incoming[p];
                if ((e/K)%G<6) elig[e] += event_factor*trace[e/K];
            }
        }
        for (int k=0; k<nsp; ++k) trace[ids[k]] += 1.0f;
        event_factor *= 1.00208550f;
    }
    *rng = r;
}
