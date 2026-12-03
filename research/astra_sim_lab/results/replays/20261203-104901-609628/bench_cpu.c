#include <stdint.h>
#include <math.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

/* The GPU kernels use the same evaluation order and no fused operations. */
API void step(uint32_t n, uint32_t degree, float *v, float *u, const float *drive,
              const float *a, const float *d, float *current, uint32_t *spike,
              float *trace, const uint32_t *ptr, const uint32_t *dst, float *w,
              float *elig, uint32_t plastic) {
    for (uint32_t i=0; i<n; i++) {
        float x=v[i], y=u[i], input=drive[i]+current[i];
        current[i]=0.0f;
        for (unsigned h=0; h<2; h++)
            x+=0.5f*((0.04f*x+5.0f)*x+140.0f-y+input);
        y+=a[i]*(0.2f*x-y);
        uint32_t s=x>=30.0f;
        v[i]=s?-65.0f:x;
        u[i]=s?y+d[i]:y;
        spike[i]=s;
        if (plastic) trace[i]=0.95f*trace[i]+(float)s;
    }
    for (uint32_t i=0; i<n; i++) if (spike[i]) {
        for (uint32_t e=ptr[i]; e<ptr[i+1]; e++) current[dst[e]]+=w[e];
    }
    if (!plastic) return;
    for (uint32_t i=0; i<n; i++) {
        float pre=trace[i], sp=(float)spike[i];
        for (uint32_t e=ptr[i]; e<ptr[i+1]; e++) {
            uint32_t j=dst[e];
            float change=(float)spike[j]*pre-sp*trace[j];
            float z=0.98f*elig[e]+0.002f*change;
            elig[e]=z;
            float ww=w[e]+0.02f*z;
            w[e]=i%5==4?fmaxf(-16.f,fminf(-0.0625f,ww)):fmaxf(0.0625f,fminf(4.f,ww));
        }
    }
    (void)degree;
}
