/* 1 ms Izhikevich network, with presynaptic CSR rows of fixed length. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define R 16
#define PER 20
#define N (R*PER)
#define K 32
#define NE (N*K)
#define NS 10
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static uint32_t draw(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return *s = x;
}
static float uniform(uint32_t *s) { return (draw(s) >> 8) * (1.0f/16777216.0f); }
static float clip(float x, float lo, float hi) { return fminf(hi, fmaxf(lo, x)); }
static int exc(int n) { return n % PER < 16; }
static uint64_t digest(uint64_t h, const void *p, size_t n) {
    const unsigned char *b = (const unsigned char*)p;
    while (n--) { h ^= *b++; h *= UINT64_C(1099511628211); }
    return h;
}

/* Output: region counts/ms, 100-ms summaries, initial state and input RNG checks. */
API int simulate(int seed, int ticks, int model, float bias, float gain,
                 float homeo, uint8_t *counts, float *summary, uint64_t *hashes) {
    if (ticks < 100 || ticks % 100 || model < 0 || model > 3) return 1;
    int regulated=(model==1 || model==2), intrinsic=(model==2), frozen=(model==3);
    int target[NE], inhead[N], next[NE], fired[N], nf;
    float v[N], u[N], offset[N], pe[N]={0}, pi[N]={0}, xe[N]={0}, xi[N]={0};
    float trace[N]={0}, rate[N]={0}, scale[N], tonic[N]={0}, w[NE], elig[NE]={0};
    uint32_t topo = 0xa76e73d9u ^ (uint32_t)seed, stim=0x434bdff1u ^ (uint32_t)seed;
    double sumE=0, sumI=0;
    int nE=0, nI=0, nEE=0, nIE=0;
    for (int i=0;i<N;i++) {
        v[i]=-65.0f+3.0f*uniform(&topo); u[i]=0.2f*v[i];
        offset[i]=2.0f*uniform(&topo)-1.0f; inhead[i]=-1;
    }
    for (int i=0;i<N;i++) {
        int used[N]={0}; used[i]=1;
        for (int j=0;j<K;j++) {
            int dst;
            do {
                int base=i/PER, area;
                if (j<12) area=base;
                else if (j<22) area=(base+(draw(&topo)&1u ? 1 : R-1))%R;
                else area=(int)(draw(&topo)%R);
                dst=area*PER+(int)(draw(&topo)%PER);
            } while (used[dst]);
            int e=i*K+j; used[dst]=1; target[e]=dst;
            next[e]=inhead[dst]; inhead[dst]=e;
            w[e]=exc(i) ? 1.1f+uniform(&topo) : 4.0f+4.0f*uniform(&topo);
            if (exc(dst)) { if(exc(i)) nEE++; else nIE++; }
        }
    }
    uint64_t h=UINT64_C(14695981039346656037);
    h=digest(h,target,sizeof(target)); h=digest(h,w,sizeof(w)); h=digest(h,v,sizeof(v));
    h=digest(h,u,sizeof(u)); hashes[0]=digest(h,offset,sizeof(offset));
    const float dx=expf(-1.0f/20), dr=expf(-1.0f/1000), dp=expf(-1.0f/5);
    const float de=expf(-10.0f/250), dm=expf(-1.0f/60);
    float mod=0;
    for(int t=0;t<ticks;t++) {
        nf=0;
        int phase=t%400, trial=t/400;
        mod*=dm;
        /* Reward sign alternates by trial. The cue ends at 25 ms; lag is 65 ms. */
        if (phase==90) mod+=(trial%2 ? -1.0f : 1.0f);
        for (int i=0;i<N;i++) {
            float r=uniform(&stim);
            float ex=bias+offset[i]+tonic[i]+4.0f*(r-0.5f)+(r<0.016f ? 16.0f : 0.0f);
            if (phase<25 && i/PER==(trial*7)%R) ex+=4.0f;
            xe[i]=dp*xe[i]+pe[i]; xi[i]=dp*xi[i]+pi[i]; pe[i]=pi[i]=0;
            sumE+=xe[i]; sumI+=xi[i];
            float a=exc(i) ? 0.02f : 0.1f, d=exc(i) ? 8.0f : 2.0f;
            float I=ex+xe[i]-xi[i], z=v[i], rec=u[i];
            for (int sub=0;sub<2 && z<30;sub++)
                z+=0.5f*((0.04f*z+5.0f)*z+140.0f-rec+I);
            u[i]=rec+a*(0.2f*z-rec); v[i]=z;
            trace[i]*=dx; rate[i]*=dr;
            if(z>=30) {
                v[i]=-65.0f; u[i]+=d; fired[nf++]=i;
                counts[t*R+i/PER]++;
                if(exc(i)) nE++; else nI++;
            }
        }
        for(int k=0;k<nf;k++) {
            int src=fired[k];
            for(int e=src*K;e<(src+1)*K;e++) {
                int dst=target[e];
                if (exc(src)) pe[dst]+=gain*w[e]; else pi[dst]+=w[e];
            }
        }
        for(int k=0;k<nf && !frozen;k++) {
            int src=fired[k];
            for(int e=src*K;e<(src+1)*K;e++) {
                int dst=target[e]; if (!exc(dst)) continue;
                if (exc(src)) {
                    float delta=-0.0189f*trace[dst];
                    if(regulated) elig[e]+=delta; else w[e]=clip(w[e]+delta,0.05f,4.0f);
                } else if (regulated) {
                    /* Vogels rule: expected pre + post update vanishes at 8 Hz. */
                    w[e]=clip(w[e]+0.035f*(trace[dst]-2*0.020f*8),0.3f,15);
                }
            }
            if(!exc(src)) continue;
            for(int e=inhead[src];e>=0;e=next[e]) {
                int pre=e/K;
                if(exc(pre)) {
                    float delta=0.018f*trace[pre];
                    if(regulated) elig[e]+=delta; else w[e]=clip(w[e]+delta,0.05f,4.0f);
                } else if(regulated) w[e]=clip(w[e]+0.035f*trace[pre],0.3f,15);
            }
        }
        for(int k=0;k<nf;k++) { trace[fired[k]]+=1; rate[fired[k]]+=1000*(1-dr); }
        if(regulated && (t+1)%10==0) {
            for(int pre=0;pre<N;pre++) if(exc(pre))
                for(int e=pre*K;e<(pre+1)*K;e++) if(exc(target[e])) {
                    w[e]=clip(w[e]+mod*elig[e]*0.20f,0.05f,4.0f); elig[e]*=de;
                }
        }
        if((t+1)%100==0) {
            double we=0,wi=0; int bound=0;
            for(int i=0;i<N;i++) {
                scale[i]=expf(homeo*clip((8.0f-rate[i])/8.0f,-3,1));
                if (intrinsic && exc(i))
                    tonic[i]=clip(tonic[i]+0.04f*clip((8.0f-rate[i])/8.0f,-3,1),-4,4);
            }
            for(int e=0;e<NE;e++) if(exc(target[e])) {
                if(exc(e/K)) {
                    if(regulated) w[e]=clip(w[e]*scale[target[e]],0.05f,4.0f);
                    we+=w[e]; bound+=(w[e]<0.051f || w[e]>3.999f);
                } else wi+=w[e];
            }
            float *s=summary+(t/100)*NS;
            s[0]=(float)nE; s[1]=(float)nI; s[2]=(float)(sumE/(100*N));
            s[3]=(float)(sumI/(100*N)); s[4]=(float)(we/nEE); s[5]=(float)(wi/nIE);
            s[6]=(float)bound/nEE; s[7]=rate[0]; s[8]=mod; s[9]=elig[0];
            nE=nI=0; sumE=sumI=0;
        }
    }
    hashes[1]=stim;
    return 0;
}
