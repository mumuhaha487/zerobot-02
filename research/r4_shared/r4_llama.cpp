#include "llama.h"
#include "gguf.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

// This narrow ABI insulates Python from llama.cpp's by-value parameter structs.
#define API extern "C" __declspec(dllexport)
static std::string err;
static void log_line(ggml_log_level level, const char *s, void *u) {
    if (level == GGML_LOG_LEVEL_DEBUG) return;
    FILE *f = u ? static_cast<FILE *>(u) : stderr;
    fputs(s, f); fflush(f);
}
struct Model {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    ggml_backend_dev_t devices[2] = {};
    const llama_vocab *vocab = nullptr;
    int dim = 0, nv = 0, pos = 0;
    ggml_type etype = GGML_TYPE_F32;
    size_t data = 0, stride = 0;
    FILE *file = nullptr, *log = nullptr;
    ~Model() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        if (file) fclose(file);
        llama_log_set(log_line, nullptr);
        if (log) fclose(log);
    }
};
static bool active = false, inited = false;
API const char *r4_error() { return err.c_str(); }
API Model *r4_open(const char *file, const char *libdir, const char *logfile,
                   int n_ctx, int n_batch, int n_ubatch, int q8) {
    err.clear();
    if (active) { err="one bridge at a time per process; use another process for parallel contexts"; return nullptr; }
    std::unique_ptr<Model> h(new Model());
    if (logfile && *logfile) {
        h->log = fopen(logfile,"wb");
        if (!h->log) { err="could not open backend log file"; return nullptr; }
    }
    llama_log_set(log_line, h->log);
    if (!inited) {
        ggml_backend_load_all_from_path(libdir);
        llama_backend_init();
        inited=true;
    }
    h->devices[0] = ggml_backend_dev_by_name("CUDA0");
    if (!h->devices[0] || !llama_supports_gpu_offload()) { err="CUDA0 missing; check runtime and CUDA dependencies"; return nullptr; }
    auto mp=llama_model_default_params();
    mp.devices=h->devices; mp.n_gpu_layers=99; mp.split_mode=LLAMA_SPLIT_MODE_NONE;
    h->model=llama_model_load_from_file(file,mp);
    if (!h->model) { err="model load failed; see backend log"; return nullptr; }
    h->dim=llama_model_n_embd(h->model);
    h->vocab=llama_model_get_vocab(h->model); h->nv=llama_vocab_n_tokens(h->vocab);
    auto cp=llama_context_default_params();
    cp.n_ctx=n_ctx; cp.n_batch=n_batch; cp.n_ubatch=n_ubatch; cp.n_seq_max=1;
    cp.n_threads=2; cp.n_threads_batch=2; cp.pooling_type=LLAMA_POOLING_TYPE_NONE;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_v=cp.type_k=q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    cp.offload_kqv=true; cp.embeddings=false;
    h->ctx=llama_init_from_model(h->model,cp);
    if (!h->ctx) { err="context allocation failed; see backend log"; return nullptr; }
    gguf_context *g=gguf_init_from_file(file,{true,nullptr});
    if (!g) { err="could not read GGUF tensor index"; return nullptr; }
    int64_t tid=gguf_find_tensor(g,"token_embd.weight");
    if (tid<0) { gguf_free(g); err="missing token_embd.weight"; return nullptr; }
    h->etype=gguf_get_tensor_type(g,tid);
    h->stride=ggml_row_size(h->etype,h->dim);
    h->data=gguf_get_data_offset(g)+gguf_get_tensor_offset(g,tid);
    const bool shape_ok=gguf_get_tensor_size(g,tid)==h->stride * size_t(h->nv);
    gguf_free(g);
    h->file=fopen(file,"rb");
    if (!shape_ok || !h->file) { err="token embedding matrix does not match [vocab,dim]"; return nullptr; }
    active=true; return h.release();
}
API void r4_close(Model *h) { delete h; active=false; }
API int r4_dim(Model *h) { return h->dim; }
API int r4_nv(Model *h) { return h->nv; }
API const char *r4_device(Model *h) { return ggml_backend_dev_description(h->devices[0]); }
API const char *r4_etype(Model *h) { return ggml_type_name(h->etype); }
API int r4_tokenize(Model *h,const char *s,int bytes,int special,int32_t *out,int cap) {
    return llama_tokenize(h->vocab,s,bytes,out,cap,special,false);
}
API int r4_piece(Model *h,int32_t token,char *s,int cap) {
    return llama_token_to_piece(h->vocab,token,s,cap,0,true);
}
API void r4_reset(Model *h) {
    llama_memory_clear(llama_get_memory(h->ctx),false); h->pos=0;
}
API int r4_rows(Model *h,const int32_t *tokens,int n,float *out) {
    const auto *tr=ggml_get_type_traits(h->etype);
    if (h->etype!=GGML_TYPE_F32 && !tr->to_float) { err="no native dequantizer for embedding type"; return -1; }
    std::vector<uint8_t> buf(h->stride);
    for(int i=0;i<n;++i){
        if(tokens[i]<0 || tokens[i]>=h->nv || _fseeki64(h->file,h->data+size_t(tokens[i])*h->stride,SEEK_SET)!=0 ||
            fread(buf.data(),1,h->stride,h->file)!=h->stride) { err="invalid row or short GGUF read"; return -1; }
        if(h->etype==GGML_TYPE_F32) memcpy(out,buf.data(),h->dim*sizeof(float));
        else tr->to_float(buf.data(),out,h->dim);
        out+=h->dim;
    }
    return 0;
}
API int r4_forward(Model *h,int32_t *t,float *e,int n,float *logits,float *hidden) {
    if ((t==nullptr)==(e==nullptr) || n<=0 || (size_t)n>llama_n_batch(h->ctx) || (size_t)(n+h->pos)>llama_n_ctx(h->ctx)) {
        err="invalid input or context overflow"; return -1;
    }
    std::vector<llama_pos> positions(n);
    for(int i=0;i<n;++i) positions[i]=h->pos+i;
    llama_batch b={}; b.n_tokens=n; b.token=t; b.embd=e; b.pos=positions.data();
    llama_set_embeddings(h->ctx,hidden!=nullptr);
    int rc=llama_decode(h->ctx,b);
    if (rc) { err="llama_decode returned "+std::to_string(rc); return rc; }
    h->pos+=n;
    if (logits) {
        float *p=llama_get_logits_ith(h->ctx,-1);
        if(!p){err="missing logits";return -1;} memcpy(logits,p,h->nv*sizeof(float));
    }
    if (hidden) {
        float *p=llama_get_embeddings_ith(h->ctx,-1);
        if(!p){err="missing final embedding";return -1;} memcpy(hidden,p,h->dim*sizeof(float));
    }
    return 0;
}
