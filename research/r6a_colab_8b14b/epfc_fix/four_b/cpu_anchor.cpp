#include "llama.h"
#include <cstdint>
#include <cstdio>
#include <vector>

#define API extern "C" __declspec(dllexport)
static llama_model *model;
static llama_context *ctx;
static const llama_vocab *vocab;
static ggml_backend_dev_t cpu_only[2] = {nullptr,nullptr};
static FILE *logfile;

static void logging(ggml_log_level level, const char *s, void *) {
    if (level != GGML_LOG_LEVEL_DEBUG && logfile) { fputs(s, logfile); fflush(logfile); }
}

API int anchor_open(const char *file, const char *cpu_plugin, const char *logpath) {
    logfile = fopen(logpath,"wb");
    if (!logfile) return 1;
    llama_log_set(logging, nullptr);
    // Load exactly one CPU implementation; never invoke backend discovery.
    auto reg = ggml_backend_load(cpu_plugin);
    if (!reg || ggml_backend_reg_dev_count(reg) != 1) return 2;
    auto dev = ggml_backend_reg_dev_get(reg,0);
    if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU || ggml_backend_dev_count() != 1) return 3;
    llama_backend_init();
    auto mp = llama_model_default_params();
    cpu_only[0] = dev;
    mp.devices=cpu_only; mp.n_gpu_layers=0; mp.split_mode=LLAMA_SPLIT_MODE_NONE;
    model = llama_model_load_from_file(file,mp);
    if (!model) return 4;
    auto cp = llama_context_default_params();
    cp.n_ctx=768; cp.n_batch=512; cp.n_ubatch=128; cp.n_seq_max=1;
    cp.n_threads=2; cp.n_threads_batch=2; cp.pooling_type=LLAMA_POOLING_TYPE_NONE;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.type_v=cp.type_k=GGML_TYPE_F16;
    cp.offload_kqv=false; cp.op_offload=false; cp.embeddings=false;
    ctx = llama_init_from_model(model,cp);
    if (!ctx) return 5;
    vocab = llama_model_get_vocab(model);
    return 0;
}
API const char *anchor_cpu() {
    return ggml_backend_dev_description(ggml_backend_dev_get(0));
}
API int anchor_nv() { return llama_vocab_n_tokens(vocab); }
API int anchor_tokenize(const char *s,int bytes,int32_t *out,int cap) {
    return llama_tokenize(vocab,s,bytes,out,cap,false,false);
}
API int anchor_piece(int32_t id,char *s,int cap) { return llama_token_to_piece(vocab,id,s,cap,0,true); }
API void anchor_reset() { llama_memory_clear(llama_get_memory(ctx),false); }
API int anchor_scores(int32_t *ids,int n,float *out) {
    if (n <= 0 || n > 512) return 1;
    std::vector<llama_pos> pos(n);
    for (int i=0; i<n; ++i) pos[i]=i;
    llama_batch b={}; b.n_tokens=n; b.token=ids; b.pos=pos.data();
    if (llama_decode(ctx,b)) return 2;
    float *p=llama_get_logits_ith(ctx,-1);
    if (!p) return 3;
    for (int i=0; i<5; ++i) out[i]=p[32+i];
    return 0;
}
API void anchor_close() {
    if (ctx) llama_free(ctx);
    if (model) llama_model_free(model);
    llama_backend_free();
    if (logfile) fclose(logfile);
}
