// Reuse the pinned bridge verbatim; add a second, independent-sequence KV context
// on the same resident weights. Single-sequence R4 comparisons keep the original context.
#include "../r4_shared/r4_llama.cpp"

API llama_context *r5_pool(Model *h) {
    auto cp = llama_context_default_params();
    cp.n_ctx=8192; cp.n_batch=256; cp.n_ubatch=256; cp.n_seq_max=16;
    cp.n_threads=2; cp.n_threads_batch=2; cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_v=cp.type_k=GGML_TYPE_F16; cp.offload_kqv=true; cp.kv_unified=true;
    return llama_init_from_model(h->model,cp);
}
API void r5_free(llama_context *c) { llama_free(c); }
API void r5_clear(llama_context *c) { llama_memory_clear(llama_get_memory(c),false); }
API const char *r5_template(Model *h) { return llama_model_chat_template(h->model,nullptr); }
API bool r5_eog(Model *h,int t) { return llama_vocab_is_eog(h->vocab,t); }
API int r5_special(Model *h,const char *s,int n,int *out,int cap) {
    return llama_tokenize(h->vocab,s,n,out,cap,false,true);
}
API int r5_step(Model *h,llama_context *c,int n,int *t,int *p,int *seq,int8_t *want,
                int *top,int *words,float *scores) {
    std::vector<int> counts(n,1);
    std::vector<llama_seq_id *> seqs(n);
    for(int i=0;i<n;i++) seqs[i]=seq+i;
    llama_batch b={}; b.n_tokens=n; b.token=t; b.pos=p; b.n_seq_id=counts.data();
    b.seq_id=seqs.data(); b.logits=want;
    int rc=llama_decode(c,b);
    if(rc) return rc;
    int j=0;
    for(int i=0;i<n;i++) if(want[i]) {
        float *z=llama_get_logits_ith(c,i);
        if(!z) return -100;
        top[j]=int(std::max_element(z,z+h->nv)-z);
        for(int k=0;k<4;k++) scores[4*j+k]=z[words[k]];
        j++;
    }
    return 0;
}
