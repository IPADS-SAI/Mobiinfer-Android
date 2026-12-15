#pragma once
#include "ggml-backend.h"
#include "llama-impl.h"
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace q4hcnorm {
inline bool enabled() { static const bool v=[] { const char * p=std::getenv("LLAMA_Q4_HC_NORM_DUMP");return p && std::strcmp(p,"1")==0; }();return v; }
inline bool matches(const ggml_tensor * t) {
    return t && t->op==GGML_OP_MUL && t->src[0] && t->src[1] &&
        (std::strcmp(t->name,"hc_norm-0")==0 || std::strcmp(t->name,"hc_group_scaled-0")==0) &&
        t->type==GGML_TYPE_F32 && ggml_nelements(t)==32768;
}
inline bool overlap(const ggml_tensor * a,const ggml_tensor * b) {
    uintptr_t x=(uintptr_t)a->data,y=(uintptr_t)b->data;
    return x<=y ? y-x<ggml_nbytes(a) : x-y<ggml_nbytes(b);
}
inline void path_for(char * path,size_t size,const char * name) {
    const char * dir=std::getenv("LLAMA_Q4_HC_NORM_DIR");
    if(!dir || !*dir)throw std::runtime_error("HC norm probe directory missing");
    int n=std::snprintf(path,size,"%s/q4-hc-norm-%s",dir,name);
    if(n<0 || size_t(n)>=size)throw std::runtime_error("HC norm probe path too long");
}
inline uint64_t blob(const ggml_tensor * t,const char * name) {
    if(t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || !t->buffer)
        throw std::runtime_error("HC norm probe requires contiguous F32");
    std::vector<uint8_t> bytes(ggml_nbytes(t));ggml_backend_tensor_get(t,bytes.data(),0,bytes.size());
    char path[1024];path_for(path,sizeof(path),name);FILE * f=std::fopen(path,"wb");
    if(!f)throw std::runtime_error("HC norm probe open failed");
    bool ok=std::fwrite(bytes.data(),1,bytes.size(),f)==bytes.size();if(std::fclose(f)!=0)ok=false;
    if(!ok)throw std::runtime_error("HC norm probe write failed");
    uint64_t hash=14695981039346656037ull;
    for(uint8_t value:bytes){hash^=value;hash*=1099511628211ull;}
    return hash;
}
inline bool callback(ggml_tensor * t,bool ask,void *) {
    static thread_local bool captured=false;
    if(ask)return !captured && matches(t);
    if(captured || !matches(t))throw std::runtime_error("HC norm unexpected callback");
    const ggml_tensor * rms=t->src[0];
    while(rms && (rms->op==GGML_OP_RESHAPE || rms->op==GGML_OP_VIEW))rms=rms->src[0];
    if(!rms || rms->op!=GGML_OP_RMS_NORM || !rms->src[0])throw std::runtime_error("HC norm RMS producer missing");
    const ggml_tensor * x=rms->src[0],*w=t->src[1];
    if(x->ne[0]!=2048 || x->ne[1]!=4 || x->ne[2]!=4 || x->ne[3]!=1 || ggml_nelements(w)!=8192)
        throw std::runtime_error("HC norm unexpected grouped shape");
    if(overlap(t,x) || overlap(t,w))throw std::runtime_error("HC norm output aliases captured source");
    const int64_t captured_ms=std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    float eps;std::memcpy(&eps,rms->op_params,sizeof(eps));
    const uint64_t input_hash=blob(x,"x.bin"),gamma_hash=blob(w,"gamma.bin"),output_hash=blob(t,"dst.bin");
    const char * env=std::getenv("LLAMA_Q4_HC_GROUP_NORM");
    int mode=env && std::strcmp(env,"1")==0 ? 1 : env && std::strcmp(env,"2")==0 ? 2 : 0;
    char path[1024];path_for(path,sizeof(path),"meta.json");FILE * f=std::fopen(path,"w");
    if(!f)throw std::runtime_error("HC norm metadata open failed");
    int n=std::fprintf(f,"{\"version\":2,\"complete\":true,\"mode\":%d,\"D\":2048,\"hc\":4,\"T\":4,\"epsilon\":%.9g,\"input_bytes\":131072,\"gamma_bytes\":32768,\"output_bytes\":131072,\"dst\":\"%s\",\"captured_ms\":%lld,\"input_hash\":\"%016llx\",\"gamma_hash\":\"%016llx\",\"output_hash\":\"%016llx\"}\n",
        mode,(double)eps,t->name,(long long)captured_ms,
        (unsigned long long)input_hash,(unsigned long long)gamma_hash,(unsigned long long)output_hash);
    int c=std::fclose(f);if(n<0 || c!=0)throw std::runtime_error("HC norm metadata write failed");
    LLAMA_LOG_INFO("Q4HCNORM captured mode=%d D=2048 hc=4 T=4 epsilon=%.9g dst=%s\n",mode,(double)eps,t->name);
    captured=true;return true;
}
} // namespace q4hcnorm
