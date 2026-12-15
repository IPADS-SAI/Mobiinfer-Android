#pragma once
#include "ggml-backend.h"
#include "llama-impl.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace q4indexernum {
inline int mode() {
    static const int value = [] {
        const char * p = std::getenv("LLAMA_Q4_INDEXER_NUMERICS");
        return p && std::strcmp(p,"1")==0 ? 1 : p && std::strcmp(p,"2")==0 ? 2 : 0;
    }();
    return value;
}
inline bool matches(const ggml_tensor * t) {
    return t && t->op==GGML_OP_MUL_MAT && t->src[0] && t->src[1] &&
        std::strcmp(t->src[0]->name,"indexer_k-3")==0 &&
        std::strncmp(t->src[1]->name,"indexer_q-3",11)==0 &&
        t->src[0]->ne[0]==128 && t->src[1]->ne[0]==128 && t->src[1]->ne[1]==16;
}
inline bool overlaps(const ggml_tensor * a,const ggml_tensor * b) {
    const uintptr_t x=(uintptr_t)a->data,y=(uintptr_t)b->data;
    return x<=y ? y-x<ggml_nbytes(a) : x-y<ggml_nbytes(b);
}
inline void path_for(char * out,size_t capacity,const char * name) {
    const char * dir=std::getenv("LLAMA_Q4_INDEXER_NUMERICS_DIR");
    if (!dir || !*dir) throw std::runtime_error("Q4 indexer capture directory missing");
    int n=std::snprintf(out,capacity,"%s/q4-indexer-%s",dir,name);
    if (n<0 || size_t(n)>=capacity) throw std::runtime_error("Q4 indexer capture path too long");
}
inline void blob(const ggml_tensor * t,const char * name) {
    if (t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[2]!=1 || t->ne[3]!=1 || !t->buffer)
        throw std::runtime_error("Q4 indexer capture requires contiguous 2D F32 tensors");
    std::vector<uint8_t> data(ggml_nbytes(t));
    ggml_backend_tensor_get(t,data.data(),0,data.size());
    char path[1024];path_for(path,sizeof(path),name);
    FILE * f=std::fopen(path,"wb");
    if (!f) throw std::runtime_error("Q4 indexer capture open failed");
    bool ok=std::fwrite(data.data(),1,data.size(),f)==data.size();
    if (std::fclose(f)!=0) ok=false;
    if (!ok) throw std::runtime_error("Q4 indexer capture write failed");
}
inline bool callback(ggml_tensor * t,bool ask,void *) {
    static thread_local bool captured=false;
    if (ask) return !captured && matches(t);
    if (captured || !matches(t)) throw std::runtime_error("Q4 indexer unexpected capture callback");
    if (overlaps(t,t->src[0]) || overlaps(t,t->src[1]))
        throw std::runtime_error("Q4 indexer output aliases captured input");
    blob(t->src[0],"src0.bin");blob(t->src[1],"src1.bin");blob(t,"dst.bin");
    char path[1024];path_for(path,sizeof(path),"meta.json");
    FILE * f=std::fopen(path,"w");
    if (!f) throw std::runtime_error("Q4 indexer metadata open failed");
    int count=std::fprintf(f,"{\"mode\":%d,\"K\":%lld,\"N\":%lld,\"M\":%lld,\"input_bytes\":[%zu,%zu],\"output_bytes\":%zu}\n",
        mode(),(long long)t->src[0]->ne[0],(long long)t->src[0]->ne[1],(long long)t->src[1]->ne[1],
        ggml_nbytes(t->src[0]),ggml_nbytes(t->src[1]),ggml_nbytes(t));
    const int closed=std::fclose(f);
    if (count<0 || closed!=0) throw std::runtime_error("Q4 indexer metadata write failed");
    LLAMA_LOG_INFO("Q4INDEXERNUM captured mode=%d K=%lld N=%lld M=%lld src0=%s src1=%s dst=%s\n",
        mode(),(long long)t->src[0]->ne[0],(long long)t->src[0]->ne[1],(long long)t->src[1]->ne[1],
        t->src[0]->name,t->src[1]->name,t->name);
    captured=true;
    return true;
}
} // namespace q4indexernum
