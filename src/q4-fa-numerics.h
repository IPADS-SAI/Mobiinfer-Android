#pragma once
#include "ggml-backend.h"
#include "llama-impl.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace q4fanum {
inline int mode() {
    const char * p=std::getenv("LLAMA_Q4_FA_NUMERICS");
    return p && std::strcmp(p,"1")==0 ? 1 : p && std::strcmp(p,"2")==0 ? 2 : 0;
}
inline bool matches(const ggml_tensor * t) {
    return t && t->op==GGML_OP_FLASH_ATTN_EXT && std::strcmp(t->name,"__fattn__-3")==0 &&
        t->src[0] && t->src[1] && t->src[2] && t->src[3] && !t->src[4] &&
        t->src[0]->ne[0]==256 && t->src[0]->ne[1]==4 && t->src[0]->ne[2]==16 && t->src[0]->ne[3]==1 &&
        t->src[1]->ne[0]==256 && t->src[1]->ne[1]==512 && t->src[1]->ne[2]==2 && t->src[1]->ne[3]==1;
}
inline bool overlaps(const ggml_tensor * a,const ggml_tensor * b) {
    const uintptr_t x=(uintptr_t)a->data,y=(uintptr_t)b->data;
    return x<=y ? y-x<ggml_nbytes(a) : x-y<ggml_nbytes(b);
}
inline void path(char * out,size_t capacity,const char * suffix) {
    const char * dir=std::getenv("LLAMA_Q4_FA_NUMERICS_DIR");
    if (!dir || !*dir) throw std::runtime_error("FA capture directory missing");
    const int n=std::snprintf(out,capacity,"%s/q4-fa-%s",dir,suffix);
    if (n<0 || size_t(n)>=capacity) throw std::runtime_error("FA capture path too long");
}
struct blob_info {size_t size;uint64_t hash;};
inline blob_info dump(const ggml_tensor * t,const char * suffix) {
    if (!t->buffer || (t->type!=GGML_TYPE_F32 && t->type!=GGML_TYPE_F16) || t->nb[0]!=ggml_type_size(t->type))
        throw std::runtime_error("FA capture unsupported tensor");
    const size_t span=ggml_nbytes(t),row=ggml_row_size(t->type,t->ne[0]);
    if (!span || span>8*1024*1024) throw std::runtime_error("FA capture span exceeds limit");
    std::vector<uint8_t> raw(span),packed(row*t->ne[1]*t->ne[2]*t->ne[3]);
    ggml_backend_tensor_get(t,raw.data(),0,raw.size());size_t cursor=0;
    for (int64_t i3=0;i3<t->ne[3];++i3) for (int64_t i2=0;i2<t->ne[2];++i2) for (int64_t i1=0;i1<t->ne[1];++i1) {
        size_t offset=i3*t->nb[3]+i2*t->nb[2]+i1*t->nb[1];
        if (offset>span || row>span-offset) throw std::runtime_error("FA capture invalid strides");
        std::memcpy(packed.data()+cursor,raw.data()+offset,row);cursor+=row;
    }
    uint64_t hash=14695981039346656037ULL;for (uint8_t b:packed) hash=(hash^b)*1099511628211ULL;
    char filename[1024];path(filename,sizeof(filename),suffix);FILE * f=std::fopen(filename,"wb");
    if (!f) throw std::runtime_error("FA capture file open failed");
    bool ok=std::fwrite(packed.data(),1,packed.size(),f)==packed.size();if (std::fclose(f)!=0)ok=false;
    if (!ok) throw std::runtime_error("FA capture file write failed");
    return {packed.size(),hash};
}
inline bool callback(ggml_tensor * t,bool ask,void *) {
    static thread_local bool captured=false;
    if (ask)return !captured && matches(t);
    if (captured || !matches(t)) throw std::runtime_error("FA capture unexpected callback");
    const auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    const ggml_tensor * tensors[]={t->src[0],t->src[1],t->src[2],t->src[3],t};
    const char * suffix[]={"q.bin","k.bin","v.bin","mask.bin","dst.bin"};blob_info info[5];
    for (int i=0;i<4;++i) if (overlaps(t,tensors[i]))throw std::runtime_error("FA capture output aliases input");
    for (int i=0;i<5;++i)info[i]=dump(tensors[i],suffix[i]);
    char filename[1024];path(filename,sizeof(filename),"meta.json");FILE * f=std::fopen(filename,"w");
    if (!f)throw std::runtime_error("FA capture manifest open failed");
    float params[3];std::memcpy(params,t->op_params,sizeof(params));
    std::fprintf(f,"{\"version\":1,\"complete\":true,\"mode\":%d,\"captured_ms\":%lld,\"dst\":\"%s\",\"scale\":%.9g,\"max_bias\":%.9g,\"softcap\":%.9g,\"op_params_hex\":\"",mode(),(long long)ms,t->name,params[0],params[1],params[2]);
    const auto * bytes=(const unsigned char *)t->op_params;
    for (size_t i=0;i<sizeof(t->op_params);++i)std::fprintf(f,"%02x",bytes[i]);
    std::fprintf(f,"\",\"tensors\":[");
    for (int i=0;i<5;++i) {
        const auto * a=tensors[i];
        std::fprintf(f,"%s{\"file\":\"%s\",\"type\":\"%s\",\"ne\":[%lld,%lld,%lld,%lld],\"nb\":[%zu,%zu,%zu,%zu],\"bytes\":%zu,\"hash\":\"%016llx\"}",i?",":"",suffix[i],ggml_type_name(a->type),(long long)a->ne[0],(long long)a->ne[1],(long long)a->ne[2],(long long)a->ne[3],a->nb[0],a->nb[1],a->nb[2],a->nb[3],info[i].size,(unsigned long long)info[i].hash);
    }
    std::fprintf(f,"]}\n");const bool ok=!std::ferror(f);const int closed=std::fclose(f);
    if (!ok || closed!=0)throw std::runtime_error("FA capture manifest write failed");
    captured=true;return true;
}
}
