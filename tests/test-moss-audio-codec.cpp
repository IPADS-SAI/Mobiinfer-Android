#include "moss_audio_codec.h"

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using moss_tts::MossAudioCodec;
using moss_tts::MossAudioCodecParams;
using moss_tts::MossAudioKvType;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, std::string(msg).c_str()); \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

struct TempFileGuard {
    std::string path;
    explicit TempFileGuard(std::string p) : path(std::move(p)) {}
    ~TempFileGuard() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
    TempFileGuard(const TempFileGuard &)             = delete;
    TempFileGuard & operator=(const TempFileGuard &) = delete;
};

std::string make_temp_gguf_path(const std::string & tag) {
    static uint64_t seq = 0;
    ++seq;
    const auto dir = std::filesystem::temp_directory_path();
    return (dir / ("test_moss_audio_codec_" + tag + "_" + std::to_string(seq) + ".gguf")).string();
}

struct Metrics {
    double cosine       = 0.0;
    double max_abs_diff = 0.0;
    double rmse         = 0.0;
};

Metrics compute_metrics(const std::vector<float> & a, const std::vector<float> & b) {
    Metrics m;
    if (a.size() != b.size() || a.empty()) {
        m.max_abs_diff = std::numeric_limits<double>::infinity();
        return m;
    }
    double dot = 0.0;
    double na  = 0.0;
    double nb  = 0.0;
    double sq  = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const double d = std::abs(va - vb);
        if (d > m.max_abs_diff) {
            m.max_abs_diff = d;
        }
        sq += d * d;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    m.cosine           = denom > 0.0 ? (dot / denom) : 1.0;
    m.rmse             = std::sqrt(sq / static_cast<double>(a.size()));
    return m;
}

bool parse_positive_int(const char * s, int & out) {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    char * end = nullptr;
    long   v   = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v <= 0 || v > std::numeric_limits<int>::max()) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool parse_positive_double(const char * s, double & out) {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    char *       end = nullptr;
    const double v   = std::strtod(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v) || v <= 0.0) {
        return false;
    }
    out = v;
    return true;
}

// =============================================================================
// Mock non-CPU accelerator wrapper backend (for fault-injection + sched tests)
// =============================================================================

struct MockAccelBackend {
    ggml_backend_t      inner        = nullptr;
    int                 compute_calls = 0;
    int                 fail_on_call  = 0; // 1-based call index to fail with GGML_STATUS_FAILED (0 = never)
    ggml_guid           guid         = { 0x4d, 0x4f, 0x53, 0x53, 0x41, 0x43, 0x43, 0x45,
                                         0x4c, 0x54, 0x45, 0x53, 0x54, 0x30, 0x30, 0x31 };
    ggml_backend_reg    reg{};
    ggml_backend_device dev{};
    ggml_backend        backend{};

    static const char * reg_get_name(ggml_backend_reg_t) { return "MOCK_ACCEL"; }
    static size_t       reg_get_dev_count(ggml_backend_reg_t) { return 1; }
    static ggml_backend_dev_t reg_get_dev(ggml_backend_reg_t r, size_t) {
        return &static_cast<MockAccelBackend *>(r->context)->dev;
    }

    static const char * dev_get_name(ggml_backend_dev_t) { return "MOCK_ACCEL0"; }
    static const char * dev_get_desc(ggml_backend_dev_t) { return "Mock accelerator wrapper over CPU"; }
    static void         dev_get_mem(ggml_backend_dev_t, size_t * free_b, size_t * total_b) {
        if (free_b) {
            *free_b = 0;
        }
        if (total_b) {
            *total_b = 0;
        }
    }
    static enum ggml_backend_dev_type dev_get_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; }
    static void                  dev_get_props(ggml_backend_dev_t d, ggml_backend_dev_props * props) {
        std::memset(props, 0, sizeof(*props));
        props->name        = dev_get_name(d);
        props->description = dev_get_desc(d);
        props->type        = GGML_BACKEND_DEVICE_TYPE_ACCEL;
    }
    static ggml_backend_buffer_type_t dev_get_buft(ggml_backend_dev_t d) {
        auto * self = static_cast<MockAccelBackend *>(d->context);
        return ggml_backend_dev_buffer_type(self->inner->device);
    }
    static bool dev_supports_op(ggml_backend_dev_t d, const ggml_tensor * op) {
        auto * self = static_cast<MockAccelBackend *>(d->context);
        return ggml_backend_dev_supports_op(self->inner->device, op);
    }
    static bool dev_supports_buft(ggml_backend_dev_t d, ggml_backend_buffer_type_t buft) {
        auto * self = static_cast<MockAccelBackend *>(d->context);
        return ggml_backend_dev_supports_buft(self->inner->device, buft);
    }

    static const char * be_get_name(ggml_backend_t) { return "MOCK_ACCEL"; }
    static void         be_free(ggml_backend_t) {}
    static void         be_sync(ggml_backend_t b) {
        auto * self = static_cast<MockAccelBackend *>(b->context);
        ggml_backend_synchronize(self->inner);
    }
    static ggml_status be_graph_compute(ggml_backend_t b, ggml_cgraph * cgraph) {
        auto * self = static_cast<MockAccelBackend *>(b->context);
        ++self->compute_calls;
        if (self->fail_on_call > 0 && self->compute_calls == self->fail_on_call) {
            return GGML_STATUS_FAILED;
        }
        return ggml_backend_graph_compute(self->inner, cgraph);
    }

    MockAccelBackend() {
        inner = ggml_backend_cpu_init();
        if (inner != nullptr) {
            ggml_backend_cpu_set_n_threads(inner, 2);
        }

        reg.api_version             = GGML_BACKEND_API_VERSION;
        reg.iface.get_name          = reg_get_name;
        reg.iface.get_device_count  = reg_get_dev_count;
        reg.iface.get_device        = reg_get_dev;
        reg.context                 = this;

        dev.iface.get_name          = dev_get_name;
        dev.iface.get_description   = dev_get_desc;
        dev.iface.get_memory        = dev_get_mem;
        dev.iface.get_type          = dev_get_type;
        dev.iface.get_props         = dev_get_props;
        dev.iface.get_buffer_type   = dev_get_buft;
        dev.iface.supports_op       = dev_supports_op;
        dev.iface.supports_buft     = dev_supports_buft;
        dev.reg                     = &reg;
        dev.context                 = this;

        backend.guid                = &guid;
        backend.iface.get_name      = be_get_name;
        backend.iface.free          = be_free;
        backend.iface.synchronize   = be_sync;
        backend.iface.graph_compute = be_graph_compute;
        backend.device              = &dev;
        backend.context             = this;
    }

    ~MockAccelBackend() {
        if (inner != nullptr) {
            ggml_backend_free(inner);
        }
    }

    MockAccelBackend(const MockAccelBackend &)             = delete;
    MockAccelBackend & operator=(const MockAccelBackend &) = delete;

    ggml_backend_t handle() { return &backend; }
};

// =============================================================================
// Minimal pure-C++ uncompressed NPZ/NPY reader (for --ref-npz real-weight mode)
// =============================================================================

struct NpyArray {
    std::string          descr;
    std::vector<int64_t> shape;
    std::vector<uint8_t> raw;

    size_t num_elements() const {
        size_t n = 1;
        for (int64_t d : shape) {
            n *= static_cast<size_t>(d);
        }
        return n;
    }

    std::vector<float> as_f32() const {
        const size_t       n = num_elements();
        std::vector<float> out(n);
        if (descr == "<f4" || descr == "|f4") {
            std::memcpy(out.data(), raw.data(), n * sizeof(float));
        } else if (descr == "<f8" || descr == "|f8") {
            const auto * src = reinterpret_cast<const double *>(raw.data());
            for (size_t i = 0; i < n; ++i) {
                out[i] = static_cast<float>(src[i]);
            }
        }
        return out;
    }

    std::vector<int32_t> as_i32() const {
        const size_t         n = num_elements();
        std::vector<int32_t> out(n);
        if (descr == "<i8" || descr == "|i8") {
            const auto * src = reinterpret_cast<const int64_t *>(raw.data());
            for (size_t i = 0; i < n; ++i) {
                out[i] = static_cast<int32_t>(src[i]);
            }
        } else if (descr == "<i4" || descr == "|i4") {
            std::memcpy(out.data(), raw.data(), n * sizeof(int32_t));
        }
        return out;
    }
};

uint16_t rd_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t rd_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t rd_u64(const uint8_t * p) {
    return static_cast<uint64_t>(rd_u32(p)) | (static_cast<uint64_t>(rd_u32(p + 4)) << 32);
}

bool parse_npy_buffer(const uint8_t * data, size_t size, NpyArray & out, std::string & err) {
    if (size < 10 || std::memcmp(data, "\x93NUMPY", 6) != 0) {
        err = "invalid NPY magic";
        return false;
    }
    const uint8_t major      = data[6];
    size_t        hdr_len    = 0;
    size_t        hdr_offset = 0;
    if (major == 1) {
        hdr_len    = rd_u16(data + 8);
        hdr_offset = 10;
    } else if (major == 2 || major == 3) {
        if (size < 12) {
            err = "truncated NPY v2 header";
            return false;
        }
        hdr_len    = rd_u32(data + 8);
        hdr_offset = 12;
    } else {
        err = "unsupported NPY version";
        return false;
    }
    if (hdr_offset + hdr_len > size) {
        err = "truncated NPY header payload";
        return false;
    }

    const std::string hdr(reinterpret_cast<const char *>(data + hdr_offset), hdr_len);
    const auto        dpos = hdr.find("'descr'");
    if (dpos == std::string::npos) {
        err = "NPY header missing descr";
        return false;
    }
    const auto q1 = hdr.find('\'', dpos + 7);
    const auto q2 = hdr.find('\'', q1 + 1);
    if (q1 == std::string::npos || q2 == std::string::npos) {
        err = "malformed NPY descr";
        return false;
    }
    out.descr = hdr.substr(q1 + 1, q2 - q1 - 1);

    const auto spos = hdr.find("'shape'");
    if (spos == std::string::npos) {
        err = "NPY header missing shape";
        return false;
    }
    const auto p1 = hdr.find('(', spos + 7);
    const auto p2 = hdr.find(')', p1 + 1);
    if (p1 == std::string::npos || p2 == std::string::npos) {
        err = "malformed NPY shape";
        return false;
    }
    out.shape.clear();
    const std::string shape_str = hdr.substr(p1 + 1, p2 - p1 - 1);
    std::stringstream ss(shape_str);
    std::string       tok;
    while (std::getline(ss, tok, ',')) {
        const auto first = tok.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) {
            continue;
        }
        const auto        last = tok.find_last_not_of(" \t\r\n");
        const std::string num  = tok.substr(first, last - first + 1);
        char *            end  = nullptr;
        const long long   val  = std::strtoll(num.c_str(), &end, 10);
        if (end == num.c_str() || *end != '\0' || val < 0) {
            err = "invalid NPY shape dim: " + num;
            return false;
        }
        out.shape.push_back(static_cast<int64_t>(val));
    }

    const size_t data_off = hdr_offset + hdr_len;
    out.raw.assign(data + data_off, data + size);
    return true;
}

bool load_npz(const std::string & path, std::map<std::string, NpyArray> & arrays, std::string & err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "failed to open NPZ: " + path;
        return false;
    }
    const auto sz = f.tellg();
    if (sz < 22) {
        err = "NPZ file too small";
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0);
    f.read(reinterpret_cast<char *>(buf.data()), sz);
    if (!f) {
        err = "failed to read NPZ";
        return false;
    }

    // Locate End of Central Directory (PK\x05\x06)
    size_t eocd = std::string::npos;
    const size_t search_start = buf.size() > 65557 ? buf.size() - 65557 : 0;
    for (size_t i = buf.size() - 22; ; --i) {
        if (buf[i] == 0x50 && buf[i + 1] == 0x4b && buf[i + 2] == 0x05 && buf[i + 3] == 0x06) {
            eocd = i;
            break;
        }
        if (i == search_start) {
            break;
        }
    }
    if (eocd == std::string::npos) {
        err = "NPZ missing ZIP EOCD";
        return false;
    }

    const uint16_t n_entries = rd_u16(buf.data() + eocd + 10);
    const uint32_t cd_size   = rd_u32(buf.data() + eocd + 12);
    const uint32_t cd_offset = rd_u32(buf.data() + eocd + 16);
    if (static_cast<size_t>(cd_offset) + static_cast<size_t>(cd_size) > buf.size()) {
        err = "NPZ central directory out of bounds";
        return false;
    }

    size_t pos = cd_offset;
    for (uint16_t idx = 0; idx < n_entries; ++idx) {
        if (pos + 46 > buf.size() || rd_u32(buf.data() + pos) != 0x02014b50u) {
            err = "NPZ invalid central directory header";
            return false;
        }
        const uint16_t method    = rd_u16(buf.data() + pos + 10);
        uint64_t       comp_sz   = rd_u32(buf.data() + pos + 20);
        uint64_t       uncomp_sz = rd_u32(buf.data() + pos + 24);
        const uint16_t name_len  = rd_u16(buf.data() + pos + 28);
        const uint16_t extra_len = rd_u16(buf.data() + pos + 30);
        const uint16_t comm_len  = rd_u16(buf.data() + pos + 32);
        uint64_t       lh_off    = rd_u32(buf.data() + pos + 42);

        if (pos + 46 + name_len + extra_len + comm_len > buf.size()) {
            err = "NPZ truncated central directory entry";
            return false;
        }
        std::string name(reinterpret_cast<const char *>(buf.data() + pos + 46), name_len);

        // Parse ZIP64 extra field if needed
        size_t ex = pos + 46 + name_len;
        size_t ex_end = ex + extra_len;
        while (ex + 4 <= ex_end) {
            const uint16_t tag  = rd_u16(buf.data() + ex);
            const uint16_t dlen = rd_u16(buf.data() + ex + 2);
            ex += 4;
            if (ex + dlen > ex_end) {
                break;
            }
            if (tag == 0x0001) {
                size_t p = ex;
                if (uncomp_sz == 0xffffffffu && p + 8 <= ex + dlen) {
                    uncomp_sz = rd_u64(buf.data() + p);
                    p += 8;
                }
                if (comp_sz == 0xffffffffu && p + 8 <= ex + dlen) {
                    comp_sz = rd_u64(buf.data() + p);
                    p += 8;
                }
                if (lh_off == 0xffffffffu && p + 8 <= ex + dlen) {
                    lh_off = rd_u64(buf.data() + p);
                }
            }
            ex += dlen;
        }

        pos += 46 + name_len + extra_len + comm_len;

        if (method != 0) {
            err = "compressed NPZ entries are not supported (expected np.savez uncompressed ZIP_STORED)";
            return false;
        }
        if (lh_off + 30 > buf.size() || rd_u32(buf.data() + lh_off) != 0x04034b50u) {
            err = "NPZ invalid local file header";
            return false;
        }
        const uint16_t lh_nlen = rd_u16(buf.data() + lh_off + 26);
        const uint16_t lh_elen = rd_u16(buf.data() + lh_off + 28);
        const uint64_t data_st = lh_off + 30 + lh_nlen + lh_elen;
        if (data_st + uncomp_sz > buf.size()) {
            err = "NPZ entry data out of bounds";
            return false;
        }

        if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") {
            name.resize(name.size() - 4);
        }
        NpyArray arr;
        if (!parse_npy_buffer(buf.data() + data_st, static_cast<size_t>(uncomp_sz), arr, err)) {
            return false;
        }
        arrays.emplace(std::move(name), std::move(arr));
    }
    return true;
}

// =============================================================================
// Synthetic codec model specification + pure C++ reference oracle + GGUF writer
// =============================================================================

struct SynStage {
    bool     is_patch       = false;
    uint32_t module_index   = 0;
    uint32_t patch_size     = 1;
    uint32_t input_dim      = 0;
    uint32_t output_dim     = 0;
    uint32_t d_model        = 0;
    uint32_t num_heads      = 0;
    uint32_t num_layers     = 0;
    uint32_t dim_ff         = 0;
    uint32_t context_tokens = 0;
    float    layer_scale    = 0.01f;
    float    max_period     = 10000.0f;
};

struct SynLayerData {
    std::vector<float> attn_norm_w;
    std::vector<float> attn_norm_b;
    std::vector<float> attn_qkv_w; // [3*d, d]
    std::vector<float> attn_out_w; // [d, d]
    std::vector<float> attn_scale; // [d] (optional)
    std::vector<float> ffn_norm_w;
    std::vector<float> ffn_norm_b;
    std::vector<float> ffn_up_w;   // [ff, d]
    std::vector<float> ffn_down_w; // [d, ff]
    std::vector<float> ffn_scale;  // [d] (optional)
};

struct SynBlockData {
    SynStage                  spec;
    std::vector<float>        in_proj_w;  // [d, in_dim]
    std::vector<float>        out_proj_w; // [out_dim, d]
    std::vector<SynLayerData> layers;
};

struct SynCodecModel {
    std::string variant          = "v2";
    std::string activation       = "gelu_erf";
    uint32_t    sample_rate      = 48000;
    uint32_t    downsample_rate  = 12;
    uint32_t    num_channels     = 2;
    bool        interleave       = true;
    uint32_t    code_dim         = 24;
    uint32_t    rvq_dim          = 16;
    uint32_t    num_quantizers   = 4;
    uint32_t    codebook_size    = 16;
    uint32_t    codebook_dim     = 4;
    float       norm_eps         = 1e-5f;
    float       l2_norm_eps      = 1e-12f;
    bool        use_f16_weights  = false;
    bool        use_layer_scale  = true;

    std::vector<SynStage>     enc_stages;
    std::vector<SynStage>     dec_stages;
    std::vector<SynBlockData> enc_blocks;
    std::vector<SynBlockData> dec_blocks;

    std::vector<float>              q_in_w;
    std::vector<float>              q_in_b;
    std::vector<float>              q_out_w;
    std::vector<float>              q_out_b;
    std::vector<std::vector<float>> vq_cb;
    std::vector<std::vector<float>> vq_in_w;
    std::vector<std::vector<float>> vq_in_b;
    std::vector<std::vector<float>> vq_out_w;
    std::vector<std::vector<float>> vq_out_b;
};

std::vector<float> rand_vec(std::mt19937 & rng, size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float>              v(n);
    for (float & x : v) {
        x = dist(rng);
    }
    return v;
}

void round_to_f16_in_place(std::vector<float> & v) {
    for (float & x : v) {
        x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
    }
}

SynCodecModel build_synthetic_v2_model(uint32_t seed, bool f16_weights) {
    std::mt19937  rng(seed);
    SynCodecModel m;
    m.variant         = "v2";
    m.activation      = "gelu_erf";
    m.sample_rate     = 48000;
    m.downsample_rate = 12; // stereo interleaved => 24 samples per frame = 12 * 2
    m.num_channels    = 2;
    m.interleave      = true;
    m.code_dim        = 24;
    m.rvq_dim         = 16;
    m.num_quantizers  = 4;
    m.codebook_size   = 16;
    m.codebook_dim    = 4;
    m.use_f16_weights = f16_weights;
    m.use_layer_scale = true;

    // 2-stage encoder: Patch(12) -> TF(12->16, d=32, 2L, ctx=6) -> Patch(2) -> TF(32->24, d=32, 2L, ctx=4)
    m.enc_stages = {
        { true,  0, 12, 0,  0,  0,  0, 0, 0,  0, 0.0f,  10000.0f },
        { false, 1, 1,  12, 16, 32, 4, 2, 64, 6, 0.05f, 10000.0f },
        { true,  2, 2,  0,  0,  0,  0, 0, 0,  0, 0.0f,  10000.0f },
        { false, 3, 1,  32, 24, 32, 4, 2, 64, 4, 0.05f, 10000.0f },
    };

    // 2-stage decoder (mirror): TF(24->32, d=32, 2L, ctx=4) -> Patch(2) -> TF(16->12, d=32, 2L, ctx=6) -> Patch(12)
    m.dec_stages = {
        { false, 0, 1,  24, 32, 32, 4, 2, 64, 4, 0.05f, 10000.0f },
        { true,  1, 2,  0,  0,  0,  0, 0, 0,  0, 0.0f,  10000.0f },
        { false, 2, 1,  16, 12, 32, 4, 2, 64, 6, 0.05f, 10000.0f },
        { true,  3, 12, 0,  0,  0,  0, 0, 0,  0, 0.0f,  10000.0f },
    };

    auto populate_blocks = [&](const std::vector<SynStage> & stages, std::vector<SynBlockData> & blocks) {
        for (const auto & st : stages) {
            if (st.is_patch) {
                continue;
            }
            SynBlockData b;
            b.spec       = st;
            b.in_proj_w  = rand_vec(rng, static_cast<size_t>(st.d_model) * st.input_dim, 0.12f);
            b.out_proj_w = rand_vec(rng, static_cast<size_t>(st.output_dim) * st.d_model, 0.12f);
            if (f16_weights) {
                round_to_f16_in_place(b.in_proj_w);
                round_to_f16_in_place(b.out_proj_w);
            }
            b.layers.resize(st.num_layers);
            for (uint32_t l = 0; l < st.num_layers; ++l) {
                auto & lw      = b.layers[l];
                lw.attn_norm_w = std::vector<float>(st.d_model, 1.0f);
                lw.attn_norm_b = rand_vec(rng, st.d_model, 0.02f);
                lw.attn_qkv_w  = rand_vec(rng, static_cast<size_t>(3u * st.d_model) * st.d_model, 0.12f);
                lw.attn_out_w  = rand_vec(rng, static_cast<size_t>(st.d_model) * st.d_model, 0.12f);
                lw.ffn_norm_w  = std::vector<float>(st.d_model, 1.0f);
                lw.ffn_norm_b  = rand_vec(rng, st.d_model, 0.02f);
                lw.ffn_up_w    = rand_vec(rng, static_cast<size_t>(st.dim_ff) * st.d_model, 0.12f);
                lw.ffn_down_w  = rand_vec(rng, static_cast<size_t>(st.d_model) * st.dim_ff, 0.12f);
                if (m.use_layer_scale) {
                    lw.attn_scale = std::vector<float>(st.d_model, st.layer_scale);
                    lw.ffn_scale  = std::vector<float>(st.d_model, st.layer_scale);
                }
                if (f16_weights) {
                    round_to_f16_in_place(lw.attn_qkv_w);
                    round_to_f16_in_place(lw.attn_out_w);
                    round_to_f16_in_place(lw.ffn_up_w);
                    round_to_f16_in_place(lw.ffn_down_w);
                }
            }
            blocks.push_back(std::move(b));
        }
    };

    populate_blocks(m.enc_stages, m.enc_blocks);
    populate_blocks(m.dec_stages, m.dec_blocks);

    m.q_in_w  = rand_vec(rng, static_cast<size_t>(m.rvq_dim) * m.code_dim, 0.15f);
    m.q_in_b  = rand_vec(rng, m.rvq_dim, 0.02f);
    m.q_out_w = rand_vec(rng, static_cast<size_t>(m.code_dim) * m.rvq_dim, 0.15f);
    m.q_out_b = rand_vec(rng, m.code_dim, 0.02f);

    m.vq_cb.resize(m.num_quantizers);
    m.vq_in_w.resize(m.num_quantizers);
    m.vq_in_b.resize(m.num_quantizers);
    m.vq_out_w.resize(m.num_quantizers);
    m.vq_out_b.resize(m.num_quantizers);
    for (uint32_t q = 0; q < m.num_quantizers; ++q) {
        m.vq_cb[q]    = rand_vec(rng, static_cast<size_t>(m.codebook_size) * m.codebook_dim, 0.5f);
        m.vq_in_w[q]  = rand_vec(rng, static_cast<size_t>(m.codebook_dim) * m.rvq_dim, 0.2f);
        m.vq_in_b[q]  = rand_vec(rng, m.codebook_dim, 0.02f);
        m.vq_out_w[q] = rand_vec(rng, static_cast<size_t>(m.rvq_dim) * m.codebook_dim, 0.2f);
        m.vq_out_b[q] = rand_vec(rng, m.rvq_dim, 0.02f);
    }
    return m;
}

SynCodecModel build_synthetic_nano_model(uint32_t seed) {
    std::mt19937  rng(seed);
    SynCodecModel m;
    m.variant         = "nano";
    m.activation      = "gelu"; // Exercise tanh GELU compatibility path
    m.sample_rate     = 48000;
    m.downsample_rate = 12; // stereo interleaved => 24 samples per frame = 6 * 2 * 2
    m.num_channels    = 2;
    m.interleave      = true;
    m.code_dim        = 16;
    m.rvq_dim         = 16; // Identity outer quantizer in_proj / out_proj
    m.num_quantizers  = 16;
    m.codebook_size   = 16;
    m.codebook_dim    = 4;
    m.use_f16_weights = true;
    m.use_layer_scale = false; // Exercise optional LayerScale absence

    // Consecutive PatchedPretransform stages (mirrors Nano [..., Patch(2), Patch(4), TF]):
    // Patch(6) -> TF(6->8, d=16, 1L, ctx=8) -> Patch(2) -> Patch(2) -> TF(32->16, d=16, 2L, ctx=4)
    m.enc_stages = {
        { true,  0, 6, 0,  0,  0,  0, 0, 0,  0, 0.0f, 10000.0f },
        { false, 1, 1, 6,  8,  16, 2, 1, 32, 8, 0.0f, 10000.0f },
        { true,  2, 2, 0,  0,  0,  0, 0, 0,  0, 0.0f, 10000.0f },
        { true,  3, 2, 0,  0,  0,  0, 0, 0,  0, 0.0f, 10000.0f },
        { false, 4, 1, 32, 16, 16, 2, 2, 32, 4, 0.0f, 10000.0f },
    };

    m.dec_stages = {
        { false, 0, 1, 16, 32, 16, 2, 2, 32, 4, 0.0f, 10000.0f },
        { true,  1, 2, 0,  0,  0,  0, 0, 0,  0, 0.0f, 10000.0f },
        { true,  2, 2, 0,  0,  0,  0, 0, 0,  0, 0.0f, 10000.0f },
        { false, 3, 1, 8,  6,  16, 2, 1, 32, 8, 0.0f, 10000.0f },
        { true,  4, 6, 0,  0,  0,  0, 0, 0,  0, 0.0f, 10000.0f },
    };

    auto populate_blocks = [&](const std::vector<SynStage> & stages, std::vector<SynBlockData> & blocks) {
        for (const auto & st : stages) {
            if (st.is_patch) {
                continue;
            }
            SynBlockData b;
            b.spec       = st;
            b.in_proj_w  = rand_vec(rng, static_cast<size_t>(st.d_model) * st.input_dim, 0.12f);
            b.out_proj_w = rand_vec(rng, static_cast<size_t>(st.output_dim) * st.d_model, 0.12f);
            round_to_f16_in_place(b.in_proj_w);
            round_to_f16_in_place(b.out_proj_w);
            b.layers.resize(st.num_layers);
            for (uint32_t l = 0; l < st.num_layers; ++l) {
                auto & lw      = b.layers[l];
                lw.attn_norm_w = std::vector<float>(st.d_model, 1.0f);
                lw.attn_norm_b = std::vector<float>(st.d_model, 0.0f);
                lw.attn_qkv_w  = rand_vec(rng, static_cast<size_t>(3u * st.d_model) * st.d_model, 0.12f);
                lw.attn_out_w  = rand_vec(rng, static_cast<size_t>(st.d_model) * st.d_model, 0.12f);
                lw.ffn_norm_w  = std::vector<float>(st.d_model, 1.0f);
                lw.ffn_norm_b  = std::vector<float>(st.d_model, 0.0f);
                lw.ffn_up_w    = rand_vec(rng, static_cast<size_t>(st.dim_ff) * st.d_model, 0.12f);
                lw.ffn_down_w  = rand_vec(rng, static_cast<size_t>(st.d_model) * st.dim_ff, 0.12f);
                round_to_f16_in_place(lw.attn_qkv_w);
                round_to_f16_in_place(lw.attn_out_w);
                round_to_f16_in_place(lw.ffn_up_w);
                round_to_f16_in_place(lw.ffn_down_w);
            }
            blocks.push_back(std::move(b));
        }
    };

    populate_blocks(m.enc_stages, m.enc_blocks);
    populate_blocks(m.dec_stages, m.dec_blocks);

    m.vq_cb.resize(m.num_quantizers);
    m.vq_in_w.resize(m.num_quantizers);
    m.vq_in_b.resize(m.num_quantizers);
    m.vq_out_w.resize(m.num_quantizers);
    m.vq_out_b.resize(m.num_quantizers);
    for (uint32_t q = 0; q < m.num_quantizers; ++q) {
        m.vq_cb[q]    = rand_vec(rng, static_cast<size_t>(m.codebook_size) * m.codebook_dim, 0.5f);
        m.vq_in_w[q]  = rand_vec(rng, static_cast<size_t>(m.codebook_dim) * m.rvq_dim, 0.2f);
        m.vq_in_b[q]  = rand_vec(rng, m.codebook_dim, 0.01f);
        m.vq_out_w[q] = rand_vec(rng, static_cast<size_t>(m.rvq_dim) * m.codebook_dim, 0.2f);
        m.vq_out_b[q] = rand_vec(rng, m.rvq_dim, 0.01f);
    }
    return m;
}

// =============================================================================
// Independent C++ FP64/FP32 mathematical reference oracle (mirrors PyTorch)
// =============================================================================

std::vector<float> ref_linear(const std::vector<float> & x,
                              size_t                     T,
                              uint32_t                   in_dim,
                              const std::vector<float> & w,
                              const std::vector<float> * b,
                              uint32_t                   out_dim) {
    std::vector<float> y(T * out_dim, 0.0f);
    for (size_t t = 0; t < T; ++t) {
        for (uint32_t o = 0; o < out_dim; ++o) {
            double acc = b != nullptr ? static_cast<double>((*b)[o]) : 0.0;
            for (uint32_t i = 0; i < in_dim; ++i) {
                acc += static_cast<double>(x[t * in_dim + i]) * static_cast<double>(w[static_cast<size_t>(o) * in_dim + i]);
            }
            y[t * out_dim + o] = static_cast<float>(acc);
        }
    }
    return y;
}

std::vector<float> ref_layer_norm(const std::vector<float> & x,
                                  size_t                     T,
                                  uint32_t                   D,
                                  const std::vector<float> & w,
                                  const std::vector<float> & b,
                                  float                      eps) {
    std::vector<float> y(T * D);
    for (size_t t = 0; t < T; ++t) {
        double mean = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
            mean += static_cast<double>(x[t * D + d]);
        }
        mean /= static_cast<double>(D);
        double var = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
            const double diff = static_cast<double>(x[t * D + d]) - mean;
            var += diff * diff;
        }
        var /= static_cast<double>(D);
        const double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
        for (uint32_t d = 0; d < D; ++d) {
            const double n = (static_cast<double>(x[t * D + d]) - mean) * inv;
            y[t * D + d]   = static_cast<float>(n * static_cast<double>(w[d]) + static_cast<double>(b[d]));
        }
    }
    return y;
}

std::vector<float> ref_run_block(const SynBlockData &       blk,
                                 const std::vector<float> & x_in,
                                 size_t                     T,
                                 const std::string &        activation,
                                 float                      norm_eps) {
    const auto &       sc       = blk.spec;
    const uint32_t     D        = sc.d_model;
    const uint32_t     H        = sc.num_heads;
    const uint32_t     HD       = D / H;
    const double       scale    = 1.0 / std::sqrt(static_cast<double>(HD));
    std::vector<float> cur      = ref_linear(x_in, T, sc.input_dim, blk.in_proj_w, nullptr, D);

    for (uint32_t l = 0; l < sc.num_layers; ++l) {
        const auto &       lw  = blk.layers[l];
        std::vector<float> h   = ref_layer_norm(cur, T, D, lw.attn_norm_w, lw.attn_norm_b, norm_eps);
        std::vector<float> qkv = ref_linear(h, T, D, lw.attn_qkv_w, nullptr, 3u * D);

        // Extract Q, K, V [T, H, HD] and apply RoPE NORMAL
        std::vector<double> Q(T * D), K(T * D), V(T * D);
        for (size_t t = 0; t < T; ++t) {
            for (uint32_t hd_idx = 0; hd_idx < D; ++hd_idx) {
                Q[t * D + hd_idx] = qkv[t * (3u * D) + hd_idx];
                K[t * D + hd_idx] = qkv[t * (3u * D) + D + hd_idx];
                V[t * D + hd_idx] = qkv[t * (3u * D) + 2u * D + hd_idx];
            }
            for (uint32_t head = 0; head < H; ++head) {
                for (uint32_t p = 0; p < HD / 2; ++p) {
                    const double freq =
                        std::exp(static_cast<double>(p) * (-std::log(static_cast<double>(sc.max_period)) * 2.0 / HD));
                    const double ang  = static_cast<double>(t) * freq;
                    const double c    = std::cos(ang);
                    const double s    = std::sin(ang);
                    const size_t idx0 = t * D + head * HD + 2u * p;
                    const size_t idx1 = idx0 + 1u;

                    const double qr = Q[idx0], qi = Q[idx1];
                    Q[idx0] = qr * c - qi * s;
                    Q[idx1] = qr * s + qi * c;

                    const double kr = K[idx0], ki = K[idx1];
                    K[idx0] = kr * c - ki * s;
                    K[idx1] = kr * s + ki * c;
                }
            }
        }

        // Causal sliding-window SDPA
        std::vector<float> attn(T * D, 0.0f);
        for (size_t iq = 0; iq < T; ++iq) {
            const size_t k_start = (iq + 1 > sc.context_tokens) ? (iq + 1 - sc.context_tokens) : 0;
            for (uint32_t head = 0; head < H; ++head) {
                std::vector<double> scores(iq - k_start + 1);
                double              max_s = -std::numeric_limits<double>::infinity();
                for (size_t ik = k_start; ik <= iq; ++ik) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < HD; ++d) {
                        dot += Q[iq * D + head * HD + d] * K[ik * D + head * HD + d];
                    }
                    const double s        = dot * scale;
                    scores[ik - k_start]  = s;
                    if (s > max_s) {
                        max_s = s;
                    }
                }
                double sum_e = 0.0;
                for (double & s : scores) {
                    s = std::exp(s - max_s);
                    sum_e += s;
                }
                for (uint32_t d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (size_t ik = k_start; ik <= iq; ++ik) {
                        acc += (scores[ik - k_start] / sum_e) * V[ik * D + head * HD + d];
                    }
                    attn[iq * D + head * HD + d] = static_cast<float>(acc);
                }
            }
        }

        std::vector<float> attn_out = ref_linear(attn, T, D, lw.attn_out_w, nullptr, D);
        for (size_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                const float sc1 = lw.attn_scale.empty() ? 1.0f : lw.attn_scale[d];
                cur[t * D + d] += sc1 * attn_out[t * D + d];
            }
        }

        std::vector<float> h2  = ref_layer_norm(cur, T, D, lw.ffn_norm_w, lw.ffn_norm_b, norm_eps);
        std::vector<float> ffn = ref_linear(h2, T, D, lw.ffn_up_w, nullptr, sc.dim_ff);
        for (float & v : ffn) {
            const double x = static_cast<double>(v);
            if (activation == "gelu") {
                const double kSqrt2OverPi = 0.7978845608028654;
                v = static_cast<float>(0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * (x + 0.044715 * x * x * x))));
            } else {
                v = static_cast<float>(0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))));
            }
        }
        ffn = ref_linear(ffn, T, sc.dim_ff, lw.ffn_down_w, nullptr, D);
        for (size_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                const float sc2 = lw.ffn_scale.empty() ? 1.0f : lw.ffn_scale[d];
                cur[t * D + d] += sc2 * ffn[t * D + d];
            }
        }
    }

    return ref_linear(cur, T, D, blk.out_proj_w, nullptr, sc.output_dim);
}

std::vector<float> ref_decode_latents(const SynCodecModel & m, const std::vector<int32_t> & codes_fm, size_t T) {
    std::vector<float> emb(T * m.rvq_dim, 0.0f);
    for (uint32_t q = 0; q < m.num_quantizers; ++q) {
        std::vector<float> z_q(T * m.codebook_dim);
        for (size_t t = 0; t < T; ++t) {
            const uint32_t id = static_cast<uint32_t>(codes_fm[t * m.num_quantizers + q]);
            std::memcpy(z_q.data() + t * m.codebook_dim, m.vq_cb[q].data() + id * m.codebook_dim,
                        m.codebook_dim * sizeof(float));
        }
        std::vector<float> p = ref_linear(z_q, T, m.codebook_dim, m.vq_out_w[q], &m.vq_out_b[q], m.rvq_dim);
        for (size_t i = 0; i < emb.size(); ++i) {
            emb[i] += p[i];
        }
    }
    if (!m.q_out_w.empty()) {
        return ref_linear(emb, T, m.rvq_dim, m.q_out_w, &m.q_out_b, m.code_dim);
    }
    return emb;
}

std::vector<float> ref_decode_waveform(const SynCodecModel & m, const std::vector<int32_t> & codes_fm, size_t T) {
    std::vector<float> cur     = ref_decode_latents(m, codes_fm, T);
    size_t             cur_len = T;
    uint32_t           cur_dim = m.code_dim;
    size_t             bi      = 0;
    for (const auto & st : m.dec_stages) {
        if (st.is_patch) {
            const uint32_t     out_dim = cur_dim / st.patch_size;
            const size_t       out_len = cur_len * st.patch_size;
            std::vector<float> nxt(out_len * out_dim);
            for (size_t t = 0; t < cur_len; ++t) {
                for (uint32_t p = 0; p < st.patch_size; ++p) {
                    for (uint32_t c = 0; c < out_dim; ++c) {
                        nxt[(t * st.patch_size + p) * out_dim + c] = cur[t * cur_dim + c * st.patch_size + p];
                    }
                }
            }
            cur.swap(nxt);
            cur_dim = out_dim;
            cur_len = out_len;
        } else {
            cur     = ref_run_block(m.dec_blocks[bi], cur, cur_len, m.activation, m.norm_eps);
            cur_dim = m.dec_blocks[bi].spec.output_dim;
            ++bi;
        }
    }
    std::vector<float> planar;
    moss_tts::deinterleave_pcm(cur.data(), cur.size(), m.num_channels, m.interleave, planar);
    return planar;
}

void ref_encode_waveform(const SynCodecModel &      m,
                         const std::vector<float> & pcm_planar,
                         size_t                     n_samples,
                         std::vector<float> &       out_latents,
                         std::vector<int32_t> &     out_codes_fm) {
    std::vector<float> cur;
    size_t             padded = 0;
    moss_tts::interleave_pcm_and_pad(pcm_planar.data(), m.num_channels, n_samples, m.downsample_rate, m.interleave, cur,
                                     &padded);
    size_t   cur_len = cur.size();
    uint32_t cur_dim = 1;
    size_t   bi      = 0;
    for (const auto & st : m.enc_stages) {
        if (st.is_patch) {
            const size_t       out_len = cur_len / st.patch_size;
            const uint32_t     out_dim = cur_dim * st.patch_size;
            std::vector<float> nxt(out_len * out_dim);
            for (size_t t = 0; t < out_len; ++t) {
                for (uint32_t p = 0; p < st.patch_size; ++p) {
                    for (uint32_t c = 0; c < cur_dim; ++c) {
                        nxt[t * out_dim + c * st.patch_size + p] = cur[(t * st.patch_size + p) * cur_dim + c];
                    }
                }
            }
            cur.swap(nxt);
            cur_dim = out_dim;
            cur_len = out_len;
        } else {
            cur     = ref_run_block(m.enc_blocks[bi], cur, cur_len, m.activation, m.norm_eps);
            cur_dim = m.enc_blocks[bi].spec.output_dim;
            ++bi;
        }
    }
    out_latents = cur;

    const size_t       T        = cur_len;
    std::vector<float> residual = !m.q_in_w.empty() ? ref_linear(cur, T, m.code_dim, m.q_in_w, &m.q_in_b, m.rvq_dim) : cur;
    out_codes_fm.assign(T * m.num_quantizers, 0);

    for (uint32_t q = 0; q < m.num_quantizers; ++q) {
        std::vector<float> z_e = ref_linear(residual, T, m.rvq_dim, m.vq_in_w[q], &m.vq_in_b[q], m.codebook_dim);
        std::vector<float> cb_norm(m.codebook_size * m.codebook_dim);
        std::vector<float> cb_sq(m.codebook_size);
        for (uint32_t k = 0; k < m.codebook_size; ++k) {
            double s2 = 0.0;
            for (uint32_t d = 0; d < m.codebook_dim; ++d) {
                const double v = m.vq_cb[q][k * m.codebook_dim + d];
                s2 += v * v;
            }
            const float denom = std::max(std::sqrt(static_cast<float>(s2)), m.l2_norm_eps);
            float       n2    = 0.0f;
            for (uint32_t d = 0; d < m.codebook_dim; ++d) {
                const float nv                       = m.vq_cb[q][k * m.codebook_dim + d] / denom;
                cb_norm[k * m.codebook_dim + d]      = nv;
                n2 += nv * nv;
            }
            cb_sq[k] = n2;
        }
        std::vector<float> z_q_raw(T * m.codebook_dim);
        for (size_t t = 0; t < T; ++t) {
            double s2 = 0.0;
            for (uint32_t d = 0; d < m.codebook_dim; ++d) {
                const double v = z_e[t * m.codebook_dim + d];
                s2 += v * v;
            }
            const float        denom = std::max(std::sqrt(static_cast<float>(s2)), m.l2_norm_eps);
            std::vector<float> en(m.codebook_dim);
            float              en_sq = 0.0f;
            for (uint32_t d = 0; d < m.codebook_dim; ++d) {
                en[d] = z_e[t * m.codebook_dim + d] / denom;
                en_sq += en[d] * en[d];
            }
            uint32_t best_k = 0;
            float    best_n = -std::numeric_limits<float>::infinity();
            for (uint32_t k = 0; k < m.codebook_size; ++k) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < m.codebook_dim; ++d) {
                    dot += en[d] * cb_norm[k * m.codebook_dim + d];
                }
                const float nd = -(en_sq - 2.0f * dot + cb_sq[k]);
                if (nd > best_n) {
                    best_n = nd;
                    best_k = k;
                }
            }
            out_codes_fm[t * m.num_quantizers + q] = static_cast<int32_t>(best_k);
            std::memcpy(z_q_raw.data() + t * m.codebook_dim, m.vq_cb[q].data() + best_k * m.codebook_dim,
                        m.codebook_dim * sizeof(float));
        }
        if (q + 1 < m.num_quantizers) {
            std::vector<float> proj = ref_linear(z_q_raw, T, m.codebook_dim, m.vq_out_w[q], &m.vq_out_b[q], m.rvq_dim);
            for (size_t i = 0; i < residual.size(); ++i) {
                residual[i] -= proj[i];
            }
        }
    }
}

// =============================================================================
// Synthetic GGUF writer (supports split encoder / decoder / unified + corruptions)
// =============================================================================

struct GgufMutateOpts {
    bool drop_downsample_key    = false;
    bool wrong_type_sr          = false;
    bool zero_context           = false;
    bool drop_first_proj        = false;
    bool wrong_tensor_shape     = false;
    bool quantizer_as_f16       = false;
    bool bad_patch_product      = false;
    bool truncate_payload_half  = false;
    bool contradict_arch_role   = false;
    bool nan_codebook           = false;
    bool nan_transformer_weight = false;
    bool non_causal             = false;
};

void write_stage_meta(gguf_context * gctx, const std::string & pfx, const std::vector<SynStage> & stages,
                      bool zero_ctx, bool bad_patch, bool non_causal) {
    std::vector<const char *> mod_types;
    std::vector<uint32_t>     patch_sizes;
    std::vector<uint32_t>     patch_mod_idx;
    std::vector<uint32_t>     blk_mod_idx;
    std::vector<uint32_t>     blk_in_dims;
    std::vector<uint32_t>     blk_out_dims;
    std::vector<uint32_t>     blk_d_models;
    std::vector<uint32_t>     blk_num_heads;
    std::vector<uint32_t>     blk_num_layers;
    std::vector<uint32_t>     blk_ffn_dims;
    std::vector<uint32_t>     blk_contexts;
    std::vector<float>        blk_layer_scales;
    std::vector<float>        blk_max_periods;
    std::vector<int8_t>       blk_causal;
    std::vector<const char *> blk_norms;
    std::vector<const char *> blk_gating;

    for (const auto & st : stages) {
        if (st.is_patch) {
            mod_types.push_back("PatchedPretransform");
            patch_sizes.push_back(bad_patch ? st.patch_size + 1 : st.patch_size);
            patch_mod_idx.push_back(st.module_index);
        } else {
            mod_types.push_back("Transformer");
            blk_mod_idx.push_back(st.module_index);
            blk_in_dims.push_back(st.input_dim);
            blk_out_dims.push_back(st.output_dim);
            blk_d_models.push_back(st.d_model);
            blk_num_heads.push_back(st.num_heads);
            blk_num_layers.push_back(st.num_layers);
            blk_ffn_dims.push_back(st.dim_ff);
            blk_contexts.push_back(zero_ctx ? 0u : st.context_tokens);
            blk_layer_scales.push_back(st.layer_scale);
            blk_max_periods.push_back(st.max_period);
            blk_causal.push_back(non_causal ? 0 : 1);
            blk_norms.push_back("layer_norm");
            blk_gating.push_back("none");
        }
    }

    gguf_set_val_u32(gctx, (pfx + ".stage_count").c_str(), static_cast<uint32_t>(stages.size()));
    gguf_set_val_u32(gctx, (pfx + ".transformer_block_count").c_str(), static_cast<uint32_t>(blk_mod_idx.size()));
    gguf_set_arr_str(gctx, (pfx + ".module_types").c_str(), mod_types.data(), mod_types.size());
    gguf_set_arr_data(gctx, (pfx + ".patch_sizes").c_str(), GGUF_TYPE_UINT32, patch_sizes.data(), patch_sizes.size());
    gguf_set_arr_data(gctx, (pfx + ".patch_module_indices").c_str(), GGUF_TYPE_UINT32, patch_mod_idx.data(),
                      patch_mod_idx.size());
    gguf_set_arr_data(gctx, (pfx + ".block_module_indices").c_str(), GGUF_TYPE_UINT32, blk_mod_idx.data(),
                      blk_mod_idx.size());
    gguf_set_arr_data(gctx, (pfx + ".block_input_dims").c_str(), GGUF_TYPE_UINT32, blk_in_dims.data(),
                      blk_in_dims.size());
    gguf_set_arr_data(gctx, (pfx + ".block_output_dims").c_str(), GGUF_TYPE_UINT32, blk_out_dims.data(),
                      blk_out_dims.size());
    gguf_set_arr_data(gctx, (pfx + ".block_d_models").c_str(), GGUF_TYPE_UINT32, blk_d_models.data(),
                      blk_d_models.size());
    gguf_set_arr_data(gctx, (pfx + ".block_num_heads").c_str(), GGUF_TYPE_UINT32, blk_num_heads.data(),
                      blk_num_heads.size());
    gguf_set_arr_data(gctx, (pfx + ".block_num_layers").c_str(), GGUF_TYPE_UINT32, blk_num_layers.data(),
                      blk_num_layers.size());
    gguf_set_arr_data(gctx, (pfx + ".block_ffn_dims").c_str(), GGUF_TYPE_UINT32, blk_ffn_dims.data(),
                      blk_ffn_dims.size());
    gguf_set_arr_data(gctx, (pfx + ".block_contexts").c_str(), GGUF_TYPE_UINT32, blk_contexts.data(),
                      blk_contexts.size());
    gguf_set_arr_data(gctx, (pfx + ".block_layer_scales").c_str(), GGUF_TYPE_FLOAT32, blk_layer_scales.data(),
                      blk_layer_scales.size());
    gguf_set_arr_data(gctx, (pfx + ".block_max_periods").c_str(), GGUF_TYPE_FLOAT32, blk_max_periods.data(),
                      blk_max_periods.size());
    gguf_set_arr_data(gctx, (pfx + ".block_causal").c_str(), GGUF_TYPE_BOOL, blk_causal.data(), blk_causal.size());
    gguf_set_arr_str(gctx, (pfx + ".block_norms").c_str(), blk_norms.data(), blk_norms.size());
    gguf_set_arr_str(gctx, (pfx + ".block_gating").c_str(), blk_gating.data(), blk_gating.size());
}

bool write_synthetic_gguf(const SynCodecModel & m,
                          const std::string &   role,
                          const std::string &   path,
                          const GgufMutateOpts & mut = {}) {
    gguf_context * gctx = gguf_init_empty();
    if (gctx == nullptr) {
        return false;
    }

    std::string arch = (role == "encoder") ? "moss_audio_encoder"
                       : (role == "decoder") ? "moss_audio_decoder"
                                             : "moss_audio_codec";
    if (mut.contradict_arch_role) {
        arch = (role == "encoder") ? "moss_audio_decoder" : "moss_audio_encoder";
    }
    gguf_set_val_str(gctx, "general.architecture", arch.c_str());
    gguf_set_val_u32(gctx, "moss_audio.schema_version", 1);
    gguf_set_val_str(gctx, "moss_audio.variant", m.variant.c_str());
    gguf_set_val_str(gctx, "moss_audio.split_role", role.c_str());

    if (mut.wrong_type_sr) {
        gguf_set_val_str(gctx, "moss_audio.sample_rate", "48000");
    } else {
        gguf_set_val_u32(gctx, "moss_audio.sample_rate", m.sample_rate);
    }
    if (!mut.drop_downsample_key) {
        gguf_set_val_u32(gctx, "moss_audio.downsample_rate", m.downsample_rate);
    }
    gguf_set_val_u32(gctx, "moss_audio.num_channels", m.num_channels);
    gguf_set_val_bool(gctx, "moss_audio.enable_channel_interleave", m.interleave);
    gguf_set_val_u32(gctx, "moss_audio.code_dim", m.code_dim);
    gguf_set_val_str(gctx, "moss_audio.activation", m.activation.c_str());
    gguf_set_val_f32(gctx, "moss_audio.norm_eps", m.norm_eps);
    gguf_set_val_str(gctx, "moss_audio.rope_type", "normal");

    write_stage_meta(gctx, "moss_audio.encoder", m.enc_stages, mut.zero_context, mut.bad_patch_product, mut.non_causal);
    write_stage_meta(gctx, "moss_audio.decoder", m.dec_stages, mut.zero_context, mut.bad_patch_product, mut.non_causal);

    gguf_set_val_str(gctx, "moss_audio.quantizer.type", "rlfq");
    gguf_set_val_u32(gctx, "moss_audio.quantizer.input_dim", m.code_dim);
    gguf_set_val_u32(gctx, "moss_audio.quantizer.rvq_dim", m.rvq_dim);
    gguf_set_val_u32(gctx, "moss_audio.quantizer.output_dim", m.code_dim);
    gguf_set_val_u32(gctx, "moss_audio.quantizer.num_quantizers", m.num_quantizers);
    gguf_set_val_u32(gctx, "moss_audio.quantizer.codebook_size", m.codebook_size);
    gguf_set_val_u32(gctx, "moss_audio.quantizer.codebook_dim", m.codebook_dim);
    gguf_set_val_f32(gctx, "moss_audio.quantizer.l2_norm_eps", m.l2_norm_eps);

    // Allocate ggml_context holding tensor buffers
    ggml_init_params gp{ 64u * 1024u * 1024u, nullptr, false };
    ggml_context *   ctx = ggml_init(gp);
    if (ctx == nullptr) {
        gguf_free(gctx);
        return false;
    }

    auto add_1d = [&](const std::string & name, const std::vector<float> & data) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<int64_t>(data.size()));
        ggml_set_name(t, name.c_str());
        std::memcpy(t->data, data.data(), data.size() * sizeof(float));
        gguf_add_tensor(gctx, t);
    };

    auto add_2d = [&](const std::string & name, int64_t ne0, int64_t ne1, const std::vector<float> & data, bool as_f16) {
        const ggml_type tp = as_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor *   t  = ggml_new_tensor_2d(ctx, tp, ne0, ne1);
        ggml_set_name(t, name.c_str());
        if (as_f16) {
            auto * dst = static_cast<ggml_fp16_t *>(t->data);
            for (size_t i = 0; i < data.size(); ++i) {
                dst[i] = ggml_fp32_to_fp16(data[i]);
            }
        } else {
            std::memcpy(t->data, data.data(), data.size() * sizeof(float));
        }
        gguf_add_tensor(gctx, t);
    };

    auto add_side = [&](const char * short_side, const std::vector<SynBlockData> & blocks) {
        bool dropped_one  = false;
        bool warped_one   = false;
        bool poisoned_one = false;
        for (const auto & b : blocks) {
            const auto &      sc  = b.spec;
            const std::string pfx = std::string(short_side) + "." + std::to_string(sc.module_index);
            if (!(mut.drop_first_proj && !dropped_one)) {
                if (mut.wrong_tensor_shape && !warped_one) {
                    std::vector<float> bad(static_cast<size_t>(sc.d_model) * (sc.input_dim + 1), 0.0f);
                    add_2d(pfx + ".in_proj.weight", sc.input_dim + 1, sc.d_model, bad, m.use_f16_weights);
                    warped_one = true;
                } else if (mut.nan_transformer_weight && !poisoned_one) {
                    std::vector<float> bad = b.in_proj_w;
                    bad[0]                 = std::numeric_limits<float>::quiet_NaN();
                    add_2d(pfx + ".in_proj.weight", sc.input_dim, sc.d_model, bad, m.use_f16_weights);
                    poisoned_one = true;
                } else {
                    add_2d(pfx + ".in_proj.weight", sc.input_dim, sc.d_model, b.in_proj_w, m.use_f16_weights);
                }
            } else {
                dropped_one = true;
            }
            add_2d(pfx + ".out_proj.weight", sc.d_model, sc.output_dim, b.out_proj_w, m.use_f16_weights);

            for (uint32_t l = 0; l < sc.num_layers; ++l) {
                const auto &      lw   = b.layers[l];
                const std::string lpfx = pfx + ".blk." + std::to_string(l);
                add_1d(lpfx + ".attn_norm.weight", lw.attn_norm_w);
                add_1d(lpfx + ".attn_norm.bias", lw.attn_norm_b);
                add_2d(lpfx + ".attn_qkv.weight", sc.d_model, static_cast<int64_t>(sc.d_model) * 3, lw.attn_qkv_w,
                       m.use_f16_weights);
                add_2d(lpfx + ".attn_output.weight", sc.d_model, sc.d_model, lw.attn_out_w, m.use_f16_weights);
                if (!lw.attn_scale.empty()) {
                    add_1d(lpfx + ".attn_scale", lw.attn_scale);
                }
                add_1d(lpfx + ".ffn_norm.weight", lw.ffn_norm_w);
                add_1d(lpfx + ".ffn_norm.bias", lw.ffn_norm_b);
                add_2d(lpfx + ".ffn_up.weight", sc.d_model, sc.dim_ff, lw.ffn_up_w, m.use_f16_weights);
                add_2d(lpfx + ".ffn_down.weight", sc.dim_ff, sc.d_model, lw.ffn_down_w, m.use_f16_weights);
                if (!lw.ffn_scale.empty()) {
                    add_1d(lpfx + ".ffn_scale", lw.ffn_scale);
                }
            }
        }
    };

    const bool inc_enc = (role == "encoder" || role == "unified");
    const bool inc_dec = (role == "decoder" || role == "unified");
    if (inc_enc) {
        add_side("enc", m.enc_blocks);
    }
    if (inc_dec) {
        add_side("dec", m.dec_blocks);
    }

    if (inc_enc && !m.q_in_w.empty()) {
        add_2d("quantizer.in_proj.weight", m.code_dim, m.rvq_dim, m.q_in_w, mut.quantizer_as_f16);
        add_1d("quantizer.in_proj.bias", m.q_in_b);
    }
    if (inc_dec && !m.q_out_w.empty()) {
        add_2d("quantizer.out_proj.weight", m.rvq_dim, m.code_dim, m.q_out_w, mut.quantizer_as_f16);
        add_1d("quantizer.out_proj.bias", m.q_out_b);
    }
    for (uint32_t q = 0; q < m.num_quantizers; ++q) {
        const std::string qpx = "quantizer.vq." + std::to_string(q);
        std::vector<float> cb = m.vq_cb[q];
        if (mut.nan_codebook && q == 0 && !cb.empty()) {
            cb[0] = std::numeric_limits<float>::quiet_NaN();
        }
        add_2d(qpx + ".codebook.weight", m.codebook_dim, m.codebook_size, cb, mut.quantizer_as_f16);
        if (inc_enc) {
            add_2d(qpx + ".in_proj.weight", m.rvq_dim, m.codebook_dim, m.vq_in_w[q], false);
            add_1d(qpx + ".in_proj.bias", m.vq_in_b[q]);
        }
        add_2d(qpx + ".out_proj.weight", m.codebook_dim, m.rvq_dim, m.vq_out_w[q], false);
        add_1d(qpx + ".out_proj.bias", m.vq_out_b[q]);
    }

    const bool ok = gguf_write_to_file(gctx, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gctx);

    if (ok && mut.truncate_payload_half) {
        const auto cur_sz = std::filesystem::file_size(path);
        std::filesystem::resize_file(path, cur_sz - 16);
    }
    return ok;
}

// =============================================================================
// Offline unit test suite (zero external weights; CTest mobi-l0 + mobi-asan)
// =============================================================================

bool test_stereo_interleave_and_pad() {
    // 2 channels, 5 samples, downsample_rate=4 => padded to 8 samples => 16 interleaved floats
    const std::vector<float> planar = {
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f,     // L
        -1.0f, -2.0f, -3.0f, -4.0f, -5.0f // R
    };
    std::vector<float> interleaved;
    size_t             padded = 0;
    std::string        err;
    CHECK(moss_tts::interleave_pcm_and_pad(planar.data(), 2, 5, 4, true, interleaved, &padded, &err), err);
    CHECK(padded == 8, "expected padded == 8");
    CHECK(interleaved.size() == 16, "expected 16 interleaved samples");
    for (size_t t = 0; t < 5; ++t) {
        CHECK(interleaved[2 * t + 0] == planar[t], "L mismatch");
        CHECK(interleaved[2 * t + 1] == planar[5 + t], "R mismatch");
    }
    for (size_t t = 10; t < 16; ++t) {
        CHECK(interleaved[t] == 0.0f, "expected zero tail padding");
    }

    std::vector<float> restored;
    CHECK(moss_tts::deinterleave_pcm(interleaved.data(), interleaved.size(), 2, true, restored, &err), err);
    CHECK(restored.size() == 16, "expected 16 planar samples");
    for (size_t t = 0; t < 5; ++t) {
        CHECK(restored[t] == planar[t], "restored L mismatch");
        CHECK(restored[8 + t] == planar[5 + t], "restored R mismatch");
    }
    for (size_t t = 5; t < 8; ++t) {
        CHECK(restored[t] == 0.0f && restored[8 + t] == 0.0f, "restored zero pad mismatch");
    }

    // Fail-closed checks
    CHECK(!moss_tts::interleave_pcm_and_pad(nullptr, 2, 4, 4, true, interleaved, nullptr, &err), "null pcm must fail");
    CHECK(!moss_tts::interleave_pcm_and_pad(planar.data(), 0, 4, 4, true, interleaved, nullptr, &err), "0 ch must fail");
    CHECK(!moss_tts::deinterleave_pcm(interleaved.data(), 15, 2, true, restored, &err), "odd stereo len must fail");

    std::printf("[PASS] test_stereo_interleave_and_pad\n");
    return true;
}

bool test_v2_synthetic_parity_and_streaming() {
    const SynCodecModel model = build_synthetic_v2_model(2026, /*f16_weights=*/true);

    const std::string unified_path = make_temp_gguf_path("v2_unified");
    const std::string dec_path     = make_temp_gguf_path("v2_dec");
    const std::string enc_path     = make_temp_gguf_path("v2_enc");
    TempFileGuard     g_uni(unified_path);
    TempFileGuard     g_dec(dec_path);
    TempFileGuard     g_enc(enc_path);

    CHECK(write_synthetic_gguf(model, "unified", unified_path), "write unified GGUF");
    CHECK(write_synthetic_gguf(model, "decoder", dec_path), "write decoder GGUF");
    CHECK(write_synthetic_gguf(model, "encoder", enc_path), "write encoder GGUF");

    MossAudioCodec codec;
    std::string    err;
    MossAudioCodecParams params;
    params.n_threads = 2;
    params.kv_type   = MossAudioKvType::AUTO;

    CHECK(codec.load(unified_path, params, &err), "load unified GGUF: " + err);
    CHECK(codec.is_loaded() && codec.has_encoder() && codec.has_decoder(), "unified role check");
    CHECK(codec.config().encoder_block_contexts() == std::vector<uint32_t>({ 6, 4 }), "encoder block_contexts");
    CHECK(codec.config().decoder_block_contexts() == std::vector<uint32_t>({ 4, 6 }), "decoder block_contexts");

    // 1. Generate 24 frames (exceeds both ctx=4 and ctx=6 => forces multiple KV ring wraps!)
    const size_t         n_frames = 24;
    std::mt19937         rng(77);
    std::uniform_int_distribution<int32_t> cdist(0, static_cast<int32_t>(model.codebook_size - 1));
    std::vector<int32_t> codes_fm(n_frames * model.num_quantizers);
    for (int32_t & c : codes_fm) {
        c = cdist(rng);
    }

    // 2. Quantizer + Full Decode parity vs independent C++ reference oracle
    std::vector<float> ref_lat = ref_decode_latents(model, codes_fm, n_frames);
    std::vector<float> got_lat;
    CHECK(codec.decode_codes_to_latents(codes_fm.data(), n_frames, model.num_quantizers, got_lat, &err), err);
    const Metrics lat_m = compute_metrics(ref_lat, got_lat);
    CHECK(lat_m.max_abs_diff < 1e-5, "quantizer decode_codes_to_latents max_abs_diff too large");

    std::vector<float> ref_wav = ref_decode_waveform(model, codes_fm, n_frames);
    std::vector<float> full_wav;
    CHECK(codec.decode(codes_fm.data(), n_frames, model.num_quantizers, full_wav, &err), err);
    const Metrics dec_m = compute_metrics(ref_wav, full_wav);
    std::printf("  [v2 synthetic F16 full decode] cosine=%.7f max_abs_diff=%.3e\n", dec_m.cosine, dec_m.max_abs_diff);
    CHECK(dec_m.cosine > 0.9999 && dec_m.max_abs_diff < 5e-4, "full decode vs reference oracle exceeded tolerance");

    // 3. Streaming decode equivalence: chunk=1, chunk=2, chunk=8, and variable-length chunks
    auto run_stream_decode = [&](const std::vector<size_t> & chunk_schedule, const char * label,
                                 MossAudioCodec & target_codec, double max_tol) -> bool {
        target_codec.reset_decoder();
        const size_t       n_ch    = model.num_channels;
        const size_t       ds      = model.downsample_rate;
        const size_t       tot_smp = n_frames * ds;
        std::vector<float> stitched(n_ch * tot_smp, 0.0f);

        size_t done_frames = 0;
        size_t sched_i     = 0;
        while (done_frames < n_frames) {
            const size_t step = std::min(chunk_schedule[sched_i % chunk_schedule.size()], n_frames - done_frames);
            ++sched_i;
            std::vector<float> chunk_pcm;
            std::string        cerr;
            CHECK(target_codec.decode_chunk(codes_fm.data() + done_frames * model.num_quantizers, step,
                                            model.num_quantizers, chunk_pcm, &cerr),
                  cerr);
            const size_t chunk_smp = step * ds;
            CHECK(chunk_pcm.size() == n_ch * chunk_smp, "chunk_pcm size mismatch");
            for (size_t c = 0; c < n_ch; ++c) {
                std::memcpy(stitched.data() + c * tot_smp + done_frames * ds, chunk_pcm.data() + c * chunk_smp,
                            chunk_smp * sizeof(float));
            }
            done_frames += step;
        }
        CHECK(target_codec.decoder_stream_frames() == static_cast<int64_t>(n_frames), "decoder_stream_frames mismatch");
        const Metrics sm = compute_metrics(full_wav, stitched);
        std::printf("  [v2 stream decode %s] cosine=%.7f max_abs_diff=%.3e\n", label, sm.cosine, sm.max_abs_diff);
        CHECK(sm.max_abs_diff < max_tol, std::string("streaming decode diff exceeded tol for ") + label);
        return true;
    };

    CHECK(run_stream_decode({ 1 }, "chunk=1", codec, 1e-4), "chunk=1 failed");
    CHECK(run_stream_decode({ 2 }, "chunk=2", codec, 1e-4), "chunk=2 failed");
    CHECK(run_stream_decode({ 8 }, "chunk=8", codec, 1e-4), "chunk=8 failed");
    CHECK(run_stream_decode({ 2, 3, 1, 5, 4, 2, 7 }, "variable+wrap", codec, 1e-4), "variable+wrap failed");

    // 4. Verify reset() zeroes state cleanly and stateless decode() does not disturb streaming state
    codec.reset_decoder();
    std::vector<float> part_a1, part_b1, part_a2, part_b2;
    CHECK(codec.decode_chunk(codes_fm.data(), 3, model.num_quantizers, part_a1, &err), err);
    // Interleave a stateless full decode mid-stream; streaming state must remain untouched!
    std::vector<float> mid_full;
    CHECK(codec.decode(codes_fm.data(), 6, model.num_quantizers, mid_full, &err), err);
    CHECK(codec.decode_chunk(codes_fm.data() + 3 * model.num_quantizers, 5, model.num_quantizers, part_b1, &err), err);

    codec.reset();
    CHECK(codec.decoder_stream_frames() == 0 && codec.encoder_stream_frames() == 0, "reset() must clear counters");
    CHECK(codec.decode_chunk(codes_fm.data(), 3, model.num_quantizers, part_a2, &err), err);
    CHECK(codec.decode_chunk(codes_fm.data() + 3 * model.num_quantizers, 5, model.num_quantizers, part_b2, &err), err);
    CHECK(compute_metrics(part_a1, part_a2).max_abs_diff == 0.0, "reset() reproducibility failed on part A");
    CHECK(compute_metrics(part_b1, part_b2).max_abs_diff == 0.0, "stateless decode corrupted streaming state");

    // 5. Encoder parity (full + aligned streaming + unaligned streaming + flush_encode)
    const size_t       enc_samples = 20 * model.downsample_rate + 5; // Intentionally unaligned (+5 samples)
    std::vector<float> enc_pcm     = rand_vec(rng, model.num_channels * enc_samples, 0.4f);

    std::vector<float>   ref_enc_lat;
    std::vector<int32_t> ref_enc_codes;
    ref_encode_waveform(model, enc_pcm, enc_samples, ref_enc_lat, ref_enc_codes);

    std::vector<float>   full_enc_lat;
    std::vector<int32_t> full_enc_codes;
    CHECK(codec.encode(enc_pcm.data(), enc_samples, model.num_quantizers, full_enc_codes, &full_enc_lat, &err), err);
    const Metrics elat_m = compute_metrics(ref_enc_lat, full_enc_lat);
    std::printf("  [v2 synthetic F16 full encode] lat_cosine=%.7f lat_max_diff=%.3e\n", elat_m.cosine,
                elat_m.max_abs_diff);
    CHECK(elat_m.cosine > 0.9999 && elat_m.max_abs_diff < 5e-4,
          "full encode latents vs reference oracle exceeded tolerance");
    CHECK(full_enc_codes == ref_enc_codes, "full encode RVQ codes mismatch vs reference oracle");

    // 5b. Exact F32-weight mathematical parity check (< 1e-5 vs FP64 reference oracle)
    {
        const SynCodecModel f32_model = build_synthetic_v2_model(2027, /*f16_weights=*/false);
        const std::string   f32_path  = make_temp_gguf_path("v2_f32");
        TempFileGuard       g_f32(f32_path);
        CHECK(write_synthetic_gguf(f32_model, "unified", f32_path), "write f32 GGUF");
        MossAudioCodec f32_codec;
        CHECK(f32_codec.load(f32_path, params, &err), "load f32 GGUF: " + err);
        std::vector<float> f32_ref_wav = ref_decode_waveform(f32_model, codes_fm, n_frames);
        std::vector<float> f32_got_wav;
        CHECK(f32_codec.decode(codes_fm.data(), n_frames, f32_model.num_quantizers, f32_got_wav, &err), err);
        const Metrics f32_dm = compute_metrics(f32_ref_wav, f32_got_wav);
        std::printf("  [v2 synthetic F32 full decode] cosine=%.7f max_abs_diff=%.3e\n", f32_dm.cosine,
                    f32_dm.max_abs_diff);
        CHECK(f32_dm.cosine > 0.999999 && f32_dm.max_abs_diff < 1e-5, "F32 decode oracle parity failed");

        std::vector<float>   f32_ref_lat, f32_got_lat;
        std::vector<int32_t> f32_ref_codes, f32_got_codes;
        ref_encode_waveform(f32_model, enc_pcm, enc_samples, f32_ref_lat, f32_ref_codes);
        CHECK(f32_codec.encode(enc_pcm.data(), enc_samples, f32_model.num_quantizers, f32_got_codes, &f32_got_lat, &err),
              err);
        const Metrics f32_em = compute_metrics(f32_ref_lat, f32_got_lat);
        std::printf("  [v2 synthetic F32 full encode] lat_cosine=%.7f lat_max_diff=%.3e\n", f32_em.cosine,
                    f32_em.max_abs_diff);
        CHECK(f32_em.cosine > 0.999999 && f32_em.max_abs_diff < 1e-5, "F32 encode oracle parity failed");
        CHECK(f32_got_codes == f32_ref_codes, "F32 encode codes mismatch");
    }

    // Unaligned streaming encode chunks + flush_encode must match full encode!
    codec.reset_encoder();
    const std::vector<size_t> pcm_steps = { 5, 19, 12, 31, 7, 48, 23 };
    std::vector<float>        stream_enc_lat;
    std::vector<int32_t>      stream_enc_codes;
    size_t                    pos_s = 0;
    size_t                    si    = 0;
    while (pos_s < enc_samples) {
        const size_t       step = std::min(pcm_steps[si % pcm_steps.size()], enc_samples - pos_s);
        ++si;
        std::vector<float> chunk_planar(model.num_channels * step);
        for (size_t c = 0; c < model.num_channels; ++c) {
            std::memcpy(chunk_planar.data() + c * step, enc_pcm.data() + c * enc_samples + pos_s, step * sizeof(float));
        }
        std::vector<int32_t> cc;
        std::vector<float>   cl;
        CHECK(codec.encode_chunk(chunk_planar.data(), step, model.num_quantizers, cc, &cl, &err), err);
        stream_enc_codes.insert(stream_enc_codes.end(), cc.begin(), cc.end());
        stream_enc_lat.insert(stream_enc_lat.end(), cl.begin(), cl.end());
        pos_s += step;
    }
    {
        std::vector<int32_t> fc;
        std::vector<float>   fl;
        CHECK(codec.flush_encode(model.num_quantizers, fc, &fl, &err), err);
        stream_enc_codes.insert(stream_enc_codes.end(), fc.begin(), fc.end());
        stream_enc_lat.insert(stream_enc_lat.end(), fl.begin(), fl.end());
    }
    const Metrics sel_m = compute_metrics(full_enc_lat, stream_enc_lat);
    std::printf("  [v2 stream encode unaligned+flush] lat_max_diff=%.3e\n", sel_m.max_abs_diff);
    CHECK(sel_m.max_abs_diff < 1e-4, "streaming encode latents diverged from full encode");
    CHECK(stream_enc_codes == full_enc_codes, "streaming encode codes diverged from full encode");

    // 6. Test split decoder-only and split encoder-only GGUFs + F16 KV ring cache mode
    {
        MossAudioCodec       dec_only;
        MossAudioCodecParams f16_kv_params;
        f16_kv_params.n_threads = 2;
        f16_kv_params.kv_type   = MossAudioKvType::F16;
        CHECK(dec_only.load(dec_path, f16_kv_params, &err), "load split decoder GGUF: " + err);
        CHECK(dec_only.has_decoder() && !dec_only.has_encoder(), "decoder-only role check");
        CHECK(dec_only.active_kv_type() == GGML_TYPE_F16, "expected F16 KV cache");
        std::vector<int32_t> dummy_codes;
        CHECK(!dec_only.encode(enc_pcm.data(), enc_samples, model.num_quantizers, dummy_codes, nullptr, &err),
              "encode() on decoder-only GGUF must fail closed");
        std::vector<float> split_wav;
        CHECK(dec_only.decode(codes_fm.data(), n_frames, model.num_quantizers, split_wav, &err), err);
        CHECK(compute_metrics(full_wav, split_wav).max_abs_diff < 1e-3, "split decoder F16 KV diverged");
        CHECK(run_stream_decode({ 2, 4, 8 }, "split-dec-f16kv", dec_only, 5e-4), "split decoder F16 KV stream failed");
    }
    {
        MossAudioCodec enc_only;
        CHECK(enc_only.load(enc_path, params, &err), "load split encoder GGUF: " + err);
        CHECK(enc_only.has_encoder() && !enc_only.has_decoder(), "encoder-only role check");
        std::vector<float> dummy_wav;
        CHECK(!enc_only.decode(codes_fm.data(), n_frames, model.num_quantizers, dummy_wav, &err),
              "decode() on encoder-only GGUF must fail closed");
        std::vector<int32_t> split_codes;
        CHECK(enc_only.encode(enc_pcm.data(), enc_samples, model.num_quantizers, split_codes, nullptr, &err), err);
        CHECK(split_codes == full_enc_codes, "split encoder codes mismatch");
    }

    std::printf("[PASS] test_v2_synthetic_parity_and_streaming\n");
    return true;
}

bool test_nano_synthetic_structure() {
    const SynCodecModel model = build_synthetic_nano_model(404);
    const std::string   path  = make_temp_gguf_path("nano_unified");
    TempFileGuard       guard(path);
    CHECK(write_synthetic_gguf(model, "unified", path), "write nano GGUF");

    MossAudioCodec codec;
    std::string    err;
    CHECK(codec.load(path, {}, &err), "load nano GGUF: " + err);
    CHECK(codec.config().variant == "nano", "variant must be nano");
    CHECK(codec.config().activation == "gelu", "activation must be gelu");
    CHECK(codec.config().quantizer.num_quantizers == 16, "nano num_quantizers must be 16");

    std::mt19937                           rng(99);
    std::uniform_int_distribution<int32_t> cdist(0, static_cast<int32_t>(model.codebook_size - 1));
    const size_t                           n_frames = 12;
    std::vector<int32_t>                   codes_fm(n_frames * model.num_quantizers);
    for (int32_t & c : codes_fm) {
        c = cdist(rng);
    }

    std::vector<float> ref_wav = ref_decode_waveform(model, codes_fm, n_frames);
    std::vector<float> full_wav;
    CHECK(codec.decode(codes_fm.data(), n_frames, 0, full_wav, &err), err); // n_quantizers=0 => use all 16
    const Metrics dm = compute_metrics(ref_wav, full_wav);
    std::printf("  [nano synthetic full decode] cosine=%.7f max_abs_diff=%.3e\n", dm.cosine, dm.max_abs_diff);
    CHECK(dm.cosine > 0.9999 && dm.max_abs_diff < 5e-4, "nano full decode mismatch");

    // Streaming decode chunk=3 vs full
    const size_t       tot_smp = n_frames * model.downsample_rate;
    std::vector<float> stitched(model.num_channels * tot_smp, 0.0f);
    for (size_t f = 0; f < n_frames; f += 3) {
        const size_t       step = std::min<size_t>(3, n_frames - f);
        std::vector<float> chunk;
        CHECK(codec.decode_chunk(codes_fm.data() + f * model.num_quantizers, step, 16, chunk, &err), err);
        const size_t cs = step * model.downsample_rate;
        for (size_t c = 0; c < model.num_channels; ++c) {
            std::memcpy(stitched.data() + c * tot_smp + f * model.downsample_rate, chunk.data() + c * cs,
                        cs * sizeof(float));
        }
    }
    CHECK(compute_metrics(full_wav, stitched).max_abs_diff < 1e-4, "nano streaming decode diverged");

    // Encode roundtrip against reference oracle
    std::vector<float>   ref_lat;
    std::vector<int32_t> ref_codes;
    ref_encode_waveform(model, full_wav, tot_smp, ref_lat, ref_codes);

    std::vector<float>   got_lat;
    std::vector<int32_t> got_codes;
    CHECK(codec.encode(full_wav.data(), tot_smp, 16, got_codes, &got_lat, &err), err);
    CHECK(compute_metrics(ref_lat, got_lat).max_abs_diff < 5e-4, "nano encode latents mismatch");
    CHECK(got_codes == ref_codes, "nano encode codes mismatch");

    std::printf("[PASS] test_nano_synthetic_structure\n");
    return true;
}

bool test_fail_closed_corrupted_gguf_and_bounds() {
    const SynCodecModel model = build_synthetic_v2_model(5150, false);
    std::string         err;

    // 1. Non-existent path
    {
        MossAudioCodec c;
        CHECK(!c.load("/nonexistent/path/does_not_exist.gguf", {}, &err), "missing file must fail");
        CHECK(!c.is_loaded() && !err.empty(), "error message expected");
    }

    // 2. Garbage bytes file
    {
        const std::string p = make_temp_gguf_path("garbage");
        TempFileGuard     g(p);
        std::ofstream     ofs(p, std::ios::binary);
        ofs << "NOT_A_GGUF_FILE_0123456789";
        ofs.close();
        MossAudioCodec c;
        CHECK(!c.load(p, {}, &err), "garbage file must fail");
    }

    // 3. Programmatic GGUF corruption matrix
    auto expect_load_fail = [&](const char * label, const GgufMutateOpts & mut) -> bool {
        const std::string p = make_temp_gguf_path(label);
        TempFileGuard     g(p);
        CHECK(write_synthetic_gguf(model, "decoder", p, mut), std::string("failed to write mutated GGUF: ") + label);
        MossAudioCodec c;
        err.clear();
        const bool ok = c.load(p, {}, &err);
        CHECK(!ok, std::string("corrupted GGUF unexpectedly loaded: ") + label);
        CHECK(!c.is_loaded() && !err.empty(), std::string("missing error detail for: ") + label);
        return true;
    };

    {
        GgufMutateOpts m;
        m.drop_downsample_key = true;
        CHECK(expect_load_fail("missing_key", m), "missing_key");
    }
    {
        GgufMutateOpts m;
        m.wrong_type_sr = true;
        CHECK(expect_load_fail("wrong_kv_type", m), "wrong_kv_type");
    }
    {
        GgufMutateOpts m;
        m.zero_context = true;
        CHECK(expect_load_fail("zero_context", m), "zero_context");
    }
    {
        GgufMutateOpts m;
        m.drop_first_proj = true;
        CHECK(expect_load_fail("missing_tensor", m), "missing_tensor");
    }
    {
        GgufMutateOpts m;
        m.wrong_tensor_shape = true;
        CHECK(expect_load_fail("wrong_shape", m), "wrong_shape");
    }
    {
        GgufMutateOpts m;
        m.quantizer_as_f16 = true;
        CHECK(expect_load_fail("quantizer_f16", m), "quantizer_f16");
    }
    {
        GgufMutateOpts m;
        m.bad_patch_product = true;
        CHECK(expect_load_fail("bad_patch", m), "bad_patch");
    }
    {
        GgufMutateOpts m;
        m.truncate_payload_half = true;
        CHECK(expect_load_fail("truncated_payload", m), "truncated_payload");
    }

    // 4. Runtime bounds & out-of-range code checks
    {
        const std::string p = make_temp_gguf_path("valid_bounds");
        TempFileGuard     g(p);
        CHECK(write_synthetic_gguf(model, "unified", p), "write valid GGUF");
        MossAudioCodec c;
        CHECK(c.load(p, {}, &err), err);

        std::vector<float>   out_wav;
        std::vector<int32_t> bad_neg = { -1, 0, 0, 0 };
        std::vector<int32_t> bad_hi  = { 0, static_cast<int32_t>(model.codebook_size), 0, 0 };
        std::vector<int32_t> good    = { 0, 1, 2, 3 };

        CHECK(!c.decode(bad_neg.data(), 1, 4, out_wav, &err), "negative code must fail");
        CHECK(!c.decode(bad_hi.data(), 1, 4, out_wav, &err), "out-of-range code must fail");
        CHECK(!c.decode(good.data(), 1, 99, out_wav, &err), "n_quantizers > max must fail");
        CHECK(!c.decode(nullptr, 0, 99, out_wav, &err), "decode n_frames=0 with n_quantizers > max must fail");
        CHECK(c.decode(nullptr, 0, 4, out_wav, &err) && out_wav.empty(), "decode n_frames=0 with valid n_quantizers must succeed");
        CHECK(!c.decode(nullptr, 1, 4, out_wav, &err), "null codes must fail");

        std::vector<int32_t> out_codes;
        std::vector<float>   zero_pcm(model.num_channels * model.downsample_rate, 0.0f);
        CHECK(!c.encode(zero_pcm.data(), model.downsample_rate, 99, out_codes, nullptr, &err),
              "encode n_quantizers > max must fail");
        // Zero PCM exercises L2_NORM eps=1e-12 near-zero clamp path cleanly without NaN
        CHECK(c.encode(zero_pcm.data(), model.downsample_rate, 4, out_codes, nullptr, &err), err);
        CHECK(out_codes.size() == 4, "zero PCM encode should produce 4 codes");
    }

    std::printf("[PASS] test_fail_closed_corrupted_gguf_and_bounds\n");
    return true;
}

SynCodecModel build_deep_decoder_model(uint32_t num_layers, uint32_t seed) {
    std::mt19937  rng(seed);
    SynCodecModel m;
    m.variant         = "v2";
    m.activation      = "gelu_erf";
    m.sample_rate     = 48000;
    m.downsample_rate = 4; // stereo interleaved => 8 samples per frame = patch(8)
    m.num_channels    = 2;
    m.interleave      = true;
    m.code_dim        = 8;
    m.rvq_dim         = 8;
    m.num_quantizers  = 1;
    m.codebook_size   = 4;
    m.codebook_dim    = 4;
    m.use_f16_weights = false;
    m.use_layer_scale = true;

    m.enc_stages = {
        { true,  0, 8, 0, 0, 0, 0, 0, 0, 0, 0.0f, 10000.0f },
        { false, 1, 1, 8, 8, 8, 2, 1, 8, 4, 0.05f, 10000.0f },
    };
    m.dec_stages = {
        { false, 0, 1, 8, 8, 8, 2, num_layers, 8, 4, 0.05f, 10000.0f },
        { true,  1, 8, 0, 0, 0, 0, 0,          0, 0, 0.0f,  10000.0f },
    };

    auto make_block = [&](const SynStage & st) {
        SynBlockData b;
        b.spec       = st;
        b.in_proj_w  = rand_vec(rng, static_cast<size_t>(st.d_model) * st.input_dim, 0.05f);
        b.out_proj_w = rand_vec(rng, static_cast<size_t>(st.output_dim) * st.d_model, 0.05f);
        b.layers.resize(st.num_layers);
        for (uint32_t l = 0; l < st.num_layers; ++l) {
            auto & lw      = b.layers[l];
            lw.attn_norm_w = std::vector<float>(st.d_model, 1.0f);
            lw.attn_norm_b = std::vector<float>(st.d_model, 0.0f);
            lw.attn_qkv_w  = rand_vec(rng, static_cast<size_t>(3u * st.d_model) * st.d_model, 0.02f);
            lw.attn_out_w  = rand_vec(rng, static_cast<size_t>(st.d_model) * st.d_model, 0.02f);
            lw.ffn_norm_w  = std::vector<float>(st.d_model, 1.0f);
            lw.ffn_norm_b  = std::vector<float>(st.d_model, 0.0f);
            lw.ffn_up_w    = rand_vec(rng, static_cast<size_t>(st.dim_ff) * st.d_model, 0.02f);
            lw.ffn_down_w  = rand_vec(rng, static_cast<size_t>(st.d_model) * st.dim_ff, 0.02f);
            lw.attn_scale  = std::vector<float>(st.d_model, st.layer_scale);
            lw.ffn_scale   = std::vector<float>(st.d_model, st.layer_scale);
        }
        return b;
    };

    m.enc_blocks.push_back(make_block(m.enc_stages[1]));
    m.dec_blocks.push_back(make_block(m.dec_stages[0]));

    m.vq_cb.resize(1);
    m.vq_in_w.resize(1);
    m.vq_in_b.resize(1);
    m.vq_out_w.resize(1);
    m.vq_out_b.resize(1);
    m.vq_cb[0]    = rand_vec(rng, static_cast<size_t>(m.codebook_size) * m.codebook_dim, 0.5f);
    m.vq_in_w[0]  = rand_vec(rng, static_cast<size_t>(m.codebook_dim) * m.rvq_dim, 0.1f);
    m.vq_in_b[0]  = std::vector<float>(m.codebook_dim, 0.0f);
    m.vq_out_w[0] = rand_vec(rng, static_cast<size_t>(m.rvq_dim) * m.codebook_dim, 0.1f);
    m.vq_out_b[0] = std::vector<float>(m.rvq_dim, 0.0f);
    return m;
}

bool test_adversarial_safety_and_transactions() {
    const SynCodecModel model    = build_synthetic_v2_model(777, false);
    const std::string   uni_path = make_temp_gguf_path("adv_unified");
    const std::string   enc_path = make_temp_gguf_path("adv_encoder");
    TempFileGuard       g_uni(uni_path);
    TempFileGuard       g_enc(enc_path);
    CHECK(write_synthetic_gguf(model, "unified", uni_path), "write adv unified GGUF");
    CHECK(write_synthetic_gguf(model, "encoder", enc_path), "write adv split encoder GGUF");

    std::string          err;
    MossAudioCodecParams f32_params;
    f32_params.n_threads = 2;
    f32_params.kv_type   = MossAudioKvType::F32;

    // 1. Non-finite PCM / latents / weights must fail closed without poisoning streaming state
    {
        MossAudioCodec codec;
        CHECK(codec.load(uni_path, f32_params, &err), "load adv unified: " + err);

        const size_t       ds      = model.downsample_rate; // 12
        const size_t       n_ch    = model.num_channels;    // 2
        const size_t       n_samps = 2u * ds;               // 24
        std::vector<float> clean_pcm(n_ch * n_samps);
        for (size_t i = 0; i < clean_pcm.size(); ++i) {
            clean_pcm[i] = 0.25f * std::sin(static_cast<float>(i) * 0.17f);
        }

        std::vector<int32_t> ref_codes;
        std::vector<float>   ref_lat;
        CHECK(codec.encode(clean_pcm.data(), n_samps, model.num_quantizers, ref_codes, &ref_lat, &err), err);

        // 1a: NaN and +Inf in encode()
        {
            std::vector<float>   nan_pcm = clean_pcm;
            nan_pcm[3]                   = std::numeric_limits<float>::quiet_NaN();
            std::vector<int32_t> out_codes;
            CHECK(!codec.encode(nan_pcm.data(), n_samps, model.num_quantizers, out_codes, nullptr, &err),
                  "encode() with NaN PCM must fail closed");

            std::vector<float> inf_pcm = clean_pcm;
            inf_pcm[n_samps + 1]       = std::numeric_limits<float>::infinity();
            CHECK(!codec.encode(inf_pcm.data(), n_samps, model.num_quantizers, out_codes, nullptr, &err),
                  "encode() with +Inf PCM must fail closed");
        }

        // 1b: +Inf in encode_chunk() must fail closed without polluting KV cache or staged PCM
        {
            codec.reset_encoder();
            std::vector<float> inf_chunk(n_ch * ds, 0.1f);
            inf_chunk[0] = std::numeric_limits<float>::infinity();
            std::vector<int32_t> bad_codes;
            std::vector<float>   bad_lat;
            CHECK(!codec.encode_chunk(inf_chunk.data(), ds, model.num_quantizers, bad_codes, &bad_lat, &err),
                  "encode_chunk() with +Inf must fail closed");

            // Subsequent clean streaming must still match full reference cleanly
            std::vector<int32_t> got_codes;
            std::vector<float>   got_lat;
            CHECK(codec.encode_chunk(clean_pcm.data(), n_samps, model.num_quantizers, got_codes, &got_lat, &err),
                  "clean encode_chunk after rejected +Inf failed: " + err);
            CHECK(got_codes == ref_codes, "clean encode_chunk codes corrupted after rejected +Inf");
            CHECK(compute_metrics(ref_lat, got_lat).max_abs_diff < 1e-4, "clean encode_chunk latents drifted after +Inf");

            // Also verify NaN chunk after staging 5 clean samples leaves staged samples intact
            codec.reset_encoder();
            const size_t       s1 = 5;
            const size_t       s2 = n_samps - s1;
            std::vector<float> part1(n_ch * s1);
            std::vector<float> part2(n_ch * s2);
            for (size_t c = 0; c < n_ch; ++c) {
                std::memcpy(part1.data() + c * s1, clean_pcm.data() + c * n_samps, s1 * sizeof(float));
                std::memcpy(part2.data() + c * s2, clean_pcm.data() + c * n_samps + s1, s2 * sizeof(float));
            }
            std::vector<int32_t> c1, c2;
            std::vector<float>   l1, l2;
            CHECK(codec.encode_chunk(part1.data(), s1, model.num_quantizers, c1, &l1, &err), err);
            CHECK(c1.empty(), "5 staged samples should emit 0 frames");

            std::vector<float> nan_chunk = part2;
            nan_chunk[2]                 = std::numeric_limits<float>::quiet_NaN();
            CHECK(!codec.encode_chunk(nan_chunk.data(), s2, model.num_quantizers, bad_codes, nullptr, &err),
                  "encode_chunk() with NaN after staging must fail closed");

            CHECK(codec.encode_chunk(part2.data(), s2, model.num_quantizers, c2, &l2, &err), err);
            CHECK(c2 == ref_codes, "staged samples corrupted by rejected NaN chunk");
            CHECK(compute_metrics(ref_lat, l2).max_abs_diff < 1e-4, "staged latents drifted after rejected NaN chunk");
        }

        // 1c: Non-finite latent in encode_latents_to_codes()
        {
            std::vector<float>   bad_lat = ref_lat;
            bad_lat[0]                   = std::numeric_limits<float>::infinity();
            std::vector<int32_t> out_codes;
            CHECK(!codec.encode_latents_to_codes(bad_lat.data(), 2, model.num_quantizers, out_codes, &err),
                  "encode_latents_to_codes() with +Inf must fail closed");
            bad_lat[0] = std::numeric_limits<float>::quiet_NaN();
            CHECK(!codec.encode_latents_to_codes(bad_lat.data(), 2, model.num_quantizers, out_codes, &err),
                  "encode_latents_to_codes() with NaN must fail closed");
        }
    }

    // 1d: NaN in GGUF codebook or Transformer weights rejected at load()
    {
        GgufMutateOpts mut_cb;
        mut_cb.nan_codebook = true;
        const std::string p_cb = make_temp_gguf_path("nan_codebook");
        TempFileGuard     g_cb(p_cb);
        CHECK(write_synthetic_gguf(model, "decoder", p_cb, mut_cb), "write nan_codebook GGUF");
        MossAudioCodec c;
        CHECK(!c.load(p_cb, f32_params, &err), "NaN codebook GGUF must fail load()");

        GgufMutateOpts mut_tw;
        mut_tw.nan_transformer_weight = true;
        const std::string p_tw = make_temp_gguf_path("nan_tf_weight");
        TempFileGuard     g_tw(p_tw);
        CHECK(write_synthetic_gguf(model, "decoder", p_tw, mut_tw), "write nan_tf_weight GGUF");
        CHECK(!c.load(p_tw, f32_params, &err), "NaN Transformer weight GGUF must fail load()");
    }

    // 2a & 2b: Mid-pipeline backend failure poisons stream until reset and does not duplicate staged PCM
    {
        MockAccelBackend     mock;
        MossAudioCodecParams mock_params = f32_params;
        mock_params.backend              = mock.handle();

        MossAudioCodec codec;
        CHECK(codec.load(uni_path, mock_params, &err), "load with MockAccelBackend: " + err);

        // 2a: Decoder Stage 1 failure poisons streaming decode until reset_decoder()
        const std::vector<int32_t> codes_fm = {
            0, 1, 2, 3, 1, 2, 3, 0,
            2, 3, 0, 1, 3, 0, 1, 2,
        }; // 4 frames
        std::vector<float> ref_wav;
        CHECK(codec.decode(codes_fm.data(), 4, model.num_quantizers, ref_wav, &err), err);

        codec.reset_decoder();
        mock.compute_calls = 0;
        mock.fail_on_call  = 2; // Stage 0 succeeds and mutates KV ring; Stage 1 fails
        std::vector<float> failed_wav;
        CHECK(!codec.decode_chunk(codes_fm.data(), 2, model.num_quantizers, failed_wav, &err),
              "decode_chunk must fail when Stage 1 backend fails");

        // Backend recovers, but stream is poisoned so retry without reset must fail closed
        mock.fail_on_call = 0;
        CHECK(!codec.decode_chunk(codes_fm.data(), 2, model.num_quantizers, failed_wav, &err),
              "poisoned decoder stream must reject retry until reset_decoder()");

        // After reset_decoder(), streaming decode recovers cleanly and matches reference
        codec.reset_decoder();
        const size_t       tot_smp = 4u * model.downsample_rate;
        std::vector<float> recovered_wav(model.num_channels * tot_smp, 0.0f);
        for (size_t f = 0; f < 4; f += 2) {
            std::vector<float> ch;
            CHECK(codec.decode_chunk(codes_fm.data() + f * model.num_quantizers, 2, model.num_quantizers, ch, &err),
                  err);
            const size_t cs = 2u * model.downsample_rate;
            for (size_t c = 0; c < model.num_channels; ++c) {
                std::memcpy(recovered_wav.data() + c * tot_smp + f * model.downsample_rate, ch.data() + c * cs,
                            cs * sizeof(float));
            }
        }
        CHECK(compute_metrics(ref_wav, recovered_wav).max_abs_diff < 1e-4,
              "recovered decode_chunk diverged from reference");

        // 2b: Encoder staging + Stage 1 failure poisons stream and never duplicates staged PCM
        const size_t       n_ch = model.num_channels;
        const size_t       s1 = 5, s2 = 10, stot = 15; // ceil(15/12) == 2 frames
        std::vector<float> pcm_all(n_ch * stot);
        for (size_t i = 0; i < pcm_all.size(); ++i) {
            pcm_all[i] = 0.2f * std::cos(static_cast<float>(i) * 0.23f);
        }
        std::vector<float> pcm_5(n_ch * s1);
        std::vector<float> pcm_10(n_ch * s2);
        for (size_t c = 0; c < n_ch; ++c) {
            std::memcpy(pcm_5.data() + c * s1, pcm_all.data() + c * stot, s1 * sizeof(float));
            std::memcpy(pcm_10.data() + c * s2, pcm_all.data() + c * stot + s1, s2 * sizeof(float));
        }

        std::vector<int32_t> ref_enc_codes;
        std::vector<float>   ref_enc_lat;
        CHECK(codec.encode(pcm_all.data(), stot, model.num_quantizers, ref_enc_codes, &ref_enc_lat, &err), err);
        CHECK(ref_enc_codes.size() == 2u * model.num_quantizers, "expected 2 reference encoded frames");

        codec.reset_encoder();
        std::vector<int32_t> tmp_c;
        std::vector<float>   tmp_l;
        CHECK(codec.encode_chunk(pcm_5.data(), s1, model.num_quantizers, tmp_c, &tmp_l, &err), err);
        CHECK(tmp_c.empty(), "staging 5 samples should emit 0 frames");

        mock.compute_calls = 0;
        mock.fail_on_call  = 2;
        CHECK(!codec.encode_chunk(pcm_10.data(), s2, model.num_quantizers, tmp_c, &tmp_l, &err),
              "encode_chunk must fail when Stage 1 fails");

        mock.fail_on_call = 0;
        CHECK(!codec.encode_chunk(pcm_10.data(), s2, model.num_quantizers, tmp_c, &tmp_l, &err),
              "poisoned encoder must reject encode_chunk retry until reset_encoder()");
        CHECK(!codec.flush_encode(model.num_quantizers, tmp_c, &tmp_l, &err),
              "poisoned encoder must reject flush_encode until reset_encoder()");

        // After reset_encoder(), replaying produces exact 2 frames matching reference
        codec.reset_encoder();
        std::vector<int32_t> rec_codes;
        std::vector<float>   rec_lat;
        CHECK(codec.encode_chunk(pcm_5.data(), s1, model.num_quantizers, tmp_c, &tmp_l, &err), err);
        rec_codes.insert(rec_codes.end(), tmp_c.begin(), tmp_c.end());
        rec_lat.insert(rec_lat.end(), tmp_l.begin(), tmp_l.end());
        CHECK(codec.encode_chunk(pcm_10.data(), s2, model.num_quantizers, tmp_c, &tmp_l, &err), err);
        rec_codes.insert(rec_codes.end(), tmp_c.begin(), tmp_c.end());
        rec_lat.insert(rec_lat.end(), tmp_l.begin(), tmp_l.end());
        CHECK(codec.flush_encode(model.num_quantizers, tmp_c, &tmp_l, &err), err);
        rec_codes.insert(rec_codes.end(), tmp_c.begin(), tmp_c.end());
        rec_lat.insert(rec_lat.end(), tmp_l.begin(), tmp_l.end());
        CHECK(rec_codes == ref_enc_codes, "recovered encoder codes mismatch");
        CHECK(compute_metrics(ref_enc_lat, rec_lat).max_abs_diff < 1e-4, "recovered encoder latents diverged");
    }

    // 2c: Failed reload preserves previously loaded healthy instance
    {
        MossAudioCodec codec;
        CHECK(codec.load(uni_path, f32_params, &err), err);
        const std::vector<int32_t> codes = { 0, 1, 2, 3 };
        std::vector<float>         ref_wav;
        CHECK(codec.decode(codes.data(), 1, model.num_quantizers, ref_wav, &err), err);

        CHECK(!codec.load("/nonexistent/does_not_exist.gguf", f32_params, &err), "missing reload must fail");
        CHECK(codec.is_loaded() && codec.has_decoder() && codec.has_encoder(),
              "failed reload must preserve existing loaded codec");
        std::vector<float> after_wav;
        CHECK(codec.decode(codes.data(), 1, model.num_quantizers, after_wav, &err), err);
        CHECK(compute_metrics(ref_wav, after_wav).max_abs_diff < 1e-6, "preserved codec output changed after failed reload");
    }

    // 2d: Moved-from MossAudioCodec must be safe across all methods and revivable via load()
    {
        MossAudioCodec a;
        CHECK(a.load(uni_path, f32_params, &err), err);
        MossAudioCodec b = std::move(a);
        CHECK(b.is_loaded() && b.has_decoder() && b.has_encoder(), "moved-to codec must remain loaded");

        // Exercise every method on moved-from `a` (must not dereference null impl_)
        CHECK(!a.is_loaded(), "moved-from is_loaded must be false");
        CHECK(!a.has_encoder(), "moved-from has_encoder must be false");
        CHECK(!a.has_decoder(), "moved-from has_decoder must be false");
        CHECK(a.config().variant.empty() && a.config().encoder_stages.empty() && a.config().decoder_stages.empty(),
              "moved-from config must return empty default config");
        CHECK(a.active_kv_type() == GGML_TYPE_F32, "moved-from active_kv_type must return default");
        CHECK(a.encoder_stream_frames() == 0 && a.decoder_stream_frames() == 0, "moved-from stream counters must be 0");
        a.reset();
        a.reset_encoder();
        a.reset_decoder();
        a.unload();

        const std::vector<int32_t> codes = { 0, 1, 2, 3 };
        const std::vector<float>   pcm(model.num_channels * model.downsample_rate, 0.0f);
        const std::vector<float>   lat(model.code_dim, 0.0f);
        std::vector<float>         out_f;
        std::vector<int32_t>       out_i;
        CHECK(!a.decode(codes.data(), 1, 4, out_f, &err), "moved-from decode must fail closed");
        CHECK(!a.decode_chunk(codes.data(), 1, 4, out_f, &err), "moved-from decode_chunk must fail closed");
        CHECK(!a.encode(pcm.data(), model.downsample_rate, 4, out_i, nullptr, &err), "moved-from encode must fail closed");
        CHECK(!a.encode_chunk(pcm.data(), model.downsample_rate, 4, out_i, nullptr, &err),
              "moved-from encode_chunk must fail closed");
        CHECK(!a.flush_encode(4, out_i, nullptr, &err), "moved-from flush_encode must fail closed");
        CHECK(!a.decode_codes_to_latents(codes.data(), 1, 4, out_f, &err),
              "moved-from decode_codes_to_latents must fail closed");
        CHECK(!a.encode_latents_to_codes(lat.data(), 1, 4, out_i, &err),
              "moved-from encode_latents_to_codes must fail closed");

        // Revive moved-from object via load()
        CHECK(a.load(uni_path, f32_params, &err), "moved-from codec must be revivable via load(): " + err);
        CHECK(a.decode(codes.data(), 1, 4, out_f, &err), err);
    }

    // 3a: Split encoder GGUF (rvq_dim != output_dim, missing out_proj) must reject decode_codes_to_latents()
    {
        MossAudioCodec enc_only;
        CHECK(enc_only.load(enc_path, f32_params, &err), "load split encoder: " + err);
        const std::vector<int32_t> codes = { 0, 1, 2, 3, 1, 0, 3, 2 };
        std::vector<float>         lat;
        CHECK(!enc_only.decode_codes_to_latents(codes.data(), 2, model.num_quantizers, lat, &err),
              "split encoder without quantizer.out_proj must reject decode_codes_to_latents()");
    }

    // 3b: Contradictory general.architecture and moss_audio.split_role must fail load()
    {
        GgufMutateOpts mut;
        mut.contradict_arch_role = true;
        const std::string p1     = make_temp_gguf_path("contradict_enc_dec");
        const std::string p2     = make_temp_gguf_path("contradict_dec_enc");
        TempFileGuard     g1(p1);
        TempFileGuard     g2(p2);
        CHECK(write_synthetic_gguf(model, "decoder", p1, mut), "write contradict decoder");
        CHECK(write_synthetic_gguf(model, "encoder", p2, mut), "write contradict encoder");
        MossAudioCodec c;
        CHECK(!c.load(p1, f32_params, &err), "contradictory arch/role (decoder) must fail load()");
        CHECK(!c.load(p2, f32_params, &err), "contradictory arch/role (encoder) must fail load()");
    }

    // 4g-2: Deep 180-layer block on non-CPU backend (ggml_backend_sched path) must not assert/abort
    {
        const SynCodecModel deep_model = build_deep_decoder_model(/*num_layers=*/180, /*seed=*/888);
        const std::string   deep_path  = make_temp_gguf_path("deep_180l_dec");
        TempFileGuard       g_deep(deep_path);
        CHECK(write_synthetic_gguf(deep_model, "decoder", deep_path), "write 180L synthetic decoder GGUF");

        MockAccelBackend     mock;
        MossAudioCodecParams mock_params = f32_params;
        mock_params.backend              = mock.handle();
        MossAudioCodec deep_codec;
        CHECK(deep_codec.load(deep_path, mock_params, &err), "load 180L decoder via MockAccelBackend: " + err);

        const std::vector<int32_t> codes = { 0, 1, 2, 3, 1, 2 }; // 6 frames (> ctx=4 to exercise ring wrap-around)
        for (size_t off = 0; off < codes.size(); off += 2) {
            std::vector<float> w;
            CHECK(deep_codec.decode_chunk(codes.data() + off, 2, 1, w, &err), "180L sched decode_chunk failed: " + err);
            CHECK(w.size() == deep_model.num_channels * 2u * deep_model.downsample_rate, "180L chunk size mismatch");
            for (float v : w) {
                CHECK(std::isfinite(v), "180L chunk non-finite");
            }
        }
    }

    // 5: Non-causal block metadata must fail closed at load()
    {
        GgufMutateOpts mut;
        mut.non_causal       = true;
        const std::string nc = make_temp_gguf_path("non_causal");
        TempFileGuard     g_nc(nc);
        CHECK(write_synthetic_gguf(model, "decoder", nc, mut), "write non_causal GGUF");
        MossAudioCodec c;
        CHECK(!c.load(nc, f32_params, &err), "block_causal=false GGUF must fail closed at load()");
    }

    // 6: Learned square quantizer in_proj / out_proj (input_dim == rvq_dim == output_dim) must be loaded & applied
    {
        SynCodecModel sq_model = build_synthetic_nano_model(9091);
        CHECK(sq_model.code_dim == sq_model.rvq_dim, "nano model must have code_dim == rvq_dim");
        std::mt19937                          rng(9092);
        std::normal_distribution<float>       nd(0.0f, 0.2f);
        sq_model.q_in_w.resize(static_cast<size_t>(sq_model.rvq_dim) * sq_model.code_dim);
        sq_model.q_in_b.resize(sq_model.rvq_dim);
        sq_model.q_out_w.resize(static_cast<size_t>(sq_model.code_dim) * sq_model.rvq_dim);
        sq_model.q_out_b.resize(sq_model.code_dim);
        for (float & v : sq_model.q_in_w)  v = nd(rng);
        for (float & v : sq_model.q_in_b)  v = nd(rng) * 0.1f;
        for (float & v : sq_model.q_out_w) v = nd(rng);
        for (float & v : sq_model.q_out_b) v = nd(rng) * 0.1f;

        const std::string sq_path = make_temp_gguf_path("square_qproj");
        TempFileGuard     g_sq(sq_path);
        CHECK(write_synthetic_gguf(sq_model, "unified", sq_path), "write square_qproj GGUF");

        MossAudioCodec sq_codec;
        CHECK(sq_codec.load(sq_path, f32_params, &err), "load square_qproj GGUF: " + err);

        const size_t         n_frames = 4;
        std::vector<int32_t> codes(n_frames * sq_model.num_quantizers, 0);
        for (size_t i = 0; i < codes.size(); ++i) {
            codes[i] = static_cast<int32_t>((i * 7u + 3u) % sq_model.codebook_size);
        }

        const std::vector<float> ref_wav = ref_decode_waveform(sq_model, codes, n_frames);
        std::vector<float>       got_wav;
        CHECK(sq_codec.decode(codes.data(), n_frames, 0, got_wav, &err), "square_qproj decode failed: " + err);
        CHECK(compute_metrics(ref_wav, got_wav).max_abs_diff < 5e-4,
              "square quantizer out_proj must be applied when rvq_dim == output_dim");

        const size_t         tot_smp = n_frames * sq_model.downsample_rate;
        std::vector<float>   ref_lat;
        std::vector<int32_t> ref_codes;
        ref_encode_waveform(sq_model, got_wav, tot_smp, ref_lat, ref_codes);
        std::vector<float>   got_lat;
        std::vector<int32_t> got_codes;
        CHECK(sq_codec.encode(got_wav.data(), tot_smp, 0, got_codes, &got_lat, &err),
              "square_qproj encode failed: " + err);
        CHECK(got_codes == ref_codes, "square quantizer in_proj must be applied when input_dim == rvq_dim");
    }

    std::printf("[PASS] test_adversarial_safety_and_transactions\n");
    return true;
}

// =============================================================================
// Optional real-checkpoint parity verification (--decoder-gguf / --encoder-gguf / --ref-npz)
// =============================================================================

bool run_real_checkpoint_parity(const std::string & decoder_gguf,
                                const std::string & encoder_gguf,
                                const std::string & ref_npz_path,
                                int                 n_threads,
                                MossAudioKvType     kv_type,
                                int                 chunk_frames,
                                double              stream_tol,
                                double              min_code_match) {
    std::map<std::string, NpyArray> ref;
    std::string                     err;
    CHECK(load_npz(ref_npz_path, ref, err), "load --ref-npz: " + err);
    std::printf("[real-parity] Loaded %zu reference arrays from %s\n", ref.size(), ref_npz_path.c_str());

    bool all_ok = true;
    auto check_gate = [&](bool cond, const char * msg) {
        if (!cond) {
            std::fprintf(stderr, "GATE FAIL: %s\n", msg);
            all_ok = false;
        }
    };

    MossAudioCodecParams params;
    params.n_threads = n_threads;
    params.kv_type   = kv_type;

    MossAudioCodec decoder;
    if (!decoder_gguf.empty()) {
        CHECK(decoder.load(decoder_gguf, params, &err), "load decoder GGUF: " + err);
        std::printf("[real-parity] Loaded decoder: variant=%s sr=%u ch=%u ds=%u nq=%u kv=%s\n",
                    decoder.config().variant.c_str(), decoder.config().sample_rate, decoder.config().num_channels,
                    decoder.config().downsample_rate, decoder.config().quantizer.num_quantizers,
                    ggml_type_name(decoder.active_kv_type()));

        CHECK(ref.count("codec_input_codes") && ref.count("codec_decoded_waveform"),
              "ref NPZ missing codec_input_codes or codec_decoded_waveform");

        const auto & codes_arr = ref.at("codec_input_codes"); // [n_vq, 1, T]
        CHECK(codes_arr.shape.size() == 3 && codes_arr.shape[1] == 1, "expected codec_input_codes shape [n_vq, 1, T]");
        const size_t n_vq     = static_cast<size_t>(codes_arr.shape[0]);
        const size_t n_frames = static_cast<size_t>(codes_arr.shape[2]);

        const std::vector<int32_t> codes_qm = codes_arr.as_i32();
        std::vector<int32_t>       codes_fm;
        moss_tts::codes_quantizer_major_to_frame_major(codes_qm.data(), n_vq, n_frames, codes_fm);

        // 1. Quantizer latents parity (if present in ref NPZ: [1, D, T])
        if (ref.count("codec_quantizer_latents")) {
            const auto &       q_arr    = ref.at("codec_quantizer_latents");
            const size_t       d_lat    = static_cast<size_t>(q_arr.shape[1]);
            const auto         ref_bdt  = q_arr.as_f32();
            std::vector<float> ref_td(n_frames * d_lat);
            for (size_t d = 0; d < d_lat; ++d) {
                for (size_t t = 0; t < n_frames; ++t) {
                    ref_td[t * d_lat + d] = ref_bdt[d * n_frames + t];
                }
            }
            std::vector<float> got_td;
            CHECK(decoder.decode_codes_to_latents(codes_fm.data(), n_frames, n_vq, got_td, &err), err);
            const Metrics qm = compute_metrics(ref_td, got_td);
            std::printf("[real-parity] Quantizer latents: cosine=%.7f max_abs_diff=%.3e rmse=%.3e\n", qm.cosine,
                        qm.max_abs_diff, qm.rmse);
            CHECK(qm.cosine >= 0.99999 && qm.max_abs_diff < 1e-4, "quantizer latent parity failed");
        }

        // 2. Full decode waveform parity vs PyTorch golden reference
        const auto &       wav_arr = ref.at("codec_decoded_waveform"); // [1, C, S]
        const auto         ref_wav = wav_arr.as_f32();
        std::vector<float> full_wav;
        CHECK(decoder.decode(codes_fm.data(), n_frames, n_vq, full_wav, &err), err);
        CHECK(full_wav.size() == ref_wav.size(), "decoded waveform length mismatch");

        const Metrics dec_m = compute_metrics(ref_wav, full_wav);
        std::printf("[real-parity] Full decode vs PyTorch: cosine=%.7f max_abs_diff=%.5e rmse=%.5e\n", dec_m.cosine,
                    dec_m.max_abs_diff, dec_m.rmse);
        check_gate(dec_m.cosine >= 0.9995, "real decoder waveform cosine < 0.9995");
        check_gate(dec_m.max_abs_diff <= 1e-2, "real decoder waveform max_abs_diff > 1e-2");

        // 3. Streaming chunked decode vs full decode
        decoder.reset_decoder();
        const size_t       n_ch    = decoder.config().num_channels;
        const size_t       ds      = decoder.config().downsample_rate;
        const size_t       tot_smp = n_frames * ds;
        std::vector<float> stream_wav(n_ch * tot_smp, 0.0f);

        size_t done = 0;
        while (done < n_frames) {
            const size_t       step = std::min<size_t>(static_cast<size_t>(chunk_frames), n_frames - done);
            std::vector<float> chunk;
            CHECK(decoder.decode_chunk(codes_fm.data() + done * n_vq, step, n_vq, chunk, &err), err);
            const size_t cs = step * ds;
            for (size_t c = 0; c < n_ch; ++c) {
                std::memcpy(stream_wav.data() + c * tot_smp + done * ds, chunk.data() + c * cs, cs * sizeof(float));
            }
            done += step;
        }
        const Metrics st_m = compute_metrics(full_wav, stream_wav);
        std::printf("[real-parity] Stream decode (chunk=%d) vs full: cosine=%.7f max_abs_diff=%.5e (tol=%.2e)\n",
                    chunk_frames, st_m.cosine, st_m.max_abs_diff, stream_tol);
        check_gate(st_m.max_abs_diff < stream_tol, "real streaming decode vs full max_abs_diff >= stream_tol");

        // 4. Variable chunk streaming (first chunk=2, then steady-state chunk_frames)
        if (n_frames >= 3) {
            decoder.reset_decoder();
            std::vector<float> var_wav(n_ch * tot_smp, 0.0f);
            size_t             vdone = 0;
            bool               first = true;
            while (vdone < n_frames) {
                const size_t       want = first ? 2u : static_cast<size_t>(chunk_frames);
                const size_t       step = std::min(want, n_frames - vdone);
                first                   = false;
                std::vector<float> chunk;
                CHECK(decoder.decode_chunk(codes_fm.data() + vdone * n_vq, step, n_vq, chunk, &err), err);
                const size_t cs = step * ds;
                for (size_t c = 0; c < n_ch; ++c) {
                    std::memcpy(var_wav.data() + c * tot_smp + vdone * ds, chunk.data() + c * cs, cs * sizeof(float));
                }
                vdone += step;
            }
            const Metrics vm = compute_metrics(full_wav, var_wav);
            std::printf("[real-parity] Variable stream decode (2 then %d) vs full: max_abs_diff=%.5e (tol=%.2e)\n",
                        chunk_frames, vm.max_abs_diff, stream_tol);
            check_gate(vm.max_abs_diff < stream_tol, "real variable streaming decode vs full max_abs_diff >= stream_tol");
        }
    }

    if (!encoder_gguf.empty()) {
        MossAudioCodec encoder;
        CHECK(encoder.load(encoder_gguf, params, &err), "load encoder GGUF: " + err);
        std::printf("[real-parity] Loaded encoder: variant=%s sr=%u ch=%u ds=%u nq=%u kv=%s\n",
                    encoder.config().variant.c_str(), encoder.config().sample_rate, encoder.config().num_channels,
                    encoder.config().downsample_rate, encoder.config().quantizer.num_quantizers,
                    ggml_type_name(encoder.active_kv_type()));

        const bool has_ref_enc = ref.count("codec_ref_waveform") && ref.count("codec_encoded_codes");
        const bool has_rt_enc  = ref.count("codec_decoded_waveform") && ref.count("codec_reencoded_codes");
        CHECK(has_ref_enc || has_rt_enc, "ref NPZ missing encoder reference waveform/codes");

        const auto & wav_arr   = has_ref_enc ? ref.at("codec_ref_waveform") : ref.at("codec_decoded_waveform");
        const auto & codes_arr = has_ref_enc ? ref.at("codec_encoded_codes") : ref.at("codec_reencoded_codes");

        const size_t n_vq     = static_cast<size_t>(codes_arr.shape[0]);
        const size_t n_frames = static_cast<size_t>(codes_arr.shape[2]);
        const size_t n_ch     = encoder.config().num_channels;
        const auto   in_wav   = wav_arr.as_f32();
        const size_t n_samps  = in_wav.size() / n_ch;

        std::vector<int32_t> ref_codes_fm;
        const auto           ref_codes_qm = codes_arr.as_i32();
        moss_tts::codes_quantizer_major_to_frame_major(ref_codes_qm.data(), n_vq, n_frames, ref_codes_fm);

        std::vector<int32_t> got_codes_fm;
        std::vector<float>   got_lat;
        CHECK(encoder.encode(in_wav.data(), n_samps, n_vq, got_codes_fm, &got_lat, &err), err);
        CHECK(got_codes_fm.size() >= ref_codes_fm.size(), "encoded codes size smaller than reference");

        if (ref.count("codec_encoded_hidden") && has_ref_enc) {
            const auto &       h_arr   = ref.at("codec_encoded_hidden");
            const size_t       d_lat   = static_cast<size_t>(h_arr.shape[1]);
            const auto         ref_bdt = h_arr.as_f32();
            std::vector<float> ref_td(n_frames * d_lat);
            for (size_t d = 0; d < d_lat; ++d) {
                for (size_t t = 0; t < n_frames; ++t) {
                    ref_td[t * d_lat + d] = ref_bdt[d * n_frames + t];
                }
            }
            const Metrics hm = compute_metrics(ref_td, got_lat);
            std::printf("[real-parity] Encoder hidden vs PyTorch: cosine=%.7f max_abs_diff=%.5e\n", hm.cosine,
                        hm.max_abs_diff);
        }

        size_t matched = 0;
        const size_t total = n_frames * n_vq;
        for (size_t i = 0; i < total; ++i) {
            if (got_codes_fm[i] == ref_codes_fm[i]) {
                ++matched;
            }
        }
        const double match_rate = static_cast<double>(matched) / static_cast<double>(total);
        std::printf("[real-parity] %zu-RVQ encode code match: %zu / %zu (%.2f%%)\n", n_vq, matched, total,
                    match_rate * 100.0);

        // Per-codebook match breakdown
        std::printf("[real-parity] Per-codebook match:");
        for (size_t q = 0; q < n_vq; ++q) {
            size_t qm = 0;
            for (size_t t = 0; t < n_frames; ++t) {
                if (got_codes_fm[t * n_vq + q] == ref_codes_fm[t * n_vq + q]) {
                    ++qm;
                }
            }
            std::printf(" q%zu=%zu/%zu", q, qm, n_frames);
        }
        std::printf("\n");

        // Reconstructed waveform cosine when decoder is also loaded
        if (decoder.is_loaded()) {
            std::vector<float> recon_got, recon_ref;
            CHECK(decoder.decode(got_codes_fm.data(), n_frames, n_vq, recon_got, &err), err);
            CHECK(decoder.decode(ref_codes_fm.data(), n_frames, n_vq, recon_ref, &err), err);
            const Metrics rm = compute_metrics(recon_ref, recon_got);
            std::printf("[real-parity] Reconstructed audio (GGUF codes vs PyTorch codes): cosine=%.7f max_abs_diff=%.5e\n",
                        rm.cosine, rm.max_abs_diff);
        }

        // Streaming encode vs full encode on real encoder weights
        encoder.reset_encoder();
        const size_t         ds = encoder.config().downsample_rate;
        std::vector<int32_t> stream_codes;
        std::vector<float>   stream_lat;
        const size_t         step_samps = static_cast<size_t>(chunk_frames) * ds;
        for (size_t s = 0; s < n_samps; s += step_samps) {
            const size_t       take = std::min(step_samps, n_samps - s);
            std::vector<float> sub(n_ch * take);
            for (size_t c = 0; c < n_ch; ++c) {
                std::memcpy(sub.data() + c * take, in_wav.data() + c * n_samps + s, take * sizeof(float));
            }
            std::vector<int32_t> cc;
            std::vector<float>   cl;
            CHECK(encoder.encode_chunk(sub.data(), take, n_vq, cc, &cl, &err), err);
            stream_codes.insert(stream_codes.end(), cc.begin(), cc.end());
            stream_lat.insert(stream_lat.end(), cl.begin(), cl.end());
        }
        {
            std::vector<int32_t> fc;
            std::vector<float>   fl;
            CHECK(encoder.flush_encode(n_vq, fc, &fl, &err), err);
            stream_codes.insert(stream_codes.end(), fc.begin(), fc.end());
            stream_lat.insert(stream_lat.end(), fl.begin(), fl.end());
        }
        const Metrics esm = compute_metrics(got_lat, stream_lat);
        std::printf("[real-parity] Stream encode (chunk=%d) vs full: lat_max_diff=%.5e codes_exact=%s (tol=%.2e)\n",
                    chunk_frames, esm.max_abs_diff, (stream_codes == got_codes_fm) ? "YES" : "NO", stream_tol);
        check_gate(esm.max_abs_diff < stream_tol, "real streaming encode vs full latents diverged");

        check_gate(match_rate >= min_code_match, "RVQ encode code match rate below min_code_match");
    }

    CHECK(all_ok, "one or more real-checkpoint parity gates failed");
    std::printf("[PASS] run_real_checkpoint_parity\n");
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    std::string     decoder_gguf;
    std::string     encoder_gguf;
    std::string     ref_npz;
    int             n_threads      = 4;
    int             chunk_frames   = 8;
    double          stream_tol     = 1e-4;
    double          min_code_match = 0.99;
    MossAudioKvType kv_type        = MossAudioKvType::AUTO;
    bool            skip_offline   = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--decoder-gguf" && i + 1 < argc) {
            decoder_gguf = argv[++i];
        } else if (arg == "--encoder-gguf" && i + 1 < argc) {
            encoder_gguf = argv[++i];
        } else if (arg == "--ref-npz" && i + 1 < argc) {
            ref_npz = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            if (!parse_positive_int(argv[++i], n_threads)) {
                std::fprintf(stderr, "Invalid --threads value\n");
                return 2;
            }
        } else if (arg == "--chunk-frames" && i + 1 < argc) {
            if (!parse_positive_int(argv[++i], chunk_frames)) {
                std::fprintf(stderr, "Invalid --chunk-frames value\n");
                return 2;
            }
        } else if (arg == "--stream-tol" && i + 1 < argc) {
            if (!parse_positive_double(argv[++i], stream_tol)) {
                std::fprintf(stderr, "Invalid --stream-tol value\n");
                return 2;
            }
        } else if (arg == "--min-code-match" && i + 1 < argc) {
            if (!parse_positive_double(argv[++i], min_code_match) || min_code_match > 1.0) {
                std::fprintf(stderr, "Invalid --min-code-match value (expected in (0, 1])\n");
                return 2;
            }
        } else if (arg == "--kv-type" && i + 1 < argc) {
            const std::string v = argv[++i];
            if (v == "auto") {
                kv_type = MossAudioKvType::AUTO;
            } else if (v == "f16") {
                kv_type = MossAudioKvType::F16;
            } else if (v == "f32") {
                kv_type = MossAudioKvType::F32;
            } else {
                std::fprintf(stderr, "Invalid --kv-type (expected auto|f16|f32)\n");
                return 2;
            }
        } else if (arg == "--skip-offline") {
            skip_offline = true;
        } else {
            std::fprintf(stderr,
                         "Usage: %s [--decoder-gguf PATH] [--encoder-gguf PATH] [--ref-npz PATH] "
                         "[--threads N] [--chunk-frames N] [--kv-type auto|f16|f32] "
                         "[--stream-tol FLOAT] [--min-code-match FLOAT] [--skip-offline]\n",
                         argv[0]);
            return 2;
        }
    }

    if (!skip_offline) {
        if (!test_stereo_interleave_and_pad() || !test_v2_synthetic_parity_and_streaming() ||
            !test_nano_synthetic_structure() || !test_fail_closed_corrupted_gguf_and_bounds() ||
            !test_adversarial_safety_and_transactions()) {
            return 1;
        }
    }

    if (!ref_npz.empty() || !decoder_gguf.empty() || !encoder_gguf.empty()) {
        if (ref_npz.empty() || (decoder_gguf.empty() && encoder_gguf.empty())) {
            std::fprintf(stderr, "Real parity mode requires --ref-npz and at least one of --decoder-gguf / --encoder-gguf\n");
            return 2;
        }
        if (!run_real_checkpoint_parity(decoder_gguf, encoder_gguf, ref_npz, n_threads, kv_type, chunk_frames,
                                        stream_tol, min_code_match)) {
            return 1;
        }
    }

    std::printf("ALL MOSS AUDIO CODEC TESTS PASSED\n");
    return 0;
}
